use crate::ollama::RunningModel;
use std::thread;

const BYTES_PER_MB: u64 = 1024 * 1024;
const BYTES_PER_GB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Default)]
pub struct SystemMemoryInfo {
    pub total_mb: u64,
    pub avail_mb: u64,
    pub vram_used_mb: u64,
    pub host_ram_used_by_ollama_mb: u64,
    pub vram_share: f64,
    pub active_models_count: usize,
}

impl SystemMemoryInfo {
    pub fn detect(running_models: &[RunningModel]) -> Self {
        let (total_mb, avail_mb) = Self::detect_physical_ram();

        let mut total_vram_bytes: u64 = 0;
        let mut total_model_bytes: u64 = 0;

        for m in running_models {
            total_vram_bytes = total_vram_bytes.saturating_add(m.size_vram);
            total_model_bytes = total_model_bytes.saturating_add(m.size);
        }

        let vram_used_mb = total_vram_bytes / BYTES_PER_MB;
        let host_ram_used_by_ollama_mb =
            total_model_bytes.saturating_sub(total_vram_bytes) / BYTES_PER_MB;

        let vram_share = if total_model_bytes == 0 {
            1.0
        } else {
            (total_vram_bytes as f64 / total_model_bytes as f64).clamp(0.0, 1.0)
        };

        Self {
            total_mb,
            avail_mb,
            vram_used_mb,
            host_ram_used_by_ollama_mb,
            vram_share,
            active_models_count: running_models.len(),
        }
    }

    fn detect_physical_ram() -> (u64, u64) {
        #[cfg(windows)]
        {
            if let Some(pair) = Self::windows_memory_status() {
                return pair;
            }
        }

        (16 * 1024, 8 * 1024)
    }

    #[cfg(windows)]
    fn windows_memory_status() -> Option<(u64, u64)> {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }

        unsafe extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }

        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };

        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok == 0 || status.dw_length == 0 || status.ull_total_phys == 0 {
            return None;
        }

        Some((
            status.ull_total_phys / BYTES_PER_MB,
            status.ull_avail_phys / BYTES_PER_MB,
        ))
    }
}

fn contains_param_tag(haystack_lower: &str, tag: &str) -> bool {
    let mut start = 0;
    while let Some(idx) = haystack_lower[start..].find(tag) {
        let abs_start = start + idx;
        let abs_end = abs_start + tag.len();

        let prev_ok = abs_start == 0
            || !haystack_lower[..abs_start]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '.');

        let next_ok = abs_end == haystack_lower.len()
            || !haystack_lower[abs_end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric());

        if prev_ok && next_ok {
            return true;
        }

        start = abs_end;
    }
    false
}

/// Оценивает примерный размер модели в миллиардах параметров по имени/тегу и/или байтам из /api/tags.
pub fn estimate_model_billions(model_name: &str, actual_bytes: Option<u64>) -> f32 {
    if let Some(bytes) = actual_bytes {
        if bytes > 0 {
            let gb = bytes as f64 / BYTES_PER_GB;
            let est = (gb / 0.65) as f32;
            if est > 0.3 && est < 200.0 {
                return (est * 10.0).round() / 10.0;
            }
        }
    }

    let lower = model_name.to_lowercase();
    let candidates = [
        ("70b", 70.0),
        ("32b", 32.0),
        ("27b", 27.0),
        ("14b", 14.0),
        ("8b", 8.0),
        ("7b", 7.0),
        ("4b", 4.0),
        ("3b", 3.0),
        ("1.5b", 1.5),
        ("1b", 1.0),
        ("0.5b", 0.5),
    ];

    for (needle, size) in candidates {
        if contains_param_tag(&lower, needle) {
            return size;
        }
    }

    7.0
}

/// Вычисляет безопасное количество потоков CPU с учётом логических ядер Windows 11,
/// параллельно загруженных моделей и степени GPU-оффлоада.
pub fn compute_optimal_threads(active_models_count: usize, high_vram_offload: bool) -> u32 {
    let logical_cores = thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(8);

    let mut base = logical_cores.saturating_sub(2).max(2);

    if high_vram_offload {
        base = base.min(8);
    }

    if active_models_count > 1 {
        base = (base / active_models_count as u32).max(2);
    }

    base
}

/// Проверяет, похожа ли ошибка от Ollama на нехватку памяти / контекста / перегрузку при большом num_ctx.
pub fn is_likely_memory_or_ctx_error(err: &anyhow::Error) -> bool {
    let msg = format!("{:#}", err).to_lowercase();
    let mem_or_ctx_markers = ["out of memory", "cuda", "kv cache", "context", "memory"];
    let transient_overload_markers = ["500", "503", "timeout"];

    mem_or_ctx_markers.iter().any(|m| msg.contains(m))
        || transient_overload_markers.iter().any(|m| msg.contains(m))
}

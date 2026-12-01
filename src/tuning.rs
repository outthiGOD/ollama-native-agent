use crate::ollama::{ChatMessage, ModelOptions, OllamaClient, RunningModel, StreamStats};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::Instant;

const CALIBRATION_PATH: &str = "data/tuning/calibration.json";
const OVERRIDES_PATH: &str = "data/tuning/overrides.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaskProfile {
    Code,
    WebSearch,
    FileAnalysis,
    Chat,
}

impl TaskProfile {
    pub fn label(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::WebSearch => "web",
            Self::FileAnalysis => "files",
            Self::Chat => "chat",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "code" | "код" => Some(Self::Code),
            "web" | "поиск" => Some(Self::WebSearch),
            "files" | "file" | "файлы" | "анализ" => Some(Self::FileAnalysis),
            "chat" | "чат" => Some(Self::Chat),
            _ => None,
        }
    }
}

/// Детерминированные параметры для служебных фоновых вызовов (сжатие карточки,
/// классификация, переформулировка поисковых запросов).
pub fn utility_call_options() -> ModelOptions {
    ModelOptions {
        num_ctx: Some(4096),
        temperature: Some(0.12),
        repeat_penalty: Some(1.05),
        num_predict: Some(768),
        num_thread: Some(compute_optimal_threads(1, false)),
    }
}

/// Вычисляет безопасное количество потоков CPU с учётом логических ядер Windows 11,
/// параллельно загруженных моделей и степени GPU-оффлоада.
pub fn compute_optimal_threads(active_models_count: usize, high_vram_offload: bool) -> u32 {
    let logical_cores = thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(8);

    // Оставляем 2 потока под Windows 11 и интерфейс
    let mut base = logical_cores.saturating_sub(2).max(2);

    // Если модель почти полностью в VRAM, лишние CPU-потоки не ускоряют генерацию, а только греют CPU
    if high_vram_offload {
        base = base.min(8);
    }

    // При нескольких активных моделях/параллельных задачах делим потоки, чтобы избежать contention
    if active_models_count > 1 {
        base = (base / active_models_count as u32).max(2);
    }

    base
}

/// Описание инструмента для ленивой загрузки (Tool Pruning).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolSpec {
    pub name: &'static str,
    pub category: &'static str,
    pub max_output_chars: usize,
}

pub const ALL_TOOLS: &[ToolSpec] = &[
    ToolSpec {
        name: "fs_search",
        category: "files",
        max_output_chars: 4000,
    },
    ToolSpec {
        name: "fs_read",
        category: "files",
        max_output_chars: 8000,
    },
    ToolSpec {
        name: "fs_write",
        category: "files",
        max_output_chars: 2000,
    },
    ToolSpec {
        name: "web_search",
        category: "web",
        max_output_chars: 6000,
    },
];

/// Выбирает только те инструменты, которые реально нужны под текущий запрос и профиль (Tool Pruning),
/// чтобы не раздувать системный промпт неиспользуемыми схемами.
pub fn prune_tools_for_turn(profile: TaskProfile, prompt_text: &str) -> Vec<ToolSpec> {
    let lower = prompt_text.to_lowercase();
    match profile {
        TaskProfile::Chat => Vec::new(),
        TaskProfile::WebSearch => ALL_TOOLS
            .iter()
            .copied()
            .filter(|t| t.category == "web")
            .collect(),
        TaskProfile::FileAnalysis => ALL_TOOLS
            .iter()
            .copied()
            .filter(|t| t.name == "fs_search" || t.name == "fs_read")
            .collect(),
        TaskProfile::Code => {
            let touches_disk = lower.contains("файл")
                || lower.contains("проект")
                || lower.contains("папк")
                || lower.contains("прочитай")
                || lower.contains("сохрани");
            if touches_disk {
                ALL_TOOLS
                    .iter()
                    .copied()
                    .filter(|t| t.category == "files")
                    .collect()
            } else {
                Vec::new()
            }
        }
    }
}

/// Жёстко ограничивает объём вывода инструмента перед попаданием в контекст модели,
/// сохраняя начало и хвост вывода.
pub fn truncate_tool_output(raw: &str, max_chars: usize) -> String {
    let total_chars = raw.chars().count();
    if total_chars <= max_chars || max_chars < 120 {
        return raw.to_string();
    }

    let head_len = (max_chars as f64 * 0.70) as usize;
    let tail_len = max_chars.saturating_sub(head_len + 80);

    let head: String = raw.chars().take(head_len).collect();
    let tail: String = raw
        .chars()
        .rev()
        .take(tail_len)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    let omitted = total_chars.saturating_sub(head_len + tail_len);
    format!(
        "{}\n\n... [вывод инструмента усечён на {} симв. для защиты контекста] ...\n\n{}",
        head, omitted, tail
    )
}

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

        let vram_used_mb = total_vram_bytes / (1024 * 1024);
        let host_ram_used_by_ollama_mb =
            total_model_bytes.saturating_sub(total_vram_bytes) / (1024 * 1024);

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
        if ok == 0 {
            return None;
        }

        Some((
            status.ull_total_phys / (1024 * 1024),
            status.ull_avail_phys / (1024 * 1024),
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCalibration {
    pub model_name: String,
    pub short_tok_per_sec: f64,
    pub long_tok_per_sec: f64,
    pub prompt_tok_per_sec: f64,
    #[serde(default)]
    pub live_ema_tok_per_sec: Option<f64>,
    #[serde(default)]
    pub observed_turns: u64,
    pub recommended_max_ctx: u32,
    pub predict_scale: f32,
    pub calibrated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CalibrationStore {
    pub models: HashMap<String, ModelCalibration>,
}

impl CalibrationStore {
    pub fn load_or_init() -> Self {
        let path = PathBuf::from(CALIBRATION_PATH);
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(store) = serde_json::from_str::<Self>(&raw) {
                return store;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<()> {
        let path = PathBuf::from(CALIBRATION_PATH);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Не удалось создать директорию калибровки: {}", parent.display())
            })?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(&path, json)
            .with_context(|| format!("Не удалось записать файл калибровки: {}", path.display()))?;
        Ok(())
    }

    /// Обновляет фактическую скорость модели по результатам обычного хода в чате (EMA с защитой от выбросов).
    pub fn observe_turn_performance(
        &mut self,
        model_name: &str,
        stats: &StreamStats,
        model_sizes_bytes: &HashMap<String, u64>,
    ) -> Result<Option<f64>> {
        let (Some(tokens), Some(eval_ns)) = (stats.completion_tokens, stats.eval_duration_ns) else {
            return Ok(None);
        };

        // Отфильтровываем слишком короткие ответы и некорректные тайминги
        if tokens < 16 || eval_ns < 50_000_000 {
            return Ok(None);
        }

        let measured_tps = tokens as f64 / (eval_ns as f64 / 1_000_000_000.0);
        if !(0.5..=500.0).contains(&measured_tps) {
            return Ok(None);
        }

        let mem = SystemMemoryInfo::detect(&[]);
        let bill = estimate_model_billions(model_name, model_sizes_bytes.get(model_name).copied());
        let alpha = 0.25;

        let entry = self
            .models
            .entry(model_name.to_string())
            .or_insert_with(|| ModelCalibration {
                model_name: model_name.to_string(),
                short_tok_per_sec: measured_tps,
                long_tok_per_sec: measured_tps,
                prompt_tok_per_sec: 0.0,
                live_ema_tok_per_sec: Some(measured_tps),
                observed_turns: 0,
                recommended_max_ctx: 8192,
                predict_scale: 1.0,
                calibrated_at: Utc::now(),
            });

        let prev_ema = entry.live_ema_tok_per_sec.unwrap_or(entry.long_tok_per_sec);
        let new_ema = prev_ema * (1.0 - alpha) + measured_tps * alpha;
        entry.live_ema_tok_per_sec = Some(new_ema);
        entry.observed_turns += 1;
        entry.calibrated_at = Utc::now();

        if let (Some(p_tok), Some(p_ns)) = (stats.prompt_tokens, stats.prompt_eval_duration_ns) {
            if p_tok >= 32 && p_ns >= 20_000_000 {
                let p_tps = p_tok as f64 / (p_ns as f64 / 1_000_000_000.0);
                if (1.0..=5000.0).contains(&p_tps) {
                    entry.prompt_tok_per_sec = if entry.prompt_tok_per_sec <= 0.0 {
                        p_tps
                    } else {
                        entry.prompt_tok_per_sec * 0.75 + p_tps * 0.25
                    };
                }
            }
        }

        let effective_tps = new_ema.min(entry.long_tok_per_sec.max(new_ema * 0.8));
        entry.recommended_max_ctx = if effective_tps < 6.0 || mem.avail_mb < 4500 || bill >= 24.0 {
            4096
        } else if effective_tps < 14.0 || mem.avail_mb < 8500 || bill >= 12.0 {
            8192
        } else if mem.avail_mb < 16000 {
            16384
        } else {
            24576
        };

        entry.predict_scale = if effective_tps < 6.0 {
            0.75
        } else if effective_tps < 14.0 {
            0.90
        } else if effective_tps >= 35.0 {
            1.15
        } else {
            1.0
        };

        let ret = Some(new_ema);
        self.save()?;
        Ok(ret)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProfileOverride {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_predict: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OverrideStore {
    pub per_model_profile: HashMap<String, ProfileOverride>,
    pub per_profile: HashMap<String, ProfileOverride>,
}

impl OverrideStore {
    pub fn load_or_init() -> Self {
        let path = PathBuf::from(OVERRIDES_PATH);
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(store) = serde_json::from_str::<Self>(&raw) {
                return store;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<()> {
        let path = PathBuf::from(OVERRIDES_PATH);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Не удалось создать директорию переопределений: {}",
                    parent.display()
                )
            })?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(&path, json).with_context(|| {
            format!(
                "Не удалось записать файл переопределений: {}",
                path.display()
            )
        })?;
        Ok(())
    }

    pub fn set_override(
        &mut self,
        model_name: Option<&str>,
        profile: TaskProfile,
        ov: ProfileOverride,
    ) -> Result<()> {
        match model_name {
            Some(m) => {
                let key = format!("{}::{}", m, profile.label());
                self.per_model_profile.insert(key, ov);
            }
            None => {
                self.per_profile.insert(profile.label().to_string(), ov);
            }
        }
        self.save()
    }

    pub fn clear_override(&mut self, model_name: Option<&str>, profile: Option<TaskProfile>) -> Result<usize> {
        let mut removed = 0;
        match (model_name, profile) {
            (Some(m), Some(p)) => {
                let key = format!("{}::{}", m, p.label());
                if self.per_model_profile.remove(&key).is_some() {
                    removed += 1;
                }
            }
            (Some(m), None) => {
                let prefix = format!("{}::", m);
                let keys: Vec<String> = self
                    .per_model_profile
                    .keys()
                    .filter(|k| k.starts_with(&prefix))
                    .cloned()
                    .collect();
                for k in keys {
                    if self.per_model_profile.remove(&k).is_some() {
                        removed += 1;
                    }
                }
            }
            (None, Some(p)) => {
                if self.per_profile.remove(p.label()).is_some() {
                    removed += 1;
                }
            }
            (None, None) => {
                removed += self.per_model_profile.len() + self.per_profile.len();
                self.per_model_profile.clear();
                self.per_profile.clear();
            }
        }

        if removed > 0 {
            self.save()?;
        }
        Ok(removed)
    }

    pub fn effective_for(&self, model_name: &str, profile: TaskProfile) -> Option<ProfileOverride> {
        let model_key = format!("{}::{}", model_name, profile.label());
        let base_prof = self.per_profile.get(profile.label()).cloned();
        let specific = self.per_model_profile.get(&model_key).cloned();

        match (base_prof, specific) {
            (None, None) => None,
            (Some(b), None) => Some(b),
            (None, Some(s)) => Some(s),
            (Some(b), Some(s)) => Some(ProfileOverride {
                num_ctx: s.num_ctx.or(b.num_ctx),
                temperature: s.temperature.or(b.temperature),
                num_predict: s.num_predict.or(b.num_predict),
            }),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TurnTuningPlan {
    pub profile: TaskProfile,
    pub options: ModelOptions,
    pub keep_alive: String,
    pub memory_info: SystemMemoryInfo,
    pub estimated_model_billions: f32,
    pub actual_model_mb: Option<u64>,
    pub used_calibration: bool,
    pub used_override: bool,
    pub pruned_tools: Vec<ToolSpec>,
    pub kv_tip: Option<&'static str>,
}

/// Оценивает примерный размер модели в миллиардах параметров по имени/тегу и/или байтам из /api/tags.
pub fn estimate_model_billions(model_name: &str, actual_bytes: Option<u64>) -> f32 {
    if let Some(bytes) = actual_bytes {
        if bytes > 0 {
            let gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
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
    ];

    for (needle, size) in candidates {
        if lower.contains(needle) {
            return size;
        }
    }

    7.0
}

fn has_code_or_file_extension(lower: &str) -> bool {
    let extensions = [
        ".rs", ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".c", ".cpp", ".cc", ".h", ".hpp",
        ".cs", ".java", ".kt", ".swift", ".rb", ".php", ".html", ".htm", ".css", ".scss",
        ".sql", ".json", ".yaml", ".yml", ".toml", ".xml", ".ini", ".cfg", ".conf", ".env",
        ".sh", ".bash", ".zsh", ".ps1", ".psm1", ".bat", ".cmd", ".md", ".txt", ".dockerfile",
    ];

    for ext in extensions {
        if let Some(pos) = lower.find(ext) {
            let after = lower[pos + ext.len()..].chars().next();
            let valid_end = match after {
                None => true,
                Some(ch) => !ch.is_alphanumeric() && ch != '_',
            };
            if valid_end {
                return true;
            }
        }
    }

    false
}

fn asks_for_code_or_artifact_file(lower: &str) -> bool {
    let direct_code_tokens = [
        "код", "code", "скрипт", "script", "функц", "класс", "компонент",
        "верстк", "вёрстк", "html", "css", "json", "sql", "regex", "регулярк",
    ];
    if direct_code_tokens.iter().any(|t| lower.contains(t)) {
        return true;
    }

    let code_phrases = [
        "напиши код", "написать код", "код на ", "код для ", "напиши на ", "написать на ",
        "сделай скрипт", "напиши скрипт", "написать скрипт", "напиши функцию", "написать функцию",
        "напиши класс", "написать класс", "напиши программу", "написать программу",
        "напиши запрос", "sql запрос", "регулярное выражение", "компонент",
        "исправь код", "поправь код", "допиши код", "рефактор", "оптимизируй код",
        "напиши конфиг", "сделай конфиг", "напиши файл", "создай файл", "сгенерируй файл",
        "выведи полностью", "недописал", "допиши", "write code", "write a script",
        "create a file", "write a file", "implement ",
    ];

    if code_phrases.iter().any(|p| lower.contains(p)) {
        return true;
    }

    let languages = [
        "python", "питон", "javascript", "тайпскрипт", "typescript", "golang", "c++", "c#",
        "java", "kotlin", "swift", "bash", "powershell", "rust",
    ];
    let action_verbs = [
        "напиш", "сдела", "созда", "сгенер", "исправ", "поправ", "допиш", "перепиш",
        "дай", "покаж", "вывед", "привед", "скин",
    ];

    let has_lang = languages.iter().any(|l| lower.contains(l));
    let has_verb = action_verbs.iter().any(|v| lower.contains(v));
    if has_lang && has_verb {
        return true;
    }

    let file_words = ["файл", "файла", "файлу", "файлом", "модуль", "конфиг"];
    if file_words.iter().any(|f| lower.contains(f)) && has_verb {
        return true;
    }

    has_code_or_file_extension(lower)
}

fn asks_for_web_search(lower: &str) -> bool {
    let web_markers = [
        "найди в интернете", "поищи в интернете", "поиск в интернете", "загугли", "погугли",
        "найди инфу", "найди информацию", "актуальн", "последние новости", "новости",
        "что нового", "какая версия", "последняя версия", "релиз", "документация",
        "источник", "источники", "ссылк", "проверь в сети", "в сети", "в вебе", "web search",
        "search online", "look up", "курс ", "цена ", "расписание", "погода",
    ];

    web_markers.iter().any(|m| lower.contains(m))
}

fn asks_for_file_analysis(lower: &str) -> bool {
    let analysis_markers = [
        "проанализируй", "анализ файл", "разбери файл", "прочитай файл", "содержимое файл",
        "структура проект", "структура папк", "обзор папк", "обзор проект", "логи", "лог ",
        "csv", "xlsx", "pdf", "сравни файл", "сравни верси", "найди в файлах", "поиск по файлам",
        "что в файле", "что в папке", "проверь файл", "парсинг", "распарси",
    ];

    analysis_markers.iter().any(|m| lower.contains(m))
}

/// Проверяет, просит ли пользователь продолжить предыдущий ответ/код/файл.
pub fn is_continuation_request(prompt_text: &str) -> bool {
    let lower = prompt_text.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }

    let exact_or_prefix = [
        "продолжай",
        "продолжи",
        "дальше",
        "допиши",
        "доделай",
        "недописал",
        "не дописал",
        "остановился",
        "continue",
        "go on",
        "keep going",
    ];

    if exact_or_prefix
        .iter()
        .any(|p| lower == *p || lower.starts_with(p))
    {
        return true;
    }

    lower.contains("продолжи с ")
        || lower.contains("продолжай с ")
        || lower.contains("с этой строки")
        || lower.contains("с этого места")
}

/// Формирует усиленный текст запроса для продолжения с сохранением контекста/якоря обрыва.
pub fn build_continuation_prompt(raw_prompt: &str, last_assistant_tail: Option<&str>) -> String {
    let trimmed = raw_prompt.trim();
    let lower = trimmed.to_lowercase();

    let anchor = if let Some(pos) = lower.find("продолжи с этой строки") {
        trimmed[pos + "продолжи с этой строки".len()..].trim()
    } else if let Some(pos) = lower.find("продолжи с этого места") {
        trimmed[pos + "продолжи с этого места".len()..].trim()
    } else if let Some(pos) = lower.find("продолжи с ") {
        trimmed[pos + "продолжи с ".len()..].trim()
    } else if let Some(pos) = lower.find("продолжай с ") {
        trimmed[pos + "продолжай с ".len()..].trim()
    } else {
        ""
    };

    if !anchor.is_empty() {
        format!(
            "Продолжи ровно с этого фрагмента/строки, не повторяя уже написанное выше:\n{}",
            anchor
        )
    } else if let Some(tail) = last_assistant_tail {
        let clean_tail: String = tail
            .chars()
            .rev()
            .take(240)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!(
            "Продолжи предыдущий ответ ровно с места остановки (конец прошлого фрагмента: `{}`), без повторов сначала.",
            clean_tail.replace('\n', " ")
        )
    } else {
        trimmed.to_string()
    }
}

/// Определяет профиль задачи с учётом роли предыдущего хода при запросах продолжения.
pub fn detect_task_profile_with_context(
    prompt_text: &str,
    last_profile: Option<TaskProfile>,
) -> TaskProfile {
    if is_continuation_request(prompt_text) {
        if let Some(prev) = last_profile {
            return prev;
        }
    }

    let lower = prompt_text.to_lowercase();

    if asks_for_code_or_artifact_file(&lower) {
        return TaskProfile::Code;
    }

    if asks_for_web_search(&lower) {
        return TaskProfile::WebSearch;
    }

    if asks_for_file_analysis(&lower) {
        return TaskProfile::FileAnalysis;
    }

    TaskProfile::Chat
}

/// Точно определяет профиль задачи по текущему сообщению пользователя.
#[allow(dead_code)]
pub fn detect_task_profile(prompt_text: &str) -> TaskProfile {
    detect_task_profile_with_context(prompt_text, None)
}

fn round_up_ctx(val: u32) -> u32 {
    let step = 1024;
    val.div_ceil(step) * step
}

fn apply_ctx_hysteresis(
    prev_ctx: Option<u32>,
    candidate_ctx: u32,
    hard_max_ctx: u32,
    min_needed_ctx: u32,
) -> u32 {
    let Some(prev) = prev_ctx else {
        return candidate_ctx;
    };

    if prev < min_needed_ctx || prev > hard_max_ctx {
        return candidate_ctx;
    }

    let diff = prev.abs_diff(candidate_ctx);
    let threshold = (prev / 8).max(1024);
    if diff <= threshold {
        prev
    } else {
        candidate_ctx
    }
}

fn compute_num_predict(
    profile: TaskProfile,
    prompt_text: &str,
    ctx: u32,
    est_prompt_tokens: usize,
    mem: &SystemMemoryInfo,
    bill: f32,
    predict_scale: f32,
) -> i32 {
    let lower = prompt_text.to_lowercase();
    let prompt_chars = prompt_text.chars().count();
    let est_new_prompt_tokens = (prompt_chars as f64 / 3.5).ceil() as usize;
    let total_prompt_est = est_prompt_tokens.saturating_add(est_new_prompt_tokens);

    let wants_detailed = lower.contains("подробн")
        || lower.contains("полностью")
        || lower.contains("целиком")
        || lower.contains("пошагов")
        || lower.contains("детальн")
        || is_continuation_request(prompt_text)
        || prompt_chars > 1200;

    let is_short_casual = profile == TaskProfile::Chat
        && !wants_detailed
        && prompt_chars < 140
        && !lower.contains("расскажи")
        && !lower.contains("объясни")
        && !lower.contains("список");

    let mut target: i32 = match profile {
        TaskProfile::Code => {
            if wants_detailed || prompt_chars > 400 {
                6144
            } else {
                4096
            }
        }
        TaskProfile::FileAnalysis => {
            if wants_detailed || prompt_chars > 600 {
                4096
            } else {
                2560
            }
        }
        TaskProfile::WebSearch => {
            if wants_detailed {
                3072
            } else {
                1792
            }
        }
        TaskProfile::Chat => {
            if is_short_casual {
                1024
            } else if wants_detailed {
                2560
            } else {
                1792
            }
        }
    };

    target = ((target as f32) * predict_scale.clamp(0.5, 1.5)).round() as i32;

    let effective_pressure =
        mem.avail_mb < 4500 || bill >= 24.0 || mem.vram_share < 0.35 || mem.active_models_count > 1;
    let moderate_pressure = mem.avail_mb < 8500 || bill >= 12.0 || mem.vram_share < 0.70;

    let hardware_cap: i32 = if effective_pressure {
        2560
    } else if moderate_pressure {
        4096
    } else {
        8192
    };
    target = target.min(hardware_cap);

    let reserve_for_prompt = 512usize;
    let available_for_reply = (ctx as usize).saturating_sub(total_prompt_est.max(reserve_for_prompt));
    let safe_reply_budget = available_for_reply.clamp(256, 8192) as i32;

    target.min(safe_reply_budget)
}

#[allow(clippy::too_many_arguments)]
pub fn tune_for_turn_v2(
    model_name: &str,
    prompt_text: &str,
    current_context_tokens_est: usize,
    previous_ctx: Option<u32>,
    last_profile: Option<TaskProfile>,
    running_models: &[RunningModel],
    model_sizes_bytes: &HashMap<String, u64>,
    calibration: &CalibrationStore,
    overrides: &OverrideStore,
) -> TurnTuningPlan {
    let profile = detect_task_profile_with_context(prompt_text, last_profile);
    let mem = SystemMemoryInfo::detect(running_models);
    let actual_bytes = model_sizes_bytes.get(model_name).copied();
    let actual_model_mb = actual_bytes.map(|b| b / (1024 * 1024));
    let bill = estimate_model_billions(model_name, actual_bytes);
    let cal = calibration.models.get(model_name);
    let ov = overrides.effective_for(model_name, profile);
    let pruned_tools = prune_tools_for_turn(profile, prompt_text);

    let parallel_models = mem.active_models_count.max(1);
    let effective_pressure =
        mem.avail_mb < 4500 || bill >= 24.0 || mem.vram_share < 0.35 || parallel_models > 1;
    let moderate_pressure = mem.avail_mb < 8500 || bill >= 12.0 || mem.vram_share < 0.70;

    let mut base_cap: u32 = if effective_pressure {
        4096
    } else if moderate_pressure {
        8192
    } else if mem.avail_mb < 16000 {
        16384
    } else {
        24576
    };

    let mut hard_max_ctx: u32 = if effective_pressure {
        6144
    } else if moderate_pressure {
        12288
    } else {
        32768
    };

    let mut predict_scale = 1.0f32;
    if let Some(c) = cal {
        base_cap = base_cap.min(c.recommended_max_ctx);
        hard_max_ctx = hard_max_ctx.min(c.recommended_max_ctx.max(4096));
        predict_scale = c.predict_scale;
    }

    let prompt_tokens_est = (prompt_text.chars().count() as f64 / 3.5).ceil() as usize;
    let min_needed_ctx = ((current_context_tokens_est + prompt_tokens_est + 1536) as u32).max(2048);

    let mut candidate_ctx = base_cap;
    if min_needed_ctx > candidate_ctx {
        candidate_ctx = round_up_ctx(min_needed_ctx).min(hard_max_ctx);
    }
    candidate_ctx = candidate_ctx.max(2048);

    let mut ctx = apply_ctx_hysteresis(previous_ctx, candidate_ctx, hard_max_ctx, min_needed_ctx);

    let (mut temperature, repeat_penalty) = match profile {
        TaskProfile::Code => (0.18, 1.08),
        TaskProfile::WebSearch => (0.25, 1.07),
        TaskProfile::FileAnalysis => (0.25, 1.06),
        TaskProfile::Chat => (0.65, 1.05),
    };

    let mut num_predict = compute_num_predict(
        profile,
        prompt_text,
        ctx,
        current_context_tokens_est,
        &mem,
        bill,
        predict_scale,
    );

    let mut used_override = false;
    if let Some(o) = ov {
        if let Some(custom_ctx) = o.num_ctx {
            ctx = custom_ctx.clamp(1024, 65536);
            used_override = true;
        }
        if let Some(custom_temp) = o.temperature {
            temperature = custom_temp.clamp(0.0, 2.0);
            used_override = true;
        }
        if let Some(custom_pred) = o.num_predict {
            num_predict = custom_pred.clamp(64, 16384);
            used_override = true;
        }
    }

    let keep_alive = if effective_pressure {
        "2m".to_string()
    } else if moderate_pressure {
        "5m".to_string()
    } else {
        "15m".to_string()
    };

    let num_thread = compute_optimal_threads(parallel_models, mem.vram_share >= 0.85);

    let kv_tip = if ctx >= 12288 && (mem.vram_share < 0.85 || mem.avail_mb < 10000) {
        Some("При большом num_ctx на сервере Ollama полезно включить OLLAMA_FLASH_ATTENTION=1 и OLLAMA_KV_CACHE_TYPE=q8_0 для экономии памяти под KV-кэш.")
    } else {
        None
    };

    TurnTuningPlan {
        profile,
        options: ModelOptions {
            num_ctx: Some(ctx),
            temperature: Some(temperature),
            repeat_penalty: Some(repeat_penalty),
            num_predict: Some(num_predict),
            num_thread: Some(num_thread),
        },
        keep_alive,
        memory_info: mem,
        estimated_model_billions: bill,
        actual_model_mb,
        used_calibration: cal.is_some(),
        used_override,
        pruned_tools,
        kv_tip,
    }
}

pub fn is_likely_memory_or_ctx_error(err: &anyhow::Error) -> bool {
    let msg = format!("{:#}", err).to_lowercase();
    msg.contains("out of memory")
        || msg.contains("cuda")
        || msg.contains("kv cache")
        || msg.contains("context")
        || msg.contains("memory")
        || msg.contains("500")
        || msg.contains("503")
        || msg.contains("timeout")
}

pub async fn run_calibration(
    client: &OllamaClient,
    model_name: &str,
    model_sizes_bytes: &HashMap<String, u64>,
    calibration_store: &mut CalibrationStore,
) -> Result<ModelCalibration> {
    let threads = compute_optimal_threads(1, false);
    let short_opts = ModelOptions {
        num_ctx: Some(4096),
        temperature: Some(0.2),
        repeat_penalty: Some(1.05),
        num_predict: Some(128),
        num_thread: Some(threads),
    };
    let short_msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: "Ответь кратко в 3 пунктах: чем полезен локальный AI-ассистент на Rust?".to_string(),
    }];

    let t0 = Instant::now();
    let (_, stats_short) = client
        .chat_stream_with_tuning(model_name, &short_msgs, Some(&short_opts), Some("10m"), |_| Ok(()))
        .await?;
    let elapsed_short = t0.elapsed().as_secs_f64().max(0.001);
    let short_tokens = stats_short.completion_tokens.unwrap_or(64).max(1) as f64;
    let short_tok_per_sec = if let Some(ns) = stats_short.eval_duration_ns {
        if ns > 0 {
            short_tokens / (ns as f64 / 1_000_000_000.0)
        } else {
            short_tokens / elapsed_short
        }
    } else {
        short_tokens / elapsed_short
    };

    let long_opts = ModelOptions {
        num_ctx: Some(8192),
        temperature: Some(0.2),
        repeat_penalty: Some(1.08),
        num_predict: Some(256),
        num_thread: Some(threads),
    };
    let long_msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: format!(
            "Проанализируй этот фрагмент лога и напиши краткий разбор ошибок:\n{}",
            "2026-12-01 INFO worker tick ok; WARN latency=420ms; ERR timeout retry=1\n".repeat(55)
        ),
    }];

    let t1 = Instant::now();
    let (_, stats_long) = client
        .chat_stream_with_tuning(model_name, &long_msgs, Some(&long_opts), Some("10m"), |_| Ok(()))
        .await?;
    let elapsed_long = t1.elapsed().as_secs_f64().max(0.001);
    let long_tokens = stats_long.completion_tokens.unwrap_or(128).max(1) as f64;
    let long_tok_per_sec = if let Some(ns) = stats_long.eval_duration_ns {
        if ns > 0 {
            long_tokens / (ns as f64 / 1_000_000_000.0)
        } else {
            long_tokens / elapsed_long
        }
    } else {
        long_tokens / elapsed_long
    };

    let prompt_tokens = stats_long.prompt_tokens.unwrap_or(0) as f64;
    let prompt_tok_per_sec = if prompt_tokens > 0.0 {
        if let Some(p_ns) = stats_long.prompt_eval_duration_ns {
            if p_ns > 0 {
                prompt_tokens / (p_ns as f64 / 1_000_000_000.0)
            } else {
                prompt_tokens / elapsed_long
            }
        } else {
            prompt_tokens / elapsed_long
        }
    } else {
        0.0
    };

    let mem = SystemMemoryInfo::detect(&[]);
    let bill = estimate_model_billions(model_name, model_sizes_bytes.get(model_name).copied());

    let recommended_max_ctx: u32 = if long_tok_per_sec < 6.0 || mem.avail_mb < 4500 || bill >= 24.0 {
        4096
    } else if long_tok_per_sec < 14.0 || mem.avail_mb < 8500 || bill >= 12.0 {
        8192
    } else if mem.avail_mb < 16000 {
        16384
    } else {
        24576
    };

    let predict_scale: f32 = if long_tok_per_sec < 6.0 {
        0.75
    } else if long_tok_per_sec < 14.0 {
        0.90
    } else if short_tok_per_sec >= 35.0 {
        1.15
    } else {
        1.0
    };

    let record = ModelCalibration {
        model_name: model_name.to_string(),
        short_tok_per_sec,
        long_tok_per_sec,
        prompt_tok_per_sec,
        live_ema_tok_per_sec: Some(long_tok_per_sec),
        observed_turns: 0,
        recommended_max_ctx,
        predict_scale,
        calibrated_at: Utc::now(),
    };

    calibration_store
        .models
        .insert(model_name.to_string(), record.clone());
    calibration_store.save()?;

    Ok(record)
}
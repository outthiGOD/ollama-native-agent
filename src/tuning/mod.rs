pub mod calibration;
pub mod hardware;
pub mod overrides;
pub mod profile;
pub mod tools;

pub use calibration::{run_calibration, CalibrationStore};
pub use hardware::{
    compute_optimal_threads, estimate_model_billions, is_likely_memory_or_ctx_error,
    SystemMemoryInfo,
};
pub use overrides::{OverrideStore, ProfileOverride};
pub use profile::{
    apply_ctx_hysteresis, build_continuation_prompt, compute_num_predict,
    detect_task_profile_with_context, is_continuation_request, round_up_ctx, TaskProfile,
};
pub use tools::{prune_tools_for_turn, ToolSpec};

#[allow(unused_imports)]
pub use calibration::ModelCalibration;
#[allow(unused_imports)]
pub use profile::detect_task_profile;
#[allow(unused_imports)]
pub use tools::{truncate_tool_output, ALL_TOOLS};

use crate::ollama::{ModelOptions, RunningModel};
use std::collections::HashMap;

const BYTES_PER_MB: u64 = 1024 * 1024;
const CHARS_PER_TOKEN_EST: f64 = 3.5;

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

enum PressureLevel {
    High,
    Moderate,
    Low,
}

impl PressureLevel {
    fn detect(mem: &SystemMemoryInfo, bill: f32, parallel_models: usize) -> Self {
        let high =
            mem.avail_mb < 4500 || bill >= 24.0 || mem.vram_share < 0.35 || parallel_models > 1;
        if high {
            return Self::High;
        }

        let moderate = mem.avail_mb < 8500 || bill >= 12.0 || mem.vram_share < 0.70;
        if moderate {
            Self::Moderate
        } else {
            Self::Low
        }
    }

    fn base_cap(&self, avail_mb: u64) -> u32 {
        match self {
            Self::High => 4096,
            Self::Moderate => 8192,
            Self::Low if avail_mb < 16000 => 16384,
            Self::Low => 24576,
        }
    }

    fn hard_max_ctx(&self) -> u32 {
        match self {
            Self::High => 6144,
            Self::Moderate => 12288,
            Self::Low => 32768,
        }
    }

    fn keep_alive(&self) -> &'static str {
        match self {
            Self::High => "2m",
            Self::Moderate => "5m",
            Self::Low => "15m",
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

fn default_profile_params(profile: TaskProfile) -> (f32, f32) {
    match profile {
        TaskProfile::Code => (0.18, 1.08),
        TaskProfile::WebSearch => (0.25, 1.07),
        TaskProfile::FileAnalysis => (0.25, 1.06),
        TaskProfile::Chat => (0.65, 1.05),
    }
}

fn resolve_ctx(
    pressure: &PressureLevel,
    mem: &SystemMemoryInfo,
    cal: Option<&ModelCalibration>,
    prompt_text: &str,
    current_context_tokens_est: usize,
    previous_ctx: Option<u32>,
) -> (u32, f32) {
    let mut base_cap = pressure.base_cap(mem.avail_mb);
    let mut hard_max_ctx = pressure.hard_max_ctx();
    let mut predict_scale = 1.0f32;

    if let Some(c) = cal {
        base_cap = base_cap.min(c.recommended_max_ctx);
        hard_max_ctx = hard_max_ctx.min(c.recommended_max_ctx.max(4096));
        predict_scale = c.predict_scale;
    }

    let prompt_tokens_est =
        (prompt_text.chars().count() as f64 / CHARS_PER_TOKEN_EST).ceil() as usize;
    let min_needed_ctx = ((current_context_tokens_est + prompt_tokens_est + 1536) as u32).max(2048);

    let mut candidate_ctx = base_cap;
    if min_needed_ctx > candidate_ctx {
        candidate_ctx = round_up_ctx(min_needed_ctx).min(hard_max_ctx);
    }
    candidate_ctx = candidate_ctx.max(2048);

    let ctx = apply_ctx_hysteresis(previous_ctx, candidate_ctx, hard_max_ctx, min_needed_ctx);
    (ctx, predict_scale)
}

fn apply_overrides(
    ov: Option<&ProfileOverride>,
    ctx: &mut u32,
    temperature: &mut f32,
    num_predict: &mut i32,
) -> bool {
    let mut used_override = false;
    if let Some(o) = ov {
        if let Some(custom_ctx) = o.num_ctx {
            *ctx = custom_ctx.clamp(1024, 65536);
            used_override = true;
        }
        if let Some(custom_temp) = o.temperature {
            *temperature = custom_temp.clamp(0.0, 2.0);
            used_override = true;
        }
        if let Some(custom_pred) = o.num_predict {
            *num_predict = custom_pred.clamp(64, 16384);
            used_override = true;
        }
    }
    used_override
}

fn kv_cache_tip(ctx: u32, mem: &SystemMemoryInfo) -> Option<&'static str> {
    if ctx >= 12288 && (mem.vram_share < 0.85 || mem.avail_mb < 10000) {
        Some("При большом num_ctx на сервере Ollama полезно включить OLLAMA_FLASH_ATTENTION=1 и OLLAMA_KV_CACHE_TYPE=q8_0 для экономии памяти под KV-кэш.")
    } else {
        None
    }
}

/// Подбирает параметры генерации под конкретное сообщение, текущую загрузку контекста,
/// модель, RAM/VRAM, размер весов, гистерезис, калибровку и переопределения.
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
    let actual_model_mb = actual_bytes.map(|b| b / BYTES_PER_MB);
    let bill = estimate_model_billions(model_name, actual_bytes);
    let cal = calibration.models.get(model_name);
    let ov = overrides.effective_for(model_name, profile);
    let pruned_tools = prune_tools_for_turn(profile, prompt_text);

    let parallel_models = mem.active_models_count.max(1);
    let pressure = PressureLevel::detect(&mem, bill, parallel_models);

    let (mut ctx, predict_scale) = resolve_ctx(
        &pressure,
        &mem,
        cal,
        prompt_text,
        current_context_tokens_est,
        previous_ctx,
    );

    let (mut temperature, repeat_penalty) = default_profile_params(profile);

    let mut num_predict = compute_num_predict(
        profile,
        prompt_text,
        ctx,
        current_context_tokens_est,
        &mem,
        bill,
        predict_scale,
    );

    let used_override = apply_overrides(ov, &mut ctx, &mut temperature, &mut num_predict);
    let keep_alive = pressure.keep_alive().to_string();
    let num_thread = compute_optimal_threads(parallel_models, mem.vram_share >= 0.85);
    let kv_tip = kv_cache_tip(ctx, &mem);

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

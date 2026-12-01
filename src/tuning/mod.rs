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

use super::hardware::SystemMemoryInfo;
use crate::lexicons::profile::{
    ANCHOR_PREFIXES, ARTIFACT_NOUNS, CODE_ACTION_VERBS, CODE_EXTENSIONS, CODE_PHRASES,
    CONTINUATION_PREFIXES, DETAILED_RESPONSE_MARKERS, DIRECT_CODE_TOKENS, FILE_ANALYSIS_MARKERS,
    PROGRAMMING_LANGUAGES, SHORT_CHAT_EXCLUDED_MARKERS, WEB_MARKERS,
};
use serde::{Deserialize, Serialize};

const CHARS_PER_TOKEN: f64 = 3.5;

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

fn has_code_or_file_extension(lower: &str) -> bool {
    for ext in CODE_EXTENSIONS {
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

fn has_explicit_code_markers(lower: &str) -> bool {
    DIRECT_CODE_TOKENS.iter().any(|t| lower.contains(t))
        || CODE_PHRASES.iter().any(|p| lower.contains(p))
}

fn has_action_with_target(lower: &str, targets: &[&str]) -> bool {
    targets.iter().any(|t| lower.contains(t)) && CODE_ACTION_VERBS.iter().any(|v| lower.contains(v))
}

fn asks_for_code_or_artifact_file(lower: &str) -> bool {
    has_explicit_code_markers(lower)
        || has_action_with_target(lower, PROGRAMMING_LANGUAGES)
        || has_action_with_target(lower, ARTIFACT_NOUNS)
        || has_code_or_file_extension(lower)
}

fn asks_for_web_search(lower: &str) -> bool {
    WEB_MARKERS.iter().any(|m| lower.contains(m))
}

fn asks_for_file_analysis(lower: &str) -> bool {
    FILE_ANALYSIS_MARKERS.iter().any(|m| lower.contains(m))
}

/// Проверяет, просит ли пользователь продолжить предыдущий ответ/код/файл.
pub fn is_continuation_request(prompt_text: &str) -> bool {
    let lower = prompt_text.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }

    if CONTINUATION_PREFIXES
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

fn extract_continuation_anchor<'a>(trimmed: &'a str, lower: &str) -> &'a str {
    for prefix in ANCHOR_PREFIXES {
        if let Some(pos) = lower.find(prefix) {
            let start = pos + prefix.len();
            if start <= trimmed.len() {
                return trimmed[start..].trim();
            }
        }
    }
    ""
}

/// Формирует усиленный текст запроса для продолжения с сохранением контекста/якоря обрыва.
pub fn build_continuation_prompt(raw_prompt: &str, last_assistant_tail: Option<&str>) -> String {
    let trimmed = raw_prompt.trim();
    let lower = trimmed.to_lowercase();
    let anchor = extract_continuation_anchor(trimmed, &lower);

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

#[allow(dead_code)]
pub fn detect_task_profile(prompt_text: &str) -> TaskProfile {
    detect_task_profile_with_context(prompt_text, None)
}

pub fn round_up_ctx(val: u32) -> u32 {
    let step = 1024;
    val.div_ceil(step) * step
}

pub fn apply_ctx_hysteresis(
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

fn hardware_predict_cap(mem: &SystemMemoryInfo, bill: f32) -> i32 {
    let effective_pressure =
        mem.avail_mb < 4500 || bill >= 24.0 || mem.vram_share < 0.35 || mem.active_models_count > 1;
    let moderate_pressure = mem.avail_mb < 8500 || bill >= 12.0 || mem.vram_share < 0.70;

    if effective_pressure {
        2560
    } else if moderate_pressure {
        4096
    } else {
        8192
    }
}

pub fn compute_num_predict(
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
    let est_new_prompt_tokens = (prompt_chars as f64 / CHARS_PER_TOKEN).ceil() as usize;
    let total_prompt_est = est_prompt_tokens.saturating_add(est_new_prompt_tokens);

    let wants_detailed = DETAILED_RESPONSE_MARKERS.iter().any(|m| lower.contains(m))
        || is_continuation_request(prompt_text)
        || prompt_chars > 1200;

    let is_short_casual = profile == TaskProfile::Chat
        && !wants_detailed
        && prompt_chars < 140
        && !SHORT_CHAT_EXCLUDED_MARKERS
            .iter()
            .any(|m| lower.contains(m));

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
    target = target.min(hardware_predict_cap(mem, bill));

    let reserve_for_prompt = 512usize;
    let available_for_reply =
        (ctx as usize).saturating_sub(total_prompt_est.max(reserve_for_prompt));
    let safe_reply_budget = available_for_reply.clamp(256, 8192) as i32;

    target.min(safe_reply_budget)
}

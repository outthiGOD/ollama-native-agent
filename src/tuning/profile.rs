use super::hardware::SystemMemoryInfo;
use serde::{Deserialize, Serialize};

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
    let extensions = [
        ".rs",
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".go",
        ".c",
        ".cpp",
        ".cc",
        ".h",
        ".hpp",
        ".cs",
        ".java",
        ".kt",
        ".swift",
        ".rb",
        ".php",
        ".html",
        ".htm",
        ".css",
        ".scss",
        ".sql",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".xml",
        ".ini",
        ".cfg",
        ".conf",
        ".env",
        ".sh",
        ".bash",
        ".zsh",
        ".ps1",
        ".psm1",
        ".bat",
        ".cmd",
        ".md",
        ".txt",
        ".dockerfile",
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
        "код",
        "code",
        "скрипт",
        "script",
        "функц",
        "класс",
        "компонент",
        "верстк",
        "вёрстк",
        "html",
        "css",
        "json",
        "sql",
        "regex",
        "регулярк",
    ];
    if direct_code_tokens.iter().any(|t| lower.contains(t)) {
        return true;
    }

    let code_phrases = [
        "напиши код",
        "написать код",
        "код на ",
        "код для ",
        "напиши на ",
        "написать на ",
        "сделай скрипт",
        "напиши скрипт",
        "написать скрипт",
        "напиши функцию",
        "написать функцию",
        "напиши класс",
        "написать класс",
        "напиши программу",
        "написать программу",
        "напиши запрос",
        "sql запрос",
        "регулярное выражение",
        "компонент",
        "исправь код",
        "поправь код",
        "допиши код",
        "рефактор",
        "оптимизируй код",
        "напиши конфиг",
        "сделай конфиг",
        "напиши файл",
        "создай файл",
        "сгенерируй файл",
        "выведи полностью",
        "недописал",
        "допиши",
        "write code",
        "write a script",
        "create a file",
        "write a file",
        "implement ",
    ];

    if code_phrases.iter().any(|p| lower.contains(p)) {
        return true;
    }

    let languages = [
        "python",
        "питон",
        "javascript",
        "тайпскрипт",
        "typescript",
        "golang",
        "c++",
        "c#",
        "java",
        "kotlin",
        "swift",
        "bash",
        "powershell",
        "rust",
    ];
    let action_verbs = [
        "напиш",
        "сдела",
        "созда",
        "сгенер",
        "исправ",
        "поправ",
        "допиш",
        "перепиш",
        "дай",
        "покаж",
        "вывед",
        "привед",
        "скин",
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
        "найди в интернете",
        "поищи в интернете",
        "поиск в интернете",
        "загугли",
        "погугли",
        "найди инфу",
        "найди информацию",
        "актуальн",
        "последние новости",
        "новости",
        "что нового",
        "какая версия",
        "последняя версия",
        "релиз",
        "документация",
        "источник",
        "источники",
        "ссылк",
        "проверь в сети",
        "в сети",
        "в вебе",
        "web search",
        "search online",
        "look up",
        "курс ",
        "цена ",
        "расписание",
        "погода",
    ];

    web_markers.iter().any(|m| lower.contains(m))
}

fn asks_for_file_analysis(lower: &str) -> bool {
    let analysis_markers = [
        "проанализируй",
        "анализ файл",
        "разбери файл",
        "прочитай файл",
        "содержимое файл",
        "структура проект",
        "структура папк",
        "обзор папк",
        "обзор проект",
        "логи",
        "лог ",
        "csv",
        "xlsx",
        "pdf",
        "сравни файл",
        "сравни верси",
        "найди в файлах",
        "поиск по файлам",
        "что в файле",
        "что в папке",
        "проверь файл",
        "парсинг",
        "распарси",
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
    let available_for_reply =
        (ctx as usize).saturating_sub(total_prompt_est.max(reserve_for_prompt));
    let safe_reply_budget = available_for_reply.clamp(256, 8192) as i32;

    target.min(safe_reply_budget)
}

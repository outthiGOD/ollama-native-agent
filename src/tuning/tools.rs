use super::profile::TaskProfile;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolSpec {
    pub name: &'static str,
    pub category: &'static str,
    pub max_output_chars: usize,
}

#[allow(dead_code)]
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

/// Выбирает только те инструменты, которые реально нужны под текущий запрос и профиль (Tool Pruning).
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
#[allow(dead_code)]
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

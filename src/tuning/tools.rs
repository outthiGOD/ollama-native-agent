use super::profile::TaskProfile;
use crate::lexicons::tools::DISK_TOUCH_MARKERS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolRisk {
    ReadOnly,
    Mutating,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolSpec {
    pub name: &'static str,
    pub category: &'static str,
    pub risk: ToolRisk,
    pub max_output_chars: usize,
}

#[allow(dead_code)]
impl ToolSpec {
    pub const fn requires_confirmation(self) -> bool {
        matches!(self.risk, ToolRisk::Mutating)
    }
}

pub const ALL_TOOLS: &[ToolSpec] = &[
    ToolSpec {
        name: "fs_tree",
        category: "files",
        risk: ToolRisk::ReadOnly,
        max_output_chars: 4000,
    },
    ToolSpec {
        name: "fs_search",
        category: "files",
        risk: ToolRisk::ReadOnly,
        max_output_chars: 4000,
    },
    ToolSpec {
        name: "fs_grep",
        category: "files",
        risk: ToolRisk::ReadOnly,
        max_output_chars: 6000,
    },
    ToolSpec {
        name: "fs_stat",
        category: "files",
        risk: ToolRisk::ReadOnly,
        max_output_chars: 2000,
    },
    ToolSpec {
        name: "fs_read",
        category: "files",
        risk: ToolRisk::ReadOnly,
        max_output_chars: 8000,
    },
    ToolSpec {
        name: "fs_write",
        category: "files",
        risk: ToolRisk::Mutating,
        max_output_chars: 2000,
    },
    ToolSpec {
        name: "web_search",
        category: "web",
        risk: ToolRisk::ReadOnly,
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
            .filter(|t| t.risk == ToolRisk::ReadOnly && t.category == "files")
            .collect(),
        TaskProfile::Code => {
            let touches_disk = DISK_TOUCH_MARKERS.iter().any(|m| lower.contains(m));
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

fn take_tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let total = s.chars().count();
    let skip = total.saturating_sub(max_chars);
    s.chars().skip(skip).collect()
}

/// Жёстко ограничивает объём вывода инструмента перед попаданием в контекст модели,
/// сохраняя начало и хвост вывода.
pub fn truncate_tool_output(raw: &str, max_chars: usize) -> String {
    let total_chars = raw.chars().count();
    if total_chars <= max_chars || max_chars < 120 {
        return raw.to_string();
    }

    let marker_overhead = 80usize.min(max_chars / 3);
    let usable = max_chars.saturating_sub(marker_overhead);
    let head_len = ((usable as f64) * 0.70).round() as usize;
    let tail_len = usable.saturating_sub(head_len);

    let head: String = raw.chars().take(head_len).collect();
    let tail = take_tail_chars(raw, tail_len);

    let omitted = total_chars.saturating_sub(head_len + tail_len);
    format!(
        "{}\n\n... [вывод инструмента усечён на {} симв. для защиты контекста] ...\n\n{}",
        head, omitted, tail
    )
}

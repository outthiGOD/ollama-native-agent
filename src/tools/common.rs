use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::time::UNIX_EPOCH;

pub const MAX_DISPLAY_LINE_CHARS: usize = 360;

pub fn parse_args<T: for<'de> Deserialize<'de> + Default>(args: &Value) -> Result<T> {
    if args.is_null() {
        return Ok(T::default());
    }
    serde_json::from_value::<T>(args.clone())
        .with_context(|| "Некорректный формат JSON-аргументов инструмента")
}

pub fn format_size_human(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{} Б", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{:.1} КБ", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} МБ", bytes as f64 / (1024.0 * 1024.0))
    }
}

pub fn format_mtime(meta: &fs::Metadata) -> String {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| format!("unix:{}", d.as_secs()))
        .unwrap_or_else(|| "unknown".to_string())
}

pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p_chars: Vec<char> = pattern.to_lowercase().chars().collect();
    let t_chars: Vec<char> = text.to_lowercase().chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);

    while ti < t_chars.len() {
        if pi < p_chars.len() && (p_chars[pi] == '?' || p_chars[pi] == t_chars[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p_chars.len() && p_chars[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }

    while pi < p_chars.len() && p_chars[pi] == '*' {
        pi += 1;
    }
    pi == p_chars.len()
}

pub fn matches_query(query: &str, rel_path: &str, file_name: &str) -> bool {
    let q = query.trim();
    if q.is_empty() || q == "*" {
        return true;
    }
    if q.contains('*') || q.contains('?') {
        wildcard_match(q, file_name) || wildcard_match(q, rel_path)
    } else {
        let ql = q.to_lowercase();
        file_name.to_lowercase().contains(&ql) || rel_path.to_lowercase().contains(&ql)
    }
}

pub fn matches_extension(ext_filter: Option<&str>, path: &Path) -> bool {
    let Some(raw_ext) = ext_filter else {
        return true;
    };
    let clean = raw_ext.trim().trim_start_matches('.').to_lowercase();
    if clean.is_empty() {
        return true;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase() == clean)
        .unwrap_or(false)
}

pub fn format_display_line(line: &str) -> String {
    let total = line.chars().count();
    if total <= MAX_DISPLAY_LINE_CHARS {
        return line.to_string();
    }
    let head: String = line.chars().take(MAX_DISPLAY_LINE_CHARS).collect();
    let extra = total.saturating_sub(MAX_DISPLAY_LINE_CHARS);
    format!("{} ...[+{} симв.]", head, extra)
}

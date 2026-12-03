use crate::tools::common::{format_mtime, format_size_human, parse_args};
use crate::tools::security::SandboxPolicy;
use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::time::{Duration, SystemTime};

#[derive(Debug, Deserialize, Default)]
struct StatArgs {
    path: Option<String>,
}

/// Инструмент `fs_stat`: метаданные файла или директории внутри песочницы.
pub fn tool_fs_stat(policy: &SandboxPolicy, args: &Value) -> Result<String> {
    let parsed: StatArgs = parse_args(args)?;
    let raw_path = parsed
        .path
        .as_deref()
        .ok_or_else(|| anyhow!("Параметр 'path' обязателен для fs_stat"))?;
    let resolved = policy.resolve_and_authorize(raw_path)?;

    if !resolved.exists() {
        return Ok(format!(
            "Путь: {}\nСуществует: нет (в пределах песочницы)",
            resolved.display()
        ));
    }

    let meta = fs::symlink_metadata(&resolved)
        .with_context(|| format!("Не удалось прочитать метаданные '{}'", resolved.display()))?;
    let kind = if meta.file_type().is_symlink() {
        "symlink"
    } else if meta.is_dir() {
        "directory"
    } else if meta.is_file() {
        "file"
    } else {
        "other"
    };

    let age_info = meta
        .modified()
        .ok()
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .map(|d: Duration| format!("{} сек. назад", d.as_secs()))
        .unwrap_or_else(|| "неизвестно".to_string());

    Ok(format!(
        "Путь: {}\nОтносительно корня: {}\nТип: {}\nРазмер: {} ({} байт)\nRead-only: {}\nИзменён: {} ({})",
        resolved.display(),
        policy.format_relative_to_roots(&resolved),
        kind,
        format_size_human(meta.len()),
        meta.len(),
        meta.permissions().readonly(),
        format_mtime(&meta),
        age_info
    ))
}

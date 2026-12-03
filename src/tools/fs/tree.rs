use crate::tools::common::{format_size_human, parse_args};
use crate::tools::security::{should_skip_dir, SandboxPolicy};
use anyhow::{bail, Result};
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize, Default)]
struct TreeArgs {
    path: Option<String>,
    max_depth: Option<usize>,
    include_hidden: Option<bool>,
}

/// Инструмент `fs_tree`: компактное дерево файлов и папок внутри песочницы.
pub fn tool_fs_tree(policy: &SandboxPolicy, args: &Value) -> Result<String> {
    let parsed: TreeArgs = parse_args(args)?;
    let root = policy.resolve_and_authorize(parsed.path.as_deref().unwrap_or("."))?;
    let max_depth = parsed.max_depth.unwrap_or(3).clamp(1, 8);
    let include_hidden = parsed.include_hidden.unwrap_or(false);

    if !root.is_dir() {
        bail!("Путь '{}' не является директорией", root.display());
    }

    let mut lines = vec![format!(
        "Дерево каталога: {} (max_depth={})",
        root.display(),
        max_depth
    )];
    let mut dirs_count = 0usize;
    let mut files_count = 0usize;
    let mut truncated_entries = false;

    walk_tree(
        policy,
        &root,
        0,
        max_depth,
        include_hidden,
        &mut lines,
        &mut dirs_count,
        &mut files_count,
        &mut truncated_entries,
    );

    lines.push(String::new());
    lines.push(format!(
        "Итого: {} папок, {} файлов{}",
        dirs_count,
        files_count,
        if truncated_entries {
            " (вывод ограничен до 300 строк)"
        } else {
            ""
        }
    ));
    Ok(lines.join("\n"))
}

#[allow(clippy::too_many_arguments)]
fn walk_tree(
    policy: &SandboxPolicy,
    dir: &Path,
    depth: usize,
    max_depth: usize,
    include_hidden: bool,
    lines: &mut Vec<String>,
    dirs_count: &mut usize,
    files_count: &mut usize,
    truncated: &mut bool,
) {
    if depth >= max_depth || lines.len() >= 300 {
        if lines.len() >= 300 {
            *truncated = true;
        }
        return;
    }

    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };

    let mut entries: Vec<(bool, String, PathBuf, u64)> = Vec::new();
    for entry in read_dir.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if policy.check_sensitive_path(&path).is_err() {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let is_dir = meta.is_dir();
        if is_dir && should_skip_dir(&name, include_hidden) {
            continue;
        }
        entries.push((is_dir, name, path, meta.len()));
    }

    entries.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.to_lowercase().cmp(&b.1.to_lowercase()))
    });

    let indent = "  ".repeat(depth + 1);
    for (is_dir, name, path, size) in entries {
        if lines.len() >= 300 {
            *truncated = true;
            break;
        }
        if is_dir {
            *dirs_count += 1;
            lines.push(format!("{}{}/", indent, name));
            walk_tree(
                policy,
                &path,
                depth + 1,
                max_depth,
                include_hidden,
                lines,
                dirs_count,
                files_count,
                truncated,
            );
        } else {
            *files_count += 1;
            lines.push(format!("{}{} ({})", indent, name, format_size_human(size)));
        }
    }
}

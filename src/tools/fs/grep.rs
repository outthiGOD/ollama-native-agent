use crate::tools::common::{matches_extension, parse_args};
use crate::tools::security::{is_likely_binary_bytes, should_skip_dir, SandboxPolicy};
use anyhow::{anyhow, bail, Result};
use serde::Deserialize;
use serde_json::Value;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

#[derive(Debug, Deserialize, Default)]
struct GrepArgs {
    pattern: Option<String>,
    path: Option<String>,
    extension: Option<String>,
    case_insensitive: Option<bool>,
    context_lines: Option<usize>,
    max_matches: Option<usize>,
}

/// Инструмент `fs_grep`: поиск строки/подстроки по содержимому файлов внутри песочницы.
pub fn tool_fs_grep(policy: &SandboxPolicy, args: &Value) -> Result<String> {
    let parsed: GrepArgs = parse_args(args)?;
    let pattern = parsed
        .pattern
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("Параметр 'pattern' обязателен для fs_grep"))?;

    let target = policy.resolve_and_authorize(parsed.path.as_deref().unwrap_or("."))?;
    let case_insensitive = parsed.case_insensitive.unwrap_or(true);
    let context_lines = parsed.context_lines.unwrap_or(1).min(4);
    let max_matches = parsed
        .max_matches
        .unwrap_or(policy.max_grep_matches)
        .clamp(1, 200);

    let needle = if case_insensitive {
        pattern.to_lowercase()
    } else {
        pattern.to_string()
    };

    let mut matches_out: Vec<String> = Vec::new();
    let mut scanned_files = 0usize;

    if target.is_file() {
        grep_single_file(
            policy,
            &target,
            &needle,
            case_insensitive,
            context_lines,
            max_matches,
            &mut matches_out,
            &mut scanned_files,
        );
    } else if target.is_dir() {
        grep_dir_recursive(
            policy,
            &target,
            parsed.extension.as_deref(),
            &needle,
            case_insensitive,
            context_lines,
            max_matches,
            &mut matches_out,
            &mut scanned_files,
        );
    } else {
        bail!("Путь '{}' не существует", target.display());
    }

    if matches_out.is_empty() {
        return Ok(format!(
            "Поиск по содержимому '{}': совпадений не найдено (проверено файлов: {}).",
            pattern, scanned_files
        ));
    }

    Ok(format!(
        "Поиск по содержимому '{}' (совпадений: {}, файлов: {}):\n{}",
        pattern,
        matches_out.len(),
        scanned_files,
        matches_out.join("\n")
    ))
}

#[allow(clippy::too_many_arguments)]
fn grep_dir_recursive(
    policy: &SandboxPolicy,
    dir: &Path,
    ext_filter: Option<&str>,
    needle: &str,
    case_insensitive: bool,
    context_lines: usize,
    max_matches: usize,
    out: &mut Vec<String>,
    scanned_files: &mut usize,
) {
    if out.len() >= max_matches {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        if out.len() >= max_matches {
            break;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if policy.check_sensitive_path(&path).is_err() {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            if should_skip_dir(&name, false) {
                continue;
            }
            grep_dir_recursive(
                policy,
                &path,
                ext_filter,
                needle,
                case_insensitive,
                context_lines,
                max_matches,
                out,
                scanned_files,
            );
        } else if meta.is_file() {
            if !matches_extension(ext_filter, &path) || meta.len() > policy.max_read_bytes * 2 {
                continue;
            }
            grep_single_file(
                policy,
                &path,
                needle,
                case_insensitive,
                context_lines,
                max_matches,
                out,
                scanned_files,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn grep_single_file(
    policy: &SandboxPolicy,
    file_path: &Path,
    needle: &str,
    case_insensitive: bool,
    context_lines: usize,
    max_matches: usize,
    out: &mut Vec<String>,
    scanned_files: &mut usize,
) {
    if out.len() >= max_matches {
        return;
    }
    let Ok(mut f) = File::open(file_path) else {
        return;
    };
    let mut head_buf = [0u8; 4096];
    let read_n = f.read(&mut head_buf).unwrap_or(0);
    if is_likely_binary_bytes(&head_buf[..read_n]) {
        return;
    }

    let Ok(raw) = fs::read_to_string(file_path) else {
        return;
    };
    *scanned_files += 1;

    let lines: Vec<&str> = raw.lines().collect();
    let rel = policy.format_relative_to_roots(file_path);

    for (idx, line) in lines.iter().enumerate() {
        if out.len() >= max_matches {
            break;
        }
        let is_hit = if case_insensitive {
            line.to_lowercase().contains(needle)
        } else {
            line.contains(needle)
        };
        if is_hit {
            let start = idx.saturating_sub(context_lines);
            let end = (idx + context_lines + 1).min(lines.len());
            let mut snippet = Vec::new();
            for (l_idx, l_text) in lines[start..end].iter().enumerate() {
                let real_line_no = start + l_idx + 1;
                let marker = if start + l_idx == idx { ">" } else { " " };
                let trimmed_line: String = l_text.chars().take(220).collect();
                snippet.push(format!("{} {:4}: {}", marker, real_line_no, trimmed_line));
            }
            out.push(format!("{}:\n{}", rel, snippet.join("\n")));
        }
    }
}

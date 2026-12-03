use crate::tools::common::{format_size_human, matches_extension, matches_query, parse_args};
use crate::tools::security::{should_skip_dir, SandboxPolicy};
use anyhow::Result;
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Deserialize, Default)]
struct SearchArgs {
    query: Option<String>,
    path: Option<String>,
    extension: Option<String>,
    max_results: Option<usize>,
    include_hidden: Option<bool>,
    use_everything: Option<bool>,
}

fn find_everything_cli() -> Option<PathBuf> {
    if let Ok(output) = Command::new("where").arg("es.exe").output() {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Some(first_line) = stdout.lines().map(str::trim).find(|l| !l.is_empty()) {
                let p = PathBuf::from(first_line);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }

    let candidates = [
        "C:\\Program Files\\Everything\\es.exe",
        "C:\\Program Files (x86)\\Everything\\es.exe",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

fn search_via_everything(
    es_path: &Path,
    policy: &SandboxPolicy,
    search_root: &Path,
    query: &str,
    ext_filter: Option<&str>,
    limit: usize,
) -> Option<Vec<String>> {
    let mut pattern = if query.trim().is_empty() {
        "*".to_string()
    } else if query.contains('*') || query.contains('?') {
        query.trim().to_string()
    } else {
        format!("*{}*", query.trim())
    };

    if let Some(raw_ext) = ext_filter {
        let clean = raw_ext.trim().trim_start_matches('.');
        if !clean.is_empty() && !pattern.ends_with(&format!(".{}", clean)) {
            pattern = format!("{}.{}", pattern, clean);
        }
    }

    let search_pattern = format!("\"{}\" {}", search_root.display(), pattern);
    let output = Command::new(es_path)
        .args([
            "-n",
            &limit.saturating_mul(2).max(50).to_string(),
            &search_pattern,
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut results = Vec::new();
    for line in stdout.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let Ok(auth_path) = policy.resolve_and_authorize(line) else {
            continue;
        };
        if !matches_extension(ext_filter, &auth_path) {
            continue;
        }
        let rel = policy.format_relative_to_roots(&auth_path);
        let size_str = fs::metadata(&auth_path)
            .map(|m| {
                if m.is_dir() {
                    "<DIR>".to_string()
                } else {
                    format_size_human(m.len())
                }
            })
            .unwrap_or_else(|_| "?".to_string());
        results.push(format!("{}  [{}]", rel, size_str));
        if results.len() >= limit {
            break;
        }
    }

    Some(results)
}

/// Инструмент `fs_search`: поиск файлов по имени/маске/расширению (с опциональным Everything `es.exe`).
pub fn tool_fs_search(policy: &SandboxPolicy, args: &Value) -> Result<String> {
    let parsed: SearchArgs = parse_args(args)?;
    let search_root = policy.resolve_and_authorize(parsed.path.as_deref().unwrap_or("."))?;
    let query = parsed.query.unwrap_or_default();
    let limit = parsed
        .max_results
        .unwrap_or(policy.max_search_results)
        .clamp(1, 200);
    let include_hidden = parsed.include_hidden.unwrap_or(false);
    let use_everything = parsed.use_everything.unwrap_or(true);

    let mut backend = "fs_walk";
    let mut found: Vec<String> = Vec::new();

    if use_everything {
        if let Some(es_path) = find_everything_cli() {
            if let Some(es_hits) = search_via_everything(
                &es_path,
                policy,
                &search_root,
                &query,
                parsed.extension.as_deref(),
                limit,
            ) {
                backend = "everything(es.exe)";
                found = es_hits;
            }
        }
    }

    if backend == "fs_walk" {
        collect_search_matches(
            policy,
            &search_root,
            &query,
            parsed.extension.as_deref(),
            include_hidden,
            limit,
            &mut found,
        );
    }

    if found.is_empty() {
        return Ok(format!(
            "Поиск [{}] в '{}': совпадений не найдено (query='{}').",
            backend,
            search_root.display(),
            query
        ));
    }

    Ok(format!(
        "Поиск [{}] в '{}' (найдено {}):\n{}",
        backend,
        search_root.display(),
        found.len(),
        found.join("\n")
    ))
}

fn collect_search_matches(
    policy: &SandboxPolicy,
    dir: &Path,
    query: &str,
    ext_filter: Option<&str>,
    include_hidden: bool,
    limit: usize,
    out: &mut Vec<String>,
) {
    if out.len() >= limit {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        if out.len() >= limit {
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
            if should_skip_dir(&name, include_hidden) {
                continue;
            }
            let rel = policy.format_relative_to_roots(&path);
            if matches_query(query, &rel, &name) && ext_filter.is_none() {
                out.push(format!("{}/  [<DIR>]", rel));
            }
            collect_search_matches(policy, &path, query, ext_filter, include_hidden, limit, out);
        } else if meta.is_file() {
            if !matches_extension(ext_filter, &path) {
                continue;
            }
            let rel = policy.format_relative_to_roots(&path);
            if matches_query(query, &rel, &name) {
                out.push(format!("{}  [{}]", rel, format_size_human(meta.len())));
            }
        }
    }
}

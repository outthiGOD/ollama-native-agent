use super::security::{is_likely_binary_bytes, should_skip_dir, SandboxPolicy};
use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Deserialize, Default)]
struct TreeArgs {
    path: Option<String>,
    max_depth: Option<usize>,
    include_hidden: Option<bool>,
}

#[derive(Debug, Deserialize, Default)]
struct SearchArgs {
    query: Option<String>,
    path: Option<String>,
    extension: Option<String>,
    max_results: Option<usize>,
    include_hidden: Option<bool>,
    use_everything: Option<bool>,
}

#[derive(Debug, Deserialize, Default)]
struct GrepArgs {
    pattern: Option<String>,
    path: Option<String>,
    extension: Option<String>,
    case_insensitive: Option<bool>,
    context_lines: Option<usize>,
    max_matches: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct StatArgs {
    path: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct ReadArgs {
    path: Option<String>,
    start_line: Option<usize>,
    line_count: Option<usize>,
}

fn parse_args<T: for<'de> Deserialize<'de> + Default>(args: &Value) -> Result<T> {
    if args.is_null() {
        return Ok(T::default());
    }
    serde_json::from_value::<T>(args.clone())
        .with_context(|| "Некорректный формат JSON-аргументов инструмента")
}

fn format_size_human(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{} Б", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{:.1} КБ", bytes as f64 / 1024.0)
    } else {
        format!("{:.2} МБ", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn format_mtime(meta: &fs::Metadata) -> String {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| format!("unix:{}", d.as_secs()))
        .unwrap_or_else(|| "unknown".to_string())
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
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

fn matches_query(query: &str, rel_path: &str, file_name: &str) -> bool {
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

fn matches_extension(ext_filter: Option<&str>, path: &Path) -> bool {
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

/// Инструмент `fs_read`: безопасное чтение текстового файла целиком или по строкам.
pub fn tool_fs_read(policy: &SandboxPolicy, args: &Value) -> Result<String> {
    let parsed: ReadArgs = parse_args(args)?;
    let raw_path = parsed
        .path
        .as_deref()
        .ok_or_else(|| anyhow!("Параметр 'path' обязателен для fs_read"))?;
    let resolved = policy.resolve_and_authorize(raw_path)?;

    if !resolved.exists() {
        bail!("Файл '{}' не найден", resolved.display());
    }
    if !resolved.is_file() {
        bail!("Путь '{}' не является обычным файлом", resolved.display());
    }

    let meta = fs::metadata(&resolved)?;
    if meta.len() > policy.max_read_bytes {
        bail!(
            "Файл '{}' слишком большой ({}) для прямого чтения (лимит: {}). Укажите диапазон start_line и line_count.",
            resolved.display(),
            format_size_human(meta.len()),
            format_size_human(policy.max_read_bytes)
        );
    }

    let mut file = File::open(&resolved)?;
    let mut head_sample = [0u8; 4096];
    let n = file.read(&mut head_sample)?;
    if is_likely_binary_bytes(&head_sample[..n]) {
        bail!(
            "Файл '{}' похож на бинарный — чтение текста отменено",
            resolved.display()
        );
    }

    let reader_file = File::open(&resolved)?;
    let reader = BufReader::new(reader_file);
    let all_lines: Vec<String> = reader.lines().collect::<std::io::Result<Vec<_>>>()?;
    let total_lines = all_lines.len();

    let start_line = parsed.start_line.unwrap_or(1).max(1);
    if start_line > total_lines.max(1) {
        bail!(
            "start_line ({}) превышает общее число строк в файле ({})",
            start_line,
            total_lines
        );
    }

    let start_idx = start_line.saturating_sub(1);
    let max_lines = parsed.line_count.unwrap_or(400).clamp(1, 2000);
    let end_idx = (start_idx + max_lines).min(total_lines);

    let mut numbered = Vec::with_capacity(end_idx.saturating_sub(start_idx) + 2);
    numbered.push(format!(
        "Файл: {} (строки {}..{} из {})",
        policy.format_relative_to_roots(&resolved),
        if total_lines == 0 { 0 } else { start_line },
        end_idx,
        total_lines
    ));

    for (i, line) in all_lines[start_idx..end_idx].iter().enumerate() {
        numbered.push(format!("{:4} | {}", start_idx + i + 1, line));
    }

    Ok(numbered.join("\n"))
}

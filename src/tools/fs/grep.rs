use crate::tools::common::{format_display_line, matches_extension, parse_args};
use crate::tools::security::{is_likely_binary_bytes, should_skip_dir, SandboxPolicy};
use anyhow::{anyhow, bail, Result};
use serde::Deserialize;
use serde_json::Value;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

const DEFAULT_MAX_PER_FILE: usize = 6;
const MAX_PER_FILE_LIMIT: usize = 50;
const MAX_GREP_LINE_CHARS: usize = 220;

#[derive(Debug, Deserialize, Default)]
struct GrepArgs {
    pattern: Option<String>,
    path: Option<String>,
    extension: Option<String>,
    case_insensitive: Option<bool>,
    whole_word: Option<bool>,
    skip_comments: Option<bool>,
    include_symbol: Option<bool>,
    compact: Option<bool>,
    context_lines: Option<usize>,
    max_per_file: Option<usize>,
    max_matches: Option<usize>,
}

#[derive(Debug, Clone)]
struct SymbolAnchor {
    line_no: usize,
    label: String,
}

#[derive(Debug, Clone)]
struct HitRecord {
    line_idx: usize,
    symbol: Option<String>,
}

#[derive(Debug, Clone)]
struct MergedWindow {
    start_idx: usize,
    end_idx_exclusive: usize,
    hit_line_indices: Vec<usize>,
    symbols: Vec<String>,
}

struct GrepScanOptions<'a> {
    needle: &'a str,
    case_insensitive: bool,
    whole_word: bool,
    skip_comments: bool,
    include_symbol: bool,
    compact: bool,
    context_lines: usize,
    max_per_file: usize,
    max_matches: usize,
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn line_matches_pattern(
    line: &str,
    needle: &str,
    case_insensitive: bool,
    whole_word: bool,
) -> bool {
    if needle.is_empty() {
        return false;
    }

    if !whole_word {
        return if case_insensitive {
            line.to_lowercase().contains(needle)
        } else {
            line.contains(needle)
        };
    }

    let haystack = if case_insensitive {
        line.to_lowercase()
    } else {
        line.to_string()
    };

    let mut search_from = 0usize;
    while let Some(rel_pos) = haystack[search_from..].find(needle) {
        let match_start = search_from + rel_pos;
        let match_end = match_start + needle.len();

        let prev_is_word = haystack[..match_start]
            .chars()
            .next_back()
            .map(is_word_char)
            .unwrap_or(false);
        let next_is_word = haystack[match_end..]
            .chars()
            .next()
            .map(is_word_char)
            .unwrap_or(false);

        if !prev_is_word && !next_is_word {
            return true;
        }

        if let Some((_, ch)) = haystack[match_start..].char_indices().next() {
            search_from = match_start + ch.len_utf8();
        } else {
            break;
        }
    }

    false
}

fn is_comment_only_line(trimmed: &str, ext: &str) -> bool {
    if trimmed.is_empty() {
        return false;
    }
    match ext {
        "rs" | "ts" | "tsx" | "js" | "jsx" | "go" | "c" | "cpp" | "h" | "hpp" | "java" => {
            trimmed.starts_with("//")
                || trimmed.starts_with("/*")
                || trimmed.starts_with('*')
                || trimmed.ends_with("*/")
        }
        "py" | "toml" | "sh" | "ps1" | "yaml" | "yml" => trimmed.starts_with('#'),
        _ => trimmed.starts_with("//") || trimmed.starts_with('#'),
    }
}

fn extract_name_after_prefix<'a>(src: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    for p in prefixes {
        if let Some(rest) = src.strip_prefix(p) {
            return Some(rest.trim());
        }
    }
    None
}

fn extract_ident_prefix(s: &str) -> String {
    s.chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

fn extract_rs_impl_target(after_impl: &str) -> String {
    let no_generics = if let Some(gt) = after_impl.find('>') {
        &after_impl[gt + 1..]
    } else {
        after_impl
    };
    let header = no_generics.split('{').next().unwrap_or(no_generics).trim();
    let chosen = header.split(" for ").last().unwrap_or(header).trim();
    chosen
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|part| !part.is_empty())
        .last()
        .unwrap_or("")
        .to_string()
}

fn build_symbol_anchors(lines: &[&str], ext: &str) -> Vec<SymbolAnchor> {
    let mut anchors = Vec::new();
    let mut brace_depth: i32 = 0;
    let mut active_impl: Option<(String, i32)> = None;

    for (idx, raw_line) in lines.iter().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        let opens = trimmed.matches('{').count() as i32;
        let closes = trimmed.matches('}').count() as i32;

        if let Some((_, impl_parent_depth)) = active_impl {
            if brace_depth + opens - closes <= impl_parent_depth {
                active_impl = None;
            }
        }

        let inside_impl = active_impl.is_some();

        let no_pub = trimmed
            .trim_start_matches("pub(crate) ")
            .trim_start_matches("pub(super) ")
            .trim_start_matches("pub ");

        let anchor_label: Option<String> = match ext {
            "rs" => {
                if let Some(after_impl) = no_pub.strip_prefix("impl ") {
                    let target = extract_rs_impl_target(after_impl);
                    if !target.is_empty() && opens > closes {
                        active_impl = Some((target.clone(), brace_depth));
                    }
                    Some(if target.is_empty() {
                        "impl".to_string()
                    } else {
                        format!("impl {}", target)
                    })
                } else if let Some(rest) = extract_name_after_prefix(
                    no_pub,
                    &[
                        "async fn ",
                        "unsafe fn ",
                        "const fn ",
                        "pub async fn ",
                        "fn ",
                    ],
                ) {
                    let name = extract_ident_prefix(rest);
                    if !name.is_empty() && (brace_depth == 0 || inside_impl) {
                        match &active_impl {
                            Some((impl_t, _)) if !impl_t.is_empty() => {
                                Some(format!("impl {} -> fn {}", impl_t, name))
                            }
                            _ => Some(format!("fn {}", name)),
                        }
                    } else {
                        None
                    }
                } else if let Some(rest) =
                    extract_name_after_prefix(no_pub, &["struct ", "enum ", "trait ", "mod "])
                {
                    let name = extract_ident_prefix(rest);
                    if !name.is_empty() {
                        Some(name)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            "py" => {
                if let Some(rest) = extract_name_after_prefix(trimmed, &["async def ", "def "]) {
                    let name = extract_ident_prefix(rest);
                    (!name.is_empty()).then(|| format!("def {}", name))
                } else if let Some(rest) = extract_name_after_prefix(trimmed, &["class "]) {
                    let name = extract_ident_prefix(rest);
                    (!name.is_empty()).then(|| format!("class {}", name))
                } else {
                    None
                }
            }
            "ts" | "tsx" | "js" | "jsx" => {
                let unexp = trimmed
                    .trim_start_matches("export default ")
                    .trim_start_matches("export ");
                if let Some(rest) =
                    extract_name_after_prefix(unexp, &["async function ", "function "])
                {
                    let name = extract_ident_prefix(rest);
                    (!name.is_empty()).then(|| format!("fn {}", name))
                } else if let Some(rest) =
                    extract_name_after_prefix(unexp, &["class ", "interface "])
                {
                    let name = extract_ident_prefix(rest);
                    (!name.is_empty()).then(|| name)
                } else if let Some(rest) = extract_name_after_prefix(unexp, &["const ", "let "]) {
                    let name = extract_ident_prefix(rest);
                    (!name.is_empty() && rest.contains('=')).then(|| format!("const {}", name))
                } else {
                    None
                }
            }
            "go" => {
                if let Some(rest) = extract_name_after_prefix(trimmed, &["func "]) {
                    let name = extract_ident_prefix(rest);
                    (!name.is_empty()).then(|| format!("func {}", name))
                } else {
                    None
                }
            }
            "toml" => {
                (trimmed.starts_with('[') && trimmed.ends_with(']')).then(|| trimmed.to_string())
            }
            "md" | "markdown" => trimmed
                .starts_with('#')
                .then(|| format_display_line(trimmed)),
            _ => None,
        };

        if let Some(label) = anchor_label {
            anchors.push(SymbolAnchor { line_no, label });
        }

        brace_depth = (brace_depth + opens - closes).max(0);
    }

    anchors
}

fn find_enclosing_symbol(anchors: &[SymbolAnchor], hit_line_no: usize) -> Option<String> {
    anchors
        .iter()
        .rfind(|a| a.line_no <= hit_line_no)
        .map(|a| a.label.clone())
}

fn trim_grep_line(line: &str) -> String {
    let total = line.chars().count();
    if total <= MAX_GREP_LINE_CHARS {
        line.to_string()
    } else {
        let head: String = line.chars().take(MAX_GREP_LINE_CHARS).collect();
        let extra = total.saturating_sub(MAX_GREP_LINE_CHARS);
        format!("{} ...[+{}]", head, extra)
    }
}

fn merge_hits_into_windows(
    hits: &[HitRecord],
    total_lines: usize,
    context_lines: usize,
) -> Vec<MergedWindow> {
    if hits.is_empty() || total_lines == 0 {
        return Vec::new();
    }

    let mut windows: Vec<MergedWindow> = Vec::new();

    for hit in hits {
        let start_idx = hit.line_idx.saturating_sub(context_lines);
        let end_idx_exclusive = (hit.line_idx + context_lines + 1).min(total_lines);

        if let Some(last) = windows.last_mut() {
            if start_idx <= last.end_idx_exclusive {
                if end_idx_exclusive > last.end_idx_exclusive {
                    last.end_idx_exclusive = end_idx_exclusive;
                }
                last.hit_line_indices.push(hit.line_idx);
                if let Some(ref sym) = hit.symbol {
                    if !last.symbols.contains(sym) {
                        last.symbols.push(sym.clone());
                    }
                }
                continue;
            }
        }

        let mut symbols = Vec::new();
        if let Some(ref sym) = hit.symbol {
            symbols.push(sym.clone());
        }
        windows.push(MergedWindow {
            start_idx,
            end_idx_exclusive,
            hit_line_indices: vec![hit.line_idx],
            symbols,
        });
    }

    windows
}

fn render_group_with_lines(
    rel_path: &str,
    total_hits_in_file: usize,
    windows: &[MergedWindow],
    lines: &[&str],
    compact: bool,
) -> String {
    let shown_hits: usize = windows.iter().map(|w| w.hit_line_indices.len()).sum();
    let header = if total_hits_in_file > shown_hits {
        format!(
            "{} [совпадений в файле: {}, показано: {}]:",
            rel_path, total_hits_in_file, shown_hits
        )
    } else {
        format!("{} [совпадений: {}]:", rel_path, total_hits_in_file)
    };

    if compact {
        let mut out = Vec::new();
        out.push(header);
        for win in windows {
            let sym_suffix = if win.symbols.is_empty() {
                String::new()
            } else {
                format!("  <{}>", win.symbols.join(" / "))
            };
            for &h_idx in &win.hit_line_indices {
                if let Some(raw) = lines.get(h_idx) {
                    out.push(format!(
                        "  {:4}: {}{}",
                        h_idx + 1,
                        trim_grep_line(raw),
                        sym_suffix
                    ));
                }
            }
        }
        return out.join("\n");
    }

    let mut out = Vec::new();
    out.push(header);
    for (w_idx, win) in windows.iter().enumerate() {
        if w_idx > 0 {
            out.push("  ---".to_string());
        }
        if !win.symbols.is_empty() {
            out.push(format!("  [символ: {}]", win.symbols.join(" / ")));
        }
        for line_idx in win.start_idx..win.end_idx_exclusive {
            if let Some(raw) = lines.get(line_idx) {
                let is_hit = win.hit_line_indices.contains(&line_idx);
                let marker = if is_hit { ">" } else { " " };
                out.push(format!(
                    "  {} {:4}: {}",
                    marker,
                    line_idx + 1,
                    trim_grep_line(raw)
                ));
            }
        }
    }
    out.join("\n")
}

/// Инструмент `fs_grep`: поиск по содержимому файлов с группировкой, символами и склейкой окон.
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
    let whole_word = parsed.whole_word.unwrap_or(false);
    let skip_comments = parsed.skip_comments.unwrap_or(false);
    let include_symbol = parsed.include_symbol.unwrap_or(true);
    let compact = parsed.compact.unwrap_or(false);
    let context_lines = if compact {
        0
    } else {
        parsed.context_lines.unwrap_or(1).min(4)
    };
    let max_per_file = parsed
        .max_per_file
        .unwrap_or(DEFAULT_MAX_PER_FILE)
        .clamp(1, MAX_PER_FILE_LIMIT);
    let max_matches = parsed
        .max_matches
        .unwrap_or(policy.max_grep_matches)
        .clamp(1, 200);

    let needle = if case_insensitive {
        pattern.to_lowercase()
    } else {
        pattern.to_string()
    };

    let mut groups_out: Vec<String> = Vec::new();
    let mut total_shown_hits = 0usize;
    let mut total_all_hits = 0usize;
    let mut scanned_files = 0usize;

    let opts = GrepScanOptions {
        needle: &needle,
        case_insensitive,
        whole_word,
        skip_comments,
        include_symbol,
        compact,
        context_lines,
        max_per_file,
        max_matches,
    };

    if target.is_file() {
        grep_single_file(
            policy,
            &target,
            &opts,
            &mut groups_out,
            &mut total_shown_hits,
            &mut total_all_hits,
            &mut scanned_files,
        );
    } else if target.is_dir() {
        grep_dir_recursive(
            policy,
            &target,
            parsed.extension.as_deref(),
            &opts,
            &mut groups_out,
            &mut total_shown_hits,
            &mut total_all_hits,
            &mut scanned_files,
        );
    } else {
        bail!("Путь '{}' не существует", target.display());
    }

    if groups_out.is_empty() {
        return Ok(format!(
            "Поиск по содержимому '{}': совпадений не найдено (проверено файлов: {}).",
            pattern, scanned_files
        ));
    }

    let cap_note = if total_all_hits > total_shown_hits {
        format!(", всего найдено {}", total_all_hits)
    } else {
        String::new()
    };

    Ok(format!(
        "Поиск по содержимому '{}' (показано совпадений: {}{}, файлов: {}):\n{}",
        pattern,
        total_shown_hits,
        cap_note,
        scanned_files,
        groups_out.join("\n\n")
    ))
}

#[allow(clippy::too_many_arguments)]
fn grep_dir_recursive(
    policy: &SandboxPolicy,
    dir: &Path,
    ext_filter: Option<&str>,
    opts: &GrepScanOptions<'_>,
    groups_out: &mut Vec<String>,
    total_shown_hits: &mut usize,
    total_all_hits: &mut usize,
    scanned_files: &mut usize,
) {
    if *total_shown_hits >= opts.max_matches {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        if *total_shown_hits >= opts.max_matches {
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
                opts,
                groups_out,
                total_shown_hits,
                total_all_hits,
                scanned_files,
            );
        } else if meta.is_file() {
            if !matches_extension(ext_filter, &path) || meta.len() > policy.max_read_bytes * 2 {
                continue;
            }
            grep_single_file(
                policy,
                &path,
                opts,
                groups_out,
                total_shown_hits,
                total_all_hits,
                scanned_files,
            );
        }
    }
}

fn grep_single_file(
    policy: &SandboxPolicy,
    file_path: &Path,
    opts: &GrepScanOptions<'_>,
    groups_out: &mut Vec<String>,
    total_shown_hits: &mut usize,
    total_all_hits: &mut usize,
    scanned_files: &mut usize,
) {
    let remaining_global = opts.max_matches.saturating_sub(*total_shown_hits);
    if remaining_global == 0 {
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

    let ext = file_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .unwrap_or_default();

    let lines: Vec<&str> = raw.lines().collect();
    let anchors = if opts.include_symbol {
        build_symbol_anchors(&lines, &ext)
    } else {
        Vec::new()
    };

    let per_file_cap = opts.max_per_file.min(remaining_global);
    let mut file_hits: Vec<HitRecord> = Vec::new();
    let mut total_in_file = 0usize;

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if opts.skip_comments && is_comment_only_line(trimmed, &ext) {
            continue;
        }
        if line_matches_pattern(line, opts.needle, opts.case_insensitive, opts.whole_word) {
            total_in_file += 1;
            if file_hits.len() < per_file_cap {
                let sym = if opts.include_symbol {
                    find_enclosing_symbol(&anchors, idx + 1)
                } else {
                    None
                };
                file_hits.push(HitRecord {
                    line_idx: idx,
                    symbol: sym,
                });
            }
        }
    }

    if file_hits.is_empty() {
        return;
    }

    let rel = policy.format_relative_to_roots(file_path);
    let windows = merge_hits_into_windows(&file_hits, lines.len(), opts.context_lines);
    let formatted_group =
        render_group_with_lines(&rel, total_in_file, &windows, &lines, opts.compact);

    *total_shown_hits += file_hits.len();
    *total_all_hits += total_in_file;
    groups_out.push(formatted_group);
}

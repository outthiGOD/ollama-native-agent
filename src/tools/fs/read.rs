use crate::tools::common::{format_display_line, format_size_human, parse_args};
use crate::tools::security::{is_likely_binary_bytes, SandboxPolicy};
use anyhow::{anyhow, bail, Result};
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

const DEFAULT_READ_CHUNK_LINES: usize = 150;
const MAX_READ_CHUNK_LINES: usize = 1000;
const MAX_RANGES_PER_READ: usize = 8;
const MAX_CHUNK_CHARS: usize = 6200;
const DEFAULT_SYMBOL_PADDING: usize = 2;

#[derive(Debug, Deserialize, Default)]
struct ReadRangeArg {
    start_line: Option<usize>,
    line_count: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct ReadArgs {
    path: Option<String>,
    mode: Option<String>,
    start_line: Option<usize>,
    line_count: Option<usize>,
    ranges: Option<Vec<ReadRangeArg>>,
    symbol: Option<String>,
    context_padding: Option<usize>,
}

#[derive(Debug, Clone)]
struct OutlineSymbol {
    start_line: usize,
    end_line: Option<usize>,
    signature: String,
    name: String,
}

#[derive(Debug, Clone)]
struct NormalizedRange {
    start_line: usize,
    end_line_inclusive: usize,
    merged_count: usize,
}

#[derive(Debug, Default, Clone, Copy)]
struct ScanState {
    in_block_comment: bool,
    in_double_quote: bool,
    raw_string_hashes: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct ReadHistoryEntry {
    mtime_nanos: u128,
    read_count: usize,
}

static READ_HISTORY: OnceLock<Mutex<HashMap<PathBuf, ReadHistoryEntry>>> = OnceLock::new();

fn read_history_map() -> &'static Mutex<HashMap<PathBuf, ReadHistoryEntry>> {
    READ_HISTORY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn file_mtime_nanos(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn record_and_check_repeat_read(path: &Path, meta: &fs::Metadata) -> Option<usize> {
    let mtime = file_mtime_nanos(meta);
    let mut guard = read_history_map().lock().ok()?;
    match guard.get_mut(path) {
        Some(entry) if entry.mtime_nanos == mtime => {
            entry.read_count += 1;
            Some(entry.read_count)
        }
        _ => {
            guard.insert(
                path.to_path_buf(),
                ReadHistoryEntry {
                    mtime_nanos: mtime,
                    read_count: 1,
                },
            );
            None
        }
    }
}

fn scan_code_line_outside_strings(line: &str, state: &mut ScanState) -> (String, i32) {
    let chars: Vec<char> = line.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut escaped = false;
    let mut code_out = String::with_capacity(len);
    let mut brace_delta: i32 = 0;

    while i < len {
        let ch = chars[i];
        let next = if i + 1 < len {
            Some(chars[i + 1])
        } else {
            None
        };

        if let Some(hashes) = state.raw_string_hashes {
            if ch == '"' {
                let mut h = 0usize;
                let mut k = i + 1;
                while k < len && chars[k] == '#' {
                    h += 1;
                    k += 1;
                }
                if h == hashes {
                    state.raw_string_hashes = None;
                    i = k;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        if state.in_block_comment {
            if ch == '*' && next == Some('/') {
                state.in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        if state.in_double_quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                state.in_double_quote = false;
            }
            i += 1;
            continue;
        }

        if ch == '/' && next == Some('/') {
            break;
        }
        if ch == '/' && next == Some('*') {
            state.in_block_comment = true;
            i += 2;
            continue;
        }
        if ch == '#' {
            break;
        }

        if (ch == 'r' || ch == 'R') && (next == Some('"') || next == Some('#')) {
            let mut k = i + 1;
            let mut h = 0usize;
            while k < len && chars[k] == '#' {
                h += 1;
                k += 1;
            }
            if k < len && chars[k] == '"' {
                state.raw_string_hashes = Some(h);
                i = k + 1;
                continue;
            }
        }

        if ch == '"' {
            state.in_double_quote = true;
            escaped = false;
            i += 1;
            continue;
        }

        if ch == '{' {
            brace_delta += 1;
        } else if ch == '}' {
            brace_delta -= 1;
        }

        code_out.push(ch);
        i += 1;
    }

    (code_out, brace_delta)
}

fn extract_impl_target_name(cleaned_after_impl: &str) -> String {
    let without_generics = if let Some(gt) = cleaned_after_impl.find('>') {
        &cleaned_after_impl[gt + 1..]
    } else {
        cleaned_after_impl
    };
    let header = without_generics
        .split('{')
        .next()
        .unwrap_or(without_generics)
        .trim();
    let parts: Vec<&str> = header.split(" for ").collect();
    let chosen = parts.last().copied().unwrap_or(header).trim();
    chosen
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .last()
        .unwrap_or("")
        .to_string()
}

fn extract_symbol_name(trimmed: &str, ext: &str) -> String {
    let cleaned = trimmed
        .trim_start_matches("pub(crate) ")
        .trim_start_matches("pub(super) ")
        .trim_start_matches("pub ")
        .trim_start_matches("export default ")
        .trim_start_matches("export ")
        .trim_start_matches("async ")
        .trim_start_matches("unsafe ")
        .trim_start_matches("const ");

    if ext == "rs" && cleaned.starts_with("impl ") {
        return extract_impl_target_name(cleaned.trim_start_matches("impl "));
    }

    let rest = if ext == "rs" {
        cleaned
            .strip_prefix("fn ")
            .or_else(|| cleaned.strip_prefix("struct "))
            .or_else(|| cleaned.strip_prefix("enum "))
            .or_else(|| cleaned.strip_prefix("trait "))
            .or_else(|| cleaned.strip_prefix("mod "))
            .or_else(|| cleaned.strip_prefix("static "))
            .or_else(|| cleaned.strip_prefix("type "))
    } else if ext == "py" {
        cleaned
            .strip_prefix("def ")
            .or_else(|| cleaned.strip_prefix("class "))
    } else if matches!(ext, "ts" | "tsx" | "js" | "jsx") {
        cleaned
            .strip_prefix("function ")
            .or_else(|| cleaned.strip_prefix("class "))
            .or_else(|| cleaned.strip_prefix("interface "))
            .or_else(|| cleaned.strip_prefix("type "))
            .or_else(|| cleaned.strip_prefix("let "))
            .or_else(|| cleaned.strip_prefix("var "))
    } else if ext == "go" {
        cleaned
            .strip_prefix("func ")
            .or_else(|| cleaned.strip_prefix("type "))
    } else {
        None
    };

    let target = rest.unwrap_or(cleaned).trim();
    target
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .unwrap_or("")
        .to_string()
}

fn is_symbol_declaration(
    trimmed: &str,
    ext: &str,
    inside_impl_block: bool,
    brace_depth: i32,
) -> bool {
    let no_pub = trimmed
        .trim_start_matches("pub(crate) ")
        .trim_start_matches("pub(super) ")
        .trim_start_matches("pub ");

    match ext {
        "rs" => {
            let is_top_or_impl_fn = no_pub.starts_with("fn ")
                || no_pub.starts_with("async fn ")
                || no_pub.starts_with("unsafe fn ")
                || no_pub.starts_with("pub async fn ")
                || no_pub.starts_with("const fn ")
                || no_pub.starts_with("pub const fn ");
            let is_top_item = no_pub.starts_with("struct ")
                || no_pub.starts_with("enum ")
                || no_pub.starts_with("trait ")
                || no_pub.starts_with("impl ")
                || no_pub.starts_with("mod ")
                || no_pub.starts_with("const ")
                || no_pub.starts_with("static ")
                || no_pub.starts_with("type ");
            is_top_item || (is_top_or_impl_fn && (brace_depth == 0 || inside_impl_block))
        }
        "py" => {
            trimmed.starts_with("def ")
                || trimmed.starts_with("async def ")
                || trimmed.starts_with("class ")
        }
        "ts" | "tsx" | "js" | "jsx" => {
            let unexp = trimmed
                .trim_start_matches("export default ")
                .trim_start_matches("export ");
            unexp.starts_with("function ")
                || unexp.starts_with("async function ")
                || unexp.starts_with("class ")
                || unexp.starts_with("interface ")
                || unexp.starts_with("type ")
                || ((unexp.starts_with("const ") || unexp.starts_with("let "))
                    && unexp.contains('='))
        }
        "go" => trimmed.starts_with("func ") || trimmed.starts_with("type "),
        "toml" => trimmed.starts_with('[') && trimmed.ends_with(']'),
        "md" | "markdown" => trimmed.starts_with('#'),
        "json" => {
            brace_depth == 1
                && trimmed.starts_with('"')
                && trimmed.split('"').nth(1).is_some()
                && trimmed.contains(':')
        }
        _ => false,
    }
}

fn collect_file_symbols(path: &Path, all_lines: &[String]) -> Vec<OutlineSymbol> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .unwrap_or_default();

    let mut symbols: Vec<OutlineSymbol> = Vec::new();
    let mut state = ScanState::default();
    let mut brace_depth: i32 = 0;
    let mut active_impl: Option<(String, i32)> = None;
    let mut pending_block: Option<(usize, i32, String, String)> = None;

    for (idx, raw_line) in all_lines.iter().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        let (clean_code, brace_delta) = scan_code_line_outside_strings(raw_line, &mut state);

        if let Some((_, impl_parent_depth)) = active_impl {
            if brace_depth + brace_delta <= impl_parent_depth {
                active_impl = None;
            }
        }

        let inside_impl = active_impl.is_some();

        if is_symbol_declaration(trimmed, &ext, inside_impl, brace_depth) {
            let mut signature = format_display_line(trimmed);
            let name = if ext == "toml" {
                trimmed
                    .trim_matches(|c| c == '[' || c == ']')
                    .trim()
                    .to_string()
            } else if ext == "json" {
                trimmed.split('"').nth(1).unwrap_or("").to_string()
            } else if matches!(ext.as_str(), "md" | "markdown") {
                trimmed.trim_start_matches('#').trim().to_string()
            } else {
                let base_name = extract_symbol_name(&clean_code, &ext);
                if ext == "rs" && inside_impl {
                    if let Some((ref impl_name, _)) = active_impl {
                        if !impl_name.is_empty() && !base_name.is_empty() {
                            signature = format!("{} [{}]", signature, impl_name);
                        }
                    }
                }
                base_name
            };

            let is_impl_header = ext == "rs"
                && trimmed
                    .trim_start_matches("pub(crate) ")
                    .trim_start_matches("pub(super) ")
                    .trim_start_matches("pub ")
                    .starts_with("impl ");

            if brace_delta > 0 {
                let target_depth = brace_depth;
                brace_depth += brace_delta;
                if is_impl_header && !name.is_empty() {
                    active_impl = Some((name.clone(), target_depth));
                }
                pending_block = Some((line_no, target_depth, signature, name));
            } else {
                brace_depth = (brace_depth + brace_delta).max(0);
                symbols.push(OutlineSymbol {
                    start_line: line_no,
                    end_line: Some(line_no),
                    signature,
                    name,
                });
            }
            continue;
        }

        brace_depth = (brace_depth + brace_delta).max(0);
        if let Some((start_ln, target_depth, signature, name)) = pending_block.take() {
            if brace_depth <= target_depth {
                symbols.push(OutlineSymbol {
                    start_line: start_ln,
                    end_line: Some(line_no),
                    signature,
                    name,
                });
            } else {
                pending_block = Some((start_ln, target_depth, signature, name));
            }
        }
    }

    if let Some((start_ln, _, signature, name)) = pending_block {
        symbols.push(OutlineSymbol {
            start_line: start_ln,
            end_line: Some(all_lines.len()),
            signature,
            name,
        });
    }

    symbols
}

fn build_file_outline(rel_path: &str, path: &Path, all_lines: &[String]) -> String {
    let symbols = collect_file_symbols(path, all_lines);
    if symbols.is_empty() {
        return format!(
            "Оглавление '{}': символов не найдено (всего строк: {}). Используйте чтение по строкам (start_line, line_count).",
            rel_path,
            all_lines.len()
        );
    }

    let mut out = Vec::with_capacity(symbols.len() + 2);
    out.push(format!(
        "Оглавление '{}' (всего строк: {}, символов: {}):",
        rel_path,
        all_lines.len(),
        symbols.len()
    ));
    for sym in symbols {
        match sym.end_line {
            Some(e) if e > sym.start_line => {
                out.push(format!(
                    "  L{:4}..{:4} | {}",
                    sym.start_line, e, sym.signature
                ));
            }
            _ => {
                out.push(format!("  L{:4}       | {}", sym.start_line, sym.signature));
            }
        }
    }
    out.join("\n")
}

fn normalize_ranges(ranges: &[ReadRangeArg], total_lines: usize) -> Result<Vec<NormalizedRange>> {
    if ranges.is_empty() {
        bail!("Параметр 'ranges' не должен быть пустым");
    }
    if ranges.len() > MAX_RANGES_PER_READ {
        bail!(
            "Слишком много диапазонов в 'ranges' ({}), максимум {}",
            ranges.len(),
            MAX_RANGES_PER_READ
        );
    }

    let max_valid_start = total_lines.max(1);
    let mut raw_spans: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());

    for r in ranges {
        let s_line = r.start_line.unwrap_or(1).max(1);
        if s_line > max_valid_start {
            bail!(
                "start_line ({}) превышает общее число строк в файле ({})",
                s_line,
                total_lines
            );
        }
        let l_cnt = r
            .line_count
            .unwrap_or(DEFAULT_READ_CHUNK_LINES)
            .clamp(1, MAX_READ_CHUNK_LINES);
        let e_line = if total_lines == 0 {
            1
        } else {
            s_line
                .saturating_add(l_cnt)
                .saturating_sub(1)
                .min(total_lines)
        };
        raw_spans.push((s_line, e_line));
    }

    raw_spans.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut merged: Vec<NormalizedRange> = Vec::with_capacity(raw_spans.len());
    for (s, e) in raw_spans {
        if let Some(last) = merged.last_mut() {
            if s <= last.end_line_inclusive.saturating_add(1) {
                if e > last.end_line_inclusive {
                    last.end_line_inclusive = e;
                }
                last.merged_count += 1;
                continue;
            }
        }
        merged.push(NormalizedRange {
            start_line: s,
            end_line_inclusive: e,
            merged_count: 1,
        });
    }

    Ok(merged)
}

fn render_slice<'a, I>(
    rel_path: &str,
    total_lines: usize,
    start_line: usize,
    requested_end_inclusive: usize,
    lines_iter: I,
    merged_note: Option<usize>,
    repeat_count: Option<usize>,
) -> String
where
    I: Iterator<Item = (usize, &'a str)>,
{
    if total_lines == 0 {
        return format!("Файл: {} (пустой файл, 0 строк)", rel_path);
    }

    let mut rendered_lines: Vec<String> = Vec::new();
    let mut char_budget = MAX_CHUNK_CHARS;
    let mut last_shown_line: Option<usize> = None;
    let mut stopped_early_by_budget = false;

    for (line_no, raw_line) in lines_iter {
        let formatted = format!("{:4} | {}", line_no, format_display_line(raw_line));
        let cost = formatted.chars().count() + 1;
        if !rendered_lines.is_empty() && cost > char_budget {
            stopped_early_by_budget = true;
            break;
        }
        rendered_lines.push(formatted);
        char_budget = char_budget.saturating_sub(cost);
        last_shown_line = Some(line_no);
    }

    let actual_end = last_shown_line.unwrap_or(start_line);
    let has_more_in_file = actual_end < total_lines;
    let next_start = actual_end.saturating_add(1);

    let merge_suffix = match merged_note {
        Some(n) if n > 1 => format!(", объединено {} фрагм.", n),
        _ => String::new(),
    };
    let repeat_suffix = match repeat_count {
        Some(n) if n > 1 => format!(", повторное чтение #{} без изменений mtime", n),
        _ => String::new(),
    };

    let mut out = Vec::with_capacity(rendered_lines.len() + 3);
    out.push(format!(
        "Файл: {} (строки {}..{} из {}, запрошено до {}, has_more={}{}{})",
        rel_path,
        start_line,
        actual_end,
        total_lines,
        requested_end_inclusive,
        has_more_in_file,
        merge_suffix,
        repeat_suffix
    ));
    out.extend(rendered_lines);

    if stopped_early_by_budget && has_more_in_file {
        let remaining = total_lines.saturating_sub(actual_end);
        out.push(format!(
            "[Чанк сокращён по бюджету символов на строке {}: осталось {} строк. Продолжение: fs_read с path=\"{}\", start_line={}, line_count={}]",
            actual_end,
            remaining,
            rel_path,
            next_start,
            DEFAULT_READ_CHUNK_LINES
        ));
    } else if has_more_in_file {
        let remaining = total_lines.saturating_sub(actual_end);
        out.push(format!(
            "[Чанк завершён: осталось {} строк. Для продолжения вызовите fs_read с path=\"{}\", start_line={}, line_count={}]",
            remaining,
            rel_path,
            next_start,
            actual_end.saturating_sub(start_line).saturating_add(1).min(DEFAULT_READ_CHUNK_LINES)
        ));
    }

    out.join("\n")
}

fn read_symbol_snippet(
    rel_path: &str,
    path: &Path,
    all_lines: &[String],
    symbol_query: &str,
    padding: usize,
    repeat_count: Option<usize>,
) -> Result<String> {
    let q = symbol_query.trim();
    if q.is_empty() {
        bail!("Параметр 'symbol' не должен быть пустым");
    }
    let q_lower = q.to_lowercase();
    let symbols = collect_file_symbols(path, all_lines);
    if symbols.is_empty() {
        bail!(
            "В файле '{}' не найдено распознаваемых символов для поиска '{}'",
            rel_path,
            q
        );
    }

    let exact_matches: Vec<&OutlineSymbol> = symbols
        .iter()
        .filter(|s| !s.name.is_empty() && s.name == q)
        .collect();

    let candidates: Vec<&OutlineSymbol> = if !exact_matches.is_empty() {
        exact_matches
    } else {
        let ci_exact: Vec<&OutlineSymbol> = symbols
            .iter()
            .filter(|s| !s.name.is_empty() && s.name.to_lowercase() == q_lower)
            .collect();
        if !ci_exact.is_empty() {
            ci_exact
        } else {
            symbols
                .iter()
                .filter(|s| {
                    s.name.to_lowercase().contains(&q_lower)
                        || s.signature.to_lowercase().contains(&q_lower)
                })
                .collect()
        }
    };

    if candidates.is_empty() {
        let available: Vec<String> = symbols
            .iter()
            .take(15)
            .map(|s| {
                format!(
                    "{} (L{})",
                    if s.name.is_empty() {
                        &s.signature
                    } else {
                        &s.name
                    },
                    s.start_line
                )
            })
            .collect();
        bail!(
            "Символ '{}' не найден в '{}'. Доступные символы: {}",
            q,
            rel_path,
            available.join(", ")
        );
    }

    let chosen = candidates[0];
    let total_lines = all_lines.len();
    let sym_end = chosen
        .end_line
        .unwrap_or(chosen.start_line)
        .max(chosen.start_line);
    let start_line = chosen.start_line.saturating_sub(padding).max(1);
    let end_line = sym_end.saturating_add(padding).min(total_lines.max(1));

    let slice_iter = all_lines[(start_line - 1)..end_line]
        .iter()
        .enumerate()
        .map(|(i, l)| (start_line + i, l.as_str()));

    let mut body = render_slice(
        rel_path,
        total_lines,
        start_line,
        end_line,
        slice_iter,
        None,
        repeat_count,
    );
    if candidates.len() > 1 {
        let other_names: Vec<String> = candidates
            .iter()
            .skip(1)
            .take(6)
            .map(|s| {
                format!(
                    "{} (L{}..{})",
                    if s.name.is_empty() {
                        &s.signature
                    } else {
                        &s.name
                    },
                    s.start_line,
                    s.end_line.unwrap_or(s.start_line)
                )
            })
            .collect();
        body.push_str(&format!(
            "\n[Найдено ещё совпадений по '{}': {}]",
            q,
            other_names.join(", ")
        ));
    }

    Ok(body)
}

fn read_single_range_streaming(
    policy: &SandboxPolicy,
    resolved: &Path,
    rel_path: &str,
    start_line: usize,
    line_count: usize,
    repeat_count: Option<usize>,
) -> Result<String> {
    let reader = BufReader::new(File::open(resolved)?);
    let mut lines_iter = reader.lines().enumerate();
    let mut total_seen = 0usize;
    let mut window_lines: Vec<(usize, String)> = Vec::new();
    let end_target_inclusive = start_line.saturating_add(line_count).saturating_sub(1);

    for (idx, line_res) in lines_iter.by_ref() {
        let line_no = idx + 1;
        let line_str = line_res?;
        total_seen = line_no;
        if line_no >= start_line && line_no <= end_target_inclusive {
            window_lines.push((line_no, line_str));
        } else if line_no > end_target_inclusive {
            if fs::metadata(resolved)?.len() <= policy.max_read_bytes * 4 {
                for (_, rem_res) in lines_iter {
                    let _ = rem_res?;
                    total_seen += 1;
                }
            } else {
                total_seen = end_target_inclusive.saturating_add(1);
            }
            break;
        }
    }

    if total_seen == 0 {
        return Ok(format!("Файл: {} (пустой файл, 0 строк)", rel_path));
    }
    if start_line > total_seen {
        bail!(
            "start_line ({}) превышает общее число строк в файле ({})",
            start_line,
            total_seen
        );
    }

    let iter = window_lines.iter().map(|(ln, s)| (*ln, s.as_str()));
    Ok(render_slice(
        rel_path,
        total_seen,
        start_line,
        end_target_inclusive.min(total_seen),
        iter,
        None,
        repeat_count,
    ))
}

/// Инструмент `fs_read`: чтение текстового файла чанками, диапазонами, по имени символа или в режиме `outline`.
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
    let rel_path = policy.format_relative_to_roots(&resolved);
    let mode = parsed
        .mode
        .as_deref()
        .unwrap_or("lines")
        .trim()
        .to_lowercase();

    let mut file = File::open(&resolved)?;
    let mut head_sample = [0u8; 4096];
    let n = file.read(&mut head_sample)?;
    if is_likely_binary_bytes(&head_sample[..n]) {
        bail!(
            "Файл '{}' похож на бинарный — чтение текста отменено",
            resolved.display()
        );
    }

    let repeat_count = record_and_check_repeat_read(&resolved, &meta);

    if mode != "outline"
        && parsed.ranges.is_none()
        && parsed.symbol.is_none()
        && meta.len() > policy.max_read_bytes
    {
        let start_line = parsed.start_line.unwrap_or(1).max(1);
        let line_count = parsed
            .line_count
            .unwrap_or(DEFAULT_READ_CHUNK_LINES)
            .clamp(1, MAX_READ_CHUNK_LINES);
        return read_single_range_streaming(
            policy,
            &resolved,
            &rel_path,
            start_line,
            line_count,
            repeat_count,
        );
    }

    if meta.len() > policy.max_read_bytes {
        bail!(
            "Файл '{}' слишком большой ({}) для чтения в режиме '{}' / нескольких диапазонов (лимит: {}). Используйте start_line и line_count.",
            resolved.display(),
            format_size_human(meta.len()),
            mode,
            format_size_human(policy.max_read_bytes)
        );
    }

    let reader = BufReader::new(File::open(&resolved)?);
    let all_lines: Vec<String> = reader.lines().collect::<std::io::Result<Vec<_>>>()?;

    if mode == "outline" {
        let mut outline = build_file_outline(&rel_path, &resolved, &all_lines);
        if let Some(n_reads) = repeat_count.filter(|&c| c > 1) {
            outline.push_str(&format!(
                "\n[Повторное чтение #{} без изменений mtime]",
                n_reads
            ));
        }
        return Ok(outline);
    }

    if let Some(sym_query) = parsed.symbol.as_deref() {
        let padding = parsed
            .context_padding
            .unwrap_or(DEFAULT_SYMBOL_PADDING)
            .min(15);
        return read_symbol_snippet(
            &rel_path,
            &resolved,
            &all_lines,
            sym_query,
            padding,
            repeat_count,
        );
    }

    if let Some(ranges) = parsed.ranges {
        let merged = normalize_ranges(&ranges, all_lines.len())?;
        let mut parts = Vec::with_capacity(merged.len());
        for (idx, r) in merged.iter().enumerate() {
            let s_idx = r.start_line.saturating_sub(1);
            let e_idx = r.end_line_inclusive.min(all_lines.len());
            let iter = all_lines[s_idx..e_idx]
                .iter()
                .enumerate()
                .map(|(i, l)| (r.start_line + i, l.as_str()));
            let chunk = render_slice(
                &rel_path,
                all_lines.len(),
                r.start_line,
                r.end_line_inclusive,
                iter,
                Some(r.merged_count),
                repeat_count,
            );
            parts.push(format!("--- Чанк {} ---\n{}", idx + 1, chunk));
        }
        return Ok(parts.join("\n\n"));
    }

    let start_line = parsed.start_line.unwrap_or(1).max(1);
    let line_count = parsed
        .line_count
        .unwrap_or(DEFAULT_READ_CHUNK_LINES)
        .clamp(1, MAX_READ_CHUNK_LINES);
    let max_valid_start = all_lines.len().max(1);
    if start_line > max_valid_start {
        bail!(
            "start_line ({}) превышает общее число строк в файле ({})",
            start_line,
            all_lines.len()
        );
    }

    let s_idx = start_line.saturating_sub(1);
    let req_end_inclusive = if all_lines.is_empty() {
        1
    } else {
        start_line
            .saturating_add(line_count)
            .saturating_sub(1)
            .min(all_lines.len())
    };
    let e_idx = req_end_inclusive.min(all_lines.len());
    let iter = all_lines[s_idx..e_idx]
        .iter()
        .enumerate()
        .map(|(i, l)| (start_line + i, l.as_str()));

    Ok(render_slice(
        &rel_path,
        all_lines.len(),
        start_line,
        req_end_inclusive,
        iter,
        None,
        repeat_count,
    ))
}

use crate::tools::common::{format_size_human, matches_extension, matches_query, parse_args};
use crate::tools::security::{should_skip_dir, SandboxPolicy};
use anyhow::Result;
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_VISITED_ENTRIES: usize = 25_000;

#[derive(Debug, Deserialize, Default)]
struct SearchArgs {
    query: Option<String>,
    path: Option<String>,
    extension: Option<String>,
    extensions: Option<Vec<String>>,
    kind: Option<String>,
    sort_by: Option<String>,
    respect_gitignore: Option<bool>,
    max_results: Option<usize>,
    include_hidden: Option<bool>,
    use_everything: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchKind {
    Any,
    File,
    Dir,
}

impl SearchKind {
    fn from_opt(raw: Option<&str>) -> Self {
        match raw.unwrap_or("any").trim().to_lowercase().as_str() {
            "file" | "files" => Self::File,
            "dir" | "dirs" | "directory" | "directories" => Self::Dir,
            _ => Self::Any,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SortBy {
    Relevance,
    Name,
    Mtime,
}

impl SortBy {
    fn from_opt(raw: Option<&str>) -> Self {
        match raw.unwrap_or("relevance").trim().to_lowercase().as_str() {
            "name" => Self::Name,
            "mtime" | "modified" | "recent" => Self::Mtime,
            _ => Self::Relevance,
        }
    }
}

#[derive(Debug, Clone)]
struct GitignoreRule {
    negated: bool,
    dir_only: bool,
    anchored_to_base: bool,
    pattern: String,
}

#[derive(Debug, Clone)]
struct ScopedGitignore {
    base_dir: PathBuf,
    rules: Vec<GitignoreRule>,
}

impl ScopedGitignore {
    fn from_file(gitignore_path: &Path, base_dir: PathBuf) -> Option<Self> {
        let content = fs::read_to_string(gitignore_path).ok()?;
        let mut rules = Vec::new();

        for raw_line in content.lines() {
            let mut line = raw_line.trim_end_matches('\r').trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            let mut negated = false;
            if let Some(rest) = line.strip_prefix('!') {
                negated = true;
                line = rest.trim();
            }
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            let mut dir_only = false;
            if line.ends_with('/') {
                dir_only = true;
                line = line.trim_end_matches('/');
            }
            line = line.trim_start_matches("./");
            if line.is_empty() {
                continue;
            }

            let anchored_to_base = line.starts_with('/') || line.contains('/');
            let clean_pattern = line.trim_start_matches('/').to_string();
            if clean_pattern.is_empty() {
                continue;
            }

            rules.push(GitignoreRule {
                negated,
                dir_only,
                anchored_to_base,
                pattern: clean_pattern,
            });
        }

        Some(Self { base_dir, rules })
    }

    fn matches_path(&self, candidate: &Path, is_dir: bool) -> Option<bool> {
        let rel = candidate.strip_prefix(&self.base_dir).ok()?;
        let rel_norm = rel.to_string_lossy().replace('\\', "/");
        let rel_trimmed = rel_norm.trim_start_matches('/');
        if rel_trimmed.is_empty() {
            return None;
        }
        let file_name = candidate.file_name()?.to_string_lossy();

        let mut ignored: Option<bool> = None;
        for rule in &self.rules {
            if rule.dir_only && !is_dir {
                continue;
            }
            let target = if rule.anchored_to_base {
                rel_trimmed
            } else {
                file_name.as_ref()
            };

            if crate::tools::common::wildcard_match(&rule.pattern, target) {
                ignored = Some(!rule.negated);
            }
        }
        ignored
    }
}

fn is_ignored_by_git(git_stack: &[ScopedGitignore], candidate: &Path, is_dir: bool) -> bool {
    let mut state = false;
    for scope in git_stack {
        if let Some(m) = scope.matches_path(candidate, is_dir) {
            state = m;
        }
    }
    state
}

#[derive(Debug, Clone)]
struct SearchHit {
    rel_path: String,
    file_name: String,
    is_dir: bool,
    size_bytes: u64,
    mtime_secs: u64,
    relevance_score: u32,
}

struct SearchFilter<'a> {
    query: &'a str,
    extensions: &'a [String],
    kind: SearchKind,
    include_hidden: bool,
    respect_gitignore: bool,
}

fn collect_extensions(single: Option<&str>, many: Option<&[String]>) -> Vec<String> {
    let mut exts = Vec::new();
    if let Some(s) = single {
        let clean = s.trim().trim_start_matches('.').to_lowercase();
        if !clean.is_empty() {
            exts.push(clean);
        }
    }
    if let Some(list) = many {
        for item in list {
            let clean = item.trim().trim_start_matches('.').to_lowercase();
            if !clean.is_empty() && !exts.contains(&clean) {
                exts.push(clean);
            }
        }
    }
    exts
}

fn matches_any_extension(exts: &[String], path: &Path) -> bool {
    if exts.is_empty() {
        return true;
    }
    exts.iter()
        .any(|ext| matches_extension(Some(ext.as_str()), path))
}

fn compute_relevance(query: &str, file_name: &str, rel_path: &str, is_dir: bool) -> u32 {
    let q = query.trim().to_lowercase();
    let name_l = file_name.to_lowercase();
    let rel_l = rel_path.to_lowercase();

    let mut score: u32 = if q.is_empty() || q == "*" {
        500
    } else if name_l == q {
        100
    } else if name_l.starts_with(&q) {
        200
    } else if name_l.contains(&q) {
        300
    } else if rel_l.contains(&q) {
        450
    } else {
        600
    };

    if is_dir && q.is_empty() {
        score += 20;
    }

    let depth_penalty = rel_l.matches('/').count().min(20) as u32 * 3;
    let len_penalty = (rel_l.len().min(120) / 6) as u32;
    score + depth_penalty + len_penalty
}

fn mtime_as_secs(meta: &fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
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
        "E:\\Apps\\Everything\\es.exe",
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
    filter: &SearchFilter<'_>,
    limit: usize,
) -> Option<Vec<SearchHit>> {
    let q_trimmed = filter.query.trim();
    let mut pattern = if q_trimmed.is_empty() {
        "*".to_string()
    } else if q_trimmed.contains('*') || q_trimmed.contains('?') {
        q_trimmed.to_string()
    } else {
        format!("*{}*", q_trimmed)
    };

    if filter.extensions.len() == 1 {
        let ext = &filter.extensions[0];
        if !pattern.to_lowercase().ends_with(&format!(".{}", ext)) {
            pattern = format!("{}.{}", pattern, ext);
        }
    }

    let root_str = search_root.to_string_lossy().to_string();
    let max_fetch = limit.saturating_mul(3).clamp(50, 600).to_string();

    let mut args_vec: Vec<String> =
        vec!["-path".to_string(), root_str, "-n".to_string(), max_fetch];
    match filter.kind {
        SearchKind::File => args_vec.push("/a-d".to_string()),
        SearchKind::Dir => args_vec.push("/ad".to_string()),
        SearchKind::Any => {}
    }
    args_vec.push(pattern);

    let output = Command::new(es_path).args(&args_vec).output().ok()?;
    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut hits = Vec::new();

    for line in stdout.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let Ok(auth_path) = policy.resolve_and_authorize(line) else {
            continue;
        };
        if auth_path == search_root {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&auth_path) else {
            continue;
        };
        let is_dir = meta.is_dir();
        if is_dir
            && should_skip_dir(
                &auth_path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default(),
                filter.include_hidden,
            )
        {
            continue;
        }

        match filter.kind {
            SearchKind::Any => {}
            SearchKind::File => {
                if is_dir {
                    continue;
                }
            }
            SearchKind::Dir => {
                if !is_dir {
                    continue;
                }
            }
        }

        if !is_dir && !matches_any_extension(filter.extensions, &auth_path) {
            continue;
        }
        if is_dir && !filter.extensions.is_empty() {
            continue;
        }

        let file_name = auth_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| auth_path.display().to_string());
        let rel = policy.format_relative_to_roots(&auth_path);

        if !matches_query(filter.query, &rel, &file_name) {
            continue;
        }

        let size_bytes = if is_dir { 0 } else { meta.len() };
        let mtime_secs = mtime_as_secs(&meta);
        let relevance_score = compute_relevance(filter.query, &file_name, &rel, is_dir);

        hits.push(SearchHit {
            rel_path: rel,
            file_name,
            is_dir,
            size_bytes,
            mtime_secs,
            relevance_score,
        });
    }

    Some(hits)
}

fn collect_search_matches(
    policy: &SandboxPolicy,
    dir: &Path,
    filter: &SearchFilter<'_>,
    git_stack: &mut Vec<ScopedGitignore>,
    visited: &mut usize,
    truncated_scan: &mut bool,
    out: &mut Vec<SearchHit>,
) {
    if *visited >= MAX_VISITED_ENTRIES {
        *truncated_scan = true;
        return;
    }

    let mut pushed_gitignore = false;
    if filter.respect_gitignore {
        let gi_path = dir.join(".gitignore");
        if gi_path.is_file() {
            if let Some(scope) = ScopedGitignore::from_file(&gi_path, dir.to_path_buf()) {
                git_stack.push(scope);
                pushed_gitignore = true;
            }
        }
    }

    let Ok(entries) = fs::read_dir(dir) else {
        if pushed_gitignore {
            git_stack.pop();
        }
        return;
    };

    for entry in entries.flatten() {
        *visited += 1;
        if *visited >= MAX_VISITED_ENTRIES {
            *truncated_scan = true;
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
        let is_dir = meta.is_dir();

        if is_dir && should_skip_dir(&name, filter.include_hidden) {
            continue;
        }
        if !is_dir && !filter.include_hidden && name.starts_with('.') && name != ".gitignore" {
            continue;
        }
        if filter.respect_gitignore && is_ignored_by_git(git_stack, &path, is_dir) {
            continue;
        }

        let rel = policy.format_relative_to_roots(&path);
        let mtime_secs = mtime_as_secs(&meta);

        if is_dir {
            let kind_ok = matches!(filter.kind, SearchKind::Any | SearchKind::Dir);
            if kind_ok && filter.extensions.is_empty() && matches_query(filter.query, &rel, &name) {
                out.push(SearchHit {
                    rel_path: format!("{}/", rel),
                    file_name: name.clone(),
                    is_dir: true,
                    size_bytes: 0,
                    mtime_secs,
                    relevance_score: compute_relevance(filter.query, &name, &rel, true),
                });
            }
            collect_search_matches(
                policy,
                &path,
                filter,
                git_stack,
                visited,
                truncated_scan,
                out,
            );
        } else if meta.is_file() {
            let kind_ok = matches!(filter.kind, SearchKind::Any | SearchKind::File);
            if kind_ok
                && matches_any_extension(filter.extensions, &path)
                && matches_query(filter.query, &rel, &name)
            {
                let relevance_score = compute_relevance(filter.query, &name, &rel, false);
                out.push(SearchHit {
                    rel_path: rel,
                    file_name: name.clone(),
                    is_dir: false,
                    size_bytes: meta.len(),
                    mtime_secs,
                    relevance_score,
                });
            }
        }
    }

    if pushed_gitignore {
        git_stack.pop();
    }
}

fn sort_hits(hits: &mut [SearchHit], sort_by: SortBy) {
    match sort_by {
        SortBy::Relevance => {
            hits.sort_by(|a, b| {
                a.relevance_score
                    .cmp(&b.relevance_score)
                    .then_with(|| a.file_name.to_lowercase().cmp(&b.file_name.to_lowercase()))
                    .then_with(|| a.rel_path.len().cmp(&b.rel_path.len()))
            });
        }
        SortBy::Name => {
            hits.sort_by(|a, b| {
                b.is_dir
                    .cmp(&a.is_dir)
                    .then_with(|| a.rel_path.to_lowercase().cmp(&b.rel_path.to_lowercase()))
            });
        }
        SortBy::Mtime => {
            hits.sort_by(|a, b| {
                b.mtime_secs
                    .cmp(&a.mtime_secs)
                    .then_with(|| a.rel_path.to_lowercase().cmp(&b.rel_path.to_lowercase()))
            });
        }
    }
}

fn format_hit_line(hit: &SearchHit, sort_by: SortBy) -> String {
    let size_part = if hit.is_dir {
        "<DIR>".to_string()
    } else {
        format_size_human(hit.size_bytes)
    };

    if sort_by == SortBy::Mtime && hit.mtime_secs > 0 {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(hit.mtime_secs);
        let age_sec = now_secs.saturating_sub(hit.mtime_secs);
        format!("{}  [{} | {}с назад]", hit.rel_path, size_part, age_sec)
    } else {
        format!("{}  [{}]", hit.rel_path, size_part)
    }
}

/// Инструмент `fs_search`: поиск файлов и папок по имени/маске/расширению с ранжированием и `.gitignore`.
pub fn tool_fs_search(policy: &SandboxPolicy, args: &Value) -> Result<String> {
    let parsed: SearchArgs = parse_args(args)?;
    let search_root = policy.resolve_and_authorize(parsed.path.as_deref().unwrap_or("."))?;
    let query = parsed.query.unwrap_or_default();
    let limit = parsed
        .max_results
        .unwrap_or(policy.max_search_results)
        .clamp(1, 200);
    let include_hidden = parsed.include_hidden.unwrap_or(false);
    let respect_gitignore = parsed.respect_gitignore.unwrap_or(true);
    let use_everything = parsed.use_everything.unwrap_or(true);
    let kind = SearchKind::from_opt(parsed.kind.as_deref());
    let sort_by = SortBy::from_opt(parsed.sort_by.as_deref());
    let extensions = collect_extensions(parsed.extension.as_deref(), parsed.extensions.as_deref());

    let filter = SearchFilter {
        query: &query,
        extensions: &extensions,
        kind,
        include_hidden,
        respect_gitignore,
    };

    let mut backend = "fs_walk";
    let mut hits: Vec<SearchHit> = Vec::new();
    let mut truncated_scan = false;

    if use_everything && !respect_gitignore {
        if let Some(es_path) = find_everything_cli() {
            if let Some(es_hits) =
                search_via_everything(&es_path, policy, &search_root, &filter, limit)
            {
                backend = "everything(es.exe)";
                hits = es_hits;
            }
        }
    }

    if backend == "fs_walk" {
        let mut git_stack = Vec::new();
        let mut visited = 0usize;
        collect_search_matches(
            policy,
            &search_root,
            &filter,
            &mut git_stack,
            &mut visited,
            &mut truncated_scan,
            &mut hits,
        );
    }

    if hits.is_empty() {
        return Ok(format!(
            "Поиск [{}] в '{}': совпадений не найдено (query='{}').",
            backend,
            search_root.display(),
            query
        ));
    }

    sort_hits(&mut hits, sort_by);
    let total_candidates = hits.len();
    let shown: Vec<String> = hits
        .into_iter()
        .take(limit)
        .map(|h| format_hit_line(&h, sort_by))
        .collect();

    let mut meta_notes = Vec::new();
    if total_candidates > shown.len() {
        meta_notes.push(format!("показано {} из {}", shown.len(), total_candidates));
    } else {
        meta_notes.push(format!("найдено {}", shown.len()));
    }
    if truncated_scan {
        meta_notes.push(format!("обход ограничен {} записями", MAX_VISITED_ENTRIES));
    }

    Ok(format!(
        "Поиск [{}] в '{}' ({}):\n{}",
        backend,
        search_root.display(),
        meta_notes.join(", "),
        shown.join("\n")
    ))
}

use crate::lexicons::tree_ignore::is_ignored_tree_dir_name;
use crate::tools::common::{format_size_human, matches_extension, parse_args, wildcard_match};
use crate::tools::security::{should_skip_dir, SandboxPolicy};
use anyhow::Result;
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

const DEFAULT_MAX_DEPTH: usize = 4;
const MAX_ALLOWED_DEPTH: usize = 12;
const DEFAULT_MAX_ENTRIES: usize = 250;
const MAX_ALLOWED_ENTRIES: usize = 1500;

#[derive(Debug, Deserialize, Default)]
struct TreeArgs {
    path: Option<String>,
    max_depth: Option<usize>,
    max_entries: Option<usize>,
    include_hidden: Option<bool>,
    dirs_only: Option<bool>,
    extension: Option<String>,
    show_size: Option<bool>,
    respect_gitignore: Option<bool>,
    use_ignore_lexicon: Option<bool>,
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

            if wildcard_match(&rule.pattern, target) {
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
struct ChildNode {
    path: PathBuf,
    name: String,
    is_dir: bool,
    size_bytes: u64,
}

struct TreeRenderOptions<'a> {
    max_depth: usize,
    max_entries: usize,
    include_hidden: bool,
    dirs_only: bool,
    extension: Option<&'a str>,
    show_size: bool,
    respect_gitignore: bool,
    use_ignore_lexicon: bool,
}

struct TreeStats {
    shown_dirs: usize,
    shown_files: usize,
    truncated_by_entries: bool,
    truncated_by_depth: bool,
}

fn should_skip_candidate(
    policy: &SandboxPolicy,
    path: &Path,
    name: &str,
    is_dir: bool,
    git_stack: &[ScopedGitignore],
    opts: &TreeRenderOptions<'_>,
) -> bool {
    if policy.check_sensitive_path(path).is_err() {
        return true;
    }
    if is_dir {
        if should_skip_dir(name, opts.include_hidden) {
            return true;
        }
        if opts.use_ignore_lexicon && is_ignored_tree_dir_name(name) {
            return true;
        }
    } else if !opts.include_hidden && name.starts_with('.') && name != ".gitignore" {
        return true;
    }

    if opts.respect_gitignore && is_ignored_by_git(git_stack, path, is_dir) {
        return true;
    }

    false
}

fn read_sorted_children(
    policy: &SandboxPolicy,
    dir: &Path,
    git_stack: &[ScopedGitignore],
    opts: &TreeRenderOptions<'_>,
) -> Vec<ChildNode> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };

    let mut children = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let is_dir = meta.is_dir();

        if should_skip_candidate(policy, &path, &name, is_dir, git_stack, opts) {
            continue;
        }

        if !is_dir {
            if opts.dirs_only {
                continue;
            }
            if !matches_extension(opts.extension, &path) {
                continue;
            }
        }

        children.push(ChildNode {
            path,
            name,
            is_dir,
            size_bytes: if is_dir { 0 } else { meta.len() },
        });
    }

    children.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });

    children
}

fn render_tree_recursive(
    policy: &SandboxPolicy,
    dir: &Path,
    prefix: &str,
    depth: usize,
    opts: &TreeRenderOptions<'_>,
    git_stack: &mut Vec<ScopedGitignore>,
    out_lines: &mut Vec<String>,
    stats: &mut TreeStats,
) {
    if out_lines.len() >= opts.max_entries {
        stats.truncated_by_entries = true;
        return;
    }
    if depth >= opts.max_depth {
        stats.truncated_by_depth = true;
        return;
    }

    let mut pushed_gitignore = false;
    if opts.respect_gitignore {
        let gi_path = dir.join(".gitignore");
        if gi_path.is_file() {
            if let Some(scope) = ScopedGitignore::from_file(&gi_path, dir.to_path_buf()) {
                git_stack.push(scope);
                pushed_gitignore = true;
            }
        }
    }

    let children = read_sorted_children(policy, dir, git_stack, opts);
    let total = children.len();

    for (idx, child) in children.into_iter().enumerate() {
        if out_lines.len() >= opts.max_entries {
            stats.truncated_by_entries = true;
            break;
        }

        let is_last = idx + 1 == total;
        let connector = if is_last { "└── " } else { "├── " };

        if child.is_dir {
            stats.shown_dirs += 1;
            out_lines.push(format!("{}{}{}/", prefix, connector, child.name));

            let next_prefix = format!("{}{}", prefix, if is_last { "    " } else { "│   " });
            render_tree_recursive(
                policy,
                &child.path,
                &next_prefix,
                depth + 1,
                opts,
                git_stack,
                out_lines,
                stats,
            );
        } else {
            stats.shown_files += 1;
            if opts.show_size {
                out_lines.push(format!(
                    "{}{}{} ({})",
                    prefix,
                    connector,
                    child.name,
                    format_size_human(child.size_bytes)
                ));
            } else {
                out_lines.push(format!("{}{}{}", prefix, connector, child.name));
            }
        }
    }

    if pushed_gitignore {
        git_stack.pop();
    }
}

/// Инструмент `fs_tree`: древовидная структура каталога с фильтрами, `.gitignore` и словарём игнорируемых папок.
pub fn tool_fs_tree(policy: &SandboxPolicy, args: &Value) -> Result<String> {
    let parsed: TreeArgs = parse_args(args)?;
    let root = policy.resolve_and_authorize(parsed.path.as_deref().unwrap_or("."))?;
    let max_depth = parsed
        .max_depth
        .unwrap_or(DEFAULT_MAX_DEPTH)
        .clamp(1, MAX_ALLOWED_DEPTH);
    let max_entries = parsed
        .max_entries
        .unwrap_or(DEFAULT_MAX_ENTRIES)
        .clamp(1, MAX_ALLOWED_ENTRIES);

    let opts = TreeRenderOptions {
        max_depth,
        max_entries,
        include_hidden: parsed.include_hidden.unwrap_or(false),
        dirs_only: parsed.dirs_only.unwrap_or(false),
        extension: parsed.extension.as_deref(),
        show_size: parsed.show_size.unwrap_or(true),
        respect_gitignore: parsed.respect_gitignore.unwrap_or(true),
        use_ignore_lexicon: parsed.use_ignore_lexicon.unwrap_or(true),
    };

    let rel_root = policy.format_relative_to_roots(&root);
    let mut lines = vec![format!("{}/", rel_root)];
    let mut git_stack = Vec::new();
    let mut stats = TreeStats {
        shown_dirs: 0,
        shown_files: 0,
        truncated_by_entries: false,
        truncated_by_depth: false,
    };

    render_tree_recursive(
        policy,
        &root,
        "",
        0,
        &opts,
        &mut git_stack,
        &mut lines,
        &mut stats,
    );

    let mut summary = vec![format!(
        "каталогов: {}, файлов: {}, глубина: {}",
        stats.shown_dirs, stats.shown_files, opts.max_depth
    )];
    if stats.truncated_by_entries {
        summary.push(format!("лимит {} записей достигнут", opts.max_entries));
    }
    if stats.truncated_by_depth {
        summary.push("часть веток скрыта max_depth".to_string());
    }

    lines.push(String::new());
    lines.push(format!("[Итого: {}]", summary.join(", ")));

    Ok(lines.join("\n"))
}

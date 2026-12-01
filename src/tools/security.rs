use crate::lexicons::security::{BLOCKED_EXTENSIONS, BLOCKED_FILENAMES, SKIP_DIRS_DEFAULT};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};

const DEFAULT_SANDBOX_ROOT: &str = "E:\\Jarvis";
const SANDBOX_CONFIG_PATH: &str = "data/config/sandbox.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxPolicy {
    pub allowed_roots: Vec<PathBuf>,
    pub blocked_filenames: Vec<String>,
    pub blocked_extensions: Vec<String>,
    pub max_read_bytes: u64,
    pub max_search_results: usize,
    pub max_grep_matches: usize,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        let mut roots = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            roots.push(cwd);
        }
        let default_root = PathBuf::from(DEFAULT_SANDBOX_ROOT);
        if !roots.iter().any(|r| paths_equal_lossy(r, &default_root)) {
            roots.push(default_root);
        }

        Self {
            allowed_roots: roots,
            blocked_filenames: BLOCKED_FILENAMES.iter().map(|s| s.to_lowercase()).collect(),
            blocked_extensions: BLOCKED_EXTENSIONS
                .iter()
                .map(|s| s.to_lowercase())
                .collect(),
            max_read_bytes: 512 * 1024, // 512 КБ сырого текста за один вызов fs_read
            max_search_results: 100,
            max_grep_matches: 80,
        }
    }
}

pub fn normalize_windows_path(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    let stripped = raw
        .strip_prefix("\\\\?\\UNC\\")
        .map(|rest| format!("\\\\{}", rest))
        .or_else(|| raw.strip_prefix("\\\\?\\").map(|rest| rest.to_string()))
        .unwrap_or_else(|| raw.into_owned());

    let mut clean = PathBuf::new();
    for comp in Path::new(&stripped).components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    clean
}

pub fn paths_equal_lossy(a: &Path, b: &Path) -> bool {
    let na = normalize_windows_path(a)
        .to_string_lossy()
        .replace('/', "\\")
        .to_lowercase();
    let nb = normalize_windows_path(b)
        .to_string_lossy()
        .replace('/', "\\")
        .to_lowercase();
    na == nb
}

fn is_prefix_path(root: &Path, candidate: &Path) -> bool {
    let r = normalize_windows_path(root)
        .to_string_lossy()
        .replace('/', "\\")
        .to_lowercase();
    let r_trimmed = r.trim_end_matches('\\');
    let c = normalize_windows_path(candidate)
        .to_string_lossy()
        .replace('/', "\\")
        .to_lowercase();
    let c_trimmed = c.trim_end_matches('\\');

    if r_trimmed.is_empty() {
        return true;
    }
    c_trimmed == r_trimmed || c_trimmed.starts_with(&format!("{}\\", r_trimmed))
}

impl SandboxPolicy {
    pub fn load_or_init() -> Self {
        let cfg_path = PathBuf::from(SANDBOX_CONFIG_PATH);
        if cfg_path.exists() {
            if let Ok(raw) = fs::read_to_string(&cfg_path) {
                if let Ok(mut policy) = serde_json::from_str::<Self>(&raw) {
                    policy.allowed_roots = policy
                        .allowed_roots
                        .into_iter()
                        .map(|r| {
                            fs::canonicalize(&r)
                                .map(|c| normalize_windows_path(&c))
                                .unwrap_or_else(|_| normalize_windows_path(&r))
                        })
                        .collect();
                    if policy.allowed_roots.is_empty() {
                        policy.allowed_roots = Self::default().allowed_roots;
                    }
                    return policy;
                }
            }
        }

        let policy = Self::default();
        let _ = policy.save();
        policy
    }

    pub fn save(&self) -> Result<()> {
        let cfg_path = PathBuf::from(SANDBOX_CONFIG_PATH);
        if let Some(parent) = cfg_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("Не удалось создать папку конфига: {}", parent.display())
                })?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(&cfg_path, json)?;
        Ok(())
    }

    pub fn canonical_roots(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = Vec::new();
        for root in &self.allowed_roots {
            let resolved = fs::canonicalize(root)
                .map(|c| normalize_windows_path(&c))
                .unwrap_or_else(|_| normalize_windows_path(root));
            if !out
                .iter()
                .any(|existing: &PathBuf| paths_equal_lossy(existing, &resolved))
            {
                out.push(resolved);
            }
        }
        out
    }

    pub fn primary_root(&self) -> PathBuf {
        self.canonical_roots()
            .into_iter()
            .next()
            .unwrap_or_else(|| normalize_windows_path(Path::new(DEFAULT_SANDBOX_ROOT)))
    }

    /// Проверяет, что путь находится внутри хотя бы одного разрешённого корня песочницы.
    /// Если путь уже существует — каноникализирует его (раскрывая симлинки/junctions).
    /// Если путь ещё не создан — каноникализирует ближайшего существующего родителя.
    pub fn resolve_and_authorize(&self, raw_input: &str) -> Result<PathBuf> {
        let trimmed = raw_input.trim().trim_matches('"');
        let roots = self.canonical_roots();
        if roots.is_empty() {
            bail!("Песочница не настроена: нет разрешённых корневых директорий");
        }

        let input_path = if trimmed.is_empty() || trimmed == "." {
            roots[0].clone()
        } else {
            let p = PathBuf::from(trimmed);
            if p.is_absolute() {
                p
            } else {
                roots[0].join(p)
            }
        };

        let resolved = if input_path.exists() {
            let canon = fs::canonicalize(&input_path).with_context(|| {
                format!(
                    "Не удалось каноникализировать путь: {}",
                    input_path.display()
                )
            })?;
            normalize_windows_path(&canon)
        } else {
            let normalized = normalize_windows_path(&input_path);
            let mut ancestor = normalized.as_path();
            let mut tail_parts = Vec::new();
            while !ancestor.exists() {
                let name = ancestor
                    .file_name()
                    .ok_or_else(|| anyhow!("Некорректный путь: {}", normalized.display()))?
                    .to_os_string();
                tail_parts.push(name);
                ancestor = ancestor.parent().ok_or_else(|| {
                    anyhow!(
                        "Родительская директория не найдена: {}",
                        normalized.display()
                    )
                })?;
            }
            let canon_ancestor =
                normalize_windows_path(&fs::canonicalize(ancestor).with_context(|| {
                    format!(
                        "Не удалось проверить родительский путь: {}",
                        ancestor.display()
                    )
                })?);
            let mut built = canon_ancestor;
            for part in tail_parts.into_iter().rev() {
                built.push(part);
            }
            normalize_windows_path(&built)
        };

        let is_allowed = roots.iter().any(|root| is_prefix_path(root, &resolved));
        if !is_allowed {
            bail!(
                "Доступ запрещён песочницей: путь '{}' выходит за пределы разрешённых директорий",
                resolved.display()
            );
        }

        self.check_sensitive_path(&resolved)?;
        Ok(resolved)
    }

    pub fn check_sensitive_path(&self, path: &Path) -> Result<()> {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            let lower_name = name.to_lowercase();
            if self.blocked_filenames.iter().any(|b| lower_name == *b) {
                bail!(
                    "Доступ к чувствительному файлу '{}' заблокирован политикой безопасности",
                    name
                );
            }
            if lower_name.starts_with(".env") {
                bail!(
                    "Доступ к файлу окружения '{}' заблокирован политикой безопасности",
                    name
                );
            }
            for ext in &self.blocked_extensions {
                if lower_name.ends_with(ext) {
                    bail!(
                        "Доступ к файлу с защищённым расширением '{}' заблокирован",
                        name
                    );
                }
            }
        }
        Ok(())
    }

    pub fn format_relative_to_roots(&self, path: &Path) -> String {
        let norm = normalize_windows_path(path);
        for root in self.canonical_roots() {
            if let Ok(rel) = norm.strip_prefix(&root) {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if rel_str.is_empty() {
                    return ".".to_string();
                }
                return rel_str;
            }
        }
        norm.to_string_lossy().to_string()
    }
}

pub fn should_skip_dir(name: &str, include_hidden_or_build: bool) -> bool {
    if include_hidden_or_build {
        return false;
    }
    let lower = name.to_lowercase();
    SKIP_DIRS_DEFAULT.iter().any(|d| *d == lower)
}

pub fn is_likely_binary_bytes(bytes: &[u8]) -> bool {
    let sample_len = bytes.len().min(8192);
    if sample_len == 0 {
        return false;
    }
    let slice = &bytes[..sample_len];
    if slice.contains(&0u8) {
        return true;
    }
    let non_text = slice
        .iter()
        .filter(|&&b| b < 0x09 || (0x0E..0x20).contains(&b) || b == 0x7F)
        .count();
    (non_text as f64 / sample_len as f64) > 0.15
}

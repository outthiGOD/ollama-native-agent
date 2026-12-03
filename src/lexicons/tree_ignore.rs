/// Словари каталогов, которые по умолчанию стоит пропускать при построении дерева (`fs_tree`).

/// Системные каталоги контроля версий, IDE и служебных метаданных.
pub const VCS_AND_IDE_DIRS: &[&str] = &[
    ".git", ".hg", ".svn", ".idea", ".vscode", ".vs", ".gradle", ".cargo",
];

/// Каталоги сборок, артефактов компиляции, зависимостей и виртуальных окружений.
pub const BUILD_AND_ENV_DIRS: &[&str] = &[
    "target",
    "node_modules",
    "dist",
    "build",
    "out",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".parcel-cache",
    ".turbo",
    ".vite",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "bin",
    "obj",
    "pkg",
];

/// Временные каталоги, логи, отчёты покрытия и общие кэши.
pub const CACHE_AND_TEMP_DIRS: &[&str] = &[
    "coverage",
    ".coverage",
    "tmp",
    "temp",
    "logs",
    ".cache",
    ".sass-cache",
];

/// Возвращает `true`, если имя директории входит в словари пропускаемых папок `fs_tree`.
pub fn is_ignored_tree_dir_name(name: &str) -> bool {
    let lower = name.to_lowercase();
    VCS_AND_IDE_DIRS.iter().any(|d| *d == lower)
        || BUILD_AND_ENV_DIRS.iter().any(|d| *d == lower)
        || CACHE_AND_TEMP_DIRS.iter().any(|d| *d == lower)
}

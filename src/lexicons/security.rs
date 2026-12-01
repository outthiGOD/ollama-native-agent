pub const BLOCKED_FILENAMES: &[&str] = &[
    ".env",
    "secrets.json",
    "credentials.json",
    "token.json",
    "id_rsa",
    "id_ed25519",
];

pub const BLOCKED_EXTENSIONS: &[&str] = &[
    ".env", ".pfx", ".p12", ".key", ".pem", ".crt", ".cer", ".der", ".secret", ".kdbx",
];

pub const SKIP_DIRS_DEFAULT: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".idea",
    ".vscode",
    "__pycache__",
];

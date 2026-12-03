use crate::tools::common::{format_size_human, parse_args};
use crate::tools::security::{is_likely_binary_bytes, SandboxPolicy};
use anyhow::{anyhow, bail, Result};
use serde::Deserialize;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Deserialize, Default)]
struct StatArgs {
    path: Option<String>,
    compact: Option<bool>,
}

fn format_age_human(age_secs: u64) -> String {
    if age_secs < 60 {
        return format!("{}с назад", age_secs);
    }
    let mins = age_secs / 60;
    if mins < 60 {
        let secs = age_secs % 60;
        return format!("{}мин {}с назад", mins, secs);
    }
    let hours = mins / 60;
    if hours < 24 {
        let rem_mins = mins % 60;
        return format!("{}ч {}мин назад", hours, rem_mins);
    }
    let days = hours / 24;
    let rem_hours = hours % 24;
    format!("{}д {}ч назад", days, rem_hours)
}

fn format_utc_timestamp(secs: u64) -> String {
    // Простой перевод unix epoch секунд в YYYY-MM-DD HH:MM:SS UTC без внешних крейтов
    let days_since_epoch = (secs / 86_400) as i64;
    let sec_of_day = secs % 86_400;
    let hour = sec_of_day / 3_600;
    let minute = (sec_of_day % 3_600) / 60;
    let second = sec_of_day % 60;

    // Алгоритм Ховарда Хиннанта для григорианского календаря от 1970-01-01
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC",
        year, m, d, hour, minute, second
    )
}

fn compute_fnv1a_64_and_lines(path: &Path, inspect_lines: bool) -> Result<(u64, Option<usize>)> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut line_count: usize = 0;
    let mut buf = Vec::new();

    loop {
        buf.clear();
        let bytes_read = reader.read_until(b'\n', &mut buf)?;
        if bytes_read == 0 {
            break;
        }
        for &b in &buf {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        if inspect_lines {
            line_count += 1;
        }
    }

    Ok((hash, inspect_lines.then_some(line_count)))
}

fn inspect_file_details(policy: &SandboxPolicy, path: &Path, size_bytes: u64) -> String {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "<нет>".to_string());

    let mut is_binary = false;
    if size_bytes > 0 {
        if let Ok(mut f) = File::open(path) {
            let mut sample = [0u8; 4096];
            if let Ok(n) = f.read(&mut sample) {
                is_binary = is_likely_binary_bytes(&sample[..n]);
            }
        }
    }

    let kind_label = if is_binary { "binary" } else { "text" };
    let can_hash_and_count = !is_binary && size_bytes <= policy.max_read_bytes;

    if can_hash_and_count {
        if let Ok((hash, lines_opt)) = compute_fnv1a_64_and_lines(path, true) {
            let lines_part = lines_opt
                .map(|c| format!(", строк: {}", c))
                .unwrap_or_default();
            return format!(
                "расширение: {}, формат: {}{}, fnv1a64: {:016x}",
                ext, kind_label, lines_part, hash
            );
        }
    }

    format!("расширение: {}, формат: {}", ext, kind_label)
}

fn inspect_dir_details(policy: &SandboxPolicy, dir: &Path) -> String {
    let Ok(entries) = fs::read_dir(dir) else {
        return "прямых элементов: недоступно".to_string();
    };

    let mut dirs_count = 0usize;
    let mut files_count = 0usize;
    for entry in entries.flatten() {
        let p = entry.path();
        if policy.check_sensitive_path(&p).is_err() {
            continue;
        }
        if let Ok(m) = entry.metadata() {
            if m.is_dir() {
                dirs_count += 1;
            } else if m.is_file() {
                files_count += 1;
            }
        }
    }

    format!(
        "прямых элементов: {} (папок: {}, файлов: {})",
        dirs_count + files_count,
        dirs_count,
        files_count
    )
}

fn inspect_symlink_details(policy: &SandboxPolicy, link_path: &Path) -> String {
    let Ok(target) = fs::read_link(link_path) else {
        return "цель ссылки: не удалось прочитать".to_string();
    };
    let target_display = target.display().to_string();

    if policy.check_sensitive_path(&target).is_err() {
        return format!("цель ссылки: '{}' [ограничено политикой]", target_display);
    }

    match fs::metadata(link_path) {
        Ok(m) => {
            let kind = if m.is_dir() {
                "directory"
            } else if m.is_file() {
                "file"
            } else {
                "other"
            };
            format!("цель ссылки: '{}' [валидна, {}]", target_display, kind)
        }
        Err(_) => format!("цель ссылки: '{}' [битая/недоступна]", target_display),
    }
}

/// Инструмент `fs_stat`: подробные метаданные файла, каталога или символической ссылки в песочнице.
pub fn tool_fs_stat(policy: &SandboxPolicy, args: &Value) -> Result<String> {
    let parsed: StatArgs = parse_args(args)?;
    let raw_path = parsed
        .path
        .as_deref()
        .ok_or_else(|| anyhow!("Параметр 'path' обязателен для fs_stat"))?;
    let resolved = policy.resolve_and_authorize(raw_path)?;
    let compact = parsed.compact.unwrap_or(false);

    if !resolved.exists() {
        if let Ok(link_meta) = fs::symlink_metadata(&resolved) {
            if link_meta.file_type().is_symlink() {
                let rel = policy.format_relative_to_roots(&resolved);
                let link_info = inspect_symlink_details(policy, &resolved);
                return Ok(format!(
                    "Путь: {}\nТип: symlink (сломанная ссылка)\n{}",
                    rel, link_info
                ));
            }
        }
        bail!("Путь '{}' не найден", resolved.display());
    }

    let sym_meta = fs::symlink_metadata(&resolved)?;
    let meta = fs::metadata(&resolved).unwrap_or_else(|_| sym_meta.clone());
    let is_symlink = sym_meta.file_type().is_symlink();

    let kind = if is_symlink {
        "symlink"
    } else if meta.is_dir() {
        "directory"
    } else if meta.is_file() {
        "file"
    } else {
        "other"
    };

    let size_str = if meta.is_dir() {
        "-".to_string()
    } else {
        format!("{} ({} Б)", format_size_human(meta.len()), meta.len())
    };

    let (mtime_utc, age_str, age_secs_opt) = match meta.modified() {
        Ok(mod_time) => {
            let now = SystemTime::now();
            let mod_secs = mod_time
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let age_secs = now
                .duration_since(mod_time)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            (
                format_utc_timestamp(mod_secs),
                format_age_human(age_secs),
                Some(age_secs),
            )
        }
        Err(_) => ("недоступно".to_string(), "недоступно".to_string(), None),
    };

    let rel = policy.format_relative_to_roots(&resolved);
    let readonly = meta.permissions().readonly();

    if compact {
        let mut parts = vec![
            format!("путь={}", rel),
            format!("тип={}", kind),
            format!(
                "размер={}",
                if meta.is_dir() {
                    "<DIR>".to_string()
                } else {
                    format_size_human(meta.len())
                }
            ),
            format!("readonly={}", readonly),
            format!("mtime={}", age_str),
        ];
        if meta.is_file() {
            parts.push(inspect_file_details(policy, &resolved, meta.len()));
        } else if meta.is_dir() {
            parts.push(inspect_dir_details(policy, &resolved));
        }
        if is_symlink {
            parts.push(inspect_symlink_details(policy, &resolved));
        }
        return Ok(parts.join(" | "));
    }

    let mut lines = vec![
        format!("Путь: {}", rel),
        format!("Тип: {}", kind),
        format!("Размер: {}", size_str),
        format!("Только чтение: {}", readonly),
        format!("Изменён: {} ({})", mtime_utc, age_str),
    ];

    if let Some(secs) = age_secs_opt {
        lines.push(format!("Возраст в секундах: {}", secs));
    }

    if meta.is_file() {
        lines.push(format!(
            "Файл: {}",
            inspect_file_details(policy, &resolved, meta.len())
        ));
    } else if meta.is_dir() {
        lines.push(format!(
            "Каталог: {}",
            inspect_dir_details(policy, &resolved)
        ));
    }

    if is_symlink {
        lines.push(format!(
            "Ссылка: {}",
            inspect_symlink_details(policy, &resolved)
        ));
    }

    Ok(lines.join("\n"))
}

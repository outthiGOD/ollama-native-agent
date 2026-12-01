use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryNote {
    pub id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

pub fn upsert_note(list: &mut Vec<MemoryNote>, prefix: &str, text: String) -> bool {
    let now = Utc::now();
    let new_tags = extract_tags(&text);
    let new_lower = text.to_lowercase();

    if let Some(existing) = list.iter_mut().find(|n| {
        let old_lower = n.content.to_lowercase();
        if old_lower == new_lower {
            return true;
        }
        let overlap = tag_overlap_ratio(&n.tags, &new_tags);
        overlap >= 0.65 && (n.tags.len() >= 2 && new_tags.len() >= 2)
    }) {
        existing.content = text;
        existing.tags = new_tags;
        existing.updated_at = now;
        return true;
    }

    list.push(MemoryNote {
        id: format!("{}_{}", prefix, now.timestamp_millis()),
        content: text,
        tags: new_tags,
        created_at: now,
        updated_at: now,
    });
    false
}

pub fn remove_matching_notes(
    list: &mut Vec<MemoryNote>,
    needle_lower: &str,
    out: &mut Vec<String>,
) {
    let matches = |n: &MemoryNote| -> bool {
        n.id.to_lowercase() == needle_lower || n.content.to_lowercase().contains(needle_lower)
    };

    for n in list.iter().filter(|n| matches(n)) {
        out.push(format!("[{}] {}", n.id, n.content));
    }
    list.retain(|n| !matches(n));
}

pub fn build_memory_block_within_budget(
    pinned_facts: &[MemoryNote],
    project_notes: &[MemoryNote],
    semantic_notes: &[MemoryNote],
    last_user_prompt: &str,
    memory_budget_tokens: usize,
) -> String {
    let query_tokens = extract_tags(last_user_prompt);
    let now = Utc::now();
    let max_chars = memory_budget_tokens.saturating_mul(4);

    let mut selected = Vec::new();
    let mut used_chars = 0;

    for pin in pinned_facts {
        let line = format!("[Якорь] {}", pin.content);
        let line_len = line.len() + 1;
        if used_chars + line_len <= max_chars {
            used_chars += line_len;
            selected.push(line);
        }
    }

    let mut ranked: Vec<(i64, String)> = Vec::new();

    for note in project_notes {
        let rel = relevance_score(&note.content, &note.tags, &query_tokens) as i64 * 10;
        let recency = recency_bonus(&note.updated_at, &now);
        ranked.push((rel + recency + 15, format!("[Проект] {}", note.content)));
    }

    for note in semantic_notes {
        let rel = relevance_score(&note.content, &note.tags, &query_tokens) as i64 * 10;
        let recency = recency_bonus(&note.updated_at, &now);
        ranked.push((rel + recency + 5, format!("[Факт] {}", note.content)));
    }

    ranked.sort_by(|a, b| b.0.cmp(&a.0));

    for (_, line) in ranked {
        let line_len = line.len() + 1;
        if used_chars + line_len > max_chars {
            continue;
        }
        used_chars += line_len;
        selected.push(line);
    }

    selected.join("\n")
}

fn tag_overlap_ratio(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let set_a: HashSet<&str> = a.iter().map(|s| s.as_str()).collect();
    let set_b: HashSet<&str> = b.iter().map(|s| s.as_str()).collect();
    let inter = set_a.intersection(&set_b).count() as f64;
    let denom = set_a.len().min(set_b.len()) as f64;
    if denom == 0.0 {
        0.0
    } else {
        inter / denom
    }
}

fn recency_bonus(updated_at: &DateTime<Utc>, now: &DateTime<Utc>) -> i64 {
    let hours = now.signed_duration_since(*updated_at).num_hours().max(0);
    if hours < 24 {
        8
    } else if hours < 24 * 7 {
        4
    } else {
        1
    }
}

pub fn extract_tags(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '/' && c != '\\')
        .filter(|w| w.chars().count() >= 3)
        .take(32)
        .map(|w| w.to_string())
        .collect()
}

fn relevance_score(content: &str, tags: &[String], query_tokens: &[String]) -> usize {
    let lower = content.to_lowercase();
    let mut score = 0;
    for q in query_tokens {
        if tags.iter().any(|t| t == q) {
            score += 3;
        } else if lower.contains(q) {
            score += 1;
        }
    }
    score
}

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

static NOTE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryNote {
    pub id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

fn next_note_id(prefix: &str, now: &DateTime<Utc>) -> String {
    let seq = NOTE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}_{}_{}", prefix, now.timestamp_millis(), seq)
}

pub fn upsert_note(list: &mut Vec<MemoryNote>, prefix: &str, text: String) -> bool {
    let now = Utc::now();
    let new_tags = extract_tags(&text);
    let new_lower = text.to_lowercase();

    if let Some(existing) = list.iter_mut().find(|n| {
        if n.content.to_lowercase() == new_lower {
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
        id: next_note_id(prefix, &now),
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

fn rank_notes<'a>(
    notes: &'a [MemoryNote],
    label: &str,
    layer_bonus: i64,
    query_tokens: &[String],
    now: &DateTime<Utc>,
    out: &mut Vec<(i64, String)>,
) {
    for note in notes {
        let rel = relevance_score(&note.content, &note.tags, query_tokens) as i64 * 10;
        let recency = recency_bonus(&note.updated_at, now);
        out.push((
            rel + recency + layer_bonus,
            format!("[{}] {}", label, note.content),
        ));
    }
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
    rank_notes(
        project_notes,
        "Проект",
        15,
        &query_tokens,
        &now,
        &mut ranked,
    );
    rank_notes(semantic_notes, "Факт", 5, &query_tokens, &now, &mut ranked);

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
    let lower = text.to_lowercase();
    let mut seen = HashSet::new();
    let mut tags = Vec::new();

    for w in lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '/' && c != '\\')
        .filter(|w| w.chars().count() >= 3)
    {
        if seen.insert(w) {
            tags.push(w.to_string());
            if tags.len() >= 32 {
                break;
            }
        }
    }

    tags
}

fn relevance_score(content: &str, tags: &[String], query_tokens: &[String]) -> usize {
    if query_tokens.is_empty() {
        return 0;
    }
    let tag_set: HashSet<&str> = tags.iter().map(|t| t.as_str()).collect();
    let lower = content.to_lowercase();
    let mut score = 0;

    for q in query_tokens {
        if tag_set.contains(q.as_str()) {
            score += 3;
        } else if lower.contains(q.as_str()) {
            score += 1;
        }
    }
    score
}

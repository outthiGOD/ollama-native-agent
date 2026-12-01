use super::notes::{build_memory_block_within_budget, MemoryNote};
use crate::ollama::{ChatMessage, OllamaClient, StreamStats};
use anyhow::Result;

pub const MAX_SUMMARY_CHARS: usize = 3200;
const SUMMARY_WRAPPER_CHARS: usize = 140;
const MEMORY_WRAPPER_CHARS: usize = 100;

#[derive(Debug, Clone, Default)]
pub struct MemoryUsage {
    pub context_limit_tokens: usize,
    pub used_tokens_est: usize,
    pub usage_ratio: f64,
    pub has_real_tokens: bool,
    pub recent_messages: usize,
    pub has_summary: bool,
    pub pinned_count: usize,
    pub semantic_count: usize,
    pub project_count: usize,
}

#[derive(Debug, Default)]
pub struct TokenTracker {
    last_prompt_tokens: Option<usize>,
    last_completion_tokens: Option<usize>,
    chars_at_last_token_report: Option<usize>,
}

impl TokenTracker {
    pub fn reset(&mut self) {
        self.last_prompt_tokens = None;
        self.last_completion_tokens = None;
        self.chars_at_last_token_report = None;
    }

    pub fn record_stream_stats(&mut self, stats: &StreamStats, current_total_chars: usize) {
        if let Some(p) = stats.prompt_tokens {
            self.last_prompt_tokens = Some(p as usize);
        }
        if let Some(c) = stats.completion_tokens {
            self.last_completion_tokens = Some(c as usize);
        }
        if stats.prompt_tokens.is_some() || stats.completion_tokens.is_some() {
            self.chars_at_last_token_report = Some(current_total_chars);
        }
    }

    pub fn estimated_tokens(&self, current_chars: usize) -> (usize, bool) {
        if let (Some(prompt_tok), Some(base_chars)) =
            (self.last_prompt_tokens, self.chars_at_last_token_report)
        {
            let comp_tok = self.last_completion_tokens.unwrap_or(0);
            let known_tokens = prompt_tok.saturating_add(comp_tok);
            let extra_chars = current_chars.saturating_sub(base_chars);
            let extra_tokens = extra_chars / 4;
            return (known_tokens.saturating_add(extra_tokens), true);
        }

        let fallback_tokens = (current_chars as f64 / 3.5).ceil() as usize;
        (fallback_tokens, false)
    }
}

fn active_memory_block(
    pinned_facts: &[MemoryNote],
    project_notes: &[MemoryNote],
    semantic_notes: &[MemoryNote],
    recent: &[ChatMessage],
    memory_budget_tokens: usize,
) -> String {
    let last_user_prompt = recent
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or("");

    build_memory_block_within_budget(
        pinned_facts,
        project_notes,
        semantic_notes,
        last_user_prompt,
        memory_budget_tokens,
    )
}

pub fn total_active_chars(
    pinned_facts: &[MemoryNote],
    project_notes: &[MemoryNote],
    semantic_notes: &[MemoryNote],
    summary: Option<&String>,
    recent: &[ChatMessage],
    memory_budget_tokens: usize,
) -> usize {
    let summary_len = summary.map_or(0, |s| s.len() + SUMMARY_WRAPPER_CHARS);
    let mem_block = active_memory_block(
        pinned_facts,
        project_notes,
        semantic_notes,
        recent,
        memory_budget_tokens,
    );
    let mem_len = if mem_block.is_empty() {
        0
    } else {
        mem_block.len() + MEMORY_WRAPPER_CHARS
    };
    let recent_len: usize = recent.iter().map(|m| m.content.len()).sum();

    summary_len + mem_len + recent_len
}

pub fn compose_messages(
    pinned_facts: &[MemoryNote],
    project_notes: &[MemoryNote],
    semantic_notes: &[MemoryNote],
    summary: Option<&String>,
    recent: &[ChatMessage],
    memory_budget_tokens: usize,
) -> Vec<ChatMessage> {
    let mut out = Vec::new();

    let mem_block = active_memory_block(
        pinned_facts,
        project_notes,
        semantic_notes,
        recent,
        memory_budget_tokens,
    );
    if !mem_block.is_empty() {
        out.push(ChatMessage {
            role: "system".to_string(),
            content: format!(
                "Закреплённые правила, якоря и релевантная память (соблюдай строго):\n{}",
                mem_block
            ),
        });
    }

    if let Some(card) = summary {
        out.push(ChatMessage {
            role: "system".to_string(),
            content: format!(
                "Карточка состояния предыдущего диалога. Используй её как актуальный контекст:\n{}",
                card
            ),
        });
    }

    out.extend(recent.iter().cloned());
    out
}

fn build_compaction_prompt(prev_summary: Option<&str>, older: &[ChatMessage]) -> (Vec<ChatMessage>, String) {
    let mut payload = String::new();
    if let Some(card) = prev_summary {
        payload.push_str("Текущая карточка состояния:\n");
        payload.push_str(card);
        payload.push_str("\n\n");
    }

    payload.push_str("Новые реплики для слияния в карточку состояния:\n");
    for msg in older {
        let clipped: String = msg.content.chars().take(6000).collect();
        payload.push_str(&format!("[{}]: {}\n", msg.role, clipped));
    }

    let fallback_source: String = payload.chars().take(1200).collect();

    let prompt = vec![
        ChatMessage {
            role: "system".to_string(),
            content: format!(
                "\
Ты обновляешь структурированную «Карточку состояния» диалога на русском языке.
Слей старую карточку и новые реплики в единую плотную карточку без воды.
Правила качества:
- Если решение или факт изменился, заменяй старое на новое (не оставляй противоречий и отменённых вариантов).
- Убирай выполненные мелкие шаги и лишние детали, оставляя суть и текущее состояние.
- Обязательно сохраняй точные пути, имена файлов/моделей, порты, числа, команды и идентификаторы.
- Общий объём карточки не должен превышать {} символов.
Выведи строго 4 раздела:
1. Что уже сделано:
2. Принятые решения:
3. Открытые задачи и вопросы:
4. Важные факты, пути и параметры:",
                MAX_SUMMARY_CHARS
            ),
        },
        ChatMessage {
            role: "user".to_string(),
            content: payload,
        },
    ];

    (prompt, fallback_source)
}

pub async fn summarize_older_messages(
    client: &OllamaClient,
    model: &str,
    prev_summary: Option<&str>,
    older: &[ChatMessage],
) -> Result<String> {
    let (prompt, fallback_source) = build_compaction_prompt(prev_summary, older);
    let new_card = client.chat(model, &prompt).await?;
    let cleaned = new_card.trim();

    if !cleaned.is_empty() {
        Ok(cleaned.chars().take(MAX_SUMMARY_CHARS).collect())
    } else if let Some(existing) = prev_summary {
        Ok(existing.chars().take(MAX_SUMMARY_CHARS).collect())
    } else {
        let fallback: String = fallback_source.chars().take(1200).collect();
        Ok(format!(
            "1. Что уже сделано:\nСжата ранняя часть диалога.\n2. Принятые решения:\nСм. фрагмент ниже.\n3. Открытые задачи и вопросы:\nПродолжить работу по задаче.\n4. Важные факты, пути и параметры:\n{}",
            fallback
        ))
    }
}
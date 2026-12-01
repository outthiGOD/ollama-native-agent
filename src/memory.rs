use crate::ollama::{ChatMessage, OllamaClient};
use anyhow::Result;

pub struct ChatMemory {
    pub summary: Option<String>,
    pub recent: Vec<ChatMessage>,
    pub max_chars: usize,
    pub keep_last: usize,
}

impl ChatMemory {
    pub fn new(max_chars: usize, keep_last: usize) -> Self {
        Self {
            summary: None,
            recent: Vec::new(),
            max_chars,
            keep_last,
        }
    }

    pub fn push(&mut self, role: impl Into<String>, content: impl Into<String>) {
        self.recent.push(ChatMessage {
            role: role.into(),
            content: content.into(),
        });
    }

    pub fn clear(&mut self) {
        self.summary = None;
        self.recent.clear();
    }

    pub fn estimated_chars(&self) -> usize {
        let summary_len = self.summary.as_ref().map_or(0, |s| s.len());
        let recent_len: usize = self.recent.iter().map(|m| m.content.len()).sum();
        summary_len + recent_len
    }

    /// Собирает контекст для отправки в модель: сначала выжимка (если есть), затем свежие реплики.
    pub fn build_messages(&self) -> Vec<ChatMessage> {
        let mut out = Vec::new();
        if let Some(ref sum) = self.summary {
            out.push(ChatMessage {
                role: "system".to_string(),
                content: format!(
                    "Краткая выжимка предыдущей части диалога (сохраняй факты, решения, имена и пути):\n{}",
                    sum
                ),
            });
        }
        out.extend(self.recent.iter().cloned());
        out
    }

    /// Сжимает старую часть истории, если превышен порог символов.
    pub async fn compress_if_needed(&mut self, client: &OllamaClient, model: &str) -> Result<bool> {
        if self.estimated_chars() <= self.max_chars || self.recent.len() <= self.keep_last {
            return Ok(false);
        }

        let split_at = self.recent.len() - self.keep_last;
        let older: Vec<ChatMessage> = self.recent.drain(..split_at).collect();

        let mut transcript = String::new();
        if let Some(ref prev_sum) = self.summary {
            transcript.push_str(&format!("Предыдущая выжимка:\n{}\n\n", prev_sum));
        }
        for msg in older {
            transcript.push_str(&format!("{}: {}\n", msg.role, msg.content));
        }

        let prompt = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "Сделай краткую, плотную выжимку диалога на русском языке. Сохрани ключевые факты, принятые решения, задачи и точные детали. Без воды.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: transcript,
            },
        ];

        let new_summary = client.chat(model, &prompt).await?;
        self.summary = Some(new_summary);
        Ok(true)
    }
}
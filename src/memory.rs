use crate::ollama::{ChatMessage, OllamaClient, StreamStats};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryNote {
    pub id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedMemoryData {
    pub summary: Option<String>,
    pub recent: Vec<ChatMessage>,
    pub semantic_notes: Vec<MemoryNote>,
    pub project_notes: Vec<MemoryNote>,
}

#[derive(Debug, Clone, Default)]
pub struct MemoryUsage {
    pub context_limit_tokens: usize,
    pub used_tokens_est: usize,
    pub usage_ratio: f64,
    pub has_real_tokens: bool,
    pub recent_messages: usize,
    pub has_summary: bool,
    pub semantic_count: usize,
    pub project_count: usize,
}

pub struct ChatMemory {
    pub summary: Option<String>,
    pub recent: Vec<ChatMessage>,
    pub semantic_notes: Vec<MemoryNote>,
    pub project_notes: Vec<MemoryNote>,
    pub context_limit_tokens: usize,
    pub compress_threshold: f64,
    pub keep_last: usize,
    pub memory_budget_tokens: usize,
    pub storage_path: PathBuf,
    last_prompt_tokens: Option<usize>,
    last_completion_tokens: Option<usize>,
    chars_at_last_token_report: Option<usize>,
}

impl ChatMemory {
    pub fn new(
        context_limit_tokens: usize,
        compress_threshold: f64,
        keep_last: usize,
        memory_budget_tokens: usize,
        storage_path: impl AsRef<Path>,
    ) -> Self {
        Self {
            summary: None,
            recent: Vec::new(),
            semantic_notes: Vec::new(),
            project_notes: Vec::new(),
            context_limit_tokens: context_limit_tokens.max(512),
            compress_threshold: compress_threshold.clamp(0.2, 0.95),
            keep_last: keep_last.max(2),
            memory_budget_tokens: memory_budget_tokens.max(128),
            storage_path: storage_path.as_ref().to_path_buf(),
            last_prompt_tokens: None,
            last_completion_tokens: None,
            chars_at_last_token_report: None,
        }
    }

    /// Загружает сохранённое состояние с диска, если файл существует.
    pub fn load_or_init(
        context_limit_tokens: usize,
        compress_threshold: f64,
        keep_last: usize,
        memory_budget_tokens: usize,
        storage_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let mut mem = Self::new(
            context_limit_tokens,
            compress_threshold,
            keep_last,
            memory_budget_tokens,
            storage_path,
        );

        if mem.storage_path.exists() {
            let raw = fs::read_to_string(&mem.storage_path).with_context(|| {
                format!(
                    "Не удалось прочитать файл памяти: {}",
                    mem.storage_path.display()
                )
            })?;
            if !raw.trim().is_empty() {
                let data: PersistedMemoryData = serde_json::from_str(&raw).with_context(|| {
                    format!(
                        "Не удалось распарсить JSON памяти: {}",
                        mem.storage_path.display()
                    )
                })?;
                mem.summary = data.summary;
                mem.recent = data.recent;
                mem.semantic_notes = data.semantic_notes;
                mem.project_notes = data.project_notes;
            }
        }

        Ok(mem)
    }

    /// Сохраняет текущее состояние памяти на диск в JSON.
    pub fn save_to_disk(&self) -> Result<()> {
        if let Some(parent) = self.storage_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("Не удалось создать директорию для памяти: {}", parent.display())
                })?;
            }
        }

        let payload = PersistedMemoryData {
            summary: self.summary.clone(),
            recent: self.recent.clone(),
            semantic_notes: self.semantic_notes.clone(),
            project_notes: self.project_notes.clone(),
        };

        let json = serde_json::to_string_pretty(&payload)?;
        fs::write(&self.storage_path, json).with_context(|| {
            format!(
                "Не удалось записать файл памяти: {}",
                self.storage_path.display()
            )
        })?;

        Ok(())
    }

    pub fn push(&mut self, role: impl Into<String>, content: impl Into<String>) {
        self.recent.push(ChatMessage {
            role: role.into(),
            content: content.into(),
        });
    }

    /// Добавляет устойчивый факт/правило в смысловую/эпизодическую память.
    pub fn add_semantic_note(&mut self, content: impl Into<String>) -> Result<()> {
        let text = content.into().trim().to_string();
        if text.is_empty() {
            return Ok(());
        }
        let tags = Self::extract_tags(&text);
        self.semantic_notes.push(MemoryNote {
            id: format!("sem_{}", Utc::now().timestamp_millis()),
            content: text,
            tags,
            created_at: Utc::now(),
        });
        self.save_to_disk()
    }

    /// Добавляет заметку/правило/контекст в проектную память.
    pub fn add_project_note(&mut self, content: impl Into<String>) -> Result<()> {
        let text = content.into().trim().to_string();
        if text.is_empty() {
            return Ok(());
        }
        let tags = Self::extract_tags(&text);
        self.project_notes.push(MemoryNote {
            id: format!("prj_{}", Utc::now().timestamp_millis()),
            content: text,
            tags,
            created_at: Utc::now(),
        });
        self.save_to_disk()
    }

    /// Очищает краткосрочную память (карточку и текущие сообщения), сохраняя долговременные заметки.
    pub fn clear_short_term(&mut self) -> Result<()> {
        self.summary = None;
        self.recent.clear();
        self.last_prompt_tokens = None;
        self.last_completion_tokens = None;
        self.chars_at_last_token_report = None;
        self.save_to_disk()
    }

    /// Фиксирует реальную статистику токенов после ответа модели.
    pub fn record_stream_stats(&mut self, stats: &StreamStats) {
        if let Some(p) = stats.prompt_tokens {
            self.last_prompt_tokens = Some(p as usize);
        }
        if let Some(c) = stats.completion_tokens {
            self.last_completion_tokens = Some(c as usize);
        }
        if stats.prompt_tokens.is_some() || stats.completion_tokens.is_some() {
            self.chars_at_last_token_report = Some(self.total_chars());
        }
    }

    pub fn total_chars(&self) -> usize {
        let summary_len = self.summary.as_ref().map_or(0, |s| s.len());
        let recent_len: usize = self.recent.iter().map(|m| m.content.len()).sum();
        summary_len + recent_len
    }

    /// Оценивает текущие токены: опирается на последний замер Ollama + прирост символов после него.
    pub fn estimated_tokens(&self) -> (usize, bool) {
        let current_chars = self.total_chars();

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

    pub fn usage(&self) -> MemoryUsage {
        let (used_tokens_est, has_real_tokens) = self.estimated_tokens();
        let usage_ratio = used_tokens_est as f64 / self.context_limit_tokens as f64;

        MemoryUsage {
            context_limit_tokens: self.context_limit_tokens,
            used_tokens_est,
            usage_ratio,
            has_real_tokens,
            recent_messages: self.recent.len(),
            has_summary: self.summary.is_some(),
            semantic_count: self.semantic_notes.len(),
            project_count: self.project_notes.len(),
        }
    }

    /// Подбирает релевантные заметки из смысловой и проектной памяти в пределах `memory_budget_tokens`.
    fn select_relevant_notes_within_budget(&self) -> String {
        let query_tokens = self.latest_query_tokens();
        let mut ranked: Vec<(usize, String)> = Vec::new();

        for note in &self.project_notes {
            let score = Self::relevance_score(&note.content, &note.tags, &query_tokens) + 2;
            ranked.push((score, format!("[Проект] {}", note.content)));
        }

        for note in &self.semantic_notes {
            let score = Self::relevance_score(&note.content, &note.tags, &query_tokens) + 1;
            ranked.push((score, format!("[Факт/память] {}", note.content)));
        }

        ranked.sort_by(|a, b| b.0.cmp(&a.0));

        let max_chars = self.memory_budget_tokens.saturating_mul(4);
        let mut selected = Vec::new();
        let mut used_chars = 0;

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

    fn latest_query_tokens(&self) -> Vec<String> {
        let last_user = self
            .recent
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_str())
            .unwrap_or("");
        Self::extract_tags(last_user)
    }

    fn extract_tags(text: &str) -> Vec<String> {
        text.to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
            .filter(|w| w.chars().count() >= 3)
            .take(24)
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

    /// Собирает контекст для отправки в модель:
    /// 1) смысловая и проектная память в пределах бюджета токенов,
    /// 2) карточка состояния короткой памяти,
    /// 3) свежие сообщения.
    pub fn build_messages(&self) -> Vec<ChatMessage> {
        let mut out = Vec::new();

        let notes_block = self.select_relevant_notes_within_budget();
        if !notes_block.is_empty() {
            out.push(ChatMessage {
                role: "system".to_string(),
                content: format!(
                    "Долговременная и проектная память (учитывай при ответе):\n{}",
                    notes_block
                ),
            });
        }

        if let Some(ref card) = self.summary {
            out.push(ChatMessage {
                role: "system".to_string(),
                content: format!(
                    "Карточка состояния предыдущего диалога. Используй её как надёжный контекст, не теряя точных фактов:\n{}",
                    card
                ),
            });
        }

        out.extend(self.recent.iter().cloned());
        out
    }

    /// Упреждающе сжимает старую часть истории в структурированную карточку состояния,
    /// если заполненность контекста достигла порога (`compress_threshold`).
    pub async fn compress_if_needed(
        &mut self,
        client: &OllamaClient,
        model: &str,
    ) -> Result<Option<MemoryUsage>> {
        let current_usage = self.usage();
        if current_usage.usage_ratio < self.compress_threshold || self.recent.len() < 2 {
            return Ok(None);
        }

        let desired_keep = if self.recent.len() > self.keep_last {
            self.keep_last
        } else {
            1
        };
        let split_at = self.recent.len().saturating_sub(desired_keep);
        if split_at == 0 {
            return Ok(None);
        }

        let older: Vec<ChatMessage> = self.recent.drain(..split_at).collect();

        let mut payload = String::new();
        if let Some(ref prev_card) = self.summary {
            payload.push_str("Текущая карточка состояния:\n");
            payload.push_str(prev_card);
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
                content: "\
Ты обновляешь структурированную «Карточку состояния» диалога на русском языке.
Слей старую карточку и новые реплики в единую краткую и плотную карточку без воды.
Обязательно сохраняй точные пути, имена файлов/моделей, числа, команды и идентификаторы.
Выведи строго 4 раздела:
1. Что уже сделано:
2. Принятые решения:
3. Открытые задачи и вопросы:
4. Важные факты, пути и параметры:"
                    .to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: payload,
            },
        ];

        let new_card = client.chat(model, &prompt).await?;
        let cleaned = new_card.trim();

        if !cleaned.is_empty() {
            self.summary = Some(cleaned.to_string());
        } else if self.summary.is_none() {
            self.summary = Some(format!(
                "1. Что уже сделано:\nСжата ранняя часть диалога.\n2. Принятые решения:\nСм. фрагмент ниже.\n3. Открытые задачи и вопросы:\nПродолжить работу по задаче.\n4. Важные факты, пути и параметры:\n{}",
                fallback_source
            ));
        }

        self.last_prompt_tokens = None;
        self.last_completion_tokens = None;
        self.chars_at_last_token_report = None;

        self.save_to_disk()?;

        Ok(Some(self.usage()))
    }
}
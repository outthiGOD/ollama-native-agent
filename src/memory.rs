use crate::ollama::{ChatMessage, OllamaClient, StreamStats};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

const MAX_SUMMARY_CHARS: usize = 3200;
const SUMMARY_WRAPPER_CHARS: usize = 140;
const MEMORY_WRAPPER_CHARS: usize = 100;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryNote {
    pub id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedMemoryData {
    #[serde(default)]
    pub pinned_facts: Vec<MemoryNote>,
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
    pub pinned_count: usize,
    pub semantic_count: usize,
    pub project_count: usize,
}

pub struct ChatMemory {
    pub pinned_facts: Vec<MemoryNote>,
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
            pinned_facts: Vec::new(),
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

    /// Обновляет целевой лимит контекстного окна (например, при синхронизации с `num_ctx` модели).
    pub fn set_context_limit_tokens(&mut self, limit: usize) {
        self.context_limit_tokens = limit.max(512);
    }

    /// Загружает сохранённое состояние с диска, подчищая при необходимости осиротевший `.tmp`.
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

        let tmp_path = mem.tmp_storage_path();

        if mem.storage_path.exists() {
            if tmp_path.exists() {
                let _ = fs::remove_file(&tmp_path);
            }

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
                mem.pinned_facts = data.pinned_facts;
                mem.summary = data.summary;
                mem.recent = data.recent;
                mem.semantic_notes = data.semantic_notes;
                mem.project_notes = data.project_notes;
            }
        } else if tmp_path.exists() {
            // Если основной файл отсутствует, но остался временный — пробуем восстановить из него
            if let Ok(raw) = fs::read_to_string(&tmp_path) {
                if let Ok(data) = serde_json::from_str::<PersistedMemoryData>(&raw) {
                    mem.pinned_facts = data.pinned_facts;
                    mem.summary = data.summary;
                    mem.recent = data.recent;
                    mem.semantic_notes = data.semantic_notes;
                    mem.project_notes = data.project_notes;
                    let _ = mem.save_to_disk();
                }
            }
            let _ = fs::remove_file(&tmp_path);
        }

        Ok(mem)
    }

    /// Атомарно сохраняет состояние памяти на диск в JSON (через временный файл + переименование).
    pub fn save_to_disk(&self) -> Result<()> {
        if let Some(parent) = self.storage_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("Не удалось создать директорию для памяти: {}", parent.display())
                })?;
            }
        }

        let payload = PersistedMemoryData {
            pinned_facts: self.pinned_facts.clone(),
            summary: self.summary.clone(),
            recent: self.recent.clone(),
            semantic_notes: self.semantic_notes.clone(),
            project_notes: self.project_notes.clone(),
        };

        let json = serde_json::to_string_pretty(&payload)?;
        let tmp_path = self.tmp_storage_path();

        fs::write(&tmp_path, json).with_context(|| {
            format!(
                "Не удалось записать временный файл памяти: {}",
                tmp_path.display()
            )
        })?;

        if self.storage_path.exists() {
            fs::remove_file(&self.storage_path).with_context(|| {
                format!(
                    "Не удалось заменить старый файл памяти: {}",
                    self.storage_path.display()
                )
            })?;
        }

        fs::rename(&tmp_path, &self.storage_path).with_context(|| {
            format!(
                "Не удалось переместить временный файл памяти в {}",
                self.storage_path.display()
            )
        })?;

        Ok(())
    }

    fn tmp_storage_path(&self) -> PathBuf {
        let mut os_str = self.storage_path.as_os_str().to_os_string();
        os_str.push(".tmp");
        PathBuf::from(os_str)
    }

    pub fn push(&mut self, role: impl Into<String>, content: impl Into<String>) {
        self.recent.push(ChatMessage {
            role: role.into(),
            content: content.into(),
        });
    }

    /// Добавляет или обновляет жёсткий якорь (критичный факт / инвариант / ограничение).
    pub fn add_pinned_fact(&mut self, content: impl Into<String>) -> Result<bool> {
        let text = content.into().trim().to_string();
        if text.is_empty() {
            return Ok(false);
        }
        let updated = Self::upsert_note(&mut self.pinned_facts, "pin", text);
        self.save_to_disk()?;
        Ok(updated)
    }

    /// Добавляет или обновляет факт в смысловой/эпизодической памяти.
    pub fn add_semantic_note(&mut self, content: impl Into<String>) -> Result<bool> {
        let text = content.into().trim().to_string();
        if text.is_empty() {
            return Ok(false);
        }
        let updated = Self::upsert_note(&mut self.semantic_notes, "sem", text);
        self.save_to_disk()?;
        Ok(updated)
    }

    /// Добавляет или обновляет заметку в проектной памяти.
    pub fn add_project_note(&mut self, content: impl Into<String>) -> Result<bool> {
        let text = content.into().trim().to_string();
        if text.is_empty() {
            return Ok(false);
        }
        let updated = Self::upsert_note(&mut self.project_notes, "prj", text);
        self.save_to_disk()?;
        Ok(updated)
    }

    /// Удаляет заметки по точному ID или вхождению подстроки (без учёта регистра).
    /// Возвращает список удалённых записей в виде `"[id] контент"`.
    pub fn forget(&mut self, query: &str) -> Result<Vec<String>> {
        let needle = query.trim().to_lowercase();
        if needle.is_empty() {
            return Ok(Vec::new());
        }

        let mut removed_items = Vec::new();
        let matches = |n: &MemoryNote| -> bool {
            n.id.to_lowercase() == needle || n.content.to_lowercase().contains(&needle)
        };

        for n in self.pinned_facts.iter().filter(|n| matches(n)) {
            removed_items.push(format!("[{}] {}", n.id, n.content));
        }
        self.pinned_facts.retain(|n| !matches(n));

        for n in self.semantic_notes.iter().filter(|n| matches(n)) {
            removed_items.push(format!("[{}] {}", n.id, n.content));
        }
        self.semantic_notes.retain(|n| !matches(n));

        for n in self.project_notes.iter().filter(|n| matches(n)) {
            removed_items.push(format!("[{}] {}", n.id, n.content));
        }
        self.project_notes.retain(|n| !matches(n));

        if !removed_items.is_empty() {
            self.save_to_disk()?;
        }
        Ok(removed_items)
    }

    /// Обновляет существующую похожую запись либо создаёт новую (защита от дублей и устаревших версий).
    fn upsert_note(list: &mut Vec<MemoryNote>, prefix: &str, text: String) -> bool {
        let now = Utc::now();
        let new_tags = Self::extract_tags(&text);
        let new_lower = text.to_lowercase();

        if let Some(existing) = list.iter_mut().find(|n| {
            let old_lower = n.content.to_lowercase();
            if old_lower == new_lower {
                return true;
            }
            let overlap = Self::tag_overlap_ratio(&n.tags, &new_tags);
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

    /// Очищает краткосрочную память (карточку и текущие сообщения), сохраняя якоря и долговременные заметки.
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

    /// Суммарный объём символов активного контекста (карточка + обёртка + блок памяти + свежие реплики).
    pub fn total_chars(&self) -> usize {
        let summary_len = self.summary.as_ref().map_or(0, |s| {
            s.len() + SUMMARY_WRAPPER_CHARS
        });
        let mem_block = self.build_memory_block_within_budget();
        let mem_len = if mem_block.is_empty() {
            0
        } else {
            mem_block.len() + MEMORY_WRAPPER_CHARS
        };
        let recent_len: usize = self.recent.iter().map(|m| m.content.len()).sum();
        summary_len + mem_len + recent_len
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
            pinned_count: self.pinned_facts.len(),
            semantic_count: self.semantic_notes.len(),
            project_count: self.project_notes.len(),
        }
    }

    /// Собирает блок памяти в пределах `memory_budget_tokens`:
    /// сначала якоря (`pinned_facts`), затем наиболее релевантные и свежие заметки из проектной и смысловой памяти.
    fn build_memory_block_within_budget(&self) -> String {
        let query_tokens = self.latest_query_tokens();
        let now = Utc::now();
        let max_chars = self.memory_budget_tokens.saturating_mul(4);

        let mut selected = Vec::new();
        let mut used_chars = 0;

        for pin in &self.pinned_facts {
            let line = format!("[Якорь] {}", pin.content);
            let line_len = line.len() + 1;
            if used_chars + line_len <= max_chars {
                used_chars += line_len;
                selected.push(line);
            }
        }

        let mut ranked: Vec<(i64, String)> = Vec::new();

        for note in &self.project_notes {
            let rel = Self::relevance_score(&note.content, &note.tags, &query_tokens) as i64 * 10;
            let recency = Self::recency_bonus(&note.updated_at, &now);
            ranked.push((rel + recency + 15, format!("[Проект] {}", note.content)));
        }

        for note in &self.semantic_notes {
            let rel = Self::relevance_score(&note.content, &note.tags, &query_tokens) as i64 * 10;
            let recency = Self::recency_bonus(&note.updated_at, &now);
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

    /// Собирает контекст для отправки в модель:
    /// 1) якоря + релевантная проектная и смысловая память в пределах бюджета токенов,
    /// 2) карточка состояния короткой памяти,
    /// 3) свежие сообщения.
    pub fn build_messages(&self) -> Vec<ChatMessage> {
        let mut out = Vec::new();

        let mem_block = self.build_memory_block_within_budget();
        if !mem_block.is_empty() {
            out.push(ChatMessage {
                role: "system".to_string(),
                content: format!(
                    "Закреплённые правила, якоря и релевантная память (соблюдай строго):\n{}",
                    mem_block
                ),
            });
        }

        if let Some(ref card) = self.summary {
            out.push(ChatMessage {
                role: "system".to_string(),
                content: format!(
                    "Карточка состояния предыдущего диалога. Используй её как актуальный контекст:\n{}",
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

        let new_card = client.chat(model, &prompt).await?;
        let cleaned = new_card.trim();

        if !cleaned.is_empty() {
            let bounded: String = cleaned.chars().take(MAX_SUMMARY_CHARS).collect();
            self.summary = Some(bounded);
        } else if self.summary.is_none() {
            let fallback: String = fallback_source.chars().take(1200).collect();
            self.summary = Some(format!(
                "1. Что уже сделано:\nСжата ранняя часть диалога.\n2. Принятые решения:\nСм. фрагмент ниже.\n3. Открытые задачи и вопросы:\nПродолжить работу по задаче.\n4. Важные факты, пути и параметры:\n{}",
                fallback
            ));
        }

        self.last_prompt_tokens = None;
        self.last_completion_tokens = None;
        self.chars_at_last_token_report = None;

        self.save_to_disk()?;

        Ok(Some(self.usage()))
    }
}
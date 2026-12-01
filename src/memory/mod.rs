pub mod compaction;
pub mod notes;

pub use compaction::MemoryUsage;
#[allow(unused_imports)]
pub use notes::MemoryNote;

use crate::ollama::{ChatMessage, OllamaClient, StreamStats};
use anyhow::{Context, Result};
use compaction::{compose_messages, summarize_older_messages, total_active_chars, TokenTracker};
use notes::{remove_matching_notes, upsert_note};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedMemoryData {
    #[serde(default)]
    pub pinned_facts: Vec<MemoryNote>,
    pub summary: Option<String>,
    pub recent: Vec<ChatMessage>,
    pub semantic_notes: Vec<MemoryNote>,
    pub project_notes: Vec<MemoryNote>,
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
    tokens: TokenTracker,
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
            tokens: TokenTracker::default(),
        }
    }

    pub fn set_context_limit_tokens(&mut self, limit: usize) {
        self.context_limit_tokens = limit.max(512);
    }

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
        let bak_path = mem.bak_storage_path();

        if mem.storage_path.exists() {
            if tmp_path.exists() {
                let _ = fs::remove_file(&tmp_path);
            }
            if bak_path.exists() {
                let _ = fs::remove_file(&bak_path);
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
        } else if bak_path.exists() {
            if let Ok(raw) = fs::read_to_string(&bak_path) {
                if let Ok(data) = serde_json::from_str::<PersistedMemoryData>(&raw) {
                    mem.pinned_facts = data.pinned_facts;
                    mem.summary = data.summary;
                    mem.recent = data.recent;
                    mem.semantic_notes = data.semantic_notes;
                    mem.project_notes = data.project_notes;
                    let _ = mem.save_to_disk();
                }
            }
            let _ = fs::remove_file(&bak_path);
        } else if tmp_path.exists() {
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
        let bak_path = self.bak_storage_path();

        fs::write(&tmp_path, json).with_context(|| {
            format!(
                "Не удалось записать временный файл памяти: {}",
                tmp_path.display()
            )
        })?;

        if bak_path.exists() {
            let _ = fs::remove_file(&bak_path);
        }

        if self.storage_path.exists() {
            fs::rename(&self.storage_path, &bak_path).with_context(|| {
                format!(
                    "Не удалось создать резервную копию файла памяти: {}",
                    self.storage_path.display()
                )
            })?;
        }

        if let Err(err) = fs::rename(&tmp_path, &self.storage_path) {
            if bak_path.exists() && !self.storage_path.exists() {
                let _ = fs::rename(&bak_path, &self.storage_path);
            }
            return Err(err).with_context(|| {
                format!(
                    "Не удалось переместить временный файл памяти в {}",
                    self.storage_path.display()
                )
            });
        }

        if bak_path.exists() {
            let _ = fs::remove_file(&bak_path);
        }

        Ok(())
    }

    fn tmp_storage_path(&self) -> PathBuf {
        let mut os_str = self.storage_path.as_os_str().to_os_string();
        os_str.push(".tmp");
        PathBuf::from(os_str)
    }

    fn bak_storage_path(&self) -> PathBuf {
        let mut os_str = self.storage_path.as_os_str().to_os_string();
        os_str.push(".bak");
        PathBuf::from(os_str)
    }

    fn active_chars(&self) -> usize {
        total_active_chars(
            &self.pinned_facts,
            &self.project_notes,
            &self.semantic_notes,
            self.summary.as_ref(),
            &self.recent,
            self.memory_budget_tokens,
        )
    }

    fn add_note_to(
        &mut self,
        list: &mut Vec<MemoryNote>,
        prefix: &str,
        content: impl Into<String>,
    ) -> Result<bool> {
        let text = content.into().trim().to_string();
        if text.is_empty() {
            return Ok(false);
        }
        let updated = upsert_note(list, prefix, text);
        self.save_to_disk()?;
        Ok(updated)
    }

    pub fn push(&mut self, role: impl Into<String>, content: impl Into<String>) {
        self.recent.push(ChatMessage {
            role: role.into(),
            content: content.into(),
        });
    }

    pub fn add_pinned_fact(&mut self, content: impl Into<String>) -> Result<bool> {
        let facts = std::mem::take(&mut self.pinned_facts);
        let mut facts = facts;
        let res = self.add_note_to(&mut facts, "pin", content);
        self.pinned_facts = facts;
        res
    }

    pub fn add_semantic_note(&mut self, content: impl Into<String>) -> Result<bool> {
        let notes = std::mem::take(&mut self.semantic_notes);
        let mut notes = notes;
        let res = self.add_note_to(&mut notes, "sem", content);
        self.semantic_notes = notes;
        res
    }

    pub fn add_project_note(&mut self, content: impl Into<String>) -> Result<bool> {
        let notes = std::mem::take(&mut self.project_notes);
        let mut notes = notes;
        let res = self.add_note_to(&mut notes, "prj", content);
        self.project_notes = notes;
        res
    }

    pub fn forget(&mut self, query: &str) -> Result<Vec<String>> {
        let needle = query.trim().to_lowercase();
        if needle.is_empty() {
            return Ok(Vec::new());
        }

        let mut removed_items = Vec::new();
        remove_matching_notes(&mut self.pinned_facts, &needle, &mut removed_items);
        remove_matching_notes(&mut self.semantic_notes, &needle, &mut removed_items);
        remove_matching_notes(&mut self.project_notes, &needle, &mut removed_items);

        if !removed_items.is_empty() {
            self.save_to_disk()?;
        }
        Ok(removed_items)
    }

    pub fn clear_short_term(&mut self) -> Result<()> {
        self.summary = None;
        self.recent.clear();
        self.tokens.reset();
        self.save_to_disk()
    }

    pub fn record_stream_stats(&mut self, stats: &StreamStats) {
        let current_chars = self.active_chars();
        self.tokens.record_stream_stats(stats, current_chars);
    }

    pub fn usage(&self) -> MemoryUsage {
        let current_chars = self.active_chars();
        let (used_tokens_est, has_real_tokens) = self.tokens.estimated_tokens(current_chars);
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

    pub fn build_messages(&self) -> Vec<ChatMessage> {
        compose_messages(
            &self.pinned_facts,
            &self.project_notes,
            &self.semantic_notes,
            self.summary.as_ref(),
            &self.recent,
            self.memory_budget_tokens,
        )
    }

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
        let updated_card =
            summarize_older_messages(client, model, self.summary.as_deref(), &older).await?;
        self.summary = Some(updated_card);
        self.tokens.reset();
        self.save_to_disk()?;

        Ok(Some(self.usage()))
    }
}
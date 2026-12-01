use anyhow::{Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;

const CONNECT_TIMEOUT_SECS: u64 = 5;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_predict: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_thread: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Default, Clone)]
pub struct StreamStats {
    pub prompt_tokens: Option<u64>,
    pub prompt_cached_tokens: Option<u64>,
    pub prompt_eval_duration_ns: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub eval_duration_ns: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunningModel {
    #[allow(dead_code)]
    pub name: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub size_vram: u64,
}

#[derive(Deserialize)]
struct PsResponse {
    #[serde(default)]
    models: Vec<RunningModel>,
}

#[derive(Deserialize)]
struct TagsResponse {
    models: Vec<ModelInfo>,
}

#[derive(Deserialize)]
struct ModelInfo {
    name: String,
    #[serde(default)]
    size: u64,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    keep_alive: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<&'a ModelOptions>,
}

#[derive(Deserialize)]
struct ChatResponse {
    message: ChatMessage,
}

#[derive(Deserialize)]
struct StreamChunk {
    message: Option<ChatMessage>,
    done: Option<bool>,
    prompt_eval_count: Option<u64>,
    prompt_eval_cached_count: Option<u64>,
    prompt_eval_duration: Option<u64>,
    eval_count: Option<u64>,
    eval_duration: Option<u64>,
}

pub struct OllamaClient {
    base_url: String,
    http: reqwest::Client,
}

impl OllamaClient {
    pub fn new(base_url: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SECS))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            base_url: base_url.into(),
            http,
        }
    }

    async fn get_json<T: DeserializeOwned>(
        &self,
        path: &str,
        connect_err: &str,
        status_err: &str,
        parse_err: &str,
    ) -> Result<T> {
        let url = format!("{}{}", self.base_url, path);
        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .with_context(|| connect_err.to_string())?
            .error_for_status()
            .with_context(|| status_err.to_string())?;

        resp.json().await.with_context(|| parse_err.to_string())
    }

    async fn post_chat_raw<B: Serialize + ?Sized>(
        &self,
        body: &B,
        send_err: &str,
        status_err: &str,
    ) -> Result<reqwest::Response> {
        let url = format!("{}/api/chat", self.base_url);
        self.http
            .post(&url)
            .json(body)
            .send()
            .await
            .with_context(|| send_err.to_string())?
            .error_for_status()
            .with_context(|| status_err.to_string())
    }

    pub async fn list_models_with_sizes(&self) -> Result<Vec<(String, u64)>> {
        let resp: TagsResponse = self
            .get_json(
                "/api/tags",
                "Не удалось подключиться к Ollama. Проверьте, запущен ли сервис.",
                "Ollama вернула ошибку при запросе списка моделей",
                "Не удалось разобрать JSON со списком моделей",
            )
            .await?;

        Ok(resp.models.into_iter().map(|m| (m.name, m.size)).collect())
    }

    pub async fn model_sizes_map(&self) -> HashMap<String, u64> {
        self.list_models_with_sizes()
            .await
            .unwrap_or_default()
            .into_iter()
            .collect()
    }

    /// Возвращает список загруженных в память/VRAM моделей через `/api/ps`.
    pub async fn list_running_models(&self) -> Result<Vec<RunningModel>> {
        let resp: PsResponse = self
            .get_json(
                "/api/ps",
                "Не удалось запросить активные модели в Ollama /api/ps",
                "Ollama вернула ошибку при запросе /api/ps",
                "Не удалось разобрать JSON ответа /api/ps",
            )
            .await?;

        Ok(resp.models)
    }

    /// Служебный запрос (сжатие истории, классификация, рерайт запросов) с детерминированными
    /// низкотемпературными параметрами и компактным лимитом токенов.
    pub async fn chat(&self, model: &str, messages: &[ChatMessage]) -> Result<String> {
        let utility_opts = crate::tuning::utility_call_options();
        self.chat_with_tuning(model, messages, Some(&utility_opts), Some("10m"))
            .await
    }

    /// Обычный запрос с передачей `ModelOptions` и `keep_alive`.
    pub async fn chat_with_tuning(
        &self,
        model: &str,
        messages: &[ChatMessage],
        options: Option<&ModelOptions>,
        keep_alive: Option<&str>,
    ) -> Result<String> {
        let req_body = ChatRequest {
            model,
            messages,
            stream: false,
            keep_alive,
            options,
        };

        let resp: ChatResponse = self
            .post_chat_raw(
                &req_body,
                "Ошибка отправки запроса в Ollama /api/chat",
                "Ollama вернула ошибку во время генерации ответа",
            )
            .await?
            .json()
            .await
            .context("Не удалось разобрать ответ модели")?;

        Ok(resp.message.content)
    }

    /// Потоковый запрос с передачей `ModelOptions` и `keep_alive`.
    pub async fn chat_stream_with_tuning<F>(
        &self,
        model: &str,
        messages: &[ChatMessage],
        options: Option<&ModelOptions>,
        keep_alive: Option<&str>,
        mut on_chunk: F,
    ) -> Result<(String, StreamStats)>
    where
        F: FnMut(&str) -> Result<()>,
    {
        let req_body = ChatRequest {
            model,
            messages,
            stream: true,
            keep_alive,
            options,
        };

        let mut resp = self
            .post_chat_raw(
                &req_body,
                "Ошибка отправки потокового запроса в Ollama /api/chat",
                "Ollama вернула ошибку при потоковой генерации",
            )
            .await?;

        let mut buffer = String::new();
        let mut full_reply = String::new();
        let mut stats = StreamStats::default();

        while let Some(chunk_bytes) = resp
            .chunk()
            .await
            .context("Ошибка чтения фрагмента потока от Ollama")?
        {
            let text_part = String::from_utf8_lossy(&chunk_bytes);
            buffer.push_str(&text_part);

            while let Some(newline_pos) = buffer.find('\n') {
                let line = buffer[..newline_pos].trim().to_string();
                buffer.drain(..=newline_pos);

                if line.is_empty() {
                    continue;
                }

                let parsed: StreamChunk = serde_json::from_str(&line)
                    .with_context(|| format!("Не удалось распарсить строку потока: {}", line))?;

                if let Some(msg) = parsed.message {
                    if !msg.content.is_empty() {
                        full_reply.push_str(&msg.content);
                        on_chunk(&msg.content)?;
                    }
                }

                if parsed.done.unwrap_or(false) {
                    stats.prompt_tokens = parsed.prompt_eval_count;
                    stats.prompt_cached_tokens = parsed.prompt_eval_cached_count;
                    stats.prompt_eval_duration_ns = parsed.prompt_eval_duration;
                    stats.completion_tokens = parsed.eval_count;
                    stats.eval_duration_ns = parsed.eval_duration;
                }
            }
        }

        let tail = buffer.trim();
        if !tail.is_empty() {
            if let Ok(parsed) = serde_json::from_str::<StreamChunk>(tail) {
                if let Some(msg) = parsed.message {
                    if !msg.content.is_empty() {
                        full_reply.push_str(&msg.content);
                        on_chunk(&msg.content)?;
                    }
                }
                if parsed.done.unwrap_or(false) {
                    stats.prompt_tokens = parsed.prompt_eval_count.or(stats.prompt_tokens);
                    stats.prompt_cached_tokens =
                        parsed.prompt_eval_cached_count.or(stats.prompt_cached_tokens);
                    stats.prompt_eval_duration_ns =
                        parsed.prompt_eval_duration.or(stats.prompt_eval_duration_ns);
                    stats.completion_tokens = parsed.eval_count.or(stats.completion_tokens);
                    stats.eval_duration_ns = parsed.eval_duration.or(stats.eval_duration_ns);
                }
            }
        }

        Ok((full_reply, stats))
    }
}
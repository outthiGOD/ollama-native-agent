use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Default, Clone)]
pub struct StreamStats {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct TagsResponse {
    models: Vec<ModelInfo>,
}

#[derive(Deserialize)]
struct ModelInfo {
    name: String,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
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
    eval_count: Option<u64>,
}

pub struct OllamaClient {
    base_url: String,
    http: reqwest::Client,
}

impl OllamaClient {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            http: reqwest::Client::new(),
        }
    }

    pub async fn list_models(&self) -> Result<Vec<String>> {
        let url = format!("{}/api/tags", self.base_url);
        let resp: TagsResponse = self
            .http
            .get(&url)
            .send()
            .await
            .context("Не удалось подключиться к Ollama. Проверьте, запущен ли сервис.")?
            .error_for_status()
            .context("Ollama вернула ошибку при запросе списка моделей")?
            .json()
            .await
            .context("Не удалось разобрать JSON со списком моделей")?;

        Ok(resp.models.into_iter().map(|m| m.name).collect())
    }

    /// Обычный запрос (удобен для фоновых задач, например сжатия истории).
    pub async fn chat(&self, model: &str, messages: &[ChatMessage]) -> Result<String> {
        let url = format!("{}/api/chat", self.base_url);
        let req_body = ChatRequest {
            model,
            messages,
            stream: false,
        };

        let resp: ChatResponse = self
            .http
            .post(&url)
            .json(&req_body)
            .send()
            .await
            .context("Ошибка отправки запроса в Ollama /api/chat")?
            .error_for_status()
            .context("Ollama вернула ошибку во время генерации ответа")?
            .json()
            .await
            .context("Не удалось разобрать ответ модели")?;

        Ok(resp.message.content)
    }

    /// Потоковый запрос: вызывает `on_chunk` для каждого фрагмента текста и возвращает полный ответ + статистику.
    pub async fn chat_stream<F>(
        &self,
        model: &str,
        messages: &[ChatMessage],
        mut on_chunk: F,
    ) -> Result<(String, StreamStats)>
    where
        F: FnMut(&str) -> Result<()>,
    {
        let url = format!("{}/api/chat", self.base_url);
        let req_body = ChatRequest {
            model,
            messages,
            stream: true,
        };

        let mut resp = self
            .http
            .post(&url)
            .json(&req_body)
            .send()
            .await
            .context("Ошибка отправки потокового запроса в Ollama /api/chat")?
            .error_for_status()
            .context("Ollama вернула ошибку при потоковой генерации")?;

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
                    stats.completion_tokens = parsed.eval_count;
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
                    stats.completion_tokens = parsed.eval_count.or(stats.completion_tokens);
                }
            }
        }

        Ok((full_reply, stats))
    }
}
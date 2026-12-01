use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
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
}
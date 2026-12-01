use super::hardware::{compute_optimal_threads, estimate_model_billions, SystemMemoryInfo};
use crate::ollama::{ChatMessage, ModelOptions, OllamaClient, StreamStats};
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const CALIBRATION_PATH: &str = "data/tuning/calibration.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCalibration {
    pub model_name: String,
    pub short_tok_per_sec: f64,
    pub long_tok_per_sec: f64,
    pub prompt_tok_per_sec: f64,
    #[serde(default)]
    pub live_ema_tok_per_sec: Option<f64>,
    #[serde(default)]
    pub observed_turns: u64,
    pub recommended_max_ctx: u32,
    pub predict_scale: f32,
    pub calibrated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CalibrationStore {
    pub models: HashMap<String, ModelCalibration>,
}

impl CalibrationStore {
    pub fn load_or_init() -> Self {
        let path = PathBuf::from(CALIBRATION_PATH);
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(store) = serde_json::from_str::<Self>(&raw) {
                return store;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<()> {
        let path = PathBuf::from(CALIBRATION_PATH);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Не удалось создать директорию калибровки: {}", parent.display())
            })?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(&path, json)
            .with_context(|| format!("Не удалось записать файл калибровки: {}", path.display()))?;
        Ok(())
    }

    /// Обновляет фактическую скорость модели по результатам обычного хода в чате (EMA с защитой от выбросов).
    pub fn observe_turn_performance(
        &mut self,
        model_name: &str,
        stats: &StreamStats,
        model_sizes_bytes: &HashMap<String, u64>,
    ) -> Result<Option<f64>> {
        let (Some(tokens), Some(eval_ns)) = (stats.completion_tokens, stats.eval_duration_ns) else {
            return Ok(None);
        };

        if tokens < 16 || eval_ns < 50_000_000 {
            return Ok(None);
        }

        let measured_tps = tokens as f64 / (eval_ns as f64 / 1_000_000_000.0);
        if !(0.5..=500.0).contains(&measured_tps) {
            return Ok(None);
        }

        let mem = SystemMemoryInfo::detect(&[]);
        let bill = estimate_model_billions(model_name, model_sizes_bytes.get(model_name).copied());
        let alpha = 0.25;

        let entry = self
            .models
            .entry(model_name.to_string())
            .or_insert_with(|| ModelCalibration {
                model_name: model_name.to_string(),
                short_tok_per_sec: measured_tps,
                long_tok_per_sec: measured_tps,
                prompt_tok_per_sec: 0.0,
                live_ema_tok_per_sec: Some(measured_tps),
                observed_turns: 0,
                recommended_max_ctx: 8192,
                predict_scale: 1.0,
                calibrated_at: Utc::now(),
            });

        let prev_ema = entry.live_ema_tok_per_sec.unwrap_or(entry.long_tok_per_sec);
        let new_ema = prev_ema * (1.0 - alpha) + measured_tps * alpha;
        entry.live_ema_tok_per_sec = Some(new_ema);
        entry.observed_turns += 1;
        entry.calibrated_at = Utc::now();

        if let (Some(p_tok), Some(p_ns)) = (stats.prompt_tokens, stats.prompt_eval_duration_ns) {
            if p_tok >= 32 && p_ns >= 20_000_000 {
                let p_tps = p_tok as f64 / (p_ns as f64 / 1_000_000_000.0);
                if (1.0..=5000.0).contains(&p_tps) {
                    entry.prompt_tok_per_sec = if entry.prompt_tok_per_sec <= 0.0 {
                        p_tps
                    } else {
                        entry.prompt_tok_per_sec * 0.75 + p_tps * 0.25
                    };
                }
            }
        }

        let effective_tps = new_ema.min(entry.long_tok_per_sec.max(new_ema * 0.8));
        entry.recommended_max_ctx = if effective_tps < 6.0 || mem.avail_mb < 4500 || bill >= 24.0 {
            4096
        } else if effective_tps < 14.0 || mem.avail_mb < 8500 || bill >= 12.0 {
            8192
        } else if mem.avail_mb < 16000 {
            16384
        } else {
            24576
        };

        entry.predict_scale = if effective_tps < 6.0 {
            0.75
        } else if effective_tps < 14.0 {
            0.90
        } else if effective_tps >= 35.0 {
            1.15
        } else {
            1.0
        };

        let ret = Some(new_ema);
        self.save()?;
        Ok(ret)
    }
}

pub async fn run_calibration(
    client: &OllamaClient,
    model_name: &str,
    model_sizes_bytes: &HashMap<String, u64>,
    calibration_store: &mut CalibrationStore,
) -> Result<ModelCalibration> {
    let threads = compute_optimal_threads(1, false);
    let short_opts = ModelOptions {
        num_ctx: Some(4096),
        temperature: Some(0.2),
        repeat_penalty: Some(1.05),
        num_predict: Some(128),
        num_thread: Some(threads),
    };
    let short_msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: "Ответь кратко в 3 пунктах: чем полезен локальный AI-ассистент на Rust?".to_string(),
    }];

    let t0 = Instant::now();
    let (_, stats_short) = client
        .chat_stream_with_tuning(model_name, &short_msgs, Some(&short_opts), Some("10m"), |_| Ok(()))
        .await?;
    let elapsed_short = t0.elapsed().as_secs_f64().max(0.001);
    let short_tokens = stats_short.completion_tokens.unwrap_or(64).max(1) as f64;
    let short_tok_per_sec = if let Some(ns) = stats_short.eval_duration_ns {
        if ns > 0 {
            short_tokens / (ns as f64 / 1_000_000_000.0)
        } else {
            short_tokens / elapsed_short
        }
    } else {
        short_tokens / elapsed_short
    };

    let long_opts = ModelOptions {
        num_ctx: Some(8192),
        temperature: Some(0.2),
        repeat_penalty: Some(1.08),
        num_predict: Some(256),
        num_thread: Some(threads),
    };
    let long_msgs = vec![ChatMessage {
        role: "user".to_string(),
        content: format!(
            "Проанализируй этот фрагмент лога и напиши краткий разбор ошибок:\n{}",
            "2026-12-01 INFO worker tick ok; WARN latency=420ms; ERR timeout retry=1\n".repeat(55)
        ),
    }];

    let t1 = Instant::now();
    let (_, stats_long) = client
        .chat_stream_with_tuning(model_name, &long_msgs, Some(&long_opts), Some("10m"), |_| Ok(()))
        .await?;
    let elapsed_long = t1.elapsed().as_secs_f64().max(0.001);
    let long_tokens = stats_long.completion_tokens.unwrap_or(128).max(1) as f64;
    let long_tok_per_sec = if let Some(ns) = stats_long.eval_duration_ns {
        if ns > 0 {
            long_tokens / (ns as f64 / 1_000_000_000.0)
        } else {
            long_tokens / elapsed_long
        }
    } else {
        long_tokens / elapsed_long
    };

    let prompt_tokens = stats_long.prompt_tokens.unwrap_or(0) as f64;
    let prompt_tok_per_sec = if prompt_tokens > 0.0 {
        if let Some(p_ns) = stats_long.prompt_eval_duration_ns {
            if p_ns > 0 {
                prompt_tokens / (p_ns as f64 / 1_000_000_000.0)
            } else {
                prompt_tokens / elapsed_long
            }
        } else {
            prompt_tokens / elapsed_long
        }
    } else {
        0.0
    };

    let mem = SystemMemoryInfo::detect(&[]);
    let bill = estimate_model_billions(model_name, model_sizes_bytes.get(model_name).copied());

    let recommended_max_ctx: u32 = if long_tok_per_sec < 6.0 || mem.avail_mb < 4500 || bill >= 24.0 {
        4096
    } else if long_tok_per_sec < 14.0 || mem.avail_mb < 8500 || bill >= 12.0 {
        8192
    } else if mem.avail_mb < 16000 {
        16384
    } else {
        24576
    };

    let predict_scale: f32 = if long_tok_per_sec < 6.0 {
        0.75
    } else if long_tok_per_sec < 14.0 {
        0.90
    } else if short_tok_per_sec >= 35.0 {
        1.15
    } else {
        1.0
    };

    let record = ModelCalibration {
        model_name: model_name.to_string(),
        short_tok_per_sec,
        long_tok_per_sec,
        prompt_tok_per_sec,
        live_ema_tok_per_sec: Some(long_tok_per_sec),
        observed_turns: 0,
        recommended_max_ctx,
        predict_scale,
        calibrated_at: Utc::now(),
    };

    calibration_store
        .models
        .insert(model_name.to_string(), record.clone());
    calibration_store.save()?;

    Ok(record)
}
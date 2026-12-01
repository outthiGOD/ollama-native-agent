mod lexicons;
mod memory;
mod ollama;
mod tools;
mod tuning;

use anyhow::Result;
use memory::{compaction::MemoryUsage, ChatMemory};
use ollama::{ModelOptions, OllamaClient};
use serde_json::Value;
use std::collections::HashMap;
use std::io::{self, Write};
use tools::{ToolCall, ToolEngine};
use tuning::{
    build_continuation_prompt, calibration::run_calibration, is_continuation_request,
    is_likely_memory_or_ctx_error, tune_for_turn_v2, CalibrationStore, OverrideStore,
    ProfileOverride, TaskProfile,
};

async fn prompt_model_selection(
    client: &OllamaClient,
    models_with_sizes: &[(String, u64)],
) -> Result<(String, HashMap<String, u64>)> {
    let model_sizes_bytes = client.model_sizes_map().await;

    println!("Доступные модели в Ollama:");
    for (idx, (name, size_bytes)) in models_with_sizes.iter().enumerate() {
        let size_gb = *size_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        if size_gb > 0.1 {
            println!("  [{}] {} ({:.1} ГБ)", idx + 1, name, size_gb);
        } else {
            println!("  [{}] {}", idx + 1, name);
        }
    }

    print!("\nВыберите номер модели (Enter для первой): ");
    io::stdout().flush()?;

    let mut choice_input = String::new();
    io::stdin().read_line(&mut choice_input)?;

    let selected_model = match choice_input.trim().parse::<usize>() {
        Ok(num) if num >= 1 && num <= models_with_sizes.len() => {
            models_with_sizes[num - 1].0.clone()
        }
        _ => models_with_sizes[0].0.clone(),
    };

    Ok((selected_model, model_sizes_bytes))
}

fn print_startup_banner(
    selected_model: &str,
    memory: &ChatMemory,
    tool_engine: &ToolEngine,
    compress_threshold: f64,
    keep_last: usize,
) {
    println!("\nВыбрана модель: {}", selected_model);
    println!(
        "Память: порог сжатия {:.0}%, хвост {} сообщ., бюджет памяти ~{} ток.",
        compress_threshold * 100.0,
        keep_last,
        memory.memory_budget_tokens
    );
    println!(
        "Загружено: якорей={}, фактов={}, проектных заметок={}, карточка={}, свежих сообщ.={}",
        memory.pinned_facts.len(),
        memory.semantic_notes.len(),
        memory.project_notes.len(),
        if memory.summary.is_some() { "да" } else { "нет" },
        memory.recent.len()
    );
    println!(
        "Песочница инструментов: корень '{}'",
        tool_engine.sandbox.primary_root().display()
    );
    println!(
        "Команды: /exit, /clear, /summary, /context, /memory [pins|sem|prj], /pin <текст>, /remember <текст>, /project-note <текст>, /forget <id или фраза>, /calibrate, /override <code|web|files|chat> [ctx=..] [temp=..] [pred=..] [model], /override-clear [профиль] [model], /tool <fs_tree|fs_search|fs_grep|fs_stat|fs_read> [json]\n"
    );
}

fn print_context_usage(u: &MemoryUsage) {
    println!(
        "\n[Контекст: ~{} / {} токенов ({:.1}%), источник: {}, свежих сообщ.: {}, карточка: {}, якорей: {}, фактов: {}, проект: {}]\n",
        u.used_tokens_est,
        u.context_limit_tokens,
        u.usage_ratio * 100.0,
        if u.has_real_tokens { "Ollama + дельта" } else { "оценка по символам" },
        u.recent_messages,
        if u.has_summary { "есть" } else { "нет" },
        u.pinned_count,
        u.semantic_count,
        u.project_count
    );
}

fn parse_override_command(rest: &str) -> Option<(TaskProfile, ProfileOverride, bool)> {
    let parts: Vec<&str> = rest.split_whitespace().collect();
    let prof = parts.first().and_then(|p| TaskProfile::from_label(p))?;

    let mut ov = ProfileOverride::default();
    let mut bind_to_model = false;

    for token in parts.iter().skip(1) {
        if token.eq_ignore_ascii_case("model") {
            bind_to_model = true;
        } else if let Some(v) = token.strip_prefix("ctx=") {
            if let Ok(n) = v.parse::<u32>() {
                ov.num_ctx = Some(n);
            }
        } else if let Some(v) = token.strip_prefix("temp=") {
            if let Ok(f) = v.parse::<f32>() {
                ov.temperature = Some(f);
            }
        } else if let Some(v) = token.strip_prefix("pred=") {
            if let Ok(n) = v.parse::<i32>() {
                ov.num_predict = Some(n);
            }
        }
    }

    if ov.num_ctx.is_none() && ov.temperature.is_none() && ov.num_predict.is_none() {
        return None;
    }

    Some((prof, ov, bind_to_model))
}

fn parse_tool_command(rest: &str) -> Result<(String, Value)> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        anyhow::bail!(
            "Укажите имя инструмента и опционально JSON-аргументы. Пример: /tool fs_read {{\"path\":\"Cargo.toml\",\"start_line\":1,\"line_count\":30}}"
        );
    }

    let (name, args_part) = match trimmed.find(char::is_whitespace) {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    };

    let arguments = if args_part.is_empty() {
        Value::Object(serde_json::Map::new())
    } else {
        serde_json::from_str::<Value>(args_part)?
    };

    Ok((name.to_string(), arguments))
}

async fn run_chat_loop(
    client: &OllamaClient,
    selected_model: &str,
    model_sizes_bytes: &HashMap<String, u64>,
    memory: &mut ChatMemory,
    calibration: &mut CalibrationStore,
    overrides: &mut OverrideStore,
    tool_engine: &ToolEngine,
) -> Result<()> {
    let mut previous_ctx: Option<u32> = None;
    let mut last_profile: Option<TaskProfile> = None;
    let mut last_assistant_reply: Option<String> = None;

    loop {
        print!("Вы > ");
        io::stdout().flush()?;

        let mut user_input = String::new();
        if io::stdin().read_line(&mut user_input)? == 0 {
            memory.save_to_disk()?;
            break;
        }
        let text = user_input.trim();
        if text.is_empty() {
            continue;
        }

        if text == "/exit" {
            memory.save_to_disk()?;
            break;
        }

        if text == "/clear" {
            memory.clear_short_term()?;
            previous_ctx = None;
            last_profile = None;
            last_assistant_reply = None;
            println!("[Короткая память очищена; якоря, смысловая и проектная память сохранены]\n");
            continue;
        }

        if text == "/summary" {
            match &memory.summary {
                Some(card) => println!("\n[Карточка состояния]\n{}\n", card),
                None => println!("\n[Карточка состояния ещё не формировалась]\n"),
            }
            continue;
        }

        if text == "/context" {
            let u = memory.usage();
            print_context_usage(&u);
            continue;
        }

        if text == "/memory" || text.starts_with("/memory ") {
            let filter = text.strip_prefix("/memory ").map(|s| s.trim()).unwrap_or("");
            println!(
                "\n[Слои памяти (бюджет подмешивания: ~{} токенов)]",
                memory.memory_budget_tokens
            );
            if filter.is_empty() || filter == "pins" {
                println!("  Жёсткие якоря ({}):", memory.pinned_facts.len());
                for n in &memory.pinned_facts {
                    println!("    - [{}] {}", n.id, n.content);
                }
            }
            if filter.is_empty() || filter == "sem" {
                println!("  Смысловая память ({}):", memory.semantic_notes.len());
                for n in &memory.semantic_notes {
                    println!("    - [{}] {}", n.id, n.content);
                }
            }
            if filter.is_empty() || filter == "prj" {
                println!("  Проектная память ({}):", memory.project_notes.len());
                for n in &memory.project_notes {
                    println!("    - [{}] {}", n.id, n.content);
                }
            }
            println!();
            continue;
        }

        if let Some(pin_text) = text.strip_prefix("/pin ") {
            let updated = memory.add_pinned_fact(pin_text)?;
            println!(
                "[{} в жёсткие якоря]\n",
                if updated { "Обновлено" } else { "Добавлено" }
            );
            continue;
        }

        if let Some(note_text) = text.strip_prefix("/remember ") {
            let updated = memory.add_semantic_note(note_text)?;
            println!(
                "[{} в смысловую память]\n",
                if updated { "Обновлено" } else { "Добавлено" }
            );
            continue;
        }

        if let Some(proj_text) = text.strip_prefix("/project-note ") {
            let updated = memory.add_project_note(proj_text)?;
            println!(
                "[{} в проектную память]\n",
                if updated { "Обновлено" } else { "Добавлено" }
            );
            continue;
        }

        if let Some(forget_query) = text.strip_prefix("/forget ") {
            let removed = memory.forget(forget_query)?;
            if removed.is_empty() {
                println!("[Совпадений для удаления не найдено]\n");
            } else {
                println!("[Удалено записей: {}]", removed.len());
                for item in removed {
                    println!("  - {}", item);
                }
                println!();
            }
            continue;
        }

        if text == "/calibrate" {
            println!(
                "\n[Запускаю калибровку модели '{}' (короткий + длинный тест)...]",
                selected_model
            );
            let cal = run_calibration(
                client,
                selected_model,
                model_sizes_bytes,
                calibration,
            )
            .await?;
            println!(
                "[Калибровка готова: короткий тест {:.1} tok/s, длинный тест {:.1} tok/s, промпт {:.1} tok/s, рек. max_ctx={}, scale={:.2}]\n",
                cal.short_tok_per_sec,
                cal.long_tok_per_sec,
                cal.prompt_tok_per_sec,
                cal.recommended_max_ctx,
                cal.predict_scale
            );
            continue;
        }

        if let Some(rest) = text.strip_prefix("/override ") {
            let Some((prof, ov, bind_to_model)) = parse_override_command(rest) else {
                println!("[Укажите профиль (code, web, files, chat) и хотя бы один параметр (ctx=..., temp=..., pred=..., опционально 'model'). Пример: /override code ctx=12288 temp=0.15 pred=6144]\n");
                continue;
            };

            let model_opt = if bind_to_model {
                Some(selected_model)
            } else {
                None
            };
            overrides.set_override(model_opt, prof, ov)?;
            println!(
                "[Сохранено переопределение для профиля '{}' ({})]\n",
                prof.label(),
                if bind_to_model {
                    selected_model
                } else {
                    "все модели"
                }
            );
            continue;
        }

        if text == "/override-clear" || text.starts_with("/override-clear ") {
            let arg = text
                .strip_prefix("/override-clear")
                .map(|s| s.trim())
                .unwrap_or("");
            let parts: Vec<&str> = arg.split_whitespace().collect();
            let bind_to_model = parts.iter().any(|t| t.eq_ignore_ascii_case("model"));
            let prof = parts.iter().find_map(|t| TaskProfile::from_label(t));
            let model_opt = if bind_to_model {
                Some(selected_model)
            } else {
                None
            };
            let count = overrides.clear_override(model_opt, prof)?;
            println!("[Сброшено переопределений: {}]\n", count);
            continue;
        }

        if text == "/tool" || text.starts_with("/tool ") {
            let rest = text.strip_prefix("/tool").map(|s| s.trim()).unwrap_or("");
            match parse_tool_command(rest) {
                Ok((name, arguments)) => {
                    let res = tool_engine.execute(&ToolCall { name, arguments });
                    println!(
                        "\n[Инструмент '{}' | ok={} | усечено={}]\n{}\n",
                        res.tool_name, res.ok, res.truncated, res.output
                    );
                }
                Err(err) => {
                    println!("\n[Ошибка разбора /tool: {:#}]\n", err);
                }
            }
            continue;
        }

        let is_cont = is_continuation_request(text);
        let effective_input = if is_cont {
            build_continuation_prompt(text, last_assistant_reply.as_deref())
        } else {
            text.to_string()
        };

        let running_models = client.list_running_models().await.unwrap_or_default();
        let current_usage = memory.usage();
        let plan = tune_for_turn_v2(
            selected_model,
            text,
            current_usage.used_tokens_est,
            previous_ctx,
            last_profile,
            &running_models,
            model_sizes_bytes,
            calibration,
            overrides,
        );

        let mut active_opts: ModelOptions = plan.options.clone();
        if let Some(ctx) = active_opts.num_ctx {
            memory.set_context_limit_tokens(ctx as usize);
            previous_ctx = Some(ctx);
        }

        let tools_summary = if plan.pruned_tools.is_empty() {
            "none".to_string()
        } else {
            plan.pruned_tools
                .iter()
                .map(|t| t.name)
                .collect::<Vec<_>>()
                .join(",")
        };

        let offload_info = if plan.memory_info.host_ram_used_by_ollama_mb > 0 {
            format!(", CPU-RAM +{}МБ", plan.memory_info.host_ram_used_by_ollama_mb)
        } else {
            String::new()
        };

        println!(
            "\n[Автонастройка: профиль={}{}, temp={:.2}, num_ctx={}, num_predict={}, threads={}, keep_alive={}, RAM {}/{}МБ, VRAM {}МБ (доля {:.0}%){}, tools=[{}]{}{}]",
            plan.profile.label(),
            if is_cont && last_profile.is_some() {
                " (продолжение)"
            } else {
                ""
            },
            active_opts.temperature.unwrap_or(0.6),
            active_opts.num_ctx.unwrap_or(4096),
            active_opts.num_predict.unwrap_or(1536),
            active_opts.num_thread.unwrap_or(4),
            plan.keep_alive,
            plan.memory_info.avail_mb,
            plan.memory_info.total_mb,
            plan.memory_info.vram_used_mb,
            plan.memory_info.vram_share * 100.0,
            offload_info,
            tools_summary,
            if plan.used_calibration { " [cal]" } else { "" },
            if plan.used_override { " [ov]" } else { "" }
        );

        if let Some(tip) = plan.kv_tip {
            println!("[Совет по KV-кэшу: {}]", tip);
        }

        memory.push("user", effective_input);
        let messages_to_send = memory.build_messages();

        print!("Ассистент > ");
        io::stdout().flush()?;

        let stream_res = client
            .chat_stream_with_tuning(
                selected_model,
                &messages_to_send,
                Some(&active_opts),
                Some(plan.keep_alive.as_str()),
                |piece| {
                    print!("{}", piece);
                    io::stdout().flush()?;
                    Ok(())
                },
            )
            .await;

        let (reply, stats) = match stream_res {
            Ok(ok_pair) => ok_pair,
            Err(err)
                if is_likely_memory_or_ctx_error(&err)
                    && active_opts.num_ctx.unwrap_or(4096) > 2048 =>
            {
                let fallback_ctx = (active_opts.num_ctx.unwrap_or(4096) / 2).max(2048);
                active_opts.num_ctx = Some(fallback_ctx);
                previous_ctx = Some(fallback_ctx);
                memory.set_context_limit_tokens(fallback_ctx as usize);
                println!(
                    "\n[Авто-откат при ошибке памяти/контекста: снижаю num_ctx до {} и повторяю запрос...]",
                    fallback_ctx
                );
                print!("Ассистент > ");
                io::stdout().flush()?;

                client
                    .chat_stream_with_tuning(
                        selected_model,
                        &messages_to_send,
                        Some(&active_opts),
                        Some("2m"),
                        |piece| {
                            print!("{}", piece);
                            io::stdout().flush()?;
                            Ok(())
                        },
                    )
                    .await?
            }
            Err(err) => return Err(err),
        };

        if reply.trim().is_empty() {
            println!("[Модель вернула пустой ответ]");
        }
        println!("\n");

        let live_ema = calibration
            .observe_turn_performance(selected_model, &stats, model_sizes_bytes)
            .unwrap_or(None);

        memory.record_stream_stats(&stats);
        let usage_after_reply = memory.usage();

        if let (Some(p), Some(c)) = (stats.prompt_tokens, stats.completion_tokens) {
            let cached_info = stats
                .prompt_cached_tokens
                .filter(|&n| n > 0)
                .map(|n| format!(", кэш префикса {}", n))
                .unwrap_or_default();
            let speed_info = live_ema
                .map(|tps| format!(" | скорость ~{:.1} tok/s", tps))
                .unwrap_or_default();
            println!(
                "[Токены: промпт {}{}, ответ {}{} | контекст ~{} / {} ({:.1}%)]\n",
                p,
                cached_info,
                c,
                speed_info,
                usage_after_reply.used_tokens_est,
                usage_after_reply.context_limit_tokens,
                usage_after_reply.usage_ratio * 100.0
            );
        } else {
            println!(
                "[Контекст: ~{} / {} токенов ({:.1}%)]\n",
                usage_after_reply.used_tokens_est,
                usage_after_reply.context_limit_tokens,
                usage_after_reply.usage_ratio * 100.0
            );
        }

        last_profile = Some(plan.profile);
        if !reply.trim().is_empty() {
            last_assistant_reply = Some(reply.clone());
            memory.push("assistant", reply);
        }
        memory.save_to_disk()?;

        if let Some(after_compress) = memory.compress_if_needed(client, selected_model).await? {
            println!(
                "[Карточка состояния обновлена и атомарно сохранена: контекст ~{} / {} токенов ({:.1}%)]\n",
                after_compress.used_tokens_est,
                after_compress.context_limit_tokens,
                after_compress.usage_ratio * 100.0
            );
        }
    }

    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let client = OllamaClient::new("http://localhost:11434");
    let models_with_sizes = client.list_models_with_sizes().await?;

    if models_with_sizes.is_empty() {
        println!("В Ollama не найдено установленных моделей. Установите модель командой `ollama pull <имя>` и попробуйте снова.");
        return Ok(());
    }

    let (selected_model, model_sizes_bytes) =
        prompt_model_selection(&client, &models_with_sizes).await?;

    let context_limit_tokens = 4096;
    let compress_threshold = 0.70;
    let keep_last = 4;
    let memory_budget_tokens = 500;
    let storage_path = "data/memory/memory_state.json";

    let mut memory = ChatMemory::load_or_init(
        context_limit_tokens,
        compress_threshold,
        keep_last,
        memory_budget_tokens,
        storage_path,
    )?;

    let mut calibration = CalibrationStore::load_or_init();
    let mut overrides = OverrideStore::load_or_init();
    let tool_engine = ToolEngine::new();

    print_startup_banner(
        &selected_model,
        &memory,
        &tool_engine,
        compress_threshold,
        keep_last,
    );

    let loop_res = run_chat_loop(
        &client,
        &selected_model,
        &model_sizes_bytes,
        &mut memory,
        &mut calibration,
        &mut overrides,
        &tool_engine,
    )
    .await;

    let _ = memory.save_to_disk();
    loop_res
}
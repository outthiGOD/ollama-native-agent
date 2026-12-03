use super::{ToolCall, ToolEngine};
use crate::ollama::{ChatMessage, ModelOptions, OllamaClient, StreamStats};
use crate::tuning::hardware::is_likely_memory_or_ctx_error;
use crate::tuning::tools::{ToolRisk, ToolSpec};
use anyhow::Result;
use serde_json::Value;
use std::collections::HashSet;
use std::io::{self, Write};

const MAX_TOOL_STEPS: usize = 5;

/// Оставляет только безопасные read-only инструменты для автономного вызова моделью.
pub fn filter_autonomous_readonly_tools(pruned_tools: &[ToolSpec]) -> Vec<ToolSpec> {
    pruned_tools
        .iter()
        .copied()
        .filter(|t| matches!(t.risk, ToolRisk::ReadOnly) && t.category == "files")
        .collect()
}

fn describe_tool(spec: &ToolSpec) -> &'static str {
    match spec.name {
        "fs_tree" => {
            "- fs_tree: дерево каталогов и файлов с учётом .gitignore и словаря игнорируемых папок. Аргументы: {\"path\"?: string, \"max_depth\"?: number, \"max_entries\"?: number, \"include_hidden\"?: bool, \"dirs_only\"?: bool, \"extension\"?: string, \"show_size\"?: bool, \"respect_gitignore\"?: bool, \"use_ignore_lexicon\"?: bool}"
        }
        "fs_search" => {
            "- fs_search: поиск файлов и каталогов по имени, маске, расширению и релевантности. Аргументы: {\"query\"?: string, \"path\"?: string, \"extension\"?: string, \"extensions\"?: [string], \"kind\"?: \"any\"|\"file\"|\"dir\", \"sort_by\"?: \"relevance\"|\"name\"|\"mtime\", \"respect_gitignore\"?: bool, \"max_results\"?: number, \"include_hidden\"?: bool, \"use_everything\"?: bool}"
        }
        "fs_grep" => {
            "- fs_grep: поиск строки/подстроки по содержимому файлов с группировкой по файлам и символами. Аргументы: {\"pattern\": string, \"path\"?: string, \"extension\"?: string, \"case_insensitive\"?: bool, \"whole_word\"?: bool, \"skip_comments\"?: bool, \"include_symbol\"?: bool, \"compact\"?: bool, \"context_lines\"?: number, \"max_per_file\"?: number, \"max_matches\"?: number}"
        }
        "fs_stat" => {
            "- fs_stat: подробные метаданные файла, каталога или ссылки (размер, тип, mtime, число строк и хэш для текстовых файлов). Аргументы: {\"path\": string, \"compact\"?: bool}"
        }
        "fs_read" => {
            "- fs_read: чтение текстового файла чанками, по имени символа или в режиме карты символов (`outline`). Аргументы: {\"path\": string, \"mode\"?: \"lines\"|\"outline\", \"symbol\"?: string, \"context_padding\"?: number, \"start_line\"?: number, \"line_count\"?: number (по умолчанию 150), \"ranges\"?: [{\"start_line\": number, \"line_count\": number}]}"
        }
        _ => "",
    }
}

pub fn build_tools_system_prompt(allowed_tools: &[ToolSpec], sandbox_root: &str) -> Option<String> {
    if allowed_tools.is_empty() {
        return None;
    }

    let mut lines = vec![
        format!(
            "У тебя есть доступ к локальным инструментам чтения файлов в песочнице проекта (корень {}).",
            sandbox_root
        ),
        "Доступные инструменты на этот ход:".to_string(),
    ];

    for spec in allowed_tools {
        let desc = describe_tool(spec);
        if !desc.is_empty() {
            lines.push(desc.to_string());
        }
    }

    lines.push(String::new());
    lines.push("Правила вызова инструментов:".to_string());
    lines.push("1. Если для точного ответа нужно посмотреть структуру папок, найти файл или прочитать код/конфиг — вызови инструмент, а не угадывай содержимое.".to_string());
    lines.push("2. Для вызова инструмента выведи СТРОГО один блок формата:\n<tool_call>{\"name\": \"имя_инструмента\", \"arguments\": { ... }}</tool_call>".to_string());
    lines.push("3. Не добавляй поясняющий текст до или после <tool_call> — дождись результата инструмента.".to_string());
    lines.push("4. Когда данных достаточно, дай обычный финальный ответ пользователю на русском языке без тега <tool_call>.".to_string());

    Some(lines.join("\n"))
}

fn clean_json_block(raw: &str) -> &str {
    raw.trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim()
}

fn extract_tool_call(raw_reply: &str) -> Option<ToolCall> {
    let trimmed = raw_reply.trim();

    if let Some(start_tag) = trimmed.find("<tool_call>") {
        let after_start = &trimmed[start_tag + "<tool_call>".len()..];
        let json_str = if let Some(end_tag) = after_start.find("</tool_call>") {
            after_start[..end_tag].trim()
        } else {
            after_start.trim()
        };

        let clean_json = clean_json_block(json_str);
        if let Ok(call) = serde_json::from_str::<ToolCall>(clean_json) {
            return Some(call);
        }
    }

    let candidate = clean_json_block(trimmed);
    if candidate.starts_with('{') && candidate.ends_with('}') {
        if let Ok(val) = serde_json::from_str::<Value>(candidate) {
            if val.get("name").and_then(|v| v.as_str()).is_some() {
                if let Ok(call) = serde_json::from_value::<ToolCall>(val) {
                    return Some(call);
                }
            }
        }
    }

    None
}

fn looks_like_tool_prefix(buf: &str) -> bool {
    let t = buf.trim_start();
    if t.is_empty() {
        return true;
    }
    "<tool_call>".starts_with(t)
        || t.starts_with("<tool_call>")
        || t.starts_with("```json")
        || t.starts_with("{\"name\"")
        || t.starts_with("{\n  \"name\"")
}

async fn stream_once_with_ctx_fallback(
    client: &OllamaClient,
    model: &str,
    messages: &[ChatMessage],
    active_opts: &mut ModelOptions,
    keep_alive: &str,
    stream_to_stdout: bool,
) -> Result<(String, StreamStats, Option<u32>)> {
    let mut header_printed = false;
    let mut buffered_prefix = String::new();
    let mut suppressed_tool_stream = false;

    let res = client
        .chat_stream_with_tuning(
            model,
            messages,
            Some(active_opts),
            Some(keep_alive),
            |piece| {
                if !stream_to_stdout || suppressed_tool_stream {
                    return Ok(());
                }

                if !header_printed {
                    buffered_prefix.push_str(piece);
                    let trimmed = buffered_prefix.trim_start();
                    if trimmed.len() >= 12 || !looks_like_tool_prefix(trimmed) {
                        if looks_like_tool_prefix(trimmed) {
                            suppressed_tool_stream = true;
                        } else {
                            print!("Ассистент > {}", buffered_prefix);
                            io::stdout().flush()?;
                            header_printed = true;
                            buffered_prefix.clear();
                        }
                    }
                } else {
                    print!("{}", piece);
                    io::stdout().flush()?;
                }
                Ok(())
            },
        )
        .await;

    match res {
        Ok((reply, stats)) => {
            if stream_to_stdout
                && !suppressed_tool_stream
                && !header_printed
                && !buffered_prefix.is_empty()
            {
                print!("Ассистент > {}", buffered_prefix);
                io::stdout().flush()?;
            }
            Ok((reply, stats, None))
        }
        Err(err)
            if is_likely_memory_or_ctx_error(&err)
                && active_opts.num_ctx.unwrap_or(4096) > 2048 =>
        {
            let fallback_ctx = (active_opts.num_ctx.unwrap_or(4096) / 2).max(2048);
            active_opts.num_ctx = Some(fallback_ctx);
            println!(
                "\n[Авто-откат при ошибке памяти/контекста: снижаю num_ctx до {} и повторяю запрос...]",
                fallback_ctx
            );
            print!("Ассистент > ");
            io::stdout().flush()?;

            let (reply, stats) = client
                .chat_stream_with_tuning(model, messages, Some(active_opts), Some("2m"), |piece| {
                    print!("{}", piece);
                    io::stdout().flush()?;
                    Ok(())
                })
                .await?;
            Ok((reply, stats, Some(fallback_ctx)))
        }
        Err(err) => Err(err),
    }
}

pub struct AgentTurnOutcome {
    pub final_reply: String,
    pub last_stats: StreamStats,
    pub updated_ctx: Option<u32>,
    pub tool_calls_made: usize,
}

pub async fn run_turn_with_tools(
    client: &OllamaClient,
    model: &str,
    base_messages: Vec<ChatMessage>,
    allowed_tools: &[ToolSpec],
    tool_engine: &ToolEngine,
    active_opts: &mut ModelOptions,
    keep_alive: &str,
) -> Result<AgentTurnOutcome> {
    let mut working_messages = Vec::with_capacity(base_messages.len() + MAX_TOOL_STEPS * 2 + 1);
    let sandbox_root = tool_engine.sandbox.primary_root().display().to_string();
    if let Some(sys_tools_prompt) = build_tools_system_prompt(allowed_tools, &sandbox_root) {
        working_messages.push(ChatMessage {
            role: "system".to_string(),
            content: sys_tools_prompt,
        });
    }
    working_messages.extend(base_messages);

    let allowed_names: HashSet<&str> = allowed_tools.iter().map(|t| t.name).collect();
    let mut seen_calls: HashSet<String> = HashSet::new();
    let mut updated_ctx: Option<u32> = None;
    let mut tool_calls_made = 0usize;

    for step in 0..=MAX_TOOL_STEPS {
        let can_call_tools = !allowed_names.is_empty() && step < MAX_TOOL_STEPS;

        let (reply, stats, fb_ctx) = stream_once_with_ctx_fallback(
            client,
            model,
            &working_messages,
            active_opts,
            keep_alive,
            true,
        )
        .await?;

        if let Some(c) = fb_ctx {
            updated_ctx = Some(c);
        }

        if can_call_tools {
            if let Some(call) = extract_tool_call(&reply) {
                if !allowed_names.contains(call.name.as_str()) {
                    working_messages.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: reply,
                    });
                    working_messages.push(ChatMessage {
                        role: "user".to_string(),
                        content: format!(
                            "Инструмент '{}' недоступен на этом ходу. Используй только разрешённые инструменты чтения или дай ответ на основе имеющихся данных.",
                            call.name
                        ),
                    });
                    continue;
                }

                let call_sig = format!("{}::{}", call.name, call.arguments);
                if !seen_calls.insert(call_sig) {
                    working_messages.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: reply,
                    });
                    working_messages.push(ChatMessage {
                        role: "user".to_string(),
                        content: "Ты уже вызывал этот инструмент с теми же аргументами. Используй полученный выше результат и сформулируй финальный ответ пользователю.".to_string(),
                    });
                    continue;
                }

                println!(
                    "\n[Авто-инструмент #{}: {} {}]",
                    tool_calls_made + 1,
                    call.name,
                    call.arguments
                );

                let exec_res = tool_engine.execute(&call);
                tool_calls_made += 1;

                println!(
                    "[Результат '{}': ok={}, усечено={}, {} симв.]",
                    exec_res.tool_name,
                    exec_res.ok,
                    exec_res.truncated,
                    exec_res.output.chars().count()
                );

                working_messages.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: reply,
                });
                working_messages.push(ChatMessage {
                    role: "user".to_string(),
                    content: format!(
                        "Результат инструмента '{}' (ok={}):\n{}\n\nЕсли данных достаточно — ответь пользователю. Если нужен ещё один файл/поиск — вызови следующий инструмент.",
                        exec_res.tool_name, exec_res.ok, exec_res.output
                    ),
                });
                continue;
            }
        }

        return Ok(AgentTurnOutcome {
            final_reply: reply,
            last_stats: stats,
            updated_ctx,
            tool_calls_made,
        });
    }

    Ok(AgentTurnOutcome {
        final_reply: String::new(),
        last_stats: StreamStats::default(),
        updated_ctx,
        tool_calls_made,
    })
}

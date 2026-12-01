mod memory;
mod ollama;

use anyhow::Result;
use memory::ChatMemory;
use ollama::OllamaClient;
use std::io::{self, Write};

#[tokio::main]
async fn main() -> Result<()> {
    let client = OllamaClient::new("http://localhost:11434");
    let models = client.list_models().await?;

    if models.is_empty() {
        println!("В Ollama не найдено установленных моделей. Установите модель командой `ollama pull <имя>` и попробуйте снова.");
        return Ok(());
    }

    println!("Доступные модели в Ollama:");
    for (idx, name) in models.iter().enumerate() {
        println!("  [{}] {}", idx + 1, name);
    }

    print!("\nВыберите номер модели (Enter для первой): ");
    io::stdout().flush()?;

    let mut choice_input = String::new();
    io::stdin().read_line(&mut choice_input)?;

    let selected_model = match choice_input.trim().parse::<usize>() {
        Ok(num) if num >= 1 && num <= models.len() => models[num - 1].clone(),
        _ => models[0].clone(),
    };

    let context_limit_tokens = 4096;
    let compress_threshold = 0.70;
    let keep_last = 4;
    let memory_budget_tokens = 400;
    let storage_path = "data/memory/memory_state.json";

    let mut memory = ChatMemory::load_or_init(
        context_limit_tokens,
        compress_threshold,
        keep_last,
        memory_budget_tokens,
        storage_path,
    )?;

    println!("\nВыбрана модель: {}", selected_model);
    println!(
        "Контекст: ~{} токенов (порог сжатия: {:.0}%, хвост: {} сообщ., бюджет памяти: ~{} ток.)",
        context_limit_tokens,
        compress_threshold * 100.0,
        keep_last,
        memory_budget_tokens
    );
    println!(
        "Загружено из памяти: карточка={}, свежих сообщ.={}, фактов={}, проектных заметок={}",
        if memory.summary.is_some() { "да" } else { "нет" },
        memory.recent.len(),
        memory.semantic_notes.len(),
        memory.project_notes.len()
    );
    println!(
        "Команды: /exit — выход, /clear — очистить короткую память, /summary — карточка, /context — загрузка, /memory — слои памяти, /remember <текст>, /project-note <текст>\n"
    );

    loop {
        print!("Вы > ");
        io::stdout().flush()?;

        let mut user_input = String::new();
        if io::stdin().read_line(&mut user_input)? == 0 {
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
            println!("[Короткая память и карточка состояния очищены; долговременные заметки сохранены]\n");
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
            println!(
                "\n[Контекст: ~{} / {} токенов ({:.1}%), источник: {}, свежих сообщ.: {}, карточка: {}, фактов: {}, проект: {}]\n",
                u.used_tokens_est,
                u.context_limit_tokens,
                u.usage_ratio * 100.0,
                if u.has_real_tokens { "Ollama + дельта" } else { "оценка по символам" },
                u.recent_messages,
                if u.has_summary { "есть" } else { "нет" },
                u.semantic_count,
                u.project_count
            );
            continue;
        }

        if text == "/memory" {
            println!("\n[Слои памяти (бюджет подмешивания: ~{} токенов)]", memory.memory_budget_tokens);
            println!("  Смысловая/эпизодическая память ({}):", memory.semantic_notes.len());
            for n in &memory.semantic_notes {
                println!("    - {}", n.content);
            }
            println!("  Проектная память ({}):", memory.project_notes.len());
            for n in &memory.project_notes {
                println!("    - {}", n.content);
            }
            println!();
            continue;
        }

        if let Some(note_text) = text.strip_prefix("/remember ") {
            memory.add_semantic_note(note_text)?;
            println!("[Сохранено в смысловую память]\n");
            continue;
        }

        if let Some(proj_text) = text.strip_prefix("/project-note ") {
            memory.add_project_note(proj_text)?;
            println!("[Сохранено в проектную память]\n");
            continue;
        }

        memory.push("user", text);

        let messages_to_send = memory.build_messages();
        print!("\nАссистент > ");
        io::stdout().flush()?;

        let (reply, stats) = client
            .chat_stream(&selected_model, &messages_to_send, |piece| {
                print!("{}", piece);
                io::stdout().flush()?;
                Ok(())
            })
            .await?;

        println!("\n");

        memory.record_stream_stats(&stats);
        let usage_after_reply = memory.usage();

        if let (Some(p), Some(c)) = (stats.prompt_tokens, stats.completion_tokens) {
            println!(
                "[Токены: промпт {}, ответ {} | контекст ~{} / {} ({:.1}%)]\n",
                p,
                c,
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

        memory.push("assistant", reply);
        memory.save_to_disk()?;

        if let Some(after_compress) = memory.compress_if_needed(&client, &selected_model).await? {
            println!(
                "[Карточка состояния обновлена и сохранена: контекст ~{} / {} токенов ({:.1}%)]\n",
                after_compress.used_tokens_est,
                after_compress.context_limit_tokens,
                after_compress.usage_ratio * 100.0
            );
        }
    }

    Ok(())
}
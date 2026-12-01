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

    println!("\nВыбрана модель: {}", selected_model);
    println!("Команды: /exit — выход, /clear — очистить чат, /summary — показать текущую выжимку\n");

    // Порог ~6000 символов для первого теста сжатия, оставляем последние 4 сообщения
    let mut memory = ChatMemory::new(6000, 4);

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

        match text {
            "/exit" => break,
            "/clear" => {
                memory.clear();
                println!("[История и выжимка очищены]\n");
                continue;
            }
            "/summary" => {
                match &memory.summary {
                    Some(s) => println!("\n[Текущая выжимка]\n{}\n", s),
                    None => println!("\n[Выжимка ещё не формировалась]\n"),
                }
                continue;
            }
            _ => {}
        }

        memory.push("user", text);

        let messages_to_send = memory.build_messages();
        let reply = client.chat(&selected_model, &messages_to_send).await?;

        println!("\nАссистент > {}\n", reply);
        memory.push("assistant", reply);

        if memory.compress_if_needed(&client, &selected_model).await? {
            println!("[Контекст сжат: старые реплики перенесены в выжимку]\n");
        }
    }

    Ok(())
}
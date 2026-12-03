pub mod agent_loop;
pub mod common;
pub mod fs;
pub mod security;

pub use agent_loop::{filter_autonomous_readonly_tools, run_turn_with_tools};

use crate::tuning::{truncate_tool_output, ToolSpec, ALL_TOOLS};
use anyhow::Result;
use security::SandboxPolicy;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    pub tool_name: String,
    pub ok: bool,
    pub output: String,
    pub truncated: bool,
}

pub struct ToolEngine {
    pub sandbox: SandboxPolicy,
}

impl Default for ToolEngine {
    fn default() -> Self {
        Self {
            sandbox: SandboxPolicy::load_or_init(),
        }
    }
}

impl ToolEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn spec_for(&self, tool_name: &str) -> Option<ToolSpec> {
        ALL_TOOLS.iter().copied().find(|t| t.name == tool_name)
    }

    pub fn execute(&self, call: &ToolCall) -> ToolResult {
        let max_chars = self
            .spec_for(&call.name)
            .map(|s| s.max_output_chars)
            .unwrap_or(6000);

        let raw_result: Result<String> = match call.name.as_str() {
            "fs_tree" => fs::tool_fs_tree(&self.sandbox, &call.arguments),
            "fs_search" => fs::tool_fs_search(&self.sandbox, &call.arguments),
            "fs_grep" => fs::tool_fs_grep(&self.sandbox, &call.arguments),
            "fs_stat" => fs::tool_fs_stat(&self.sandbox, &call.arguments),
            "fs_read" => fs::tool_fs_read(&self.sandbox, &call.arguments),
            other => Err(anyhow::anyhow!(
                "Инструмент '{}' ещё не подключён или не поддерживается на Этапе 1",
                other
            )),
        };

        match raw_result {
            Ok(raw) => {
                let bounded = truncate_tool_output(&raw, max_chars);
                let truncated = bounded.chars().count() < raw.chars().count();
                ToolResult {
                    tool_name: call.name.clone(),
                    ok: true,
                    output: bounded,
                    truncated,
                }
            }
            Err(err) => {
                let err_text = format!("Ошибка выполнения '{}': {:#}", call.name, err);
                let bounded = truncate_tool_output(&err_text, max_chars);
                let truncated = bounded.chars().count() < err_text.chars().count();
                ToolResult {
                    tool_name: call.name.clone(),
                    ok: false,
                    output: bounded,
                    truncated,
                }
            }
        }
    }
}

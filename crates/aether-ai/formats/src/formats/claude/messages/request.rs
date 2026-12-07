use std::collections::BTreeSet;

use serde_json::{json, Map, Value};

use crate::{
    formats::{
        context::FormatContext,
        openai::shared::{
            map_openai_reasoning_effort_to_claude_output,
            map_openai_reasoning_effort_to_thinking_budget,
        },
        shared::model_directives::claude_model_uses_adaptive_effort,
    },
    protocol::canonical::{
        canonical_extension_object_mut, canonical_instructions_to_claude_system,
        canonical_messages_to_claude, canonical_openai_reasoning_effort,
        canonical_tool_choice_to_claude, canonical_tools_to_claude, claude_extensions,
        claude_generation_config, claude_messages_to_canonical, claude_parallel_tool_calls,
        claude_system_to_canonical_instructions, claude_thinking_to_canonical,
        claude_tool_choice_to_canonical, claude_tools_to_canonical,
        compact_canonical_claude_messages, insert_f64, mark_claude_messages_request_source,
        namespace_extension_object, openai_response_format_to_canonical,
        simplify_canonical_claude_content, CanonicalContentBlock, CanonicalRequest,
    },
};

pub fn from(body: &Value, _ctx: &FormatContext) -> Option<CanonicalRequest> {
    from_raw(body)
}

pub fn to(request: &CanonicalRequest, ctx: &FormatContext) -> Option<Value> {
    to_raw_with_history_policy(
        request,
        ctx.mapped_model_or(request.model.as_str()),
        ctx.upstream_is_stream,
        !ctx.strict_format_conversion,
    )
}

pub fn from_raw(body_json: &Value) -> Option<CanonicalRequest> {
    let request = body_json.as_object()?;
    let mut canonical = CanonicalRequest {
        model: request
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        ..CanonicalRequest::default()
    };

    canonical.instructions = claude_system_to_canonical_instructions(request.get("system"))?;
    let system_text = canonical
        .instructions
        .iter()
        .map(|instruction| instruction.text.as_str())
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    if !system_text.is_empty() {
        canonical.system = Some(system_text);
    }
    canonical.messages = claude_messages_to_canonical(request.get("messages"))?;
    canonical.generation = claude_generation_config(request);
    let (tools, builtin_tools, web_search_options) =
        claude_tools_to_canonical(request.get("tools"))?;
    canonical.tools = tools;
    canonical.tool_choice = claude_tool_choice_to_canonical(request.get("tool_choice"));
    canonical.parallel_tool_calls = claude_parallel_tool_calls(request.get("tool_choice"));
    canonical.metadata = request.get("metadata").cloned();
    canonical.thinking = claude_thinking_to_canonical(request);
    canonical.response_format = openai_response_format_to_canonical(
        request
            .get("output_config")
            .and_then(|config| config.get("format")),
    );
    if let Some(schema) = canonical
        .response_format
        .as_mut()
        .and_then(|format| format.json_schema.as_mut())
        .and_then(Value::as_object_mut)
    {
        schema
            .entry("name")
            .or_insert_with(|| Value::String("response".to_string()));
    }

    canonical.extensions = claude_extensions(
        request,
        &[
            "model",
            "system",
            "messages",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "stop",
            "stop_sequences",
            "stream",
            "tools",
            "tool_choice",
            "metadata",
            "thinking",
            "output_config",
        ],
    );
    mark_claude_messages_request_source(&mut canonical.extensions);
    if !builtin_tools.is_empty() {
        canonical_extension_object_mut(&mut canonical.extensions, "claude")
            .insert("builtin_tools".to_string(), Value::Array(builtin_tools));
    }
    if let Some(web_search_options) = web_search_options {
        canonical_extension_object_mut(&mut canonical.extensions, "openai")
            .insert("web_search_options".to_string(), web_search_options);
    }
    if let Some(output_config) = request.get("output_config").cloned() {
        canonical_extension_object_mut(&mut canonical.extensions, "claude")
            .insert("output_config".to_string(), output_config);
    }
    Some(canonical)
}

pub fn to_raw(
    canonical: &CanonicalRequest,
    mapped_model: &str,
    upstream_is_stream: bool,
) -> Option<Value> {
    to_raw_with_history_policy(canonical, mapped_model, upstream_is_stream, true)
}

fn to_raw_with_history_policy(
    canonical: &CanonicalRequest,
    mapped_model: &str,
    upstream_is_stream: bool,
    repair_history: bool,
) -> Option<Value> {
    let prepared =
        crate::protocol::canonical::canonical_request_with_json_value_instruction(canonical);
    let canonical = prepared.as_ref();
    let mut output = Map::new();
    output.insert("model".to_string(), Value::String(mapped_model.to_string()));
    let is_native_claude =
        crate::protocol::canonical::is_claude_messages_request(&canonical.extensions);
    let is_gemini_source = canonical.extensions.contains_key("gemini")
        || canonical.messages.iter().any(|message| {
            message.extensions.contains_key("gemini")
                || message.content.iter().any(|block| match block {
                    CanonicalContentBlock::Thinking { extensions, .. }
                    | CanonicalContentBlock::ToolUse { extensions, .. }
                    | CanonicalContentBlock::ToolResult { extensions, .. } => {
                        extensions.contains_key("gemini")
                            || crate::protocol::canonical::is_gemini_tool_result(extensions)
                    }
                    _ => false,
                })
        });
    let mut leading_system_texts = Vec::new();
    let mut remaining_messages_start = 0usize;
    if !is_native_claude {
        while let Some(message) = canonical.messages.get(remaining_messages_start) {
            if !matches!(
                message.role,
                crate::protocol::canonical::CanonicalRole::System
                    | crate::protocol::canonical::CanonicalRole::Developer
            ) {
                break;
            }
            let text = message
                .content
                .iter()
                .filter_map(|block| match block {
                    CanonicalContentBlock::Text { text, .. } if !text.trim().is_empty() => {
                        Some(text.as_str())
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n\n");
            if !text.is_empty() {
                leading_system_texts.push(text);
            }
            remaining_messages_start += 1;
        }
    }
    output.insert(
        "messages".to_string(),
        Value::Array({
            let messages_slice = if remaining_messages_start > 0 {
                let mut trimmed = canonical.clone();
                trimmed.messages = canonical.messages[remaining_messages_start..].to_vec();
                canonical_messages_to_claude(&trimmed)?
            } else {
                canonical_messages_to_claude(canonical)?
            };
            let mut messages = messages_slice;
            if !is_native_claude && !is_gemini_source {
                strip_unsigned_foreign_thinking_blocks(&mut messages);
            }
            let messages = compact_canonical_claude_messages(messages);
            let repaired = compact_canonical_claude_messages(pair_tool_history(
                messages.clone(),
                !is_gemini_source,
            ));
            if !repair_history && repaired != messages {
                return None;
            }
            repaired
        }),
    );
    output.insert(
        "max_tokens".to_string(),
        Value::from(canonical.generation.max_tokens.unwrap_or(8192)),
    );
    if let Some(mut system) = canonical_instructions_to_claude_system(&canonical.instructions) {
        if !leading_system_texts.is_empty() {
            match &mut system {
                Value::Array(blocks) => {
                    for text in &leading_system_texts {
                        blocks.push(json!({"type": "text", "text": text}));
                    }
                }
                Value::String(existing) => {
                    existing.push_str("\n\n");
                    existing.push_str(&leading_system_texts.join("\n\n"));
                }
                _ => {}
            }
        }
        output.insert("system".to_string(), system);
    } else if let Some(system) = canonical
        .system
        .as_ref()
        .filter(|value| !value.trim().is_empty())
    {
        let mut merged = system.clone();
        if !leading_system_texts.is_empty() {
            merged.push_str("\n\n");
            merged.push_str(&leading_system_texts.join("\n\n"));
        }
        output.insert("system".to_string(), Value::String(merged));
    } else if !leading_system_texts.is_empty() {
        output.insert(
            "system".to_string(),
            Value::String(leading_system_texts.join("\n\n")),
        );
    }
    if upstream_is_stream {
        output.insert("stream".to_string(), Value::Bool(true));
    }
    if let Some(stop_sequences) = &canonical.generation.stop_sequences {
        let filtered: Vec<Value> = stop_sequences
            .iter()
            .filter(|seq| !seq.trim().is_empty())
            .cloned()
            .map(Value::String)
            .collect();
        if !filtered.is_empty() {
            output.insert("stop_sequences".to_string(), Value::Array(filtered));
        }
    }
    let mut tools = canonical_tools_to_claude(canonical);
    for tool in &mut tools {
        if let Some(schema) = tool.get_mut("input_schema") {
            let mut folded = schema.clone();
            if crate::provider_compat::tool_schema::fold_schema_root(&mut folded) {
                if !repair_history {
                    return None;
                }
                *schema = folded;
            }
        }
    }
    let mut stubbed = false;
    if tools.is_empty() {
        let names = canonical
            .messages
            .iter()
            .flat_map(|message| &message.content)
            .filter_map(|block| match block {
                CanonicalContentBlock::ToolUse { name, .. } if !name.trim().is_empty() => {
                    Some(name)
                }
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        if !repair_history && !names.is_empty() {
            return None;
        }
        for name in names {
            tools.push(json!({"name": name, "description": "Historical tool; no longer available.", "input_schema": {"type": "object", "properties": {}}}));
            stubbed = true;
        }
    }
    if !tools.is_empty() {
        output.insert("tools".to_string(), Value::Array(tools));
    }
    if let Some(tool_choice) = canonical_tool_choice_to_claude(
        canonical.tool_choice.as_ref(),
        canonical.parallel_tool_calls,
    ) {
        output.insert("tool_choice".to_string(), tool_choice);
    }
    if stubbed {
        output.insert("tool_choice".to_string(), json!({"type": "none"}));
    }
    if let Some(metadata) = canonical.metadata.clone() {
        if crate::protocol::canonical::is_claude_messages_request(&canonical.extensions) {
            output.insert("metadata".to_string(), metadata);
        } else if let Some(user_id) = metadata
            .get("user_id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
        {
            output.insert("metadata".to_string(), json!({"user_id": user_id}));
        }
    }
    let mut output_config = canonical
        .extensions
        .get("claude")
        .and_then(|value| value.get("output_config"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let forced_tool_choice = output
        .get("tool_choice")
        .and_then(|value| value.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| matches!(kind, "any" | "tool"));
    let mut thinking_enabled = false;
    if let Some(thinking) = canonical.thinking.as_ref() {
        let openai_effort = canonical_openai_reasoning_effort(thinking);
        let budget_tokens = thinking
            .budget_tokens
            .or_else(|| openai_effort.and_then(map_openai_reasoning_effort_to_thinking_budget));
        let target_model = if mapped_model.trim().is_empty() {
            canonical.model.as_str()
        } else {
            mapped_model
        };
        let uses_adaptive = claude_model_uses_adaptive_effort(target_model);
        let disabled = forced_tool_choice
            || openai_effort == Some("none")
            || (!thinking.enabled && budget_tokens.is_none_or(|budget| budget == 0));
        if disabled {
            output.insert("thinking".to_string(), json!({"type": "disabled"}));
            output_config.remove("effort");
        } else if thinking.enabled || budget_tokens.is_some() {
            if uses_adaptive {
                output.insert("thinking".to_string(), json!({"type": "adaptive"}));
                thinking_enabled = true;
            } else {
                let requested_budget = budget_tokens.unwrap_or(1024).max(1024);
                let max_tokens = canonical
                    .generation
                    .max_tokens
                    .unwrap_or_else(|| 8192.max(requested_budget.saturating_add(1024)));
                if max_tokens > 1024 {
                    let budget_cap = if max_tokens > 2048 {
                        max_tokens - 1024
                    } else {
                        1024
                    };
                    let budget = requested_budget.min(budget_cap);
                    output.insert("max_tokens".to_string(), Value::from(max_tokens));
                    output.insert(
                        "thinking".to_string(),
                        json!({"type": "enabled", "budget_tokens": budget}),
                    );
                    thinking_enabled = true;
                } else {
                    output.insert("thinking".to_string(), json!({"type": "disabled"}));
                    output_config.remove("effort");
                }
            }
        }
        if let Some(output_effort) = (thinking_enabled && claude_model_supports_output_effort(target_model))
            .then_some(openai_effort)
            .flatten()
            .and_then(map_openai_reasoning_effort_to_claude_output)
        {
            output_config.insert(
                "effort".to_string(),
                Value::String(output_effort.to_string()),
            );
        }
    }
    if !thinking_enabled {
        if canonical.generation.temperature.is_some() {
            insert_f64(&mut output, "temperature", canonical.generation.temperature);
        } else {
            insert_f64(&mut output, "top_p", canonical.generation.top_p);
        }
        if let Some(top_k) = canonical.generation.top_k {
            output.insert("top_k".to_string(), Value::from(top_k));
        }
    }
    if let Some(format) = canonical.response_format.as_ref() {
        if format.format_type == "json_schema" {
            if let Some(schema) = format
                .json_schema
                .as_ref()
                .map(|schema| schema.get("schema").unwrap_or(schema))
            {
                output_config.insert(
                    "format".to_string(),
                    json!({"type": "json_schema", "schema": schema}),
                );
            }
        } else if format.format_type == "json_object" {
            let instruction = "Respond with a valid JSON object only.";
            match output.get_mut("system") {
                Some(Value::String(existing)) => {
                    if !existing.to_ascii_lowercase().contains("json") {
                        existing.push_str("\n\n");
                        existing.push_str(instruction);
                    }
                }
                Some(Value::Array(blocks)) => {
                    let mentions_json = blocks.iter().any(|block| {
                        block
                            .get("text")
                            .and_then(Value::as_str)
                            .is_some_and(|text| text.to_ascii_lowercase().contains("json"))
                    });
                    if !mentions_json {
                        blocks.push(json!({"type": "text", "text": instruction}));
                    }
                }
                _ => {
                    output.insert(
                        "system".to_string(),
                        Value::String(instruction.to_string()),
                    );
                }
            }
        }
    }
    if !output_config.is_empty() {
        output.insert("output_config".to_string(), Value::Object(output_config));
    }
    let mut extra = namespace_extension_object(&canonical.extensions, "claude", &output);
    // output_config was merged above; do not restore an effort deliberately removed for disabled thinking.
    extra.remove("output_config");
    output.extend(extra);
    Some(Value::Object(output))
}

fn claude_model_supports_output_effort(model: &str) -> bool {
    let base = model
        .trim()
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    !(base.starts_with("claude-3") || base.starts_with("claude-2") || base.starts_with("claude-instant"))
}

// Strip unsigned thinking blocks originating from non-Claude APIs (OpenAI Chat
// reasoning_content, Responses reasoning, etc.) because Anthropic rejects any
// thinking block without a valid Anthropic cryptographic signature.
fn strip_unsigned_foreign_thinking_blocks(messages: &mut Vec<Value>) {
    messages.retain_mut(|message| {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            return true;
        }
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            return true;
        };
        blocks.retain(|block| {
            let Some(obj) = block.as_object() else {
                return true;
            };
            if obj.get("type").and_then(Value::as_str) != Some("thinking") {
                return true;
            }
            obj.get("signature")
                .and_then(Value::as_str)
                .is_some_and(|sig| !sig.trim().is_empty())
        });
        !blocks.is_empty()
    });
}

// Only outbound history is repaired: these calls belong to previous turns, not a live stream.
fn pair_tool_history(messages: Vec<Value>, reorder_calls_last: bool) -> Vec<Value> {
    if !messages
        .iter()
        .filter_map(|message| message.get("content").and_then(Value::as_array))
        .flatten()
        .any(|block| matches!(block["type"].as_str(), Some("tool_use" | "tool_result")))
    {
        return messages;
    }
    fn missing_result(id: &str) -> Value {
        json!({"type": "tool_result", "tool_use_id": id, "content": "Tool execution was interrupted; no result is available.", "is_error": true})
    }
    let mut out = Vec::new();
    let mut pending = Vec::<String>::new();
    let mut nameless_ids = BTreeSet::<String>::new();
    for mut message in messages {
        let assistant = message.get("role").and_then(Value::as_str) == Some("assistant");
        let content = message["content"].take();
        let mut blocks = match content {
            Value::Array(blocks) => blocks,
            Value::String(text) => vec![json!({"type": "text", "text": text})],
            _ => Vec::new(),
        };
        if assistant {
            if !pending.is_empty() {
                out.push(json!({"role": "user", "content": pending.iter().map(|id| missing_result(id)).collect::<Vec<_>>()}));
            }
            let mut removed = false;
            blocks.retain(|block| {
                if block["type"] != "tool_use" {
                    return true;
                }
                let id = block["id"].as_str().unwrap_or_default();
                if block
                    .get("name")
                    .and_then(Value::as_str)
                    .is_none_or(|name| name.trim().is_empty())
                {
                    nameless_ids.insert(id.to_string());
                    removed = true;
                    false
                } else {
                    nameless_ids.remove(id);
                    true
                }
            });
            pending = blocks
                .iter()
                .filter(|block| block["type"] == "tool_use")
                .filter_map(|block| block["id"].as_str().map(str::to_string))
                .collect();
            if removed && blocks.is_empty() {
                continue;
            }
            if reorder_calls_last {
                blocks = claude_assistant_blocks_calls_last(blocks);
            }
            message["content"] = simplify_canonical_claude_content(blocks);
        } else {
            let mut answered = BTreeSet::new();
            let mut results = Vec::new();
            let mut rest = Vec::new();
            let mut removed = false;
            for block in blocks {
                if block["type"] != "tool_result" {
                    rest.push(block);
                    continue;
                }
                let id = block["tool_use_id"].as_str().unwrap_or_default();
                if nameless_ids.contains(id) && !pending.iter().any(|pending| pending == id) {
                    removed = true;
                    continue;
                }
                if pending.iter().any(|pending| pending == id) {
                    if answered.insert(id.to_string()) {
                        results.push(block);
                    }
                } else {
                    match block.get("content") {
                        Some(Value::Array(content)) => rest.extend(content.iter().cloned()),
                        Some(Value::String(text)) => rest.push(json!({"type": "text", "text": if block["is_error"] == true { format!("Tool failed: {text}") } else { text.clone() }})),
                        Some(content) => rest.push(json!({"type": "text", "text": content.to_string()})),
                        None => rest.push(json!({"type": "text", "text": "Tool result received."})),
                    }
                }
            }
            results.extend(
                pending
                    .iter()
                    .filter(|id| !answered.contains(*id))
                    .map(|id| missing_result(id)),
            );
            pending.clear();
            results.extend(rest);
            if removed && results.is_empty() {
                continue;
            }
            message["content"] = simplify_canonical_claude_content(results);
        }
        out.push(message);
    }
    if !pending.is_empty() {
        out.push(json!({"role": "user", "content": pending.iter().map(|id| missing_result(id)).collect::<Vec<_>>()}));
    }
    out
}

// Magpie blocksCallsLast: non-thinking text blocks emitted after a tool_use
// (for example from a Responses turn whose message item follows function_call)
// are moved before the tool_use blocks; empty text blocks are dropped.
fn claude_assistant_blocks_calls_last(blocks: Vec<Value>) -> Vec<Value> {
    let mut head = Vec::new();
    let mut calls = Vec::new();
    let mut called = false;
    let mut moved = false;
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("tool_use") => {
                called = true;
                calls.push(block);
            }
            _ if !called => {
                head.push(block);
            }
            Some("thinking" | "redacted_thinking") => {
                calls.push(block);
            }
            Some("text")
                if block
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| text.trim().is_empty()) =>
            {
                moved = true;
            }
            _ => {
                moved = true;
                head.push(block);
            }
        }
    }
    if !moved {
        head.extend(calls);
        return head;
    }
    head.extend(calls);
    head
}

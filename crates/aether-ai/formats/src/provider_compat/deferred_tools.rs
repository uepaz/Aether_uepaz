//! Refused Messages loading hints can be expressed using the tools the client
//! already supplied. This module does not implement or execute tool search.
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

static REFUSAL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
    r#"(?i)(?:(?:unsupported|unknown variant|unknown field|unrecognized|not supported|not allowed)[^\n{}.;]{0,96}\b(?:defer_loading|tool_reference|tool_addition|tool_removal|tool_definition|tool_search_tool_[a-z_0-9]+)\b|\b(?:defer_loading|tool_reference|tool_addition|tool_removal|tool_definition|tool_search_tool_[a-z_0-9]+)\b[^\n{}.;]{0,64}(?:is not supported|are not supported|not allowed|unsupported|extra inputs are not permitted)|supports text and image content only; got ['"\x60]tool_reference['"\x60])"#
).expect("constant deferred tool refusal")
});

pub fn deferred_tools_refused(error: &str) -> bool {
    if error.len() > 1024 * 1024 {
        return false;
    }
    // A type listed after "expected" is accepted, not the rejected variant.
    let rejected = error.split("expected").next().unwrap_or(error);
    REFUSAL.is_match(rejected)
}

fn server_search(tool: &Value) -> bool {
    tool.get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| {
            kind.starts_with("tool_search_tool_regex_")
                || kind.starts_with("tool_search_tool_bm25_")
        })
}

fn tool_name(tool: &Value) -> Option<&str> {
    tool.get("name")?
        .as_str()
        .filter(|name| !name.is_empty() && name.len() <= 1024)
}

fn load_definition(block: &Value, tools: &mut BTreeMap<String, Value>) -> Option<()> {
    let definition = block.get("definition")?;
    let name = tool_name(definition)?;
    if !definition.get("input_schema").is_some_and(Value::is_object) {
        return None;
    }
    tools
        .entry(name.to_owned())
        .or_insert_with(|| definition.clone());
    Some(())
}

/// Build atomically. Unresolved references, a missing definition, or a forced
/// removed search tool are not guessed away; the original refusal is retained.
pub fn inline_deferred_tools(body: &Value) -> Option<Value> {
    let original_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let original_messages = body.get("messages")?.as_array()?;
    let mut tools = BTreeMap::new();
    let mut order = Vec::new();
    let mut removed_names = BTreeSet::new();
    for tool in &original_tools {
        let name = tool_name(tool)?;
        if name == "DeferredToolPlaceholder" || server_search(tool) {
            removed_names.insert(name.to_owned());
        } else {
            if !tools.contains_key(name) {
                order.push(name.to_owned());
            }
            tools.insert(name.to_owned(), tool.clone());
        }
    }
    if body
        .get("tool_choice")
        .and_then(|choice| choice.get("name"))
        .and_then(Value::as_str)
        .is_some_and(|name| removed_names.contains(name))
    {
        return None;
    }
    for message in original_messages {
        for block in message
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            match block.get("type").and_then(Value::as_str) {
                Some("tool_addition") => {
                    let tool = block.get("tool")?;
                    if tool.get("type").and_then(Value::as_str) == Some("tool_definition") {
                        load_definition(tool, &mut tools)?;
                    }
                }
                Some("tool_definition") => load_definition(block, &mut tools)?,
                Some("tool_result" | "tool_search_tool_result") => {
                    let content = block.get("content").and_then(Value::as_array).or_else(|| {
                        block
                            .get("content")
                            .and_then(|content| content.get("tool_references"))
                            .and_then(Value::as_array)
                    });
                    for child in content.into_iter().flatten() {
                        if child.get("type").and_then(Value::as_str) == Some("tool_definition") {
                            load_definition(child, &mut tools)?;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut server_ids = BTreeSet::new();
    for message in original_messages {
        for block in message
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if block.get("type").and_then(Value::as_str) == Some("server_tool_use")
                && block
                    .get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|name| removed_names.contains(name))
            {
                server_ids.insert(block.get("id")?.as_str()?.to_owned());
            }
        }
    }
    let reference_text = |block: &Value| -> Option<Value> {
        let name = match block.get("type")?.as_str()? {
            "tool_definition" => tool_name(block.get("definition")?)?,
            "tool_reference" => block.get("tool_name")?.as_str()?,
            _ => return None,
        };
        if !tools.contains_key(name) {
            return None;
        }
        Some(json!({"type":"text","text":format!("Tool {name} is loaded and can be called now.")}))
    };
    let mut messages = Vec::new();
    for original in original_messages {
        let Some(content) = original.get("content").and_then(Value::as_array) else {
            messages.push(original.clone());
            continue;
        };
        let mut kept = Vec::new();
        for block in content {
            match block.get("type").and_then(Value::as_str) {
                Some("tool_addition") => {
                    let tool = block.get("tool")?;
                    // Verify the referred tool exists before omitting its load.
                    reference_text(tool)?;
                }
                Some("tool_removal") => {
                    // The current top-level declarations are authoritative. Do
                    // not resurrect an inline historical tool explicitly removed.
                    let name = block
                        .get("tool_name")
                        .or_else(|| block.get("name"))?
                        .as_str()?;
                    if !original_tools
                        .iter()
                        .any(|tool| tool_name(tool) == Some(name))
                        && tools.contains_key(name)
                    {
                        return None;
                    }
                }
                Some("tool_reference" | "tool_definition") => {
                    reference_text(block)?;
                }
                Some("server_tool_use")
                    if block
                        .get("id")
                        .and_then(Value::as_str)
                        .is_some_and(|id| server_ids.contains(id)) => {}
                Some("tool_search_tool_result") => {
                    let id = block.get("tool_use_id")?.as_str()?;
                    if !server_ids.contains(id) {
                        return None;
                    }
                }
                Some("tool_result") => {
                    let mut result = block.clone();
                    if let Some(content) = result.get_mut("content").and_then(Value::as_array_mut) {
                        for child in content {
                            if matches!(
                                child.get("type").and_then(Value::as_str),
                                Some("tool_reference" | "tool_definition")
                            ) {
                                *child = reference_text(child)?;
                            }
                        }
                    }
                    kept.push(result);
                }
                _ => kept.push(block.clone()),
            }
        }
        if !kept.is_empty() {
            let mut message = original.clone();
            message["content"] = Value::Array(kept);
            messages.push(message);
        }
    }
    if messages.is_empty() {
        return None;
    }
    let mut declared = Vec::new();
    for name in &order {
        if let Some(tool) = tools.remove(name) {
            declared.push(tool);
        }
    }
    declared.extend(tools.into_values());
    for tool in &mut declared {
        tool.as_object_mut()?.remove("defer_loading");
    }
    let mut result = body.clone();
    result["messages"] = messages.into();
    if declared.is_empty() {
        result.as_object_mut()?.remove("tools");
        if result.get("tool_choice").is_some() {
            return None;
        }
    } else {
        result["tools"] = declared.into();
    }
    super::prompt_cache::validate_converted_cache_layout(body, &result).ok()?;
    (result != *body).then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn loaded_declarations_and_results_stay_paired_without_search_execution() {
        let body = json!({"tools":[{"name":"ToolSearch","input_schema":{"type":"object"}},{"name":"read","input_schema":{"type":"object","properties":{"defer_loading":{"type":"boolean"}}},"defer_loading":true}],"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"c","name":"ToolSearch","input":{"query":"read"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":[{"type":"tool_reference","tool_name":"read"}]}]}]});
        let prepared = inline_deferred_tools(&body).unwrap();
        assert_eq!(prepared["messages"][1]["content"][0]["tool_use_id"], "c");
        assert_eq!(
            prepared["messages"][1]["content"][0]["content"][0]["type"],
            "text"
        );
        assert!(prepared["tools"][1].get("defer_loading").is_none());
        assert_eq!(
            prepared["tools"][1]["input_schema"],
            body["tools"][1]["input_schema"]
        );
    }
    #[test]
    fn missing_reference_and_forced_server_search_are_not_guessed() {
        let body = json!({"tools":[],"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":[{"type":"tool_reference","tool_name":"missing"}]}]}]});
        assert!(inline_deferred_tools(&body).is_none());
        assert!(deferred_tools_refused(
            "unknown variant `tool_definition`, expected `tool_reference`"
        ));
        assert!(!deferred_tools_refused(
            "invalid input value in tool_reference"
        ));
    }
}

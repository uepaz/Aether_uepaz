//! Claude cache policy for runtime OpenAI-to-Messages conversion.
//!
//! Cache keys are not cache breakpoints. Defaults are selected from the source
//! protocol and the actual destination model, without forwarding a routing key.
use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::protocol::canonical::{
    canonical_extension_object_mut, CanonicalContentBlock, CanonicalRequest,
    OPENAI_RESPONSES_EXTENSION_NAMESPACE, OPENAI_RESPONSES_LEGACY_EXTENSION_NAMESPACE,
};

/// Private preparation context, never sent to the provider or public metadata.
pub const AUTOMATIC_CACHE_CONTEXT_KEY: &str = "claude_automatic_cache";

/// Operator edits can replace a cache mark with the very same value. Keep
/// ownership from the applied rules/patches instead of guessing from JSON.
pub fn cache_policy_is_managed(context: &serde_json::Map<String, Value>) -> bool {
    if ["cache_control", "system", "tools", "messages"]
        .iter()
        .any(|path| super::proxy::rules::body_rules_handle_subtree(context.get("body_rules"), path))
    {
        return true;
    }
    let summaries = [
        context.get("routing_provider_request_patch_summary"),
        context
            .get("routing_trace")
            .and_then(|trace| trace.get("provider_request_patch_summary")),
    ];
    summaries.into_iter().flatten().any(|summary| {
        let owns_body = summary
            .get("body_paths")
            .and_then(Value::as_array)
            .is_some_and(|paths| {
                paths.iter().any(|path| {
                    let Some(path) = path.as_str() else {
                        return true;
                    };
                    path.is_empty()
                        || matches!(
                            path.strip_prefix('/')
                                .and_then(|path| path.split('/').next()),
                            Some("cache_control" | "system" | "tools" | "messages")
                        )
                })
            });
        let owns_headers = summary
            .get("header_names")
            .and_then(Value::as_array)
            .is_some_and(|names| {
                names.iter().filter_map(Value::as_str).any(|name| {
                    matches!(
                        name.trim().to_ascii_lowercase().as_str(),
                        "content-length"
                            | "content-encoding"
                            | "content-type"
                            | "transfer-encoding"
                    )
                })
            });
        owns_body || owns_headers
    })
}

/// Apply at most two default breakpoints to an already emitted Claude request.
/// Callers must exclude native requests, pure conversions and strict policy.
pub fn apply_claude_cache_controls(
    source_format: &str,
    source: &Value,
    emitted: &mut Value,
) -> Vec<String> {
    let Some(mark) = automatic_cache_mark(source_format, source, emitted) else {
        return Vec::new();
    };
    if source_has_explicit_cache_policy(source) || !cache_control_paths(emitted).is_empty() {
        return Vec::new();
    }
    normalize_cacheable_strings(emitted);
    let paths = default_cache_control_paths(emitted);
    for path in &paths {
        if let Some(block) = cache_parent_mut(emitted, path) {
            block.insert("cache_control".into(), mark.clone());
        }
    }
    paths
}

/// Reconstruct content-free provenance from the actual final wire body.
/// Existing user declarations and any extra or changed mark invalidate proof.
pub fn automatic_cache_control_paths(
    source_format: &str,
    source: &Value,
    emitted: &Value,
) -> Vec<String> {
    let Some(mark) = automatic_cache_mark(source_format, source, emitted) else {
        return Vec::new();
    };
    if source_has_explicit_cache_policy(source) {
        return Vec::new();
    }
    // The visible source does not include stored history. A historical user
    // declaration must never be mistaken for a new automatic breakpoint.
    if source
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|id| !id.trim().is_empty())
    {
        return Vec::new();
    }
    let actual = cache_control_paths(emitted);
    let expected = default_cache_control_paths(emitted);
    if actual.is_empty()
        || actual.len() > 2
        || !same_paths(&actual, &expected)
        || actual
            .iter()
            .any(|path| emitted.pointer(path) != Some(&mark))
    {
        return Vec::new();
    }
    expected
}

/// A refusal may shorten only automatic one-hour breakpoints proven by the
/// preparation context. User TTLs and bodies with stale provenance are intact.
pub fn downgrade_automatic_cache_ttl(body: &Value, context: Option<&Value>) -> Option<Value> {
    let context = context?.as_object()?;
    if cache_policy_is_managed(context) {
        return None;
    }
    let paths = context
        .get(AUTOMATIC_CACHE_CONTEXT_KEY)?
        .get("paths")?
        .as_array()?;
    if paths.is_empty() || paths.len() > 2 {
        return None;
    }
    let paths = paths
        .iter()
        .map(|path| path.as_str().map(str::to_owned))
        .collect::<Option<Vec<_>>>()?;
    let actual = cache_control_paths(body);
    if !same_paths(&paths, &actual)
        || !same_paths(&paths, &default_cache_control_paths(body))
        || paths
            .iter()
            .any(|path| body.pointer(path) != Some(&json!({"type": "ephemeral", "ttl": "1h"})))
    {
        return None;
    }
    let mut downgraded = body.clone();
    for path in paths {
        downgraded
            .pointer_mut(&path)?
            .as_object_mut()?
            .remove("ttl");
    }
    Some(downgraded)
}

/// Copy only explicit cache declarations already retained in the canonical
/// objects. The post-emit check below rejects declarations whose source position
/// was collapsed or cannot be represented safely by a Claude content block.
pub(crate) fn preserve_explicit_cache_controls(source: &Value, request: &mut CanonicalRequest) {
    promote_cache_extension(&mut request.extensions);
    for instruction in &mut request.instructions {
        promote_cache_extension(&mut instruction.extensions);
    }
    for tool in &mut request.tools {
        promote_cache_extension(&mut tool.extensions);
    }
    // Chat's parser retains the outer declaration but not unknown fields inside
    // `function`. Restore that common nested declaration only by unique identity.
    for function in source
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|tool| tool.get("function"))
    {
        let (Some(name), Some(mark)) = (
            function.get("name").and_then(Value::as_str),
            function.get("cache_control"),
        ) else {
            continue;
        };
        if request
            .tools
            .iter()
            .filter(|tool| tool.name == name)
            .count()
            == 1
        {
            if let Some(tool) = request.tools.iter_mut().find(|tool| tool.name == name) {
                canonical_extension_object_mut(&mut tool.extensions, "claude")
                    .entry("cache_control")
                    .or_insert_with(|| mark.clone());
            }
        }
    }
    for message in &mut request.messages {
        for block in &mut message.content {
            if let Some(extensions) = cacheable_block_extensions_mut(block) {
                promote_cache_extension(extensions);
            }
        }
        if let Some(mark) = openai_cache_extension(&message.extensions) {
            if let Some(extensions) = message
                .content
                .iter_mut()
                .rev()
                .find_map(cacheable_block_extensions_mut)
            {
                canonical_extension_object_mut(extensions, "claude")
                    .entry("cache_control")
                    .or_insert(mark);
            }
        }
    }
}

pub(crate) fn explicit_cache_controls_preserved(source: &Value, emitted: &Value) -> bool {
    let mut remaining = cache_control_paths(emitted)
        .iter()
        .filter_map(|path| emitted.pointer(path).cloned())
        .collect::<Vec<_>>();
    for path in cache_control_paths(source) {
        let Some(mark) = source.pointer(&path) else {
            return false;
        };
        let Some(index) = remaining.iter().position(|value| value == mark) else {
            return false;
        };
        remaining.remove(index);
    }
    true
}

/// Do not move or delete a caller's cache boundaries to make a conversion fit.
/// Reject only a newly invalid layout; already-invalid client policy remains an
/// upstream validation error, just as it is for a native request.
pub(crate) fn validate_converted_cache_layout(
    source: &Value,
    emitted: &Value,
) -> Result<(), &'static str> {
    fn ordered_marks(body: &Value) -> Vec<&Value> {
        let mut paths = cache_control_paths(body)
            .into_iter()
            .enumerate()
            .collect::<Vec<_>>();
        paths.sort_by_key(|(position, path)| {
            let mut segments = path.split('/').skip(1);
            let field = segments.next().unwrap_or_default();
            match field {
                "tools" => (0, 0, *position),
                "system" | "instructions" => (1, 0, *position),
                "messages" | "input" => {
                    let index = segments
                        .next()
                        .and_then(|index| index.parse::<usize>().ok())
                        .unwrap_or(usize::MAX);
                    let outer = segments.next() == Some("cache_control");
                    (2, index, if outer { usize::MAX } else { *position })
                }
                // Root automatic policy is applied at the end of the prompt.
                _ => (3, 0, *position),
            }
        });
        paths
            .iter()
            .filter_map(|(_, path)| body.pointer(path))
            .collect()
    }
    fn ordered_ttls(marks: &[&Value]) -> Option<bool> {
        let mut seen_five_minutes = false;
        for mark in marks {
            if mark.get("type").and_then(Value::as_str) != Some("ephemeral") {
                return None;
            }
            match mark.get("ttl").and_then(Value::as_str) {
                None | Some("5m") => seen_five_minutes = true,
                Some("1h") if seen_five_minutes => return Some(false),
                Some("1h") => {}
                _ => return None,
            }
        }
        Some(true)
    }
    let before = ordered_marks(source);
    let after = ordered_marks(emitted);
    if before.len() <= 4 && after.len() > 4 {
        return Err("conversion would create more than four Claude cache breakpoints");
    }
    if ordered_ttls(&before) == Some(true) && ordered_ttls(&after) == Some(false) {
        return Err("conversion would place a one-hour Claude cache breakpoint after a five-minute breakpoint");
    }
    Ok(())
}

fn openai_cache_extension(extensions: &BTreeMap<String, Value>) -> Option<Value> {
    [
        "openai",
        OPENAI_RESPONSES_EXTENSION_NAMESPACE,
        OPENAI_RESPONSES_LEGACY_EXTENSION_NAMESPACE,
    ]
    .into_iter()
    .find_map(|namespace| extensions.get(namespace)?.get("cache_control").cloned())
}

fn promote_cache_extension(extensions: &mut BTreeMap<String, Value>) {
    if let Some(mark) = openai_cache_extension(extensions) {
        canonical_extension_object_mut(extensions, "claude")
            .entry("cache_control")
            .or_insert(mark);
    }
}

fn cacheable_block_extensions_mut(
    block: &mut CanonicalContentBlock,
) -> Option<&mut BTreeMap<String, Value>> {
    match block {
        CanonicalContentBlock::Text { extensions, .. }
        | CanonicalContentBlock::Image { extensions, .. }
        | CanonicalContentBlock::File { extensions, .. }
        | CanonicalContentBlock::ToolUse { extensions, .. }
        | CanonicalContentBlock::ToolResult { extensions, .. } => Some(extensions),
        _ => None,
    }
}

fn automatic_cache_mark(source_format: &str, source: &Value, emitted: &Value) -> Option<Value> {
    let mut format = crate::normalize_api_format_alias(source_format);
    if format == "openai:chat" {
        if source.get("messages").is_none() && source.get("input").is_some() {
            format = "openai:responses".into();
        } else if crate::formats::shared::standard_normalize::is_claude_messages_shaped_body_on_openai_chat_endpoint(source) {
            return None;
        }
    }
    let one_hour = match format.as_str() {
        "openai:chat" => false,
        "openai:responses" | "openai:responses:compact" => {
            source.get("prompt_cache_retention").and_then(Value::as_str) != Some("in_memory")
                && emitted
                    .get("model")
                    .and_then(Value::as_str)
                    .is_some_and(is_claude_model)
        }
        _ => return None,
    };
    Some(if one_hour {
        json!({"type": "ephemeral", "ttl": "1h"})
    } else {
        json!({"type": "ephemeral"})
    })
}

pub(crate) fn is_claude_model(model: &str) -> bool {
    let normalized = model.trim().to_ascii_lowercase();
    normalized.match_indices("claude-").any(|(index, _)| {
        index == 0 || matches!(normalized.as_bytes()[index - 1], b'/' | b'.' | b':' | b'-')
    })
}

fn source_has_explicit_cache_policy(source: &Value) -> bool {
    source
        .pointer("/prompt_cache_options/mode")
        .and_then(Value::as_str)
        == Some("explicit")
        || !wire_field_paths(source, "cache_control").is_empty()
        || !wire_field_paths(source, "prompt_cache_breakpoint").is_empty()
}

fn normalize_cacheable_strings(body: &mut Value) {
    if let Some(system) = body.get_mut("system") {
        normalize_text_content(system);
    }
    if let Some(content) = body
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .and_then(|messages| messages.last_mut())
        .and_then(|message| message.get_mut("content"))
    {
        normalize_text_content(content);
    }
}

fn normalize_text_content(content: &mut Value) {
    if let Some(text) = content.as_str().filter(|text| !text.trim().is_empty()) {
        *content = json!([{"type": "text", "text": text}]);
    }
}

fn default_cache_control_paths(body: &Value) -> Vec<String> {
    let mut paths = Vec::with_capacity(2);
    if let Some(index) = body
        .get("system")
        .and_then(Value::as_array)
        .and_then(|blocks| {
            blocks.iter().rposition(|block| {
                block.get("type").and_then(Value::as_str) == Some("text")
                    && block
                        .get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|text| !text.trim().is_empty())
            })
        })
    {
        paths.push(format!("/system/{index}/cache_control"));
    } else if let Some(index) = body
        .get("tools")
        .and_then(Value::as_array)
        .and_then(|tools| {
            tools
                .iter()
                .rposition(|tool| tool.get("input_schema").is_some_and(Value::is_object))
        })
    {
        paths.push(format!("/tools/{index}/cache_control"));
    }
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        if let Some((message_index, message)) = messages.iter().enumerate().next_back() {
            if let Some(block_index) = message
                .get("content")
                .and_then(Value::as_array)
                .and_then(|blocks| blocks.iter().rposition(is_cacheable_claude_block))
            {
                paths.push(format!(
                    "/messages/{message_index}/content/{block_index}/cache_control"
                ));
            }
        }
    }
    paths
}

fn is_cacheable_claude_block(block: &Value) -> bool {
    match block.get("type").and_then(Value::as_str) {
        Some("text") => block
            .get("text")
            .and_then(Value::as_str)
            .is_some_and(|text| !text.trim().is_empty()),
        Some("image" | "document" | "tool_use" | "tool_result") => true,
        _ => false,
    }
}

fn cache_parent_mut<'a>(
    body: &'a mut Value,
    path: &str,
) -> Option<&'a mut serde_json::Map<String, Value>> {
    body.pointer_mut(path.strip_suffix("/cache_control")?)?
        .as_object_mut()
}

fn same_paths(left: &[String], right: &[String]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .enumerate()
            .all(|(index, path)| !left[..index].contains(path) && right.contains(path))
}

fn cache_control_paths(body: &Value) -> Vec<String> {
    wire_field_paths(body, "cache_control")
}

/// Visit protocol objects only. In particular tool schemas, arguments, outputs,
/// examples and metadata may contain identically named application properties.
fn wire_field_paths(body: &Value, field: &str) -> Vec<String> {
    fn mark(value: &Value, path: &str, field: &str, out: &mut Vec<String>) {
        if value
            .as_object()
            .is_some_and(|object| object.contains_key(field))
        {
            out.push(format!("{path}/{field}"));
        }
    }
    fn content(value: &Value, path: &str, field: &str, out: &mut Vec<String>) {
        if let Some(blocks) = value.as_array() {
            for (index, block) in blocks.iter().enumerate() {
                let block_path = format!("{path}/{index}");
                mark(block, &block_path, field, out);
                if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                    if let Some(nested) = block.get("content") {
                        content(nested, &format!("{block_path}/content"), field, out);
                    }
                }
            }
        }
    }
    fn tools(value: &Value, path: &str, field: &str, out: &mut Vec<String>) {
        if let Some(items) = value.as_array() {
            for (index, tool) in items.iter().enumerate() {
                let tool_path = format!("{path}/{index}");
                mark(tool, &tool_path, field, out);
                if let Some(function) = tool.get("function") {
                    mark(function, &format!("{tool_path}/function"), field, out);
                }
                if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                    if let Some(children) = tool.get("tools") {
                        tools(children, &format!("{tool_path}/tools"), field, out);
                    }
                }
            }
        }
    }
    let mut out = Vec::new();
    mark(body, "", field, &mut out);
    for key in ["system", "instructions"] {
        if let Some(value) = body.get(key) {
            content(value, &format!("/{key}"), field, &mut out);
        }
    }
    if let Some(value) = body.get("tools") {
        tools(value, "/tools", field, &mut out);
    }
    for key in ["messages", "input"] {
        if let Some(messages) = body.get(key).and_then(Value::as_array) {
            for (index, message) in messages.iter().enumerate() {
                let path = format!("/{key}/{index}");
                mark(message, &path, field, &mut out);
                if let Some(value) = message.get("content") {
                    content(value, &format!("{path}/content"), field, &mut out);
                }
                if let Some(value) = message.get("tools") {
                    tools(value, &format!("{path}/tools"), field, &mut out);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod converted_layout_tests {
    use super::*;
    #[test]
    fn newly_reordered_cache_ttls_are_rejected_without_changing_marks() {
        let source = json!({"messages":[{"role":"system","content":[{"type":"text","text":"system","cache_control":{"type":"ephemeral","ttl":"1h"}}]},{"role":"user","content":[{"type":"text","text":"question","cache_control":{"type":"ephemeral"}}]}]});
        let invalid = json!({"system":[{"type":"text","text":"system","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":[{"type":"text","text":"question","cache_control":{"type":"ephemeral","ttl":"1h"}}]}]});
        assert!(validate_converted_cache_layout(&source, &invalid).is_err());
        assert!(validate_converted_cache_layout(&invalid, &invalid).is_ok());
    }
    #[test]
    fn conversion_duplication_is_blocked_but_client_overflow_is_unchanged() {
        let mark = json!({"type":"text","text":"part","cache_control":{"type":"ephemeral"}});
        let source = json!({"messages":[{"role":"user","content":[mark.clone(),mark.clone(),mark.clone(),mark.clone()]}]});
        let mut output = source.clone();
        output["messages"][0]["content"]
            .as_array_mut()
            .unwrap()
            .push(mark);
        assert!(validate_converted_cache_layout(&source, &output).is_err());
        assert!(validate_converted_cache_layout(&output, &output).is_ok());
    }
}

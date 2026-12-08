use std::borrow::Cow;

use aether_ai_formats::formats::conversion::request::{
    convert_openai_chat_request_to_claude_request, convert_openai_chat_request_to_gemini_request,
    convert_openai_chat_request_to_openai_responses_request,
    normalize_claude_request_to_openai_chat_request,
    normalize_gemini_request_to_openai_chat_request,
    normalize_openai_responses_request_to_openai_chat_request,
};
use aether_ai_formats::formats::registry::{convert_request, FormatContext};
use aether_ai_formats::provider_compat::proxy::rules::apply_local_body_rules_with_request_headers;
use serde_json::Value;

use crate::formats::shared::model_directives::apply_model_directive_overrides_from_request;

use crate::formats::openai::responses::codex::{
    apply_codex_openai_responses_chat_body_edits, apply_codex_openai_responses_special_body_edits,
    apply_openai_responses_compact_special_body_edits,
};
use crate::formats::openai::responses::xai::apply_xai_upstream_payload_edits_with_client;
use crate::formats::shared::standard_normalize::{
    build_local_openai_chat_request_body_with_model_directives,
    is_claude_messages_shaped_body_on_openai_chat_endpoint,
};

/// Tool schema preservation is a format-conversion policy, shared by the
/// standard matrix and provider-aware Chat/Responses entry points.
pub(super) fn preserves_gemini_tool_schemas(
    provider_type: &str,
    provider_api_format: &str,
) -> bool {
    provider_type.trim().eq_ignore_ascii_case("antigravity")
        && aether_ai_formats::normalize_api_format_alias(provider_api_format)
            == "gemini:generate_content"
}

#[allow(clippy::too_many_arguments)]
pub fn build_standard_request_body(
    body_json: &Value,
    client_api_format: &str,
    mapped_model: &str,
    provider_type: &str,
    provider_api_format: &str,
    request_path: &str,
    upstream_is_stream: bool,
    body_rules: Option<&Value>,
    user_api_key_id: Option<&str>,
) -> Option<Value> {
    build_standard_request_body_with_model_directives(
        body_json,
        client_api_format,
        mapped_model,
        provider_type,
        provider_api_format,
        request_path,
        upstream_is_stream,
        body_rules,
        user_api_key_id,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_standard_request_body_with_model_directives(
    body_json: &Value,
    client_api_format: &str,
    mapped_model: &str,
    provider_type: &str,
    provider_api_format: &str,
    request_path: &str,
    upstream_is_stream: bool,
    body_rules: Option<&Value>,
    user_api_key_id: Option<&str>,
    enable_model_directives: bool,
) -> Option<Value> {
    build_standard_request_body_with_model_directives_and_request_headers(
        body_json,
        client_api_format,
        mapped_model,
        provider_type,
        provider_api_format,
        request_path,
        upstream_is_stream,
        body_rules,
        user_api_key_id,
        None,
        enable_model_directives,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_standard_request_body_with_model_directives_and_request_headers(
    body_json: &Value,
    client_api_format: &str,
    mapped_model: &str,
    provider_type: &str,
    provider_api_format: &str,
    request_path: &str,
    upstream_is_stream: bool,
    body_rules: Option<&Value>,
    user_api_key_id: Option<&str>,
    request_headers: Option<&http::HeaderMap>,
    enable_model_directives: bool,
) -> Option<Value> {
    build_standard_request_body_with_model_directives_and_request_headers_and_reasoning_replay_policy(
        body_json,
        client_api_format,
        mapped_model,
        provider_type,
        provider_api_format,
        request_path,
        upstream_is_stream,
        body_rules,
        user_api_key_id,
        request_headers,
        enable_model_directives,
        crate::formats::openai::responses::OpenAiResponsesReasoningReplayPolicy::OpenAiItemIds,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_standard_request_body_with_model_directives_and_request_headers_and_reasoning_replay_policy(
    body_json: &Value,
    client_api_format: &str,
    mapped_model: &str,
    provider_type: &str,
    provider_api_format: &str,
    request_path: &str,
    upstream_is_stream: bool,
    body_rules: Option<&Value>,
    user_api_key_id: Option<&str>,
    request_headers: Option<&http::HeaderMap>,
    enable_model_directives: bool,
    reasoning_replay_policy: crate::formats::openai::responses::OpenAiResponsesReasoningReplayPolicy,
    strict_format_conversion: bool,
) -> Option<Value> {
    let reasoning_replay_policy = if provider_type.trim().eq_ignore_ascii_case("xai") {
        crate::formats::openai::responses::OpenAiResponsesReasoningReplayPolicy::XaiEncrypted
    } else {
        reasoning_replay_policy
    };
    let mut format_context = FormatContext::default()
        .with_strict_format_conversion(strict_format_conversion)
        .with_mapped_model(mapped_model)
        .with_request_path(request_path)
        .with_upstream_stream(upstream_is_stream);
    if let Some(history_scope) = user_api_key_id {
        format_context = format_context.with_history_scope(history_scope);
    }
    let mut provider_request_body = convert_standard_request_body(
        body_json,
        client_api_format,
        provider_type,
        provider_api_format,
        &format_context,
        reasoning_replay_policy,
    )?;
    apply_restricted_gemini_tool_schema_policy(
        &mut provider_request_body,
        provider_type,
        provider_api_format,
        mapped_model,
        strict_format_conversion,
        body_rules,
    )?;
    if enable_model_directives {
        apply_model_directive_overrides_from_request(
            &mut provider_request_body,
            provider_api_format,
            mapped_model,
            body_json,
            Some(request_path),
        );
    }

    if !apply_local_body_rules_with_request_headers(
        &mut provider_request_body,
        body_rules,
        Some(body_json),
        request_headers,
    ) {
        return None;
    }
    let client_is_openai_responses_family = matches!(
        aether_ai_formats::normalize_api_format_alias(client_api_format).as_str(),
        "openai:responses" | "openai:responses:compact"
    );
    if client_is_openai_responses_family {
        apply_codex_openai_responses_special_body_edits(
            &mut provider_request_body,
            provider_type,
            provider_api_format,
            body_rules,
            user_api_key_id,
        );
    } else {
        apply_codex_openai_responses_chat_body_edits(
            &mut provider_request_body,
            provider_type,
            provider_api_format,
            body_rules,
            user_api_key_id,
        );
    }
    apply_openai_responses_compact_special_body_edits(
        &mut provider_request_body,
        provider_api_format,
    );
    apply_xai_upstream_payload_edits_with_client(
        &mut provider_request_body,
        provider_type,
        provider_api_format,
        Some(client_api_format),
        Some(body_json),
    );
    crate::formats::openai::responses::strip_incompatible_openai_responses_reasoning_items_with_policy(
        &mut provider_request_body,
        provider_api_format,
        reasoning_replay_policy,
    );
    strip_openai_responses_input_content_cache_control(
        &mut provider_request_body,
        provider_api_format,
    );
    finalize_outbound_cross_format_request_body(
        &mut provider_request_body,
        client_api_format,
        provider_api_format,
        strict_format_conversion,
    );
    let require_body_stream_field = body_json
        .as_object()
        .is_some_and(|object| object.contains_key("stream"))
        || provider_request_body
            .as_object()
            .is_some_and(|object| object.contains_key("stream"));
    crate::formats::shared::request::enforce_request_body_stream_field(
        &mut provider_request_body,
        provider_api_format,
        upstream_is_stream,
        require_body_stream_field,
    );
    Some(provider_request_body)
}

/// Shared conversion phase. Callers retain ownership of body rules and provider
/// finalization, so the specialized planners do not execute those edits twice.
pub(super) fn convert_standard_request_body(
    body_json: &Value,
    client_api_format: &str,
    provider_type: &str,
    provider_api_format: &str,
    context: &FormatContext,
    reasoning_replay_policy: crate::OpenAiResponsesReasoningReplayPolicy,
) -> Option<Value> {
    let source = compatible_source_format_for_standard_request(
        body_json,
        client_api_format,
        provider_api_format,
    );
    let mut context = context.clone();
    context.preserve_gemini_tool_schemas =
        preserves_gemini_tool_schemas(provider_type, provider_api_format);
    let alternate_native_responses = source.as_ref() != client_api_format
        && aether_ai_formats::normalize_api_format_alias(source.as_ref()) == "openai:responses"
        && aether_ai_formats::normalize_api_format_alias(provider_api_format) == "openai:responses";
    if alternate_native_responses
        || is_wire_preserving_responses_hop(
            source.as_ref(),
            provider_api_format,
            reasoning_replay_policy,
        )
    {
        let mut object = body_json.as_object()?.clone();
        if let Some(model) = context.mapped_model.as_ref() {
            object.insert("model".to_string(), Value::String(model.clone()));
        }
        return Some(Value::Object(object));
    }
    convert_request(source.as_ref(), provider_api_format, body_json, &context).ok()
}

pub(super) fn finalize_outbound_cross_format_request_body(
    provider_request_body: &mut Value,
    client_api_format: &str,
    provider_api_format: &str,
    strict_format_conversion: bool,
) {
    let normalized_provider = aether_ai_formats::normalize_api_format_alias(provider_api_format);
    if normalized_provider == "claude:messages" {
        if let Some(obj) = provider_request_body.as_object_mut() {
            let has_tools = obj
                .get("tools")
                .and_then(Value::as_array)
                .is_some_and(|tools| !tools.is_empty());
            if !has_tools {
                obj.remove("tool_choice");
            }
        }
    }
    if !strict_format_conversion
        && aether_ai_formats::normalize_api_format_alias(client_api_format) != normalized_provider
    {
        if normalized_provider == "openai:chat" {
            pair_outbound_chat_tool_messages(provider_request_body);
        } else if matches!(
            normalized_provider.as_str(),
            "openai:responses" | "openai:responses:compact"
        ) {
            pair_outbound_responses_tool_items(provider_request_body);
        }
    }
}

pub(super) fn apply_restricted_gemini_tool_schema_policy(
    body: &mut Value,
    provider_type: &str,
    provider_api_format: &str,
    mapped_model: &str,
    strict_format_conversion: bool,
    body_rules: Option<&Value>,
) -> Option<()> {
    if preserves_gemini_tool_schemas(provider_type, provider_api_format)
        && mapped_model
            .rsplit('/')
            .next()
            .unwrap_or(mapped_model)
            .starts_with("gemini-")
        && !crate::provider_compat::proxy::rules::body_rules_handle_subtree(body_rules, "tools")
    {
        let mut lowered = body.clone();
        if crate::provider_compat::gemini_free_objects::lower_free_objects_in_restricted_gemini_tools(&mut lowered) {
            if strict_format_conversion { return None; }
            *body = lowered;
        }
    }
    Some(())
}

fn is_wire_preserving_responses_hop(
    source_api_format: &str,
    provider_api_format: &str,
    reasoning_replay_policy: crate::formats::openai::responses::OpenAiResponsesReasoningReplayPolicy,
) -> bool {
    if !matches!(
        reasoning_replay_policy,
        crate::formats::openai::responses::OpenAiResponsesReasoningReplayPolicy::DeepSeekOpaque
            | crate::formats::openai::responses::OpenAiResponsesReasoningReplayPolicy::XaiEncrypted
    ) {
        return false;
    }
    let source_api_format = aether_ai_formats::normalize_api_format_alias(source_api_format);
    let provider_api_format = aether_ai_formats::normalize_api_format_alias(provider_api_format);
    source_api_format == "openai:responses" && source_api_format == provider_api_format
}

fn compatible_source_format_for_standard_request<'a>(
    body_json: &Value,
    client_api_format: &'a str,
    provider_api_format: &str,
) -> Cow<'a, str> {
    if aether_ai_formats::normalize_api_format_alias(client_api_format) == "openai:chat"
        && body_json
            .as_object()
            .is_some_and(|body| !body.contains_key("messages") && body.contains_key("input"))
    {
        return Cow::Borrowed("openai:responses");
    }
    if matches!(
        aether_ai_formats::normalize_api_format_alias(client_api_format).as_str(),
        "openai:chat"
    ) && matches!(
        aether_ai_formats::normalize_api_format_alias(provider_api_format).as_str(),
        "claude:messages"
    ) && is_claude_messages_shaped_body_on_openai_chat_endpoint(body_json)
    {
        return Cow::Borrowed("claude:messages");
    }
    Cow::Borrowed(client_api_format)
}

pub fn build_standard_request_body_from_canonical(
    canonical_request: &Value,
    mapped_model: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
) -> Option<Value> {
    build_standard_request_body_from_canonical_with_model_directives(
        canonical_request,
        mapped_model,
        provider_api_format,
        upstream_is_stream,
        false,
    )
}

pub fn build_standard_request_body_from_canonical_with_model_directives(
    canonical_request: &Value,
    mapped_model: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
) -> Option<Value> {
    let mut provider_request_body =
        match aether_ai_formats::normalize_api_format_alias(provider_api_format).as_str() {
            "openai:chat" => build_local_openai_chat_request_body_with_model_directives(
                canonical_request,
                mapped_model,
                upstream_is_stream,
                enable_model_directives,
            ),
            "openai:responses" => convert_openai_chat_request_to_openai_responses_request(
                canonical_request,
                mapped_model,
                upstream_is_stream,
                false,
            ),
            "openai:responses:compact" => convert_openai_chat_request_to_openai_responses_request(
                canonical_request,
                mapped_model,
                false,
                true,
            ),
            "claude:messages" => convert_openai_chat_request_to_claude_request(
                canonical_request,
                mapped_model,
                upstream_is_stream,
            ),
            "gemini:generate_content" => convert_openai_chat_request_to_gemini_request(
                canonical_request,
                mapped_model,
                upstream_is_stream,
            ),
            _ => None,
        }?;
    if enable_model_directives {
        apply_model_directive_overrides_from_request(
            &mut provider_request_body,
            provider_api_format,
            mapped_model,
            canonical_request,
            None,
        );
    }
    strip_openai_responses_input_content_cache_control(
        &mut provider_request_body,
        provider_api_format,
    );
    if provider_api_format == "claude:messages" {
        if let Some(obj) = provider_request_body.as_object_mut() {
            let has_tools = obj
                .get("tools")
                .and_then(Value::as_array)
                .is_some_and(|tools| !tools.is_empty());
            if !has_tools {
                obj.remove("tool_choice");
            }
        }
    }
    Some(provider_request_body)
}

pub(super) fn strip_openai_responses_input_content_cache_control(
    provider_request_body: &mut Value,
    provider_api_format: &str,
) {
    if !matches!(
        aether_ai_formats::normalize_api_format_alias(provider_api_format).as_str(),
        "openai:responses" | "openai:responses:compact"
    ) {
        return;
    }
    let Some(input) = provider_request_body.get_mut("input") else {
        return;
    };
    strip_responses_input_items_content_cache_control(input);
}

fn strip_responses_input_items_content_cache_control(value: &mut Value) {
    match value {
        Value::Array(items) => {
            for item in items {
                strip_responses_input_items_content_cache_control(item);
            }
        }
        Value::Object(item) => {
            if let Some(content) = item.get_mut("content") {
                strip_responses_content_cache_control(content);
            }
        }
        _ => {}
    }
}

fn strip_responses_content_cache_control(content: &mut Value) {
    match content {
        Value::Array(parts) => {
            for part in parts {
                if let Some(part) = part.as_object_mut() {
                    part.remove("cache_control");
                }
            }
        }
        Value::Object(part) => {
            part.remove("cache_control");
        }
        _ => {}
    }
}

pub fn normalize_standard_request_to_openai_chat_request(
    body_json: &Value,
    client_api_format: &str,
    request_path: &str,
) -> Option<Value> {
    normalize_standard_request_to_openai_chat_request_cow(
        body_json,
        client_api_format,
        request_path,
    )
    .map(Cow::into_owned)
}

fn normalize_standard_request_to_openai_chat_request_cow<'a>(
    body_json: &'a Value,
    client_api_format: &str,
    request_path: &str,
) -> Option<Cow<'a, Value>> {
    match aether_ai_formats::normalize_api_format_alias(client_api_format).as_str() {
        "openai:chat" => Some(Cow::Borrowed(body_json)),
        "openai:responses" | "openai:responses:compact" => {
            normalize_openai_responses_request_to_openai_chat_request(body_json).map(Cow::Owned)
        }
        "claude:messages" => {
            normalize_claude_request_to_openai_chat_request(body_json).map(Cow::Owned)
        }
        "gemini:generate_content" => {
            normalize_gemini_request_to_openai_chat_request(body_json, request_path).map(Cow::Owned)
        }
        _ => None,
    }
}

/// Magpie `pairToolMessages` parity for outbound cross-format OpenAI Chat requests:
/// - Ensures every `assistant.tool_calls` ID is immediately followed by its matching
///   `role: "tool"` message (in call order), injecting a synthetic interruption message
///   for any unanswered call.
/// - Drops duplicate `role: "tool"` answers for the same `tool_call_id`.
/// - Moves intervening `system`/`developer` messages after the tool responses.
/// - Converts orphan `role: "tool"` messages into `role: "user"` text messages.
fn pair_outbound_chat_tool_messages(body: &mut Value) {
    let Some(messages_val) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    let has_any_tool = messages_val.iter().any(|msg| {
        msg.get("role").and_then(Value::as_str) == Some("tool")
            || msg
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| !calls.is_empty())
    });
    if !has_any_tool {
        return;
    }

    let orig = std::mem::take(messages_val);
    let mut out: Vec<Value> = Vec::with_capacity(orig.len());
    let mut pending: Vec<String> = Vec::new();
    let mut order: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut answered: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut tools: Vec<Value> = Vec::new();
    let mut held: Vec<Value> = Vec::new();

    let flush_pending = |out: &mut Vec<Value>,
                         pending: &mut Vec<String>,
                         order: &mut std::collections::BTreeMap<String, usize>,
                         answered: &mut std::collections::BTreeSet<String>,
                         tools: &mut Vec<Value>,
                         held: &mut Vec<Value>| {
        if !tools.is_empty() {
            tools.sort_by_key(|msg| {
                msg.get("tool_call_id")
                    .and_then(Value::as_str)
                    .and_then(|id| order.get(id).copied())
                    .unwrap_or(usize::MAX)
            });
            out.append(tools);
        }
        for id in pending.drain(..) {
            if !answered.contains(&id) {
                out.push(serde_json::json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": "[The result of this tool call is unavailable: the turn was interrupted.]",
                }));
            }
        }
        order.clear();
        answered.clear();
        out.append(held);
    };

    let push_tool_as_user = |out: &mut Vec<Value>, msg: &Value| {
        let text = match msg.get("content") {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            Some(Value::Array(parts)) => {
                let joined = parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .filter(|t| !t.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if joined.trim().is_empty() {
                    "Tool result received.".to_string()
                } else {
                    joined
                }
            }
            _ => "Tool result received.".to_string(),
        };
        if let Some(last) = out.last_mut() {
            if last.get("role").and_then(Value::as_str) == Some("user") {
                if let Some(existing) = last.get("content").and_then(Value::as_str) {
                    let combined = format!("{existing}\n\n{text}");
                    last["content"] = Value::String(combined);
                    return;
                }
            }
        }
        out.push(serde_json::json!({"role": "user", "content": text}));
    };

    for msg in orig {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or_default();
        match role {
            "assistant" => {
                let calls = msg
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .filter(|calls| !calls.is_empty());
                if let Some(calls) = calls {
                    flush_pending(
                        &mut out,
                        &mut pending,
                        &mut order,
                        &mut answered,
                        &mut tools,
                        &mut held,
                    );
                    for (idx, call) in calls.iter().enumerate() {
                        if let Some(id) = call.get("id").and_then(Value::as_str) {
                            pending.push(id.to_string());
                            order.insert(id.to_string(), idx);
                        }
                    }
                    out.push(msg);
                } else {
                    let is_empty_assistant = msg.get("content").is_none_or(|c| {
                        c.is_null() || c.as_str().is_some_and(|s| s.trim().is_empty())
                    }) && msg.get("reasoning_content").is_none();
                    if !pending.is_empty() && is_empty_assistant {
                        continue;
                    }
                    flush_pending(
                        &mut out,
                        &mut pending,
                        &mut order,
                        &mut answered,
                        &mut tools,
                        &mut held,
                    );
                    out.push(msg);
                }
            }
            "tool" => {
                let id = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if !order.contains_key(&id) {
                    flush_pending(
                        &mut out,
                        &mut pending,
                        &mut order,
                        &mut answered,
                        &mut tools,
                        &mut held,
                    );
                    push_tool_as_user(&mut out, &msg);
                    continue;
                }
                if answered.contains(&id) {
                    continue;
                }
                answered.insert(id);
                tools.push(msg);
            }
            "system" | "developer" => {
                if !pending.is_empty() {
                    held.push(msg);
                    continue;
                }
                out.push(msg);
            }
            _ => {
                flush_pending(
                    &mut out,
                    &mut pending,
                    &mut order,
                    &mut answered,
                    &mut tools,
                    &mut held,
                );
                out.push(msg);
            }
        }
    }
    flush_pending(
        &mut out,
        &mut pending,
        &mut order,
        &mut answered,
        &mut tools,
        &mut held,
    );
    *messages_val = out;
}

/// Magpie `pairToolItems` parity for outbound cross-format OpenAI Responses requests:
/// - Synthesizes a missing `function_call_output` / `custom_tool_call_output` for any
///   unanswered `function_call` / `custom_tool_call`.
/// - When `previous_response_id` is absent, downgrades orphan tool outputs (whose
///   `call_id` matches no preceding call) into `role: "user"` messages.
fn pair_outbound_responses_tool_items(body: &mut Value) {
    let has_prev = body
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|v| !v.trim().is_empty());
    let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    let has_any_tool = input.iter().any(|item| {
        matches!(
            item.get("type").and_then(Value::as_str),
            Some(
                "function_call"
                    | "custom_tool_call"
                    | "function_call_output"
                    | "custom_tool_call_output"
            )
        )
    });
    if !has_any_tool {
        return;
    }

    let orig = std::mem::take(input);
    let mut answered_later: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut has_later_answer = vec![false; orig.len()];
    for (idx, item) in orig.iter().enumerate().rev() {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or_default();
        let call_id = item
            .get("call_id")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if call_id.is_empty() {
            continue;
        }
        if matches!(kind, "function_call_output" | "custom_tool_call_output") {
            answered_later.insert(call_id.to_string());
        } else if matches!(kind, "function_call" | "custom_tool_call") {
            has_later_answer[idx] = answered_later.contains(call_id);
        }
    }

    let mut seen_calls: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut seen_outputs: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut pending_synthetic: Vec<(String, &'static str)> = Vec::new();
    let mut out = Vec::with_capacity(orig.len());

    let flush_synthetic = |out: &mut Vec<Value>, pending: &mut Vec<(String, &'static str)>| {
        for (call_id, out_kind) in pending.drain(..) {
            out.push(serde_json::json!({
                "type": out_kind,
                "call_id": call_id,
                "output": "[The result of this tool call is unavailable: the turn was interrupted.]",
            }));
        }
    };

    for (idx, item) in orig.into_iter().enumerate() {
        let kind = item
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let call_id = item
            .get("call_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();

        match kind.as_str() {
            "function_call" | "custom_tool_call" => {
                if !call_id.is_empty() {
                    seen_calls.insert(call_id.clone());
                    if !has_later_answer[idx] {
                        let out_kind = if kind == "custom_tool_call" {
                            "custom_tool_call_output"
                        } else {
                            "function_call_output"
                        };
                        pending_synthetic.push((call_id, out_kind));
                    }
                }
                out.push(item);
            }
            "function_call_output" | "custom_tool_call_output" => {
                if !call_id.is_empty() && seen_calls.contains(&call_id) {
                    if seen_outputs.insert(call_id) {
                        out.push(item);
                    }
                } else if has_prev {
                    out.push(item);
                } else {
                    flush_synthetic(&mut out, &mut pending_synthetic);
                    let text = match item.get("output") {
                        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
                        Some(other) => other.to_string(),
                        None => "Tool result received.".to_string(),
                    };
                    out.push(serde_json::json!({
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    }));
                }
            }
            _ => {
                flush_synthetic(&mut out, &mut pending_synthetic);
                out.push(item);
            }
        }
    }
    flush_synthetic(&mut out, &mut pending_synthetic);
    *input = out;
}

#[cfg(test)]
mod tests {
    use crate::formats::openai::responses::history::record_converted_response_history;

    use super::{
        build_standard_request_body, build_standard_request_body_from_canonical,
        build_standard_request_body_with_model_directives,
        build_standard_request_body_with_model_directives_and_request_headers_and_reasoning_replay_policy,
        normalize_standard_request_to_openai_chat_request,
    };
    use crate::formats::openai::responses::OpenAiResponsesReasoningReplayPolicy;
    use serde_json::{json, Value};

    const STANDARD_SURFACES: &[&str] = &[
        "openai:chat",
        "openai:responses",
        "claude:messages",
        "gemini:generate_content",
    ];

    fn sample_request_for(api_format: &str) -> (Value, &'static str) {
        match api_format {
            "openai:chat" => (
                json!({
                    "model": "source-model",
                    "messages": [
                        {"role": "system", "content": "Be concise."},
                        {"role": "user", "content": "Hello matrix"}
                    ],
                    "max_tokens": 32
                }),
                "/v1/chat/completions",
            ),
            "openai:responses" => (
                json!({
                    "model": "source-model",
                    "instructions": "Be concise.",
                    "input": "Hello matrix",
                    "max_output_tokens": 32
                }),
                "/v1/responses",
            ),
            "claude:messages" => (
                json!({
                    "model": "source-model",
                    "system": "Be concise.",
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "text", "text": "Hello matrix"}]
                    }],
                    "max_tokens": 32
                }),
                "/v1/messages",
            ),
            "gemini:generate_content" => (
                json!({
                    "systemInstruction": {
                        "parts": [{"text": "Be concise."}]
                    },
                    "contents": [{
                        "role": "user",
                        "parts": [{"text": "Hello matrix"}]
                    }],
                    "generationConfig": {
                        "maxOutputTokens": 32
                    }
                }),
                "/v1beta/models/source-model:generateContent",
            ),
            other => panic!("unexpected api format: {other}"),
        }
    }

    fn assert_stream_flag(provider_api_format: &str, upstream_is_stream: bool, converted: &Value) {
        match provider_api_format {
            "openai:chat" | "openai:responses" | "claude:messages" => {
                if upstream_is_stream {
                    assert_eq!(
                        converted.get("stream").and_then(Value::as_bool),
                        Some(true),
                        "{provider_api_format} stream flag should be true for upstream streaming"
                    );
                } else {
                    assert!(
                        converted.get("stream").is_none(),
                        "{provider_api_format} should not gain stream:false for ordinary sync requests"
                    );
                }
            }
            "openai:responses:compact" => {
                assert!(
                    converted.get("stream").is_none(),
                    "openai responses compact keeps stream out of the request body"
                );
            }
            "gemini:generate_content" => {
                assert!(
                    converted.get("stream").is_none(),
                    "gemini streaming is represented by endpoint URL, not request body"
                );
            }
            other => panic!("unexpected provider api format: {other}"),
        }
    }

    fn assert_explicit_stream_flag(
        provider_api_format: &str,
        upstream_is_stream: bool,
        converted: &Value,
    ) {
        match provider_api_format {
            "openai:chat" | "openai:responses" | "claude:messages" => {
                assert_eq!(
                    converted.get("stream").and_then(Value::as_bool),
                    Some(upstream_is_stream),
                    "{provider_api_format} stream flag should follow upstream_is_stream"
                );
            }
            "openai:responses:compact" | "gemini:generate_content" => {
                assert!(converted.get("stream").is_none());
            }
            other => panic!("unexpected provider api format: {other}"),
        }
    }

    #[test]
    fn standard_request_body_overrides_client_stream_true_for_non_stream_upstream() {
        let request = json!({
            "model": "source-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        });

        for provider_api_format in [
            "openai:chat",
            "openai:responses",
            "openai:responses:compact",
            "claude:messages",
            "gemini:generate_content",
        ] {
            let converted = build_standard_request_body(
                &request,
                "openai:chat",
                "mapped-model",
                "custom",
                provider_api_format,
                "/v1/chat/completions",
                false,
                None,
                None,
            )
            .unwrap_or_else(|| panic!("openai:chat -> {provider_api_format} should build"));

            assert_explicit_stream_flag(provider_api_format, false, &converted);
        }
    }

    #[test]
    fn same_responses_family_matrix_preserves_opaque_reasoning_items_and_unknown_fields() {
        let input = (0..66)
            .map(|index| {
                json!({
                    "type": "reasoning",
                    "encrypted_content": format!("opaque-state-{index}"),
                    "content": [{
                        "type": "reasoning_text",
                        "text": format!("thinking {index}")
                    }],
                    "future_capability": {"budget_class": "dynamic"}
                })
            })
            .collect::<Vec<_>>();
        let request = json!({
            "model": "deepseek-v4-flash",
            "input": input,
            "future_request_field": {"preserve": true}
        });

        let preserved = build_standard_request_body_with_model_directives_and_request_headers_and_reasoning_replay_policy(
            &request,
            "openai:responses",
            "deepseek-v4-flash",
            "custom",
            "openai:responses",
            "/v1/responses",
            false,
            None,
            None,
            None,
            false,
            OpenAiResponsesReasoningReplayPolicy::DeepSeekOpaque,
            false,
        )
        .expect("same-family Responses body should build");
        assert_eq!(preserved["model"], "deepseek-v4-flash");
        assert_eq!(preserved["future_request_field"]["preserve"], true);
        assert_eq!(
            preserved["input"]
                .as_array()
                .expect("input array")
                .iter()
                .filter(|item| item["type"] == "reasoning")
                .count(),
            66
        );
        assert_eq!(
            preserved["input"][0]["future_capability"]["budget_class"],
            "dynamic"
        );

        let strict = build_standard_request_body_with_model_directives_and_request_headers_and_reasoning_replay_policy(
            &request,
            "openai:responses",
            "deepseek-v4-flash",
            "openai",
            "openai:responses",
            "/v1/responses",
            false,
            None,
            None,
            None,
            false,
            OpenAiResponsesReasoningReplayPolicy::OpenAiItemIds,
            false,
        )
        .expect("strict same-family Responses body should build");
        assert_eq!(
            strict["input"]
                .as_array()
                .expect("strict input array")
                .iter()
                .filter(|item| item["type"] == "reasoning")
                .count(),
            0
        );

        let compact = build_standard_request_body_with_model_directives_and_request_headers_and_reasoning_replay_policy(
            &request,
            "openai:responses:compact",
            "deepseek-v4-flash",
            "custom",
            "openai:responses:compact",
            "/v1/responses/compact",
            false,
            None,
            None,
            None,
            false,
            OpenAiResponsesReasoningReplayPolicy::DeepSeekOpaque,
            false,
        )
        .expect("Compact body should continue through canonical normalization");
        assert_eq!(
            compact["input"]
                .as_array()
                .expect("compact input array")
                .iter()
                .filter(|item| item["type"] == "reasoning")
                .count(),
            0,
            "compact must not use the DeepSeek opaque replay policy"
        );
    }

    #[test]
    fn standard_request_body_scopes_previous_response_history_by_api_key() {
        record_converted_response_history(
            &json!({
                "needs_conversion": true,
                "client_api_format": "openai:responses",
                "provider_api_format": "openai:chat",
                "api_key_id": "standard-history-key-a",
                "original_request_body": {
                    "model": "source-model",
                    "input": [{"role": "user", "content": "inspect the repository"}]
                }
            }),
            &json!({
                "id": "resp_standard_history_scope_1",
                "status": "completed",
                "output": [{
                    "type": "function_call",
                    "id": "fc_standard_history_scope_1",
                    "call_id": "call_standard_history_scope_1",
                    "name": "inspect_repository",
                    "arguments": "{}"
                }]
            }),
        );
        let continuation = json!({
            "model": "source-model",
            "previous_response_id": "resp_standard_history_scope_1",
            "input": [{
                "type": "function_call_output",
                "call_id": "call_standard_history_scope_1",
                "output": "inspection-complete"
            }]
        });

        let owner = build_standard_request_body(
            &continuation,
            "openai:responses",
            "mapped-model",
            "custom",
            "openai:chat",
            "/v1/responses",
            false,
            None,
            Some("standard-history-key-a"),
        )
        .expect("the owning API key should restore response history");
        assert_eq!(
            owner["messages"][1]["tool_calls"][0]["id"],
            "call_standard_history_scope_1"
        );
        assert_eq!(
            owner["messages"][2]["tool_call_id"],
            "call_standard_history_scope_1"
        );

        assert!(build_standard_request_body(
            &continuation,
            "openai:responses",
            "mapped-model",
            "custom",
            "openai:chat",
            "/v1/responses",
            false,
            None,
            Some("standard-history-key-b"),
        )
        .is_none());
    }

    #[test]
    fn standard_request_body_stream_policy_wins_after_body_rules() {
        let request = json!({
            "model": "source-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        });
        let body_rules = json!([
            {"action":"set","path":"stream","value":true}
        ]);

        for provider_api_format in [
            "openai:chat",
            "openai:responses",
            "openai:responses:compact",
            "claude:messages",
            "gemini:generate_content",
        ] {
            let converted = build_standard_request_body(
                &request,
                "openai:chat",
                "mapped-model",
                "custom",
                provider_api_format,
                "/v1/chat/completions",
                false,
                Some(&body_rules),
                None,
            )
            .unwrap_or_else(|| panic!("openai:chat -> {provider_api_format} should build"));

            assert_explicit_stream_flag(provider_api_format, false, &converted);
        }
    }

    #[test]
    fn standard_openai_chat_to_claude_accepts_claude_native_body_from_chat_endpoint() {
        let request = json!({
            "model": "deepseek-v4-flash",
            "messages": [
                {"role": "user", "content": "lookup"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "checking"},
                        {
                            "type": "tool_use",
                            "id": "call_1",
                            "name": "lookup",
                            "input": {"q": "db"}
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": {"rows": 1},
                        "is_error": false
                    }]
                }
            ],
            "tools": [{
                "name": "lookup",
                "description": "Lookup data",
                "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}
            }],
            "tool_choice": {"type": "auto"},
            "max_tokens": 128,
            "stream": true
        });

        let converted = build_standard_request_body(
            &request,
            "openai:chat",
            "claude-sonnet-4-5",
            "custom",
            "claude:messages",
            "/v1/chat/completions",
            true,
            None,
            None,
        )
        .expect("claude-native chat endpoint body should build as claude messages");

        assert_eq!(converted["model"], "claude-sonnet-4-5");
        assert_eq!(converted["max_tokens"], 128);
        assert_eq!(converted["tools"][0]["name"], "lookup");
        assert_eq!(
            converted["tools"][0]["input_schema"]["properties"]["q"]["type"],
            "string"
        );
        assert_eq!(converted["messages"][1]["content"][1]["type"], "tool_use");
        assert_eq!(converted["messages"][1]["content"][1]["id"], "call_1");
        assert_eq!(
            converted["messages"][2]["content"][0]["type"],
            "tool_result"
        );
        assert_eq!(
            converted["messages"][2]["content"][0]["tool_use_id"],
            "call_1"
        );
        assert_eq!(
            serde_json::from_str::<Value>(
                converted["messages"][2]["content"][0]["content"]
                    .as_str()
                    .expect("object tool result content should be serialized for Claude")
            )
            .expect("serialized tool result content should remain JSON"),
            json!({"rows": 1})
        );
        assert_eq!(converted["tool_choice"]["type"], "auto");
        assert_eq!(converted["stream"], true);
    }

    #[test]
    fn standard_openai_chat_to_claude_normalizes_multiturn_tool_history() {
        let request = json!({
            "model": "deepseek-v4-flash",
            "messages": [
                {"role": "system", "content": "Be precise."},
                {"role": "user", "content": "check two things"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {
                            "id": "weather-1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{\"q\":\"db\"}"}
                        }
                    ]
                },
                {"role": "tool", "tool_call_id": "weather-1", "content": ""},
                {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "rows=1"}]},
                {"role": "user", "content": "now answer"}
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "description": "Get weather", "parameters": null}
                },
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Lookup data",
                        "parameters": {"properties": {"q": {"type": "string"}}}
                    }
                }
            ],
            "parallel_tool_calls": true,
            "max_tokens": 128,
            "stream": true
        });

        let converted = build_standard_request_body(
            &request,
            "openai:chat",
            "claude-sonnet-4-5",
            "custom",
            "claude:messages",
            "/v1/chat/completions",
            true,
            None,
            None,
        )
        .expect("openai chat tool history should build as claude messages");

        assert_eq!(converted["model"], "claude-sonnet-4-5");
        assert_eq!(converted["system"][0]["text"], "Be precise.");
        assert_eq!(
            converted["system"][0]["cache_control"],
            json!({"type":"ephemeral"})
        );
        assert_eq!(converted["messages"][0]["role"], "user");
        assert_eq!(converted["messages"][1]["role"], "assistant");
        assert_eq!(converted["messages"][1]["content"][0]["type"], "tool_use");
        assert_eq!(converted["messages"][1]["content"][0]["id"], "weather-1");
        assert_eq!(converted["messages"][1]["content"][1]["id"], "call_2");
        assert_eq!(converted["messages"][2]["role"], "user");
        assert_eq!(
            converted["messages"][2]["content"][0]["type"],
            "tool_result"
        );
        assert_eq!(
            converted["messages"][2]["content"][0]["tool_use_id"],
            "weather-1"
        );
        assert_eq!(converted["messages"][2]["content"][0]["content"], "(empty)");
        assert_eq!(
            converted["messages"][2]["content"][1]["tool_use_id"],
            "call_2"
        );
        assert_eq!(converted["messages"][2]["content"][1]["content"], "rows=1");
        assert_eq!(converted["messages"][2]["content"][2]["type"], "text");
        assert_eq!(converted["messages"][2]["content"][2]["text"], "now answer");
        assert_eq!(converted["tools"][0]["input_schema"]["type"], "object");
        assert_eq!(
            converted["tools"][0]["input_schema"]["properties"],
            json!({})
        );
        assert_eq!(converted["tools"][1]["input_schema"]["type"], "object");
        assert_eq!(converted["stream"], true);
    }

    fn codex_default_body_rules() -> Value {
        json!([
            {"action":"drop","path":"max_output_tokens"},
            {"action":"drop","path":"temperature"},
            {"action":"drop","path":"top_p"},
            {"action":"set","path":"store","value":false},
            {
                "action":"set",
                "path":"instructions",
                "value":"You are GPT-5.",
                "condition":{"path":"instructions","op":"not_exists"}
            }
        ])
    }

    fn legacy_openai_responses_request_body(
        request: &Value,
        provider_api_format: &str,
        upstream_is_stream: bool,
    ) -> Value {
        let chat_canonical = normalize_standard_request_to_openai_chat_request(
            request,
            "openai:responses",
            "/v1/responses",
        )
        .expect("legacy openai responses normalization should succeed");
        build_standard_request_body_from_canonical(
            &chat_canonical,
            "mapped-model",
            provider_api_format,
            upstream_is_stream,
        )
        .expect("legacy openai responses target conversion should succeed")
    }

    fn legacy_openai_chat_request_body(
        request: &Value,
        provider_api_format: &str,
        upstream_is_stream: bool,
    ) -> Value {
        build_standard_request_body_from_canonical(
            request,
            "mapped-model",
            provider_api_format,
            upstream_is_stream,
        )
        .expect("legacy openai chat target conversion should succeed")
    }

    fn legacy_claude_request_body(
        request: &Value,
        provider_api_format: &str,
        upstream_is_stream: bool,
    ) -> Value {
        let chat_canonical = normalize_standard_request_to_openai_chat_request(
            request,
            "claude:messages",
            "/v1/messages",
        )
        .expect("legacy claude normalization should succeed");
        build_standard_request_body_from_canonical(
            &chat_canonical,
            "mapped-model",
            provider_api_format,
            upstream_is_stream,
        )
        .expect("legacy claude target conversion should succeed")
    }

    fn legacy_gemini_request_body(
        request: &Value,
        provider_api_format: &str,
        upstream_is_stream: bool,
    ) -> Value {
        let chat_canonical = normalize_standard_request_to_openai_chat_request(
            request,
            "gemini:generate_content",
            "/v1beta/models/source-model:generateContent",
        )
        .expect("legacy gemini normalization should succeed");
        build_standard_request_body_from_canonical(
            &chat_canonical,
            "mapped-model",
            provider_api_format,
            upstream_is_stream,
        )
        .expect("legacy gemini target conversion should succeed")
    }

    #[test]
    fn builds_request_body_for_all_standard_surface_pairs_in_sync_and_stream_modes() {
        for client_api_format in STANDARD_SURFACES {
            let (request, request_path) = sample_request_for(client_api_format);
            for provider_api_format in STANDARD_SURFACES {
                for upstream_is_stream in [false, true] {
                    let converted = build_standard_request_body(
                        &request,
                        client_api_format,
                        "mapped-model",
                        "custom",
                        provider_api_format,
                        request_path,
                        upstream_is_stream,
                        None,
                        None,
                    )
                    .unwrap_or_else(|| {
                        panic!(
                            "{client_api_format} -> {provider_api_format} should build with upstream_is_stream={upstream_is_stream}"
                        )
                    });

                    assert_stream_flag(provider_api_format, upstream_is_stream, &converted);
                    assert!(
                        converted.to_string().contains("Hello matrix"),
                        "{client_api_format} -> {provider_api_format} should retain user content"
                    );
                }
            }
        }
    }

    #[test]
    fn openai_responses_request_uses_typed_canonical_without_changing_target_payloads() {
        let request = json!({
            "model": "gpt-5",
            "instructions": "Be exact.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Inspect this"},
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,iVBORw0KGgo=",
                            "detail": "high"
                        },
                        {
                            "type": "input_file",
                            "file_data": "data:application/pdf;base64,JVBERi0x",
                            "filename": "spec.pdf"
                        }
                    ]
                },
                {
                    "type": "function_call",
                    "call_id": "call_123",
                    "name": "lookup",
                    "arguments": "{\"q\":\"rust\"}"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_123",
                    "output": "{\"ok\":true}"
                }
            ],
            "max_output_tokens": 64,
            "temperature": 0.2,
            "top_p": 0.9,
            "parallel_tool_calls": true,
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "Lookup data",
                "parameters": {"type": "object"}
            }],
            "tool_choice": {"type": "function", "name": "lookup"},
            "reasoning": {"effort": "high"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": {"type": "object"}}
                },
                "verbosity": "low"
            },
            "metadata": {"trace": "abc"}
        });

        for provider_api_format in STANDARD_SURFACES {
            for upstream_is_stream in [false, true] {
                let converted = build_standard_request_body(
                    &request,
                    "openai:responses",
                    "mapped-model",
                    "custom",
                    provider_api_format,
                    "/v1/responses",
                    upstream_is_stream,
                    None,
                    None,
                )
                .expect("typed canonical route should build");
                let legacy = legacy_openai_responses_request_body(
                    &request,
                    provider_api_format,
                    upstream_is_stream,
                );
                assert_eq!(
                    converted, legacy,
                    "typed canonical openai:responses -> {provider_api_format} changed payload with upstream_is_stream={upstream_is_stream}"
                );
            }
        }
    }

    #[test]
    fn standard_request_body_applies_reasoning_effort_suffix_to_claude_target() {
        let request = json!({
            "model": "gpt-5.4-max",
            "messages": [{"role": "user", "content": "Need high effort"}],
            "reasoning_effort": "low"
        });

        let converted = build_standard_request_body_with_model_directives(
            &request,
            "openai:chat",
            "claude-sonnet-4-5",
            "anthropic",
            "claude:messages",
            "/v1/chat/completions",
            false,
            None,
            None,
            true,
        )
        .expect("openai chat should convert to claude chat");

        assert_eq!(converted["model"], "claude-sonnet-4-5");
        assert_eq!(converted["output_config"]["effort"], "max");
        assert_eq!(converted["thinking"]["budget_tokens"], 8192);
    }

    #[test]
    fn standard_request_body_applies_reasoning_effort_suffix_from_gemini_path() {
        let request = json!({
            "contents": [{
                "role": "user",
                "parts": [{"text": "Need high effort"}]
            }]
        });

        let converted = build_standard_request_body_with_model_directives(
            &request,
            "gemini:generate_content",
            "gpt-5.4",
            "openai",
            "openai:chat",
            "/v1beta/models/gemini-2.5-pro-high:generateContent",
            false,
            None,
            None,
            true,
        )
        .expect("gemini should convert to openai chat");

        assert_eq!(converted["model"], "gpt-5.4");
        assert_eq!(converted["reasoning_effort"], "high");
    }

    #[test]
    fn openai_chat_request_uses_typed_canonical_without_changing_target_payloads() {
        let request = json!({
            "model": "gpt-5",
            "messages": [
                {"role": "system", "content": "Be exact."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}
                        }
                    ]
                },
                {
                    "role": "assistant",
                    "content": null,
                    "reasoning_parts": [{
                        "type": "thinking",
                        "thinking": "plan",
                        "signature": "sig_123"
                    }],
                    "tool_calls": [{
                        "id": "call_123",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": "{\"q\":\"rust\"}"
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_123",
                    "content": {"ok": true}
                }
            ],
            "max_completion_tokens": 64,
            "temperature": 0.2,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Lookup data",
                    "parameters": {"type": "object"}
                }
            }],
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "reasoning_effort": "medium",
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": {"type": "object"}}
            }
        });

        for provider_api_format in STANDARD_SURFACES {
            for upstream_is_stream in [false, true] {
                let converted = build_standard_request_body(
                    &request,
                    "openai:chat",
                    "mapped-model",
                    "custom",
                    provider_api_format,
                    "/v1/chat/completions",
                    upstream_is_stream,
                    None,
                    None,
                )
                .expect("typed canonical openai chat route should build");
                let legacy = legacy_openai_chat_request_body(
                    &request,
                    provider_api_format,
                    upstream_is_stream,
                );
                assert_eq!(
                    converted, legacy,
                    "typed canonical openai:chat -> {provider_api_format} changed payload with upstream_is_stream={upstream_is_stream}"
                );
            }
        }
    }

    #[test]
    fn claude_request_uses_typed_canonical_without_changing_non_claude_target_payloads() {
        let request = json!({
            "model": "claude-sonnet-4-5",
            "system": "Be exact.",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw0KGgo="
                            }
                        },
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": "JVBERi0x"
                            }
                        }
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "thinking",
                            "thinking": "plan",
                            "signature": "sig_123"
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_123",
                            "name": "lookup",
                            "input": {"q": "rust"}
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_123",
                        "content": {"ok": true}
                    }]
                }
            ],
            "max_tokens": 64,
            "temperature": 0.2,
            "top_p": 0.9,
            "tools": [{
                "name": "lookup",
                "description": "Lookup data",
                "input_schema": {"type": "object"}
            }],
            "tool_choice": {
                "type": "tool",
                "name": "lookup",
                "disable_parallel_tool_use": false
            },
            "metadata": {"trace": "abc"},
            "thinking": {"type": "enabled", "budget_tokens": 2048}
        });

        for provider_api_format in [
            "openai:chat",
            "openai:responses",
            "openai:responses:compact",
            "gemini:generate_content",
        ] {
            for upstream_is_stream in [false, true] {
                let converted = build_standard_request_body(
                    &request,
                    "claude:messages",
                    "mapped-model",
                    "custom",
                    provider_api_format,
                    "/v1/messages",
                    upstream_is_stream,
                    None,
                    None,
                )
                .expect("typed canonical claude route should build");
                if matches!(
                    provider_api_format,
                    "openai:responses" | "openai:responses:compact"
                ) {
                    assert!(converted.get("instructions").is_none());
                    assert_eq!(converted["input"][0]["role"], "developer");
                    assert_eq!(converted["input"][0]["content"][0]["text"], "Be exact.");
                    assert_eq!(converted["max_output_tokens"], 128);
                    assert_eq!(converted["text"]["verbosity"], "medium");
                    assert_eq!(converted["reasoning"]["effort"], "medium");
                    assert_eq!(converted["reasoning"]["summary"], "auto");
                    if provider_api_format == "openai:responses" {
                        assert_eq!(converted["store"], false);
                        assert!(converted["include"]
                            .as_array()
                            .expect("include")
                            .iter()
                            .any(|value| value.as_str() == Some("reasoning.encrypted_content")));
                    } else {
                        assert!(converted.get("store").is_none());
                        assert!(converted.get("include").is_none());
                    }
                    let input_json = converted["input"].to_string();
                    assert!(!input_json.contains("<thinking>plan</thinking>"));
                    assert!(!input_json.contains("sig_123"));
                    continue;
                }
                if provider_api_format == "gemini:generate_content" {
                    assert_eq!(
                        converted["contents"][2]["parts"][0]["functionResponse"]["response"]
                            ["result"],
                        json!({"ok": true})
                    );
                    continue;
                }
                let legacy =
                    legacy_claude_request_body(&request, provider_api_format, upstream_is_stream);
                assert_eq!(
                    converted, legacy,
                    "typed canonical claude:messages -> {provider_api_format} changed payload with upstream_is_stream={upstream_is_stream}"
                );
            }
        }
    }

    #[test]
    fn gemini_request_uses_typed_canonical_without_changing_non_gemini_target_payloads() {
        let request = json!({
            "systemInstruction": {
                "parts": [{"text": "Be exact."}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": "Inspect this"},
                        {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}
                    ]
                },
                {
                    "role": "model",
                    "parts": [
                        {"text": "plan", "thought": true, "thoughtSignature": "sig_123"},
                        {"functionCall": {"id": "call_123", "name": "lookup", "args": {"q": "rust"}}}
                    ]
                },
                {
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "id": "call_123",
                            "name": "lookup",
                            "response": {"result": {"ok": true}}
                        }
                    }]
                }
            ],
            "generationConfig": {
                "maxOutputTokens": 64,
                "temperature": 0.2,
                "thinkingConfig": {"includeThoughts": true, "thinkingBudget": 2048}
            },
            "tools": [{
                "functionDeclarations": [{
                    "name": "lookup",
                    "description": "Lookup data",
                    "parameters": {"type": "object"}
                }]
            }],
            "toolConfig": {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": ["lookup"]
                }
            }
        });

        for provider_api_format in [
            "openai:chat",
            "openai:responses",
            "openai:responses:compact",
            "claude:messages",
        ] {
            for upstream_is_stream in [false, true] {
                let converted = build_standard_request_body(
                    &request,
                    "gemini:generate_content",
                    "mapped-model",
                    "custom",
                    provider_api_format,
                    "/v1beta/models/source-model:generateContent",
                    upstream_is_stream,
                    None,
                    None,
                )
                .expect("typed canonical gemini route should build");
                // A Gemini source must not inherit the automatic cache policy
                // of the old intermediate Chat request, or replay a Google
                // signature as an Anthropic signature.
                if provider_api_format == "claude:messages" {
                    assert_eq!(converted["system"], "Be exact.");
                    assert_eq!(converted["messages"][1]["content"][0]["thinking"], "plan");
                    assert!(converted["messages"][1]["content"][0]
                        .get("signature")
                        .is_none());
                    assert_eq!(converted["messages"][1]["content"][1]["id"], "call_123");
                    assert_eq!(
                        converted["messages"][2]["content"][0]["tool_use_id"],
                        "call_123"
                    );
                    assert!(converted["messages"][2]["content"][0]
                        .get("cache_control")
                        .is_none());
                    continue;
                }
                let legacy =
                    legacy_gemini_request_body(&request, provider_api_format, upstream_is_stream);
                assert_eq!(
                    converted, legacy,
                    "typed canonical gemini:generate_content -> {provider_api_format} changed payload with upstream_is_stream={upstream_is_stream}"
                );
            }
        }
    }

    #[test]
    fn applies_codex_body_rules_for_all_standard_sources_to_openai_responses() {
        let body_rules = codex_default_body_rules();

        for client_api_format in STANDARD_SURFACES {
            let (mut request, request_path) = sample_request_for(client_api_format);
            if let Some(object) = request.as_object_mut() {
                object.insert("temperature".to_string(), json!(0.7));
                object.insert("top_p".to_string(), json!(0.8));
            }

            let converted = build_standard_request_body(
                &request,
                client_api_format,
                "gpt-5.5",
                "codex",
                "openai:responses",
                request_path,
                true,
                Some(&body_rules),
                Some("key-1"),
            )
            .unwrap_or_else(|| {
                panic!("{client_api_format} -> openai:responses should build with codex body rules")
            });

            assert_eq!(converted["model"], "gpt-5.5");
            assert_eq!(converted["stream"], true);
            assert_eq!(converted["store"], false);
            assert!(converted.get("max_output_tokens").is_none());
            assert!(converted.get("temperature").is_none());
            assert!(converted.get("top_p").is_none());
            assert!(
                converted.get("instructions").is_some(),
                "{client_api_format} -> openai:responses should keep or inject instructions"
            );
        }
    }

    #[test]
    fn codex_store_body_rule_preserves_response_input_item_ids() {
        let request = json!({
            "model": "gpt-5.4",
            "input": [{
                "id": "msg-1",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}]
            }]
        });
        let body_rules = json!([{"action":"set","path":"store","value":true}]);

        let converted = build_standard_request_body(
            &request,
            "openai:responses",
            "gpt-5.4",
            "codex",
            "openai:responses",
            "/v1/responses",
            true,
            Some(&body_rules),
            Some("key-1"),
        )
        .expect("Codex Responses request should apply the store body rule");

        assert_eq!(converted["store"], true);
        assert_eq!(converted["input"][0]["id"], "msg-1");
    }

    #[test]
    fn standard_openai_responses_strips_content_cache_control_after_body_rules() {
        let request = json!({
            "model": "gpt-5.1",
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}]
            }],
            "prompt_cache_key": "cache_123"
        });
        let body_rules = json!([
            {
                "action": "set",
                "path": "input[0].content[0].cache_control",
                "value": {"type": "ephemeral"}
            }
        ]);

        let converted = build_standard_request_body(
            &request,
            "openai:responses",
            "gpt-5.1",
            "openai",
            "openai:responses",
            "/v1/responses",
            false,
            Some(&body_rules),
            None,
        )
        .expect("responses request should build");

        assert_eq!(converted["prompt_cache_key"], "cache_123");
        assert!(!converted["input"].to_string().contains("cache_control"));
    }

    #[test]
    fn standard_codex_responses_strip_cache_control_without_synthesizing_a_cache_key() {
        fn claude_request(user_text: &str) -> Value {
            json!({
                "model": "claude-sonnet",
                "system": [{
                    "type": "text",
                    "text": "stable system brief",
                    "cache_control": {"type": "ephemeral"}
                }],
                "messages": [{
                    "role": "user",
                    "content": [{"type": "text", "text": user_text}]
                }],
                "max_tokens": 128
            })
        }

        let body_a = claude_request("new turn A");
        let body_b = claude_request("new turn B");
        let converted_a = build_standard_request_body(
            &body_a,
            "claude:messages",
            "gpt-5.4",
            "codex",
            "openai:responses",
            "/v1/messages",
            true,
            None,
            Some("key-a"),
        )
        .expect("claude to codex responses request should build");
        let converted_b = build_standard_request_body(
            &body_b,
            "claude:messages",
            "gpt-5.4",
            "codex",
            "openai:responses",
            "/v1/messages",
            true,
            None,
            Some("key-a"),
        )
        .expect("claude to codex responses request should build");

        assert!(converted_a.get("prompt_cache_key").is_none());
        assert!(converted_b.get("prompt_cache_key").is_none());
        assert!(!converted_a.to_string().contains("cache_control"));
        assert!(!converted_b.to_string().contains("cache_control"));
    }

    #[test]
    fn builds_openai_chat_request_from_claude_chat_source() {
        let request = json!({
            "model": "claude-3-7-sonnet",
            "system": "You are concise.",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello from Claude"}]
                }
            ],
            "max_tokens": 128
        });

        let converted = build_standard_request_body(
            &request,
            "claude:messages",
            "gpt-5",
            "openai",
            "openai:chat",
            "/v1/messages",
            false,
            None,
            None,
        )
        .expect("claude chat should convert to openai chat");

        assert_eq!(converted["model"], "gpt-5");
        assert_eq!(converted["messages"][0]["role"], "system");
        assert_eq!(converted["messages"][0]["content"], "You are concise.");
        assert_eq!(converted["messages"][1]["role"], "user");
        assert_eq!(converted["messages"][1]["content"], "Hello from Claude");
    }

    #[test]
    fn builds_streaming_openai_chat_request_from_gemini_chat_source_with_include_usage() {
        let request = json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Hello from Gemini"}]
                }
            ]
        });

        let converted = build_standard_request_body(
            &request,
            "gemini:generate_content",
            "gpt-5",
            "openai",
            "openai:chat",
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent",
            true,
            None,
            None,
        )
        .expect("gemini chat stream should convert to openai chat");

        assert_eq!(converted["model"], "gpt-5");
        assert_eq!(converted["stream"], true);
        assert_eq!(converted["stream_options"]["include_usage"], true);
        assert_eq!(converted["messages"][0]["role"], "user");
        assert_eq!(converted["messages"][0]["content"], "Hello from Gemini");
    }

    #[test]
    fn builds_claude_chat_request_from_gemini_chat_source() {
        let request = json!({
            "systemInstruction": {
                "parts": [{"text": "Be brief."}]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Hello from Gemini"}]
                }
            ]
        });

        let converted = build_standard_request_body(
            &request,
            "gemini:generate_content",
            "claude-sonnet-4-5",
            "anthropic",
            "claude:messages",
            "/v1beta/models/gemini-2.5-pro:generateContent",
            false,
            None,
            None,
        )
        .expect("gemini chat should convert to claude chat");

        assert_eq!(converted["model"], "claude-sonnet-4-5");
        assert_eq!(converted["messages"][0]["role"], "user");
        assert!(
            converted["messages"]
                .to_string()
                .contains("Hello from Gemini"),
            "converted claude payload should retain the gemini user text: {converted}"
        );
    }

    #[test]
    fn builds_gemini_cli_request_from_claude_cli_source() {
        let request = json!({
            "model": "claude-sonnet-4-5",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Need CLI output"}]
                }
            ],
            "max_tokens": 64
        });

        let converted = build_standard_request_body(
            &request,
            "claude:messages",
            "gemini-3-flash-preview",
            "google",
            "gemini:generate_content",
            "/v1/messages",
            false,
            None,
            None,
        )
        .expect("claude cli should convert to gemini cli");

        assert_eq!(converted["contents"][0]["role"], "user");
        assert_eq!(
            converted["contents"][0]["parts"][0]["text"],
            "Need CLI output"
        );
    }

    #[test]
    fn builds_openai_chat_request_from_openai_responses_source_with_chat_shape() {
        let request = json!({
            "model": "gpt-5",
            "instructions": "You are concise.",
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": "https://example.com/cat.png",
                        "detail": "high"
                    },
                    {
                        "type": "input_file",
                        "file_data": "data:application/pdf;base64,JVBERi0x",
                        "filename": "spec.pdf"
                    },
                    {"type": "input_text", "text": "Summarize this"}
                ]
            }],
            "reasoning": {"effort": "high"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer_schema",
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "string"}}
                        }
                    }
                }
            }
        });

        let converted = build_standard_request_body(
            &request,
            "openai:responses",
            "gpt-5",
            "openai",
            "openai:chat",
            "/v1/responses",
            false,
            None,
            None,
        )
        .expect("responses request should convert to chat completions");

        assert_eq!(converted["messages"][0]["role"], "system");
        assert_eq!(converted["messages"][0]["content"], "You are concise.");
        assert_eq!(converted["reasoning_effort"], "high");
        assert_eq!(
            converted["response_format"]["json_schema"]["name"],
            "answer_schema"
        );
        assert_eq!(converted["messages"][1]["content"][0]["type"], "image_url");
        assert_eq!(
            converted["messages"][1]["content"][0]["image_url"]["url"],
            "https://example.com/cat.png"
        );
        assert_eq!(
            converted["messages"][1]["content"][0]["image_url"]["detail"],
            "high"
        );
        assert_eq!(converted["messages"][1]["content"][1]["type"], "file");
        assert_eq!(
            converted["messages"][1]["content"][1]["file"]["filename"],
            "spec.pdf"
        );
    }

    #[test]
    fn builds_gemini_request_from_openai_chat_with_structured_output_and_images() {
        let request = json!({
            "model": "gpt-5",
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,iVBORw0KGgo="
                        }
                    },
                    {"type": "text", "text": "Describe it"}
                ]
            }],
            "reasoning_effort": "medium",
            "n": 2,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer_schema",
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}}
                    }
                }
            },
            "web_search_options": {
                "search_context_size": "high"
            }
        });

        let converted = build_standard_request_body(
            &request,
            "openai:chat",
            "gemini-2.5-pro",
            "google",
            "gemini:generate_content",
            "/v1/chat/completions",
            false,
            None,
            None,
        )
        .expect("openai chat should convert to gemini");

        assert_eq!(
            converted["generationConfig"]["thinkingConfig"]["thinkingBudget"],
            2048
        );
        assert_eq!(converted["generationConfig"]["candidateCount"], 1);
        assert_eq!(
            converted["generationConfig"]["responseMimeType"],
            "application/json"
        );
        assert_eq!(
            converted["generationConfig"]["responseJsonSchema"]["type"],
            "object"
        );
        assert_eq!(
            converted["contents"][0]["parts"][0]["inlineData"]["mimeType"],
            "image/png"
        );
        assert_eq!(converted["tools"][0]["googleSearch"], json!({}));
    }

    #[test]
    fn claude_client_web_search_tool_survives_conversion_to_gemini() {
        let request = json!({
            "model": "gemini-3-flash-preview",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "find the release notes"}],
            "tools": [
                {
                    "name": "WebSearch",
                    "description": "Search the web and use the results to inform responses",
                    "input_schema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"]
                    }
                },
                {
                    "name": "Read",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"file_path": {"type": "string"}},
                        "required": ["file_path"]
                    }
                }
            ]
        });

        let converted = build_standard_request_body(
            &request,
            "claude:messages",
            "gemini-3-flash-preview",
            "google",
            "gemini:generate_content",
            "/v1/messages",
            false,
            None,
            None,
        )
        .expect("claude messages should convert to gemini");

        let tools = converted["tools"]
            .as_array()
            .expect("tools should be an array");
        assert!(
            tools.iter().all(|tool| tool.get("googleSearch").is_none()
                && tool.get("googleSearchRetrieval").is_none()),
            "a client-declared WebSearch tool must not become server-side grounding: {tools:?}"
        );

        let declared: Vec<&str> = tools
            .iter()
            .filter_map(|tool| tool.get("functionDeclarations"))
            .filter_map(Value::as_array)
            .flatten()
            .filter_map(|declaration| declaration.get("name").and_then(Value::as_str))
            .collect();
        assert_eq!(declared, vec!["WebSearch", "Read"], "{tools:?}");
    }

    #[test]
    fn builds_claude_request_from_openai_chat_with_thinking_and_data_url_image() {
        let request = json!({
            "model": "gpt-5",
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64,/9j/4AAQSk"
                        }
                    },
                    {"type": "text", "text": "What is this?"}
                ]
            }],
            "reasoning_effort": "low"
        });

        let converted = build_standard_request_body(
            &request,
            "openai:chat",
            "claude-sonnet-4-5",
            "anthropic",
            "claude:messages",
            "/v1/chat/completions",
            false,
            None,
            None,
        )
        .expect("openai chat should convert to claude");

        assert_eq!(converted["thinking"]["type"], "enabled");
        assert_eq!(converted["thinking"]["budget_tokens"], 1280);
        assert_eq!(
            converted["messages"][0]["content"][0]["source"]["type"],
            "base64"
        );
        assert_eq!(
            converted["messages"][0]["content"][0]["source"]["media_type"],
            "image/jpeg"
        );
    }

    #[test]
    fn openai_responses_nested_tools_survive_claude_messages_and_kiro_envelope_conversion() {
        let request = json!({
            "model": "gpt-5",
            "input": "Use the weather tool for Shanghai.",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"}
                        },
                        "required": []
                    }
                }
            }],
            "tool_choice": {
                "type": "function",
                "function": {"name": "get_weather"}
            }
        });

        let claude = build_standard_request_body(
            &request,
            "openai:responses",
            "claude-sonnet-4.6",
            "kiro",
            "claude:messages",
            "/v1/responses",
            true,
            None,
            None,
        )
        .expect("openai responses should convert to claude messages");
        assert_eq!(claude["tools"][0]["name"], "get_weather");
        assert_eq!(claude["tool_choice"]["name"], "get_weather");

        assert_eq!(claude["tools"][0]["name"], "get_weather");
        assert!(
            claude["tools"][0]["input_schema"].get("required").is_some(),
            "surface conversion should preserve the Claude tool schema before transport envelopes"
        );
    }

    #[test]
    fn openai_responses_builtin_and_function_tools_enable_gemini_server_invocations() {
        let request = json!({
            "model": "gpt-5",
            "input": "Search first, then save the result.",
            "tools": [
                {"type": "web_search_preview"},
                {
                    "type": "function",
                    "name": "save_result",
                    "description": "Save a search result",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "result": {"type": "string"}
                        },
                        "required": ["result"]
                    }
                }
            ],
            "tool_choice": "required"
        });

        let gemini = build_standard_request_body(
            &request,
            "openai:responses",
            "gemini-3-flash-preview",
            "google",
            "gemini:generate_content",
            "/v1/responses",
            true,
            None,
            None,
        )
        .expect("openai responses should convert to gemini generate content");

        assert_eq!(gemini["tools"][0]["googleSearch"], json!({}));
        assert_eq!(
            gemini["tools"][1]["functionDeclarations"][0]["name"],
            "save_result"
        );
        assert_eq!(
            gemini["toolConfig"]["includeServerSideToolInvocations"],
            true
        );
        assert_eq!(gemini["toolConfig"]["functionCallingConfig"]["mode"], "ANY");
    }

    #[test]
    fn xai_keeps_client_search_functions_distinct_from_hosted_search() {
        for name in ["web_search", "web_search_internal"] {
            for hosted in [false, true] {
                let mut tools = vec![json!({
                    "name": name,
                    "description": "Search internal documents",
                    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}
                })];
                if hosted {
                    tools.push(json!({"type": "web_search_20260209", "name": "internet_search"}));
                }
                let request = json!({
                    "model": "source", "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Search internal documents"}],
                    "tools": tools,
                    "tool_choice": {"type": "tool", "name": name}
                });
                let converted = build_standard_request_body(
                    &request,
                    "claude:messages",
                    "grok-4.6",
                    "xai",
                    "openai:responses",
                    "/v1/messages",
                    true,
                    None,
                    None,
                )
                .unwrap();
                assert_eq!(
                    converted["tool_choice"],
                    json!({"type": "function", "name": name})
                );
                assert_eq!(
                    converted["tools"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|tool| tool["type"] == "web_search"),
                    hosted
                );
            }
        }

        let request = json!({
            "model": "source", "max_tokens": 64,
            "messages": [{"role": "user", "content": "Search the internet"}],
            "tools": [{"type": "web_search_20260209", "name": "internet_search"}],
            "tool_choice": {"type": "tool", "name": "internet_search"}
        });
        let converted = build_standard_request_body(
            &request,
            "claude:messages",
            "grok-4.6",
            "xai",
            "openai:responses",
            "/v1/messages",
            true,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            converted["tool_choice"],
            json!({
                "type": "allowed_tools", "mode": "required", "tools": [{"type": "web_search"}]
            })
        );
    }

    #[test]
    fn xai_preserves_function_choices_in_chat_and_responses_requests() {
        for name in ["web_search", "web_search_internal"] {
            for (client, request) in [
                (
                    "openai:chat",
                    json!({
                        "messages": [{"role": "user", "content": "search"}],
                        "tools": [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}],
                        "tool_choice": {"type": "function", "function": {"name": name}}
                    }),
                ),
                (
                    "openai:responses",
                    json!({
                        "input": "search",
                        "tools": [{"type": "function", "name": name, "parameters": {"type": "object"}}],
                        "tool_choice": {"type": "function", "name": name}
                    }),
                ),
            ] {
                let converted = build_standard_request_body(
                    &request,
                    client,
                    "grok-4.6",
                    "xai",
                    "openai:responses",
                    "/v1/responses",
                    true,
                    None,
                    None,
                )
                .unwrap();
                assert_eq!(
                    converted["tool_choice"],
                    json!({"type": "function", "name": name})
                );
                assert_eq!(converted["tools"].as_array().unwrap().len(), 1);
            }
        }
    }

    #[test]
    fn xai_image_allowed_tools_preserves_mode_and_restricts_available_tools() {
        for mode in ["auto", "required"] {
            for mixed in [false, true] {
                let mut allowed = vec![json!({"type": "image_generation"})];
                if mixed {
                    allowed.push(json!({"type": "function", "name": "lookup"}));
                }
                let request = json!({
                    "input": "Draw a cat",
                    "tools": [
                        {"type": "web_search"}, {"type": "image_generation"},
                        {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
                    ],
                    "tool_choice": {"type": "allowed_tools", "mode": mode, "tools": allowed}
                });
                let converted = build_standard_request_body(
                    &request,
                    "openai:responses",
                    "grok-4.6",
                    "xai",
                    "openai:responses",
                    "/v1/responses",
                    true,
                    None,
                    None,
                )
                .unwrap();
                if mixed {
                    assert_eq!(
                        converted["tool_choice"],
                        json!({
                            "type": "allowed_tools", "mode": mode,
                            "tools": [{"type": "function", "name": "lookup"}]
                        })
                    );
                    assert_eq!(converted["tools"].as_array().unwrap().len(), 3);
                } else {
                    assert_eq!(converted["tool_choice"], mode);
                    assert_eq!(converted["tools"], json!([{"type": "image_generation"}]));
                }
            }
        }
    }

    #[test]
    fn xai_responses_preserves_requested_encrypted_reasoning_and_replayed_input() {
        let reasoning = json!({"type": "reasoning", "id": "550e8400-e29b-41d4-a716-446655440000", "summary": [], "encrypted_content": "opaque-xai-state"});
        let request = json!({
            "input": [reasoning.clone(), {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Previous answer"}]}, {"role": "user", "content": "Continue"}],
            "include": ["reasoning.encrypted_content"], "store": false
        });
        let converted = build_standard_request_body(
            &request,
            "openai:responses",
            "grok-4.6",
            "xai",
            "openai:responses",
            "/v1/responses",
            true,
            None,
            None,
        )
        .unwrap();
        assert_eq!(converted["include"], request["include"]);
        assert_eq!(converted["input"][0], reasoning);
        assert_eq!(converted["store"], false);
    }

    #[test]
    fn xai_standard_conversion_strips_unsupported_responses_fields() {
        let request = json!({
            "model": "source-model",
            "messages": [{"role": "user", "content": "Hello xAI"}],
            "max_tokens": 128,
            "stop": ["END"],
            "stream_options": {"include_usage": true},
            "metadata": {"user_id": "claude-session"},
            "web_search_options": {"search_context_size": "high"}
        });
        let converted = build_standard_request_body(
            &request,
            "openai:chat",
            "grok-4.6",
            "xai",
            "openai:responses",
            "/v1/chat/completions",
            true,
            None,
            None,
        )
        .expect("chat should convert onto xAI Responses");

        assert_eq!(converted["model"], "grok-4.6");
        assert!(converted.get("stop").is_none());
        assert!(converted.get("stream_options").is_none());
        assert!(converted.get("previous_response_id").is_none());
        assert!(converted.get("metadata").is_none());
        assert!(converted.get("input").is_some() || converted.get("messages").is_none());
        assert_eq!(converted["max_output_tokens"], 128);
        assert_eq!(converted["tools"][0]["type"], "web_search");
    }

    #[test]
    fn xai_standard_conversion_covers_claude_and_gemini_clients() {
        let claude = json!({
            "model": "claude-sonnet",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Hello xAI"}],
            "metadata": {
                "user_id": "{\"device_id\":\"dev-1\",\"account_uuid\":\"acct-1\",\"session_id\":\"sess-1\"}"
            },
            "tools": [
                {"type": "web_search_20250305", "name": "web_search"},
                {
                    "name": "lookup",
                    "description": "Look something up",
                    "input_schema": {"type": "object", "properties": {}}
                }
            ],
            "tool_choice": {"type": "tool", "name": "web_search"}
        });
        let converted = build_standard_request_body(
            &claude,
            "claude:messages",
            "grok-4.6",
            "xai",
            "openai:responses",
            "/v1/messages",
            true,
            None,
            None,
        )
        .expect("claude should convert onto xAI Responses");
        assert_eq!(converted["model"], "grok-4.6");
        assert!(converted.get("metadata").is_none());
        assert!(converted.get("context_management").is_none());
        assert!(converted
            .get("include")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .any(|item| item == "reasoning.encrypted_content"));
        assert!(converted["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|tool| tool["type"] == "web_search"));
        assert_eq!(converted["tool_choice"]["type"], "allowed_tools");
        assert!(converted.get("input").is_some());

        let gemini = json!({
            "model": "gemini-2.5-pro",
            "contents": [{
                "role": "user",
                "parts": [{"text": "Hello xAI"}]
            }],
            "tools": [{"googleSearch": {}}]
        });
        let converted = build_standard_request_body(
            &gemini,
            "gemini:generate_content",
            "grok-4.6",
            "xai",
            "openai:responses",
            "/v1beta/models/gemini-2.5-pro:generateContent",
            false,
            None,
            None,
        )
        .expect("gemini should convert onto xAI Responses");
        assert_eq!(converted["model"], "grok-4.6");
        assert_eq!(converted["tools"][0]["type"], "web_search");
        assert!(converted.get("input").is_some());

        let same_format = json!({
            "model": "grok-4.6",
            "input": "hello",
            "previous_response_id": "resp_123",
            "stop": ["END"],
            "metadata": {"user_id": "claude-session"}
        });
        let converted = build_standard_request_body(
            &same_format,
            "openai:responses",
            "grok-4.6",
            "xai",
            "openai:responses",
            "/v1/responses",
            true,
            None,
            None,
        )
        .expect("same-format xAI Responses should sanitize in place");
        assert!(converted.get("previous_response_id").is_none());
        assert!(converted.get("stop").is_none());
        assert!(converted.get("metadata").is_none());
    }

    #[test]
    fn duplex_claude_to_responses_handles_model_gating_mixed_tool_results_and_file_url() {
        let request = json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 512,
            "temperature": 0.7,
            "top_p": 0.9,
            "system": [{"type": "text", "text": "Be concise", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "check", "cache_control": {"type": "ephemeral"}}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "fetch", "input": {"url": "https://a.test"}}]},
                {"role": "user", "content": [
                    {"type": "text", "text": "lead text"},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                        {"type": "text", "text": "ok"},
                        {"type": "document", "source": {"type": "url", "url": "https://a.test/doc.pdf"}}
                    ]}
                ]}
            ],
            "tools": [{"name": "fetch", "description": "Fetch URL", "input_schema": {"type": "object", "properties": {"url": {"type": "string"}}}}]
        });

        let gpt4o = build_standard_request_body(
            &request,
            "claude:messages",
            "gpt-4o",
            "openai",
            "openai:responses",
            "/v1/messages",
            true,
            None,
            None,
        )
        .expect("claude -> gpt-4o responses");
        assert!(gpt4o.get("reasoning").is_none());
        assert!(gpt4o.get("include").is_none());
        assert!(gpt4o.get("text").is_none());
        assert_eq!(gpt4o["temperature"], 0.7);
        assert_eq!(gpt4o["top_p"], 0.9);
        assert!(!gpt4o["input"].to_string().contains("cache_control"));
        let input = gpt4o["input"].as_array().expect("input array");
        let fco_idx = input
            .iter()
            .position(|item| item["type"] == "function_call_output")
            .expect("function_call_output");
        let trailing_user_idx = input
            .iter()
            .rposition(|item| item["type"] == "message" && item["role"] == "user")
            .expect("trailing user message");
        assert!(
            fco_idx < trailing_user_idx,
            "function_call_output must precede deferred user text and media"
        );
        let trailing_str = input[trailing_user_idx].to_string();
        assert!(trailing_str.contains("lead text"));
        assert!(trailing_str.contains("\"file_url\":\"https://a.test/doc.pdf\""));

        let mut thinking_req = request.clone();
        thinking_req["thinking"] = json!({"type": "enabled", "budget_tokens": 12000});
        let gpt5 = build_standard_request_body(
            &thinking_req,
            "claude:messages",
            "gpt-5.4",
            "openai",
            "openai:responses",
            "/v1/messages",
            true,
            None,
            None,
        )
        .expect("claude -> gpt-5.4 responses");
        assert!(gpt5.get("temperature").is_none());
        assert!(gpt5.get("top_p").is_none());
        assert_eq!(gpt5["reasoning"]["effort"], "high");
        assert_eq!(gpt5["text"]["verbosity"], "medium");
        assert!(gpt5["include"]
            .as_array()
            .expect("include")
            .iter()
            .any(|v| v == "reasoning.encrypted_content"));

        let mut disabled_thinking = request;
        disabled_thinking["thinking"] = json!({"type": "disabled"});
        let gpt5_no_think = build_standard_request_body(
            &disabled_thinking,
            "claude:messages",
            "gpt-5.4",
            "openai",
            "openai:responses",
            "/v1/messages",
            true,
            None,
            None,
        )
        .expect("claude -> gpt-5.4 disabled thinking");
        assert!(gpt5_no_think.get("reasoning").is_none());
        assert!(gpt5_no_think.get("include").is_none());
    }

    #[test]
    fn duplex_claude_to_chat_reorders_tool_results_after_assistant_tool_calls_and_sanitizes() {
        let request = json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "temperature": 0.5,
            "top_p": 0.8,
            "top_k": 40,
            "stop_sequences": ["", "END", "S2", "S3", "S4", "S5"],
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "ping", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "text", "text": "afterwards"},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "pong"}
                ]}
            ],
            "tools": [{"name": "ping", "input_schema": {"type": "object", "properties": {}}}]
        });

        let chat = build_standard_request_body(
            &request,
            "claude:messages",
            "gpt-5.4",
            "openai",
            "openai:chat",
            "/v1/messages",
            false,
            None,
            None,
        )
        .expect("claude -> gpt-5.4 chat");
        assert!(chat.get("top_k").is_none());
        assert!(chat.get("temperature").is_none());
        assert!(chat.get("top_p").is_none());
        assert_eq!(chat["stop"], json!(["END", "S2", "S3", "S4"]));
        let msgs = chat["messages"].as_array().expect("messages");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[2]["tool_call_id"], "toolu_1");
        assert_eq!(msgs[3]["role"], "user");
        assert_eq!(msgs[3]["content"], "afterwards");
    }

    #[test]
    fn duplex_responses_and_chat_to_claude_sanitize_metadata_thinking_system_and_tools() {
        let responses_req = json!({
            "model": "gpt-5.4",
            "max_output_tokens": 1500,
            "reasoning": {"effort": "high"},
            "metadata": {"user_id": "u_42", "extra_key": "must_strip"},
            "text": {"format": {"type": "json_object"}},
            "parallel_tool_calls": false,
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Act as helper."}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "unsigned openai thought"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello"}]},
                {"type": "message", "role": "user", "content": [
                    {"type": "input_image", "file_id": "file_abc123"}
                ]}
            ]
        });

        let claude = build_standard_request_body(
            &responses_req,
            "openai:responses",
            "claude-3-5-sonnet-20241022",
            "anthropic",
            "claude:messages",
            "/v1/responses",
            true,
            None,
            None,
        )
        .expect("responses -> claude");
        assert!(claude.get("tool_choice").is_none());
        assert_eq!(claude["metadata"], json!({"user_id": "u_42"}));
        assert_eq!(claude["thinking"]["type"], "enabled");
        assert_eq!(claude["thinking"]["budget_tokens"], 1024);
        assert!(claude
            .get("output_config")
            .and_then(|v| v.get("effort"))
            .is_none());
        let sys = claude["system"].to_string();
        assert!(sys.contains("Act as helper."));
        assert!(sys.to_ascii_lowercase().contains("json"));
        let msgs_str = claude["messages"].to_string();
        assert!(!msgs_str.contains("unsigned openai thought"));
        assert!(msgs_str.contains("[Image: file_abc123]"));

        // Forced tool_choice disables thinking on Claude
        let forced_req = json!({
            "model": "gpt-5.4",
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "call it"}],
            "tools": [{"type": "function", "function": {"name": "go", "parameters": {"type": "object", "properties": {}}}}],
            "tool_choice": "required"
        });
        let claude_forced = build_standard_request_body(
            &forced_req,
            "openai:chat",
            "claude-sonnet-4-5",
            "anthropic",
            "claude:messages",
            "/v1/chat/completions",
            false,
            None,
            None,
        )
        .expect("chat forced tool -> claude");
        assert_eq!(claude_forced["thinking"]["type"], "disabled");
        assert_eq!(claude_forced["tool_choice"]["type"], "any");
    }

    #[test]
    fn duplex_streaming_sse_fixes_all_four_directions() {
        use crate::formats::shared::sse_framing::parse_sse_events;
        use crate::formats::shared::stream_core::StreamingStandardFormatMatrix;

        // 1. Claude -> Responses: zero-arg tool_use emits "{}" and error wraps response.failed
        let ctx = json!({"provider_api_format": "claude:messages", "client_api_format": "openai:responses"});
        let mut matrix = StreamingStandardFormatMatrix::default();
        let mut out = Vec::new();
        for (ev, data) in [
            (
                "message_start",
                json!({"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[],"usage":{"input_tokens":10,"output_tokens":0}}}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_0","name":"ping","input":{}}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":0}),
            ),
            (
                "message_delta",
                json!({"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":5}}),
            ),
            ("message_stop", json!({"type":"message_stop"})),
        ] {
            out.extend(
                matrix
                    .transform_event(&ctx, Some(ev), &data.to_string())
                    .unwrap(),
            );
        }
        out.extend(matrix.finish(&ctx).unwrap());
        let events: Vec<Value> = parse_sse_events(&out)
            .unwrap()
            .into_iter()
            .map(|r| serde_json::from_str(&r.data).unwrap())
            .collect();
        let args_done = events
            .iter()
            .find(|e| e["type"] == "response.function_call_arguments.done")
            .expect("args done");
        assert_eq!(args_done["arguments"], "{}");
        let completed = events
            .iter()
            .find(|e| e["type"] == "response.completed")
            .expect("completed");
        assert_eq!(completed["response"]["output"][0]["arguments"], "{}");

        // 2. Claude -> Chat: role only on first chunk, no trailing \n\n on ReasoningSummaryDone, zero-arg tool "{}"
        let ctx_chat =
            json!({"provider_api_format": "claude:messages", "client_api_format": "openai:chat"});
        let mut matrix_chat = StreamingStandardFormatMatrix::default();
        let mut out_chat = Vec::new();
        for (ev, data) in [
            (
                "message_start",
                json!({"type":"message_start","message":{"id":"msg_2","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[],"usage":{"input_tokens":10,"output_tokens":0}}}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"step 1"}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":0}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"hi"}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":1}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_z","name":"ping","input":{}}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":2}),
            ),
            (
                "message_delta",
                json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}),
            ),
            ("message_stop", json!({"type":"message_stop"})),
        ] {
            out_chat.extend(
                matrix_chat
                    .transform_event(&ctx_chat, Some(ev), &data.to_string())
                    .unwrap(),
            );
        }
        out_chat.extend(matrix_chat.finish(&ctx_chat).unwrap());
        let chat_chunks: Vec<Value> = parse_sse_events(&out_chat)
            .unwrap()
            .into_iter()
            .filter(|r| r.data != "[DONE]")
            .map(|r| serde_json::from_str(&r.data).unwrap())
            .collect();
        let role_count = chat_chunks
            .iter()
            .filter(|c| c["choices"][0]["delta"].get("role").is_some())
            .count();
        assert_eq!(
            role_count, 1,
            "role: assistant must appear only on the first chunk"
        );
        let reasoning_joined: String = chat_chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        assert_eq!(
            reasoning_joined, "step 1",
            "no trailing \\n\\n after reasoning"
        );
        assert!(chat_chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == "{}"));
        assert!(chat_chunks
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "tool_calls"));

        // 3. Responses -> Claude: item.id + call_id dual key, no .done args duplication, tool_use stop_reason
        let ctx_rc = json!({"provider_api_format": "openai:responses", "client_api_format": "claude:messages"});
        let mut matrix_rc = StreamingStandardFormatMatrix::default();
        let mut out_rc = Vec::new();
        for (ev, data) in [
            (
                "response.created",
                json!({"type":"response.created","response":{"id":"resp_1","model":"gpt-5.4","status":"in_progress","output":[]}}),
            ),
            (
                "response.output_item.added",
                json!({"type":"response.output_item.added","output_index":0,"item":{"id":"fc_item_1","type":"function_call","call_id":"call_abc","name":"lookup","arguments":"","status":"in_progress"}}),
            ),
            (
                "response.function_call_arguments.delta",
                json!({"type":"response.function_call_arguments.delta","item_id":"fc_item_1","delta":"{\"q\":\"rs\"}"}),
            ),
            (
                "response.function_call_arguments.done",
                json!({"type":"response.function_call_arguments.done","item_id":"fc_item_1","arguments":"{\"q\":\"rs\",\"extra\":1}"}),
            ),
            (
                "response.completed",
                json!({"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.4","status":"completed","output":[{"id":"fc_item_1","type":"function_call","call_id":"call_abc","name":"lookup","arguments":"{\"q\":\"rs\"}"}],"usage":{"input_tokens":10,"output_tokens":5,"output_tokens_details":{"reasoning_tokens":2}}}}),
            ),
        ] {
            out_rc.extend(
                matrix_rc
                    .transform_event(&ctx_rc, Some(ev), &data.to_string())
                    .unwrap(),
            );
        }
        out_rc.extend(matrix_rc.finish(&ctx_rc).unwrap());
        let claude_events: Vec<Value> = parse_sse_events(&out_rc)
            .unwrap()
            .into_iter()
            .map(|r| serde_json::from_str(&r.data).unwrap())
            .collect();
        let partial_json: String = claude_events
            .iter()
            .filter_map(|e| e["delta"]["partial_json"].as_str())
            .collect();
        assert_eq!(
            partial_json, "{\"q\":\"rs\"}",
            "must not concatenate .done args onto streamed deltas"
        );
        let msg_delta = claude_events
            .iter()
            .find(|e| e["type"] == "message_delta")
            .expect("message_delta");
        assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
    }

    #[test]
    fn duplex_sync_response_and_sync_to_stream_fixes() {
        use crate::formats::registry::{convert_response, FormatContext};
        use crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream;

        // 1. Claude refusal -> Responses incomplete content_filter + sync_to_stream
        let claude_refusal = json!({
            "id": "msg_ref_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "Cannot assist."}],
            "stop_reason": "refusal",
            "stop_sequence": null,
            "usage": {"input_tokens": 10, "output_tokens": 4}
        });
        let resp = convert_response(
            "claude:messages",
            "openai:responses",
            &claude_refusal,
            &FormatContext::default(),
        )
        .expect("claude refusal -> responses");
        assert_eq!(resp["status"], "incomplete");
        assert_eq!(resp["incomplete_details"]["reason"], "content_filter");
        let bridged = maybe_bridge_standard_sync_json_to_stream(
            &claude_refusal,
            "claude:messages",
            "openai:responses",
            None,
        )
        .unwrap()
        .expect("bridged");
        assert_eq!(
            bridged
                .terminal_summary
                .as_ref()
                .and_then(|s| s.finish_reason.as_deref()),
            Some("content_filter")
        );

        // 2. Responses empty reasoning (summary: []) passes strict conversion to Claude
        let resp_empty_reasoning = json!({
            "id": "resp_r_1",
            "object": "response",
            "status": "completed",
            "model": "gpt-5.4",
            "output": [
                {"type": "reasoning", "id": "rs_1", "summary": []},
                {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "42", "annotations": []}]}
            ],
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
        });
        let claude_out = convert_response(
            "openai:responses",
            "claude:messages",
            &resp_empty_reasoning,
            &FormatContext::default().with_strict_format_conversion(true),
        )
        .expect("empty reasoning should not fail strict conversion");
        assert_eq!(claude_out["content"][0]["text"], "42");
        assert_eq!(claude_out["stop_sequence"], Value::Null);

        // 3. Responses incomplete with tool_use keeps max_tokens instead of tool_use
        let resp_incomplete_tool = json!({
            "id": "resp_inc_1",
            "object": "response",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "model": "gpt-5.4",
            "output": [{"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": "{}"}],
            "usage": {"input_tokens": 10, "output_tokens": 100}
        });
        let claude_inc = convert_response(
            "openai:responses",
            "claude:messages",
            &resp_incomplete_tool,
            &FormatContext::default(),
        )
        .expect("incomplete responses -> claude");
        assert_eq!(claude_inc["stop_reason"], "max_tokens");

        // 4. Chat stop + tool_calls -> Claude stop_reason: tool_use
        let chat_tool_stop = json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        });
        let claude_from_chat = convert_response(
            "openai:chat",
            "claude:messages",
            &chat_tool_stop,
            &FormatContext::default(),
        )
        .expect("chat stop+tool_calls -> claude");
        assert_eq!(claude_from_chat["stop_reason"], "tool_use");
        assert_eq!(claude_from_chat["stop_sequence"], Value::Null);
    }

    #[test]
    fn duplex_magpie_parity_tool_pairing_and_interleaved_stream_items() {
        use crate::formats::shared::sse_framing::parse_sse_events;
        use crate::formats::shared::stream_core::StreamingStandardFormatMatrix;

        // 1. Claude -> Chat: unanswered tool_use gets synthetic tool message; orphan tool_result becomes user text
        let broken_claude_req = json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_unanswered", "name": "lookup", "input": {}}
                ]},
                {"role": "user", "content": "never mind"},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_orphan", "content": "stale output"}
                ]}
            ]
        });
        let chat = build_standard_request_body(
            &broken_claude_req,
            "claude:messages",
            "gpt-4o",
            "openai",
            "openai:chat",
            "/v1/messages",
            false,
            None,
            None,
        )
        .expect("broken claude -> chat repaired");
        let msgs = chat["messages"].as_array().expect("messages");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[2]["tool_call_id"], "toolu_unanswered");
        assert!(
            msgs.iter().filter(|m| m["role"] == "tool").count() == 1,
            "orphan tool_result must be converted to user text, not kept as role:tool"
        );
        assert!(msgs.last().unwrap().to_string().contains("stale output"));

        // 2. Claude -> Responses: unanswered function_call gets synthetic output; orphan output becomes user message
        let resp_req = build_standard_request_body(
            &broken_claude_req,
            "claude:messages",
            "gpt-5.4",
            "openai",
            "openai:responses",
            "/v1/messages",
            true,
            None,
            None,
        )
        .expect("broken claude -> responses repaired");
        let input = resp_req["input"].as_array().expect("input");
        assert!(
            input
                .iter()
                .any(|it| it["type"] == "function_call_output"
                    && it["call_id"] == "toolu_unanswered"),
            "missing function_call_output must be synthesized"
        );
        assert!(
            !input
                .iter()
                .any(|it| it["type"] == "function_call_output" && it["call_id"] == "toolu_orphan"),
            "orphan function_call_output must be converted to user message"
        );

        // 3. Claude -> Responses interleaved stream: thinking -> text -> tool_use -> text closes each item cleanly
        let ctx_r = json!({"provider_api_format": "claude:messages", "client_api_format": "openai:responses"});
        let mut matrix_r = StreamingStandardFormatMatrix::default();
        let mut out_r = Vec::new();
        for (ev, data) in [
            (
                "message_start",
                json!({"type":"message_start","message":{"id":"msg_inter","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[],"usage":{"input_tokens":5,"output_tokens":0}}}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":0}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"first"}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":1}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_i","name":"run","input":{}}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":2}),
            ),
            (
                "content_block_start",
                json!({"type":"content_block_start","index":3,"content_block":{"type":"text","text":""}}),
            ),
            (
                "content_block_delta",
                json!({"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"second"}}),
            ),
            (
                "content_block_stop",
                json!({"type":"content_block_stop","index":3}),
            ),
            (
                "message_delta",
                json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":9}}),
            ),
            ("message_stop", json!({"type":"message_stop"})),
        ] {
            out_r.extend(
                matrix_r
                    .transform_event(&ctx_r, Some(ev), &data.to_string())
                    .unwrap(),
            );
        }
        out_r.extend(matrix_r.finish(&ctx_r).unwrap());
        let evs: Vec<Value> = parse_sse_events(&out_r)
            .unwrap()
            .into_iter()
            .map(|r| serde_json::from_str(&r.data).unwrap())
            .collect();
        let completed = evs
            .iter()
            .find(|e| e["type"] == "response.completed")
            .expect("response.completed");
        let output = completed["response"]["output"].as_array().expect("output");
        assert_eq!(
            output.len(),
            4,
            "reasoning + message1 + function_call + message2"
        );
        assert_eq!(output[0]["type"], "reasoning");
        assert_eq!(output[1]["type"], "message");
        assert_eq!(output[1]["content"][0]["text"], "first");
        assert_eq!(output[2]["type"], "function_call");
        assert_eq!(output[3]["type"], "message");
        assert_eq!(output[3]["content"][0]["text"], "second");

        // 4. Responses failed -> Claude SSE emits event: error instead of silent empty success
        let ctx_err = json!({"provider_api_format": "openai:responses", "client_api_format": "claude:messages"});
        let mut matrix_err = StreamingStandardFormatMatrix::default();
        let mut out_err = matrix_err
            .transform_event(
                &ctx_err,
                Some("response.failed"),
                &json!({"type":"response.failed","response":{"id":"resp_f","status":"failed","error":{"code":"server_error","message":"upstream boom"}}}).to_string(),
            )
            .unwrap();
        out_err.extend(matrix_err.finish(&ctx_err).unwrap());
        let err_sse = String::from_utf8(out_err).unwrap();
        assert!(
            err_sse.contains("event: error\n"),
            "Claude client must receive event: error, got: {err_sse}"
        );
        assert!(err_sse.contains("upstream boom"));
    }

    #[test]
    fn duplex_standard_normalize_strips_empty_claude_tool_choice_folds_leading_developer_and_chat_usage_has_created(
    ) {
        let req = json!({
            "model": "claude-sonnet-4-6",
            "instructions": "Base instructions.",
            "metadata": {"user_id": "u_42", "extra": "drop"},
            "tool_choice": "auto",
            "input": [
                {"role": "developer", "content": "Extra developer rule."},
                {"role": "user", "content": "Hello"}
            ]
        });
        let out = crate::formats::shared::standard_normalize::build_cross_format_openai_responses_request_body(
            &req,
            "claude-sonnet-4-6",
            "openai:responses",
            "claude:messages",
            false,
        )
        .expect("normalize should convert responses -> claude");
        assert!(
            out.get("tool_choice").is_none(),
            "tool_choice must be stripped when tools empty: {out}"
        );
        assert_eq!(out["metadata"], json!({"user_id": "u_42"}));
        let sys_str = out["system"].to_string();
        assert!(
            sys_str.contains("Base instructions."),
            "missing instructions: {sys_str}"
        );
        assert!(
            sys_str.contains("Extra developer rule."),
            "leading developer must fold into system: {sys_str}"
        );
        assert!(
            !out["messages"].to_string().contains("system-reminder"),
            "leading developer should not become reminder: {out}"
        );

        let usage_chunk =
            crate::formats::shared::stream_core::common::build_openai_chat_usage_chunk_with_cache(
                "chatcmpl_1",
                "claude-sonnet-4-6",
                10,
                5,
                15,
                0,
                0,
                0,
            );
        assert!(
            usage_chunk
                .get("created")
                .and_then(Value::as_i64)
                .is_some_and(|v| v > 0),
            "usage chunk must include positive created timestamp: {usage_chunk}"
        );
    }
}

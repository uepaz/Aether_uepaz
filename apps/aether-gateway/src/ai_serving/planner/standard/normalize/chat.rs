use serde_json::{json, Value};

use crate::ai_serving::transport::{
    apply_standard_provider_request_body_rules_with_request_headers, body_rules_handle_path,
};
use crate::ai_serving::{
    apply_codex_openai_responses_chat_body_edits,
    apply_openai_responses_compact_special_body_edits,
    build_cross_format_openai_chat_request_body_with_provider_context as surface_build_cross_format_openai_chat_request_body,
    build_local_openai_chat_request_body_with_model_directives as surface_build_local_openai_chat_request_body,
    is_claude_messages_shaped_body_on_openai_chat_endpoint, normalize_api_format_alias,
    GatewayProviderTransportSnapshot,
};

use super::{
    enforce_provider_body_stream_policy, request_requires_body_stream_field,
    validate_final_openai_provider_request,
};

pub(crate) fn build_local_openai_chat_request_body(
    body_json: &Value,
    mapped_model: &str,
    upstream_is_stream: bool,
    force_body_stream_field: bool,
    body_rules: Option<&Value>,
    request_headers: &http::HeaderMap,
    enable_model_directives: bool,
) -> Option<Value> {
    let provider_request_body = surface_build_local_openai_chat_request_body(
        body_json,
        mapped_model,
        upstream_is_stream,
        enable_model_directives,
    )?;
    let mut provider_request_body =
        apply_standard_provider_request_body_rules_with_request_headers(
            provider_request_body,
            body_rules,
            body_json,
            request_headers,
        )?;
    enforce_provider_body_stream_policy(
        &mut provider_request_body,
        "openai:chat",
        upstream_is_stream,
        request_requires_body_stream_field(body_json, force_body_stream_field),
    );
    validate_final_openai_provider_request(
        "openai:chat",
        mapped_model,
        body_json,
        &provider_request_body,
    )?;
    Some(provider_request_body)
}

pub(crate) fn build_local_openai_chat_upstream_url(
    parts: &http::request::Parts,
    transport: &GatewayProviderTransportSnapshot,
) -> Option<String> {
    crate::ai_serving::transport::build_local_openai_chat_upstream_url(transport, parts.uri.query())
}

pub(crate) fn build_cross_format_openai_chat_request_body(
    body_json: &Value,
    mapped_model: &str,
    provider_type: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    force_body_stream_field: bool,
    body_rules: Option<&Value>,
    user_api_key_id: Option<&str>,
    request_headers: &http::HeaderMap,
    enable_model_directives: bool,
    strict_format_conversion: bool,
) -> Option<Value> {
    let provider_request_body = surface_build_cross_format_openai_chat_request_body(
        body_json,
        mapped_model,
        provider_type,
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        user_api_key_id,
        strict_format_conversion,
    )?;
    let mut provider_request_body =
        apply_standard_provider_request_body_rules_with_request_headers(
            provider_request_body,
            body_rules,
            body_json,
            request_headers,
        )?;
    if provider_type.trim().eq_ignore_ascii_case("custom")
        && normalize_api_format_alias(provider_api_format) == "claude:messages"
        && body_json.get("messages").is_some_and(Value::is_array)
        && !is_claude_messages_shaped_body_on_openai_chat_endpoint(body_json)
        && !body_rules_handle_path(body_rules, "cache_control")
    {
        add_claude_chat_cache_breakpoints(&mut provider_request_body);
    }
    apply_codex_openai_responses_chat_body_edits(
        &mut provider_request_body,
        provider_type,
        provider_api_format,
        body_rules,
        user_api_key_id,
    );
    apply_openai_responses_compact_special_body_edits(
        &mut provider_request_body,
        provider_api_format,
    );
    enforce_provider_body_stream_policy(
        &mut provider_request_body,
        provider_api_format,
        upstream_is_stream,
        request_requires_body_stream_field(body_json, force_body_stream_field),
    );
    validate_final_openai_provider_request(
        provider_api_format,
        mapped_model,
        body_json,
        &provider_request_body,
    )?;
    Some(provider_request_body)
}

fn add_claude_chat_cache_breakpoints(body: &mut Value) {
    let Some(body) = body.as_object_mut() else {
        return;
    };
    let has_mark = |block: &Value| block.get("cache_control").is_some();
    if body.contains_key("cache_control")
        || ["system", "tools"]
            .into_iter()
            .filter_map(|key| body.get(key).and_then(Value::as_array))
            .flatten()
            .any(has_mark)
        || body
            .get("messages")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|message| message.get("content").and_then(Value::as_array))
            .flatten()
            .any(has_mark)
    {
        return;
    }

    let system_marked = body
        .get_mut("system")
        .is_some_and(mark_last_cacheable_content);
    if !system_marked {
        if let Some(tool) = body
            .get_mut("tools")
            .and_then(Value::as_array_mut)
            .and_then(|tools| tools.last_mut())
            .and_then(Value::as_object_mut)
        {
            tool.insert("cache_control".into(), json!({"type":"ephemeral"}));
        }
    }

    if let Some(content) = body
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .and_then(|messages| messages.last_mut())
        .and_then(|message| message.get_mut("content"))
    {
        mark_last_cacheable_content(content);
    }
}

fn mark_last_cacheable_content(content: &mut Value) -> bool {
    let mark = json!({"type":"ephemeral"});
    match content {
        Value::String(text) if !text.trim().is_empty() => {
            *content = json!([{"type":"text", "text":text, "cache_control":mark}]);
            true
        }
        Value::Array(blocks) => {
            let block = blocks.iter_mut().rev().find(|block| {
                matches!(
                    block.get("type").and_then(Value::as_str),
                    Some("text" | "image" | "document" | "tool_use" | "tool_result")
                )
            });
            if let Some(block) = block.and_then(Value::as_object_mut) {
                block.insert("cache_control".into(), mark);
                return true;
            }
            false
        }
        _ => false,
    }
}

pub(crate) fn build_cross_format_openai_chat_upstream_url(
    parts: &http::request::Parts,
    transport: &GatewayProviderTransportSnapshot,
    mapped_model: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
) -> Option<String> {
    crate::ai_serving::transport::build_cross_format_openai_chat_upstream_url(
        transport,
        mapped_model,
        provider_api_format,
        upstream_is_stream,
        parts.uri.query(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chat_to_claude(
        body: &Value,
        provider_type: &str,
        stream: bool,
        rules: Option<&Value>,
    ) -> Value {
        build_cross_format_openai_chat_request_body(
            body,
            "claude-sonnet",
            provider_type,
            "claude:messages",
            stream,
            false,
            rules,
            None,
            &http::HeaderMap::new(),
            false,
            false,
        )
        .expect("Chat request should convert to Claude Messages")
    }

    #[test]
    fn chat_to_claude_adds_cache_breakpoints_on_custom_channels() {
        let body = json!({
            "model": "chat-alias",
            "messages": [
                {"role":"system","content":"Stable instructions"},
                {"role":"user","content":"First question"},
                {"role":"assistant","content":"First answer"},
                {"role":"user","content":"Next question"}
            ],
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]
        });
        let mark = json!({"type":"ephemeral"});
        for stream in [false, true] {
            let sent = chat_to_claude(&body, "custom", stream, None);
            assert_eq!(
                sent["system"],
                json!([{"type":"text","text":"Stable instructions","cache_control":mark}])
            );
            assert!(sent["tools"][0].get("cache_control").is_none());
            assert_eq!(sent["messages"][0]["content"], "First question");
            assert_eq!(
                sent["messages"][2]["content"],
                json!([{"type":"text","text":"Next question","cache_control":mark}])
            );
        }
        let mut without_system = body;
        without_system["messages"].as_array_mut().unwrap().remove(0);
        let sent = chat_to_claude(&without_system, "custom", true, None);
        assert_eq!(sent["tools"][0]["cache_control"], mark);
        assert_eq!(sent["messages"][2]["content"][0]["cache_control"], mark);
    }

    #[test]
    fn chat_to_claude_preserves_explicit_cache_policy_and_other_routes() {
        let chat = json!({"model":"chat-alias", "messages":[{"role":"user","content":"Hello"}]});
        let explicit_mark = json!({"type":"ephemeral","ttl":"1h"});
        let rule = json!([{"action":"set","path":"cache_control","value":explicit_mark}]);
        let configured = chat_to_claude(&chat, "custom", false, Some(&rule));
        assert_eq!(configured["cache_control"], explicit_mark);
        assert_eq!(configured["messages"][0]["content"], "Hello");
        let drop_rule = json!([{"action":"drop","path":"cache_control"}]);
        let opted_out = chat_to_claude(&chat, "custom", false, Some(&drop_rule));
        assert!(!opted_out.to_string().contains("cache_control"));

        let marked_system = json!([{"type":"text","text":"Pinned","cache_control":explicit_mark}]);
        let rule = json!([{"action":"set","path":"system","value":marked_system}]);
        let configured = chat_to_claude(&chat, "custom", false, Some(&rule));
        assert_eq!(configured["system"], marked_system);
        assert_eq!(configured["messages"][0]["content"], "Hello");

        let native = json!({
            "model":"chat-alias", "max_tokens":128,
            "messages":[{"role":"user","content":[{"type":"text","text":"Hello","cache_control":explicit_mark}]}],
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}]
        });
        let converted = chat_to_claude(&native, "custom", false, None);
        assert_eq!(
            converted["messages"][0]["content"][0]["cache_control"],
            explicit_mark
        );
        assert!(converted["tools"][0].get("cache_control").is_none());

        for (body, provider) in [
            (&chat, "claude_code"),
            (&chat, "kiro"),
            (&json!({"model":"chat-alias","input":"Hello"}), "custom"),
        ] {
            let sent = chat_to_claude(body, provider, false, None);
            assert!(!sent.to_string().contains("cache_control"));
        }
    }

    #[test]
    fn claude_cache_breakpoint_skips_trailing_thinking_blocks() {
        let mut body = json!({"messages": [{"role":"assistant","content":[
            {"type":"text","text":"Visible output"},
            {"type":"thinking","thinking":"Prior reasoning","signature":"sample"},
            {"type":"redacted_thinking","data":"sample"}
        ]}]});
        add_claude_chat_cache_breakpoints(&mut body);
        let blocks = body["messages"][0]["content"].as_array().unwrap();
        assert_eq!(blocks[0]["cache_control"], json!({"type":"ephemeral"}));
        assert!(blocks[1..]
            .iter()
            .all(|block| block.get("cache_control").is_none()));
    }

    #[test]
    fn antigravity_chat_route_preserves_tool_schema_and_alternate_responses_shape() {
        let schema = json!({"type": "object", "properties": {"mode": {"const": "fast"}}});
        let body = json!({"model": "client", "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "probe", "parameters": schema}}]});
        let responses_body = json!({"model": "client", "input": "hi",
            "tools": [{"type": "function", "name": "probe", "parameters": schema}]});
        for input in [body, responses_body] {
            for provider in ["antigravity", "gemini"] {
                let output = build_cross_format_openai_chat_request_body(
                    &input,
                    "claude-test",
                    provider,
                    "gemini:generate_content",
                    true,
                    false,
                    None,
                    None,
                    &http::HeaderMap::new(),
                    false,
                    false,
                )
                .unwrap();
                let parameters = &output["tools"][0]["functionDeclarations"][0]["parameters"];
                assert_eq!(parameters == &schema, provider == "antigravity");
                assert!(output.get("stream").is_none());
                assert_eq!(output["contents"][0]["parts"][0]["text"], "hi");
            }
        }
    }
}

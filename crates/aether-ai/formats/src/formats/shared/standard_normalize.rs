use std::borrow::Cow;

use aether_ai_formats::convert_request;
use aether_ai_formats::{request_conversion_kind, FormatContext};
use serde_json::{json, Value};

use crate::formats::shared::model_directives::apply_model_directive_overrides_from_request;

fn is_responses_shaped_body_on_chat_endpoint(body_json: &Value) -> bool {
    body_json
        .as_object()
        .is_some_and(|object| !object.contains_key("messages") && object.contains_key("input"))
}

pub fn is_claude_messages_shaped_body_on_openai_chat_endpoint(body_json: &Value) -> bool {
    let Some(request) = body_json.as_object() else {
        return false;
    };
    if !request.contains_key("messages") {
        return false;
    }
    request
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| tools.iter().any(is_claude_native_tool_definition))
        || request
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|messages| messages.iter().any(message_has_claude_tool_block))
}

fn is_claude_native_tool_definition(tool: &Value) -> bool {
    tool.as_object().is_some_and(|tool_object| {
        tool_object.contains_key("input_schema") && !tool_object.contains_key("function")
    })
}

fn message_has_claude_tool_block(message: &Value) -> bool {
    message
        .as_object()
        .and_then(|object| object.get("content"))
        .and_then(Value::as_array)
        .is_some_and(|parts| parts.iter().any(is_claude_tool_content_block))
}

fn is_claude_tool_content_block(part: &Value) -> bool {
    part.as_object()
        .and_then(|object| object.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|block_type| matches!(block_type, "tool_use" | "tool_result"))
}

fn chat_compatible_body_for_openai_chat_endpoint<'a>(
    body_json: &'a Value,
    context: &FormatContext,
) -> Option<Cow<'a, Value>> {
    if is_responses_shaped_body_on_chat_endpoint(body_json) {
        let normalization = FormatContext::default()
            .with_strict_format_conversion(context.strict_format_conversion);
        return convert_request("openai:responses", "openai:chat", body_json, &normalization)
            .ok()
            .map(Cow::Owned);
    }
    Some(Cow::Borrowed(body_json))
}

pub fn build_local_openai_chat_request_body(
    body_json: &Value,
    mapped_model: &str,
    upstream_is_stream: bool,
) -> Option<Value> {
    build_local_openai_chat_request_body_with_model_directives(
        body_json,
        mapped_model,
        upstream_is_stream,
        false,
    )
}

pub fn build_local_openai_chat_request_body_with_model_directives(
    body_json: &Value,
    mapped_model: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
) -> Option<Value> {
    let chat_body =
        chat_compatible_body_for_openai_chat_endpoint(body_json, &FormatContext::default())?;
    let request_body_object = chat_body.as_object()?;
    let mut provider_request_body = serde_json::Map::from_iter(
        request_body_object
            .iter()
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    provider_request_body.insert("model".to_string(), Value::String(mapped_model.to_string()));
    if upstream_is_stream {
        provider_request_body.insert("stream".to_string(), Value::Bool(true));
        match provider_request_body.get_mut("stream_options") {
            Some(Value::Object(stream_options)) => {
                stream_options.insert("include_usage".to_string(), Value::Bool(true));
            }
            _ => {
                provider_request_body.insert(
                    "stream_options".to_string(),
                    json!({
                        "include_usage": true,
                    }),
                );
            }
        }
    }
    let mut provider_request_body = with_model_directive_overrides(
        Value::Object(provider_request_body),
        "openai:chat",
        mapped_model,
        body_json,
        None,
        enable_model_directives,
    );
    let require_body_stream_field = body_json
        .as_object()
        .is_some_and(|object| object.contains_key("stream"));
    crate::formats::shared::request::enforce_request_body_stream_field(
        &mut provider_request_body,
        "openai:chat",
        upstream_is_stream,
        require_body_stream_field,
    );
    Some(provider_request_body)
}

pub fn build_cross_format_openai_chat_request_body(
    body_json: &Value,
    mapped_model: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
) -> Option<Value> {
    build_cross_format_openai_chat_request_body_with_model_directives(
        body_json,
        mapped_model,
        provider_api_format,
        upstream_is_stream,
        false,
    )
}

/// Provider-aware entry point for gateway Chat planners. Keep private schema
/// conversion policy in the format crate while retaining legacy behavior elsewhere.
#[allow(clippy::too_many_arguments)]
pub fn build_cross_format_openai_chat_request_body_with_provider_context(
    body_json: &Value,
    mapped_model: &str,
    provider_type: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
    history_scope: Option<&str>,
    strict_format_conversion: bool,
) -> Option<Value> {
    build_cross_format_request_body_with_provider_context(
        body_json,
        mapped_model,
        "openai:chat",
        provider_type,
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        history_scope,
        strict_format_conversion,
        None,
    )
}

pub fn build_cross_format_openai_chat_request_body_with_model_directives(
    body_json: &Value,
    mapped_model: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
) -> Option<Value> {
    build_chat_cross_format_body(
        body_json,
        mapped_model,
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        false,
    )
}

fn build_chat_cross_format_body(
    body_json: &Value,
    mapped_model: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
    strict_format_conversion: bool,
) -> Option<Value> {
    build_cross_format_request_body_with_provider_context(
        body_json,
        mapped_model,
        "openai:chat",
        "",
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        None,
        strict_format_conversion,
        None,
    )
}

pub fn build_local_openai_responses_request_body(
    body_json: &Value,
    mapped_model: &str,
    require_streaming: bool,
) -> Option<Value> {
    build_local_openai_responses_request_body_with_model_directives(
        body_json,
        mapped_model,
        require_streaming,
        false,
    )
}

pub fn build_local_openai_responses_request_body_with_model_directives(
    body_json: &Value,
    mapped_model: &str,
    require_streaming: bool,
    enable_model_directives: bool,
) -> Option<Value> {
    let request_body_object = body_json.as_object()?;
    let mut provider_request_body = serde_json::Map::from_iter(
        request_body_object
            .iter()
            .map(|(key, value)| (key.clone(), value.clone())),
    );
    provider_request_body.insert("model".to_string(), Value::String(mapped_model.to_string()));
    if require_streaming {
        provider_request_body.insert("stream".to_string(), Value::Bool(true));
    }
    let mut provider_request_body = with_model_directive_overrides(
        Value::Object(provider_request_body),
        "openai:responses",
        mapped_model,
        body_json,
        None,
        enable_model_directives,
    );
    let require_body_stream_field = body_json
        .as_object()
        .is_some_and(|object| object.contains_key("stream"));
    crate::formats::shared::request::enforce_request_body_stream_field(
        &mut provider_request_body,
        "openai:responses",
        require_streaming,
        require_body_stream_field,
    );
    Some(provider_request_body)
}

pub fn build_cross_format_openai_responses_request_body(
    body_json: &Value,
    mapped_model: &str,
    client_api_format: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
) -> Option<Value> {
    build_cross_format_openai_responses_request_body_with_model_directives(
        body_json,
        mapped_model,
        client_api_format,
        provider_api_format,
        upstream_is_stream,
        false,
    )
}

pub fn build_cross_format_openai_responses_request_body_with_model_directives(
    body_json: &Value,
    mapped_model: &str,
    client_api_format: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
) -> Option<Value> {
    build_cross_format_openai_responses_request_body_with_model_directives_and_history_scope(
        body_json,
        mapped_model,
        client_api_format,
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        None,
    )
}

/// Provider-aware Responses entry point; preserve history scoping and defer
/// private tool schema lowering without exposing provider policy to the gateway.
#[allow(clippy::too_many_arguments)]
pub fn build_cross_format_openai_responses_request_body_with_provider_context(
    body_json: &Value,
    mapped_model: &str,
    client_api_format: &str,
    provider_type: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
    history_scope: Option<&str>,
    strict_format_conversion: bool,
) -> Option<Value> {
    build_cross_format_request_body_with_provider_context(
        body_json,
        mapped_model,
        client_api_format,
        provider_type,
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        history_scope,
        strict_format_conversion,
        None,
    )
}

pub fn build_cross_format_openai_responses_request_body_with_model_directives_and_history_scope(
    body_json: &Value,
    mapped_model: &str,
    client_api_format: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
    history_scope: Option<&str>,
) -> Option<Value> {
    build_responses_cross_format_body(
        body_json,
        mapped_model,
        client_api_format,
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        history_scope,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_responses_cross_format_body(
    body_json: &Value,
    mapped_model: &str,
    client_api_format: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
    history_scope: Option<&str>,
    strict_format_conversion: bool,
) -> Option<Value> {
    build_cross_format_request_body_with_provider_context(
        body_json,
        mapped_model,
        client_api_format,
        "",
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        history_scope,
        strict_format_conversion,
        None,
    )
}

/// Convert once with the provider profile. Body rules are only inspected to
/// avoid automatic schema lowering on administrator-owned paths; the caller
/// still executes its rules and provider finalization exactly once.
#[allow(clippy::too_many_arguments)]
pub fn build_cross_format_request_body_with_provider_context(
    body_json: &Value,
    mapped_model: &str,
    client_api_format: &str,
    provider_type: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
    history_scope: Option<&str>,
    strict_format_conversion: bool,
    body_rules: Option<&Value>,
) -> Option<Value> {
    build_cross_format_request_body_with_provider_context_inner(
        body_json,
        mapped_model,
        client_api_format,
        provider_type,
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        history_scope,
        strict_format_conversion,
        body_rules,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_cross_format_request_body_with_provider_context_deferring_claude_cache(
    body_json: &Value,
    mapped_model: &str,
    client_api_format: &str,
    provider_type: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
    history_scope: Option<&str>,
    strict_format_conversion: bool,
    body_rules: Option<&Value>,
) -> Option<Value> {
    build_cross_format_request_body_with_provider_context_inner(
        body_json,
        mapped_model,
        client_api_format,
        provider_type,
        provider_api_format,
        upstream_is_stream,
        enable_model_directives,
        history_scope,
        strict_format_conversion,
        body_rules,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_cross_format_request_body_with_provider_context_inner(
    body_json: &Value,
    mapped_model: &str,
    client_api_format: &str,
    provider_type: &str,
    provider_api_format: &str,
    upstream_is_stream: bool,
    enable_model_directives: bool,
    history_scope: Option<&str>,
    strict_format_conversion: bool,
    body_rules: Option<&Value>,
    skip_automatic_claude_cache: bool,
) -> Option<Value> {
    request_conversion_kind(client_api_format, provider_api_format)?;
    let mut ctx = FormatContext::default().with_strict_format_conversion(strict_format_conversion);
    if let Some(scope) = history_scope {
        ctx = ctx.with_history_scope(scope);
    }
    let ctx = ctx
        .with_mapped_model(mapped_model)
        .with_upstream_stream(upstream_is_stream)
        .with_skip_automatic_claude_cache(skip_automatic_claude_cache);
    let mut provider_request_body = super::standard_matrix::convert_standard_request_body(
        body_json,
        client_api_format,
        provider_type,
        provider_api_format,
        &ctx,
        crate::OpenAiResponsesReasoningReplayPolicy::OpenAiItemIds,
    )?;
    super::standard_matrix::strip_openai_responses_input_content_cache_control(
        &mut provider_request_body,
        provider_api_format,
    );
    super::standard_matrix::finalize_outbound_cross_format_request_body(
        &mut provider_request_body,
        client_api_format,
        provider_api_format,
        strict_format_conversion,
    );
    super::standard_matrix::apply_restricted_gemini_tool_schema_policy(
        &mut provider_request_body,
        provider_type,
        provider_api_format,
        mapped_model,
        strict_format_conversion,
        body_rules,
    )?;
    let mut provider_request_body = with_model_directive_overrides(
        provider_request_body,
        provider_api_format,
        mapped_model,
        body_json,
        None,
        enable_model_directives,
    );
    let require_body_stream_field = body_json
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

fn with_model_directive_overrides(
    mut provider_request_body: Value,
    provider_api_format: &str,
    provider_model: &str,
    request_body: &Value,
    request_path: Option<&str>,
    enable_model_directives: bool,
) -> Value {
    if enable_model_directives {
        apply_model_directive_overrides_from_request(
            &mut provider_request_body,
            provider_api_format,
            provider_model,
            request_body,
            request_path,
        );
    }
    provider_request_body
}

#[cfg(test)]
mod tests {
    use super::build_local_openai_responses_request_body;
    use super::{
        build_cross_format_openai_chat_request_body_with_model_directives,
        build_cross_format_openai_responses_request_body, build_local_openai_chat_request_body,
        build_local_openai_chat_request_body_with_model_directives,
        build_local_openai_responses_request_body_with_model_directives,
    };
    use serde_json::{json, Value};

    #[test]
    fn responses_planner_entry_matches_direct_standard_conversion() {
        let fixtures = [
            (
                "openai:responses",
                "claude:messages",
                "claude-sonnet-4",
                json!({
                    "model":"source", "input":[{"role":"user","content":"first question"},{"role":"developer","content":"later instruction"}]
                }),
            ),
            (
                "openai:responses",
                "claude:messages",
                "claude-sonnet-4",
                json!({
                    "model":"source", "input":[{"role":"user","content":"hi"}],
                    "max_output_tokens":3000, "reasoning":{"effort":"high"},
                    "text":{"format":{"type":"json_schema","name":"answer","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}}
                }),
            ),
            (
                "claude:messages",
                "openai:responses",
                "gpt-5",
                json!({
                    "model":"source", "system":"Keep instructions", "messages":[{"role":"user","content":"hi"}],
                    "max_tokens":100
                }),
            ),
            (
                "gemini:generate_content",
                "openai:responses",
                "gpt-5",
                json!({
                    "contents":[{"role":"user","parts":[{"text":"hi"}]}],
                    "generationConfig":{"maxOutputTokens":3000,"thinkingConfig":{"thinkingBudget":1536}}
                }),
            ),
        ];
        for (source, target, model, input) in fixtures {
            let actual =
                super::build_cross_format_openai_responses_request_body_with_provider_context(
                    &input,
                    model,
                    source,
                    "custom",
                    target,
                    false,
                    false,
                    Some("direct-response-seam"),
                    false,
                )
                .expect("planner entry should convert");
            let expected = super::super::standard_matrix::build_standard_request_body(
                &input,
                source,
                model,
                "custom",
                target,
                "",
                false,
                None,
                Some("direct-response-seam"),
            )
            .expect("standard conversion should convert");
            assert_eq!(actual, expected, "{source} -> {target}");
        }
    }

    #[test]
    fn provider_context_keeps_later_responses_instructions_in_message_order() {
        let input = json!({"model":"client","input":[
            {"role":"user","content":"first question"},
            {"role":"developer","content":"later instruction"}
        ]});
        for provider in ["custom", "gemini", "antigravity"] {
            for target in ["claude:messages", "gemini:generate_content"] {
                let converted =
                    super::build_cross_format_openai_responses_request_body_with_provider_context(
                        &input,
                        "claude-test",
                        "openai:responses",
                        provider,
                        target,
                        false,
                        false,
                        None,
                        false,
                    )
                    .unwrap();
                assert!(converted.get("system").is_none());
                assert!(converted.get("systemInstruction").is_none());
                let text = converted.to_string();
                assert!(
                    text.find("first question").unwrap() < text.find("later instruction").unwrap()
                );
            }
        }
    }

    #[test]
    fn provider_context_schema_policy_honors_nested_rules_before_strict_lowering() {
        let input = json!({"model":"client","input":"hi","tools":[{"type":"function","name":"echo",
            "parameters":{"type":"object","properties":{"payload":{"type":"object","additionalProperties":true}}}}]});
        let rule = json!([{"action":"set","path":"tools[0].functionDeclarations[0].parameters.properties.payload",
            "value":{"type":"string","description":"administrator"}}]);
        let build = |provider, strict, rules| {
            super::build_cross_format_request_body_with_provider_context(
                &input,
                "gemini-2.5-pro",
                "openai:responses",
                provider,
                "gemini:generate_content",
                false,
                false,
                None,
                strict,
                rules,
            )
        };
        let lowered = build("antigravity", false, None).unwrap();
        assert_eq!(
            lowered["tools"][0]["functionDeclarations"][0]["parameters"]["properties"]["payload"]
                ["type"],
            "string"
        );
        assert!(build("antigravity", true, None).is_none());
        let managed = build("antigravity", true, Some(&rule)).unwrap();
        // Preparation observes administrator ownership; the gateway executes the rule later.
        assert_eq!(
            managed["tools"][0]["functionDeclarations"][0]["parameters"]["properties"]["payload"]
                ["type"],
            "object"
        );
        let ordinary = build("gemini", true, None).unwrap();
        assert_eq!(
            ordinary["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"],
            input["tools"][0]["parameters"]
        );
    }

    #[test]
    fn direct_provider_context_preserves_namespace_choice_and_history_pairing() {
        let input = json!({"model":"client", "input":[
            {"role":"user","content":"lookup"},
            {"type":"function_call","call_id":"call_lookup","namespace":"ops","name":"lookup","arguments":"{}"},
            {"type":"function_call_output","call_id":"call_lookup","output":"found"}
        ],"tools":[
            {"type":"namespace","name":"ops","description":"Operations","tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"key":{"type":"string"}}}}]},
            {"type":"namespace","name":"net","description":"Network","tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"key":{"type":"string"}}}}]}
        ],"tool_choice":{"type":"function","namespace":"ops","name":"lookup"}});
        for source in ["openai:responses"] {
            for (provider, target, model) in [
                ("custom", "claude:messages", "claude-sonnet-4"),
                ("gemini", "gemini:generate_content", "gemini-2.5-pro"),
                ("antigravity", "gemini:generate_content", "gemini-2.5-pro"),
            ] {
                let converted =
                    super::build_cross_format_openai_responses_request_body_with_provider_context(
                        &input,
                        model,
                        source,
                        provider,
                        target,
                        false,
                        false,
                        Some("namespace-direct-seam"),
                        false,
                    )
                    .unwrap_or_else(|| panic!("namespaced history must remain representable: {source} -> {target} ({provider})"));
                if target == "claude:messages" {
                    assert_eq!(converted["tool_choice"]["name"], "ops__lookup");
                    assert_eq!(converted["tools"][0]["name"], "ops__lookup");
                    assert_eq!(
                        converted["messages"][1]["content"][0]["name"],
                        "ops__lookup"
                    );
                    assert_eq!(
                        converted["messages"][1]["content"][0]["id"],
                        converted["messages"][2]["content"][0]["tool_use_id"]
                    );
                } else {
                    assert_eq!(
                        converted["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
                        "ops__lookup"
                    );
                    assert_eq!(
                        converted["tools"][0]["functionDeclarations"][0]["name"],
                        "ops__lookup"
                    );
                    assert_eq!(
                        converted["contents"][1]["parts"][0]["functionCall"]["name"],
                        "ops__lookup"
                    );
                    assert_eq!(
                        converted["contents"][1]["parts"][0]["functionCall"]["id"],
                        converted["contents"][2]["parts"][0]["functionResponse"]["id"]
                    );
                }
            }
        }
    }

    #[test]
    fn provider_context_builders_preserve_private_schemas_and_legacy_routes() {
        use crate::api::{
            build_cross_format_openai_chat_request_body_with_provider_context as chat,
            build_cross_format_openai_responses_request_body_with_provider_context as responses,
        };
        let schema = json!({"type":"object", "properties":{"mode":{"const":"fast"}}});
        let chat_input = json!({"model":"client", "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"probe","parameters":schema}}]});
        let responses_input = json!({"model":"client", "input":"hi",
            "tools":[{"type":"function","name":"probe","parameters":schema}]});
        for provider in ["antigravity", " AnTiGrAvItY ", "gemini", "openai"] {
            for target in [
                "gemini:generate_content",
                "claude:messages",
                "openai:responses",
            ] {
                for stream in [false, true] {
                    for directives in [false, true] {
                        for input in [&chat_input, &responses_input] {
                            let actual = chat(
                                input,
                                "claude-test",
                                provider,
                                target,
                                stream,
                                directives,
                                Some("seam-test"),
                                false,
                            );
                            let expected =
                                if super::super::standard_matrix::preserves_gemini_tool_schemas(
                                    provider, target,
                                ) {
                                    super::super::standard_matrix::build_standard_request_body_with_model_directives(
                                    input, "openai:chat", "claude-test", provider, target, "", stream, None, Some("seam-test"), directives)
                                } else {
                                    super::build_cross_format_openai_chat_request_body_with_model_directives(
                                    input, "claude-test", target, stream, directives)
                                };
                            assert!(actual.is_some(), "chat {provider} {target}");
                            assert_eq!(actual, expected);
                            if target == "gemini:generate_content" {
                                assert_eq!(
                                    actual.unwrap()["tools"][0]["functionDeclarations"][0]
                                        ["parameters"]
                                        == schema,
                                    provider.trim().eq_ignore_ascii_case("antigravity")
                                );
                            }
                        }
                        let actual = responses(
                            &responses_input,
                            "claude-test",
                            "openai:responses",
                            provider,
                            target,
                            stream,
                            directives,
                            Some("seam-test"),
                            false,
                        );
                        let expected =
                            if super::super::standard_matrix::preserves_gemini_tool_schemas(
                                provider, target,
                            ) {
                                super::super::standard_matrix::build_standard_request_body_with_model_directives(
                                &responses_input, "openai:responses", "claude-test", provider, target, "", stream, None, Some("seam-test"), directives)
                            } else {
                                super::build_cross_format_openai_responses_request_body_with_model_directives_and_history_scope(
                                &responses_input, "claude-test", "openai:responses", target, stream, directives, Some("seam-test"))
                            };
                        // Same-format Responses uses the local builder, not this cross-format API.
                        assert_eq!(
                            actual.is_some(),
                            target != "openai:responses",
                            "responses {provider} {target}"
                        );
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn provider_context_builders_keep_scoped_responses_history() {
        use crate::api::{
            build_cross_format_openai_chat_request_body_with_provider_context as chat,
            build_cross_format_openai_responses_request_body_with_provider_context as responses,
            record_converted_response_history,
        };
        let response_id = "resp_provider_context_seam_history";
        let scope = "provider-context-seam-history";
        record_converted_response_history(&json!({
            "needs_conversion":true, "client_api_format":"openai:responses",
            "provider_api_format":"openai:chat", "api_key_id":scope,
            "original_request_body":{"model":"client", "input":"first"}
        }), &json!({"id":response_id, "status":"completed", "output":[{
            "type":"message", "role":"assistant", "content":[{"type":"output_text", "text":"remembered"}]
        }]})).expect("seed scoped history");
        let input = json!({"model":"client", "previous_response_id":response_id, "input":"second"});
        for use_chat in [false, true] {
            let build = |history_scope| {
                if use_chat {
                    chat(
                        &input,
                        "claude-test",
                        "antigravity",
                        "gemini:generate_content",
                        true,
                        false,
                        history_scope,
                        false,
                    )
                } else {
                    responses(
                        &input,
                        "claude-test",
                        "openai:responses",
                        "antigravity",
                        "gemini:generate_content",
                        true,
                        false,
                        history_scope,
                        false,
                    )
                }
            };
            let output = build(Some(scope)).expect("expand scoped history");
            assert_eq!(output["contents"][0]["parts"][0]["text"], "first");
            assert_eq!(output["contents"][1]["parts"][0]["text"], "remembered");
            assert_eq!(output["contents"][2]["parts"][0]["text"], "second");
            assert!(build(Some("different-seam-key")).is_none());
        }
    }

    fn object_keys(value: &Value) -> Vec<&str> {
        value
            .as_object()
            .expect("json object")
            .keys()
            .map(String::as_str)
            .collect()
    }

    #[test]
    fn builds_openai_chat_cross_format_request_body_from_openai_responses_source() {
        let body_json = json!({
            "model": "gpt-5",
            "input": "hello",
        });

        let provider_request_body = build_cross_format_openai_responses_request_body(
            &body_json,
            "gpt-5-upstream",
            "openai:responses",
            "openai:chat",
            false,
        )
        .expect("openai responses to openai chat body should build");

        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
        assert_eq!(provider_request_body["messages"][0]["role"], "user");
        assert_eq!(provider_request_body["messages"][0]["content"], "hello");
    }

    #[test]
    fn local_openai_responses_request_body_preserves_original_field_order() {
        let body_json: Value = serde_json::from_str(
            r#"{
                "model": "gpt-5",
                "include": ["reasoning.encrypted_content"],
                "input": [],
                "instructions": "Keep order"
            }"#,
        )
        .expect("request json should parse");

        let provider_request_body =
            build_local_openai_responses_request_body(&body_json, "gpt-5-upstream", false)
                .expect("openai responses body should build");

        assert_eq!(
            object_keys(&provider_request_body),
            vec!["model", "include", "input", "instructions"]
        );
        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
    }

    #[test]
    fn local_openai_chat_request_body_accepts_responses_shape_from_chat_endpoint() {
        let body_json = json!({
            "model": "gpt-5",
            "stream": true,
            "input": [{"role": "user", "content": "hello"}],
            "tools": [{
                "type": "function",
                "name": "Shell",
                "parameters": {"type": "object"},
                "strict": false
            }],
            "reasoning": {"effort": "high"}
        });

        let provider_request_body =
            build_local_openai_chat_request_body(&body_json, "gpt-5-upstream", true)
                .expect("responses-shaped chat body should build as chat");

        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
        assert_eq!(provider_request_body["messages"][0]["role"], "user");
        assert_eq!(provider_request_body["messages"][0]["content"], "hello");
        assert_eq!(
            provider_request_body["tools"][0]["function"]["name"],
            "Shell"
        );
        assert_eq!(provider_request_body["reasoning_effort"], "high");
        assert_eq!(provider_request_body["stream"], true);
        assert_eq!(
            provider_request_body["stream_options"]["include_usage"],
            true
        );
    }

    #[test]
    fn cross_format_openai_chat_request_body_preserves_responses_shape_for_responses_target() {
        let body_json = json!({
            "model": "gpt-5",
            "stream": true,
            "input": [{"role": "user", "content": "hello"}],
            "include": ["reasoning.encrypted_content"],
            "stream_options": {"include_usage": true},
            "tools": [{
                "type": "function",
                "name": "Shell",
                "parameters": {"type": "object"},
                "strict": false
            }, {
                "type": "function",
                "parameters": {"type": "object"}
            }]
        });

        let provider_request_body =
            build_cross_format_openai_chat_request_body_with_model_directives(
                &body_json,
                "gpt-5-upstream",
                "openai:responses",
                false,
                false,
            )
            .expect("responses-shaped chat body should build as responses");

        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
        assert_eq!(provider_request_body["input"][0]["role"], "user");
        assert_eq!(provider_request_body["input"][0]["content"], "hello");
        assert_eq!(provider_request_body["tools"][0]["name"], "Shell");
        assert_eq!(provider_request_body["tools"][0]["strict"], false);
        assert_eq!(provider_request_body["tools"][1]["type"], "function");
        assert_eq!(
            provider_request_body["include"][0],
            "reasoning.encrypted_content"
        );
        assert_eq!(
            provider_request_body["stream_options"]["include_usage"],
            true
        );
        assert_eq!(provider_request_body["stream"], false);
        assert!(provider_request_body.get("messages").is_none());
    }

    #[test]
    fn cross_format_openai_responses_body_preserves_chat_messages_for_chat_source() {
        let body_json = json!({
            "model": "gpt-5.5",
            "messages": [
                {"role": "system", "content": "Return a JSON object."},
                {"role": "user", "content": "Explain why this JSON patch failed."}
            ],
            "response_format": {"type": "json_object"}
        });

        let provider_request_body = build_cross_format_openai_responses_request_body(
            &body_json,
            "gpt-5.5-upstream",
            "openai:chat",
            "openai:responses",
            false,
        )
        .expect("openai chat to openai responses body should build");

        assert_eq!(provider_request_body["model"], "gpt-5.5-upstream");
        assert_eq!(
            provider_request_body["text"]["format"]["type"],
            "json_object"
        );
        assert_eq!(provider_request_body["input"][0]["role"], "user");
        assert_eq!(
            provider_request_body["input"][0]["content"][0]["text"],
            "Explain why this JSON patch failed."
        );
        assert!(provider_request_body.get("messages").is_none());
    }

    #[test]
    fn openai_chat_request_body_prefers_messages_when_messages_and_input_are_both_present() {
        let body_json = json!({
            "model": "gpt-5",
            "messages": [{"role": "user", "content": "from messages"}],
            "input": [{"role": "user", "content": "from input"}]
        });

        let provider_request_body =
            build_cross_format_openai_chat_request_body_with_model_directives(
                &body_json,
                "gpt-5-upstream",
                "openai:responses",
                false,
                false,
            )
            .expect("normal chat body should still use messages");

        assert_eq!(
            provider_request_body["input"][0]["content"][0]["text"],
            "from messages"
        );
    }

    #[test]
    fn builds_streaming_local_openai_chat_request_body_with_include_usage() {
        let body_json = json!({
            "model": "gpt-5",
            "messages": [{
                "role": "user",
                "content": "hello"
            }]
        });

        let provider_request_body =
            build_local_openai_chat_request_body(&body_json, "gpt-5-upstream", true)
                .expect("openai chat body should build");

        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
        assert_eq!(provider_request_body["stream"], true);
        assert_eq!(
            provider_request_body["stream_options"]["include_usage"],
            true
        );
    }

    #[test]
    fn local_openai_chat_request_body_overrides_client_stream_for_non_stream_upstream() {
        let body_json = json!({
            "model": "gpt-5",
            "messages": [{
                "role": "user",
                "content": "hello"
            }],
            "stream": true
        });

        let provider_request_body =
            build_local_openai_chat_request_body(&body_json, "gpt-5-upstream", false)
                .expect("openai chat body should build");

        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
        assert_eq!(provider_request_body["stream"], false);
    }

    #[test]
    fn local_openai_responses_request_body_overrides_client_stream_for_non_stream_upstream() {
        let body_json = json!({
            "model": "gpt-5",
            "input": "hello",
            "stream": true
        });

        let provider_request_body =
            build_local_openai_responses_request_body(&body_json, "gpt-5-upstream", false)
                .expect("openai responses body should build");

        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
        assert_eq!(provider_request_body["stream"], false);
    }

    #[test]
    fn cross_format_openai_chat_request_body_overrides_client_stream_for_non_stream_upstream() {
        let body_json = json!({
            "model": "gpt-5",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        });

        let claude = build_cross_format_openai_chat_request_body_with_model_directives(
            &body_json,
            "claude-sonnet-4-5",
            "claude:messages",
            false,
            false,
        )
        .expect("claude body should build");
        assert_eq!(claude["stream"], false);

        let responses = build_cross_format_openai_chat_request_body_with_model_directives(
            &body_json,
            "gpt-5-upstream",
            "openai:responses",
            false,
            false,
        )
        .expect("responses body should build");
        assert_eq!(responses["stream"], false);
    }

    #[test]
    fn cross_format_openai_chat_request_body_does_not_add_stream_false_for_plain_sync_body() {
        let body_json = json!({
            "model": "gpt-5",
            "messages": [{"role": "user", "content": "hello"}]
        });

        let claude = build_cross_format_openai_chat_request_body_with_model_directives(
            &body_json,
            "claude-sonnet-4-5",
            "claude:messages",
            false,
            false,
        )
        .expect("claude body should build");
        assert!(claude.get("stream").is_none());
    }

    #[test]
    fn cross_format_openai_responses_body_overrides_client_stream_for_non_stream_upstream() {
        let body_json = json!({
            "model": "gpt-5",
            "input": "hello",
            "stream": true
        });

        let provider_request_body = build_cross_format_openai_responses_request_body(
            &body_json,
            "claude-sonnet-4-5",
            "openai:responses",
            "claude:messages",
            false,
        )
        .expect("claude body should build");

        assert_eq!(provider_request_body["stream"], false);
    }

    #[test]
    fn local_openai_chat_request_body_applies_reasoning_effort_suffix() {
        let body_json = json!({
            "model": "gpt-5.4-xhigh",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "low"
        });

        let provider_request_body = build_local_openai_chat_request_body_with_model_directives(
            &body_json,
            "gpt-5-upstream",
            false,
            true,
        )
        .expect("openai chat body should build");

        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
        assert_eq!(provider_request_body["reasoning_effort"], "xhigh");
    }

    #[test]
    fn local_openai_chat_request_body_leaves_model_directive_disabled_by_default() {
        let body_json = json!({
            "model": "gpt-5.4-xhigh",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "low"
        });

        let provider_request_body =
            build_local_openai_chat_request_body(&body_json, "gpt-5-upstream", false)
                .expect("openai chat body should build");

        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
        assert_eq!(provider_request_body["reasoning_effort"], "low");
    }

    #[test]
    fn local_openai_responses_request_body_applies_reasoning_effort_suffix() {
        let body_json = json!({
            "model": "gpt-5.6-sol-max",
            "input": "hello",
            "reasoning": {"effort": "low", "summary": "auto"}
        });

        let provider_request_body =
            build_local_openai_responses_request_body_with_model_directives(
                &body_json,
                "gpt-5-upstream",
                false,
                true,
            )
            .expect("openai responses body should build");

        assert_eq!(provider_request_body["model"], "gpt-5-upstream");
        assert_eq!(provider_request_body["reasoning"]["summary"], "auto");
        assert_eq!(provider_request_body["reasoning"]["effort"], "max");
    }

    #[test]
    fn cross_format_request_body_applies_reasoning_effort_suffix() {
        let body_json = json!({
            "model": "gpt-5.4-high",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "low"
        });

        let provider_request_body =
            build_cross_format_openai_chat_request_body_with_model_directives(
                &body_json,
                "claude-sonnet-4-5",
                "claude:messages",
                false,
                true,
            )
            .expect("claude body should build");

        assert_eq!(provider_request_body["model"], "claude-sonnet-4-5");
        assert_eq!(provider_request_body["output_config"]["effort"], "high");
        assert_eq!(provider_request_body["thinking"]["budget_tokens"], 4096);
    }

    #[test]
    fn streaming_local_openai_chat_request_body_preserves_stream_options_while_forcing_include_usage(
    ) {
        let body_json = json!({
            "model": "gpt-5",
            "messages": [{
                "role": "user",
                "content": "hello"
            }],
            "stream_options": {
                "include_usage": false,
                "extra": "keep-me"
            }
        });

        let provider_request_body =
            build_local_openai_chat_request_body(&body_json, "gpt-5-upstream", true)
                .expect("openai chat body should build");

        assert_eq!(
            provider_request_body["stream_options"]["include_usage"],
            true
        );
        assert_eq!(provider_request_body["stream_options"]["extra"], "keep-me");
    }

    #[test]
    fn cross_format_openai_chat_request_body_accepts_claude_native_messages_for_claude_target() {
        let body_json = json!({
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
                        "content": {"rows": 1}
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

        let provider_request_body =
            build_cross_format_openai_chat_request_body_with_model_directives(
                &body_json,
                "claude-sonnet-4-5",
                "claude:messages",
                true,
                false,
            )
            .expect("claude-native chat endpoint body should build as claude messages");

        assert_eq!(provider_request_body["model"], "claude-sonnet-4-5");
        assert_eq!(provider_request_body["tools"][0]["name"], "lookup");
        assert_eq!(
            provider_request_body["tools"][0]["input_schema"]["properties"]["q"]["type"],
            "string"
        );
        assert_eq!(
            provider_request_body["messages"][1]["content"][1]["type"],
            "tool_use"
        );
        assert_eq!(
            provider_request_body["messages"][2]["content"][0]["type"],
            "tool_result"
        );
        assert_eq!(
            serde_json::from_str::<Value>(
                provider_request_body["messages"][2]["content"][0]["content"]
                    .as_str()
                    .expect("object tool result content should be serialized for Claude")
            )
            .expect("serialized tool result content should remain JSON"),
            json!({"rows": 1})
        );
        assert_eq!(provider_request_body["tool_choice"]["type"], "auto");
        assert_eq!(provider_request_body["stream"], true);
    }
}

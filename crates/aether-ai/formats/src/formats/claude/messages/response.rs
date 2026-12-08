use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::{
    formats::context::FormatContext,
    protocol::canonical::{
        canonical_blocks_to_claude, canonical_extension_object_mut,
        canonical_stop_reason_to_claude, canonical_usage_to_claude,
        claude_content_to_canonical_blocks, claude_extensions, claude_stop_reason_to_canonical,
        claude_usage_to_canonical, namespace_extension_object, CanonicalResponse,
        CanonicalResponseOutput, CanonicalRole,
    },
};

pub fn from(body: &Value, _ctx: &FormatContext) -> Option<CanonicalResponse> {
    from_raw(body)
}

pub fn to(response: &CanonicalResponse, ctx: &FormatContext) -> Option<Value> {
    if response
        .content
        .iter()
        .chain(response.outputs.iter().flat_map(|output| &output.content))
        .any(|block| {
            let crate::protocol::canonical::CanonicalContentBlock::Text { extensions, .. } = block
            else {
                return false;
            };
            let has_foreign_annotations = extensions
                .get(crate::protocol::canonical::OPENAI_RESPONSES_EXTENSION_NAMESPACE)
                .or_else(|| {
                    extensions.get(
                        crate::protocol::canonical::OPENAI_RESPONSES_LEGACY_EXTENSION_NAMESPACE,
                    )
                })
                .and_then(|value| value.get("annotations"))
                .and_then(Value::as_array)
                .is_some_and(|annotations| !annotations.is_empty());
            has_foreign_annotations
                && extensions
                    .get("aether")
                    .and_then(|value| value.get("synthetic_claude_citations"))
                    .and_then(Value::as_bool)
                    != Some(true)
        })
    {
        return None;
    }
    if ctx.strict_format_conversion && response.content.iter().chain(response.outputs.iter().flat_map(|output|&output.content)).any(|block| {
        matches!(block, crate::protocol::canonical::CanonicalContentBlock::Text { extensions, .. }
            if extensions.get("aether").and_then(|value|value.get("synthetic_claude_citations")).and_then(Value::as_bool)==Some(true))
    }) { return None; }
    if crate::formats::openai::chat::audio::response_has_output_audio(response) {
        return None;
    }
    // Do not replace unsupported native tool-result media with an empty reply.
    canonical_blocks_to_claude(&response.content, CanonicalRole::Assistant)?;
    Some(to_raw(response))
}

pub fn from_raw(body_json: &Value) -> Option<CanonicalResponse> {
    let body = body_json.as_object()?;
    if body.contains_key("error") || body.get("type").and_then(Value::as_str) == Some("error") {
        return None;
    }
    let content = claude_content_to_canonical_blocks(body.get("content"))?;
    let stop_reason =
        claude_stop_reason_to_canonical(body.get("stop_reason").and_then(Value::as_str));
    let mut extensions = claude_extensions(
        body,
        &[
            "id",
            "type",
            "role",
            "model",
            "content",
            "stop_reason",
            "stop_sequence",
            "usage",
        ],
    );
    if let Some(raw_stop_reason) = body.get("stop_reason").cloned() {
        canonical_extension_object_mut(&mut extensions, "claude")
            .insert("raw_stop_reason".to_string(), raw_stop_reason);
    }
    if let Some(raw_stop_sequence) = body.get("stop_sequence").cloned() {
        canonical_extension_object_mut(&mut extensions, "claude")
            .insert("raw_stop_sequence".to_string(), raw_stop_sequence);
    }
    Some(CanonicalResponse {
        id: body
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("msg-unknown")
            .to_string(),
        model: body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        outputs: vec![CanonicalResponseOutput {
            index: 0,
            role: CanonicalRole::Assistant,
            content: content.clone(),
            stop_reason: stop_reason.clone(),
            extensions: BTreeMap::new(),
        }],
        content,
        stop_reason,
        usage: claude_usage_to_canonical(body.get("usage")),
        extensions,
    })
}

pub fn to_raw(canonical: &CanonicalResponse) -> Value {
    let mut content = canonical_blocks_to_claude(&canonical.content, CanonicalRole::Assistant)
        .unwrap_or_default();
    if content.is_empty() {
        content.push(json!({
            "type": "text",
            "text": "",
        }));
    }
    for block in &mut content {
        if block["type"] == "thinking" {
            if let Some(block) = block.as_object_mut() {
                block.entry("signature").or_insert_with(|| json!(""));
            }
        }
    }
    let mut response = json!({
        "id": canonical.id,
        "type": "message",
        "role": "assistant",
        "model": canonical.model,
        "content": content,
        "stop_reason": canonical_stop_reason_to_claude(canonical.stop_reason.as_ref()),
        "stop_sequence": Value::Null,
        "usage": canonical.usage.as_ref().map(canonical_usage_to_claude).unwrap_or_else(|| json!({
            "input_tokens": 0,
            "output_tokens": 0,
        })),
    });
    if let Some(claude) = canonical
        .extensions
        .get("claude")
        .and_then(Value::as_object)
    {
        if let Some(raw_stop_reason) = claude.get("raw_stop_reason").cloned() {
            response["stop_reason"] = raw_stop_reason;
        }
        if let Some(raw_stop_sequence) = claude.get("raw_stop_sequence").cloned() {
            response["stop_sequence"] = raw_stop_sequence;
        }
    }
    if let Some(object) = response.as_object_mut() {
        let mut extra = namespace_extension_object(&canonical.extensions, "claude", object);
        extra.remove("raw_stop_reason");
        extra.remove("raw_stop_sequence");
        object.extend(extra);
    }
    response
}

#[cfg(test)]
mod thinking_signature_tests {
    use super::*;

    #[test]
    fn converted_thinking_without_a_signature_has_an_explicit_empty_field() {
        let body = json!({"id":"chat-1", "model":"relay", "choices":[{
            "message":{"role":"assistant","reasoning_content":"existing reasoning","content":"answer"},
            "finish_reason":"stop"
        }]});
        let converted = crate::formats::registry::convert_response(
            "openai:chat",
            "claude:messages",
            &body,
            &FormatContext::default(),
        )
        .unwrap();
        let thinking = converted["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|block| block["type"] == "thinking")
            .unwrap();
        assert_eq!(thinking["thinking"], "existing reasoning");
        assert_eq!(thinking.get("signature"), Some(&json!("")));
    }
}

#[cfg(test)]
mod round12_stop_tests {
    use base64::Engine as _;
    use serde_json::{json, Value};

    use crate::formats::{
        context::FormatContext,
        registry::convert_response,
        shared::{
            stream_rewrite::maybe_build_ai_surface_stream_rewriter,
            sync_products::{
                aggregate_standard_chat_stream_sync_response,
                maybe_build_standard_sync_finalize_product_from_normalized_payload,
                StandardSyncFinalizeNormalizedProduct,
            },
            sync_to_stream::maybe_bridge_standard_sync_json_to_stream,
        },
    };

    fn filtered_source(source: &str) -> Value {
        if source == "openai:chat" {
            json!({"id":"round12","model":"source-model","choices":[{
                "index":0,"message":{"role":"assistant","content":"partial answer",
                    "tool_calls":[{"id":"call_round12","type":"function",
                        "function":{"name":"lookup","arguments":"{\"x\":1}"}}]},
                "finish_reason":"content_filter"}],
                "usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}})
        } else {
            json!({"responseId":"round12","modelVersion":"source-model","candidates":[{
                "index":0,"content":{"role":"model","parts":[{"text":"partial answer"},
                    {"functionCall":{"id":"call_round12","name":"lookup","args":{"x":1}}}]},
                "finishReason":"SAFETY"}],
                "usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":3,"totalTokenCount":10}})
        }
    }

    fn source_wire(source: &str, body: &Value) -> Vec<u8> {
        if source == "openai:chat" {
            let mut delta = body["choices"][0]["message"].clone();
            delta["tool_calls"][0]["index"] = json!(0);
            let event = json!({"id":"round12","model":"source-model","choices":[{
                "index":0,"delta":delta,"finish_reason":"content_filter"}],"usage":body["usage"]});
            format!("data: {event}\n\ndata: [DONE]\n\n").into_bytes()
        } else if source == "gemini:generate_content" {
            format!("data: {body}\n\n").into_bytes()
        } else {
            maybe_bridge_standard_sync_json_to_stream(body, source, source, None)
                .unwrap()
                .unwrap()
                .sse_body
        }
    }

    fn project(source: &str, target: &str, body: &Value, transport: &str, strict: bool) -> Value {
        let context = json!({"provider_api_format":source,"client_api_format":target,
            "needs_conversion":source != target,
            "routing_execution_policy":{"strict_format_conversion":strict}});
        let output = match transport {
            "json-json" => {
                return convert_response(
                    source,
                    target,
                    body,
                    &FormatContext::default().with_strict_format_conversion(strict),
                )
                .unwrap();
            }
            "sse-json" => {
                let encoded =
                    base64::engine::general_purpose::STANDARD.encode(source_wire(source, body));
                let kind = if target == "claude:messages" {
                    "claude_chat_sync_finalize"
                } else {
                    "openai_chat_sync_finalize"
                };
                let product = maybe_build_standard_sync_finalize_product_from_normalized_payload(
                    kind,
                    200,
                    Some(&context),
                    None,
                    Some(&encoded),
                )
                .unwrap()
                .unwrap();
                return match product {
                    StandardSyncFinalizeNormalizedProduct::CrossFormat(product) => {
                        product.client_body_json
                    }
                    StandardSyncFinalizeNormalizedProduct::SuccessBody(body) => body,
                    other => panic!("representable terminal response was rejected: {other:?}"),
                };
            }
            "json-sse" => {
                maybe_bridge_standard_sync_json_to_stream(body, source, target, Some(&context))
                    .unwrap()
                    .unwrap()
                    .sse_body
            }
            "sse-sse" => {
                let wire = source_wire(source, body);
                if let Some(mut rewriter) = maybe_build_ai_surface_stream_rewriter(Some(&context)) {
                    let mut out = Vec::new();
                    for chunk in wire.chunks(17) {
                        out.extend(rewriter.push_chunk(chunk).unwrap());
                    }
                    out.extend(rewriter.finish().unwrap());
                    out
                } else {
                    wire
                }
            }
            _ => unreachable!(),
        };
        aggregate_standard_chat_stream_sync_response(&output, target)
            .expect("converted SSE must terminate and aggregate")
    }

    fn check_filtered_transport(transport: &str) {
        for strict in [false, true] {
            for source in ["openai:chat", "gemini:generate_content"] {
                let body = project(
                    source,
                    "claude:messages",
                    &filtered_source(source),
                    transport,
                    strict,
                );
                assert_eq!(
                    body["stop_reason"], "refusal",
                    "{source}/{transport}/strict={strict}"
                );
                let content = body["content"].as_array().unwrap();
                assert_eq!(
                    content
                        .iter()
                        .filter_map(|part| part["text"].as_str())
                        .collect::<String>(),
                    "partial answer"
                );
                let tools = content
                    .iter()
                    .filter(|part| part["type"] == "tool_use")
                    .collect::<Vec<_>>();
                assert_eq!(tools.len(), 1);
                assert_eq!(tools[0]["id"], "call_round12");
                assert_eq!(tools[0]["name"], "lookup");
                assert_eq!(tools[0]["input"], json!({"x":1}));
                assert_eq!(body["usage"]["input_tokens"], 7);
                assert_eq!(body["usage"]["output_tokens"], 3);
            }
        }
    }

    #[test]
    fn round12_filtered_json_to_claude_json_uses_refusal_without_losing_payload() {
        check_filtered_transport("json-json");
    }

    #[test]
    fn round12_filtered_sse_to_claude_json_uses_refusal_without_losing_payload() {
        check_filtered_transport("sse-json");
    }

    #[test]
    fn round12_filtered_json_to_claude_sse_uses_refusal_without_losing_payload() {
        check_filtered_transport("json-sse");
    }

    #[test]
    fn round12_filtered_sse_to_claude_sse_uses_refusal_without_losing_payload() {
        check_filtered_transport("sse-sse");
    }

    fn claude_body(reason: &str) -> Value {
        json!({"id":"round12","type":"message","role":"assistant","model":"source-model",
            "content":[{"type":"text","text":"partial answer"}],"stop_reason":reason,
            "stop_sequence":null,"usage":{"input_tokens":7,"output_tokens":3}})
    }

    #[test]
    fn round12_native_claude_stop_reasons_are_not_forced_to_a_generated_enum() {
        for strict in [false, true] {
            for reason in [
                "refusal",
                "content_filtered",
                "model_context_window_exceeded",
            ] {
                let source = claude_body(reason);
                for transport in ["json-json", "sse-json", "json-sse", "sse-sse"] {
                    let body = project(
                        "claude:messages",
                        "claude:messages",
                        &source,
                        transport,
                        strict,
                    );
                    assert_eq!(body["stop_reason"], reason, "{transport}/strict={strict}");
                    assert_eq!(body["content"], source["content"]);
                    assert_eq!(body["usage"], source["usage"]);
                }
                let context = json!({"provider_api_format":"claude:messages","client_api_format":"claude:messages",
                    "needs_conversion":false,"routing_execution_policy":{"strict_format_conversion":strict}});
                let wire = source_wire("claude:messages", &source);
                let mut rewriter = maybe_build_ai_surface_stream_rewriter(Some(&context)).unwrap();
                let mut output = rewriter.push_chunk(&wire).unwrap();
                output.extend(rewriter.finish().unwrap());
                assert_eq!(output, wire, "well-formed native frames remain verbatim");
            }
        }
    }

    #[test]
    fn round12_claude_context_window_maps_to_length_in_all_four_transports() {
        for strict in [false, true] {
            for transport in ["json-json", "sse-json", "json-sse", "sse-sse"] {
                let body = project(
                    "claude:messages",
                    "openai:chat",
                    &claude_body("model_context_window_exceeded"),
                    transport,
                    strict,
                );
                assert_eq!(
                    body["choices"][0]["finish_reason"], "length",
                    "{transport}/strict={strict}"
                );
                assert_eq!(body["choices"][0]["message"]["content"], "partial answer");
                assert_eq!(body["usage"]["prompt_tokens"], 7);
                assert_eq!(body["usage"]["completion_tokens"], 3);
            }
        }
    }
}

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

use crate::{
    formats::context::FormatContext,
    protocol::canonical::{
        canonical_blocks_to_openai_chat_message, canonical_stop_reason_to_openai,
        canonical_usage_to_openai, openai_extensions, openai_finish_reason_to_canonical,
        openai_message_content_blocks, openai_service_tier_extension, openai_usage_to_canonical,
        CanonicalContentBlock, CanonicalResponse, CanonicalResponseOutput, CanonicalRole,
        OPENAI_RESPONSES_EXTENSION_NAMESPACE, OPENAI_RESPONSES_LEGACY_EXTENSION_NAMESPACE,
    },
};

/// Reasoning text carried by one Chat Completions `message` or streaming
/// `delta`, paired with the provider's reasoning block index where one exists.
///
/// The field name is not standardized.  DeepSeek-style upstreams send
/// `reasoning_content`; OpenRouter sends `reasoning` alongside a structured
/// `reasoning_details` array.  OpenRouter repeats the same text in both of its
/// fields, so exactly one source is read per object and `reasoning_details`
/// wins because only it carries the block index.
pub(crate) fn openai_chat_reasoning_texts(
    object: &Map<String, Value>,
) -> Vec<(Option<usize>, String)> {
    if let Some(details) = object.get("reasoning_details").and_then(Value::as_array) {
        let texts = details
            .iter()
            .filter_map(Value::as_object)
            .filter_map(|detail| {
                // `reasoning.encrypted` carries opaque provider state rather
                // than readable text, so it has nothing to hand downstream.
                if detail.get("type").and_then(Value::as_str) == Some("reasoning.encrypted") {
                    return None;
                }
                let text = detail
                    .get("text")
                    .or_else(|| detail.get("summary"))
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())?;
                let index = detail
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|index| index as usize);
                Some((index, text.to_string()))
            })
            .collect::<Vec<_>>();
        if !texts.is_empty() {
            return texts;
        }
    }
    // A provider may null out one spelling while filling the other, so skip
    // past any key that is present but carries no string.
    ["reasoning_content", "reasoning", "reasoning_text"]
        .iter()
        .find_map(|key| {
            object
                .get(*key)
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
        })
        .map(|text| vec![(None, text.to_string())])
        .unwrap_or_default()
}

pub fn from(body: &Value, _ctx: &FormatContext) -> Option<CanonicalResponse> {
    from_raw(body)
}

pub fn to(response: &CanonicalResponse, _ctx: &FormatContext) -> Option<Value> {
    if !crate::formats::shared::citations::response_citations_fit_openai(response, true) {
        return None;
    }
    // A Chat assistant response cannot carry a tool result's native media.
    // Request-history tool messages use a separate projection.
    for block in response
        .content
        .iter()
        .chain(response.outputs.iter().flat_map(|output| &output.content))
    {
        if let CanonicalContentBlock::ToolResult {
            output,
            content_text,
            extensions,
            ..
        } = block
        {
            if crate::protocol::canonical::is_gemini_tool_result(extensions) {
                let content = crate::protocol::canonical::canonical_tool_result_content_blocks(
                    output.as_ref(),
                    content_text.as_deref(),
                    extensions,
                )?;
                if content
                    .iter()
                    .any(|block| !matches!(block, CanonicalContentBlock::Text { .. }))
                {
                    return None;
                }
            }
        }
    }
    Some(to_raw(response))
}

pub fn from_raw(body_json: &Value) -> Option<CanonicalResponse> {
    let body = body_json.as_object()?;
    if body.contains_key("error") {
        return None;
    }
    let mut outputs = Vec::new();
    for (fallback_index, choice_value) in body
        .get("choices")
        .and_then(Value::as_array)?
        .iter()
        .enumerate()
    {
        let choice = choice_value.as_object()?;
        let message = choice.get("message").and_then(Value::as_object)?;
        let mut content = openai_message_content_blocks(message)?;
        if !content
            .iter()
            .any(|block| matches!(block, CanonicalContentBlock::Thinking { text, .. } if !text.trim().is_empty()))
        {
            let thinking = openai_chat_reasoning_texts(message)
                .into_iter()
                .map(|(_, text)| text)
                .filter(|text| !text.trim().is_empty())
                .map(|text| CanonicalContentBlock::Thinking {
                    text,
                    signature: None,
                    encrypted_content: None,
                    extensions: BTreeMap::new(),
                })
                .collect::<Vec<_>>();
            content.splice(0..0, thinking);
        }
        let mut stop_reason =
            openai_finish_reason_to_canonical(choice.get("finish_reason").and_then(Value::as_str));
        let has_tool_use = content
            .iter()
            .any(|block| matches!(block, CanonicalContentBlock::ToolUse { .. }));
        if has_tool_use
            && matches!(
                stop_reason,
                None | Some(crate::protocol::canonical::CanonicalStopReason::EndTurn)
            )
        {
            stop_reason = Some(crate::protocol::canonical::CanonicalStopReason::ToolUse);
        }
        let mut extensions = BTreeMap::new();
        if let Some(raw_finish_reason) = choice.get("finish_reason").cloned() {
            extensions.insert(
                "openai".to_string(),
                json!({ "raw_finish_reason": raw_finish_reason }),
            );
        }
        outputs.push(CanonicalResponseOutput {
            index: choice
                .get("index")
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                .unwrap_or(fallback_index),
            role: CanonicalRole::Assistant,
            content,
            stop_reason,
            extensions,
        });
    }
    let first_output = outputs.first()?;
    let content = first_output.content.clone();
    let stop_reason = first_output.stop_reason.clone();
    Some(CanonicalResponse {
        id: body
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("chatcmpl-unknown")
            .to_string(),
        model: body
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        outputs,
        content,
        stop_reason,
        usage: openai_usage_to_canonical(body.get("usage")),
        extensions: openai_extensions(
            body,
            &["id", "object", "model", "choices", "usage", "created"],
        ),
    })
}

pub fn to_raw(canonical: &CanonicalResponse) -> Value {
    let outputs: Vec<CanonicalResponseOutput> = if canonical.outputs.is_empty() {
        vec![CanonicalResponseOutput {
            index: 0,
            role: CanonicalRole::Assistant,
            content: canonical.content.clone(),
            stop_reason: canonical.stop_reason.clone(),
            extensions: BTreeMap::new(),
        }]
    } else {
        canonical.outputs.clone()
    };
    let choices: Vec<Value> = outputs
        .iter()
        .enumerate()
        .map(|(fallback_index, output)| {
            let finish_reason = output
                .extensions
                .get("openai")
                .and_then(Value::as_object)
                .and_then(|openai| openai.get("raw_finish_reason"))
                .cloned()
                .unwrap_or_else(|| {
                    Value::String(
                        canonical_stop_reason_to_openai(output.stop_reason.as_ref()).to_string(),
                    )
                });
            json!({
                "index": output.index,
                "message": canonical_blocks_to_openai_chat_message(&output.content),
                "finish_reason": finish_reason,
            })
            .as_object()
            .map(|choice| {
                let mut choice = choice.clone();
                if output.index == 0 && fallback_index != 0 {
                    choice.insert("index".to_string(), Value::from(fallback_index as u64));
                }
                Value::Object(choice)
            })
            .unwrap_or_else(|| json!({}))
        })
        .collect();

    let mut response = json!({
        "id": canonical.id,
        "object": "chat.completion",
        "model": canonical.model,
        "choices": choices,
        "usage": canonical.usage.as_ref().map(canonical_usage_to_openai).unwrap_or_else(|| json!({
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        })),
    });
    if let Some(created_at) = canonical
        .extensions
        .get(OPENAI_RESPONSES_EXTENSION_NAMESPACE)
        .or_else(|| {
            canonical
                .extensions
                .get(OPENAI_RESPONSES_LEGACY_EXTENSION_NAMESPACE)
        })
        .and_then(|value| value.get("created_at"))
        .and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_u64().map(|value| value as i64))
        })
    {
        response["created"] = Value::from(created_at);
    }
    if let Some(service_tier) = openai_service_tier_extension(&canonical.extensions).cloned() {
        response["service_tier"] = service_tier;
    }
    response
}

#[cfg(test)]
mod tests {
    #[test]
    fn round13_chat_refusal_is_distinct_from_content_and_choice_local() {
        let response=from_raw(&json!({"id":"r","model":"m","choices":[
            {"index":0,"message":{"role":"assistant","content":"prefix","refusal":"cannot comply"},"finish_reason":"stop"},
            {"index":1,"message":{"role":"assistant","content":null,"refusal":"alternative refusal"},"finish_reason":"stop"}
        ]})).unwrap();
        assert!(
            matches!(&response.outputs[0].content[0],CanonicalContentBlock::Text{text,..} if text=="prefix")
        );
        assert!(response.outputs[0].content.iter().any(|block|matches!(block,CanonicalContentBlock::Unknown{raw_type,payload,..} if raw_type=="refusal"&&payload["refusal"]=="cannot comply")));
        let rebuilt = to_raw(&response);
        assert_eq!(rebuilt["choices"][0]["message"]["content"], "prefix");
        assert_eq!(rebuilt["choices"][0]["message"]["refusal"], "cannot comply");
        assert_eq!(
            rebuilt["choices"][1]["message"]["refusal"],
            "alternative refusal"
        );
    }

    #[test]
    fn round13_chat_null_empty_refusal_and_tool_business_are_not_refusal() {
        for refusal in [Value::Null, json!("")] {
            let response=from_raw(&json!({"choices":[{"message":{"role":"assistant","content":"answer","refusal":refusal,
                "tool_calls":[{"id":"c","type":"function","function":{"name":"refusal","arguments":"{\"refusal\":\"business\"}"}}]},"finish_reason":"tool_calls"}]})).unwrap();
            assert!(!response.content.iter().any(|block|matches!(block,CanonicalContentBlock::Unknown{raw_type,..} if raw_type=="refusal")));
            assert!(
                matches!(&response.content[1],CanonicalContentBlock::ToolUse{name,input,..} if name=="refusal"&&input["refusal"]=="business")
            );
        }
    }

    #[test]
    fn round12_google_explicit_thought_in_response_and_history() {
        for content in [
            json!("plan"),
            json!("<thought>plan</thought>"),
            json!([{"type":"text","text":"plan"}]),
        ] {
            let message = json!({"role":"assistant","content":content,
                "extra_content":{"google":{"thought":true,"thought_tag_marker":false}},
                "reasoning_content":"plan"});
            let body = json!({"id":"r","model":"gemini","choices":[{"index":0,"message":message,"finish_reason":"stop"}]});
            let response = from_raw(&body).unwrap();
            assert_eq!(
                round11_content_order(&response.content),
                vec![("thinking", "plan".into())]
            );
            let history = crate::protocol::canonical::openai_request_message_content_blocks(
                message.as_object().unwrap(),
            )
            .unwrap();
            assert_eq!(
                round11_content_order(&history),
                vec![("thinking", "plan".into())]
            );
            for strict in [false, true] {
                let ctx = FormatContext {
                    strict_format_conversion: strict,
                    ..Default::default()
                };
                let claude = crate::formats::registry::convert_response(
                    "openai:chat",
                    "claude:messages",
                    &body,
                    &ctx,
                )
                .unwrap();
                assert_eq!(claude["content"][0]["thinking"], "plan");
                let responses = crate::formats::registry::convert_response(
                    "openai:chat",
                    "openai:responses",
                    &body,
                    &ctx,
                )
                .unwrap();
                assert_eq!(responses["output"][0]["content"][0]["text"], "plan");
                assert_eq!(responses["output"][0]["type"], "reasoning");
            }
        }
    }

    #[test]
    fn round12_google_thought_requires_boolean_and_does_not_reclassify_tool_arguments() {
        for google in [
            json!({}),
            json!({"thought":false}),
            json!({"thought":"true"}),
            json!({"thought_signature":"sig"}),
            json!({"thought_tag_marker":true}),
        ] {
            let message = json!({"role":"assistant","content":"<thought>quoted</thought>",
                "extra_content":{"google":google},"tool_calls":[{"id":"c","type":"function",
                    "function":{"name":"exec","arguments":"{\"extra_content\":{\"google\":{\"thought\":true}},\"text\":\"<thought>business</thought>\"}"}}]});
            let response =
                from_raw(&json!({"choices":[{"message":message,"finish_reason":"tool_calls"}]}))
                    .unwrap();
            assert!(
                matches!(&response.content[0], CanonicalContentBlock::Text { text, .. } if text=="<thought>quoted</thought>")
            );
            assert!(
                matches!(&response.content[1], CanonicalContentBlock::ToolUse { input, .. } if input["text"]=="<thought>business</thought>")
            );
        }
    }

    #[test]
    fn round12_google_true_marker_takes_precedence_over_a_closing_tag() {
        let response=from_raw(&json!({"choices":[{"message":{"role":"assistant",
            "content":"<thought>plan</thought>still marked",
            "extra_content":{"google":{"thought":true,"thought_tag_marker":false}}},"finish_reason":"stop"}]})).unwrap();
        assert!(response
            .content
            .iter()
            .all(|block| matches!(block, CanonicalContentBlock::Thinking { .. })));
        assert_eq!(thinking_texts(&response).concat(), "planstill marked");
    }

    fn round11_content_order(blocks: &[CanonicalContentBlock]) -> Vec<(&'static str, String)> {
        blocks
            .iter()
            .map(|block| match block {
                CanonicalContentBlock::Text { text, .. } => ("text", text.clone()),
                CanonicalContentBlock::Thinking { text, .. } => ("thinking", text.clone()),
                CanonicalContentBlock::Unknown { payload, .. } => ("unknown", payload.to_string()),
                _ => ("other", String::new()),
            })
            .collect()
    }

    #[test]
    fn round11_mistral_typed_thinking_preserves_order_in_response_and_history() {
        for thinking in [
            json!("plan"),
            json!([{"type":"text","text":"pl"},{"type":"text","text":"an"}]),
        ] {
            let message = json!({"role":"assistant","content":[
                {"type":"text","text":"before"}, {"type":"thinking","thinking":thinking},
                {"type":"text","text":"answer-prefix"}
            ]});
            let response = from_raw(&json!({"id":"mistral-round11","model":"mistral",
                "choices":[{"index":0,"message":message,"finish_reason":"stop"}]}))
            .unwrap();
            let expected = vec![
                ("text", "before".into()),
                ("thinking", "plan".into()),
                ("text", "answer-prefix".into()),
            ];
            assert_eq!(round11_content_order(&response.content), expected);
            let history = crate::protocol::canonical::openai_request_message_content_blocks(
                message.as_object().unwrap(),
            )
            .unwrap();
            assert_eq!(round11_content_order(&history), expected);
        }
    }

    #[test]
    fn round11_mistral_typed_thinking_is_not_duplicated_by_reasoning_aliases() {
        for (field, value) in [
            ("reasoning_content", json!("plan")),
            ("reasoning", json!("plan")),
            ("reasoning_text", json!("plan")),
            (
                "reasoning_details",
                json!([{"type":"reasoning.text","text":"plan","index":0}]),
            ),
        ] {
            let mut message = json!({"role":"assistant","content":[
                {"type":"thinking","thinking":[{"type":"text","text":"plan"}]},
                {"type":"text","text":"answer"}
            ]});
            message[field] = value;
            let response = from_raw(&json!({"id":"mistral-round11","model":"mistral",
                "choices":[{"index":0,"message":message,"finish_reason":"stop"}]}))
            .unwrap();
            let expected = vec![("thinking", "plan".into()), ("text", "answer".into())];
            assert_eq!(
                round11_content_order(&response.content),
                expected,
                "response {field}"
            );
            let history = crate::protocol::canonical::openai_request_message_content_blocks(
                message.as_object().unwrap(),
            )
            .unwrap();
            assert_eq!(round11_content_order(&history), expected, "history {field}");
        }
    }

    #[test]
    fn round11_empty_typed_thinking_does_not_hide_independent_reasoning() {
        for thinking in [Value::Null, json!(""), json!([])] {
            let response = from_raw(
                &json!({"id":"mistral-round11","model":"mistral","choices":[{"index":0,
                "message":{"role":"assistant","reasoning_text":"plan","content":[
                    {"type":"thinking","thinking":thinking},{"type":"text","text":"answer"}]},
                "finish_reason":"stop"}]}),
            )
            .unwrap();
            let readable = thinking_texts(&response)
                .into_iter()
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>();
            assert_eq!(readable, vec!["plan"]);
            assert!(!response
                .content
                .iter()
                .any(|block| matches!(block, CanonicalContentBlock::Unknown { .. })));
        }
    }

    #[test]
    fn round11_mistral_unknown_nested_blocks_are_not_flattened_as_thinking() {
        for content in [
            json!([{"type":"thinking","thinking":[{"type":"text","text":"plan"},{"type":"image_url","image_url":"https://example.invalid/a.png"}]}]),
            json!([{"type":"business","thinking":[{"type":"text","text":"not reasoning"}],"text":"not prose"}]),
        ] {
            let blocks =
                crate::protocol::canonical::openai_content_to_blocks(Some(&content)).unwrap();
            assert_eq!(blocks.len(), 1);
            assert!(
                matches!(&blocks[0], CanonicalContentBlock::Unknown { payload, .. } if payload == &content[0])
            );
        }
        for content in [Value::Null, json!([])] {
            assert!(
                crate::protocol::canonical::openai_content_to_blocks(Some(&content))
                    .unwrap()
                    .is_empty()
            );
        }
    }

    #[test]
    fn round11_mistral_typed_thinking_converts_to_claude_and_responses() {
        let source = json!({"id":"mistral-round11","model":"mistral","choices":[{"index":0,
            "message":{"role":"assistant","content":[
                {"type":"thinking","thinking":[{"type":"text","text":"plan"}]},
                {"type":"text","text":"answer"}]},"finish_reason":"stop"}]});
        for strict in [false, true] {
            let context = FormatContext {
                strict_format_conversion: strict,
                ..Default::default()
            };
            let claude = crate::formats::registry::convert_response(
                "openai:chat",
                "claude:messages",
                &source,
                &context,
            )
            .unwrap();
            assert_eq!(claude["content"][0]["type"], "thinking");
            assert_eq!(claude["content"][0]["thinking"], "plan");
            assert_eq!(claude["content"][1]["text"], "answer");
            let responses = crate::formats::registry::convert_response(
                "openai:chat",
                "openai:responses",
                &source,
                &context,
            )
            .unwrap();
            assert_eq!(responses["output"][0]["type"], "reasoning");
            assert_eq!(
                responses["output"][0]["content"][0]["type"],
                "reasoning_text"
            );
            assert_eq!(responses["output"][0]["content"][0]["text"], "plan");
            assert_eq!(responses["output"][0]["summary"], json!([]));
            assert_eq!(responses["output"][1]["content"][0]["text"], "answer");
        }
    }

    #[test]
    fn reasoning_text_is_a_fallback_without_duplicating_preferred_fields() {
        for (message, expected) in [
            (serde_json::json!({"reasoning_text":"fallback"}), "fallback"),
            (
                serde_json::json!({"reasoning_content":"", "reasoning":null, "reasoning_text":"fallback"}),
                "fallback",
            ),
            (
                serde_json::json!({"reasoning":"preferred", "reasoning_text":"fallback"}),
                "preferred",
            ),
            (
                serde_json::json!({"reasoning_content":"preferred", "reasoning_text":"fallback"}),
                "preferred",
            ),
        ] {
            assert_eq!(
                super::openai_chat_reasoning_texts(message.as_object().unwrap()),
                vec![(None, expected.into())]
            );
        }
        let response = super::from_raw(&serde_json::json!({
            "id":"reasoning-only", "model":"m", "choices":[{
                "index":0, "message":{"role":"assistant", "content":null, "reasoning_text":"thought"},
                "finish_reason":"length"
            }]
        })).unwrap();
        assert!(response.content.iter().any(|block| matches!(block,
            crate::protocol::canonical::CanonicalContentBlock::Thinking { text, .. } if text == "thought")));
    }

    use super::*;
    use crate::protocol::canonical::CanonicalContentBlock;

    fn thinking_texts(response: &CanonicalResponse) -> Vec<String> {
        response
            .content
            .iter()
            .filter_map(|block| match block {
                CanonicalContentBlock::Thinking { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn openrouter_reasoning_details_become_thinking_blocks() {
        let response = from_raw(&json!({
            "id": "gen-openrouter-123",
            "model": "stealth/ox-alpha",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "reasoning": "step onestep two",
                    "reasoning_details": [
                        {"type": "reasoning.text", "text": "step one", "index": 0},
                        {"type": "reasoning.text", "text": "step two", "index": 1}
                    ]
                },
                "finish_reason": "stop"
            }]
        }))
        .expect("openrouter response should convert");

        // `reasoning` repeats the same text the details already carry, so the
        // details win and the provider's own segmentation survives.
        assert_eq!(thinking_texts(&response), vec!["step one", "step two"]);
    }

    #[test]
    fn openrouter_reasoning_string_becomes_a_thinking_block() {
        let response = from_raw(&json!({
            "id": "gen-openrouter-123",
            "model": "stealth/ox-alpha",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "reasoning": "thought about it"
                },
                "finish_reason": "stop"
            }]
        }))
        .expect("openrouter response should convert");

        assert_eq!(thinking_texts(&response), vec!["thought about it"]);
    }

    #[test]
    fn deepseek_reasoning_content_still_becomes_a_thinking_block() {
        let response = from_raw(&json!({
            "id": "chatcmpl-deepseek",
            "model": "deepseek-reasoner",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "42",
                    "reasoning_content": "let me work it out"
                },
                "finish_reason": "stop"
            }]
        }))
        .expect("deepseek response should convert");

        assert_eq!(thinking_texts(&response), vec!["let me work it out"]);
    }

    #[test]
    fn deepseek_reasoning_content_wins_over_a_bare_reasoning_field() {
        let response = from_raw(&json!({
            "id": "chatcmpl-deepseek",
            "model": "deepseek-reasoner",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "42",
                    "reasoning_content": "the real one",
                    "reasoning": "the other spelling"
                },
                "finish_reason": "stop"
            }]
        }))
        .expect("deepseek response should convert");

        assert_eq!(thinking_texts(&response), vec!["the real one"]);
    }

    #[test]
    fn blank_reasoning_content_produces_no_thinking_block() {
        let response = from_raw(&json!({
            "id": "chatcmpl-deepseek",
            "model": "deepseek-reasoner",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "42", "reasoning_content": "   "},
                "finish_reason": "stop"
            }]
        }))
        .expect("deepseek response should convert");

        assert!(thinking_texts(&response).is_empty());
    }

    #[test]
    fn plain_openai_response_without_reasoning_is_unchanged() {
        let response = from_raw(&json!({
            "id": "chatcmpl-openai",
            "model": "gpt-4o",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "hello"},
                "finish_reason": "stop"
            }]
        }))
        .expect("openai response should convert");

        assert!(thinking_texts(&response).is_empty());
    }

    #[test]
    fn encrypted_reasoning_details_carry_no_thinking_text() {
        let response = from_raw(&json!({
            "id": "gen-openrouter-123",
            "model": "stealth/ox-alpha",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "reasoning_details": [
                        {"type": "reasoning.encrypted", "data": "b3BhcXVl", "index": 0}
                    ]
                },
                "finish_reason": "stop"
            }]
        }))
        .expect("openrouter response should convert");

        assert!(thinking_texts(&response).is_empty());
    }
}

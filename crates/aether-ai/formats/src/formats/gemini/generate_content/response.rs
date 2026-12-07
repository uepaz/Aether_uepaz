use serde_json::{Map, Value, json};

use crate::{
    formats::context::FormatContext,
    formats::shared::citations::{
        canonical_citations_to_claude_citations, canonical_citations_to_openai_annotations,
    },
    protocol::canonical::{
        CLAUDE_EXTENSION_NAMESPACE, CanonicalContentBlock, CanonicalResponse,
        CanonicalResponseOutput, CanonicalRole, CanonicalStopReason, CanonicalUsage,
        OPENAI_RESPONSES_EXTENSION_NAMESPACE, canonical_extension_object_mut,
        canonical_usage_total_input_tokens, canonical_usage_total_tokens_for_inclusive_input,
        gemini_extensions, gemini_part_to_canonical_block, gemini_stop_reason_to_canonical,
        gemini_usage_to_canonical,
    },
};

/// Attach grounding to the original source Part. Partial tool-call normalization
/// can remove Parts, so `source_parts` is kept separately from canonical indexes.
fn attach_gemini_grounding_citations(
    candidate: &Map<String, Value>,
    content: &mut Vec<CanonicalContentBlock>,
    source_parts: &[Option<usize>],
) {
    let Some(grounding) = gemini_candidate_grounding(candidate) else {
        return;
    };
    let citations = super::grounding::citations(grounding, |segment| {
        let original = super::grounding::part_index(segment)?;
        let part = source_parts
            .iter()
            .position(|source| *source == Some(original))?;
        let CanonicalContentBlock::Text { text, .. } = &content[part] else {
            return None;
        };
        let (start, end, cited) = super::grounding::text_span(segment, text)?;
        Some(super::grounding::Anchor {
            part,
            start,
            end,
            text: cited.to_owned(),
        })
    });
    if citations.is_empty() {
        return;
    }
    // Retain unanchored sources even if the provider returned no answer text.
    // OpenAI targets reject them rather than inventing a span; Claude's loose
    // projection uses an explicitly synthetic citation with no sealed pointer.
    let fallback = content
        .iter()
        .position(|block| matches!(block, CanonicalContentBlock::Text { .. }))
        .unwrap_or_else(|| {
            content.push(CanonicalContentBlock::Text {
                text: String::new(),
                extensions: Default::default(),
            });
            content.len() - 1
        });
    for (part, citation) in citations {
        let CanonicalContentBlock::Text { extensions, .. } = &mut content[part.unwrap_or(fallback)]
        else {
            continue;
        };
        let citations = [citation];
        for (namespace, key, values) in [
            (
                OPENAI_RESPONSES_EXTENSION_NAMESPACE,
                "annotations",
                canonical_citations_to_openai_annotations(&citations),
            ),
            (
                CLAUDE_EXTENSION_NAMESPACE,
                "citations",
                canonical_citations_to_claude_citations(&citations),
            ),
        ] {
            canonical_extension_object_mut(extensions, namespace)
                .entry(key.to_owned())
                .or_insert_with(|| Value::Array(Vec::new()))
                .as_array_mut()
                .unwrap()
                .extend(values);
        }
        canonical_extension_object_mut(extensions, "aether")
            .insert("synthetic_claude_citations".to_owned(), Value::Bool(true));
    }
}

pub(crate) fn gemini_candidate_grounding(candidate: &Map<String, Value>) -> Option<&Value> {
    candidate
        .get("groundingMetadata")
        .or_else(|| candidate.get("grounding_metadata"))
}

pub fn from(body: &Value, _ctx: &FormatContext) -> Option<CanonicalResponse> {
    from_raw(body)
}

pub fn to(response: &CanonicalResponse, ctx: &FormatContext) -> Option<Value> {
    to_raw_with_strict(
        response,
        &ctx.report_context_value(),
        ctx.strict_format_conversion,
    )
}

/// Gemini CLI responses use this one known envelope. Do not search arbitrary
/// nested objects (tool arguments and metadata can contain the same names).
pub(crate) fn gemini_response_object(body: &Map<String, Value>) -> &Map<String, Value> {
    body.get("response")
        .and_then(Value::as_object)
        .filter(|response| {
            [
                "candidates",
                "usageMetadata",
                "usage_metadata",
                "promptFeedback",
                "prompt_feedback",
            ]
            .iter()
            .any(|key| response.contains_key(*key))
        })
        .unwrap_or(body)
}

/// Only explicit, documented prompt blocks are terminal. Ratings and the
/// protobuf default enum do not say that generation has finished.
pub(crate) fn gemini_prompt_block_reason(body: &Map<String, Value>) -> Option<&str> {
    let feedback = body
        .get("promptFeedback")
        .or_else(|| body.get("prompt_feedback"))
        .and_then(Value::as_object)?;
    let reason = feedback
        .get("blockReason")
        .or_else(|| feedback.get("block_reason"))
        .and_then(Value::as_str)?;
    matches!(
        reason,
        "SAFETY" | "OTHER" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "IMAGE_SAFETY"
    )
    .then_some(reason)
}

/// A prompt-level block is a completed provider response without candidates,
/// including the known Gemini CLI envelope. Consumers that decide when to
/// commit a stream must use the same predicate as response conversion.
pub fn gemini_prompt_block_reason_from_response(body_json: &Value) -> Option<&str> {
    let raw_body = body_json.as_object()?;
    if raw_body.contains_key("error") {
        return None;
    }
    let body = gemini_response_object(raw_body);
    if body.contains_key("error")
        || body
            .get("candidates")
            .is_some_and(|value| !value.as_array().is_some_and(Vec::is_empty))
    {
        return None;
    }
    gemini_prompt_block_reason(body)
}

pub fn from_raw(body_json: &Value) -> Option<CanonicalResponse> {
    let raw_body = body_json.as_object()?;
    if raw_body.contains_key("error") {
        return None;
    }
    let body = gemini_response_object(raw_body);
    if body.contains_key("error") {
        return None;
    }

    let prompt_block = gemini_prompt_block_reason_from_response(body_json);
    let candidates = match body.get("candidates") {
        Some(candidates) => candidates.as_array()?.as_slice(),
        None if prompt_block.is_some() => &[],
        None => return None,
    };
    let usage = gemini_usage_to_canonical(
        body.get("usageMetadata")
            .or_else(|| body.get("usage_metadata")),
    );
    let mut outputs = Vec::new();
    for (fallback_index, candidate) in candidates.iter().enumerate() {
        let candidate_object = candidate.as_object()?;
        let parts = candidate_object
            .get("content")
            .and_then(Value::as_object)
            .and_then(|content| content.get("parts"))
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let normalized_parts = super::partial_args::normalize_parts(parts).ok()?;
        // Normalization preserves non-call Parts verbatim and in order. Keep
        // their original indexes instead of indexing the shortened vector.
        let is_call = |part: &Value| {
            part.get("functionCall")
                .or_else(|| part.get("function_call"))
                .is_some_and(Value::is_object)
        };
        let mut originals = parts.iter().enumerate().filter(|(_, part)| !is_call(part));
        let normalized = normalized_parts.as_deref().unwrap_or(parts);
        let mut content = Vec::new();
        let mut source_parts = Vec::new();
        for (index, part) in normalized.iter().enumerate() {
            let original = if is_call(part) {
                None
            } else {
                originals
                    .next()
                    .filter(|(_, source)| *source == part)
                    .map(|(index, _)| index)
            };
            match gemini_part_to_canonical_block(part, index) {
                Some(block) => {
                    content.push(block);
                    source_parts.push(original);
                }
                None if part.get("functionResponse").is_some()
                    || part.get("function_response").is_some() =>
                {
                    // A malformed native result must not disappear beside a
                    // valid text part and turn a failed conversion into success.
                    return None;
                }
                None => {}
            }
        }
        attach_gemini_grounding_citations(candidate_object, &mut content, &source_parts);
        let mut stop_reason = candidate_object
            .get("finishReason")
            .or_else(|| candidate_object.get("finish_reason"))
            .and_then(Value::as_str)
            .and_then(gemini_stop_reason_to_canonical);
        if content
            .iter()
            .any(|block| matches!(block, CanonicalContentBlock::ToolUse { .. }))
            && stop_reason
                .as_ref()
                .is_none_or(|reason| matches!(reason, CanonicalStopReason::EndTurn))
        {
            stop_reason = Some(CanonicalStopReason::ToolUse);
        }
        let mut extensions = gemini_extensions(
            candidate_object,
            &["index", "content", "finishReason", "finish_reason"],
        );
        if let Some(raw_finish_reason) = candidate_object
            .get("finishReason")
            .or_else(|| candidate_object.get("finish_reason"))
            .cloned()
        {
            canonical_extension_object_mut(&mut extensions, "gemini")
                .insert("raw_finish_reason".to_string(), raw_finish_reason);
        }
        outputs.push(CanonicalResponseOutput {
            index: candidate_object
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|value| usize::try_from(value).ok())
                .unwrap_or(fallback_index),
            role: CanonicalRole::Assistant,
            content,
            stop_reason,
            extensions,
        });
    }
    outputs.retain(|output| {
        gemini_response_output_has_visible_content(output)
            || gemini_response_output_is_reasoning_exhausted_terminal(output, usage.as_ref())
    });
    if candidates.is_empty() && prompt_block.is_some() {
        outputs.push(CanonicalResponseOutput {
            index: 0,
            role: CanonicalRole::Assistant,
            content: Vec::new(),
            stop_reason: Some(CanonicalStopReason::ContentFiltered),
            extensions: Default::default(),
        });
    }
    if outputs.is_empty() {
        return None;
    }
    let content = outputs
        .first()
        .map(|output| output.content.clone())
        .unwrap_or_default();
    let stop_reason = outputs
        .first()
        .and_then(|output| output.stop_reason.clone());

    let mut canonical = CanonicalResponse {
        id: body
            .get("responseId")
            .or_else(|| body.get("response_id"))
            .or_else(|| body.get("_v1internal_response_id"))
            .or_else(|| raw_body.get("responseId"))
            .or_else(|| raw_body.get("response_id"))
            .and_then(Value::as_str)
            .unwrap_or("gemini-local-finalize")
            .to_string(),
        model: body
            .get("modelVersion")
            .or_else(|| body.get("model_version"))
            .or_else(|| raw_body.get("modelVersion"))
            .or_else(|| raw_body.get("model_version"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        outputs,
        content,
        stop_reason,
        usage,
        extensions: gemini_extensions(
            body,
            &[
                "responseId",
                "response_id",
                "_v1internal_response_id",
                "modelVersion",
                "model_version",
                "candidates",
                "usageMetadata",
                "usage_metadata",
            ],
        ),
    };
    if let Some(candidates) = body.get("candidates").cloned() {
        canonical_extension_object_mut(&mut canonical.extensions, "gemini")
            .insert("raw_candidates".to_string(), candidates);
    }
    Some(canonical)
}

fn gemini_response_output_has_visible_content(output: &CanonicalResponseOutput) -> bool {
    output.content.iter().any(|block| match block {
        CanonicalContentBlock::Text { text, .. } | CanonicalContentBlock::Thinking { text, .. } => {
            !text.trim().is_empty()
        }
        CanonicalContentBlock::ToolUse { .. }
        | CanonicalContentBlock::ToolResult { .. }
        | CanonicalContentBlock::Image { .. }
        | CanonicalContentBlock::File { .. }
        | CanonicalContentBlock::Audio { .. } => true,
        CanonicalContentBlock::Unknown { .. } => false,
    })
}

fn gemini_response_output_is_reasoning_exhausted_terminal(
    output: &CanonicalResponseOutput,
    usage: Option<&CanonicalUsage>,
) -> bool {
    matches!(output.stop_reason, Some(CanonicalStopReason::MaxTokens))
        && usage.is_some_and(|usage| usage.reasoning_tokens > 0)
        && output.content.iter().any(|block| match block {
            CanonicalContentBlock::Thinking {
                text,
                signature: Some(signature),
                ..
            } => text.trim().is_empty() && !signature.trim().is_empty(),
            CanonicalContentBlock::Text { text, extensions } => {
                text.trim().is_empty()
                    && crate::provider_compat::gemini_signature::extension_signature(extensions)
                        .is_some()
            }
            _ => false,
        })
}

pub fn to_raw(canonical: &CanonicalResponse, report_context: &Value) -> Option<Value> {
    to_raw_with_strict(
        canonical,
        report_context,
        crate::formats::context::strict_format_conversion(report_context).unwrap_or(false),
    )
}

fn to_raw_with_strict(
    canonical: &CanonicalResponse,
    report_context: &Value,
    strict: bool,
) -> Option<Value> {
    for block in canonical
        .content
        .iter()
        .chain(canonical.outputs.iter().flat_map(|output| &output.content))
    {
        let native_grounding = canonical
            .extensions
            .get("gemini")
            .and_then(|value| value.get("raw_candidates"))
            .is_some();
        if !native_grounding {
            if let CanonicalContentBlock::Text { extensions, .. } = block {
                if extensions
                    .get(OPENAI_RESPONSES_EXTENSION_NAMESPACE)
                    .and_then(|value| value.get("annotations"))
                    .and_then(Value::as_array)
                    .is_some_and(|annotations| !annotations.is_empty())
                    || extensions
                        .get(CLAUDE_EXTENSION_NAMESPACE)
                        .and_then(|value| value.get("citations"))
                        .and_then(Value::as_array)
                        .is_some_and(|citations| !citations.is_empty())
                {
                    return None;
                }
            }
        }
        if let Some(audio) = crate::formats::openai::chat::audio::block_audio(block) {
            crate::formats::openai::chat::audio::validate_metadata_projection(audio, strict)
                .ok()?;
        }
    }
    let mut response = canonical_to_gemini_response(canonical, report_context)?;
    if let Some(object) = response.as_object_mut() {
        if let Some(gemini) = canonical
            .extensions
            .get("gemini")
            .and_then(Value::as_object)
        {
            for (key, value) in gemini {
                if key == "raw_candidates" || object.contains_key(key) {
                    continue;
                }
                object.insert(key.clone(), value.clone());
            }
        }
    }
    Some(response)
}

fn canonical_to_gemini_response(
    canonical: &CanonicalResponse,
    report_context: &Value,
) -> Option<Value> {
    let outputs = if canonical.outputs.is_empty() {
        vec![CanonicalResponseOutput {
            index: 0,
            role: crate::protocol::canonical::CanonicalRole::Assistant,
            content: canonical.content.clone(),
            stop_reason: canonical.stop_reason.clone(),
            extensions: Default::default(),
        }]
    } else {
        canonical.outputs.clone()
    };
    let from_responses = canonical
        .extensions
        .contains_key(OPENAI_RESPONSES_EXTENSION_NAMESPACE);
    // A native Gemini reply is authoritative. For translated replies Google's
    // default is to hide thought summaries unless the client opted into them.
    let include_thoughts = canonical.extensions.contains_key("gemini")
        || gemini_response_includes_thoughts(report_context);
    let mut candidates = Vec::new();
    for output in outputs {
        let hidden_thoughts = !include_thoughts
            && output
                .content
                .iter()
                .any(|block| {
                    matches!(block, CanonicalContentBlock::Thinking { text, .. } if !text.trim().is_empty())
                });
        let mut parts = Vec::new();
        for block in &output.content {
            if !include_thoughts && matches!(block, CanonicalContentBlock::Thinking { .. }) {
                continue;
            }
            if let Some(audio) = crate::formats::openai::chat::audio::block_audio(block) {
                let CanonicalContentBlock::Audio { format, .. } = block else {
                    unreachable!()
                };
                let format = format.as_deref().or_else(|| {
                    crate::formats::openai::chat::audio::output_audio_format(report_context)
                });
                parts.extend(
                    crate::formats::openai::chat::audio::gemini_audio_parts(audio, format).ok()?,
                );
            } else if let Some(part) = canonical_block_to_gemini_part(block) {
                parts.push(part);
            }
        }
        // A placeholder for an empty candidate must not hide a lost Responses answer.
        if from_responses {
            let has_content = parts.iter().any(|part| {
                part.get("text")
                    .and_then(Value::as_str)
                    .is_none_or(|text| !text.trim().is_empty())
            });
            let has_empty_finish = matches!(
                output.stop_reason,
                Some(
                    CanonicalStopReason::ContentFiltered
                        | CanonicalStopReason::MaxTokens
                        | CanonicalStopReason::Refusal
                )
            ) && (parts.len() == output.content.len()
                || gemini_response_output_is_reasoning_exhausted_terminal(
                    &output,
                    canonical.usage.as_ref(),
                ));
            if !has_content && !has_empty_finish && !hidden_thoughts {
                continue;
            }
        }
        if parts.is_empty() {
            parts.push(json!({ "text": "" }));
        }
        let mut candidate = json!({
            "index": output.index,
            "content": {
                "role": "model",
                "parts": parts,
            },
            "finishReason": canonical_stop_reason_to_gemini(
                output.stop_reason.as_ref().or(canonical.stop_reason.as_ref())
            ),
        });
        if let Some(candidate_object) = candidate.as_object_mut() {
            if let Some(gemini) = output.extensions.get("gemini").and_then(Value::as_object) {
                if let Some(raw_finish_reason) = gemini.get("raw_finish_reason").cloned() {
                    candidate_object.insert("finishReason".to_string(), raw_finish_reason);
                }
                for (key, value) in gemini {
                    if key == "raw_finish_reason" {
                        continue;
                    }
                    candidate_object.entry(key.clone()).or_insert(value.clone());
                }
            }
        }
        candidates.push(candidate);
    }
    if candidates.is_empty() {
        return None;
    }

    let mut response = Map::new();
    response.insert(
        "responseId".to_string(),
        Value::String(if canonical.id.trim().is_empty() {
            "resp-local-finalize".to_string()
        } else {
            canonical.id.clone()
        }),
    );
    response.insert(
        "modelVersion".to_string(),
        Value::String(
            if canonical.model.trim().is_empty() || canonical.model == "unknown" {
                report_context
                    .get("mapped_model")
                    .and_then(Value::as_str)
                    .or_else(|| report_context.get("model").and_then(Value::as_str))
                    .unwrap_or("unknown")
                    .to_string()
            } else {
                canonical.model.clone()
            },
        ),
    );
    response.insert("candidates".to_string(), Value::Array(candidates));
    if let Some(usage) = &canonical.usage {
        response.insert(
            "usageMetadata".to_string(),
            canonical_usage_to_gemini_usage_metadata(usage),
        );
    }
    Some(Value::Object(response))
}

pub(crate) fn gemini_response_includes_thoughts(report_context: &Value) -> bool {
    let Some(request) = report_context.get("original_request_body") else {
        return false;
    };
    // Gemini CLI / Antigravity wrap the GenerateContent request at this known
    // boundary. Do not search arbitrary nested objects for an opt-in flag.
    let request = if request.get("contents").is_none()
        && request
            .pointer("/request/contents")
            .is_some_and(Value::is_array)
    {
        &request["request"]
    } else {
        request
    };
    request
        .get("generationConfig")
        .or_else(|| request.get("generation_config"))
        .and_then(|config| {
            config
                .get("thinkingConfig")
                .or_else(|| config.get("thinking_config"))
        })
        .and_then(|thinking| {
            thinking
                .get("includeThoughts")
                .or_else(|| thinking.get("include_thoughts"))
        })
        .and_then(Value::as_bool)
        == Some(true)
}

fn canonical_block_to_gemini_part(block: &CanonicalContentBlock) -> Option<Value> {
    match block {
        CanonicalContentBlock::Text { text, extensions } => {
            let mut part = json!({"text":text});
            if let Some(signature) =
                crate::provider_compat::gemini_signature::extension_signature(extensions)
            {
                part["thoughtSignature"] = json!(signature);
            }
            Some(part)
        }
        CanonicalContentBlock::Thinking {
            text,
            signature,
            extensions,
            ..
        } => {
            if text.trim().is_empty() {
                return None;
            }
            let mut part = Map::new();
            part.insert("text".to_string(), Value::String(text.clone()));
            part.insert("thought".to_string(), Value::Bool(true));
            if let Some(signature) = signature
                .as_ref()
                .filter(|value| !value.is_empty() && extensions.contains_key("gemini"))
            {
                part.insert(
                    "thoughtSignature".to_string(),
                    Value::String(signature.clone()),
                );
            }
            Some(Value::Object(part))
        }
        CanonicalContentBlock::ToolUse {
            id,
            name,
            input,
            extensions,
        } => {
            let mut part = json!({
                "functionCall": {"id":id, "name":name, "args":gemini_function_args(input)},
            });
            if let Some(signature) =
                crate::provider_compat::gemini_signature::extension_signature(extensions)
            {
                part["thoughtSignature"] = json!(signature);
            }
            Some(part)
        }
        CanonicalContentBlock::ToolResult {
            tool_use_id,
            name,
            output,
            content_text,
            is_error,
            extensions,
        } => {
            let mut response =
                crate::protocol::canonical::canonical_tool_result_to_gemini_function_response(
                    tool_use_id,
                    name.as_deref().unwrap_or(tool_use_id),
                    output.as_ref(),
                    content_text.as_deref(),
                    *is_error,
                    extensions,
                )?;
            // Preserve the existing response projection for plain objects.
            // Request histories use a result wrapper; native Gemini results
            // instead retain their original response envelope verbatim.
            if !*is_error && !crate::protocol::canonical::is_gemini_tool_result(extensions) {
                if let Some(output) = output.as_ref().filter(|output| output.is_object()) {
                    response["response"] = output.clone();
                }
            }
            Some(json!({"functionResponse":response}))
        }
        CanonicalContentBlock::Image {
            data,
            url,
            media_type,
            ..
        } => canonical_media_to_gemini_part(
            media_type.as_deref().unwrap_or("image/png"),
            data.as_deref(),
            url.as_deref(),
        ),
        CanonicalContentBlock::File {
            data,
            file_url,
            media_type,
            ..
        } => canonical_media_to_gemini_part(
            media_type.as_deref().unwrap_or("application/octet-stream"),
            data.as_deref(),
            file_url.as_deref(),
        ),
        CanonicalContentBlock::Audio {
            data, media_type, ..
        } => canonical_media_to_gemini_part(
            media_type.as_deref().unwrap_or("audio/mpeg"),
            data.as_deref(),
            None,
        ),
        CanonicalContentBlock::Unknown {
            raw_type, payload, ..
        } if raw_type == "refusal" => {
            let text = payload.get("refusal")?.as_str()?;
            (!text.trim().is_empty()).then(|| json!({ "text": text }))
        }
        CanonicalContentBlock::Unknown { .. } => None,
    }
}

fn canonical_media_to_gemini_part(
    media_type: &str,
    data: Option<&str>,
    url: Option<&str>,
) -> Option<Value> {
    if let Some(data) = data.filter(|value| !value.is_empty()) {
        return Some(json!({
            "inlineData": {
                "mimeType": media_type,
                "data": data,
            }
        }));
    }
    Some(json!({
        "fileData": {
            "mimeType": media_type,
            "fileUri": url.filter(|value| !value.is_empty())?,
        }
    }))
}

fn gemini_function_args(input: &Value) -> Value {
    match input {
        Value::Object(_) => input.clone(),
        Value::Null => json!({}),
        other => json!({ "value": other.clone() }),
    }
}

fn canonical_stop_reason_to_gemini(reason: Option<&CanonicalStopReason>) -> Value {
    Value::String(
        match reason {
            Some(CanonicalStopReason::MaxTokens) => "MAX_TOKENS",
            Some(CanonicalStopReason::ContentFiltered) | Some(CanonicalStopReason::Refusal) => {
                "SAFETY"
            }
            Some(CanonicalStopReason::Unknown) => "OTHER",
            _ => "STOP",
        }
        .to_string(),
    )
}

fn canonical_usage_to_gemini_usage_metadata(usage: &CanonicalUsage) -> Value {
    let input_tokens = canonical_usage_total_input_tokens(usage);
    let mut out = Map::new();
    out.insert("promptTokenCount".to_string(), Value::from(input_tokens));
    out.insert(
        "candidatesTokenCount".to_string(),
        Value::from(usage.output_tokens.saturating_sub(usage.reasoning_tokens)),
    );
    out.insert(
        "totalTokenCount".to_string(),
        Value::from(canonical_usage_total_tokens_for_inclusive_input(
            usage,
            input_tokens,
        )),
    );
    if usage.cache_read_tokens > 0 {
        out.insert(
            "cachedContentTokenCount".to_string(),
            Value::from(usage.cache_read_tokens),
        );
    }
    if usage.reasoning_tokens > 0 {
        out.insert(
            "thoughtsTokenCount".to_string(),
            Value::from(usage.reasoning_tokens),
        );
    }
    Value::Object(out)
}

#[cfg(test)]
#[path = "prompt_feedback_tests.rs"]
mod prompt_feedback_tests;

#[cfg(test)]
mod tests {
    #[test]
    fn round14_gemini_prompt_block_without_candidates_is_a_completed_refusal() {
        let body = serde_json::json!({"responseId":"blocked-1","modelVersion":"gemini-model",
            "promptFeedback":{"blockReason":"SAFETY"},
            "usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":0,"totalTokenCount":2}});
        let original = body.clone();
        let converted = crate::convert_response(
            "gemini:generate_content",
            "openai:chat",
            &body,
            &crate::FormatContext::default(),
        )
        .expect("an explicit prompt block is a valid terminal response without candidates");
        assert_eq!(converted["choices"][0]["finish_reason"], "content_filter");
        assert!(
            converted["choices"][0]["message"]["content"]
                .as_str()
                .is_none_or(str::is_empty),
            "do not invent a provider refusal explanation"
        );
        assert_eq!(converted["usage"]["prompt_tokens"], 2);
        assert_eq!(converted["usage"]["completion_tokens"], 0);
        assert_eq!(converted["usage"]["total_tokens"], 2);
        assert_eq!(body, original);
    }

    #[test]
    fn round10_gemini_json_snake_fields_preserve_identity_usage_and_business_arguments() {
        let arguments = serde_json::json!({"business_key":1,"function_call":{"response_id":"business"},
            "schema":{"model_version":"unchanged"},"response":{"usage_metadata":{"count":9}}});
        let body = serde_json::json!({"response_id":"resp_snake","model_version":"gemini-upstream",
            "candidates":[{"index":0,"content":{"role":"model","parts":[{"function_call":{
                "id":"c","name":"lookup","args":arguments}}]},"finish_reason":"STOP"}],
            "usage_metadata":{"prompt_token_count":2,"candidates_token_count":3,"total_token_count":5}});
        let original = body.clone();
        let response = super::from_raw(&body).expect("snake response is valid");
        assert_eq!(response.id, "resp_snake");
        assert_eq!(response.model, "gemini-upstream");
        let usage = response.usage.as_ref().expect("snake usage retained");
        assert_eq!(
            (usage.input_tokens, usage.output_tokens, usage.total_tokens),
            (2, 3, 5)
        );
        assert!(matches!(
            response.stop_reason,
            Some(super::CanonicalStopReason::ToolUse)
        ));
        let super::CanonicalContentBlock::ToolUse {
            id, name, input, ..
        } = &response.content[0]
        else {
            panic!("function_call must be parsed as a native tool call")
        };
        assert_eq!(id, "c");
        assert_eq!(name, "lookup");
        assert_eq!(input, &arguments);
        assert_eq!(body, original, "parsing never rewrites input/business JSON");
    }

    #[test]
    fn round10_gemini_json_camel_fields_take_precedence_over_proto_aliases() {
        let body = serde_json::json!({"responseId":"camel-id","response_id":"snake-id",
            "modelVersion":"camel-model","model_version":"snake-model",
            "candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},
                "finishReason":"STOP","finish_reason":"MAX_TOKENS"}],
            "usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":3,"totalTokenCount":5},
            "usage_metadata":{"prompt_token_count":20,"candidates_token_count":30,"total_token_count":50}});
        let response = super::from_raw(&body).unwrap();
        assert_eq!(response.id, "camel-id");
        assert_eq!(response.model, "camel-model");
        let usage = response.usage.unwrap();
        assert_eq!(
            (usage.input_tokens, usage.output_tokens, usage.total_tokens),
            (2, 3, 5)
        );
        assert!(matches!(
            response.stop_reason,
            Some(super::CanonicalStopReason::EndTurn)
        ));
    }

    #[test]
    fn round9_invalid_native_function_response_does_not_disappear_beside_text() {
        for key in ["functionResponse", "function_response"] {
            let mut result = serde_json::json!({});
            result[key] = serde_json::json!({"id":"call_1","name":"lookup","response":{"ok":true},
                "parts":[{"inlineData":{"mimeType":"image/png","data":"eA=="},
                    "fileData":{"mimeType":"image/png","fileUri":"https://example.test/a.png"}}]});
            let source = serde_json::json!({"responseId":"r","modelVersion":"gemini-3-pro",
                "candidates":[{"content":{"role":"model","parts":[{"text":"visible"},result]},"finishReason":"STOP"}]});
            assert!(super::from_raw(&source).is_none());
        }
    }

    #[test]
    fn round9_gemini_function_response_keeps_result_and_business_siblings() {
        for business in [
            serde_json::json!({"result":{"value":1},"status":"ok","count":2}),
            serde_json::json!({"result":"text","parts":[{"inlineData":{"mimeType":"image/png","data":"business-only"}}],"inlineData":{"data":"also-business"}}),
        ] {
            let source = serde_json::json!({"responseId":"r","modelVersion":"gemini-3-pro",
                "candidates":[{"index":0,"content":{"role":"model","parts":[{"functionResponse":{
                    "id":"call_1","name":"lookup","response":business
                }}]},"finishReason":"STOP"}]});
            let canonical = super::from_raw(&source).unwrap();
            let rebuilt = super::to_raw(&canonical, &serde_json::json!({})).unwrap();
            let response = &rebuilt["candidates"][0]["content"]["parts"][0]["functionResponse"];
            assert_eq!(response["response"], business);
            assert!(
                response.get("parts").is_none(),
                "business JSON is not a media declaration"
            );
        }
    }

    #[test]
    fn round9_gemini_function_response_native_media_survives_canonical_roundtrip() {
        for snake in [false, true] {
            let (function_key, inline_key, mime_key, display_key) = if snake {
                (
                    "function_response",
                    "inline_data",
                    "mime_type",
                    "display_name",
                )
            } else {
                ("functionResponse", "inlineData", "mimeType", "displayName")
            };
            let mut blob = serde_json::json!({"data":"iVBORw0KGgo="});
            blob[mime_key] = "image/png".into();
            blob[display_key] = "preview.png".into();
            let mut media = serde_json::json!({});
            media[inline_key] = blob;
            let business =
                serde_json::json!({"description":"preview","image":{"$ref":"preview.png"}});
            let mut part = serde_json::json!({});
            part[function_key] = serde_json::json!({"id":"call_1","name":"lookup","response":business,"parts":[media]});
            let source = serde_json::json!({"responseId":"r","modelVersion":"gemini-3-pro",
                "candidates":[{"index":0,"content":{"role":"model","parts":[part]},"finishReason":"STOP"}]});
            let canonical = super::from_raw(&source).unwrap();
            let rebuilt = super::to_raw(&canonical, &serde_json::json!({})).unwrap();
            let response = &rebuilt["candidates"][0]["content"]["parts"][0]["functionResponse"];
            assert_eq!(response["id"], "call_1");
            assert_eq!(response["name"], "lookup");
            assert_eq!(response["response"], business);
            let parts = response["parts"]
                .as_array()
                .expect("native media must not disappear");
            assert_eq!(parts.len(), 1);
            let blob = parts[0]
                .get("inlineData")
                .or_else(|| parts[0].get("inline_data"))
                .unwrap();
            assert_eq!(blob["data"], "iVBORw0KGgo=");
            assert_eq!(
                blob.get("mimeType")
                    .or_else(|| blob.get("mime_type"))
                    .unwrap(),
                "image/png"
            );
            assert_eq!(
                blob.get("displayName")
                    .or_else(|| blob.get("display_name"))
                    .unwrap(),
                "preview.png"
            );
        }
    }

    #[test]
    fn wrapped_gemini_clients_control_translated_json_thoughts_at_known_request_boundary() {
        let source = serde_json::json!({"id":"c","model":"m","choices":[{
            "message":{"role":"assistant","content":"answer","reasoning_text":"thought"},"finish_reason":"stop"
        }]});
        let canonical = crate::formats::openai::chat::response::from_raw(&source).unwrap();
        for snake in [false, true] {
            for include in [None, Some(false), Some(true)] {
                let mut request =
                    serde_json::json!({"contents":[{"role":"user","parts":[{"text":"q"}]}]});
                if let Some(include) = include {
                    let (generation, thinking, flag) = if snake {
                        ("generation_config", "thinking_config", "include_thoughts")
                    } else {
                        ("generationConfig", "thinkingConfig", "includeThoughts")
                    };
                    request[generation] = serde_json::json!({});
                    request[generation][thinking] = serde_json::json!({});
                    request[generation][thinking][flag] = serde_json::json!(include);
                }
                let context =
                    serde_json::json!({"original_request_body":{"project":"p","request":request}});
                let response = super::to_raw(&canonical, &context).unwrap();
                let parts = response["candidates"][0]["content"]["parts"]
                    .as_array()
                    .unwrap();
                assert_eq!(
                    parts.iter().any(|part| part["thought"] == true),
                    include == Some(true)
                );
                assert!(parts.iter().any(|part| part["text"] == "answer"));
            }
        }
        for request in [
            serde_json::json!({"metadata":{"request":{"contents":[],"generationConfig":{"thinkingConfig":{"includeThoughts":true}}}}}),
            serde_json::json!({"request":{"generationConfig":{"thinkingConfig":{"includeThoughts":true}}}}),
            serde_json::json!({"contents":[],"generationConfig":{"thinkingConfig":{"includeThoughts":false}},"request":{"contents":[],"generationConfig":{"thinkingConfig":{"includeThoughts":true}}}}),
        ] {
            assert!(!super::gemini_response_includes_thoughts(
                &serde_json::json!({"original_request_body":request})
            ));
        }
    }

    #[test]
    fn translated_thoughts_require_opt_in_but_keep_usage_and_empty_candidate() {
        let source = serde_json::json!({"id":"c", "model":"m", "choices":[{
            "message":{"role":"assistant", "content":null, "reasoning_text":"private thought"},
            "finish_reason":"length"}], "usage":{"prompt_tokens":2,"completion_tokens":4,
                "completion_tokens_details":{"reasoning_tokens":4}}});
        let canonical = crate::formats::openai::chat::response::from_raw(&source).unwrap();
        for include in [None, Some(false), Some(true)] {
            let mut context = serde_json::json!({"original_request_body":{}});
            if let Some(include) = include {
                context["original_request_body"]["generationConfig"] =
                    serde_json::json!({"thinkingConfig":{"includeThoughts":include}});
            }
            let response = super::to_raw(&canonical, &context).unwrap();
            assert_eq!(response["candidates"][0]["finishReason"], "MAX_TOKENS");
            assert_eq!(response["usageMetadata"]["thoughtsTokenCount"], 4);
            assert_eq!(
                response["candidates"][0]["content"]["parts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|part| part["thought"] == true),
                include == Some(true)
            );
        }
        let native = serde_json::json!({"responseId":"g", "modelVersion":"gemini", "candidates":[{
            "content":{"role":"model","parts":[{"text":"native thought","thought":true}]},"finishReason":"STOP"}]});
        let canonical = super::from_raw(&native).unwrap();
        assert_eq!(
            super::to_raw(&canonical, &serde_json::json!({})).unwrap()["candidates"][0]["content"]
                ["parts"][0]["thought"],
            true
        );
    }

    use super::*;
    use crate::CanonicalContentBlock;

    /// Gemini omits `groundingSupports` when it cannot anchor the answer to a
    /// span. The sources are still real, so they must survive unanchored
    /// rather than be dropped for lacking offsets.
    #[test]
    fn grounding_without_supports_still_yields_unanchored_citations() {
        let body = json!({
            "responseId": "resp-unanchored",
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "Rust 1.95 is current."}]},
                "finishReason": "STOP",
                "groundingMetadata": {
                    "groundingChunks": [
                        {"web": {"uri": "https://blog.rust-lang.org/", "title": "Rust Blog"}},
                        {"web": {"title": "no uri here"}}
                    ]
                }
            }]
        });

        let canonical = from_raw(&body).expect("canonical");
        let CanonicalContentBlock::Text { extensions, .. } = &canonical.outputs[0].content[0]
        else {
            panic!("expected a text block");
        };

        assert_eq!(
            extensions["claude"]["citations"],
            json!([{
                "type": "web_search_result_location",
                "url": "https://blog.rust-lang.org/",
                "title": "Rust Blog",
                "cited_text": "",
                "encrypted_index": "",
            }])
        );
        assert_eq!(
            extensions["openai_responses"]["annotations"],
            json!([{
                "type": "url_citation",
                "url": "https://blog.rust-lang.org/",
                "title": "Rust Blog",
            }])
        );
        assert_eq!(extensions["aether"]["synthetic_claude_citations"], true);
        // Retaining unanchored evidence internally does not make an OpenAI
        // annotation without its mandatory answer indices valid on the wire.
        for target in ["openai:chat", "openai:responses"] {
            assert!(
                crate::convert_response(
                    "gemini:generate_content",
                    target,
                    &body,
                    &FormatContext::default(),
                )
                .is_err()
            );
        }
    }

    #[test]
    fn gemini_response_without_visible_parts_is_not_success() {
        let body = json!({
            "candidates": [{
                "content": {"role": "model"},
                "finishReason": "MAX_TOKENS"
            }],
            "usageMetadata": {
                "promptTokenCount": 8,
                "candidatesTokenCount": 1,
                "thoughtsTokenCount": 25,
                "totalTokenCount": 34
            },
            "modelVersion": "gemini-3-flash-preview",
            "responseId": "resp-empty"
        });

        assert!(from_raw(&body).is_none());
    }

    #[test]
    fn gemini_response_with_only_thought_parts_is_success() {
        let body = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{"text": "hidden plan", "thought": true}]
                },
                "finishReason": "MAX_TOKENS"
            }],
            "modelVersion": "gemini-3-flash-preview",
            "responseId": "resp-thought-only"
        });

        let canonical = from_raw(&body).expect("thought text is representable output");
        assert!(matches!(
            canonical.content.first(),
            Some(CanonicalContentBlock::Thinking { text, .. }) if text == "hidden plan"
        ));
        assert!(matches!(
            canonical.stop_reason,
            Some(CanonicalStopReason::MaxTokens)
        ));

        let openai = crate::canonical_to_openai_chat_response(&canonical);
        assert_eq!(
            openai["choices"][0]["message"]["reasoning_content"],
            "hidden plan"
        );
        assert_eq!(openai["choices"][0]["finish_reason"], "length");
    }

    #[test]
    fn gemini_response_with_signature_only_reasoning_exhaustion_is_success() {
        let body = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{
                        "text": "",
                        "thoughtSignature": "opaque-thought-signature"
                    }]
                },
                "finishReason": "MAX_TOKENS"
            }],
            "usageMetadata": {
                "promptTokenCount": 22,
                "thoughtsTokenCount": 29,
                "totalTokenCount": 51
            },
            "modelVersion": "gemini-3.7-flash-tiered",
            "responseId": "resp-signature-only"
        });

        let canonical = from_raw(&body).expect("reasoning exhaustion is a valid terminal");
        assert!(
            matches!(canonical.content.first(), Some(CanonicalContentBlock::Text {
            text, extensions,
        }) if text.is_empty()
            && crate::provider_compat::gemini_signature::extension_signature(extensions)
                == Some("opaque-thought-signature"))
        );
        assert!(matches!(
            canonical.stop_reason,
            Some(CanonicalStopReason::MaxTokens)
        ));
        assert_eq!(
            canonical.usage.as_ref().map(|usage| usage.reasoning_tokens),
            Some(29)
        );

        let openai = crate::canonical_to_openai_chat_response(&canonical);
        assert_eq!(openai["choices"][0]["finish_reason"], "length");
        assert_eq!(
            openai["usage"]["completion_tokens_details"]["reasoning_tokens"],
            29
        );
    }

    #[test]
    fn gemini_signature_only_terminal_without_reasoning_usage_is_not_success() {
        let body = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{
                        "text": "",
                        "thoughtSignature": "opaque-thought-signature"
                    }]
                },
                "finishReason": "MAX_TOKENS"
            }],
            "usageMetadata": {
                "promptTokenCount": 22,
                "thoughtsTokenCount": 0,
                "totalTokenCount": 22
            }
        });

        assert!(from_raw(&body).is_none());
    }

    #[test]
    fn gemini_response_with_function_call_is_visible_output() {
        let body = json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{
                        "functionCall": {
                            "name": "lookup",
                            "args": {"query": "weather"}
                        }
                    }]
                },
                "finishReason": "STOP"
            }],
            "modelVersion": "gemini-3-flash-preview",
            "responseId": "resp-tool"
        });

        let canonical = from_raw(&body).expect("function call should be visible output");
        assert!(matches!(
            canonical.content.first(),
            Some(CanonicalContentBlock::ToolUse { name, .. }) if name == "lookup"
        ));
    }
}

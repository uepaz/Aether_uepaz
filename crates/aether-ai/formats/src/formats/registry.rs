use serde_json::{Map, Value};

use crate::formats::openai::namespace::NamespaceToolAliases;
use crate::formats::{
    aliyun,
    claude::messages as claude_messages,
    doubao,
    gemini::{self, generate_content as gemini_generate_content},
    id::FormatId,
    jina,
    openai::{self, chat as openai_chat, responses as openai_responses},
};
use crate::protocol::canonical::{
    CanonicalContentBlock, CanonicalEmbeddingInput, CanonicalRequest, CanonicalResponse,
    CanonicalStopReason,
};

pub use crate::formats::context::{
    ConversionFieldStatus, ConversionReport, Converted, FormatContext, FormatError,
    ResponseConversionAction, ResponseConversionRule,
};

#[cfg(test)]
#[path = "request_compat_tests.rs"]
mod request_compat_tests;

pub fn parse_request(
    source_format: &str,
    body: &Value,
    ctx: &FormatContext,
) -> Result<CanonicalRequest, FormatError> {
    let source = parse_format(source_format)?;
    match source {
        FormatId::OpenAiChat => openai_chat::request::from(body, ctx),
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact => {
            openai_responses::request::from(body, ctx)
        }
        FormatId::ClaudeMessages => claude_messages::request::from(body, ctx),
        FormatId::GeminiGenerateContent => gemini_generate_content::request::from(body, ctx),
        FormatId::OpenAiEmbedding => openai::embedding::request::from(body, ctx),
        FormatId::JinaEmbedding => jina::embedding::request::from(body, ctx),
        FormatId::OpenAiRerank => openai::rerank::request::from(body, ctx),
        FormatId::JinaRerank => jina::rerank::request::from(body, ctx),
        FormatId::GeminiEmbedding => gemini::embedding::request::from(body, ctx),
        FormatId::DoubaoEmbedding => doubao::embedding::request::from(body, ctx),
        FormatId::AliyunMultimodalEmbedding => aliyun::embedding::request::from(body, ctx),
        FormatId::OpenAiRealtime
        | FormatId::OpenAiSearch
        | FormatId::CodexLive
        | FormatId::GeminiInteractions => None,
    }
    .ok_or_else(|| FormatError::RequestParseFailed {
        format: source.as_str().to_string(),
    })
}

pub fn emit_request(
    target_format: &str,
    request: &CanonicalRequest,
    ctx: &FormatContext,
) -> Result<Value, FormatError> {
    emit_request_inner(target_format, request, &ctx.without_runtime_request_edits())
}

fn emit_request_inner(
    target_format: &str,
    request: &CanonicalRequest,
    ctx: &FormatContext,
) -> Result<Value, FormatError> {
    let target = parse_format(target_format)?;
    validate_request_video_target(target, target, request)?;
    if ctx.strict_format_conversion {
        validate_json_value_target("canonical", target, request)?;
    }
    match target {
        FormatId::OpenAiChat => openai_chat::request::to(request, ctx),
        FormatId::OpenAiResponses => openai_responses::request::to(request, ctx),
        FormatId::OpenAiResponsesCompact => openai_responses::request::to_compact(request, ctx),
        FormatId::ClaudeMessages => claude_messages::request::to(request, ctx),
        FormatId::GeminiGenerateContent => gemini_generate_content::request::to(request, ctx),
        FormatId::OpenAiEmbedding => openai::embedding::request::to(request, ctx),
        FormatId::JinaEmbedding => jina::embedding::request::to(request, ctx),
        FormatId::OpenAiRerank => openai::rerank::request::to(request, ctx),
        FormatId::JinaRerank => jina::rerank::request::to(request, ctx),
        FormatId::GeminiEmbedding => gemini::embedding::request::to(request, ctx),
        FormatId::DoubaoEmbedding => doubao::embedding::request::to(request, ctx),
        FormatId::AliyunMultimodalEmbedding => aliyun::embedding::request::to(request, ctx),
        FormatId::OpenAiRealtime
        | FormatId::OpenAiSearch
        | FormatId::CodexLive
        | FormatId::GeminiInteractions => None,
    }
    .ok_or_else(|| FormatError::RequestEmitFailed {
        format: target.as_str().to_string(),
    })
}

pub fn parse_request_pure(
    source_format: &str,
    body: &Value,
) -> Result<CanonicalRequest, FormatError> {
    parse_request(source_format, body, &FormatContext::default())
}

pub fn emit_request_pure(
    target_format: &str,
    request: &CanonicalRequest,
) -> Result<Value, FormatError> {
    emit_request_inner(target_format, request, &FormatContext::default())
}

pub fn convert_request_pure(
    source_format: &str,
    target_format: &str,
    body: &Value,
) -> Result<Converted<Value>, FormatError> {
    convert_request_pure_with_context(
        source_format,
        target_format,
        body,
        &FormatContext::default(),
    )
}

pub fn convert_request_pure_with_context(
    source_format: &str,
    target_format: &str,
    body: &Value,
    ctx: &FormatContext,
) -> Result<Converted<Value>, FormatError> {
    let pure_ctx = ctx.without_runtime_request_edits();
    let source = parse_format(source_format)?;
    let target = parse_format(target_format)?;
    let normalized_body = normalize_openai_responses_to_chat_body(source, target, body)?;
    let request = parse_request(source_format, &normalized_body, &pure_ctx)?;
    validate_openai_responses_target_contract(target_format, &normalized_body)?;
    validate_request_conversion(
        source_format,
        target_format,
        &normalized_body,
        &request,
        ctx.mapped_model.as_deref(),
    )?;
    let value = emit_request_inner(target_format, &request, &pure_ctx)?;
    let report = build_request_conversion_report(source_format, target_format, body, &value);
    Ok(Converted { value, report })
}

pub fn convert_request(
    source_format: &str,
    target_format: &str,
    body: &Value,
    ctx: &FormatContext,
) -> Result<Value, FormatError> {
    let source = parse_format(source_format)?;
    let target = parse_format(target_format)?;
    let direct_target = matches!(
        target,
        FormatId::OpenAiChat | FormatId::ClaudeMessages | FormatId::GeminiGenerateContent
    );
    let expanded_body = if matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && direct_target
    {
        Some(
            openai_responses::history::expand_previous_response_for_chat(
                body,
                ctx.history_scope.as_deref(),
            )
            .map_err(|reason| FormatError::UnsupportedField {
                format: source.as_str().to_string(),
                field: "previous_response_id".to_string(),
                reason,
            })?,
        )
    } else {
        None
    };
    let body = expanded_body.as_ref().unwrap_or(body);
    let loaded_body = if !ctx.strict_format_conversion
        && direct_target
        && matches!(
            source,
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
        ) {
        crate::provider_compat::tool_search::lift_additional_tools(body)
    } else {
        body.clone()
    };
    let loaded_body = if matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && !matches!(
        target,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) {
        crate::provider_compat::codex_backend::prepare_cross_format_responses(
            &loaded_body,
            ctx.strict_format_conversion,
        )
        .map_err(|reason| FormatError::LossyConversionBlocked {
            source_format: source.as_str().into(),
            target_format: target.as_str().into(),
            field: "input".into(),
            reason: reason.into(),
        })?
    } else {
        loaded_body
    };
    let normalized_body = normalize_openai_responses_to_chat_body(source, target, &loaded_body)?;
    let normalized_body = crate::provider_compat::custom_tools::prepare_cross_format_custom(
        source.as_str(),
        target.as_str(),
        &normalized_body,
        ctx.strict_format_conversion,
    )
    .map_err(|reason| FormatError::LossyConversionBlocked {
        source_format: source.as_str().into(),
        target_format: target.as_str().into(),
        field: "tools".into(),
        reason: reason.into(),
    })?;
    validate_openai_responses_target_contract(target_format, &normalized_body)?;
    let mut request = parse_request(source_format, &normalized_body, ctx)?;
    validate_runtime_request_conversion(
        source,
        target,
        &normalized_body,
        &request,
        ctx.mapped_model.as_deref(),
        ctx.strict_format_conversion,
    )?;
    if ctx.strict_format_conversion {
        // Runtime transport planning is authoritative for Claude's stream flag.
        // Audit only the source's root boolean here, after parsing, so pure
        // conversion and malformed or nested extensions retain their checks.
        if target == FormatId::ClaudeMessages
            && matches!(source, FormatId::OpenAiChat | FormatId::OpenAiResponses)
            && normalized_body.get("stream").is_some_and(Value::is_boolean)
        {
            let namespace = if source == FormatId::OpenAiChat {
                "openai"
            } else {
                "openai_responses"
            };
            if let Some(fields) = request
                .extensions
                .get_mut(namespace)
                .and_then(Value::as_object_mut)
            {
                if fields.get("stream") == normalized_body.get("stream") {
                    fields.remove("stream");
                }
            }
        }
        validate_request_conversion(
            source_format,
            target_format,
            &normalized_body,
            &request,
            ctx.mapped_model.as_deref(),
        )?;
    }
    if refusal_projection_target(source_format, target_format, ctx.strict_format_conversion) {
        for message in &mut request.messages {
            if message.role == crate::protocol::canonical::CanonicalRole::Assistant {
                project_known_refusal_blocks(&mut message.content);
            }
        }
    }
    if matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && matches!(
        target,
        FormatId::ClaudeMessages | FormatId::GeminiGenerateContent
    ) {
        openai_chat::request::project_namespace_tools_for_direct_target(&mut request)
            .ok_or_else(|| FormatError::LossyConversionBlocked {
                source_format: source.as_str().to_string(), target_format: target.as_str().to_string(),
                field: "tools".to_string(), reason: "Responses namespace declarations, history and tool choice must have an unambiguous function mapping".to_string(),
            })?;
    }
    if source != target
        && !ctx.strict_format_conversion
        && request.generation.n.is_some_and(|n| n > 1)
    {
        request.generation.n = Some(1);
    }
    if let Some(mapped_model) = ctx
        .mapped_model
        .as_deref()
        .filter(|value| !value.trim().is_empty())
    {
        request.model = mapped_model.to_string();
    }
    let openai_to_claude = matches!(
        source,
        FormatId::OpenAiChat | FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && target == FormatId::ClaudeMessages;
    if openai_to_claude && !ctx.strict_format_conversion {
        crate::provider_compat::prompt_cache::preserve_explicit_cache_controls(
            &normalized_body,
            &mut request,
        );
    }
    let mut value = emit_request_inner(target_format, &request, ctx)?;
    if openai_to_claude && !ctx.strict_format_conversion {
        if !crate::provider_compat::prompt_cache::explicit_cache_controls_preserved(body, &value) {
            return Err(FormatError::UnsupportedField {
                format: source_format.into(),
                field: "cache_control".into(),
                reason: "An explicit cache_control declaration cannot be mapped to a Claude cacheable position without losing its boundary".into(),
            });
        }
        crate::provider_compat::prompt_cache::validate_converted_cache_layout(
            &normalized_body,
            &value,
        )
        .map_err(|reason| FormatError::UnsupportedField {
            format: source_format.into(),
            field: "cache_control".into(),
            reason: reason.into(),
        })?;
        if !ctx.skip_automatic_claude_cache {
            crate::provider_compat::prompt_cache::apply_claude_cache_controls(
                source_format,
                body,
                &mut value,
            );
        }
    }
    if !ctx.strict_format_conversion && source != target {
        if let (Some(input), Some(output)) = (normalized_body.as_object(), value.as_object_mut()) {
            for (key, extension) in input {
                // The converter owns destination fields, including fields it omitted.
                if !standard_request_root_field_is_audited(source, key)
                    && !standard_request_root_field_is_audited(target, key)
                {
                    output.entry(key).or_insert_with(|| extension.clone());
                }
            }
        }
    }
    Ok(value)
}

/// Runtime conversion plus observations of the body actually emitted. Unlike the
/// pure audit API this retains compatible runtime edits and their action record.
pub fn convert_request_with_report(
    source_format: &str,
    target_format: &str,
    body: &Value,
    ctx: &FormatContext,
) -> Result<Converted<Value>, FormatError> {
    let value = convert_request(source_format, target_format, body, ctx)?;
    let mut report = build_request_conversion_report(source_format, target_format, body, &value);
    if let Some(observed) = super::request_report::request_conversion_report_for_emitted_body(
        source_format,
        target_format,
        body,
        &value,
    ) {
        report.actions = observed.actions;
    }
    Ok(Converted { value, report })
}

fn normalize_openai_responses_to_chat_body(
    source: FormatId,
    target: FormatId,
    body: &Value,
) -> Result<Value, FormatError> {
    if !matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) || target != FormatId::OpenAiChat
    {
        return Ok(body.clone());
    }

    let Some(body_object) = body.as_object() else {
        return Ok(body.clone());
    };
    let Some(input) = body_object.get("input").and_then(Value::as_array) else {
        return Ok(body.clone());
    };
    let additional_tools_count = input
        .iter()
        .take_while(|item| is_openai_responses_additional_tools_item(item))
        .count();
    if additional_tools_count == 0 {
        return Ok(body.clone());
    }
    if body_object
        .get("tools")
        .is_some_and(|tools| !tools.is_array())
    {
        return Ok(body.clone());
    }

    let mut normalized = body.clone();
    let normalized_object = normalized
        .as_object_mut()
        .expect("Responses request body object was checked above");
    let normalized_input = normalized_object
        .get_mut("input")
        .and_then(Value::as_array_mut)
        .expect("Responses request input array was checked above");
    let additional_tools = normalized_input.drain(..additional_tools_count);

    let mut tools = Vec::new();
    for additional_tools in additional_tools {
        tools.extend(
            additional_tools["tools"]
                .as_array()
                .expect("additional_tools item was checked above")
                .iter()
                .cloned(),
        );
    }
    if let Some(existing_tools) = normalized_object.get("tools").and_then(Value::as_array) {
        tools.extend(existing_tools.iter().cloned());
    }
    normalized_object.insert("tools".to_string(), Value::Array(tools));
    Ok(normalized)
}

pub(super) fn is_openai_responses_additional_tools_item(value: &Value) -> bool {
    crate::provider_compat::tool_search::is_additional_tools_item(value)
}

fn validate_claude_thinking_target(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
    mapped_model: Option<&str>,
) -> Result<(), FormatError> {
    if target != FormatId::ClaudeMessages {
        return Ok(());
    }
    let Some(thinking) = request.thinking.as_ref() else {
        return Ok(());
    };
    let effort = crate::protocol::canonical::canonical_openai_reasoning_effort(thinking);
    if effort == Some("none")
        || !thinking.enabled && thinking.budget_tokens.is_none_or(|budget| budget == 0)
    {
        return Ok(());
    }
    let target_model = mapped_model
        .filter(|model| !model.trim().is_empty())
        .unwrap_or(&request.model);
    if !crate::formats::shared::model_directives::claude_model_uses_adaptive_effort(target_model) {
        if let Some(cap) = request.generation.max_tokens {
            let budget = thinking.budget_tokens.or_else(|| effort.and_then(crate::formats::openai::shared::map_openai_reasoning_effort_to_thinking_budget)).unwrap_or(1024).max(1024);
            if cap <= 2048 || budget > cap.saturating_sub(1024) {
                return Err(FormatError::LossyConversionBlocked {
                    source_format: source.as_str().to_string(), target_format: target.as_str().to_string(),
                    field: "thinking.budget_tokens".to_string(),
                    reason: "Claude thinking must be reduced or disabled to fit the explicit output token limit; strict conversion forbids that adjustment".to_string(),
                });
            }
        }
    }
    if request.generation.temperature.is_some()
        || request.generation.top_p.is_some()
        || request.generation.top_k.is_some()
    {
        return Err(FormatError::LossyConversionBlocked {
            source_format: source.as_str().to_string(), target_format: target.as_str().to_string(),
            field: "temperature/top_p/top_k".to_string(),
            reason: "Claude thinking requires omitting incompatible sampling controls; strict conversion forbids that adjustment".to_string(),
        });
    }
    Ok(())
}

fn validate_request_video_target(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
) -> Result<(), FormatError> {
    if matches!(
        target,
        FormatId::GeminiGenerateContent | FormatId::OpenAiChat
    ) {
        return Ok(());
    }
    if request.messages.iter().flat_map(|message| &message.content).any(|block| matches!(block,
        CanonicalContentBlock::File { media_type: Some(mime), .. } if mime.starts_with("video/")
    )) {
        return Err(FormatError::UnsupportedField {
            format: source.as_str().to_string(),
            field: "messages[].content[].video_url".to_string(),
            reason: format!("{} has no supported video input mapping; select a video-capable endpoint", target.as_str()),
        });
    }
    Ok(())
}

fn validate_gemini_minimum_thinking_target(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
    mapped_model: Option<&str>,
) -> Result<(), FormatError> {
    if source == target || target != FormatId::GeminiGenerateContent {
        return Ok(());
    }
    let Some(thinking) = request.thinking.as_ref() else {
        return Ok(());
    };
    let model = mapped_model
        .filter(|model| !model.trim().is_empty())
        .unwrap_or(&request.model);
    let effort = crate::protocol::canonical::canonical_openai_reasoning_effort(thinking);
    let budget = thinking.budget_tokens.or_else(|| {
        effort
            .and_then(crate::formats::openai::shared::map_openai_reasoning_effort_to_gemini_budget)
    });
    let cannot_disable = budget == Some(0)
        && crate::formats::shared::model_directives::gemini_model_uses_thinking_level(model);
    let budget_raised = budget.is_some_and(|budget| {
        crate::formats::shared::model_directives::gemini_minimum_thinking_budget(model, budget)
            > budget
    });
    if cannot_disable || budget_raised {
        return lossy_generation_field(
            source,
            target,
            "thinking",
            "The target Gemini model has a minimum thinking level or budget; strict conversion forbids raising the requested thinking allowance",
        );
    }
    Ok(())
}

fn validate_runtime_request_conversion(
    source: FormatId,
    target: FormatId,
    body: &Value,
    request: &CanonicalRequest,
    mapped_model: Option<&str>,
    strict: bool,
) -> Result<(), FormatError> {
    if source != target && (is_embedding_format(source) || is_embedding_format(target)) {
        return validate_embedding_request_conversion(source, target, request, strict);
    }
    if source != target && (is_rerank_format(source) || is_rerank_format(target)) {
        return validate_rerank_request_conversion(source, target, request, strict);
    }
    validate_request_video_target(source, target, request)?;
    if strict
        && request.generation.n.is_some_and(|count| count > 1)
        && matches!(
            target,
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact | FormatId::ClaudeMessages
        )
        && source != target
    {
        return lossy_generation_field(
            source,
            target,
            "n",
            "target format cannot produce multiple response choices",
        );
    }
    validate_gemini_mixed_tool_model(source, target, request, mapped_model)?;
    validate_openai_cross_format_store(source, target, body)?;
    validate_openai_prompt_cache_contract(source, body, mapped_model)?;
    validate_openai_reasoning_effort(source, target, body, mapped_model)?;
    validate_openai_responses_cross_format_input(source, target, body, strict)?;
    if strict {
        validate_claude_thinking_target(source, target, request, mapped_model)?;
        validate_gemini_minimum_thinking_target(source, target, request, mapped_model)?;
        validate_openai_responses_runtime_reasoning(source, target, body)?;
    }
    validate_openai_responses_namespace_tools_to_chat(source, target, request, strict)?;
    if matches!(source, FormatId::OpenAiChat)
        && matches!(
            target,
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
        )
        && body
            .as_object()
            .is_some_and(openai_chat_request_has_unsupported_responses_cache_breakpoint)
    {
        return Err(FormatError::LossyConversionBlocked {
            source_format: source.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "messages[].content[].prompt_cache_breakpoint".to_string(),
            reason: "OpenAI Responses supports prompt cache breakpoints only on input_text, input_image, and input_file blocks".to_string(),
        });
    }
    if source == FormatId::ClaudeMessages {
        match target {
            FormatId::OpenAiChat
                if claude_request_contains_unrepresentable_tool_result_content_for_openai_chat(
                    body,
                ) =>
            {
                return Err(FormatError::LossyConversionBlocked {
                    source_format: source.as_str().to_string(),
                    target_format: target.as_str().to_string(),
                    field: "messages[].content[].tool_result.content".to_string(),
                    reason: "OpenAI Chat tool messages cannot represent one or more Claude tool_result content blocks".to_string(),
                });
            }
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
                if claude_request_contains_unrepresentable_tool_result_content_for_openai_responses(
                    body,
                ) =>
            {
                return Err(FormatError::LossyConversionBlocked {
                    source_format: source.as_str().to_string(),
                    target_format: target.as_str().to_string(),
                    field: "messages[].content[].tool_result.content".to_string(),
                    reason: "OpenAI Responses function_call_output cannot represent one or more Claude tool_result content blocks".to_string(),
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_openai_responses_target_contract(
    target_format: &str,
    body: &Value,
) -> Result<(), FormatError> {
    if !matches!(
        FormatId::parse(target_format),
        Some(FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact)
    ) {
        return Ok(());
    }
    crate::formats::openai::responses::request::validate_openai_responses_request_contract(
        body,
        target_format,
    )
    .map_err(|violation| FormatError::InvalidTargetField {
        format: crate::normalize_api_format_alias(target_format),
        field: violation.field.to_string(),
        reason: violation.reason.to_string(),
    })
}

fn validate_openai_responses_runtime_reasoning(
    source: FormatId,
    target: FormatId,
    body: &Value,
) -> Result<(), FormatError> {
    if !matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) || matches!(
        target,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) {
        return Ok(());
    }
    let Some(reasoning) = body.get("reasoning").and_then(Value::as_object) else {
        return Ok(());
    };
    if let Some(field) = reasoning
        .keys()
        .find(|field| !matches!(field.as_str(), "effort" | "summary"))
    {
        return openai_responses_lossy_input(
            source,
            target,
            format!("thinking.openai_responses.{field}"),
            "target format cannot preserve this provider-specific Responses reasoning field",
        );
    }
    Ok(())
}

pub fn parse_response(
    source_format: &str,
    body: &Value,
    ctx: &FormatContext,
) -> Result<CanonicalResponse, FormatError> {
    let source = parse_format(source_format)?;
    let mut response = match source {
        FormatId::OpenAiChat => openai_chat::response::from(body, ctx),
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact => {
            openai_responses::response::from(body, ctx)
        }
        FormatId::ClaudeMessages => claude_messages::response::from(body, ctx),
        FormatId::GeminiGenerateContent => gemini_generate_content::response::from(body, ctx),
        FormatId::OpenAiEmbedding
        | FormatId::OpenAiRealtime
        | FormatId::OpenAiSearch
        | FormatId::JinaEmbedding
        | FormatId::OpenAiRerank
        | FormatId::JinaRerank
        | FormatId::GeminiEmbedding
        | FormatId::DoubaoEmbedding
        | FormatId::AliyunMultimodalEmbedding
        | FormatId::CodexLive
        | FormatId::GeminiInteractions => None,
    }
    .ok_or_else(|| FormatError::ResponseParseFailed {
        format: source.as_str().to_string(),
    })?;
    if source == FormatId::GeminiGenerateContent {
        let report_context = ctx.report_context_value();
        for block in response.content.iter_mut().chain(
            response
                .outputs
                .iter_mut()
                .flat_map(|output| output.content.iter_mut()),
        ) {
            match block {
                CanonicalContentBlock::ToolUse { name, input, .. } => {
                    *name = crate::formats::openai::namespace::gemini_original_tool_name(
                        name,
                        &report_context,
                    );
                    crate::provider_compat::gemini_free_objects::restore_gemini_tool_input(
                        name,
                        input,
                        &report_context,
                    );
                }
                CanonicalContentBlock::ToolResult {
                    name: Some(name), ..
                } => {
                    *name = crate::formats::openai::namespace::gemini_original_tool_name(
                        name,
                        &report_context,
                    );
                }
                _ => {}
            }
        }
    }
    Ok(response)
}

pub fn emit_response(
    target_format: &str,
    response: &CanonicalResponse,
    ctx: &FormatContext,
) -> Result<Value, FormatError> {
    emit_response_inner(
        target_format,
        response,
        &ctx.without_runtime_request_edits(),
    )
}

fn emit_response_inner(
    target_format: &str,
    response: &CanonicalResponse,
    ctx: &FormatContext,
) -> Result<Value, FormatError> {
    let target = parse_format(target_format)?;
    match target {
        FormatId::OpenAiChat => openai_chat::response::to(response, ctx),
        FormatId::OpenAiResponses => openai_responses::response::to(response, ctx),
        FormatId::OpenAiResponsesCompact => openai_responses::response::to_compact(response, ctx),
        FormatId::ClaudeMessages => claude_messages::response::to(response, ctx),
        FormatId::GeminiGenerateContent => gemini_generate_content::response::to(response, ctx),
        FormatId::OpenAiEmbedding
        | FormatId::OpenAiRealtime
        | FormatId::OpenAiSearch
        | FormatId::JinaEmbedding
        | FormatId::OpenAiRerank
        | FormatId::JinaRerank
        | FormatId::GeminiEmbedding
        | FormatId::DoubaoEmbedding
        | FormatId::AliyunMultimodalEmbedding
        | FormatId::CodexLive
        | FormatId::GeminiInteractions => None,
    }
    .ok_or_else(|| FormatError::ResponseEmitFailed {
        format: target.as_str().to_string(),
    })
}

pub fn parse_response_pure(
    source_format: &str,
    body: &Value,
) -> Result<CanonicalResponse, FormatError> {
    parse_response(source_format, body, &FormatContext::default())
}

pub fn emit_response_pure(
    target_format: &str,
    response: &CanonicalResponse,
) -> Result<Value, FormatError> {
    emit_response_inner(target_format, response, &FormatContext::default())
}

pub fn convert_response_pure(
    source_format: &str,
    target_format: &str,
    body: &Value,
) -> Result<Converted<Value>, FormatError> {
    let response = parse_response_pure(source_format, body)?;
    validate_response_conversion(source_format, target_format, body, &response, true)?;
    let value = emit_response_pure(target_format, &response)?;
    let report = build_response_conversion_report(source_format, target_format, body, &value);
    Ok(Converted { value, report })
}

pub fn convert_response(
    source_format: &str,
    target_format: &str,
    body: &Value,
    ctx: &FormatContext,
) -> Result<Value, FormatError> {
    convert_response_with_report(source_format, target_format, body, ctx)
        .map(|converted| converted.value)
}

pub fn convert_response_with_report(
    source_format: &str,
    target_format: &str,
    body: &Value,
    ctx: &FormatContext,
) -> Result<Converted<Value>, FormatError> {
    let mut response = parse_response(source_format, body, ctx)?;
    validate_response_conversion(
        source_format,
        target_format,
        body,
        &response,
        ctx.strict_format_conversion,
    )?;
    let actions = adapt_canonical_response(source_format, target_format, &mut response, ctx);
    if response.model.trim().is_empty() || response.model == "unknown" {
        if let Some(mapped_model) = ctx
            .mapped_model
            .as_deref()
            .filter(|value| !value.trim().is_empty())
        {
            response.model = mapped_model.to_string();
        }
    }
    let value = emit_response_inner(target_format, &response, ctx)?;
    let mut report = build_response_conversion_report(source_format, target_format, body, &value);
    report.response_actions = actions;
    Ok(Converted { value, report })
}

pub(crate) fn adapt_canonical_response(
    source_format: &str,
    target_format: &str,
    response: &mut CanonicalResponse,
    ctx: &FormatContext,
) -> Vec<ResponseConversionAction> {
    let mut actions = Vec::new();
    let report_context = ctx.report_context.as_ref().unwrap_or(&Value::Null);
    // Bridges may use Responses as an intermediate representation even when
    // the actual client and provider are native. That is not a conversion opt-in.
    let actual_native = report_context
        .get("provider_api_format")
        .and_then(Value::as_str)
        .zip(
            report_context
                .get("client_api_format")
                .and_then(Value::as_str),
        )
        .is_some_and(|(source, target)| {
            normalize_known_format(source) == normalize_known_format(target)
        });
    if !actual_native
        && normalize_known_format(source_format) != normalize_known_format(target_format)
    {
        if refusal_projection_target(source_format, target_format, ctx.strict_format_conversion) {
            let first_count = project_known_refusal_blocks(&mut response.content);
            if first_count > 0 {
                response.stop_reason = Some(CanonicalStopReason::Refusal);
            }
            let mut output_count = 0_u32;
            for output in &mut response.outputs {
                let count = project_known_refusal_blocks(&mut output.content);
                if count > 0 {
                    output.stop_reason = Some(CanonicalStopReason::Refusal);
                }
                output_count = output_count.saturating_add(count);
            }
            let count = if response.outputs.is_empty() {
                first_count
            } else {
                output_count
            };
            if count > 0 {
                actions.push(ResponseConversionAction {
                    rule: ResponseConversionRule::RefusalAsText,
                    count: count.min(65_535),
                    lossy: true,
                });
            }
        }
        if !ctx.strict_format_conversion {
            crate::provider_compat::reasoning_carry::carry_response(
                source_format,
                target_format,
                response,
                report_context,
            );
            crate::provider_compat::gemini_signature::carry_response(
                source_format,
                target_format,
                response,
                report_context,
            );
        }
        if crate::provider_compat::tool_args_cr::enabled(
            &response.model,
            report_context,
            ctx.strict_format_conversion,
        ) {
            let count = crate::provider_compat::tool_args_cr::repair_response(response);
            if count > 0 {
                actions.push(ResponseConversionAction {
                    rule: ResponseConversionRule::GlmFlashToolArgsCr,
                    count: count.min(65_535),
                    lossy: true,
                });
            }
        }
        if crate::formats::shared::json_fence::requests_json(report_context) {
            let count = crate::formats::shared::json_fence::unfence_response(response);
            if count > 0 {
                actions.push(ResponseConversionAction {
                    rule: ResponseConversionRule::JsonFenceRemoved,
                    count: count.min(65_535),
                    lossy: false,
                });
            }
        }
    }
    if !actions.is_empty() {
        // The source snapshot is only authoritative until canonical content is
        // adapted. Bridges may emit Responses as their intermediate format.
        if let Some(aether) = response
            .extensions
            .get_mut("aether")
            .and_then(Value::as_object_mut)
        {
            aether.remove("openai_responses_raw_output");
        }
    }
    actions
}

fn refusal_projection_target(source: &str, target: &str, strict: bool) -> bool {
    !strict
        && matches!(
            FormatId::parse(source),
            Some(
                FormatId::OpenAiChat | FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
            )
        )
        && matches!(
            FormatId::parse(target),
            Some(FormatId::ClaudeMessages | FormatId::GeminiGenerateContent)
        )
}

fn project_known_refusal_blocks(blocks: &mut [CanonicalContentBlock]) -> u32 {
    let mut count = 0_u32;
    for block in blocks {
        if let Some(text) =
            crate::protocol::canonical::canonical_refusal_text(block).map(str::to_owned)
        {
            *block = CanonicalContentBlock::Text {
                text,
                extensions: Default::default(),
            };
            count = count.saturating_add(1);
        }
    }
    count
}

/// Observe the exact converted body; an additional downstream rewrite cannot
/// be attributed to these rules. The report contains fixed rules/counts only.
pub fn response_adaptation_report_for_converted_body(
    source_format: &str,
    target_format: &str,
    provider_body: &Value,
    client_body: &Value,
    ctx: &FormatContext,
) -> Option<Value> {
    let context = ctx.report_context.as_ref().unwrap_or(&Value::Null);
    let model = provider_body
        .get("model")
        .or_else(|| provider_body.get("modelVersion"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if normalize_known_format(source_format) == normalize_known_format(target_format)
        || (!crate::formats::shared::json_fence::requests_json(context)
            && !refusal_projection_target(
                source_format,
                target_format,
                ctx.strict_format_conversion,
            )
            && !crate::provider_compat::tool_args_cr::enabled(
                model,
                context,
                ctx.strict_format_conversion,
            ))
    {
        return None;
    }
    let converted =
        convert_response_with_report(source_format, target_format, provider_body, ctx).ok()?;
    if converted.value != *client_body || converted.report.response_actions.is_empty() {
        return None;
    }
    Some(serde_json::json!({"schema_version":1,"actions":converted.report.response_actions}))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamTranscoderSpec {
    pub source: FormatId,
    pub target: FormatId,
}

pub fn build_stream_transcoder(
    source_format: &str,
    target_format: &str,
    _ctx: &FormatContext,
) -> Result<StreamTranscoderSpec, FormatError> {
    Ok(StreamTranscoderSpec {
        source: parse_format(source_format)?,
        target: parse_format(target_format)?,
    })
}

fn parse_format(format: &str) -> Result<FormatId, FormatError> {
    FormatId::parse(format).ok_or_else(|| FormatError::UnsupportedFormat(format.to_string()))
}

fn validate_json_value_target(
    source_format: &str,
    target: FormatId,
    request: &CanonicalRequest,
) -> Result<(), FormatError> {
    if target != FormatId::GeminiGenerateContent
        && request
            .response_format
            .as_ref()
            .is_some_and(|format| format.format_type == "json_value")
    {
        return Err(FormatError::LossyConversionBlocked {
            source_format: source_format.into(), target_format: target.as_str().into(),
            field: "generationConfig.responseMimeType".into(),
            reason: "The target cannot enforce arbitrary JSON values natively; strict conversion forbids replacing that requirement with an instruction".into(),
        });
    }
    Ok(())
}

fn validate_request_conversion(
    source_format: &str,
    target_format: &str,
    body: &Value,
    request: &CanonicalRequest,
    mapped_model: Option<&str>,
) -> Result<(), FormatError> {
    let source = parse_format(source_format)?;
    let target = parse_format(target_format)?;
    validate_request_video_target(source, target, request)?;
    validate_claude_thinking_target(source, target, request, mapped_model)?;
    validate_gemini_minimum_thinking_target(source, target, request, mapped_model)?;
    validate_json_value_target(source.as_str(), target, request)?;
    if target == FormatId::ClaudeMessages && request.messages.iter().flat_map(|message| &message.content).any(|block| {
        matches!(block, CanonicalContentBlock::ToolUse { name, .. } if name.trim().is_empty())
    }) {
        return Err(FormatError::LossyConversionBlocked {
            source_format: source.as_str().into(), target_format: target.as_str().into(),
            field: "messages[].tool_calls[].name".into(),
            reason: "Claude requires removing nameless historical calls and their results; strict conversion forbids that repair".into(),
        });
    }
    if target == FormatId::ClaudeMessages
        && request.tools.iter().any(|tool| {
            tool.parameters.as_ref().is_some_and(|schema| {
                ["oneOf", "anyOf", "allOf"]
                    .iter()
                    .any(|key| schema.get(*key).is_some())
            })
        })
    {
        return Err(FormatError::LossyConversionBlocked {
            source_format: source.as_str().into(), target_format: target.as_str().into(),
            field: "tools[].parameters".into(),
            reason: "Claude requires folding root unions to an object; strict conversion forbids relaxing the schema".into(),
        });
    }
    validate_gemini_mixed_tool_model(source, target, request, mapped_model)?;
    validate_openai_prompt_cache_contract(source, body, mapped_model)?;
    validate_openai_reasoning_effort(source, target, body, mapped_model)?;
    if source == target {
        return Ok(());
    }
    if is_embedding_format(source) || is_embedding_format(target) {
        return validate_embedding_request_conversion(source, target, request, true);
    }
    if is_rerank_format(source) || is_rerank_format(target) {
        return validate_rerank_request_conversion(source, target, request, true);
    }
    validate_known_standard_request_root_fields(source, target, body)?;
    validate_openai_responses_cross_format_input(source, target, body, true)?;
    validate_cross_format_generation_target(source, target, request)?;
    validate_openai_cross_format_store(source, target, body)?;
    match (source, target) {
        (FormatId::OpenAiChat, FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact) => {
            validate_openai_chat_to_responses(body)?;
        }
        (FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact, FormatId::OpenAiChat) => {
            validate_openai_responses_to_chat(body, request)?;
        }
        (FormatId::ClaudeMessages, target) if target != FormatId::ClaudeMessages => {
            validate_claude_cross_format_request(body, target)?;
        }
        (FormatId::GeminiGenerateContent, target) if target != FormatId::GeminiGenerateContent => {
            validate_gemini_cross_format_request(body, target)?;
        }
        _ => {}
    }
    validate_cross_format_request_extensions(source, target, request)
}

fn validate_gemini_mixed_tool_model(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
    mapped_model: Option<&str>,
) -> Result<(), FormatError> {
    if source == target
        || target != FormatId::GeminiGenerateContent
        || !gemini_generate_content::request::canonical_has_mixed_gemini_tools(request)
    {
        return Ok(());
    }
    let target_model = mapped_model
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .unwrap_or(request.model.trim());
    if crate::formats::shared::model_directives::gemini_model_supports_mixed_tools(target_model) {
        return Ok(());
    }
    Err(FormatError::InvalidTargetField {
        format: target.as_str().to_string(),
        field: "tools".to_string(),
        reason: format!(
            "model {target_model:?} does not support combining built-in tools with custom function declarations; use a Gemini 3 model"
        ),
    })
}

fn validate_openai_responses_cross_format_input(
    source: FormatId,
    target: FormatId,
    body: &Value,
    strict: bool,
) -> Result<(), FormatError> {
    if !matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) || matches!(
        target,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) {
        return Ok(());
    }
    if let Some((field, reason)) =
        crate::provider_compat::tool_search::unsupported_cross_format_field(body)
    {
        return openai_responses_lossy_input(source, target, field, reason);
    }
    if body
        .get("multi_agent")
        .and_then(Value::as_object)
        .and_then(|multi_agent| multi_agent.get("enabled"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        return openai_responses_lossy_input(
            source,
            target,
            "multi_agent".to_string(),
            "target format cannot represent the OpenAI multi-agent request contract",
        );
    }

    let Some(items) = body.get("input").and_then(Value::as_array) else {
        return Ok(());
    };
    for (item_index, item) in items.iter().enumerate() {
        let Some(item_object) = item.as_object() else {
            if !item.is_string() {
                return openai_responses_lossy_input(
                    source,
                    target,
                    format!("input[{item_index}]"),
                    "target format cannot represent this raw Responses input item",
                );
            }
            continue;
        };
        let item_type = item_object
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("message")
            .trim()
            .to_ascii_lowercase();
        if strict
            && !matches!(
                item_type.as_str(),
                "message"
                    | "reasoning"
                    | "function_call"
                    | "custom_tool_call"
                    | "function_call_output"
                    | "custom_tool_call_output"
                    | "local_shell_call_output"
                    | "shell_call_output"
                    | "apply_patch_call_output"
                    | "computer_call_output"
            )
        {
            return openai_responses_lossy_input(
                source,
                target,
                format!("input[{item_index}]"),
                "target format has no lossless mapping for this Responses input item type",
            );
        }
        if matches!(item_type.as_str(), "function_call" | "function_call_output")
            && item_object.contains_key("caller")
        {
            return openai_responses_lossy_input(
                source,
                target,
                format!("input[{item_index}].caller"),
                "target format cannot preserve function call caller provenance",
            );
        }
        if item_type != "message" {
            continue;
        }
        let Some(content) = item_object.get("content").and_then(Value::as_array) else {
            continue;
        };
        for (content_index, block) in content.iter().enumerate() {
            let block_type = block
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if strict
                && !matches!(
                    block_type.as_str(),
                    "input_text"
                        | "output_text"
                        | "text"
                        | "input_image"
                        | "output_image"
                        | "image_url"
                        | "input_file"
                        | "file"
                        | "input_audio"
                        | "audio"
                        | "output_audio"
                        | "reasoning"
                        | "thinking"
                        | "refusal"
                )
            {
                return openai_responses_lossy_input(
                    source,
                    target,
                    format!("input[{item_index}].content[{content_index}]"),
                    "target format has no lossless mapping for this raw Responses content block",
                );
            }
        }
    }
    Ok(())
}

fn openai_responses_lossy_input(
    source: FormatId,
    target: FormatId,
    field: String,
    reason: &str,
) -> Result<(), FormatError> {
    Err(FormatError::LossyConversionBlocked {
        source_format: source.as_str().to_string(),
        target_format: target.as_str().to_string(),
        field,
        reason: reason.to_string(),
    })
}

fn validate_response_conversion(
    source_format: &str,
    target_format: &str,
    body: &Value,
    response: &CanonicalResponse,
    strict: bool,
) -> Result<(), FormatError> {
    let source = parse_format(source_format)?;
    let target = parse_format(target_format)?;
    if source == target {
        return Ok(());
    }

    if matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && !matches!(
        target,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) {
        for (index, item) in body
            .get("output")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            if let Some(kind) =
                crate::provider_compat::tool_search::unsupported_response_item(item, true)
            {
                return openai_responses_lossy_response(
                    source,
                    target,
                    &format!("output[{index}].type"),
                    &format!(
                        "target format cannot represent native {kind} requiring client execution or unfinished search semantics"
                    ),
                );
            }
        }
    }
    validate_source_response_stop_enums(source, target, body, strict)?;
    if !strict {
        return Ok(());
    }
    for block in response.content.iter().chain(
        response
            .outputs
            .iter()
            .flat_map(|output| output.content.iter()),
    ) {
        if target == FormatId::ClaudeMessages
            && matches!(block,
            CanonicalContentBlock::Text { extensions, .. } if extensions.get("aether")
                .and_then(|value| value.get("synthetic_claude_citations")).and_then(Value::as_bool) == Some(true))
        {
            return Err(FormatError::LossyConversionBlocked {
                source_format: source.as_str().into(), target_format: target.as_str().into(),
                field: "citations.encrypted_index".into(),
                reason: "A foreign citation has no native Claude sealed pointer; strict conversion forbids an empty compatibility placeholder".into(),
            });
        }
        let cannot_preserve_signature = match block {
            CanonicalContentBlock::Text { extensions, .. } => {
                target != FormatId::GeminiGenerateContent
                    && crate::provider_compat::gemini_signature::extension_signature(extensions)
                        .is_some()
            }
            CanonicalContentBlock::ToolUse { extensions, .. } => {
                target == FormatId::ClaudeMessages
                    && crate::provider_compat::gemini_signature::extension_signature(extensions)
                        .is_some()
            }
            CanonicalContentBlock::Thinking {
                signature,
                extensions,
                ..
            } => {
                target == FormatId::ClaudeMessages
                    && extensions.contains_key("gemini")
                    && signature.as_ref().is_some_and(|s| !s.is_empty())
            }
            _ => false,
        };
        if cannot_preserve_signature {
            return Err(FormatError::LossyConversionBlocked { source_format:source.as_str().into(), target_format:target.as_str().into(), field:"thoughtSignature".into(), reason:"The target cannot preserve this Gemini signature natively; strict conversion forbids an opaque reference or signature omission".into() });
        }
    }
    validate_response_content_has_no_unknown_blocks(source, target, response)?;
    validate_openai_responses_cross_format_response_extensions(source, target, response)?;
    validate_canonical_response_stop_reasons(source, target, response)
}

fn validate_openai_responses_cross_format_response_extensions(
    source: FormatId,
    target: FormatId,
    response: &CanonicalResponse,
) -> Result<(), FormatError> {
    if !matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) || matches!(
        target,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) {
        return Ok(());
    }

    validate_openai_responses_response_extension_namespace(
        source,
        target,
        "response",
        &response.extensions,
        |key, value| {
            matches!(key, "raw_status" | "incomplete_details")
                || (key == "output_text" && value.is_string())
                || (matches!(key, "created_at" | "completed_at")
                    && (value.is_number() || value.is_null()))
                || (key == "error" && value.is_null())
                || (target == FormatId::OpenAiChat && key == "service_tier")
        },
    )?;

    for output in &response.outputs {
        validate_openai_responses_message_item_provenance(source, target, &output.extensions)?;
        validate_openai_responses_response_extension_namespace(
            source,
            target,
            "output[]",
            &output.extensions,
            |key, _| key == "message_items",
        )?;
    }

    if let Some(usage) = &response.usage {
        validate_openai_responses_usage_extension_fields(source, target, &usage.extensions)?;
        validate_openai_responses_response_extension_namespace(
            source,
            target,
            "usage",
            &usage.extensions,
            |key, _| matches!(key, "input_tokens_details" | "output_tokens_details"),
        )?;
    }

    for block in &response.content {
        if let CanonicalContentBlock::Thinking {
            encrypted_content: Some(encrypted_content),
            ..
        } = block
        {
            if !encrypted_content.is_empty() {
                return openai_responses_lossy_response(
                    source,
                    target,
                    "output[].encrypted_content",
                    "target format cannot preserve encrypted OpenAI reasoning content",
                );
            }
        }
        let (location, extensions): (&str, &std::collections::BTreeMap<String, Value>) = match block
        {
            CanonicalContentBlock::Text { extensions, .. } => ("output[].content[]", extensions),
            CanonicalContentBlock::Thinking { extensions, .. } => {
                ("output[].reasoning", extensions)
            }
            CanonicalContentBlock::Image { extensions, .. }
            | CanonicalContentBlock::File { extensions, .. }
            | CanonicalContentBlock::Audio { extensions, .. } => ("output[].content[]", extensions),
            CanonicalContentBlock::ToolUse { extensions, .. } => {
                ("output[].function_call", extensions)
            }
            CanonicalContentBlock::ToolResult { extensions, .. } => {
                ("output[].function_call_output", extensions)
            }
            CanonicalContentBlock::Unknown { .. } => continue,
        };
        let has_chat_metadata_passthrough = extensions.iter().any(|(namespace, value)| {
            matches!(namespace.as_str(), "openai_responses" | "openai_cli")
                && value.as_object().is_some_and(|object| {
                    object.contains_key("internal_chat_message_metadata_passthrough")
                })
        });
        validate_openai_responses_response_extension_namespace(
            source,
            target,
            location,
            extensions,
            |key, value| match block {
                CanonicalContentBlock::Text { .. } => {
                    key == "annotations"
                        && (target == FormatId::OpenAiChat
                            || value.as_array().is_some_and(Vec::is_empty))
                }
                CanonicalContentBlock::Thinking { .. } => key == "item_type",
                CanonicalContentBlock::ToolUse { .. } => {
                    // Codex may attach a private Responses-to-Chat transport sidecar.
                    // Only a Chat target may intentionally consume the tool call while
                    // discarding that paired transport metadata.
                    matches!(key, "item_id" | "item_type" | "status")
                        || (target == FormatId::OpenAiChat
                            && (key == "internal_chat_message_metadata_passthrough"
                                || (key == "metadata" && has_chat_metadata_passthrough)))
                }
                CanonicalContentBlock::ToolResult { .. } => key == "item_type",
                CanonicalContentBlock::Image { .. }
                | CanonicalContentBlock::File { .. }
                | CanonicalContentBlock::Audio { .. } => key == "item_type",
                CanonicalContentBlock::Unknown { .. } => false,
            },
        )?;
    }
    Ok(())
}

fn validate_openai_responses_message_item_provenance(
    source: FormatId,
    target: FormatId,
    extensions: &std::collections::BTreeMap<String, Value>,
) -> Result<(), FormatError> {
    for (namespace, value) in extensions {
        if !matches!(namespace.as_str(), "openai_responses" | "openai_cli") {
            continue;
        }
        let Some(message_items) = value
            .as_object()
            .and_then(|object| object.get("message_items"))
        else {
            continue;
        };
        let Some(message_items) = message_items.as_array() else {
            return openai_responses_lossy_response(
                source,
                target,
                "output[].message_items",
                "Responses message item provenance is not an array",
            );
        };
        for item in message_items {
            let Some(item) = item.as_object() else {
                return openai_responses_lossy_response(
                    source,
                    target,
                    "output[].message_items[]",
                    "Responses message item provenance entry is not an object",
                );
            };
            let output_index = item
                .get("output_index")
                .and_then(Value::as_u64)
                .map(|index| index.to_string())
                .unwrap_or_else(|| "?".to_string());
            let Some(fields) = item.get("fields").and_then(Value::as_object) else {
                return openai_responses_lossy_response(
                    source,
                    target,
                    &format!("output[{output_index}]"),
                    "Responses message item provenance fields are not an object",
                );
            };
            if let Some(field) = fields.keys().next() {
                return openai_responses_lossy_response(
                    source,
                    target,
                    &format!("output[{output_index}].{field}"),
                    "target format cannot preserve this Responses message item field",
                );
            }
        }
    }
    Ok(())
}

fn validate_openai_responses_usage_extension_fields(
    source: FormatId,
    target: FormatId,
    extensions: &std::collections::BTreeMap<String, Value>,
) -> Result<(), FormatError> {
    for (namespace, value) in extensions {
        if !matches!(namespace.as_str(), "openai_responses" | "openai_cli") {
            continue;
        }
        let Some(usage) = value.as_object() else {
            continue;
        };
        for (details_key, mapped_fields) in [
            (
                "input_tokens_details",
                &["cached_tokens", "cache_write_tokens"] as &[&str],
            ),
            ("output_tokens_details", &["reasoning_tokens"] as &[&str]),
        ] {
            let Some(details) = usage.get(details_key) else {
                continue;
            };
            let Some(details) = details.as_object() else {
                return openai_responses_lossy_response(
                    source,
                    target,
                    &format!("usage.{details_key}"),
                    "Responses usage details are not an object",
                );
            };
            for (field, value) in details {
                let mapped = mapped_fields.contains(&field.as_str()) && value.as_u64().is_some();
                let cache_write_supported =
                    field != "cache_write_tokens" || target != FormatId::GeminiGenerateContent;
                if mapped && cache_write_supported {
                    continue;
                }
                return openai_responses_lossy_response(
                    source,
                    target,
                    &format!("usage.{details_key}.{field}"),
                    "target format cannot preserve this Responses usage detail field",
                );
            }
        }
    }
    Ok(())
}

fn validate_openai_responses_response_extension_namespace(
    source: FormatId,
    target: FormatId,
    location: &str,
    extensions: &std::collections::BTreeMap<String, Value>,
    is_safe: impl Fn(&str, &Value) -> bool,
) -> Result<(), FormatError> {
    for (namespace, value) in extensions {
        if namespace == "aether" {
            continue;
        }
        let Some(object) = value.as_object() else {
            return openai_responses_lossy_response(
                source,
                target,
                location,
                "Responses extension namespace is not an object",
            );
        };
        for (key, value) in object {
            let internal_openai_field = namespace == "openai" && key == "omit_reasoning_parts";
            if internal_openai_field
                || (matches!(namespace.as_str(), "openai_responses" | "openai_cli")
                    && is_safe(key, value))
            {
                continue;
            }
            return openai_responses_lossy_response(
                source,
                target,
                &extension_field_path(location, namespace, key),
                "target format cannot preserve this Responses provider field",
            );
        }
    }
    Ok(())
}

fn openai_responses_lossy_response(
    source: FormatId,
    target: FormatId,
    field: &str,
    reason: &str,
) -> Result<(), FormatError> {
    Err(FormatError::LossyConversionBlocked {
        source_format: source.as_str().to_string(),
        target_format: target.as_str().to_string(),
        field: field.to_string(),
        reason: reason.to_string(),
    })
}

fn validate_response_content_has_no_unknown_blocks(
    source: FormatId,
    target: FormatId,
    response: &CanonicalResponse,
) -> Result<(), FormatError> {
    for block in response.content.iter().chain(
        response
            .outputs
            .iter()
            .flat_map(|output| output.content.iter()),
    ) {
        if let CanonicalContentBlock::Unknown { raw_type, .. } = block {
            if raw_type == "refusal"
                && crate::protocol::canonical::canonical_refusal_text(block).is_some()
                && matches!(
                    target,
                    FormatId::OpenAiChat
                        | FormatId::OpenAiResponses
                        | FormatId::OpenAiResponsesCompact
                )
            {
                continue;
            }
            return Err(FormatError::LossyConversionBlocked {
                source_format: source.as_str().to_string(),
                target_format: target.as_str().to_string(),
                field: "output[].type".to_string(),
                reason: format!(
                    "target format has no lossless mapping for unknown source output item type {raw_type:?}"
                ),
            });
        }
    }
    Ok(())
}

fn validate_known_standard_request_root_fields(
    source: FormatId,
    target: FormatId,
    body: &Value,
) -> Result<(), FormatError> {
    let Some(object) = body.as_object() else {
        return Ok(());
    };
    for key in object.keys() {
        if standard_request_root_field_is_audited(source, key) {
            continue;
        }
        return Err(FormatError::UnauditedField {
            source_format: source.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: key.clone(),
            reason: "source request root field is not in the audited provider schema for cross-format conversion".to_string(),
        });
    }
    Ok(())
}

pub(crate) fn standard_request_root_field_is_audited(source: FormatId, key: &str) -> bool {
    match source {
        FormatId::OpenAiChat => matches!(
            key,
            "audio"
                | "frequency_penalty"
                | "function_call"
                | "functions"
                | "logit_bias"
                | "logprobs"
                | "max_completion_tokens"
                | "max_tokens"
                | "messages"
                | "metadata"
                | "modalities"
                | "model"
                | "n"
                | "parallel_tool_calls"
                | "prediction"
                | "presence_penalty"
                | "prompt_cache_key"
                | "prompt_cache_options"
                | "prompt_cache_retention"
                | "reasoning_effort"
                | "response_format"
                | "safety_identifier"
                | "seed"
                | "service_tier"
                | "stop"
                | "store"
                | "stream"
                | "stream_options"
                | "temperature"
                | "tool_choice"
                | "tools"
                | "top_logprobs"
                | "top_p"
                | "user"
                | "verbosity"
                | "web_search_options"
        ),
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact => matches!(
            key,
            "background"
                | "client_metadata"
                | "context_management"
                | "conversation"
                | "include"
                | "input"
                | "instructions"
                | "max_output_tokens"
                | "max_tool_calls"
                | "metadata"
                | "model"
                | "multi_agent"
                | "parallel_tool_calls"
                | "previous_response_id"
                | "prompt"
                | "prompt_cache_key"
                | "prompt_cache_options"
                | "prompt_cache_retention"
                | "reasoning"
                | "safety_identifier"
                | "service_tier"
                | "store"
                | "stream"
                | "stream_options"
                | "temperature"
                | "text"
                | "tool_choice"
                | "tools"
                | "top_logprobs"
                | "top_p"
                | "truncation"
                | "user"
        ),
        FormatId::ClaudeMessages => matches!(
            key,
            "cache_control"
                | "container"
                | "context_management"
                | "inference_geo"
                | "max_tokens"
                | "messages"
                | "metadata"
                | "model"
                | "output_config"
                | "service_tier"
                | "stop_sequences"
                | "stream"
                | "system"
                | "temperature"
                | "thinking"
                | "tool_choice"
                | "tools"
                | "top_k"
                | "top_p"
        ),
        FormatId::GeminiGenerateContent => matches!(
            key,
            "cachedContent"
                | "cached_content"
                | "contents"
                | "generationConfig"
                | "generation_config"
                | "model"
                | "safetySettings"
                | "safety_settings"
                | "serviceTier"
                | "service_tier"
                | "store"
                | "systemInstruction"
                | "system_instruction"
                | "toolConfig"
                | "tool_config"
                | "tools"
        ),
        FormatId::GeminiInteractions => matches!(
            key,
            "agent"
                | "agent_config"
                | "background"
                | "generation_config"
                | "input"
                | "metadata"
                | "model"
                | "previous_interaction_id"
                | "response_format"
                | "safety_settings"
                | "store"
                | "stream"
                | "system_instruction"
                | "tool_config"
                | "tools"
        ),
        FormatId::OpenAiEmbedding | FormatId::JinaEmbedding | FormatId::DoubaoEmbedding => {
            matches!(
                key,
                "model"
                    | "input"
                    | "encoding_format"
                    | "dimensions"
                    | "task"
                    | "user"
                    | "parameters"
            )
        }
        FormatId::GeminiEmbedding => matches!(
            key,
            "model"
                | "content"
                | "requests"
                | "outputDimensionality"
                | "output_dimensionality"
                | "taskType"
                | "task_type"
        ),
        FormatId::AliyunMultimodalEmbedding => {
            matches!(key, "model" | "input" | "parameters" | "dimensions")
        }
        FormatId::OpenAiRerank | FormatId::JinaRerank => matches!(
            key,
            "model"
                | "query"
                | "documents"
                | "top_n"
                | "topN"
                | "return_documents"
                | "returnDocuments"
        ),
        FormatId::OpenAiRealtime | FormatId::OpenAiSearch | FormatId::CodexLive => true,
    }
}

fn validate_cross_format_generation_target(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
) -> Result<(), FormatError> {
    let generation = &request.generation;
    match target {
        FormatId::OpenAiChat if generation.top_k.is_some() => {
            return lossy_generation_field(
                source,
                target,
                "top_k",
                "OpenAI Chat Completions has no official top_k request field",
            );
        }
        FormatId::OpenAiChat => {}
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact => {
            for (field, present, reason) in [
                (
                    "top_k",
                    generation.top_k.is_some(),
                    "OpenAI Responses has no top_k request field",
                ),
                (
                    "stop_sequences",
                    generation.stop_sequences.is_some(),
                    "OpenAI Responses has no stop sequence request field",
                ),
                (
                    "n",
                    generation.n.is_some(),
                    "OpenAI Responses has no multi-candidate n request field",
                ),
                (
                    "presence_penalty",
                    generation.presence_penalty.is_some(),
                    "OpenAI Responses has no presence_penalty request field",
                ),
                (
                    "frequency_penalty",
                    generation.frequency_penalty.is_some(),
                    "OpenAI Responses has no frequency_penalty request field",
                ),
                (
                    "seed",
                    generation.seed.is_some(),
                    "OpenAI Responses has no seed request field",
                ),
                (
                    "logprobs",
                    generation.logprobs.is_some(),
                    "OpenAI Responses has no logprobs boolean request field",
                ),
            ] {
                if present {
                    return lossy_generation_field(source, target, field, reason);
                }
            }
        }
        FormatId::ClaudeMessages => {
            for (field, present, reason) in [
                (
                    "n",
                    generation.n.is_some(),
                    "Claude Messages has no multi-candidate n request field",
                ),
                (
                    "presence_penalty",
                    generation.presence_penalty.is_some(),
                    "Claude Messages has no presence_penalty request field",
                ),
                (
                    "frequency_penalty",
                    generation.frequency_penalty.is_some(),
                    "Claude Messages has no frequency_penalty request field",
                ),
                (
                    "seed",
                    generation.seed.is_some(),
                    "Claude Messages has no seed request field",
                ),
                (
                    "logprobs",
                    generation.logprobs.is_some(),
                    "Claude Messages has no logprobs request field",
                ),
                (
                    "top_logprobs",
                    generation.top_logprobs.is_some(),
                    "Claude Messages has no top_logprobs request field",
                ),
            ] {
                if present {
                    return lossy_generation_field(source, target, field, reason);
                }
            }
        }
        FormatId::GeminiGenerateContent => {
            for (field, present, reason) in [
                (
                    "presence_penalty",
                    generation.presence_penalty.is_some(),
                    "Gemini GenerateContent has no presence_penalty request field",
                ),
                (
                    "frequency_penalty",
                    generation.frequency_penalty.is_some(),
                    "Gemini GenerateContent has no frequency_penalty request field",
                ),
                (
                    "logprobs",
                    generation.logprobs.is_some(),
                    "Gemini GenerateContent has no logprobs request field",
                ),
                (
                    "top_logprobs",
                    generation.top_logprobs.is_some(),
                    "Gemini GenerateContent has no top_logprobs request field",
                ),
            ] {
                if present {
                    return lossy_generation_field(source, target, field, reason);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn lossy_generation_field(
    source: FormatId,
    target: FormatId,
    canonical_field: &str,
    reason: &str,
) -> Result<(), FormatError> {
    Err(FormatError::LossyConversionBlocked {
        source_format: source.as_str().to_string(),
        target_format: target.as_str().to_string(),
        field: source_generation_field_path(source, canonical_field),
        reason: reason.to_string(),
    })
}

fn source_generation_field_path(source: FormatId, canonical_field: &str) -> String {
    let field = match (source, canonical_field) {
        (FormatId::OpenAiChat, "max_tokens") => "max_tokens/max_completion_tokens",
        (FormatId::OpenAiChat, "stop_sequences") => "stop",
        (FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact, "max_tokens") => {
            "max_output_tokens"
        }
        (FormatId::ClaudeMessages, "stop_sequences") => "stop_sequences",
        (FormatId::GeminiGenerateContent, "max_tokens") => "generationConfig.maxOutputTokens",
        (FormatId::GeminiGenerateContent, "top_p") => "generationConfig.topP",
        (FormatId::GeminiGenerateContent, "top_k") => "generationConfig.topK",
        (FormatId::GeminiGenerateContent, "stop_sequences") => "generationConfig.stopSequences",
        (FormatId::GeminiGenerateContent, "n") => "generationConfig.candidateCount",
        (FormatId::GeminiGenerateContent, "seed") => "generationConfig.seed",
        (FormatId::GeminiGenerateContent, other) => return format!("generationConfig.{other}"),
        (_, other) => other,
    };
    field.to_string()
}

fn validate_cross_format_request_extensions(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
) -> Result<(), FormatError> {
    validate_openai_responses_namespace_tools_to_chat(source, target, request, true)?;
    validate_request_content_has_no_unknown_blocks(source, target, request)?;
    let namespace_aliases = NamespaceToolAliases::from_canonical_tools(&request.tools);
    let request_extensions = mapped_namespace_request_extensions(source, target, request);
    validate_request_extension_namespace(source, target, "request", &request_extensions)?;
    for instruction in &request.instructions {
        validate_request_extension_namespace(
            source,
            target,
            "instructions[]",
            &instruction.extensions,
        )?;
    }
    for message in &request.messages {
        validate_request_extension_namespace(source, target, "messages[]", &message.extensions)?;
        for block in &message.content {
            match block {
                CanonicalContentBlock::Text { extensions, .. }
                | CanonicalContentBlock::Thinking { extensions, .. }
                | CanonicalContentBlock::Image { extensions, .. }
                | CanonicalContentBlock::File { extensions, .. }
                | CanonicalContentBlock::Audio { extensions, .. }
                | CanonicalContentBlock::ToolResult { extensions, .. }
                | CanonicalContentBlock::Unknown { extensions, .. } => {
                    validate_request_extension_namespace(
                        source,
                        target,
                        "messages[].content[]",
                        extensions,
                    )?;
                }
                CanonicalContentBlock::ToolUse {
                    name, extensions, ..
                } => {
                    let extensions = mapped_namespace_tool_use_extensions(
                        source,
                        target,
                        name,
                        extensions,
                        &namespace_aliases,
                    )?;
                    validate_request_extension_namespace(
                        source,
                        target,
                        "messages[].content[]",
                        &extensions,
                    )?;
                }
            }
        }
    }
    for (tool_index, tool) in request.tools.iter().enumerate() {
        if matches!(
            source,
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
        ) && target == FormatId::OpenAiChat
            && namespace_aliases.is_representable_namespace_tool(tool_index)
        {
            // The namespace adapter has already audited the complete raw parent and every child.
            // Do not broadly allow these provider-extension keys for unrelated tool types.
            continue;
        }
        validate_request_extension_namespace(source, target, "tools[]", &tool.extensions)?;
    }
    if let Some(thinking) = &request.thinking {
        validate_request_extension_namespace(source, target, "thinking", &thinking.extensions)?;
    }
    if let Some(response_format) = &request.response_format {
        validate_request_extension_namespace(
            source,
            target,
            "response_format",
            &response_format.extensions,
        )?;
    }
    Ok(())
}

fn mapped_namespace_request_extensions(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
) -> std::collections::BTreeMap<String, Value> {
    let mut mapped = request.extensions.clone();
    if !matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) || target != FormatId::OpenAiChat
    {
        return mapped;
    }

    let remove_tool_choice =
        openai_chat::request::raw_tool_choice_extension_is_representable_for_openai_chat(request);
    for provider_namespace in ["openai_responses", "openai_cli"] {
        let should_remove_namespace = mapped
            .get_mut(provider_namespace)
            .and_then(Value::as_object_mut)
            .is_some_and(|fields| {
                fields.remove("include");
                if remove_tool_choice {
                    fields.remove("tool_choice");
                }
                fields.is_empty()
            });
        if should_remove_namespace {
            mapped.remove(provider_namespace);
        }
    }
    mapped
}

fn mapped_namespace_tool_use_extensions(
    source: FormatId,
    target: FormatId,
    name: &str,
    extensions: &std::collections::BTreeMap<String, Value>,
    aliases: &NamespaceToolAliases,
) -> Result<std::collections::BTreeMap<String, Value>, FormatError> {
    if !matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) || !matches!(
        target,
        FormatId::OpenAiChat | FormatId::GeminiGenerateContent
    ) {
        return Ok(extensions.clone());
    }

    let mut mapped = extensions.clone();
    for provider_namespace in ["openai_responses", "openai_cli"] {
        let Some(provider_fields) = mapped
            .get_mut(provider_namespace)
            .and_then(Value::as_object_mut)
        else {
            continue;
        };
        if target == FormatId::OpenAiChat {
            if let Some(namespace) = provider_fields.get("namespace") {
                let Some(namespace) = namespace
                    .as_str()
                    .map(str::trim)
                    .filter(|namespace| !namespace.is_empty())
                else {
                    return Err(FormatError::LossyConversionBlocked {
                        source_format: source.as_str().to_string(),
                        target_format: target.as_str().to_string(),
                        field: format!("messages[].content[].{provider_namespace}.namespace"),
                        reason: "Responses namespace tool call has an invalid namespace identity"
                            .to_string(),
                    });
                };
                if aliases.chat_name(namespace, name).is_none() {
                    return Err(FormatError::LossyConversionBlocked {
                        source_format: source.as_str().to_string(),
                        target_format: target.as_str().to_string(),
                        field: format!("messages[].content[].{provider_namespace}.namespace"),
                        reason: "Responses namespace tool call does not match an expanded namespace child"
                            .to_string(),
                    });
                }
                provider_fields.remove("namespace");
            }
        }
        // Responses item IDs are distinct from executable call IDs, but Chat
        // and Gemini pair tools by the latter. A completed history item is
        // fully represented by the model function call, so these transport
        // sidecars can be discarded after any namespace identity is proven.
        provider_fields.remove("item_id");
        if provider_fields.get("status").and_then(Value::as_str) == Some("completed") {
            provider_fields.remove("status");
        }
    }
    mapped.retain(|_, value| value.as_object().is_none_or(|object| !object.is_empty()));
    Ok(mapped)
}

fn validate_request_content_has_no_unknown_blocks(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
) -> Result<(), FormatError> {
    for message in &request.messages {
        for block in &message.content {
            if let CanonicalContentBlock::Unknown { raw_type, .. } = block {
                if source == FormatId::OpenAiChat
                    && matches!(
                        target,
                        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
                    )
                    && crate::protocol::canonical::canonical_refusal_text(block).is_some()
                {
                    continue;
                }
                return Err(FormatError::LossyConversionBlocked {
                    source_format: source.as_str().to_string(),
                    target_format: target.as_str().to_string(),
                    field: "messages[].content[].type".to_string(),
                    reason: format!(
                        "target format has no lossless mapping for unknown source content block type {raw_type:?}"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn validate_request_extension_namespace(
    source: FormatId,
    target: FormatId,
    location: &str,
    extensions: &std::collections::BTreeMap<String, Value>,
) -> Result<(), FormatError> {
    for (namespace, value) in extensions {
        if namespace == "aether" {
            continue;
        }
        let Some(object) = value.as_object() else {
            return Err(FormatError::UnsupportedField {
                format: source.as_str().to_string(),
                field: format!("{location}.{namespace}"),
                reason:
                    "provider extension namespace must be an object for cross-format conversion"
                        .to_string(),
            });
        };
        for key in object.keys() {
            if openai_responses_custom_tool_key_is_cross_format_safe(
                source, target, location, namespace, object, key,
            ) || request_extension_key_is_cross_format_safe(
                source, target, location, namespace, key,
            ) {
                continue;
            }
            return Err(FormatError::LossyConversionBlocked {
                source_format: source.as_str().to_string(),
                target_format: target.as_str().to_string(),
                field: extension_field_path(location, namespace, key),
                reason: "provider-specific extension field has no audited lossless target mapping"
                    .to_string(),
            });
        }
    }
    Ok(())
}

fn openai_responses_custom_tool_key_is_cross_format_safe(
    source: FormatId,
    target: FormatId,
    location: &str,
    namespace: &str,
    extension: &Map<String, Value>,
    key: &str,
) -> bool {
    if matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && target == FormatId::OpenAiChat
        && location == "messages[].content[]"
        && matches!(namespace, "openai_responses" | "openai_cli")
        && key == "item_type"
        && extension[key] == "custom_tool_call_output"
    {
        return true;
    }
    matches!(
        (source, target, location, namespace),
        (
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            FormatId::OpenAiChat,
            "tools[]",
            "openai_responses" | "openai_cli"
        )
    ) && extension
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|tool_type| tool_type.eq_ignore_ascii_case("custom"))
        && matches!(key, "type" | "name" | "description" | "format" | "custom")
}

fn request_extension_key_is_cross_format_safe(
    source: FormatId,
    target: FormatId,
    location: &str,
    namespace: &str,
    key: &str,
) -> bool {
    if matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && matches!(namespace, "openai_responses" | "openai_cli")
        && key == "client_metadata"
    {
        return true;
    }
    if location == "messages[].content[]"
        && key == "prompt_cache_breakpoint"
        && matches!(
            (source, target, namespace),
            (
                FormatId::OpenAiChat,
                FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
                "openai",
            ) | (
                FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
                FormatId::OpenAiChat,
                "openai_responses" | "openai_cli",
            )
        )
    {
        return true;
    }
    if location == "messages[].content[]"
        && matches!(
            (source, target, namespace, key),
            (
                FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
                FormatId::GeminiGenerateContent,
                "gemini",
                "thoughtSignature",
            )
        )
    {
        return true;
    }
    if location == "tools[]" {
        return tool_extension_key_is_cross_format_safe(source, target, namespace, key);
    }
    if location == "thinking" {
        return thinking_extension_key_is_cross_format_safe(source, target, namespace, key);
    }
    if location == "response_format" {
        return response_format_extension_key_is_cross_format_safe(namespace, key);
    }
    matches!(
        (source, target, namespace, key),
        (
            FormatId::OpenAiChat,
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            "openai",
            "stream"
                | "store"
                | "service_tier"
                | "safety_identifier"
                | "prompt_cache_key"
                | "prompt_cache_options"
                | "prompt_cache_retention"
                | "user"
                | "verbosity",
        ) | (
            FormatId::OpenAiChat,
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            "openai_responses",
            "verbosity",
        ) | (
            FormatId::OpenAiChat,
            FormatId::GeminiGenerateContent,
            "openai",
            "web_search_options",
        ) | (
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            FormatId::OpenAiChat,
            "openai_responses" | "openai_cli",
            "stream"
                | "store"
                | "service_tier"
                | "safety_identifier"
                | "prompt_cache_key"
                | "prompt_cache_options"
                | "prompt_cache_retention"
                | "user"
                | "verbosity",
        ) | (
            FormatId::ClaudeMessages,
            _,
            "claude",
            "context_management" | "output_config",
        ) | (
            FormatId::ClaudeMessages,
            FormatId::OpenAiChat | FormatId::GeminiGenerateContent,
            "openai",
            "web_search_options",
        ) | (
            FormatId::GeminiGenerateContent,
            _,
            "gemini",
            "thinking_config" | "raw_tools" | "raw_tool_config",
        ) | (
            FormatId::GeminiGenerateContent,
            FormatId::OpenAiChat,
            "gemini",
            "builtin_tools" | "grounding",
        ) | (
            FormatId::GeminiGenerateContent,
            FormatId::GeminiGenerateContent,
            "gemini",
            _
        ) | (
            FormatId::GeminiGenerateContent,
            FormatId::OpenAiChat,
            "openai",
            "web_search_options",
        )
    )
}

fn tool_extension_key_is_cross_format_safe(
    source: FormatId,
    target: FormatId,
    namespace: &str,
    key: &str,
) -> bool {
    matches!(
        (source, target, namespace, key),
        (_, _, "claude", "raw_input_schema")
            | (_, _, "gemini", "raw_parameters")
            | (
                FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
                FormatId::GeminiGenerateContent,
                "openai_responses" | "openai_cli",
                "type",
            )
    )
}

fn thinking_extension_key_is_cross_format_safe(
    source: FormatId,
    target: FormatId,
    namespace: &str,
    key: &str,
) -> bool {
    matches!(
        (source, target, namespace, key),
        (
            FormatId::OpenAiChat,
            FormatId::OpenAiResponses
                | FormatId::OpenAiResponsesCompact
                | FormatId::ClaudeMessages
                | FormatId::GeminiGenerateContent,
            "openai",
            "reasoning_effort",
        ) | (
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            FormatId::OpenAiChat | FormatId::ClaudeMessages | FormatId::GeminiGenerateContent,
            "openai_responses" | "openai_cli",
            "effort",
        ) | (
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            FormatId::OpenAiChat,
            "openai_responses" | "openai_cli",
            "summary",
        ) | (
            FormatId::ClaudeMessages,
            _,
            "claude",
            "type" | "budget_tokens" | "output_config",
        ) | (
            FormatId::ClaudeMessages,
            FormatId::OpenAiChat | FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            "openai",
            "reasoning_effort",
        ) | (
            FormatId::GeminiGenerateContent,
            _,
            "gemini",
            "thinking_config" | "includeThoughts" | "thinkingBudget" | "thinkingLevel",
        ) | (
            FormatId::GeminiGenerateContent,
            FormatId::OpenAiChat | FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            "openai",
            "reasoning_effort",
        )
    )
}

fn response_format_extension_key_is_cross_format_safe(namespace: &str, key: &str) -> bool {
    matches!((namespace, key), ("openai", _) | ("gemini", "raw_schema"))
}

fn extension_field_path(location: &str, namespace: &str, key: &str) -> String {
    if location == "request" {
        format!("{namespace}.{key}")
    } else {
        format!("{location}.{namespace}.{key}")
    }
}

fn validate_source_response_stop_enums(
    source: FormatId,
    target: FormatId,
    body: &Value,
    strict: bool,
) -> Result<(), FormatError> {
    match source {
        FormatId::OpenAiChat => validate_openai_chat_response_finish_reasons(body, strict),
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact => {
            validate_openai_responses_response_status(body, target)
        }
        FormatId::ClaudeMessages => validate_claude_response_stop_reason(body, strict),
        FormatId::GeminiGenerateContent => {
            validate_gemini_response_finish_reasons(body, target, strict)
        }
        FormatId::GeminiInteractions => Ok(()),
        FormatId::OpenAiEmbedding
        | FormatId::OpenAiRealtime
        | FormatId::OpenAiSearch
        | FormatId::OpenAiRerank
        | FormatId::GeminiEmbedding
        | FormatId::JinaEmbedding
        | FormatId::JinaRerank
        | FormatId::DoubaoEmbedding
        | FormatId::AliyunMultimodalEmbedding
        | FormatId::CodexLive => Ok(()),
    }
}

fn validate_openai_chat_response_finish_reasons(
    body: &Value,
    strict: bool,
) -> Result<(), FormatError> {
    let Some(choices) = body.get("choices").and_then(Value::as_array) else {
        return Ok(());
    };
    for choice in choices {
        let Some(value) = choice.get("finish_reason") else {
            continue;
        };
        validate_nullable_string_field(
            value,
            FormatId::OpenAiChat.as_str(),
            "choices[].finish_reason",
        )?;
        let Some(raw) = value
            .as_str()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        else {
            continue;
        };
        if (strict || raw == "error")
            && !matches!(
                raw,
                "stop" | "length" | "tool_calls" | "function_call" | "content_filter"
            )
        {
            return Err(FormatError::InvalidEnumValue {
                format: FormatId::OpenAiChat.as_str().to_string(),
                field: "choices[].finish_reason".to_string(),
                value: raw.to_string(),
            });
        }
    }
    Ok(())
}

fn validate_openai_responses_response_status(
    body: &Value,
    target: FormatId,
) -> Result<(), FormatError> {
    let Some(value) = body.get("status") else {
        return Ok(());
    };
    validate_nullable_string_field(value, FormatId::OpenAiResponses.as_str(), "status")?;
    let Some(raw) = value
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(());
    };
    match raw {
        "completed" | "incomplete" => Ok(()),
        "queued" | "in_progress" | "cancelled" => Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::OpenAiResponses.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "status".to_string(),
            reason: "target sync response format cannot represent non-terminal Responses status"
                .to_string(),
        }),
        "failed" => Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::OpenAiResponses.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "status".to_string(),
            reason:
                "failed Responses objects must be handled as provider errors, not success responses"
                    .to_string(),
        }),
        _ => Err(FormatError::InvalidEnumValue {
            format: FormatId::OpenAiResponses.as_str().to_string(),
            field: "status".to_string(),
            value: raw.to_string(),
        }),
    }
}

fn validate_claude_response_stop_reason(body: &Value, strict: bool) -> Result<(), FormatError> {
    let Some(value) = body.get("stop_reason") else {
        return Ok(());
    };
    validate_nullable_string_field(value, FormatId::ClaudeMessages.as_str(), "stop_reason")?;
    let Some(raw) = value
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return Ok(());
    };
    if (strict || raw == "error")
        && !matches!(
            raw,
            "end_turn"
                | "max_tokens"
                | "model_context_window_exceeded"
                | "stop_sequence"
                | "tool_use"
                | "pause_turn"
                | "refusal"
                | "content_filtered"
        )
    {
        return Err(FormatError::InvalidEnumValue {
            format: FormatId::ClaudeMessages.as_str().to_string(),
            field: "stop_reason".to_string(),
            value: raw.to_string(),
        });
    }
    Ok(())
}

fn validate_gemini_response_finish_reasons(
    body: &Value,
    target: FormatId,
    strict: bool,
) -> Result<(), FormatError> {
    let Some(candidates) = body.get("candidates").and_then(Value::as_array) else {
        return Ok(());
    };
    for candidate in candidates {
        let Some(value) = candidate
            .get("finishReason")
            .or_else(|| candidate.get("finish_reason"))
        else {
            continue;
        };
        validate_nullable_string_field(
            value,
            FormatId::GeminiGenerateContent.as_str(),
            "candidates[].finishReason",
        )?;
        let Some(raw) = value
            .as_str()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        else {
            continue;
        };
        let normalized = raw.to_ascii_uppercase();
        if gemini_finish_reason_is_cross_format_mappable(normalized.as_str())
            || (!strict && !gemini_generate_content::stream::is_gemini_failure_reason(&normalized))
        {
            continue;
        }
        if gemini_finish_reason_is_known(normalized.as_str()) {
            return Err(FormatError::LossyConversionBlocked {
                source_format: FormatId::GeminiGenerateContent.as_str().to_string(),
                target_format: target.as_str().to_string(),
                field: "candidates[].finishReason".to_string(),
                reason: format!("Gemini finishReason {raw:?} has no lossless target finish reason"),
            });
        }
        return Err(FormatError::InvalidEnumValue {
            format: FormatId::GeminiGenerateContent.as_str().to_string(),
            field: "candidates[].finishReason".to_string(),
            value: raw.to_string(),
        });
    }
    Ok(())
}

fn validate_nullable_string_field(
    value: &Value,
    format: &str,
    field: &str,
) -> Result<(), FormatError> {
    if value.is_null() || value.is_string() {
        Ok(())
    } else {
        Err(FormatError::InvalidTargetField {
            format: format.to_string(),
            field: field.to_string(),
            reason: "enum field must be a string or null".to_string(),
        })
    }
}

fn gemini_finish_reason_is_cross_format_mappable(value: &str) -> bool {
    matches!(
        value,
        "STOP"
            | "MAX_TOKENS"
            | "SAFETY"
            | "RECITATION"
            | "LANGUAGE"
            | "BLOCKLIST"
            | "PROHIBITED_CONTENT"
            | "SPII"
            | "IMAGE_SAFETY"
            | "IMAGE_PROHIBITED_CONTENT"
            | "IMAGE_RECITATION"
    )
}

fn gemini_finish_reason_is_known(value: &str) -> bool {
    gemini_finish_reason_is_cross_format_mappable(value)
        || matches!(
            value,
            "FINISH_REASON_UNSPECIFIED"
                | "OTHER"
                | "MALFORMED_FUNCTION_CALL"
                | "IMAGE_OTHER"
                | "NO_IMAGE"
                | "UNEXPECTED_TOOL_CALL"
                | "TOO_MANY_TOOL_CALLS"
                | "MISSING_THOUGHT_SIGNATURE"
                | "MALFORMED_RESPONSE"
                | "ESCALATION"
        )
}

fn validate_canonical_response_stop_reasons(
    source: FormatId,
    target: FormatId,
    response: &CanonicalResponse,
) -> Result<(), FormatError> {
    if response.stop_reason == Some(CanonicalStopReason::Unknown)
        || response
            .outputs
            .iter()
            .any(|output| output.stop_reason == Some(CanonicalStopReason::Unknown))
    {
        return Err(FormatError::LossyConversionBlocked {
            source_format: source.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "stop_reason".to_string(),
            reason: "source response stop reason cannot be represented losslessly in target format"
                .to_string(),
        });
    }
    Ok(())
}

fn is_embedding_format(format: FormatId) -> bool {
    matches!(
        format,
        FormatId::OpenAiEmbedding
            | FormatId::GeminiEmbedding
            | FormatId::JinaEmbedding
            | FormatId::DoubaoEmbedding
            | FormatId::AliyunMultimodalEmbedding
    )
}

fn is_rerank_format(format: FormatId) -> bool {
    matches!(format, FormatId::OpenAiRerank | FormatId::JinaRerank)
}

fn validate_embedding_request_conversion(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
    strict: bool,
) -> Result<(), FormatError> {
    if !is_embedding_format(source) || !is_embedding_format(target) {
        return Err(FormatError::UnsupportedField {
            format: target.as_str().to_string(),
            field: "embedding".to_string(),
            reason: "embedding requests can only convert to embedding target formats".to_string(),
        });
    }
    let Some(embedding) = request.embedding.as_ref() else {
        return Err(FormatError::RequestParseFailed {
            format: source.as_str().to_string(),
        });
    };
    if embedding.input.is_empty() {
        return Err(FormatError::InvalidTargetField {
            format: source.as_str().to_string(),
            field: "input".to_string(),
            reason: "embedding input must not be empty".to_string(),
        });
    }
    if strict {
        validate_no_cross_format_embedding_extensions(source, target, embedding)?;
    }
    match target {
        FormatId::OpenAiEmbedding => validate_openai_embedding_target(source, target, embedding),
        FormatId::JinaEmbedding => validate_text_embedding_target(source, target, embedding, true),
        FormatId::GeminiEmbedding => validate_gemini_embedding_target(source, target, embedding),
        FormatId::DoubaoEmbedding => validate_doubao_embedding_target(source, target, embedding),
        FormatId::AliyunMultimodalEmbedding => {
            validate_aliyun_embedding_target(source, target, embedding)
        }
        _ => Ok(()),
    }
}

fn validate_no_cross_format_embedding_extensions(
    source: FormatId,
    target: FormatId,
    embedding: &crate::protocol::canonical::CanonicalEmbeddingRequest,
) -> Result<(), FormatError> {
    if embedding.extensions.is_empty() {
        return Ok(());
    }
    let target_namespace = embedding_namespace(target);
    if embedding
        .extensions
        .keys()
        .all(|key| key == target_namespace)
    {
        return Ok(());
    }
    Err(FormatError::UnsupportedField {
        format: target.as_str().to_string(),
        field: "embedding.extensions".to_string(),
        reason: format!(
            "{} provider-specific embedding fields cannot be losslessly emitted as {}",
            source.as_str(),
            target.as_str()
        ),
    })
}

fn embedding_namespace(format: FormatId) -> &'static str {
    match format {
        FormatId::OpenAiEmbedding => "openai",
        FormatId::GeminiEmbedding => "gemini",
        FormatId::JinaEmbedding => "jina",
        FormatId::DoubaoEmbedding => "doubao",
        FormatId::AliyunMultimodalEmbedding => "aliyun",
        _ => "",
    }
}

fn validate_openai_embedding_target(
    source: FormatId,
    target: FormatId,
    embedding: &crate::protocol::canonical::CanonicalEmbeddingRequest,
) -> Result<(), FormatError> {
    if matches!(embedding.input, CanonicalEmbeddingInput::Multimodal(_)) {
        return lossy_embedding_field(
            source,
            target,
            "input",
            "OpenAI embeddings do not support multimodal embedding input",
        );
    }
    if embedding.task.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "task",
            "OpenAI embeddings have no task field",
        );
    }
    if embedding.parameters.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "parameters",
            "OpenAI embeddings have no generic parameters field",
        );
    }
    Ok(())
}

fn validate_text_embedding_target(
    source: FormatId,
    target: FormatId,
    embedding: &crate::protocol::canonical::CanonicalEmbeddingRequest,
    allow_task: bool,
) -> Result<(), FormatError> {
    if !matches!(
        embedding.input,
        CanonicalEmbeddingInput::String(_) | CanonicalEmbeddingInput::StringArray(_)
    ) {
        return lossy_embedding_field(
            source,
            target,
            "input",
            "target embedding format only supports text string inputs",
        );
    }
    if embedding.encoding_format.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "encoding_format",
            "target embedding format has no encoding_format field",
        );
    }
    if embedding.user.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "user",
            "target embedding format has no user field",
        );
    }
    if !allow_task && embedding.task.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "task",
            "target embedding format has no task field",
        );
    }
    Ok(())
}

fn validate_gemini_embedding_target(
    source: FormatId,
    target: FormatId,
    embedding: &crate::protocol::canonical::CanonicalEmbeddingRequest,
) -> Result<(), FormatError> {
    validate_text_embedding_target(source, target, embedding, true)?;
    if embedding.parameters.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "parameters",
            "Gemini embeddings require named embedContent config fields, not generic parameters",
        );
    }
    if let Some(task) = embedding.task.as_deref() {
        validate_gemini_embedding_task_type(task)?;
    }
    Ok(())
}

fn validate_gemini_embedding_task_type(task: &str) -> Result<(), FormatError> {
    let normalized = task.trim().replace(['-', ' '], "_").to_ascii_uppercase();
    if matches!(
        normalized.as_str(),
        "QUERY"
            | "DOCUMENT"
            | "TASK_TYPE_UNSPECIFIED"
            | "RETRIEVAL_QUERY"
            | "RETRIEVAL_DOCUMENT"
            | "TEXT_MATCHING"
            | "SEMANTIC_SIMILARITY"
            | "CLASSIFICATION"
            | "CLUSTERING"
            | "QUESTION_ANSWERING"
            | "FACT_VERIFICATION"
            | "CODE_RETRIEVAL_QUERY"
    ) {
        Ok(())
    } else {
        Err(FormatError::InvalidEnumValue {
            format: FormatId::GeminiEmbedding.as_str().to_string(),
            field: "taskType".to_string(),
            value: task.to_string(),
        })
    }
}

fn validate_doubao_embedding_target(
    source: FormatId,
    target: FormatId,
    embedding: &crate::protocol::canonical::CanonicalEmbeddingRequest,
) -> Result<(), FormatError> {
    validate_text_embedding_target(source, target, embedding, false)?;
    if embedding.parameters.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "parameters",
            "Doubao embeddings have no generic parameters field",
        );
    }
    Ok(())
}

fn validate_aliyun_embedding_target(
    source: FormatId,
    target: FormatId,
    embedding: &crate::protocol::canonical::CanonicalEmbeddingRequest,
) -> Result<(), FormatError> {
    if matches!(
        embedding.input,
        CanonicalEmbeddingInput::TokenArray(_) | CanonicalEmbeddingInput::TokenArrayArray(_)
    ) {
        return lossy_embedding_field(
            source,
            target,
            "input",
            "Aliyun multimodal embeddings do not support token-array input",
        );
    }
    if embedding.encoding_format.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "encoding_format",
            "Aliyun multimodal embeddings have no encoding_format field",
        );
    }
    if embedding.user.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "user",
            "Aliyun multimodal embeddings have no user field",
        );
    }
    if embedding.task.is_some() {
        return lossy_embedding_field(
            source,
            target,
            "task",
            "Aliyun multimodal embeddings have no task field",
        );
    }
    Ok(())
}

fn lossy_embedding_field(
    source: FormatId,
    target: FormatId,
    field: &str,
    reason: &str,
) -> Result<(), FormatError> {
    Err(FormatError::LossyConversionBlocked {
        source_format: source.as_str().to_string(),
        target_format: target.as_str().to_string(),
        field: field.to_string(),
        reason: reason.to_string(),
    })
}

fn validate_rerank_request_conversion(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
    strict: bool,
) -> Result<(), FormatError> {
    if !is_rerank_format(source) || !is_rerank_format(target) {
        return Err(FormatError::UnsupportedField {
            format: target.as_str().to_string(),
            field: "rerank".to_string(),
            reason: "rerank requests can only convert to rerank target formats".to_string(),
        });
    }
    let Some(rerank) = request.rerank.as_ref() else {
        return Err(FormatError::RequestParseFailed {
            format: source.as_str().to_string(),
        });
    };
    if rerank.is_empty() {
        return Err(FormatError::InvalidTargetField {
            format: source.as_str().to_string(),
            field: "query/documents".to_string(),
            reason: "rerank query and documents must not be empty".to_string(),
        });
    }
    if rerank.top_n == Some(0) {
        return Err(FormatError::InvalidTargetField {
            format: source.as_str().to_string(),
            field: "top_n".to_string(),
            reason: "rerank top_n must be greater than zero".to_string(),
        });
    }
    let target_namespace = rerank_namespace(target);
    if strict && !rerank.extensions.keys().all(|key| key == target_namespace) {
        return Err(FormatError::UnsupportedField {
            format: target.as_str().to_string(),
            field: "rerank.extensions".to_string(),
            reason: format!(
                "{} provider-specific rerank fields cannot be losslessly emitted as {}",
                source.as_str(),
                target.as_str()
            ),
        });
    }
    Ok(())
}

fn rerank_namespace(format: FormatId) -> &'static str {
    match format {
        FormatId::OpenAiRerank => "openai",
        FormatId::JinaRerank => "jina",
        _ => "",
    }
}

fn validate_openai_reasoning_effort(
    source: FormatId,
    target: FormatId,
    body: &Value,
    mapped_model: Option<&str>,
) -> Result<(), FormatError> {
    let same_openai_format = source == target
        && matches!(
            source,
            FormatId::OpenAiChat | FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
        );
    let openai_cross_format = matches!(
        (source, target),
        (
            FormatId::OpenAiChat,
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
        ) | (
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            FormatId::OpenAiChat
        )
    );
    if !same_openai_format && !openai_cross_format {
        return Ok(());
    }
    crate::validate_openai_reasoning_request(
        source.as_str(),
        target.as_str(),
        mapped_model.unwrap_or_default(),
        body,
    )
    .map_err(|violation| match violation.kind {
        crate::OpenAiReasoningViolationKind::InvalidEnum => FormatError::InvalidEnumValue {
            format: source.as_str().to_string(),
            field: violation.field,
            value: violation.value.unwrap_or_default(),
        },
        crate::OpenAiReasoningViolationKind::InvalidType
        | crate::OpenAiReasoningViolationKind::UnsupportedForModel => {
            FormatError::InvalidTargetField {
                format: source.as_str().to_string(),
                field: violation.field,
                reason: violation.reason,
            }
        }
    })
}

fn validate_openai_prompt_cache_contract(
    source: FormatId,
    body: &Value,
    mapped_model: Option<&str>,
) -> Result<(), FormatError> {
    if !matches!(
        source,
        FormatId::OpenAiChat | FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) {
        return Ok(());
    }
    let provider_model = mapped_model
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or_else(|| body.get("model").and_then(Value::as_str))
        .unwrap_or_default();
    crate::validate_openai_prompt_cache_request(source.as_str(), provider_model, body).map_err(
        |violation| match violation.kind {
            crate::OpenAiPromptCacheViolationKind::InvalidEnum => FormatError::InvalidEnumValue {
                format: source.as_str().to_string(),
                field: violation.field,
                value: violation.value.unwrap_or_default(),
            },
            crate::OpenAiPromptCacheViolationKind::InvalidType
            | crate::OpenAiPromptCacheViolationKind::UnsupportedForModel
            | crate::OpenAiPromptCacheViolationKind::UnsupportedContentBlock => {
                FormatError::InvalidTargetField {
                    format: source.as_str().to_string(),
                    field: violation.field,
                    reason: violation.reason,
                }
            }
        },
    )
}

fn validate_openai_cross_format_store(
    source: FormatId,
    target: FormatId,
    body: &Value,
) -> Result<(), FormatError> {
    if !matches!(
        (source, target),
        (
            FormatId::OpenAiChat,
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
        ) | (
            FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact,
            FormatId::OpenAiChat
        )
    ) {
        return Ok(());
    }
    let Some(value) = body.get("store") else {
        return Ok(());
    };
    if target == FormatId::OpenAiResponsesCompact {
        return if value.is_boolean() {
            Ok(())
        } else {
            Err(FormatError::InvalidTargetField {
                format: source.as_str().to_string(),
                field: "store".to_string(),
                reason: "store must be a boolean".to_string(),
            })
        };
    }
    match value.as_bool() {
        Some(false) => Ok(()),
        Some(true) => Err(FormatError::LossyConversionBlocked {
            source_format: source.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "store".to_string(),
            reason: "Chat and Responses assign different persistence behavior to store=true"
                .to_string(),
        }),
        None => Err(FormatError::InvalidTargetField {
            format: source.as_str().to_string(),
            field: "store".to_string(),
            reason: "store must be a boolean".to_string(),
        }),
    }
}

fn validate_openai_chat_to_responses(body: &Value) -> Result<(), FormatError> {
    let Some(object) = body.as_object() else {
        return Ok(());
    };
    for field in [
        "n",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "seed",
        "logprobs",
        "stream_options",
    ] {
        if object.contains_key(field) {
            return Err(FormatError::LossyConversionBlocked {
                source_format: FormatId::OpenAiChat.as_str().to_string(),
                target_format: FormatId::OpenAiResponses.as_str().to_string(),
                field: field.to_string(),
                reason: "OpenAI Responses request has no canonical equivalent for this Chat field"
                    .to_string(),
            });
        }
    }
    if openai_chat_request_has_unsupported_responses_cache_breakpoint(object) {
        return Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::OpenAiChat.as_str().to_string(),
            target_format: FormatId::OpenAiResponses.as_str().to_string(),
            field: "messages[].content[].prompt_cache_breakpoint".to_string(),
            reason: "OpenAI Responses supports prompt cache breakpoints only on input_text, input_image, and input_file blocks".to_string(),
        });
    }
    Ok(())
}

fn openai_chat_request_has_unsupported_responses_cache_breakpoint(
    request: &Map<String, Value>,
) -> bool {
    request
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .any(|message| {
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .map(str::trim)
                .map(str::to_ascii_lowercase);
            message
                .get("content")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_object)
                .any(|part| {
                    part.contains_key("prompt_cache_breakpoint")
                        && !openai_chat_part_maps_to_cacheable_responses_input(
                            role.as_deref(),
                            part,
                        )
                })
        })
}

fn openai_chat_part_maps_to_cacheable_responses_input(
    role: Option<&str>,
    part: &Map<String, Value>,
) -> bool {
    if !matches!(role, Some("user" | "system" | "developer")) {
        return false;
    }
    matches!(
        part.get("type")
            .and_then(Value::as_str)
            .unwrap_or("text")
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "text" | "input_text" | "image_url" | "input_image" | "file" | "input_file"
    )
}

fn validate_openai_responses_to_chat(
    body: &Value,
    request: &CanonicalRequest,
) -> Result<(), FormatError> {
    validate_openai_responses_namespace_tools_to_chat(
        FormatId::OpenAiResponses,
        FormatId::OpenAiChat,
        request,
        true,
    )?;
    let Some(object) = body.as_object() else {
        return Ok(());
    };
    for field in [
        "previous_response_id",
        "truncation",
        "prompt",
        "conversation",
        "background",
        "max_tool_calls",
        "multi_agent",
    ] {
        if object.contains_key(field) {
            return Err(FormatError::LossyConversionBlocked {
                source_format: FormatId::OpenAiResponses.as_str().to_string(),
                target_format: FormatId::OpenAiChat.as_str().to_string(),
                field: field.to_string(),
                reason: "OpenAI Chat request has no canonical equivalent for this Responses field"
                    .to_string(),
            });
        }
    }
    if object
        .get("reasoning")
        .and_then(Value::as_object)
        .is_some_and(|reasoning| reasoning.contains_key("budget_tokens"))
    {
        return Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::OpenAiResponses.as_str().to_string(),
            target_format: FormatId::OpenAiChat.as_str().to_string(),
            field: "reasoning.budget_tokens".to_string(),
            reason: "OpenAI Chat reasoning_effort cannot carry this Responses reasoning field"
                .to_string(),
        });
    }
    if let Some(tools) = object.get("tools").and_then(Value::as_array) {
        for tool in tools {
            let tool_type = tool
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("function")
                .trim()
                .to_ascii_lowercase();
            if !matches!(tool_type.as_str(), "function" | "custom" | "namespace") {
                return Err(FormatError::LossyConversionBlocked {
                    source_format: FormatId::OpenAiResponses.as_str().to_string(),
                    target_format: FormatId::OpenAiChat.as_str().to_string(),
                    field: "tools".to_string(),
                    reason: format!("OpenAI Chat only supports function tools, got {tool_type}"),
                });
            }
        }
    }
    if request.tools.iter().any(|tool| tool.name.trim().is_empty()) {
        return Err(FormatError::InvalidTargetField {
            format: FormatId::OpenAiChat.as_str().to_string(),
            field: "tools[].function.name".to_string(),
            reason: "OpenAI Chat function tools require a non-empty name".to_string(),
        });
    }
    Ok(())
}

fn validate_openai_responses_namespace_tools_to_chat(
    source: FormatId,
    target: FormatId,
    request: &CanonicalRequest,
    strict: bool,
) -> Result<(), FormatError> {
    if !matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) || target != FormatId::OpenAiChat
    {
        return Ok(());
    }

    let aliases = NamespaceToolAliases::from_canonical_tools(&request.tools);
    for (tool_index, _) in request.tools.iter().enumerate() {
        if aliases.is_namespace_tool(tool_index)
            && (!aliases.is_representable_namespace_tool(tool_index)
                || strict
                    && aliases
                        .tools_for_source(tool_index)
                        .any(|child| child.grammar.is_some()))
        {
            return Err(FormatError::LossyConversionBlocked {
                source_format: source.as_str().to_string(),
                target_format: target.as_str().to_string(),
                field: format!("tools[{tool_index}]"),
                reason: "Responses namespace tool cannot be losslessly expanded into OpenAI Chat function tools"
                    .to_string(),
            });
        }
    }
    Ok(())
}

fn validate_claude_cross_format_request(body: &Value, target: FormatId) -> Result<(), FormatError> {
    if claude_request_contains_provider_cache_control(body) {
        return Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::ClaudeMessages.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "cache_control".to_string(),
            reason: "target format has no lossless equivalent for Claude cache_control".to_string(),
        });
    }

    if let Some(output_effort) = body
        .as_object()
        .and_then(|object| object.get("output_config"))
        .and_then(Value::as_object)
        .and_then(|output_config| output_config.get("effort"))
    {
        validate_claude_output_effort_value(output_effort)?;
    }

    match target {
        FormatId::OpenAiChat if claude_request_contains_tool_result_content_array(body) => {
            return Err(FormatError::LossyConversionBlocked {
                source_format: FormatId::ClaudeMessages.as_str().to_string(),
                target_format: target.as_str().to_string(),
                field: "messages[].content[].tool_result.content".to_string(),
                reason: "OpenAI Chat tool messages cannot losslessly preserve Claude multi-block tool_result content".to_string(),
            });
        }
        FormatId::OpenAiChat => {}
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact => {
            if claude_request_contains_message_thinking_blocks(body) {
                return Err(FormatError::LossyConversionBlocked {
                    source_format: FormatId::ClaudeMessages.as_str().to_string(),
                    target_format: target.as_str().to_string(),
                    field: "messages[].content[].type".to_string(),
                    reason: "OpenAI Responses request input cannot losslessly preserve Claude thinking blocks".to_string(),
                });
            }
            if claude_request_contains_tool_result_content_array(body) {
                return Err(FormatError::LossyConversionBlocked {
                    source_format: FormatId::ClaudeMessages.as_str().to_string(),
                    target_format: target.as_str().to_string(),
                    field: "messages[].content[].tool_result.content".to_string(),
                    reason: "OpenAI Responses function_call_output cannot losslessly preserve Claude multi-block tool_result content".to_string(),
                });
            }
        }
        FormatId::GeminiGenerateContent
            if claude_request_contains_redacted_thinking_blocks(body) =>
        {
            return Err(FormatError::LossyConversionBlocked {
                source_format: FormatId::ClaudeMessages.as_str().to_string(),
                target_format: target.as_str().to_string(),
                field: "messages[].content[].type".to_string(),
                reason: "Gemini request parts cannot losslessly preserve Claude redacted thinking blocks".to_string(),
            });
        }
        FormatId::GeminiGenerateContent => {}
        _ => {}
    }
    Ok(())
}

fn validate_claude_output_effort_value(value: &Value) -> Result<(), FormatError> {
    let Some(raw) = value.as_str() else {
        return Err(FormatError::InvalidTargetField {
            format: FormatId::ClaudeMessages.as_str().to_string(),
            field: "output_config.effort".to_string(),
            reason: "Claude output effort must be a string".to_string(),
        });
    };
    if crate::protocol::canonical::claude_output_effort_to_openai_reasoning_effort(raw).is_some() {
        Ok(())
    } else {
        Err(FormatError::InvalidEnumValue {
            format: FormatId::ClaudeMessages.as_str().to_string(),
            field: "output_config.effort".to_string(),
            value: raw.to_string(),
        })
    }
}

fn validate_gemini_cross_format_request(body: &Value, target: FormatId) -> Result<(), FormatError> {
    let Some(object) = body.as_object() else {
        return Ok(());
    };

    if object.contains_key("safetySettings") || object.contains_key("safety_settings") {
        return Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::GeminiGenerateContent.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "safetySettings".to_string(),
            reason: "target format has no lossless equivalent for Gemini safetySettings"
                .to_string(),
        });
    }
    if object.contains_key("cachedContent") || object.contains_key("cached_content") {
        return Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::GeminiGenerateContent.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "cachedContent".to_string(),
            reason: "target format has no lossless equivalent for Gemini cachedContent".to_string(),
        });
    }
    if let Some(generation_config) = object_by_case(object, "generationConfig", "generation_config")
    {
        if generation_config.contains_key("responseModalities")
            || generation_config.contains_key("response_modalities")
        {
            return Err(FormatError::LossyConversionBlocked {
                source_format: FormatId::GeminiGenerateContent.as_str().to_string(),
                target_format: target.as_str().to_string(),
                field: "generationConfig.responseModalities".to_string(),
                reason: "target format has no lossless equivalent for Gemini responseModalities"
                    .to_string(),
            });
        }
        if let Some(thinking_config) =
            object_by_case(generation_config, "thinkingConfig", "thinking_config")
        {
            validate_gemini_cross_format_thinking_config(thinking_config)?;
        }
    }
    if let Some(tool_config) = object_by_case(object, "toolConfig", "tool_config") {
        validate_gemini_cross_format_tool_config(tool_config, target)?;
    }
    if gemini_request_contains_builtin_tool(body, "codeExecution", "code_execution") {
        return Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::GeminiGenerateContent.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "tools[].codeExecution".to_string(),
            reason: "target format has no lossless equivalent for Gemini codeExecution".to_string(),
        });
    }
    if gemini_request_contains_builtin_tool(body, "urlContext", "url_context") {
        return Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::GeminiGenerateContent.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "tools[].urlContext".to_string(),
            reason: "target format has no lossless equivalent for Gemini urlContext".to_string(),
        });
    }
    if matches!(
        target,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && gemini_request_contains_thought_parts(body)
    {
        return Err(FormatError::LossyConversionBlocked {
            source_format: FormatId::GeminiGenerateContent.as_str().to_string(),
            target_format: target.as_str().to_string(),
            field: "contents[].parts[].thoughtSignature".to_string(),
            reason:
                "OpenAI Responses request input cannot losslessly preserve Gemini thought parts"
                    .to_string(),
        });
    }
    Ok(())
}

fn validate_gemini_cross_format_thinking_config(
    thinking_config: &Map<String, Value>,
) -> Result<(), FormatError> {
    if let Some(value) = thinking_config
        .get("thinkingLevel")
        .or_else(|| thinking_config.get("thinking_level"))
    {
        let Some(raw) = value.as_str() else {
            return Err(FormatError::InvalidTargetField {
                format: FormatId::GeminiGenerateContent.as_str().to_string(),
                field: "generationConfig.thinkingConfig.thinkingLevel".to_string(),
                reason: "Gemini thinkingLevel must be a string".to_string(),
            });
        };
        if !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "low" | "medium" | "high"
        ) {
            return Err(FormatError::InvalidEnumValue {
                format: FormatId::GeminiGenerateContent.as_str().to_string(),
                field: "generationConfig.thinkingConfig.thinkingLevel".to_string(),
                value: raw.to_string(),
            });
        }
    }
    for key in thinking_config.keys() {
        if !matches!(
            key.as_str(),
            "includeThoughts"
                | "include_thoughts"
                | "thinkingBudget"
                | "thinking_budget"
                | "thinkingLevel"
                | "thinking_level"
        ) {
            return Err(FormatError::UnsupportedField {
                format: FormatId::GeminiGenerateContent.as_str().to_string(),
                field: format!("generationConfig.thinkingConfig.{key}"),
                reason: "Gemini thinkingConfig field has no canonical cross-format mapping"
                    .to_string(),
            });
        }
    }
    Ok(())
}

fn validate_gemini_cross_format_tool_config(
    tool_config: &Map<String, Value>,
    target: FormatId,
) -> Result<(), FormatError> {
    for key in tool_config.keys() {
        if !matches!(
            key.as_str(),
            "functionCallingConfig" | "function_calling_config"
        ) {
            return Err(FormatError::UnsupportedField {
                format: FormatId::GeminiGenerateContent.as_str().to_string(),
                field: format!("toolConfig.{key}"),
                reason: "Gemini toolConfig field has no canonical cross-format mapping".to_string(),
            });
        }
    }
    let Some(function_calling_config) = object_by_case(
        tool_config,
        "functionCallingConfig",
        "function_calling_config",
    ) else {
        return Err(FormatError::UnsupportedField {
            format: FormatId::GeminiGenerateContent.as_str().to_string(),
            field: "toolConfig".to_string(),
            reason: "Gemini toolConfig must use functionCallingConfig for cross-format conversion"
                .to_string(),
        });
    };
    for key in function_calling_config.keys() {
        if !matches!(
            key.as_str(),
            "mode" | "allowedFunctionNames" | "allowed_function_names"
        ) {
            return Err(FormatError::UnsupportedField {
                format: FormatId::GeminiGenerateContent.as_str().to_string(),
                field: format!("toolConfig.functionCallingConfig.{key}"),
                reason: "Gemini functionCallingConfig field has no canonical cross-format mapping"
                    .to_string(),
            });
        }
    }
    if let Some(value) = function_calling_config.get("mode") {
        let Some(raw) = value.as_str() else {
            return Err(FormatError::InvalidTargetField {
                format: FormatId::GeminiGenerateContent.as_str().to_string(),
                field: "toolConfig.functionCallingConfig.mode".to_string(),
                reason: "Gemini function calling mode must be a string".to_string(),
            });
        };
        if !matches!(
            raw.trim().to_ascii_uppercase().as_str(),
            "NONE" | "AUTO" | "ANY" | "REQUIRED"
        ) {
            return Err(FormatError::InvalidEnumValue {
                format: FormatId::GeminiGenerateContent.as_str().to_string(),
                field: "toolConfig.functionCallingConfig.mode".to_string(),
                value: raw.to_string(),
            });
        }
    }
    if let Some(value) = function_calling_config
        .get("allowedFunctionNames")
        .or_else(|| function_calling_config.get("allowed_function_names"))
    {
        let Some(names) = value.as_array() else {
            return Err(FormatError::InvalidTargetField {
                format: FormatId::GeminiGenerateContent.as_str().to_string(),
                field: "toolConfig.functionCallingConfig.allowedFunctionNames".to_string(),
                reason: "Gemini allowedFunctionNames must be an array of strings".to_string(),
            });
        };
        if !names.iter().all(|value| value.as_str().is_some()) {
            return Err(FormatError::InvalidTargetField {
                format: FormatId::GeminiGenerateContent.as_str().to_string(),
                field: "toolConfig.functionCallingConfig.allowedFunctionNames".to_string(),
                reason: "Gemini allowedFunctionNames must be an array of strings".to_string(),
            });
        }
        if names.len() > 1 {
            return Err(FormatError::LossyConversionBlocked {
                source_format: FormatId::GeminiGenerateContent.as_str().to_string(),
                target_format: target.as_str().to_string(),
                field: "toolConfig.functionCallingConfig.allowedFunctionNames".to_string(),
                reason: "target format can represent at most one named tool choice".to_string(),
            });
        }
    }
    Ok(())
}

fn object_by_case<'a>(
    object: &'a Map<String, Value>,
    camel: &str,
    snake: &str,
) -> Option<&'a Map<String, Value>> {
    object
        .get(camel)
        .or_else(|| object.get(snake))
        .and_then(Value::as_object)
}

fn claude_request_contains_message_thinking_blocks(body: &Value) -> bool {
    claude_request_contains_block_type(body, "thinking")
        || claude_request_contains_block_type(body, "redacted_thinking")
}

fn claude_request_contains_redacted_thinking_blocks(body: &Value) -> bool {
    claude_request_contains_block_type(body, "redacted_thinking")
}

fn claude_request_contains_block_type(body: &Value, expected_type: &str) -> bool {
    let Some(messages) = body
        .as_object()
        .and_then(|object| object.get("messages"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    messages.iter().any(|message| {
        message
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().any(|block| {
                    block
                        .get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|block_type| block_type.eq_ignore_ascii_case(expected_type))
                })
            })
    })
}

fn claude_request_contains_tool_result_content_array(body: &Value) -> bool {
    let Some(messages) = body
        .as_object()
        .and_then(|object| object.get("messages"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    messages.iter().any(|message| {
        message
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().any(|block| {
                    block
                        .get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|block_type| block_type.eq_ignore_ascii_case("tool_result"))
                        && block.get("content").is_some_and(Value::is_array)
                })
            })
    })
}

fn claude_request_contains_unrepresentable_tool_result_content_for_openai_chat(
    body: &Value,
) -> bool {
    claude_request_contains_unrepresentable_tool_result_content(body, |parts| {
        !openai_chat::request::claude_tool_result_parts_are_openai_chat_representable(parts)
    })
}

fn claude_request_contains_unrepresentable_tool_result_content_for_openai_responses(
    body: &Value,
) -> bool {
    claude_request_contains_unrepresentable_tool_result_content(body, |parts| {
        !openai_responses::request::claude_tool_result_parts_are_openai_responses_representable(
            parts,
        )
    })
}

fn claude_request_contains_unrepresentable_tool_result_content(
    body: &Value,
    is_unrepresentable: impl Fn(&[Value]) -> bool,
) -> bool {
    let Some(messages) = body
        .as_object()
        .and_then(|object| object.get("messages"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    messages.iter().any(|message| {
        message
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().any(|block| {
                    block
                        .get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|block_type| block_type.eq_ignore_ascii_case("tool_result"))
                        && block
                            .get("content")
                            .and_then(Value::as_array)
                            .is_some_and(|parts| is_unrepresentable(parts.as_slice()))
                })
            })
    })
}

fn gemini_request_contains_builtin_tool(body: &Value, camel: &str, snake: &str) -> bool {
    let Some(tools) = body
        .as_object()
        .and_then(|object| object.get("tools"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    tools.iter().any(|tool| {
        tool.as_object()
            .is_some_and(|object| object.contains_key(camel) || object.contains_key(snake))
    })
}

fn gemini_request_contains_thought_parts(body: &Value) -> bool {
    let Some(contents) = body
        .as_object()
        .and_then(|object| object.get("contents"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    contents.iter().any(|content| {
        content
            .get("parts")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts.iter().any(|part| {
                    part.get("thought")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                })
            })
    })
}

fn claude_request_contains_provider_cache_control(body: &Value) -> bool {
    let Some(object) = body.as_object() else {
        return false;
    };
    object.contains_key("cache_control")
        || claude_system_contains_cache_control(object.get("system"))
        || claude_messages_contain_cache_control(object.get("messages"))
        || claude_tools_contain_cache_control(object.get("tools"))
}

fn claude_system_contains_cache_control(system: Option<&Value>) -> bool {
    match system {
        Some(Value::Array(blocks)) => blocks.iter().any(|block| {
            block
                .as_object()
                .is_some_and(|object| object.contains_key("cache_control"))
        }),
        _ => false,
    }
}

fn claude_messages_contain_cache_control(messages: Option<&Value>) -> bool {
    let Some(messages) = messages.and_then(Value::as_array) else {
        return false;
    };
    messages.iter().any(|message| {
        message
            .get("content")
            .is_some_and(claude_content_value_contains_cache_control)
    })
}

fn claude_content_value_contains_cache_control(content: &Value) -> bool {
    match content {
        Value::Array(blocks) => blocks
            .iter()
            .any(claude_content_block_contains_cache_control),
        _ => false,
    }
}

fn claude_content_block_contains_cache_control(block: &Value) -> bool {
    let Some(object) = block.as_object() else {
        return false;
    };
    if object.contains_key("cache_control") {
        return true;
    }
    object
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|block_type| block_type.eq_ignore_ascii_case("tool_result"))
        && object
            .get("content")
            .is_some_and(claude_content_value_contains_cache_control)
}

fn claude_tools_contain_cache_control(tools: Option<&Value>) -> bool {
    let Some(tools) = tools.and_then(Value::as_array) else {
        return false;
    };
    tools.iter().any(|tool| {
        tool.as_object()
            .is_some_and(|object| object.contains_key("cache_control"))
    })
}

fn build_request_conversion_report(
    source_format: &str,
    target_format: &str,
    body: &Value,
    output: &Value,
) -> ConversionReport {
    let mut report = ConversionReport::new(source_format, target_format);
    let source = body.as_object();
    let target = output.as_object();
    if let Some(source) = source {
        for key in source.keys() {
            if key == "prompt_cache_key"
                && normalize_known_format(target_format) == Some(FormatId::ClaudeMessages)
                && matches!(
                    normalize_known_format(source_format),
                    Some(
                        FormatId::OpenAiChat
                            | FormatId::OpenAiResponses
                            | FormatId::OpenAiResponsesCompact
                    )
                )
                && !target.is_some_and(|target| target.contains_key(key))
            {
                report.record(
                    key.clone(),
                    ConversionFieldStatus::Dropped,
                    Some("OpenAI prompt_cache_key is a routing key, not a Claude cache_control declaration".into()),
                );
                continue;
            }
            if key == "include"
                && matches!(
                    normalize_known_format(source_format),
                    Some(FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact)
                )
                && normalize_known_format(target_format) == Some(FormatId::OpenAiChat)
                && !target.is_some_and(|target| target.contains_key(key))
            {
                report.record(key.clone(), ConversionFieldStatus::Dropped,
                    Some("Responses include has no Chat request equivalent; omitted during conversion".to_string()));
                continue;
            }
            if matches!(
                key.as_str(),
                "access_programs" | "include" | "stream_options"
            ) && matches!(
                normalize_known_format(source_format),
                Some(FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact)
            ) && !target.is_some_and(|target| target.contains_key(key))
            {
                report.record(
                    key.clone(),
                    ConversionFieldStatus::Dropped,
                    Some(
                        "Responses backend or transport field is absent from the emitted request"
                            .into(),
                    ),
                );
                continue;
            }
            let status = if target.is_some_and(|target| target.contains_key(key)) {
                ConversionFieldStatus::Native
            } else if request_field_has_known_mapping(source_format, target_format, key.as_str()) {
                ConversionFieldStatus::Mapped
            } else {
                ConversionFieldStatus::ExtensionPreserved
            };
            report.record(key.clone(), status, None);
        }
    }
    if let Some(target) = target {
        for key in target.keys() {
            if source.is_some_and(|source| source.contains_key(key)) {
                continue;
            }
            if request_field_is_target_native(source_format, target_format, key.as_str()) {
                report.record(
                    key.clone(),
                    ConversionFieldStatus::Mapped,
                    Some("emitted from canonical field".to_string()),
                );
            }
        }
    }
    report
}

fn build_response_conversion_report(
    source_format: &str,
    target_format: &str,
    body: &Value,
    output: &Value,
) -> ConversionReport {
    let mut report = ConversionReport::new(source_format, target_format);
    let source = body.as_object();
    let target = output.as_object();
    if let Some(source) = source {
        for key in source.keys() {
            let status = if target.is_some_and(|target| target.contains_key(key)) {
                ConversionFieldStatus::Native
            } else if response_field_has_known_mapping(source_format, target_format, key.as_str()) {
                ConversionFieldStatus::Mapped
            } else {
                ConversionFieldStatus::ExtensionPreserved
            };
            report.record(key.clone(), status, None);
        }
    }
    if let Some(target) = target {
        for key in target.keys() {
            if source.is_some_and(|source| source.contains_key(key)) {
                continue;
            }
            if response_field_is_target_native(source_format, target_format, key.as_str()) {
                report.record(
                    key.clone(),
                    ConversionFieldStatus::Mapped,
                    Some("emitted from canonical response field".to_string()),
                );
            }
        }
    }
    report
}

fn request_field_has_known_mapping(source_format: &str, target_format: &str, field: &str) -> bool {
    matches!(
        (
            normalize_known_format(source_format),
            normalize_known_format(target_format),
            field,
        ),
        (
            Some(FormatId::OpenAiChat),
            Some(FormatId::OpenAiResponses),
            "messages"
        ) | (
            Some(FormatId::OpenAiChat),
            Some(FormatId::OpenAiResponses),
            "max_tokens"
        ) | (
            Some(FormatId::OpenAiChat),
            Some(FormatId::OpenAiResponses),
            "max_completion_tokens"
        ) | (
            Some(FormatId::OpenAiChat),
            Some(FormatId::OpenAiResponses),
            "response_format"
        ) | (
            Some(FormatId::OpenAiChat),
            Some(FormatId::OpenAiResponses),
            "reasoning_effort"
        ) | (
            Some(FormatId::OpenAiResponses),
            Some(FormatId::OpenAiChat),
            "input"
        ) | (
            Some(FormatId::OpenAiResponses),
            Some(FormatId::OpenAiChat),
            "instructions"
        ) | (
            Some(FormatId::OpenAiResponses),
            Some(FormatId::OpenAiChat),
            "max_output_tokens"
        ) | (
            Some(FormatId::OpenAiResponses),
            Some(FormatId::OpenAiChat),
            "text"
        ) | (
            Some(FormatId::OpenAiResponses),
            Some(FormatId::OpenAiChat),
            "reasoning"
        )
    )
}

fn request_field_is_target_native(source_format: &str, target_format: &str, field: &str) -> bool {
    matches!(
        (
            normalize_known_format(source_format),
            normalize_known_format(target_format),
            field,
        ),
        (
            Some(FormatId::OpenAiChat),
            Some(FormatId::OpenAiResponses),
            "input"
        ) | (
            Some(FormatId::OpenAiChat),
            Some(FormatId::OpenAiResponses),
            "max_output_tokens"
        ) | (
            Some(FormatId::OpenAiChat),
            Some(FormatId::OpenAiResponses),
            "text"
        ) | (
            Some(FormatId::OpenAiChat),
            Some(FormatId::OpenAiResponses),
            "reasoning"
        ) | (
            Some(FormatId::OpenAiResponses),
            Some(FormatId::OpenAiChat),
            "messages"
        ) | (
            Some(FormatId::OpenAiResponses),
            Some(FormatId::OpenAiChat),
            "max_completion_tokens"
        ) | (
            Some(FormatId::OpenAiResponses),
            Some(FormatId::OpenAiChat),
            "response_format"
        ) | (
            Some(FormatId::OpenAiResponses),
            Some(FormatId::OpenAiChat),
            "reasoning_effort"
        )
    )
}

fn response_field_has_known_mapping(source_format: &str, target_format: &str, field: &str) -> bool {
    match (
        normalize_known_format(source_format),
        normalize_known_format(target_format),
    ) {
        (Some(FormatId::OpenAiChat), Some(FormatId::OpenAiResponses)) => {
            matches!(field, "choices")
        }
        (Some(FormatId::OpenAiResponses), Some(FormatId::OpenAiChat)) => {
            matches!(
                field,
                "output" | "status" | "incomplete_details" | "output_text"
            )
        }
        (
            Some(FormatId::ClaudeMessages),
            Some(FormatId::OpenAiChat | FormatId::OpenAiResponses),
        ) => {
            matches!(field, "content" | "stop_reason" | "stop_sequence")
        }
        (
            Some(FormatId::GeminiGenerateContent),
            Some(FormatId::OpenAiChat | FormatId::OpenAiResponses),
        ) => {
            matches!(field, "candidates" | "usageMetadata" | "usage_metadata")
        }
        (
            Some(FormatId::OpenAiChat | FormatId::OpenAiResponses),
            Some(FormatId::ClaudeMessages),
        ) => {
            matches!(
                field,
                "choices" | "output" | "status" | "incomplete_details"
            )
        }
        (
            Some(FormatId::OpenAiChat | FormatId::OpenAiResponses),
            Some(FormatId::GeminiGenerateContent),
        ) => {
            matches!(
                field,
                "choices" | "output" | "status" | "incomplete_details"
            )
        }
        _ => false,
    }
}

fn response_field_is_target_native(source_format: &str, target_format: &str, field: &str) -> bool {
    match (
        normalize_known_format(source_format),
        normalize_known_format(target_format),
    ) {
        (Some(FormatId::OpenAiChat), Some(FormatId::OpenAiResponses)) => {
            matches!(field, "output" | "status" | "output_text")
        }
        (Some(FormatId::OpenAiResponses), Some(FormatId::OpenAiChat)) => matches!(field, "choices"),
        (_, Some(FormatId::OpenAiChat)) => matches!(field, "choices"),
        (_, Some(FormatId::OpenAiResponses)) => {
            matches!(field, "output" | "status" | "output_text")
        }
        (_, Some(FormatId::ClaudeMessages)) => matches!(field, "content" | "stop_reason"),
        (_, Some(FormatId::GeminiGenerateContent)) => matches!(field, "candidates"),
        _ => false,
    }
}

fn normalize_known_format(format: &str) -> Option<FormatId> {
    match FormatId::parse(format)? {
        FormatId::OpenAiResponsesCompact => Some(FormatId::OpenAiResponses),
        value => Some(value),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        convert_request, convert_request_pure, convert_request_pure_with_context, convert_response,
        convert_response_pure, FormatContext, FormatError,
    };
    use crate::formats::id::FormatId;

    #[test]
    fn round13_chat_refusal_response_has_native_or_explicit_lossy_projection() {
        let body = json!({"id":"r","model":"m","choices":[{"index":0,
            "message":{"role":"assistant","content":"prefix","refusal":"cannot comply"},"finish_reason":"stop"}]});
        for strict in [false, true] {
            let ctx = FormatContext {
                strict_format_conversion: strict,
                ..Default::default()
            };
            let result = convert_response("openai:chat", "openai:responses", &body, &ctx).unwrap();
            assert!(result["output"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|item| item["content"].as_array())
                .flatten()
                .any(|part| part["type"] == "refusal" && part["refusal"] == "cannot comply"));
        }
        for target in ["claude:messages", "gemini:generate_content"] {
            let result = super::convert_response_with_report(
                "openai:chat",
                target,
                &body,
                &FormatContext::default(),
            )
            .unwrap();
            let report = serde_json::to_value(&result.report).unwrap();
            assert!(report["response_actions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|action| action["rule"] == "refusal_as_text" && action["lossy"] == true));
            if target == "claude:messages" {
                assert_eq!(result.value["stop_reason"], "refusal");
                assert_eq!(
                    result.value["content"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(|part| part["text"].as_str())
                        .collect::<String>(),
                    "prefixcannot comply"
                );
            } else {
                assert_eq!(result.value["candidates"][0]["finishReason"], "SAFETY");
                assert_eq!(
                    result.value["candidates"][0]["content"]["parts"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(|part| part["text"].as_str())
                        .collect::<String>(),
                    "prefixcannot comply"
                );
            }
            assert!(convert_response_pure("openai:chat", target, &body).is_err());
            assert!(convert_response(
                "openai:chat",
                target,
                &body,
                &FormatContext {
                    strict_format_conversion: true,
                    ..Default::default()
                }
            )
            .is_err());
        }
    }

    #[test]
    fn round13_chat_refusal_history_projects_only_at_runtime_with_loss_report() {
        let body = json!({"model":"m","messages":[{"role":"assistant","content":null,"refusal":"cannot comply"},{"role":"user","content":"next"}]});
        let responses = convert_request_pure("openai:chat", "openai:responses", &body)
            .unwrap()
            .value;
        assert_eq!(responses["input"][0]["content"][0]["type"], "refusal");
        assert_eq!(
            responses["input"][0]["content"][0]["refusal"],
            "cannot comply"
        );
        for target in ["claude:messages", "gemini:generate_content"] {
            let result = super::convert_request_with_report(
                "openai:chat",
                target,
                &body,
                &FormatContext::default(),
            )
            .unwrap();
            let report = serde_json::to_value(&result.report).unwrap();
            assert!(report["actions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|action| action["rule"] == "refusal_as_text" && action["lossy"] == true));
            let parsed = super::parse_request_pure(target, &result.value).unwrap();
            let assistants = parsed
                .messages
                .iter()
                .filter(|message| message.role == crate::CanonicalRole::Assistant)
                .collect::<Vec<_>>();
            assert_eq!(
                assistants.len(),
                1,
                "{target}: preserve the source assistant turn"
            );
            let actual = assistants[0]
                .content
                .iter()
                .filter_map(|block| match block {
                    crate::CanonicalContentBlock::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<String>();
            assert_eq!(actual, "cannot comply");
            assert!(convert_request_pure("openai:chat", target, &body).is_err());
            assert!(convert_request(
                "openai:chat",
                target,
                &body,
                &FormatContext {
                    strict_format_conversion: true,
                    ..Default::default()
                }
            )
            .is_err());
        }
    }

    fn round12_transport_request(source: &str) -> serde_json::Value {
        if source == "openai:chat" {
            json!({"model":"source-model","messages":[{"role":"user","content":"hello"}],"max_tokens":32})
        } else {
            json!({"model":"source-model","input":[{"role":"user","content":"hello"}],"max_output_tokens":32})
        }
    }

    #[test]
    fn round12_runtime_boolean_stream_uses_explicit_transport_context_in_strict_conversion() {
        for source in ["openai:chat", "openai:responses"] {
            for client_stream in [false, true] {
                for upstream_stream in [false, true] {
                    let mut request = round12_transport_request(source);
                    request["stream"] = json!(client_stream);
                    let context = FormatContext::default()
                        .with_mapped_model("claude-target")
                        .with_upstream_stream(upstream_stream);
                    let loose =
                        convert_request(source, "claude:messages", &request, &context).unwrap();
                    let strict = convert_request(source, "claude:messages", &request,
                        &context.with_strict_format_conversion(true))
                        .expect("a boolean transport control already handled by the explicit upstream plan is not a model capability loss");
                    // Permissive conversion can add native prompt-cache
                    // breakpoints. Compare transport and message semantics,
                    // not that intentionally different cache representation.
                    for (mode, converted) in [("strict", &strict), ("loose", &loose)] {
                        assert_eq!(
                            converted.get("stream"),
                            upstream_stream.then_some(&json!(true)),
                            "{source}/{mode}: client={client_stream}, upstream={upstream_stream}"
                        );
                        assert_eq!(converted["model"], "claude-target");
                        assert_eq!(converted["max_tokens"], 32);
                        let messages = converted["messages"].as_array().unwrap();
                        assert_eq!(messages.len(), 1);
                        assert_eq!(messages[0]["role"], "user");
                        let content = &messages[0]["content"];
                        let text = if let Some(text) = content.as_str() {
                            text.to_owned()
                        } else {
                            let parts = content.as_array().unwrap();
                            assert!(parts.iter().all(|part| part["type"] == "text"));
                            parts
                                .iter()
                                .map(|part| part["text"].as_str().unwrap())
                                .collect::<String>()
                        };
                        assert_eq!(text, "hello");
                    }
                }
            }
        }
    }

    #[test]
    fn round12_stream_audit_keeps_invalid_fields_and_pure_conversion_protected() {
        let strict = FormatContext::default()
            .with_upstream_stream(true)
            .with_strict_format_conversion(true);
        for source in ["openai:chat", "openai:responses"] {
            for invalid in [
                json!("true"),
                json!(1),
                json!({"enabled":true}),
                json!([]),
                json!(null),
            ] {
                let mut request = round12_transport_request(source);
                request["stream"] = invalid;
                assert!(
                    convert_request(source, "claude:messages", &request, &strict).is_err(),
                    "a non-boolean source stream must not be admitted by a key-only allowlist"
                );
            }
            let mut unknown = round12_transport_request(source);
            unknown["unknown_transport_field"] = json!(true);
            assert!(
                matches!(convert_request(source, "claude:messages", &unknown, &strict),
                Err(FormatError::UnauditedField { field, .. }) if field == "unknown_transport_field")
            );
            let mut nested = round12_transport_request(source);
            nested["stream"] = json!(true);
            nested[if source == "openai:chat" {
                "messages"
            } else {
                "input"
            }][0]["stream"] = json!(true);
            assert!(
                convert_request(source, "claude:messages", &nested, &strict).is_err(),
                "a nested field with the same name is not the root transport control"
            );
            let mut native_stream = round12_transport_request(source);
            native_stream["stream"] = json!(true);
            assert!(
                convert_request_pure_with_context(
                    source,
                    "claude:messages",
                    &native_stream,
                    &strict
                )
                .is_err(),
                "the pure converter clears runtime transport edits and cannot silently drop a true stream flag"
            );
        }
    }

    #[test]
    fn round12_claude_context_window_is_known_without_relaxing_unknown_stop_policy() {
        let body = json!({"id":"round12","type":"message","role":"assistant","model":"claude",
            "content":[{"type":"text","text":"partial"}],"stop_reason":"model_context_window_exceeded",
            "usage":{"input_tokens":7,"output_tokens":3}});
        for strict in [false, true] {
            super::validate_claude_response_stop_reason(&body, strict)
                .expect("the native context-window limit is a known Claude stop reason");
            let ctx = FormatContext::default().with_strict_format_conversion(strict);
            let chat = convert_response("claude:messages", "openai:chat", &body, &ctx).unwrap();
            assert_eq!(chat["choices"][0]["finish_reason"], "length");
            assert_eq!(chat["choices"][0]["message"]["content"], "partial");
            let mut unknown = body.clone();
            unknown["stop_reason"] = json!("future_stop_reason");
            let result = convert_response("claude:messages", "openai:chat", &unknown, &ctx);
            if strict {
                assert!(
                    matches!(result, Err(FormatError::InvalidEnumValue { field, .. }) if field == "stop_reason")
                );
            } else {
                assert!(
                    result.is_ok(),
                    "keep the existing permissive unknown-stop policy"
                );
            }
            let mut malformed = body.clone();
            malformed["stop_reason"] = json!(17);
            assert!(
                matches!(super::validate_claude_response_stop_reason(&malformed, strict),
                Err(FormatError::InvalidTargetField { field, .. }) if field == "stop_reason")
            );
        }
    }

    #[test]
    fn runtime_responses_loads_additional_tools_from_history_for_direct_targets() {
        let body = json!({"input":[
            {"role":"user","content":"find a tool"},
            {"type":"additional_tools","role":"developer","tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}]},
            {"type":"function_call","call_id":"c","name":"lookup","arguments":"{\"q\":\"x\"}"},
            {"type":"function_call_output","call_id":"c","output":"found"}
        ]});
        for source in ["openai:responses", "openai:responses:compact"] {
            for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
                let converted =
                    convert_request(source, target, &body, &FormatContext::default()).unwrap();
                let schema = match target {
                    "openai:chat" => &converted["tools"][0]["function"]["parameters"],
                    "claude:messages" => &converted["tools"][0]["input_schema"],
                    _ => &converted["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"],
                };
                assert_eq!(
                    schema["properties"]["q"]["type"], "string",
                    "{target}: {converted}"
                );
                assert_eq!(schema["required"], json!(["q"]));
            }
        }
    }

    #[test]
    fn runtime_responses_history_namespaces_reach_direct_targets_and_restore_calls() {
        let body = json!({"input":[
            {"role":"user","content":"find a tool"},
            {"type":"additional_tools","role":"developer","tools":[{"type":"namespace","name":"library","description":"Library tools","tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}]},
            {"type":"function_call","call_id":"c","namespace":"library","name":"lookup","arguments":"{\"q\":\"x\"}"},
            {"type":"function_call_output","call_id":"c","output":"found"}
        ],"tool_choice":{"type":"function","namespace":"library","name":"lookup"}});
        let ctx =
            FormatContext::default().with_report_context(json!({"original_request_body":body}));
        for target in ["claude:messages", "gemini:generate_content"] {
            let converted = convert_request("openai:responses", target, &body, &ctx).unwrap();
            let (declared, choice, called) = if target == "claude:messages" {
                (
                    &converted["tools"][0]["name"],
                    &converted["tool_choice"]["name"],
                    &converted["messages"][1]["content"][0]["name"],
                )
            } else {
                (
                    &converted["tools"][0]["functionDeclarations"][0]["name"],
                    &converted["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
                    &converted["contents"][1]["parts"][0]["functionCall"]["name"],
                )
            };
            assert!(declared.as_str().is_some_and(|name| name != "library"));
            assert_eq!(choice, declared, "{target}: {converted}");
            assert_eq!(called, declared, "{target}: {converted}");
            let response = if target == "claude:messages" {
                json!({"id":"reply","type":"message","role":"assistant","model":"m","content":[{"type":"tool_use","id":"c2","name":declared,"input":{"q":"y"}}],"stop_reason":"tool_use"})
            } else {
                json!({"candidates":[{"content":{"parts":[{"functionCall":{"id":"c2","name":declared,"args":{"q":"y"}}}]},"finishReason":"STOP"}]})
            };
            let restored = convert_response(target, "openai:responses", &response, &ctx).unwrap();
            let call = restored["output"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["type"] == "function_call")
                .unwrap();
            assert_eq!(call["name"], "lookup");
            assert_eq!(call["namespace"], "library");
        }
    }

    #[test]
    fn gemini_tool_followup_projects_json_results_as_chat_text_and_preserves_responses_history() {
        let result =
            json!({"value":"echo-live-927","nested":{"list":[1,true,null,{"quoted":"a\"b"}]}});
        let body = json!({
            "contents":[
                {"role":"model","parts":[{"functionCall":{"id":"call_echo","name":"echo","args":{"value":"echo-live-927"}}}]},
                {"role":"user","parts":[{"functionResponse":{"id":"call_echo","name":"echo","response":result}}]}
            ]
        });
        let ctx = FormatContext::default();
        let chat = convert_request("gemini:generate_content", "openai:chat", &body, &ctx).unwrap();
        let tool = chat["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|message| message["role"] == "tool")
            .unwrap();
        assert_eq!(tool["tool_call_id"], "call_echo");
        let text = tool["content"]
            .as_str()
            .expect("Gemini JSON tool result must be Chat text, not an object");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(text).unwrap(),
            result
        );
        for response in [
            convert_request("gemini:generate_content", "openai:responses", &body, &ctx).unwrap(),
            convert_request("openai:chat", "openai:responses", &chat, &ctx).unwrap(),
        ] {
            let item = response["input"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["type"] == "function_call_output")
                .unwrap();
            assert_eq!(item["call_id"], "call_echo");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(item["output"].as_str().unwrap())
                    .unwrap(),
                result
            );
        }
        for result in [
            json!([1, true, {"value":2}]),
            json!([{"type":"text","text":"JSON data, not content parts"}]),
            json!(42),
            json!(false),
        ] {
            let mut structured = body.clone();
            structured["contents"][1]["parts"][0]["functionResponse"]["response"] =
                json!({"result":result});
            let chat = convert_request("gemini:generate_content", "openai:chat", &structured, &ctx)
                .unwrap();
            let tool = chat["messages"]
                .as_array()
                .unwrap()
                .iter()
                .find(|message| message["role"] == "tool")
                .unwrap();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(tool["content"].as_str().unwrap())
                    .unwrap(),
                result
            );
            let projections = vec![
                convert_request("openai:chat", "openai:responses", &chat, &ctx).unwrap(),
                convert_request(
                    "gemini:generate_content",
                    "openai:responses",
                    &structured,
                    &ctx,
                )
                .unwrap(),
            ];
            for responses in projections {
                let output = responses["input"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|item| item["type"] == "function_call_output")
                    .unwrap();
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(output["output"].as_str().unwrap())
                        .unwrap(),
                    result
                );
            }
        }
        for content in [
            json!("literal text"),
            json!([{"type":"text","text":"part text"}]),
            json!({"ok":true}),
        ] {
            let native = json!({"model":"m","messages":[
                {"role":"assistant","content":null,"tool_calls":[{"id":"call_echo","type":"function","function":{"name":"echo","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"call_echo","content":content}
            ]});
            let projected = convert_request("openai:chat", "openai:chat", &native, &ctx).unwrap();
            assert_eq!(projected["messages"][1]["content"], content);
        }
    }

    fn round9_gemini_tool_history(function_response: serde_json::Value) -> serde_json::Value {
        json!({"tools":[{"functionDeclarations":[{"name":"plot","parameters":{"type":"OBJECT","properties":{}}}]}],"contents":[
            {"role":"model","parts":[{"functionCall":{"id":"call_plot","name":"plot","args":{}}}]},
            {"role":"user","parts":[{"functionResponse":function_response}]}
        ]})
    }

    fn round9_claude_tool_result(body: &serde_json::Value) -> &serde_json::Value {
        body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|message| message["role"] == "user")
            .flat_map(|message| message["content"].as_array().into_iter().flatten())
            .find(|block| block["type"] == "tool_result")
            .expect("a user tool result must retain the original call association")
    }

    #[test]
    fn round9_gemini_tool_result_keeps_result_siblings_for_every_text_target() {
        let result = json!({"result":{"count":1},"warnings":["partial"],"cursor":"next"});
        let source =
            round9_gemini_tool_history(json!({"id":"call_plot","name":"plot","response":result}));
        for target in ["openai:chat", "openai:responses", "claude:messages"] {
            let converted = convert_request(
                "gemini:generate_content",
                target,
                &source,
                &FormatContext::default(),
            )
            .unwrap();
            let text = if target == "openai:chat" {
                let tool = converted["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|item| item["role"] == "tool")
                    .unwrap();
                assert_eq!(tool["tool_call_id"], "call_plot");
                tool["content"].as_str().unwrap()
            } else if target == "openai:responses" {
                let tool = converted["input"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|item| item["type"] == "function_call_output")
                    .unwrap();
                assert_eq!(tool["call_id"], "call_plot");
                tool["output"].as_str().unwrap()
            } else {
                let tool = round9_claude_tool_result(&converted);
                assert_eq!(tool["tool_use_id"], "call_plot");
                tool["content"].as_str().unwrap()
            };
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(text).unwrap(),
                result,
                "{target}"
            );
        }
    }

    #[test]
    fn round9_gemini_native_tool_result_media_stays_inside_the_associated_result() {
        let result = json!({"result":{"image":{"$ref":"plot"}},"warnings":["partial"]});
        let source = round9_gemini_tool_history(
            json!({"id":"call_plot","name":"plot","response":result,
            "parts":[{"inlineData":{"mimeType":"image/png","data":"aW1hZ2U=","displayName":"plot"}}]}),
        );
        let converted = convert_request(
            "gemini:generate_content",
            "claude:messages",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        let tool = round9_claude_tool_result(&converted);
        assert_eq!(tool["tool_use_id"], "call_plot");
        let content = tool["content"]
            .as_array()
            .expect("native media belongs in the tool result content, not JSON text");
        let business_texts = content
            .iter()
            .filter_map(|block| block["text"].as_str())
            .filter_map(|text| serde_json::from_str::<serde_json::Value>(text).ok())
            .collect::<Vec<_>>();
        assert!(business_texts.contains(&result));
        let images = content
            .iter()
            .filter(|block| block["type"] == "image")
            .collect::<Vec<_>>();
        assert_eq!(images.len(), 1);
        assert_eq!(
            images[0],
            &json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":"aW1hZ2U="}})
        );
    }

    #[test]
    fn round9_claude_tool_result_media_uses_gemini_native_function_response_parts() {
        let source = json!({"model":"claude","max_tokens":64,"messages":[
            {"role":"assistant","content":[{"type":"tool_use","id":"call_plot","name":"plot","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_plot","content":[
                {"type":"text","text":"A chart was produced."},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"aW1hZ2U="}}
            ]}]}
        ]});
        let converted = convert_request(
            "claude:messages",
            "gemini:generate_content",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        let result = converted["contents"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|content| content["parts"].as_array().unwrap())
            .find_map(|part| part.get("functionResponse"))
            .unwrap();
        assert_eq!(result["id"], "call_plot");
        assert_eq!(result["name"], "plot");
        assert_eq!(
            result["response"],
            json!({"result":"A chart was produced."})
        );
        assert_eq!(
            result["parts"],
            json!([{"inlineData":{"mimeType":"image/png","data":"aW1hZ2U="}}])
        );
    }

    #[test]
    fn round9_gemini_tool_result_wrapper_and_business_media_names_are_not_confused() {
        for (response, expected, is_error) in [
            (
                json!({"result":"legacy result"}),
                json!("legacy result"),
                false,
            ),
            (json!({"output":"CLI output"}), json!("CLI output"), false),
            (json!({"error":"failed"}), json!("failed"), true),
            (
                json!({"error":"field value","other":1}),
                json!({"error":"field value","other":1}),
                false,
            ),
            (
                json!({"result":1,"inlineData":{"data":"business"},"parts":[{"fileData":"business"}]}),
                json!({"result":1,"inlineData":{"data":"business"},"parts":[{"fileData":"business"}]}),
                false,
            ),
            (
                json!({"result":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"business"}}]}),
                json!([{"type":"image","source":{"type":"base64","media_type":"image/png","data":"business"}}]),
                false,
            ),
        ] {
            let source = round9_gemini_tool_history(
                json!({"id":"call_plot","name":"plot","response":response}),
            );
            let converted = convert_request(
                "gemini:generate_content",
                "claude:messages",
                &source,
                &FormatContext::default(),
            )
            .unwrap();
            let tool = round9_claude_tool_result(&converted);
            assert_eq!(
                tool["is_error"].as_bool().unwrap_or(false),
                is_error,
                "{response}"
            );
            let text = tool["content"]
                .as_str()
                .expect("business JSON must never become native image content");
            let actual = if expected.is_string() {
                json!(text)
            } else {
                serde_json::from_str(text).unwrap()
            };
            assert_eq!(actual, expected, "{response}");
        }
    }

    #[test]
    fn round9_gemini_model_function_response_splits_only_the_result_role() {
        let source = json!({"contents":[
            {"role":"user","parts":[{"text":"start"}]},
            {"role":"model","parts":[{"functionCall":{"id":"call_plot","name":"plot","args":{}}}]},
            {"role":"model","parts":[{"text":"before"},{"functionResponse":{"id":"call_plot","name":"plot","response":{"result":"done"}}},{"text":"after"}]}
        ]});
        let converted = convert_request(
            "gemini:generate_content",
            "claude:messages",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        let messages = converted["messages"].as_array().unwrap();
        let roles = messages
            .iter()
            .map(|message| message["role"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(roles, vec!["user", "assistant", "user", "assistant"]);
        assert_eq!(messages[1]["content"][0]["type"], "tool_use");
        assert_eq!(messages[1]["content"][0]["id"], "call_plot");
        assert_eq!(
            messages[1]["content"][1],
            json!({"type":"text","text":"before"})
        );
        assert_eq!(round9_claude_tool_result(&converted)["content"], "done");
        assert_eq!(
            round9_claude_tool_result(&converted)["tool_use_id"],
            "call_plot"
        );
        assert_eq!(messages[3]["content"], "after");

        let native = convert_request(
            "gemini:generate_content",
            "gemini:generate_content",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        let content = native["contents"]
            .as_array()
            .unwrap()
            .iter()
            .find(|content| {
                content["parts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|part| part.get("functionResponse").is_some())
            })
            .unwrap();
        assert_eq!(content["role"], "model");
        let parts = content["parts"].as_array().unwrap();
        let result_index = parts
            .iter()
            .position(|part| part.get("functionResponse").is_some())
            .unwrap();
        assert_eq!(parts[result_index - 1]["text"], "before");
        assert_eq!(parts[result_index + 1]["text"], "after");
    }

    #[test]
    fn round9_named_tool_media_keeps_reference_labels_and_native_payload() {
        let response =
            json!({"first":{"$ref":"plot"},"second":{"$ref":"remote"},"parts":"business"});
        let native_result = json!({"id":"call_plot","name":"plot","response":response,"parts":[
            {"inlineData":{"mimeType":"image/png","data":"aW1hZ2U=","displayName":"plot"}},
            {"fileData":{"mimeType":"image/jpeg","fileUri":"https://example.invalid/remote.jpg","displayName":"remote"}}
        ]});
        let source = round9_gemini_tool_history(native_result.clone());
        for strict in [false, true] {
            let context = FormatContext::default().with_strict_format_conversion(strict);
            let native = convert_request(
                "gemini:generate_content",
                "gemini:generate_content",
                &source,
                &context,
            )
            .unwrap();
            let actual = native["contents"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|content| content["parts"].as_array().unwrap())
                .find_map(|part| part.get("functionResponse"))
                .unwrap();
            assert_eq!(actual, &native_result);
            for target in ["claude:messages", "openai:chat", "openai:responses"] {
                let converted =
                    convert_request("gemini:generate_content", target, &source, &context)
                        .unwrap_or_else(|error| panic!("{target}; strict={strict}: {error}"));
                let (parts, image_type) = if target == "claude:messages" {
                    let tool = round9_claude_tool_result(&converted);
                    assert_eq!(tool["tool_use_id"], "call_plot");
                    (tool["content"].as_array().unwrap(), "image")
                } else if target == "openai:chat" {
                    let tool = converted["messages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|item| item["role"] == "tool")
                        .unwrap();
                    assert_eq!(tool["tool_call_id"], "call_plot");
                    (tool["content"].as_array().unwrap(), "image_url")
                } else {
                    let tool = converted["input"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|item| item["type"] == "function_call_output")
                        .unwrap();
                    assert_eq!(tool["call_id"], "call_plot");
                    (tool["output"].as_array().unwrap(), "input_image")
                };
                assert!(parts
                    .iter()
                    .filter_map(|part| part["text"].as_str())
                    .any(|text| serde_json::from_str::<serde_json::Value>(text)
                        .ok()
                        .as_ref()
                        == Some(&response)));
                let media = parts
                    .iter()
                    .enumerate()
                    .filter(|(_, part)| part["type"] == image_type)
                    .collect::<Vec<_>>();
                assert_eq!(media.len(), 2, "{target}; strict={strict}");
                for ((index, _), name) in media.iter().zip(["plot", "remote"]) {
                    assert!(*index > 0);
                    assert_eq!(parts[*index - 1]["text"], format!("[Attachment: {name}]"));
                }
                let encoded = serde_json::to_string(parts).unwrap();
                assert!(encoded.contains("aW1hZ2U="));
                assert!(encoded.contains("https://example.invalid/remote.jpg"));
            }
        }
    }

    #[test]
    fn round9_tool_media_rejects_unsupported_audio_and_invalid_containers() {
        for strict in [false, true] {
            let context = FormatContext::default().with_strict_format_conversion(strict);
            let source = round9_gemini_tool_history(
                json!({"id":"call_plot","name":"plot","response":{"result":"audio"},
                "parts":[{"inlineData":{"mimeType":"audio/wav","data":"AQID"}}]}),
            );
            for target in ["claude:messages", "openai:responses"] {
                assert!(
                    convert_request("gemini:generate_content", target, &source, &context).is_err(),
                    "unsupported audio cannot silently become JSON text: {target}; strict={strict}"
                );
            }
            let native = convert_request(
                "gemini:generate_content",
                "gemini:generate_content",
                &source,
                &context,
            )
            .unwrap();
            assert!(serde_json::to_string(&native)
                .unwrap()
                .contains("audio/wav"));
            for invalid in [
                json!({"inlineData":{"mimeType":"image/png","data":"AQID"},"text":"not a FunctionResponsePart"}),
                json!({"inlineData":{"mimeType":"image/png","data":"AQID"},"fileData":{"mimeType":"image/png","fileUri":"https://example.invalid/image.png"}}),
                json!({"text":"not a native function response media part"}),
            ] {
                let invalid = round9_gemini_tool_history(
                    json!({"id":"call_plot","name":"plot","response":{"result":"bad"},"parts":[invalid]}),
                );
                for target in ["openai:chat", "claude:messages", "openai:responses"] {
                    assert!(
                        convert_request("gemini:generate_content", target, &invalid, &context)
                            .is_err(),
                        "{target}"
                    );
                }
            }
        }
        let invalid_claude = json!({"model":"claude","max_tokens":32,"messages":[
            {"role":"assistant","content":[{"type":"tool_use","id":"call_plot","name":"plot","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_plot","content":[{"type":"image","source":{"type":"unsupported","data":"AQID"}}]}]}
        ]});
        assert!(convert_request(
            "claude:messages",
            "gemini:generate_content",
            &invalid_claude,
            &FormatContext::default()
        )
        .is_err());
    }

    #[test]
    fn round9_native_pdf_tool_result_uses_target_document_and_file_blocks() {
        let source = round9_gemini_tool_history(
            json!({"id":"call_plot","name":"plot","response":{"result":"PDF"},
            "parts":[{"inlineData":{"mimeType":"application/pdf","data":"JVBERg==","displayName":"report"}}]}),
        );
        let claude = convert_request(
            "gemini:generate_content",
            "claude:messages",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        let content = round9_claude_tool_result(&claude)["content"]
            .as_array()
            .unwrap();
        let document = content
            .iter()
            .find(|part| part["type"] == "document")
            .unwrap();
        assert_eq!(
            document["source"],
            json!({"type":"base64","media_type":"application/pdf","data":"JVBERg=="})
        );
        let responses = convert_request(
            "gemini:generate_content",
            "openai:responses",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        let output = responses["input"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call_output")
            .unwrap();
        let file = output["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|part| part["type"] == "input_file")
            .unwrap();
        assert_eq!(file["file_data"], "data:application/pdf;base64,JVBERg==");
    }

    #[test]
    fn round9_gemini_tool_media_processing_metadata_stays_native_or_refuses_conversion() {
        for (key, value) in [
            ("videoMetadata", json!({"startOffset":"1s"})),
            ("documentMetadata", json!({"startPage":1})),
            ("spreadsheetMetadata", json!({"sheetName":"first"})),
            ("audioMetadata", json!({"startOffset":"1s"})),
            ("mediaProcessing", json!("MEDIA_PROCESSING_AUTO")),
            ("mediaResolution", json!({"level":"MEDIA_RESOLUTION_HIGH"})),
        ] {
            let mut part = json!({"inlineData":{"mimeType":"image/png","data":"AQID"}});
            part[key] = value;
            let result = json!({"id":"call_plot","name":"plot","response":{"result":"keep metadata"},"parts":[part]});
            let source = round9_gemini_tool_history(result.clone());
            for strict in [false, true] {
                let context = FormatContext::default().with_strict_format_conversion(strict);
                let native = convert_request(
                    "gemini:generate_content",
                    "gemini:generate_content",
                    &source,
                    &context,
                )
                .unwrap();
                let actual = native["contents"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|content| content["parts"].as_array().unwrap())
                    .find_map(|part| part.get("functionResponse"))
                    .unwrap();
                assert_eq!(actual, &result);
                for target in ["openai:chat", "openai:responses", "claude:messages"] {
                    assert!(
                        convert_request("gemini:generate_content", target, &source, &context)
                            .is_err(),
                        "{target} cannot silently ignore {key}; strict={strict}"
                    );
                }
            }
        }
        let audio_url = round9_gemini_tool_history(
            json!({"id":"call_plot","name":"plot","response":{"result":"audio"},
            "parts":[{"fileData":{"mimeType":"audio/wav","fileUri":"https://example.invalid/audio.wav"}}]}),
        );
        for target in ["claude:messages", "openai:responses"] {
            assert!(convert_request(
                "gemini:generate_content",
                target,
                &audio_url,
                &FormatContext::default()
            )
            .is_err());
        }
    }

    #[test]
    fn structured_json_fence_conversion_keeps_tools_usage_and_native_text() {
        let fenced = "```json\n{\"ok\":true}\n```";
        let body = json!({"id":"r","model":"m","choices":[{"index":0,
            "message":{"role":"assistant","content":fenced,"tool_calls":[
                {"id":"call1","type":"function","function":{"name":"f","arguments":"{}"}}
            ]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}});
        let ctx = FormatContext::default().with_report_context(json!({
            "original_request_body":{"response_format":{"type":"json_object"}}
        }));
        let converted = convert_response("openai:chat", "claude:messages", &body, &ctx).unwrap();
        assert_eq!(converted["content"][0]["text"], "{\"ok\":true}");
        assert_eq!(converted["content"][1]["type"], "tool_use");
        assert_eq!(converted["usage"]["input_tokens"], 7);
        assert_eq!(converted["usage"]["output_tokens"], 3);
        let ordinary = convert_response(
            "openai:chat",
            "claude:messages",
            &body,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(ordinary["content"][0]["text"], fenced);
        let native = convert_response("openai:chat", "openai:chat", &body, &ctx).unwrap();
        assert_eq!(native["choices"][0]["message"]["content"], fenced);
    }

    #[test]
    fn gemini_json_response_restores_adapted_free_object_tool_input() {
        let name = "invalid tool/name";
        let alias = crate::formats::openai::namespace::gemini_tool_name(name);
        let body = json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":alias,"args":{"payload":"{\"x\":1}"}}}]},"finishReason":"STOP"}]});
        for enabled in [false, true] {
            let ctx = FormatContext::default().with_report_context(json!({
                "gemini_free_object_schema":enabled,
                "original_request_body":{"tools":[{"type":"function","function":{"name":name,
                    "parameters":{"type":"object","properties":{"payload":{"type":"object"}}}
                }}]}
            }));
            let response = super::parse_response("gemini:generate_content", &body, &ctx).unwrap();
            let input = response
                .content
                .iter()
                .find_map(|block| match block {
                    crate::protocol::canonical::CanonicalContentBlock::ToolUse {
                        name: decoded,
                        input,
                        ..
                    } if decoded == name => Some(input),
                    _ => None,
                })
                .unwrap();
            assert_eq!(
                input["payload"],
                if enabled {
                    json!({"x":1})
                } else {
                    json!("{\"x\":1}")
                }
            );
        }
    }

    #[test]
    fn glm_tool_cr_json_repair_is_model_scoped_lossy_and_leaves_native_text() {
        for (model, strict, repaired) in [
            ("vendor/GLM-5.3-FLASH", false, true),
            ("glm-5.3-flash", true, false),
            ("ordinary", false, false),
        ] {
            let input = json!({"s":"a\rb\r\nc\\r","list":["d\re"]});
            let body = json!({"model":model,"choices":[{"index":0,"message":{"role":"assistant","content":"text\rkeep","tool_calls":[
                {"id":"c","type":"function","function":{"name":"f","arguments":input.to_string()}}
            ]},"finish_reason":"tool_calls"}]});
            let ctx = FormatContext::default().with_strict_format_conversion(strict);
            let converted =
                convert_response("openai:chat", "claude:messages", &body, &ctx).unwrap();
            assert_eq!(converted["content"][0]["text"], "text\rkeep");
            assert_eq!(
                converted["content"][1]["input"],
                if repaired {
                    json!({"s":"ab\r\nc\\r","list":["de"]})
                } else {
                    input.clone()
                }
            );
            let report = super::response_adaptation_report_for_converted_body(
                "openai:chat",
                "claude:messages",
                &body,
                &converted,
                &ctx,
            );
            assert_eq!(report, repaired.then(|| json!({"schema_version":1,"actions":[{"rule":"glm_flash_tool_args_cr","count":2,"lossy":true}]})));
            assert!(super::response_adaptation_report_for_converted_body(
                "openai:chat",
                "claude:messages",
                &body,
                &json!({"unrelated":true}),
                &ctx
            )
            .is_none());
            let native = convert_response("openai:chat", "openai:chat", &body, &ctx).unwrap();
            assert_eq!(
                native["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
                input.to_string()
            );
        }
    }

    #[test]
    fn openai_cli_alias_is_not_a_primary_format() {
        assert_eq!(FormatId::parse("openai:cli"), None);
    }

    #[test]
    fn converts_openai_chat_to_responses_via_registry() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let ctx = FormatContext::default().with_mapped_model("gpt-target");

        let converted = convert_request("openai:chat", "openai:responses", &body, &ctx)
            .expect("request conversion should succeed");

        assert_eq!(converted["model"], "gpt-target");
        assert_eq!(converted["input"][0]["type"], "message");
        assert_eq!(converted["input"][0]["content"][0]["type"], "input_text");
    }

    #[test]
    fn claude_request_to_responses_accepts_context_management() {
        let body = json!({
            "model": "claude-sonnet",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 128,
            "context_management": {
                "edits": [{"type": "clear_tool_uses_20250919"}]
            }
        });

        let converted = convert_request_pure("claude:messages", "openai:responses", &body)
            .expect("context_management is audited for Claude cross-format requests")
            .value;

        assert_eq!(converted["model"], "claude-sonnet");
        assert!(converted.get("context_management").is_none());
    }

    #[test]
    fn pure_request_conversion_does_not_apply_model_or_stream_edits() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let ctx = FormatContext::default()
            .with_mapped_model("gpt-target")
            .with_upstream_stream(true);

        let converted =
            convert_request_pure_with_context("openai:chat", "openai:responses", &body, &ctx)
                .expect("pure conversion should succeed");

        assert_eq!(converted.value["model"], "gpt-source");
        assert!(converted.value.get("stream").is_none());
        assert!(converted
            .report
            .fields
            .iter()
            .any(|field| field.field == "messages"));
    }

    /// Gemini runs `googleSearch` server-side, so the only trace of the search
    /// is `groundingMetadata`. Clients on the other formats have to receive it
    /// as their own native citations or the answer arrives unverifiable.
    #[test]
    fn gemini_grounding_reaches_every_cross_format_client_as_citations() {
        let gemini = grounded_gemini_response();

        for target in ["openai:chat", "openai:responses"] {
            let converted =
                convert_response_pure("gemini:generate_content", target, &gemini).expect(target);
            let body = serde_json::to_string(&converted.value).expect("serialize");
            let annotations = find_first_array(&converted.value, "annotations")
                .unwrap_or_else(|| panic!("{target} dropped the grounding metadata: {body}"));
            let annotation = json!({
                "type": "url_citation",
                "url": "https://time.gov/",
                "title": "time.gov",
                "start_index": 0,
                "end_index": 9,
            });
            assert_eq!(
                annotations,
                &json!([if target == "openai:chat" {
                    crate::formats::shared::citations::responses_annotation_to_chat(&annotation)
                        .unwrap()
                } else {
                    annotation
                }]),
                "{target} annotations"
            );
        }

        let converted = convert_response(
            "gemini:generate_content",
            "claude:messages",
            &gemini,
            &FormatContext::default(),
        )
        .expect("claude:messages");
        let body = serde_json::to_string(&converted).expect("serialize");
        let citations = find_first_array(&converted, "citations")
            .unwrap_or_else(|| panic!("claude:messages dropped the grounding metadata: {body}"));
        assert_eq!(
            citations,
            &json!([{
                "type": "web_search_result_location",
                "url": "https://time.gov/",
                "title": "time.gov",
                "cited_text": "今天是 2026 ",
                "encrypted_index": "",
            }])
        );
    }

    #[test]
    fn round16_url_citations_use_each_openai_target_wire_shape() {
        let source = grounded_gemini_response();
        let expected =
            json!({"url":"https://time.gov/","title":"time.gov","start_index":0,"end_index":9});
        for target in ["openai:chat", "openai:responses"] {
            let converted = convert_response(
                "gemini:generate_content",
                target,
                &source,
                &FormatContext::default(),
            )
            .unwrap();
            let annotations = find_first_array(&converted, "annotations").unwrap();
            if target == "openai:chat" {
                assert_eq!(
                    annotations[0],
                    json!({"type":"url_citation","url_citation":expected})
                );
            } else {
                assert_eq!(
                    annotations[0],
                    json!({"type":"url_citation","url":"https://time.gov/","title":"time.gov","start_index":0,"end_index":9})
                );
            }
            let report = json!({"provider_api_format":"gemini:generate_content","client_api_format":target,"needs_conversion":true});
            let mut rewriter =
                crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(
                    Some(&report),
                )
                .unwrap();
            let mut bytes = rewriter
                .push_chunk(format!("data: {source}\n\n").as_bytes())
                .unwrap();
            bytes.extend(rewriter.finish().unwrap());
            let events = crate::formats::shared::sse_framing::parse_sse_events(&bytes).unwrap();
            let annotations = events
                .iter()
                .filter_map(|event| serde_json::from_str::<serde_json::Value>(&event.data).ok())
                .find_map(|event| find_first_array(&event, "annotations").cloned());
            if target == "openai:chat" {
                assert_eq!(
                    annotations.unwrap()[0],
                    json!({"type":"url_citation","url_citation":expected})
                );
            }
        }
    }

    #[test]
    fn round16_generated_claude_citation_has_required_fields_without_forging_seal() {
        let converted = convert_response(
            "gemini:generate_content",
            "claude:messages",
            &grounded_gemini_response(),
            &FormatContext::default(),
        )
        .unwrap();
        let citation = &find_first_array(&converted, "citations").unwrap()[0];
        assert_eq!(citation["type"], "web_search_result_location");
        assert_eq!(citation["encrypted_index"], "");
        assert!(citation
            .get("title")
            .is_some_and(|title| title.is_string() || title.is_null()));
        assert!(citation
            .get("cited_text")
            .is_some_and(serde_json::Value::is_string));
        assert!(convert_response_pure(
            "gemini:generate_content",
            "claude:messages",
            &grounded_gemini_response()
        )
        .is_err());
    }

    #[test]
    fn round16_native_chat_annotation_source_and_sync_aggregation_preserve_contract() {
        let annotation = json!({"type":"url_citation","url_citation":{"url":"https://example.com/","title":"source","start_index":0,"end_index":2}});
        let source = json!({"id":"cited","model":"model","choices":[{"index":0,"message":{"role":"assistant","content":"答案","annotations":[annotation]},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}});
        let converted = convert_response(
            "openai:chat",
            "openai:responses",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(
            converted["output"][0]["content"][0]["annotations"][0],
            json!({"type":"url_citation","url":"https://example.com/","title":"source","start_index":0,"end_index":2})
        );
        let stream = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({"id":"cited","model":"model","choices":[{"index":0,"delta":{"role":"assistant","content":"答案","annotations":[annotation]},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}})
        );
        let aggregated =
            crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
                stream.as_bytes(),
            )
            .unwrap();
        assert_eq!(
            aggregated["choices"][0]["message"]["annotations"],
            json!([annotation])
        );
    }

    #[test]
    fn round16_url_citation_text_whitespace_and_claude_strict_boundary() {
        let source = json!({"id":"cited","model":"model","choices":[{"index":0,"message":{"role":"assistant","content":" 原文 ","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/","title":" title ","start_index":0,"end_index":4}}]},"finish_reason":"stop"}]});
        let claude = convert_response(
            "openai:chat",
            "claude:messages",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        let citation = &claude["content"][0]["citations"][0];
        assert_eq!(citation["title"], " title ");
        assert_eq!(citation["cited_text"], " 原文 ");
        assert_eq!(citation["encrypted_index"], "");
        assert!(convert_response_pure("openai:chat", "claude:messages", &source).is_err());
        let responses = convert_response(
            "openai:chat",
            "openai:responses",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(
            responses["output"][0]["content"][0]["annotations"][0]["title"],
            " title "
        );
        let claude = convert_response(
            "openai:responses",
            "claude:messages",
            &responses,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(claude["content"][0]["citations"][0]["cited_text"], " 原文 ");
    }

    #[test]
    fn round16_responses_file_annotation_stays_native_and_is_not_forged_as_url() {
        let citation =
            json!({"type":"file_citation","file_id":"file-1","filename":"source.txt","index":0});
        let source = json!({"id":"cited","model":"model","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"答案","annotations":[citation]}]}]});
        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            assert!(
                convert_response(
                    "openai:responses",
                    target,
                    &source,
                    &FormatContext::default()
                )
                .is_err(),
                "{target} must reject a file citation it cannot represent"
            );
        }
        let native = convert_response(
            "openai:responses",
            "openai:responses",
            &source,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(
            native["output"][0]["content"][0]["annotations"][0],
            citation
        );
        let stream = format!(
            "data: {}\n\n",
            json!({"type":"response.completed","response":source})
        );
        let native =
            crate::formats::shared::sync_products::aggregate_openai_responses_stream_sync_response(
                stream.as_bytes(),
            )
            .unwrap();
        assert_eq!(
            native["output"][0]["content"][0]["annotations"][0],
            citation
        );
    }

    #[test]
    fn round16_openai_stream_annotation_sources_reach_other_openai_client() {
        for source in ["openai:chat", "openai:responses"] {
            let target = if source == "openai:chat" {
                "openai:responses"
            } else {
                "openai:chat"
            };
            let flat = json!({"type":"url_citation","url":"https://example.com/","title":"source","start_index":0,"end_index":2});
            let nested = json!({"type":"url_citation","url_citation":{"url":"https://example.com/","title":"source","start_index":0,"end_index":2}});
            let frames = if source == "openai:chat" {
                vec![
                    json!({"id":"cited","model":"model","choices":[{"index":0,"delta":{"role":"assistant","content":"答案"},"finish_reason":null}]}),
                    json!({"choices":[{"index":0,"delta":{"annotations":[nested]},"finish_reason":null}]}),
                    json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
                ]
            } else {
                vec![
                    json!({"type":"response.created","response":{"id":"cited","model":"model","status":"in_progress","output":[]}}),
                    json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"前"}),
                    json!({"type":"response.output_text.delta","output_index":0,"content_index":1,"delta":"答案"}),
                    json!({"type":"response.output_text.annotation.added","output_index":0,"content_index":1,"annotation_index":0,"annotation":flat}),
                    json!({"type":"response.output_item.done","output_index":0,"item":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"前","annotations":[]},{"type":"output_text","text":"答案","annotations":[flat]}]}}),
                    json!({"type":"response.completed","response":{"id":"cited","model":"model","status":"completed","output":[]}}),
                ]
            };
            let mut input = frames
                .iter()
                .map(|v| format!("data: {v}\n\n"))
                .collect::<String>();
            if source == "openai:chat" {
                input.push_str("data: [DONE]\n\n");
            }
            let report = json!({"provider_api_format":source,"client_api_format":target,"needs_conversion":true});
            let mut rewriter =
                crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(
                    Some(&report),
                )
                .unwrap();
            let mut bytes = rewriter.push_chunk(input.as_bytes()).unwrap();
            bytes.extend(rewriter.finish().unwrap());
            let events = crate::formats::shared::sse_framing::parse_sse_events(&bytes).unwrap();
            let found = events.iter().filter_map(|event| serde_json::from_str::<serde_json::Value>(&event.data).ok()).any(|event| {
                if target == "openai:chat" { event["choices"][0]["delta"]["annotations"][0] == json!({"type":"url_citation","url_citation":{"url":"https://example.com/","title":"source","start_index":1,"end_index":3}}) }
                else { event["type"] == "response.output_text.annotation.added" && event["annotation"] == flat }
            });
            assert!(
                found,
                "{source} citations absent from {target}: {}",
                String::from_utf8_lossy(&bytes)
            );
        }
    }

    #[test]
    fn round16_changed_responses_text_after_emitted_citation_is_rejected() {
        let report = json!({"provider_api_format":"openai:responses","client_api_format":"openai:chat","needs_conversion":true});
        let mut rewriter =
            crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
                &report,
            ))
            .unwrap();
        let initial = [
            json!({"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"abc"}),
            json!({"type":"response.output_text.annotation.added","output_index":0,"content_index":0,"annotation_index":0,"annotation":{"type":"url_citation","url":"https://example.com/","title":"source","start_index":0,"end_index":3}})
        ].iter().map(|value| format!("data: {value}\n\n")).collect::<String>();
        rewriter.push_chunk(initial.as_bytes()).unwrap();
        let changed = json!({"type":"response.output_text.done","output_index":0,"content_index":0,"text":"XYZ"});
        assert!(rewriter
            .push_chunk(format!("data: {changed}\n\n").as_bytes())
            .is_err());
    }

    /// The grounded span is reported in UTF-8 bytes but every target counts
    /// characters, so a multi-byte answer must not shift the citation.
    #[test]
    fn gemini_grounding_offsets_are_converted_from_bytes_to_characters() {
        let converted = convert_response_pure(
            "gemini:generate_content",
            "openai:chat",
            &grounded_gemini_response(),
        )
        .expect("convert");
        let annotation =
            &find_first_array(&converted.value, "annotations").expect("annotations")[0];

        // "今天是 2026 " is 15 bytes but 9 characters.
        assert_eq!(annotation["url_citation"]["end_index"], json!(9));
    }

    fn grounded_gemini_response() -> serde_json::Value {
        json!({
            "responseId": "resp_grounded",
            "modelVersion": "gemini-3.8-flash",
            "candidates": [{
                "index": 0,
                "finishReason": "STOP",
                "groundingMetadata": {
                    "webSearchQueries": ["current UTC date"],
                    "groundingChunks": [{
                        "web": {"uri": "https://time.gov/", "title": "time.gov"}
                    }],
                    "groundingSupports": [{
                        "segment": {"startIndex": 0, "endIndex": 15},
                        "groundingChunkIndices": [0]
                    }]
                },
                "content": {"parts": [{"text": "今天是 2026 年"}]}
            }]
        })
    }

    fn find_first_array<'a>(
        value: &'a serde_json::Value,
        key: &str,
    ) -> Option<&'a serde_json::Value> {
        match value {
            serde_json::Value::Object(object) => {
                if let Some(found) = object.get(key).filter(|found| found.is_array()) {
                    return Some(found);
                }
                object
                    .values()
                    .find_map(|value| find_first_array(value, key))
            }
            serde_json::Value::Array(items) => {
                items.iter().find_map(|item| find_first_array(item, key))
            }
            _ => None,
        }
    }

    #[test]
    fn runtime_responses_to_gemini_rejects_mixed_tools_for_gemini_two() {
        let body = json!({
            "model": "gpt-5",
            "input": "Search, then save the result.",
            "tools": [
                {"type": "web_search_preview"},
                {
                    "type": "function",
                    "name": "save_result",
                    "parameters": {"type": "object"}
                }
            ]
        });
        let context = FormatContext::default().with_mapped_model("gemini-2.5-pro");

        let error = convert_request(
            "openai:responses",
            "gemini:generate_content",
            &body,
            &context,
        )
        .expect_err("Gemini 2.5 mixed tools should fail before reaching the provider");

        assert!(matches!(
            error,
            FormatError::InvalidTargetField { ref field, ref reason, .. }
                if field == "tools" && reason.contains("Gemini 3")
        ));
    }

    #[test]
    fn pure_openai_chat_to_responses_preserves_explicit_tool_strict() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object"},
                    "strict": true
                }
            }]
        });

        let converted = convert_request_pure("openai:chat", "openai:responses", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(converted["tools"][0]["strict"], true);
    }

    #[test]
    fn pure_openai_responses_to_chat_preserves_explicit_tool_strict() {
        let body = json!({
            "model": "gpt-source",
            "input": [{"role": "user", "content": "hello"}],
            "tools": [{
                "type": "function",
                "name": "lookup",
                "parameters": {"type": "object"},
                "strict": false
            }]
        });

        let converted = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(converted["tools"][0]["function"]["strict"], false);
    }

    #[test]
    fn responses_namespace_tool_is_audited_consistently_for_pure_and_runtime_chat_conversion() {
        let body = json!({
            "model": "gpt-source",
            "input": [{"role": "user", "content": "validate the finding"}],
            "tools": [{
                "type": "namespace",
                "name": "mcp__vulnerability_report",
                "description": "Reporting tools",
                "tools": [{
                    "type": "function",
                    "name": "vulnerability_report",
                    "description": "Create the confirmed vulnerability report",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "report_path": {"type": "string"},
                            "markdown": {"type": "string"}
                        },
                        "required": ["report_path", "markdown"],
                        "additionalProperties": false
                    },
                    "strict": true
                }]
            }],
            "tool_choice": "auto"
        });

        let pure = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect("representable namespace should pass pure validation")
            .value;
        let runtime = convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default(),
        )
        .expect("representable namespace should pass runtime validation");

        assert_eq!(pure, runtime);
        assert_eq!(pure["tools"].as_array().map(Vec::len), Some(1));
        assert_eq!(pure["tools"][0]["function"]["name"], "vulnerability_report");
        assert_eq!(
            pure["tools"][0]["function"]["description"],
            "Create the confirmed vulnerability report"
        );
        assert_eq!(
            pure["tools"][0]["function"]["parameters"],
            body["tools"][0]["tools"][0]["parameters"]
        );
        assert_eq!(pure["tools"][0]["function"]["strict"], true);
        assert_eq!(pure["tool_choice"], "auto");
    }

    #[test]
    fn responses_namespace_allowed_tools_and_nullable_schema_match_for_pure_and_runtime() {
        let long_name = format!("write_report_{}", "x".repeat(80));
        let body = json!({
            "model": "gpt-source",
            "input": "validate the finding",
            "tools": [{
                "type": "namespace",
                "name": "mcp__reports",
                "description": "Reporting tools",
                "tools": [{
                    "type": "function",
                    "name": long_name,
                    "description": null,
                    "parameters": null,
                    "strict": null
                }]
            }],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": long_name}]
            }
        });

        let pure = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect("allowed namespace tool choice should pass pure validation")
            .value;
        let runtime = convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default(),
        )
        .expect("allowed namespace tool choice should pass runtime validation");

        assert_eq!(pure, runtime);
        let definition = &pure["tools"][0]["function"];
        let definition_alias = definition["name"].as_str().expect("definition alias");
        let choice_alias = pure["tool_choice"]["allowed_tools"]["tools"][0]["function"]["name"]
            .as_str()
            .expect("choice alias");
        assert_eq!(choice_alias, definition_alias);
        assert!(definition_alias.len() <= 64);
        assert!(definition.get("description").is_none());
        assert!(definition.get("parameters").is_none());
        assert!(definition["strict"].is_null());
    }

    #[test]
    fn responses_namespace_allowed_tools_fails_closed_when_child_name_is_ambiguous() {
        let body = json!({
            "model": "gpt-source",
            "input": "validate the finding",
            "tools": [
                {
                    "type": "namespace",
                    "name": "first",
                    "description": "First tools",
                    "tools": [{
                        "type": "function",
                        "name": "write_report",
                        "parameters": {"type": "object"}
                    }]
                },
                {
                    "type": "namespace",
                    "name": "second",
                    "description": "Second tools",
                    "tools": [{
                        "type": "function",
                        "name": "write_report",
                        "parameters": {"type": "object"}
                    }]
                }
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "write_report"}]
            }
        });

        assert!(convert_request_pure("openai:responses", "openai:chat", &body).is_err());
        assert!(convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default(),
        )
        .is_err());
    }

    #[test]
    fn runtime_chat_response_restores_namespaced_tool_identity_from_request_context() {
        let original_request = json!({
            "model": "qwen",
            "input": "write the report",
            "tools": [
                {
                    "type": "function",
                    "name": "vulnerability_report",
                    "parameters": {"type": "object"}
                },
                {
                    "type": "namespace",
                    "name": "mcp__vulnerability_report",
                    "description": "Reporting tools",
                    "tools": [{
                        "type": "function",
                        "name": "vulnerability_report",
                        "parameters": {
                            "type": "object",
                            "properties": {"report_path": {"type": "string"}},
                            "required": ["report_path"]
                        },
                        "strict": true
                    }]
                }
            ]
        });
        let chat_request = convert_request(
            "openai:responses",
            "openai:chat",
            &original_request,
            &FormatContext::default(),
        )
        .expect("namespace request should convert to Chat");
        let alias = chat_request["tools"][1]["function"]["name"]
            .as_str()
            .expect("namespace child should have a Chat alias");
        assert_ne!(alias, "vulnerability_report");

        let provider_response = json!({
            "id": "chatcmpl_namespace_sync",
            "object": "chat.completion",
            "model": "qwen",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_report",
                        "type": "function",
                        "function": {
                            "name": alias,
                            "arguments": "{\"report_path\":\"reports/sql-001.md\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });
        let context = FormatContext::default().with_report_context(json!({
            "provider_api_format": "openai:chat",
            "client_api_format": "openai:responses",
            "original_request_body": original_request
        }));

        let response = convert_response(
            "openai:chat",
            "openai:responses",
            &provider_response,
            &context,
        )
        .expect("Chat response should convert back to Responses");
        let call = &response["output"][0];
        assert_eq!(response["object"], "response");
        assert_eq!(call["type"], "function_call");
        assert_eq!(call["name"], "vulnerability_report");
        assert_eq!(call["namespace"], "mcp__vulnerability_report");
        assert_eq!(call["call_id"], "call_report");
    }

    #[test]
    fn responses_namespace_history_uses_the_same_chat_alias_as_the_definition() {
        let body = json!({
            "model": "gpt-source",
            "input": [
                {
                    "type": "function_call",
                    "id": "fc_report",
                    "call_id": "call_report",
                    "namespace": "mcp__reports",
                    "name": "write_report",
                    "arguments": "{\"report_path\":\"reports/finding.md\"}",
                    "status": "completed"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_report",
                    "output": "created"
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "write_report",
                    "description": "An ordinary function",
                    "parameters": {"type": "object"}
                },
                {
                    "type": "namespace",
                    "name": "mcp__reports",
                    "description": "Reporting tools",
                    "tools": [{
                        "type": "function",
                        "name": "write_report",
                        "description": "Create a report file",
                        "parameters": {
                            "type": "object",
                            "properties": {"report_path": {"type": "string"}},
                            "required": ["report_path"]
                        }
                    }]
                }
            ],
            "tool_choice": "auto"
        });

        let pure = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect("namespace history should pass pure validation")
            .value;
        let runtime = convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default(),
        )
        .expect("namespace history should pass runtime validation");

        assert_eq!(pure, runtime);
        let alias = pure["tools"][1]["function"]["name"]
            .as_str()
            .expect("namespace alias");
        assert_ne!(alias, "write_report");
        assert_eq!(
            pure["messages"][0]["tool_calls"][0]["function"]["name"],
            alias
        );
        assert_eq!(pure["messages"][0]["tool_calls"][0]["id"], "call_report");
        assert!(pure["messages"][0]["tool_calls"][0].get("status").is_none());
        assert_eq!(pure["messages"][1]["tool_call_id"], "call_report");
    }

    #[test]
    fn namespace_custom_tool_round_trips_chat_function_calls() {
        use serde_json::Value;
        let raw_input = "  { \"x\": \"a\\nb\" }\n";
        let request = json!({
            "model":"test", "tools":[
                {"type":"function","name":"patch","parameters":{"type":"object"}},
                {"type":"namespace","name":"editing","description":"Editing tools",
                 "tools":[{"type":"custom","name":"patch","format":{"type":"text"}}]}
            ],
            "tool_choice":{"type":"custom","namespace":"editing","name":"patch"},
            "input":[
                {"type":"custom_tool_call","namespace":"editing","name":"patch","call_id":"call_1","input":raw_input},
                {"type":"custom_tool_call_output","call_id":"call_1","output":"done"}
            ]
        });
        let context =
            FormatContext::default().with_report_context(json!({"original_request_body":request}));
        let chat = convert_request("openai:responses", "openai:chat", &request, &context).unwrap();
        let strict_chat = convert_request(
            "openai:responses",
            "openai:chat",
            &request,
            &context.clone().with_strict_format_conversion(true),
        )
        .unwrap();
        assert_eq!(strict_chat, chat);
        let mut allowed = request.clone();
        allowed["tool_choice"] = json!({"type":"allowed_tools","mode":"required","tools":[{"type":"custom","namespace":"editing","name":"patch"}]});
        let allowed_chat =
            convert_request("openai:responses", "openai:chat", &allowed, &context).unwrap();
        assert_eq!(
            allowed_chat["tool_choice"]["allowed_tools"]["tools"][0],
            json!({"type":"function","function":{"name":"editing__patch"}})
        );
        let function = &chat["tools"][1]["function"];
        let name = &function["name"];
        assert_eq!(name, "editing__patch");
        assert_eq!(
            function["parameters"]["properties"]["input"]["type"],
            "string"
        );
        assert_eq!(
            chat["tool_choice"],
            json!({"type":"function","function":{"name":name}})
        );
        let call = &chat["messages"][0]["tool_calls"][0];
        assert_eq!(call["function"]["name"], *name);
        let arguments = call["function"]["arguments"].as_str().unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(arguments).unwrap(),
            json!({"input":raw_input})
        );
        assert_eq!(chat["messages"][1]["tool_call_id"], "call_1");
        let mut completion = json!({"model":"test","id":"chatcmpl-1","choices":[{"index":0,
            "finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[call]}}]});
        let response =
            convert_response("openai:chat", "openai:responses", &completion, &context).unwrap();
        let item = &response["output"][0];
        assert_eq!(item["type"], "custom_tool_call");
        assert_eq!(item["namespace"], "editing");
        assert_eq!(item["name"], "patch");
        assert_eq!(item["call_id"], "call_1");
        assert_eq!(item["input"], raw_input);
        assert!(item.get("arguments").is_none());
        let lite_context = FormatContext::default().with_report_context(json!({
            "original_request_body":{"input":[{"type":"additional_tools","role":"developer","tools":request["tools"]}]}
        }));
        let lite = convert_response(
            "openai:chat",
            "openai:responses",
            &completion,
            &lite_context,
        )
        .unwrap();
        assert_eq!(lite["output"][0], *item);
        completion["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] =
            Value::String("{}".to_string());
        let fallback =
            convert_response("openai:chat", "openai:responses", &completion, &context).unwrap();
        assert_eq!(fallback["output"][0]["input"], "{}");
        let extra = r#"{"input":"patch text","extra":true}"#;
        completion["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] =
            json!(extra);
        let preferred =
            convert_response("openai:chat", "openai:responses", &completion, &context).unwrap();
        assert_eq!(preferred["output"][0]["input"], "patch text");
        completion["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = json!("patch");
        let ordinary =
            convert_response("openai:chat", "openai:responses", &completion, &context).unwrap();
        assert_eq!(ordinary["output"][0]["type"], "function_call");
        assert_eq!(ordinary["output"][0]["arguments"], extra);
    }

    #[test]
    fn namespace_custom_tool_grammar_requires_permissive_conversion() {
        let request = json!({"model":"test","input":"hi","tools":[{
            "type":"namespace","name":"editing","description":"Editing tools",
            "tools":[{"type":"custom","name":"patch","format":{"type":"grammar","syntax":"lark","definition":"start: WORD"}}]
        }]});
        let ctx = FormatContext::default();
        let chat = convert_request("openai:responses", "openai:chat", &request, &ctx).unwrap();
        assert!(chat["tools"][0]["function"]["description"]
            .as_str()
            .unwrap()
            .contains("start: WORD"));
        assert!(
            matches!(convert_request("openai:responses","openai:chat",&request,&ctx.with_strict_format_conversion(true)), Err(FormatError::LossyConversionBlocked{field,..}) if field == "tools[0]")
        );
    }

    #[test]
    fn responses_namespace_history_rejects_non_completed_status_for_chat() {
        let body = json!({
            "model": "gpt-source",
            "input": [{
                "type": "function_call",
                "id": "fc_report",
                "call_id": "call_report",
                "namespace": "mcp__reports",
                "name": "write_report",
                "arguments": "{}",
                "status": "in_progress"
            }],
            "tools": [{
                "type": "namespace",
                "name": "mcp__reports",
                "description": "Reporting tools",
                "tools": [{
                    "type": "function",
                    "name": "write_report",
                    "parameters": {"type": "object"}
                }]
            }]
        });

        assert!(convert_request_pure("openai:responses", "openai:chat", &body).is_err());
        assert!(convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default(),
        )
        .is_err());
    }

    #[test]
    fn responses_namespace_history_rejects_unknown_sidecars_for_pure_and_runtime() {
        let body = json!({
            "model": "gpt-source",
            "input": [{
                "type": "function_call",
                "id": "fc_report",
                "call_id": "call_report",
                "namespace": "mcp__reports",
                "name": "write_report",
                "arguments": "{}",
                "status": "completed",
                "future_call_semantics": {"owner": "future-semantic-owner"}
            }],
            "tools": [{
                "type": "namespace",
                "name": "mcp__reports",
                "description": "Reporting tools",
                "tools": [{
                    "type": "function",
                    "name": "write_report",
                    "parameters": {"type": "object"}
                }]
            }]
        });

        assert!(convert_request_pure("openai:responses", "openai:chat", &body).is_err());
        assert!(convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default(),
        )
        .is_err());
    }

    #[test]
    fn responses_namespace_same_format_preserves_the_raw_contract() {
        let body = json!({
            "model": "gpt-source",
            "input": "look up the customer",
            "tools": [{
                "type": "namespace",
                "name": "crm",
                "description": "CRM tools",
                "tools": [{
                    "type": "function",
                    "name": "get_customer",
                    "description": "Fetch a customer",
                    "defer_loading": true,
                    "parameters": {"type": "object"},
                    "output_schema": {"type": "object"}
                }]
            }]
        });

        let converted = convert_request_pure("openai:responses", "openai:responses", &body)
            .expect("same-format namespace request should remain transparent")
            .value;

        assert_eq!(converted["tools"], body["tools"]);
        assert_eq!(converted["tools"].as_array().map(Vec::len), Some(1));
    }

    #[test]
    fn responses_namespace_tool_validation_fails_closed_for_unrepresentable_children() {
        let cases = [
            json!({
                "type": "namespace",
                "name": "mcp__reports",
                "description": "Reporting tools",
                "tools": [{
                    "type": "custom",
                    "name": "write_report",
                    "description": "custom child", "format": {"type":"unknown"}
                }]
            }),
            json!({
                "type": "namespace",
                "name": "mcp__reports",
                "description": "Reporting tools",
                "tools": [{
                    "type": "function",
                    "name": "write_report",
                    "parameters": {"type": "object", "properties": {}},
                    "future_child_field": {"cannot": "preserve"}
                }]
            }),
            json!({
                "type": "namespace",
                "name": "mcp__reports",
                "description": "Reporting tools",
                "future_namespace_field": true,
                "tools": [{
                    "type": "function",
                    "name": "write_report",
                    "parameters": {"type": "object", "properties": {}}
                }]
            }),
            json!({
                "type": "namespace",
                "name": "mcp__reports",
                "description": "Reporting tools",
                "tools": [{
                    "type": "function",
                    "name": "write_report",
                    "parameters": "not-a-schema-object"
                }]
            }),
        ];

        for namespace_tool in cases {
            let body = json!({
                "model": "gpt-source",
                "input": "hello",
                "tools": [namespace_tool]
            });

            let pure_error = convert_request_pure("openai:responses", "openai:chat", &body)
                .expect_err("pure conversion must reject an unrepresentable namespace");
            let runtime_error = convert_request(
                "openai:responses",
                "openai:chat",
                &body,
                &FormatContext::default(),
            )
            .expect_err("runtime conversion must reject an unrepresentable namespace");

            for error in [pure_error, runtime_error] {
                assert!(matches!(
                    error,
                    FormatError::LossyConversionBlocked { ref field, .. }
                        if field == "tools[0]"
                ));
            }
        }
    }

    #[test]
    fn pure_openai_chat_to_responses_maps_tool_call_ids_to_call_ids() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_lookup_1",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": "{\"q\":\"rust\"}"
                    }
                }]
            }, {
                "role": "tool",
                "tool_call_id": "call_lookup_1",
                "content": "{\"ok\":true}"
            }]
        });

        let converted = convert_request_pure("openai:chat", "openai:responses", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(converted["input"][0]["type"], "function_call");
        assert!(converted["input"][0].get("id").is_none());
        assert_eq!(converted["input"][0]["call_id"], "call_lookup_1");
        assert_eq!(converted["input"][1]["type"], "function_call_output");
        assert_eq!(converted["input"][1]["call_id"], "call_lookup_1");
    }

    #[test]
    fn pure_openai_responses_to_chat_maps_call_ids_to_tool_call_ids() {
        let body = json!({
            "model": "gpt-source",
            "input": [{
                "type": "function_call",
                "call_id": "call_lookup_1",
                "name": "lookup",
                "arguments": "{\"q\":\"rust\"}"
            }, {
                "type": "function_call_output",
                "call_id": "call_lookup_1",
                "output": "{\"ok\":true}"
            }]
        });

        let converted = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(
            converted["messages"][0]["tool_calls"][0]["id"],
            "call_lookup_1"
        );
        assert_eq!(converted["messages"][1]["tool_call_id"], "call_lookup_1");
    }

    #[test]
    fn pure_gemini_to_openai_chat_maps_function_response_id_to_tool_call_id() {
        let body = json!({
            "contents": [{
                "role": "model",
                "parts": [{
                    "functionCall": {
                        "id": "call_lookup_1",
                        "name": "lookup",
                        "args": {"q": "rust"}
                    }
                }]
            }, {
                "role": "user",
                "parts": [{
                    "functionResponse": {
                        "id": "call_lookup_1",
                        "name": "lookup",
                        "response": {"result": {"ok": true}}
                    }
                }]
            }]
        });

        let converted = convert_request_pure("gemini:generate_content", "openai:chat", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(
            converted["messages"][0]["tool_calls"][0]["id"],
            "call_lookup_1"
        );
        assert_eq!(converted["messages"][1]["tool_call_id"], "call_lookup_1");
    }

    #[test]
    fn pure_gemini_idless_parallel_tool_history_stays_paired_for_standard_targets() {
        let body = json!({
            "model": "gemini-source",
            "contents": [{
                "role": "model",
                "parts": [
                    {"functionCall": {"name": "lookup", "args": {"q": "first"}}},
                    {"functionCall": {"name": "lookup", "args": {"q": "second"}}}
                ]
            }, {
                "role": "user",
                "parts": [
                    {"functionResponse": {"name": "lookup", "response": {"result": "one"}}},
                    {"functionResponse": {"name": "lookup", "response": {"result": "two"}}}
                ]
            }]
        });

        let chat = convert_request_pure("gemini:generate_content", "openai:chat", &body)
            .expect("Gemini history should convert to Chat")
            .value;
        let chat_call_ids = chat["messages"][0]["tool_calls"]
            .as_array()
            .expect("Chat tool calls")
            .iter()
            .map(|call| call["id"].as_str().expect("Chat call ID"))
            .collect::<Vec<_>>();
        let chat_result_ids = chat["messages"]
            .as_array()
            .expect("Chat messages")
            .iter()
            .filter(|message| message["role"] == "tool")
            .map(|message| {
                message["tool_call_id"]
                    .as_str()
                    .expect("Chat result call ID")
            })
            .collect::<Vec<_>>();
        assert_eq!(chat_result_ids, chat_call_ids);

        let responses = convert_request_pure("gemini:generate_content", "openai:responses", &body)
            .expect("Gemini history should convert to Responses")
            .value;
        let response_items = responses["input"].as_array().expect("Responses input");
        let response_call_ids = response_items
            .iter()
            .filter(|item| item["type"] == "function_call")
            .map(|item| item["call_id"].as_str().expect("Responses call ID"))
            .collect::<Vec<_>>();
        let response_result_ids = response_items
            .iter()
            .filter(|item| item["type"] == "function_call_output")
            .map(|item| item["call_id"].as_str().expect("Responses result call ID"))
            .collect::<Vec<_>>();
        assert_eq!(response_result_ids, response_call_ids);

        let claude = convert_request_pure("gemini:generate_content", "claude:messages", &body)
            .expect("Gemini history should convert to Claude Messages")
            .value;
        let claude_messages = claude["messages"].as_array().expect("Claude messages");
        let claude_call_ids = claude_messages
            .iter()
            .flat_map(|message| message["content"].as_array().into_iter().flatten())
            .filter(|block| block["type"] == "tool_use")
            .map(|block| block["id"].as_str().expect("Claude tool use ID"))
            .collect::<Vec<_>>();
        let claude_result_ids = claude_messages
            .iter()
            .flat_map(|message| message["content"].as_array().into_iter().flatten())
            .filter(|block| block["type"] == "tool_result")
            .map(|block| {
                block["tool_use_id"]
                    .as_str()
                    .expect("Claude tool result ID")
            })
            .collect::<Vec<_>>();
        assert_eq!(claude_result_ids, claude_call_ids);
    }

    #[test]
    fn pure_claude_to_openai_chat_maps_disable_parallel_tool_use() {
        let body = json!({
            "model": "claude-sonnet",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 64,
            "tool_choice": {
                "type": "auto",
                "disable_parallel_tool_use": true
            }
        });

        let converted = convert_request_pure("claude:messages", "openai:chat", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(converted["parallel_tool_calls"], false);
    }

    #[test]
    fn pure_claude_to_openai_chat_preserves_max_output_effort() {
        let body = json!({
            "model": "claude-sonnet",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 64,
            "output_config": {
                "effort": "max"
            }
        });

        let converted = convert_request_pure("claude:messages", "openai:chat", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(converted["reasoning_effort"], "max");
    }

    #[test]
    fn pure_openai_chat_to_claude_maps_parallel_tool_calls() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{"role": "user", "content": "hello"}],
            "parallel_tool_calls": false
        });

        let converted = convert_request_pure("openai:chat", "claude:messages", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(converted["tool_choice"]["type"], "auto");
        assert_eq!(converted["tool_choice"]["disable_parallel_tool_use"], true);
    }

    #[test]
    fn pure_claude_to_openai_responses_blocks_message_thinking_loss() {
        let body = json!({
            "model": "claude-sonnet",
            "messages": [{
                "role": "assistant",
                "content": [{
                    "type": "thinking",
                    "thinking": "plan",
                    "signature": "sig_123"
                }]
            }],
            "max_tokens": 64
        });

        let error = convert_request_pure("claude:messages", "openai:responses", &body)
            .expect_err("Claude thinking blocks should fail closed for Responses");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "messages[].content[].type"
        ));
    }

    #[test]
    fn pure_claude_to_openai_chat_blocks_structured_tool_result_loss() {
        let body = json!({
            "model": "claude-sonnet",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "toolu_123",
                    "content": [{
                        "type": "text",
                        "text": "first"
                    }, {
                        "type": "text",
                        "text": "second"
                    }]
                }]
            }],
            "max_tokens": 64
        });

        let error = convert_request_pure("claude:messages", "openai:chat", &body)
            .expect_err("Claude tool_result block arrays should fail closed for Chat");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "messages[].content[].tool_result.content"
        ));
    }

    #[test]
    fn pure_claude_to_gemini_blocks_redacted_thinking_loss() {
        let body = json!({
            "model": "claude-sonnet",
            "messages": [{
                "role": "assistant",
                "content": [{
                    "type": "redacted_thinking",
                    "data": "enc_123"
                }]
            }],
            "max_tokens": 64
        });

        let error = convert_request_pure("claude:messages", "gemini:generate_content", &body)
            .expect_err("Claude redacted thinking should fail closed for Gemini");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "messages[].content[].type"
        ));
    }

    #[test]
    fn pure_gemini_to_openai_chat_maps_allowed_function_names_to_named_tool_choice() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "toolConfig": {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": ["lookup"]
                }
            }
        });

        let converted = convert_request_pure("gemini:generate_content", "openai:chat", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(converted["tool_choice"]["type"], "function");
        assert_eq!(converted["tool_choice"]["function"]["name"], "lookup");
    }

    #[test]
    fn pure_gemini_to_openai_chat_maps_thinking_level_to_reasoning_effort() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "generationConfig": {
                "thinkingConfig": {
                    "includeThoughts": true,
                    "thinkingLevel": "high"
                }
            }
        });

        let converted = convert_request_pure("gemini:generate_content", "openai:chat", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(converted["reasoning_effort"], "high");
    }

    #[test]
    fn pure_openai_chat_to_gemini_maps_named_tool_choice_to_allowed_function_names() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{"role": "user", "content": "hello"}],
            "tool_choice": {
                "type": "function",
                "function": {"name": "lookup"}
            }
        });

        let converted = convert_request_pure("openai:chat", "gemini:generate_content", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(
            converted["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
            "lookup"
        );
    }

    #[test]
    fn pure_openai_chat_to_gemini_preserves_json_tool_output_as_string() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"}
                }]
            }, {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "{\"key\":\"value\",\"items\":[1,2,3]}"
            }]
        });

        let converted = convert_request_pure("openai:chat", "gemini:generate_content", &body)
            .expect("pure conversion should succeed")
            .value;

        assert_eq!(
            converted["contents"][1]["parts"][0]["functionResponse"]["response"]["result"],
            "{\"key\":\"value\",\"items\":[1,2,3]}"
        );
    }

    #[test]
    fn pure_openai_responses_to_gemini_aligns_parallel_tool_outputs() {
        let body = json!({
            "model": "gpt-source",
            "input": [{
                "type": "function_call",
                "call_id": "call_1",
                "name": "read_file",
                "arguments": "{\"path\":\"one\"}"
            }, {
                "type": "function_call",
                "call_id": "call_2",
                "name": "read_file",
                "arguments": "{\"path\":\"two\"}"
            }, {
                "type": "function_call_output",
                "call_id": "call_2",
                "output": "two"
            }, {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "one"
            }]
        });

        let converted = convert_request_pure("openai:responses", "gemini:generate_content", &body)
            .expect("pure conversion should succeed")
            .value;
        let parts = converted["contents"][1]["parts"]
            .as_array()
            .expect("tool response parts");
        let calls = converted["contents"][0]["parts"]
            .as_array()
            .expect("parallel function call parts");

        assert_eq!(
            calls[0]["thoughtSignature"],
            "skip_thought_signature_validator"
        );
        assert!(calls[1].get("thoughtSignature").is_none());
        assert_eq!(parts[0]["functionResponse"]["id"], "call_1");
        assert_eq!(parts[0]["functionResponse"]["response"]["result"], "one");
        assert_eq!(parts[1]["functionResponse"]["id"], "call_2");
        assert_eq!(parts[1]["functionResponse"]["response"]["result"], "two");
    }

    #[test]
    fn pure_claude_to_gemini_aligns_parallel_tool_results_before_text() {
        let body = json!({
            "model": "claude-source",
            "max_tokens": 64,
            "messages": [{
                "role": "assistant",
                "content": [{
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "read_file",
                    "input": {"path": "one"}
                }, {
                    "type": "tool_use",
                    "id": "call_2",
                    "name": "read_file",
                    "input": {"path": "two"}
                }]
            }, {
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "Results follow."
                }, {
                    "type": "tool_result",
                    "tool_use_id": "call_2",
                    "content": "two"
                }, {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": "one"
                }, {
                    "type": "text",
                    "text": "Continue."
                }]
            }]
        });

        let converted = convert_request_pure("claude:messages", "gemini:generate_content", &body)
            .expect("pure conversion should succeed")
            .value;
        let parts = converted["contents"][1]["parts"]
            .as_array()
            .expect("tool response parts");

        assert_eq!(parts[0]["functionResponse"]["id"], "call_1");
        assert_eq!(parts[1]["functionResponse"]["id"], "call_2");
        assert_eq!(parts[2]["text"], "Results follow.");
        assert_eq!(parts[3]["text"], "Continue.");
    }

    #[test]
    fn pure_openai_responses_to_gemini_signs_synthetic_tool_history() {
        let body = json!({
            "model": "gemini-3-flash-preview",
            "input": [{
                "type": "function_call",
                "call_id": "call_weather",
                "name": "get_weather",
                "arguments": "{\"city\":\"Shanghai\"}"
            }, {
                "type": "function_call_output",
                "call_id": "call_weather",
                "output": "sunny"
            }]
        });

        let converted = convert_request_pure("openai:responses", "gemini:generate_content", &body)
            .expect("synthetic Responses tool history should be compatible with Gemini")
            .value;

        assert_eq!(
            converted["contents"][0]["parts"][0]["thoughtSignature"],
            "skip_thought_signature_validator"
        );
    }

    #[test]
    fn gemini_tool_signature_roundtrips_through_openai_responses_history() {
        let signature = "opaque-gemini-tool-signature";
        let gemini_response = json!({
            "responseId": "resp_gemini_tool",
            "modelVersion": "gemini-3-flash-preview",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{
                        "functionCall": {
                            "id": "call_weather",
                            "name": "get_weather",
                            "args": {"city": "Shanghai"}
                        },
                        "thoughtSignature": signature
                    }]
                },
                "finishReason": "STOP"
            }]
        });

        let responses = convert_response_pure(
            "gemini:generate_content",
            "openai:responses",
            &gemini_response,
        )
        .expect("Gemini tool response should convert to Responses")
        .value;
        let mut input = responses["output"]
            .as_array()
            .expect("Responses output items")
            .clone();
        input.push(json!({
            "type": "function_call_output",
            "call_id": "call_weather",
            "output": "sunny"
        }));

        let converted = convert_request_pure(
            "openai:responses",
            "gemini:generate_content",
            &json!({
                "model": "gemini-3-flash-preview",
                "input": input
            }),
        )
        .expect("Responses tool history should convert back to Gemini")
        .value;

        assert_eq!(
            converted["contents"][0]["parts"][0]["thoughtSignature"],
            signature
        );
    }

    #[test]
    fn post_call_gemini_signature_carrier_replays_to_previous_function_call() {
        let signature = "opaque-late-tool-signature";
        let carrier =
            crate::formats::openai::responses::encode_gemini_tool_signature_carrier_with_direction(
                signature,
                crate::formats::openai::responses::GeminiToolSignatureCarrierDirection::Previous,
            )
            .expect("signature carrier");
        let body = json!({
            "model": "gemini-3-flash-preview",
            "input": [{
                "type": "function_call",
                "call_id": "call_weather",
                "name": "get_weather",
                "arguments": "{\"city\":\"Shanghai\"}"
            }, {
                "type": "reasoning",
                "id": "rs_aether_late_signature",
                "status": "completed",
                "encrypted_content": carrier,
                "summary": []
            }, {
                "type": "function_call_output",
                "call_id": "call_weather",
                "output": "sunny"
            }]
        });

        let converted = convert_request_pure("openai:responses", "gemini:generate_content", &body)
            .expect("post-call signature carrier should replay")
            .value;

        assert_eq!(
            converted["contents"][0]["parts"][0]["thoughtSignature"],
            signature
        );
    }

    #[test]
    fn pure_gemini_to_openai_responses_blocks_thought_part_loss() {
        let body = json!({
            "contents": [{
                "role": "model",
                "parts": [{
                    "text": "plan",
                    "thought": true,
                    "thoughtSignature": "sig_123"
                }]
            }]
        });

        let error = convert_request_pure("gemini:generate_content", "openai:responses", &body)
            .expect_err("Gemini thought parts should fail closed for Responses");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "contents[].parts[].thoughtSignature"
        ));
    }

    #[test]
    fn pure_gemini_to_openai_chat_blocks_safety_settings_loss() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "safetySettings": [{
                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                "threshold": "BLOCK_NONE"
            }]
        });

        let error = convert_request_pure("gemini:generate_content", "openai:chat", &body)
            .expect_err("Gemini safetySettings should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "safetySettings"
        ));
    }

    #[test]
    fn pure_gemini_to_openai_chat_blocks_response_modalities_loss() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "generationConfig": {
                "responseModalities": ["TEXT", "IMAGE"]
            }
        });

        let error = convert_request_pure("gemini:generate_content", "openai:chat", &body)
            .expect_err("Gemini responseModalities should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "generationConfig.responseModalities"
        ));
    }

    #[test]
    fn pure_gemini_to_openai_chat_blocks_multiple_allowed_function_names() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "toolConfig": {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": ["lookup", "search"]
                }
            }
        });

        let error = convert_request_pure("gemini:generate_content", "openai:chat", &body)
            .expect_err("multiple Gemini allowed function names should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "toolConfig.functionCallingConfig.allowedFunctionNames"
        ));
    }

    #[test]
    fn pure_gemini_to_openai_chat_rejects_invalid_tool_mode_enum() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "toolConfig": {
                "functionCallingConfig": {
                    "mode": "SOMETIME"
                }
            }
        });

        let error = convert_request_pure("gemini:generate_content", "openai:chat", &body)
            .expect_err("invalid Gemini tool mode should fail closed");

        assert!(matches!(
            error,
            super::FormatError::InvalidEnumValue { ref field, ref value, .. }
                if field == "toolConfig.functionCallingConfig.mode" && value == "SOMETIME"
        ));
    }

    #[test]
    fn pure_gemini_to_claude_blocks_code_execution_tool_loss() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "tools": [{
                "codeExecution": {}
            }]
        });

        let error = convert_request_pure("gemini:generate_content", "claude:messages", &body)
            .expect_err("Gemini codeExecution should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "tools[].codeExecution"
        ));
    }

    #[test]
    fn pure_claude_to_openai_chat_blocks_cache_control_loss() {
        let body = json!({
            "model": "claude-sonnet",
            "system": [{
                "type": "text",
                "text": "Cache this.",
                "cache_control": {"type": "ephemeral"}
            }],
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 64
        });

        let error = convert_request_pure("claude:messages", "openai:chat", &body)
            .expect_err("Claude cache_control should fail closed cross-format");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "cache_control"
        ));
    }

    #[test]
    fn pure_claude_to_openai_chat_allows_tool_schema_property_named_cache_control() {
        let body = json!({
            "model": "claude-sonnet",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 64,
            "tools": [{
                "name": "configure_cache",
                "description": "Configure application cache behavior",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "cache_control": {
                            "type": "string",
                            "description": "Application-level cache policy"
                        }
                    }
                }
            }]
        });

        let converted = convert_request_pure("claude:messages", "openai:chat", &body)
            .expect("tool schema property names should not be treated as Claude cache_control")
            .value;

        assert_eq!(
            converted["tools"][0]["function"]["parameters"]["properties"]["cache_control"]["type"],
            "string"
        );
    }

    #[test]
    fn pure_openai_chat_to_responses_blocks_lossy_chat_only_fields() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{"role": "user", "content": "hello"}],
            "n": 2
        });

        let error = convert_request_pure("openai:chat", "openai:responses", &body)
            .expect_err("lossy field should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. } if field == "n"
        ));
    }

    #[test]
    fn pure_openai_responses_to_chat_drops_include() {
        let body = json!({
            "model": "gpt-source",
            "input": [{"role": "user", "content": "hello"}],
            "include": [
                "reasoning.encrypted_content",
                "file_search_call.results"
            ]
        });

        let converted = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect("Responses include should be safely omitted for Chat")
            .value;

        assert_eq!(converted["model"], "gpt-source");
        assert_eq!(converted["messages"][0]["content"], "hello");
        assert!(converted.get("include").is_none());
    }

    #[test]
    fn pure_openai_responses_to_chat_ignores_client_transport_metadata() {
        let body = json!({
            "model": "gpt-source",
            "input": [{"role": "user", "content": "hello"}],
            "client_metadata": {
                "session_id": "session-123",
                "thread_id": "thread-123"
            }
        });

        let converted = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect("client transport metadata should not block cross-format conversion")
            .value;

        assert_eq!(converted["model"], "gpt-source");
        assert_eq!(converted["messages"][0]["content"], "hello");
        assert!(converted.get("client_metadata").is_none());
    }

    #[test]
    fn pure_openai_responses_to_claude_ignores_client_transport_metadata() {
        let body = json!({
            "model": "gpt-source",
            "input": [{"role": "user", "content": "hello"}],
            "client_metadata": {
                "session_id": "session-123",
                "thread_id": "thread-123"
            }
        });

        let converted = convert_request_pure("openai:responses", "claude:messages", &body)
            .expect("client transport metadata should not block cross-format conversion")
            .value;

        assert_eq!(converted["model"], "gpt-source");
        assert_eq!(converted["messages"][0]["content"], "hello");
        assert!(converted.get("client_metadata").is_none());
    }

    #[test]
    fn pure_cross_format_rejects_unknown_source_root_field() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{"role": "user", "content": "hello"}],
            "future_field": true
        });

        let error = convert_request_pure("openai:chat", "gemini:generate_content", &body)
            .expect_err("unknown source root field should fail closed");

        assert!(matches!(
            error,
            super::FormatError::UnauditedField {
                ref source_format,
                ref target_format,
                ref field,
                ..
            } if source_format == "openai:chat"
                && target_format == "gemini:generate_content"
                && field == "future_field"
        ));
    }

    #[test]
    fn same_format_canonical_roundtrip_preserves_future_root_fields() {
        let cases = [
            (
                "openai:chat",
                json!({
                    "model": "gpt-source",
                    "messages": [{"role": "user", "content": "hello"}],
                    "future_field": {"enabled": true}
                }),
                "future_field",
            ),
            (
                "openai:responses",
                json!({
                    "model": "gpt-source",
                    "input": [{"role": "user", "content": "hello"}],
                    "future_field": {"enabled": true}
                }),
                "future_field",
            ),
            (
                "claude:messages",
                json!({
                    "model": "claude-source",
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": "hello"}],
                    "future_field": {"enabled": true}
                }),
                "future_field",
            ),
            (
                "gemini:generate_content",
                json!({
                    "model": "gemini-source",
                    "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                    "futureField": {"enabled": true}
                }),
                "futureField",
            ),
        ];

        for (format, body, field) in cases {
            let converted = convert_request_pure(format, format, &body)
                .unwrap_or_else(|err| panic!("{format} same-format roundtrip failed: {err}"));
            assert_eq!(
                converted.value.get(field),
                body.get(field),
                "{format} must preserve unknown provider root fields in canonical roundtrip"
            );
        }
    }

    #[test]
    fn pure_openai_responses_request_same_format_preserves_raw_tools_and_roles() {
        let body = json!({
            "model": "gpt-source",
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "Use policy"}]
                },
                {"role": "user", "content": "hello"}
            ],
            "tools": [
                {
                    "type": "file_search",
                    "vector_store_ids": ["vs_123"],
                    "max_num_results": 3
                },
                {
                    "type": "mcp",
                    "server_label": "docs",
                    "server_url": "https://example.com/mcp"
                }
            ]
        });

        let converted = convert_request_pure("openai:responses", "openai:responses", &body)
            .expect("same-format Responses request should preserve official raw fields")
            .value;

        assert_eq!(converted["input"][0]["role"], "developer");
        assert_eq!(converted["input"][0]["content"][0]["text"], "Use policy");
        assert_eq!(converted["tools"][0]["type"], "file_search");
        assert_eq!(converted["tools"][0]["vector_store_ids"][0], "vs_123");
        assert_eq!(converted["tools"][1]["type"], "mcp");
        assert_eq!(converted["tools"][1]["server_label"], "docs");
    }

    #[test]
    fn pure_openai_responses_same_format_preserves_ptc_contract() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": [
                {
                    "type": "program",
                    "id": "program_1",
                    "code": "result = lookup({\"id\": 7})"
                },
                {
                    "type": "program_output",
                    "program_id": "program_1",
                    "output": "ok"
                },
                {
                    "type": "agent_message",
                    "agent_id": "agent_1",
                    "content": [{"type": "input_text", "text": "delegated result"}]
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": "{\"id\":7}",
                    "caller": {"type": "program", "id": "program_1"}
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "found",
                    "caller": {"type": "program", "id": "program_1"}
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "lookup",
                    "description": "Look up a record",
                    "parameters": {
                        "type": "object",
                        "properties": {"id": {"type": "integer"}},
                        "required": ["id"]
                    },
                    "strict": true,
                    "output_schema": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}}
                    },
                    "allowed_callers": ["programmatic"]
                },
                {"type": "programmatic_tool_calling"}
            ]
        });

        let converted = convert_request_pure("openai:responses", "openai:responses", &body)
            .expect("same-format Responses conversion should preserve the PTC wire contract")
            .value;

        assert_eq!(converted["input"], body["input"]);
        assert_eq!(converted["tools"], body["tools"]);
        assert_eq!(
            converted["tools"][0]["allowed_callers"],
            json!(["programmatic"])
        );
        assert_eq!(converted["tools"][1]["type"], "programmatic_tool_calling");
    }

    #[test]
    fn pure_openai_responses_same_format_preserves_message_items() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": [
                {
                    "type": "message",
                    "id": "msg_developer",
                    "status": "completed",
                    "role": "developer",
                    "content": [{
                        "type": "input_text",
                        "text": "Use policy",
                        "prompt_cache_breakpoint": {"mode": "explicit"}
                    }]
                },
                {
                    "type": "message",
                    "id": "msg_user",
                    "status": "completed",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}]
                },
                {
                    "type": "message",
                    "id": "msg_assistant",
                    "status": "completed",
                    "role": "assistant",
                    "phase": "commentary",
                    "content": [
                        {"type": "output_text", "text": ""},
                        {"type": "refusal", "refusal": "cannot comply"},
                        {"type": "future_content", "payload": {"value": 1}}
                    ]
                }
            ]
        });

        let converted = convert_request_pure("openai:responses", "openai:responses", &body)
            .expect("same-format Responses conversion should preserve message input items")
            .value;

        assert_eq!(converted["input"], body["input"]);
    }

    #[test]
    fn pure_openai_responses_refusal_history_fails_closed_across_formats() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "refusal", "refusal": "cannot comply"}]
            }]
        });

        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            let error = convert_request_pure("openai:responses", target, &body)
                .expect_err("target request format cannot represent refusal history");
            assert!(matches!(
                error,
                super::FormatError::LossyConversionBlocked { ref field, .. }
                    if field == "messages[].content[].type"
            ));
        }
    }

    #[test]
    fn pure_openai_responses_cross_format_rejects_opaque_input_item() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": [{
                "type": "program",
                "call_id": "program-call-1",
                "fingerprint": "fp-program-1"
            }]
        });

        let error = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect_err("provider-scoped opaque item must fail closed across formats");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "input[0]"
        ));
    }

    #[test]
    fn openai_responses_additional_tools_prefix_maps_to_chat_tools() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [{
                        "type": "function",
                        "name": "lookup",
                        "description": "Look up a value",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"]
                        },
                        "strict": true
                    }, {
                        "type": "custom",
                        "name": "shell_command",
                        "description": "Run a shell command",
                        "format": {"type": "text"}
                    }]
                },
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}
            ],
            "tools": [{
                "type": "function",
                "name": "existing",
                "parameters": {"type": "object"}
            }]
        });

        for converted in [
            convert_request_pure("openai:responses", "openai:chat", &body)
                .expect("pure conversion should map additional tools")
                .value,
            convert_request(
                "openai:responses",
                "openai:chat",
                &body,
                &FormatContext::default(),
            )
            .expect("runtime conversion should map additional tools"),
        ] {
            assert_eq!(converted["tools"][0]["type"], "function");
            assert_eq!(converted["tools"][0]["function"]["name"], "lookup");
            assert_eq!(converted["tools"][0]["function"]["strict"], true);
            assert_eq!(converted["tools"][1]["type"], "custom");
            assert_eq!(converted["tools"][1]["custom"]["name"], "shell_command");
            assert_eq!(converted["tools"][2]["function"]["name"], "existing");
            assert_eq!(converted["messages"][0]["role"], "user");
            assert_eq!(converted["messages"].as_array().map(Vec::len), Some(1));
        }
    }

    #[test]
    fn openai_responses_additional_tools_prefix_rejects_unmapped_tool() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": [{
                "type": "additional_tools",
                "role": "developer",
                "tools": [{"type": "tool_search", "execution": "client"}]
            }]
        });

        let error = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect_err("Chat cannot represent client tool_search");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "tools[0]"
        ));
    }

    #[test]
    fn openai_responses_additional_tools_prefix_rejects_unknown_fields() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": [{
                "type": "additional_tools",
                "role": "developer",
                "tools": [],
                "future_field": true
            }]
        });

        let error = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect_err("unknown additional_tools fields must not be dropped");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "input[0]"
        ));
    }

    #[test]
    fn openai_responses_additional_tools_is_only_consumed_as_a_leading_prefix() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": [
                {"type": "message", "role": "user", "content": "hello"},
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [{"type": "function", "name": "lookup", "parameters": {}}]
                }
            ]
        });

        let error = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect_err("additional_tools after conversation history must remain unsupported");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "input[1]"
        ));
    }

    #[test]
    fn runtime_openai_responses_cross_format_unknown_content_follows_policy() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "future_vendor_option": {"enabled": true},
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "hello"},
                    {"type": "future_content_block", "payload": {"keep": true}}
                ]
            }]
        });

        let converted = convert_request(
            "openai:responses",
            "claude:messages",
            &body,
            &FormatContext::default(),
        )
        .expect("the ordinary message can be converted alongside an unknown block");
        assert_eq!(converted["messages"][0]["content"][0]["text"], "hello");
        assert_eq!(
            converted["messages"][0]["content"][0]["cache_control"],
            json!({"type":"ephemeral"})
        );
        assert_eq!(converted["future_vendor_option"], json!({"enabled": true}));

        let error = convert_request(
            "openai:responses",
            "claude:messages",
            &body,
            &FormatContext::default().with_strict_format_conversion(true),
        )
        .expect_err("strict conversion must reject unknown content blocks");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "input[0].content[1]"
        ));
    }

    #[test]
    fn runtime_unknown_root_field_is_forwarded_only_in_permissive_mode() {
        let body = json!({
            "model": "source", "messages": [{"role": "user", "content": "hello"}],
            "future_feature": {"a": 1}, "max_output_tokens": -1
        });
        let permissive = convert_request(
            "openai:chat",
            "openai:responses",
            &body,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(permissive["future_feature"], json!({"a": 1}));
        assert!(permissive.get("max_output_tokens").is_none());
        let strict = FormatContext::default().with_strict_format_conversion(true);
        assert!(matches!(
            convert_request("openai:chat", "openai:responses", &body, &strict),
            Err(FormatError::UnauditedField { .. })
        ));
    }

    #[test]
    fn openai_responses_compaction_trigger_is_not_converted_to_gemini() {
        let body = json!({
            "model": "gemini-3.7-flash",
            "input": [
                {"type": "message", "role": "user", "content": "hello"},
                {"type": "compaction_trigger"}
            ]
        });

        let error = convert_request_pure("openai:responses", "gemini:generate_content", &body)
            .expect_err("Gemini cannot represent the Responses compaction control item");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "input[1]"
        ));
    }

    #[test]
    fn openai_responses_rejects_official_multi_agent_incompatibilities() {
        let cases = [
            (
                "openai:responses:compact",
                json!({
                    "model": "gpt-5.6-sol",
                    "input": "hello",
                    "multi_agent": {"enabled": true}
                }),
                "multi_agent",
            ),
            (
                "openai:responses",
                json!({
                    "model": "gpt-5.6-sol",
                    "input": "hello",
                    "multi_agent": {"enabled": true},
                    "reasoning": {"effort": "high", "summary": "auto"}
                }),
                "reasoning.summary",
            ),
            (
                "openai:responses",
                json!({
                    "model": "gpt-5.6-sol",
                    "input": "hello",
                    "multi_agent": {"enabled": true},
                    "max_tool_calls": 8
                }),
                "max_tool_calls",
            ),
        ];

        for (format, body, expected_field) in cases {
            let error = convert_request_pure(format, format, &body)
                .expect_err("invalid multi-agent combination must be rejected");
            assert!(matches!(
                error,
                super::FormatError::InvalidTargetField { ref field, .. }
                    if field == expected_field
            ));
        }
    }

    #[test]
    fn openai_responses_multi_agent_disabled_does_not_trigger_incompatibilities() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": "hello",
            "multi_agent": {"enabled": false},
            "reasoning": {"effort": "high", "summary": "auto"},
            "max_tool_calls": 8
        });

        let converted = convert_request_pure("openai:responses", "openai:responses", &body)
            .expect("disabled multi-agent config must not activate incompatibility rules");

        assert_eq!(converted.value["multi_agent"]["enabled"], false);
    }

    #[test]
    fn openai_prompt_cache_contract_converts_responses_to_chat_without_loss() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "store": false,
            "user": "user_123",
            "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "stable text",
                        "prompt_cache_breakpoint": {"mode": "explicit"}
                    },
                    {
                        "type": "input_image",
                        "image_url": "https://example.com/stable.png",
                        "prompt_cache_breakpoint": {"mode": "explicit"}
                    },
                    {
                        "type": "input_file",
                        "file_id": "file_123",
                        "prompt_cache_breakpoint": {"mode": "explicit"}
                    }
                ]
            }]
        });

        let converted = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect("official Responses cache contract should map to Chat")
            .value;

        assert_eq!(
            converted["prompt_cache_options"],
            body["prompt_cache_options"]
        );
        assert_eq!(converted["store"], false);
        assert_eq!(converted["user"], "user_123");
        let parts = converted["messages"][0]["content"]
            .as_array()
            .expect("chat content should remain structured");
        assert_eq!(parts.len(), 3);
        assert!(parts
            .iter()
            .all(|part| { part["prompt_cache_breakpoint"] == json!({"mode": "explicit"}) }));
    }

    #[test]
    fn openai_prompt_cache_contract_converts_chat_to_responses_without_loss() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "store": false,
            "user": "user_123",
            "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "stable text",
                        "prompt_cache_breakpoint": {"mode": "explicit"}
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/stable.png"},
                        "prompt_cache_breakpoint": {"mode": "explicit"}
                    },
                    {
                        "type": "file",
                        "file": {"file_id": "file_123"},
                        "prompt_cache_breakpoint": {"mode": "explicit"}
                    }
                ]
            }]
        });

        let converted = convert_request_pure("openai:chat", "openai:responses", &body)
            .expect("official Chat cache contract should map to Responses")
            .value;

        assert_eq!(
            converted["prompt_cache_options"],
            body["prompt_cache_options"]
        );
        assert_eq!(converted["store"], false);
        assert_eq!(converted["user"], "user_123");
        let parts = converted["input"][0]["content"]
            .as_array()
            .expect("Responses content should remain structured");
        assert_eq!(parts.len(), 3);
        assert!(parts
            .iter()
            .all(|part| { part["prompt_cache_breakpoint"] == json!({"mode": "explicit"}) }));
    }

    #[test]
    fn openai_prompt_cache_contract_is_preserved_for_compact() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "prompt_cache_key": "tenant:compact",
            "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "stable text",
                    "prompt_cache_breakpoint": {"mode": "explicit"}
                }]
            }]
        });

        let converted = convert_request_pure("openai:chat", "openai:responses:compact", &body)
            .expect("Compact supports the GPT-5.6 prompt cache contract")
            .value;

        assert_eq!(converted["prompt_cache_key"], "tenant:compact");
        assert_eq!(
            converted["prompt_cache_options"],
            json!({"mode": "explicit", "ttl": "30m"})
        );
        assert_eq!(
            converted["input"][0]["content"][0]["prompt_cache_breakpoint"],
            json!({"mode": "explicit"})
        );
    }

    #[test]
    fn openai_prompt_cache_contract_uses_gpt_5_6_options_and_rejects_invalid_values() {
        let retention = json!({
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
            "prompt_cache_retention": "24h"
        });
        let error = convert_request_pure("openai:chat", "openai:responses", &retention)
            .expect_err("GPT-5.6 uses prompt_cache_options.ttl");
        assert!(matches!(
            error,
            super::FormatError::InvalidTargetField { ref field, .. }
                if field == "prompt_cache_retention"
        ));

        let invalid_options = json!({
            "model": "gpt-5.6-sol",
            "input": "hello",
            "prompt_cache_options": {"mode": "explicit", "ttl": "1h"}
        });
        let error = convert_request_pure("openai:responses", "openai:chat", &invalid_options)
            .expect_err("cross-format conversion must validate cache option enums");
        assert!(matches!(
            error,
            super::FormatError::InvalidEnumValue { ref field, .. }
                if field == "prompt_cache_options.ttl"
        ));
    }

    #[test]
    fn openai_prompt_cache_contract_preserves_earlier_model_retention() {
        let body = json!({
            "model": "gpt-5.5",
            "input": "hello",
            "prompt_cache_retention": "24h"
        });
        let converted = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect("GPT-5.5 24h retention should map between OpenAI APIs")
            .value;

        assert_eq!(converted["prompt_cache_retention"], "24h");
    }

    #[test]
    fn runtime_openai_prompt_cache_contract_uses_mapped_provider_model() {
        let options = json!({
            "model": "gpt-5.5",
            "messages": [{"role": "user", "content": "hello"}],
            "prompt_cache_options": {"mode": "explicit", "ttl": "30m"}
        });
        let converted = convert_request(
            "openai:chat",
            "openai:responses",
            &options,
            &FormatContext::default().with_mapped_model("gpt-5.6-sol"),
        )
        .expect("mapped GPT-5.6 provider model should accept prompt_cache_options");
        assert_eq!(
            converted["prompt_cache_options"],
            options["prompt_cache_options"]
        );

        let error = convert_request(
            "openai:chat",
            "openai:responses",
            &options,
            &FormatContext::default().with_mapped_model("gpt-5.5"),
        )
        .expect_err("mapped earlier provider model should reject prompt_cache_options");
        assert!(matches!(
            error,
            super::FormatError::InvalidTargetField { ref field, .. }
                if field == "prompt_cache_options"
        ));

        let retention = json!({
            "model": "gpt-5.6-sol",
            "input": "hello",
            "prompt_cache_retention": "24h"
        });
        let converted = convert_request(
            "openai:responses",
            "openai:chat",
            &retention,
            &FormatContext::default().with_mapped_model("gpt-5.5"),
        )
        .expect("mapped earlier provider model should accept its retention contract");
        assert_eq!(converted["prompt_cache_retention"], "24h");

        let error = convert_request(
            "openai:responses",
            "openai:chat",
            &retention,
            &FormatContext::default().with_mapped_model("gpt-5.6-luna"),
        )
        .expect_err("mapped GPT-5.6 provider model uses prompt_cache_options.ttl");
        assert!(matches!(
            error,
            super::FormatError::InvalidTargetField { ref field, .. }
                if field == "prompt_cache_retention"
        ));
    }

    #[test]
    fn openai_cross_format_store_only_maps_false() {
        for (source, target, body) in [
            (
                "openai:chat",
                "openai:responses",
                json!({
                    "model": "gpt-5.6-sol",
                    "messages": [{"role": "user", "content": "hello"}],
                    "store": true
                }),
            ),
            (
                "openai:responses",
                "openai:chat",
                json!({
                    "model": "gpt-5.6-sol",
                    "input": "hello",
                    "store": true
                }),
            ),
        ] {
            let error = convert_request_pure(source, target, &body)
                .expect_err("store=true has different behavior across the OpenAI APIs");
            assert!(matches!(
                error,
                super::FormatError::LossyConversionBlocked { ref field, .. }
                    if field == "store"
            ));
        }
    }

    #[test]
    fn openai_chat_store_is_validated_then_omitted_for_compact() {
        for store in [true, false] {
            let converted = convert_request_pure(
                "openai:chat",
                "openai:responses:compact",
                &json!({
                    "model": "gpt-5.6-sol",
                    "messages": [{"role": "user", "content": "hello"}],
                    "store": store
                }),
            )
            .expect("Compact should validate and omit the transport-ineligible store field");
            assert!(converted.value.get("store").is_none());
        }

        let error = convert_request_pure(
            "openai:chat",
            "openai:responses:compact",
            &json!({
                "model": "gpt-5.6-sol",
                "messages": [{"role": "user", "content": "hello"}],
                "store": "true"
            }),
        )
        .expect_err("Compact should reject a non-boolean store field");
        assert!(matches!(
            error,
            super::FormatError::InvalidTargetField { ref field, .. }
                if field == "store"
        ));
    }

    #[test]
    fn openai_chat_audio_cache_breakpoint_fails_closed_for_responses() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "input_audio",
                    "input_audio": {"data": "ZmFrZQ==", "format": "mp3"},
                    "prompt_cache_breakpoint": {"mode": "explicit"}
                }]
            }]
        });

        let error = convert_request_pure("openai:chat", "openai:responses", &body)
            .expect_err("Responses does not support cache breakpoints on audio blocks");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "messages[].content[].prompt_cache_breakpoint"
        ));
    }

    #[test]
    fn openai_chat_assistant_text_cache_breakpoint_fails_closed_for_responses() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "messages": [{
                "role": "assistant",
                "content": [{
                    "type": "text",
                    "text": "previous output",
                    "prompt_cache_breakpoint": {"mode": "explicit"}
                }]
            }]
        });

        let error = convert_request_pure("openai:chat", "openai:responses", &body)
            .expect_err("assistant text maps to output_text, which cannot carry a breakpoint");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "messages[].content[].prompt_cache_breakpoint"
        ));
    }

    #[test]
    fn runtime_responses_cross_format_blocks_advanced_reasoning_and_caller_fields() {
        for (body, expected_field) in [
            (
                json!({
                    "model": "gpt-5.6-sol",
                    "input": "hello",
                    "reasoning": {"effort": "high", "mode": "pro"}
                }),
                "thinking.openai_responses.mode",
            ),
            (
                json!({
                    "model": "gpt-5.6-sol",
                    "input": "hello",
                    "reasoning": {"effort": "high", "context": "all_turns"}
                }),
                "thinking.openai_responses.context",
            ),
            (
                json!({
                    "model": "gpt-5.6-sol",
                    "input": "hello",
                    "multi_agent": {"enabled": true}
                }),
                "multi_agent",
            ),
            (
                json!({
                    "model": "gpt-5.6-sol",
                    "input": [{
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "lookup",
                        "arguments": "{}",
                        "caller": {"type": "multi_agent", "id": "agent_1"}
                    }]
                }),
                "input[0].caller",
            ),
            (
                json!({
                    "model": "gpt-5.6-sol",
                    "input": [{
                        "type": "web_search_call",
                        "id": "search_1",
                        "action": {"query": "latest docs"}
                    }]
                }),
                "input[0]",
            ),
        ] {
            let error = convert_request(
                "openai:responses",
                "openai:chat",
                &body,
                &FormatContext::default().with_strict_format_conversion(true),
            )
            .expect_err("strict runtime conversion must reject provider-only fields");
            assert!(
                matches!(
                    error,
                    super::FormatError::LossyConversionBlocked { ref field, .. }
                        if field == expected_field
                ),
                "unexpected conversion error for {expected_field}: {error:?}"
            );
        }
    }

    #[test]
    fn pure_openai_chat_to_claude_blocks_target_unsupported_generation_field() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{"role": "user", "content": "hello"}],
            "top_logprobs": 2
        });

        let error = convert_request_pure("openai:chat", "claude:messages", &body)
            .expect_err("target-unsupported generation field should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "top_logprobs"
        ));
    }

    #[test]
    fn pure_openai_chat_to_gemini_blocks_unknown_content_part_loss() {
        let body = json!({
            "model": "gpt-source",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "input_video",
                    "input_video": {"url": "https://example.com/movie.mp4"}
                }]
            }]
        });

        let error = convert_request_pure("openai:chat", "gemini:generate_content", &body)
            .expect_err("unknown content part should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "messages[].content[].type"
        ));
    }

    #[test]
    fn pure_openai_responses_to_chat_blocks_unmapped_context_management() {
        let body = json!({
            "model": "gpt-source",
            "input": [{"role": "user", "content": "hello"}],
            "context_management": []
        });

        let error = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect_err("Responses context_management should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "openai_responses.context_management"
        ));
    }

    #[test]
    fn pure_claude_to_openai_chat_blocks_container_loss() {
        let body = json!({
            "model": "claude-sonnet",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 64,
            "container": "container_123"
        });

        let error = convert_request_pure("claude:messages", "openai:chat", &body)
            .expect_err("Claude container should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "claude.container"
        ));
    }

    #[test]
    fn pure_gemini_to_openai_chat_blocks_service_tier_loss() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "serviceTier": "priority"
        });

        let error = convert_request_pure("gemini:generate_content", "openai:chat", &body)
            .expect_err("Gemini serviceTier should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "gemini.serviceTier"
        ));
    }

    #[test]
    fn pure_openai_cross_format_preserves_reasoning_effort_contract() {
        for effort in ["none", "low", "medium", "high", "xhigh", "max"] {
            let chat = json!({
                "model": "gpt-5.6-sol",
                "messages": [{"role": "user", "content": "hello"}],
                "reasoning_effort": effort
            });
            let responses = convert_request_pure("openai:chat", "openai:responses", &chat)
                .expect("Chat effort should convert to Responses")
                .value;
            assert_eq!(responses["reasoning"]["effort"], effort);

            let responses = json!({
                "model": "gpt-5.6-sol",
                "input": [{"role": "user", "content": "hello"}],
                "reasoning": {"effort": effort}
            });
            let chat = convert_request_pure("openai:responses", "openai:chat", &responses)
                .expect("Responses effort should convert to Chat")
                .value;
            assert_eq!(chat["reasoning_effort"], effort);
        }
    }

    #[test]
    fn pure_openai_responses_to_chat_drops_reasoning_summary() {
        for summary in ["auto", "concise", "detailed"] {
            let body = json!({
                "model": "gpt-5.6-sol",
                "input": [{"role": "user", "content": "hello"}],
                "reasoning": {
                    "effort": "high",
                    "summary": summary
                }
            });

            let converted = convert_request_pure("openai:responses", "openai:chat", &body)
                .expect("Responses reasoning summary should be safely omitted for Chat")
                .value;

            assert_eq!(converted["reasoning_effort"], "high");
            assert!(converted.get("reasoning").is_none());
        }

        let summary_only = json!({
            "model": "gpt-5.6-sol",
            "input": "hello",
            "reasoning": {"summary": "auto"}
        });
        let converted = convert_request_pure("openai:responses", "openai:chat", &summary_only)
            .expect("Responses summary alone should be safely omitted for Chat")
            .value;

        assert!(converted.get("reasoning_effort").is_none());
        assert!(converted.get("reasoning").is_none());
    }

    #[test]
    fn runtime_openai_responses_to_chat_drops_reasoning_summary() {
        let body = json!({
            "model": "deployment-alias",
            "input": "hello",
            "reasoning": {
                "effort": "high",
                "summary": "auto"
            }
        });

        let converted = convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default().with_mapped_model("qwen3.6-upstream-35004"),
        )
        .expect("runtime Responses summary should not block Chat provider body construction");

        assert_eq!(converted["model"], "qwen3.6-upstream-35004");
        assert_eq!(converted["reasoning_effort"], "high");
        assert!(converted.get("reasoning").is_none());
    }

    #[test]
    fn pure_openai_responses_to_chat_rejects_reasoning_budget_tokens() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "input": [{"role": "user", "content": "hello"}],
            "reasoning": {
                "effort": "high",
                "budget_tokens": 4096
            }
        });

        let error = convert_request_pure("openai:responses", "openai:chat", &body)
            .expect_err("Responses reasoning budget must remain fail-closed for Chat");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "reasoning.budget_tokens"
        ));
    }

    #[test]
    fn runtime_openai_cross_format_preserves_gpt_5_6_reasoning_efforts() {
        for target in ["openai:responses", "openai:responses:compact"] {
            for effort in ["none", "low", "medium", "high", "xhigh", "max"] {
                let chat = json!({
                    "model": "deployment-alias",
                    "messages": [{"role": "user", "content": "hello"}],
                    "reasoning_effort": effort
                });
                let responses = convert_request(
                    "openai:chat",
                    target,
                    &chat,
                    &FormatContext::default().with_mapped_model("gpt-5.6-sol"),
                )
                .expect("runtime Chat effort should convert to Responses");
                assert_eq!(responses["reasoning"]["effort"], effort, "target: {target}");
            }
        }
    }

    #[test]
    fn runtime_reasoning_effort_is_preserved_across_concrete_model_mapping() {
        let alias_to_gpt_5_6 = json!({
            "model": "deployment-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "max"
        });
        let converted = convert_request(
            "openai:chat",
            "openai:responses",
            &alias_to_gpt_5_6,
            &FormatContext::default().with_mapped_model("gpt-5.6-sol"),
        )
        .expect("a concrete GPT-5.6 mapped target should accept max");
        assert_eq!(converted["model"], "gpt-5.6-sol");
        assert_eq!(converted["reasoning"]["effort"], "max");

        let gpt_5_6_to_gpt_5_4 = json!({
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "max"
        });
        let converted = convert_request(
            "openai:chat",
            "openai:responses",
            &gpt_5_6_to_gpt_5_4,
            &FormatContext::default().with_mapped_model("gpt-5.4"),
        )
        .expect("mapped model capability cards must not reject explicit efforts");
        assert_eq!(converted["model"], "gpt-5.4");
        assert_eq!(converted["reasoning"]["effort"], "max");
    }

    #[test]
    fn pure_conversion_preserves_effort_across_concrete_model_mapping() {
        let alias_to_gpt_5_6 = json!({
            "model": "deployment-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "max"
        });
        let converted = convert_request_pure_with_context(
            "openai:chat",
            "openai:responses",
            &alias_to_gpt_5_6,
            &FormatContext::default().with_mapped_model("gpt-5.6-sol"),
        )
        .expect("a concrete GPT-5.6 target should accept max");
        assert_eq!(converted.value["reasoning"]["effort"], "max");

        let gpt_5_6_to_gpt_5_4 = json!({
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "max"
        });
        let converted = convert_request_pure_with_context(
            "openai:chat",
            "openai:responses",
            &gpt_5_6_to_gpt_5_4,
            &FormatContext::default().with_mapped_model("gpt-5.4"),
        )
        .expect("mapped model capability cards must not reject explicit efforts");
        assert_eq!(converted.value["reasoning"]["effort"], "max");
    }

    #[test]
    fn runtime_openai_cross_format_preserves_explicit_efforts() {
        let alias_minimal = json!({
            "model": "deployment-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "minimal"
        });
        for target in ["openai:responses", "openai:responses:compact"] {
            let converted = convert_request(
                "openai:chat",
                target,
                &alias_minimal,
                &FormatContext::default().with_mapped_model("gpt-5.6-terra"),
            )
            .expect("mapped model capability cards must not reject explicit efforts");
            assert_eq!(converted["reasoning"]["effort"], "minimal");
        }

        let custom = json!({
            "model": "gpt-5.6-sol",
            "input": [{"role": "user", "content": "hello"}],
            "reasoning": {"effort": "future"}
        });
        for source in ["openai:responses", "openai:responses:compact"] {
            let converted = convert_request(
                source,
                "openai:chat",
                &custom,
                &FormatContext::default().with_mapped_model("gpt-5.6-sol"),
            )
            .expect("model-advertised effort should survive runtime conversion");
            assert_eq!(converted["reasoning_effort"], "future");
        }

        let ultra = json!({
            "model": "gpt-5.6-sol",
            "input": [{"role": "user", "content": "hello"}],
            "reasoning": {"effort": "ultra"}
        });
        for source in ["openai:responses", "openai:responses:compact"] {
            let converted = convert_request(
                source,
                "openai:chat",
                &ultra,
                &FormatContext::default().with_mapped_model("gpt-5.6-sol"),
            )
            .expect("explicit effort support should be validated by the upstream");
            assert_eq!(converted["reasoning_effort"], "ultra");
        }
    }

    #[test]
    fn pure_openai_cross_format_preserves_custom_reasoning_effort() {
        let body = json!({
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "future"
        });

        let converted = convert_request_pure("openai:chat", "openai:responses", &body)
            .expect("custom effort should remain wire-compatible");
        assert_eq!(converted.value["reasoning"]["effort"], "future");

        let ultra = json!({
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "ultra"
        });
        let converted = convert_request_pure("openai:chat", "openai:responses", &ultra)
            .expect("explicit effort support should be validated by the upstream");
        assert_eq!(converted.value["reasoning"]["effort"], "ultra");
    }

    #[test]
    fn pure_openai_cross_format_preserves_unpublished_effort() {
        let chat = json!({
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "minimal"
        });
        let converted = convert_request_pure("openai:chat", "openai:responses", &chat)
            .expect("upstream should validate unpublished reasoning efforts");
        assert_eq!(converted.value["reasoning"]["effort"], "minimal");

        let responses = json!({
            "model": "gpt-5.6-terra",
            "input": [{"role": "user", "content": "hello"}],
            "reasoning": {"effort": "minimal"}
        });
        let converted = convert_request_pure("openai:responses", "openai:chat", &responses)
            .expect("upstream should validate unpublished reasoning efforts");
        assert_eq!(converted.value["reasoning_effort"], "minimal");
    }

    #[test]
    fn runtime_response_keeps_text_beside_an_opaque_item_unless_strict() {
        let body = json!({
            "id":"r","status":"completed","model":"m","output":[
                {"type":"vendor_artifact","payload":"private"},
                {"type":"message","role":"assistant","content":[{"type":"output_text","text":"hello"}]}
            ]
        });
        let target = "claude:messages";
        let response =
            convert_response("openai:responses", target, &body, &FormatContext::default()).unwrap();
        assert_eq!(response["content"], json!([{"type":"text","text":"hello"}]));
        let strict = FormatContext::default().with_report_context(json!({
            "routing_execution_policy":{"strict_format_conversion":true}
        }));
        assert!(convert_response("openai:responses", target, &body, &strict).is_err());
    }

    #[test]
    fn pure_response_conversion_rejects_unknown_openai_chat_finish_reason() {
        let body = json!({
            "id": "chatcmpl_unknown_finish",
            "object": "chat.completion",
            "model": "gpt-source",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "hello"
                },
                "finish_reason": "future_reason"
            }]
        });

        let error = convert_response_pure("openai:chat", "claude:messages", &body)
            .expect_err("unknown OpenAI finish reason should fail closed cross-format");

        assert!(matches!(
            error,
            super::FormatError::InvalidEnumValue { ref field, ref value, .. }
                if field == "choices[].finish_reason" && value == "future_reason"
        ));
    }

    #[test]
    fn pure_response_conversion_blocks_known_but_unmappable_gemini_finish_reason() {
        let body = json!({
            "responseId": "resp_other_finish",
            "modelVersion": "gemini-2.5-pro",
            "candidates": [{
                "index": 0,
                "content": {
                    "role": "model",
                    "parts": [{"text": "hello"}]
                },
                "finishReason": "OTHER"
            }]
        });

        let error = convert_response_pure("gemini:generate_content", "openai:chat", &body)
            .expect_err("unmappable Gemini finish reason should fail closed cross-format");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "candidates[].finishReason"
        ));
    }

    #[test]
    fn pure_response_conversion_preserves_openai_responses_content_filter_finish_reason() {
        let body = json!({
            "id": "resp_content_filter",
            "object": "response",
            "model": "gpt-source",
            "status": "incomplete",
            "incomplete_details": {
                "reason": "content_filter"
            },
            "output": [{
                "type": "message",
                "id": "msg_content_filter",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "blocked"
                }]
            }]
        });

        let converted = convert_response_pure("openai:responses", "openai:chat", &body)
            .expect("content_filter incomplete reason should map to Chat")
            .value;

        assert_eq!(converted["choices"][0]["finish_reason"], "content_filter");
    }

    #[test]
    fn pure_response_conversion_reports_response_field_mappings() {
        let body = json!({
            "id": "resp_report",
            "object": "response",
            "model": "gpt-source",
            "status": "completed",
            "output": [{
                "type": "message",
                "id": "msg_report",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "hello"
                }]
            }]
        });

        let converted = convert_response_pure("openai:responses", "openai:chat", &body)
            .expect("response conversion should succeed");

        assert!(converted.report.fields.iter().any(|field| {
            field.field == "output" && field.status == super::ConversionFieldStatus::Mapped
        }));
        assert!(converted.report.fields.iter().any(|field| {
            field.field == "choices" && field.status == super::ConversionFieldStatus::Mapped
        }));
    }

    #[test]
    fn pure_response_conversion_blocks_non_terminal_openai_responses_status() {
        let body = json!({
            "id": "resp_queued",
            "object": "response",
            "model": "gpt-source",
            "status": "queued",
            "output": [{
                "type": "message",
                "id": "msg_queued",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "not final"
                }]
            }]
        });

        let error = convert_response_pure("openai:responses", "openai:chat", &body)
            .expect_err("non-terminal Responses status should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. } if field == "status"
        ));
    }

    #[test]
    fn pure_openai_chat_response_same_format_preserves_unknown_finish_reason() {
        let body = json!({
            "id": "chatcmpl_unknown_finish",
            "object": "chat.completion",
            "model": "gpt-source",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "hello"
                },
                "finish_reason": "future_reason"
            }]
        });

        let converted = convert_response_pure("openai:chat", "openai:chat", &body)
            .expect("same-format response roundtrip should preserve unknown finish reason")
            .value;

        assert_eq!(converted["choices"][0]["finish_reason"], "future_reason");
    }

    #[test]
    fn pure_openai_responses_response_same_format_preserves_incomplete_status() {
        let body = json!({
            "id": "resp_incomplete",
            "object": "response",
            "model": "gpt-source",
            "status": "incomplete",
            "incomplete_details": {
                "reason": "max_output_tokens"
            },
            "output": [{
                "type": "message",
                "id": "msg_incomplete",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "partial"
                }]
            }]
        });

        let converted = convert_response_pure("openai:responses", "openai:responses", &body)
            .expect("same-format response roundtrip should preserve Responses status")
            .value;

        assert_eq!(converted["status"], "incomplete");
        assert_eq!(
            converted["incomplete_details"]["reason"],
            "max_output_tokens"
        );
    }

    #[test]
    fn pure_openai_responses_response_same_format_preserves_raw_output_items() {
        let body = json!({
            "id": "resp_raw_items",
            "object": "response",
            "model": "gpt-source",
            "status": "completed",
            "output": [
                {
                    "type": "file_search_call",
                    "id": "fs_123",
                    "status": "completed",
                    "queries": ["rust"],
                    "results": [{"file_id": "file_123", "text": "Rust"}]
                },
                {
                    "type": "code_interpreter_call",
                    "id": "ci_123",
                    "status": "completed",
                    "code": "print('hi')",
                    "outputs": []
                },
                {
                    "type": "message",
                    "id": "msg_123",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}]
                }
            ]
        });

        let converted = convert_response_pure("openai:responses", "openai:responses", &body)
            .expect("same-format Responses response should preserve raw output items")
            .value;

        assert_eq!(converted["output"], body["output"]);
    }

    #[test]
    fn pure_openai_responses_response_preserves_ptc_and_blocks_lossy_targets() {
        let body = json!({
            "id": "resp_ptc",
            "object": "response",
            "model": "gpt-5.6-sol",
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "status": "completed",
                    "name": "lookup",
                    "arguments": "{\"id\":7}",
                    "caller": {"type": "program", "id": "program_1"}
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "found",
                    "caller": {"type": "program", "id": "program_1"}
                }
            ]
        });

        let same_format = convert_response_pure("openai:responses", "openai:responses", &body)
            .expect("same-format response should preserve PTC output items")
            .value;
        assert_eq!(same_format["output"], body["output"]);

        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            let error = convert_response_pure("openai:responses", target, &body)
                .expect_err("target response format cannot preserve PTC caller provenance");
            assert!(matches!(
                error,
                super::FormatError::LossyConversionBlocked { ref field, .. }
                    if field.ends_with(".caller")
            ));
        }
    }

    #[test]
    fn chat_backed_function_call_metadata_is_only_droppable_for_chat_targets() {
        let body = json!({
            "id": "resp_chat_metadata",
            "object": "response",
            "model": "gpt-5",
            "status": "completed",
            "output": [{
                "type": "function_call",
                "id": "fc_chat_metadata",
                "call_id": "call_chat_metadata",
                "status": "completed",
                "name": "lookup",
                "arguments": "{}",
                "metadata": {"source": "chat"},
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": "turn_123"
                }
            }]
        });

        let chat = convert_response_pure("openai:responses", "openai:chat", &body)
            .expect("Chat-backed metadata should be droppable for a Chat client")
            .value;
        assert_eq!(
            chat["choices"][0]["message"]["tool_calls"][0]["id"],
            "call_chat_metadata"
        );

        for target in ["claude:messages", "gemini:generate_content"] {
            let error = convert_response_pure("openai:responses", target, &body)
                .expect_err("non-Chat targets must reject Chat-private metadata");
            assert!(
                matches!(
                    error,
                    super::FormatError::LossyConversionBlocked { ref field, .. }
                        if field.ends_with(".metadata")
                            || field.contains("internal_chat_message_metadata_passthrough")
                ),
                "{target}: {error:?}"
            );
        }

        let mut unpaired = body;
        unpaired["output"][0]
            .as_object_mut()
            .expect("function call should be an object")
            .remove("internal_chat_message_metadata_passthrough");
        let error = convert_response_pure("openai:responses", "openai:chat", &unpaired)
            .expect_err("generic metadata without the Chat-private marker must be rejected");
        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field.ends_with(".metadata")
        ));
    }

    #[test]
    fn pure_openai_responses_response_cross_format_blocks_raw_output_items() {
        let body = json!({
            "id": "resp_raw_items",
            "object": "response",
            "model": "gpt-source",
            "status": "completed",
            "output": [{
                "type": "mcp_call",
                "id": "mcp_123",
                "status": "completed",
                "name": "lookup"
            }]
        });

        let error = convert_response_pure("openai:responses", "openai:chat", &body)
            .expect_err("cross-format raw Responses output items should fail closed");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "output[].type"
        ));
    }

    #[test]
    fn pure_openai_responses_response_refusal_only_maps_to_openai_chat() {
        let body = json!({
            "id": "resp_refusal",
            "object": "response",
            "model": "gpt-5.6-sol",
            "status": "completed",
            "output": [{
                "type": "message",
                "id": "msg_refusal",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "refusal", "refusal": "cannot comply"}]
            }]
        });

        let chat = convert_response_pure("openai:responses", "openai:chat", &body)
            .expect("OpenAI Chat has a refusal response field")
            .value;
        assert_eq!(chat["choices"][0]["message"]["refusal"], "cannot comply");

        for target in ["claude:messages", "gemini:generate_content"] {
            let error = convert_response_pure("openai:responses", target, &body)
                .expect_err("target response format cannot preserve refusal content");
            assert!(matches!(
                error,
                super::FormatError::LossyConversionBlocked { ref field, .. }
                    if field == "output[].type"
            ));
        }
    }

    #[test]
    fn pure_openai_responses_response_blocks_unknown_message_item_fields_cross_format() {
        let body = json!({
            "id": "resp_message_extension",
            "object": "response",
            "model": "gpt-5.6-sol",
            "status": "completed",
            "output": [{
                "type": "message",
                "id": "msg_extension",
                "status": "completed",
                "role": "assistant",
                "future_message_option": {"mode": "verified"},
                "content": [{"type": "output_text", "text": "done"}]
            }]
        });

        let same_format = convert_response_pure("openai:responses", "openai:responses", &body)
            .expect("same-format response should preserve message item fields")
            .value;
        assert_eq!(same_format["output"], body["output"]);

        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            let error = convert_response_pure("openai:responses", target, &body)
                .expect_err("target response format cannot preserve message item extensions");
            assert!(matches!(
                error,
                super::FormatError::LossyConversionBlocked { ref field, .. }
                    if field == "output[0].future_message_option"
            ));
        }
    }

    #[test]
    fn pure_openai_responses_response_preserves_usage_and_audits_unknown_details() {
        let body = json!({
            "id": "resp_usage_extension",
            "object": "response",
            "model": "gpt-5.6-sol",
            "status": "completed",
            "output": [],
            "usage": {
                "input_tokens": 120,
                "output_tokens": 30,
                "total_tokens": 150,
                "input_tokens_details": {
                    "cached_tokens": 40,
                    "future_cache_tokens": 3
                },
                "output_tokens_details": {
                    "reasoning_tokens": 20,
                    "future_reasoning_tokens": 2
                },
                "future_usage_option": "metered"
            }
        });

        let same_format = convert_response_pure("openai:responses", "openai:responses", &body)
            .expect("same-format response should preserve usage extensions")
            .value;
        assert_eq!(same_format["usage"], body["usage"]);

        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            let error = convert_response_pure("openai:responses", target, &body)
                .expect_err("target response format cannot preserve unknown usage details");
            assert!(matches!(
                error,
                super::FormatError::LossyConversionBlocked { ref field, .. }
                    if field == "usage.input_tokens_details.future_cache_tokens"
            ));
        }
    }

    #[test]
    fn pure_claude_response_same_format_preserves_unknown_stop_reason() {
        let body = json!({
            "id": "msg_unknown_stop",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet",
            "content": [{
                "type": "text",
                "text": "hello"
            }],
            "stop_reason": "future_reason",
            "stop_sequence": null,
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1
            }
        });

        let converted = convert_response_pure("claude:messages", "claude:messages", &body)
            .expect("same-format response roundtrip should preserve unknown stop reason")
            .value;

        assert_eq!(converted["stop_reason"], "future_reason");
        assert_eq!(converted["stop_sequence"], json!(null));
    }

    #[test]
    fn pure_gemini_response_same_format_preserves_unknown_finish_reason() {
        let body = json!({
            "responseId": "resp_unknown_finish",
            "modelVersion": "gemini-2.5-pro",
            "candidates": [{
                "index": 0,
                "content": {
                    "role": "model",
                    "parts": [{"text": "hello"}]
                },
                "finishReason": "FUTURE_REASON"
            }]
        });

        let converted =
            convert_response_pure("gemini:generate_content", "gemini:generate_content", &body)
                .expect("same-format response roundtrip should preserve unknown finish reason")
                .value;

        assert_eq!(converted["candidates"][0]["finishReason"], "FUTURE_REASON");
    }

    #[test]
    fn pure_claude_same_format_roundtrip_preserves_raw_tool_input_schema() {
        let body = json!({
            "model": "claude-sonnet",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 64,
            "tools": [{
                "name": "lookup",
                "description": "Lookup",
                "input_schema": {"type": "object"}
            }]
        });

        let converted = convert_request_pure("claude:messages", "claude:messages", &body)
            .expect("same-format roundtrip should succeed")
            .value;

        assert_eq!(
            converted["tools"][0]["input_schema"],
            json!({"type": "object"})
        );
    }

    #[test]
    fn pure_gemini_same_format_roundtrip_preserves_raw_function_parameters() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "tools": [{
                "functionDeclarations": [{
                    "name": "lookup",
                    "description": "Lookup",
                    "parameters": {"type": "object"}
                }]
            }]
        });

        let converted =
            convert_request_pure("gemini:generate_content", "gemini:generate_content", &body)
                .expect("same-format roundtrip should succeed")
                .value;

        assert_eq!(
            converted["tools"][0]["functionDeclarations"][0]["parameters"],
            json!({"type": "object"})
        );
    }

    #[test]
    fn runtime_openai_responses_to_chat_rejects_missing_previous_response_history() {
        let body = json!({
            "model": "gpt-source",
            "input": [{"role": "user", "content": "hello"}],
            "include": ["reasoning.encrypted_content"],
            "previous_response_id": "resp_123",
            "stream": true
        });

        let error = convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default(),
        )
        .expect_err("missing previous response history must fail closed");

        assert!(matches!(
            error,
            FormatError::UnsupportedField { ref field, .. }
                if field == "previous_response_id"
        ));
    }

    #[test]
    fn runtime_openai_responses_to_chat_drops_include() {
        let body = json!({
            "model": "gpt-source",
            "input": [{"role": "user", "content": "hello"}],
            "include": ["reasoning.encrypted_content"],
            "stream": true
        });

        let converted = convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default().with_upstream_stream(true),
        )
        .expect("runtime conversion should safely omit Responses include");

        assert_eq!(converted["model"], "gpt-source");
        assert_eq!(converted["messages"][0]["content"], "hello");
        assert_eq!(converted["stream"], true);
        assert!(converted.get("include").is_none());
    }

    #[test]
    fn converts_openai_embedding_to_jina_without_chat_fields() {
        let body = json!({
            "model": "text-embedding-3-small",
            "input": ["alpha", "beta"],
            "dimensions": 2
        });
        let ctx = FormatContext::default().with_mapped_model("jina-embeddings-v3");

        let converted = convert_request("openai:embedding", "jina:embedding", &body, &ctx)
            .expect("embedding request conversion should succeed");

        assert_eq!(converted["model"], "jina-embeddings-v3");
        assert_eq!(converted["task"], "text-matching");
        assert_eq!(converted["input"], json!(["alpha", "beta"]));
        assert!(converted.get("messages").is_none());
    }

    #[test]
    fn converts_openai_embedding_to_gemini_and_doubao_payload_shapes() {
        let body = json!({
            "model": "text-embedding-3-small",
            "input": ["alpha", "beta"],
            "dimensions": 2
        });

        let gemini = convert_request(
            "openai:embedding",
            "gemini:embedding",
            &body,
            &FormatContext::default().with_mapped_model("gemini-embedding-001"),
        )
        .expect("gemini embedding conversion should succeed");
        assert!(gemini.get("model").is_none());
        assert_eq!(
            gemini["requests"][0]["model"],
            "models/gemini-embedding-001"
        );
        assert_eq!(
            gemini["requests"][0]["content"]["parts"][0]["text"],
            "alpha"
        );
        assert_eq!(gemini["requests"][0]["outputDimensionality"], 2);
        assert!(gemini.get("messages").is_none());

        let doubao = convert_request(
            "openai:embedding",
            "doubao:embedding",
            &body,
            &FormatContext::default().with_mapped_model("doubao-embedding-text-240515"),
        )
        .expect("doubao embedding conversion should succeed");
        assert_eq!(doubao["model"], "doubao-embedding-text-240515");
        assert_eq!(doubao["input"], json!(["alpha", "beta"]));
        assert!(doubao.get("messages").is_none());
    }

    #[test]
    fn converts_openai_embedding_to_aliyun_multimodal_payload_shape() {
        let body = json!({
            "model": "text-embedding-3-small",
            "input": [
                {"text": "white running shoes"},
                {"image": "https://example.com/shoe.png"},
                {"multi_images": ["https://example.com/a.png", "https://example.com/b.png"]}
            ],
            "dimensions": 1024,
            "parameters": {
                "enable_fusion": true,
                "res_level": 2,
                "max_video_frames": 64
            }
        });

        let converted = convert_request(
            "openai:embedding",
            "aliyun:multimodal_embedding",
            &body,
            &FormatContext::default().with_mapped_model("qwen3-vl-embedding"),
        )
        .expect("aliyun multimodal embedding conversion should succeed");

        assert_eq!(converted["model"], "qwen3-vl-embedding");
        assert_eq!(converted["input"]["contents"], body["input"]);
        assert_eq!(converted["parameters"]["dimension"], 1024);
        assert_eq!(converted["parameters"]["enable_fusion"], true);
        assert_eq!(converted["parameters"]["res_level"], 2);
        assert_eq!(converted["parameters"]["max_video_frames"], 64);
        assert!(converted.get("messages").is_none());
    }

    #[test]
    fn pure_embedding_conversion_parses_gemini_source_to_openai() {
        let body = json!({
            "model": "models/gemini-embedding-001",
            "content": {
                "parts": [{"text": "alpha"}]
            },
            "outputDimensionality": 768
        });

        let converted = convert_request_pure("gemini:embedding", "openai:embedding", &body)
            .expect("Gemini embedding source should parse")
            .value;

        assert_eq!(converted["model"], "models/gemini-embedding-001");
        assert_eq!(converted["input"], "alpha");
        assert_eq!(converted["dimensions"], 768);
    }

    #[test]
    fn pure_embedding_conversion_blocks_gemini_task_to_openai() {
        let body = json!({
            "model": "models/gemini-embedding-001",
            "content": {
                "parts": [{"text": "alpha"}]
            },
            "taskType": "RETRIEVAL_QUERY"
        });

        let error = convert_request_pure("gemini:embedding", "openai:embedding", &body)
            .expect_err("OpenAI embeddings have no task field");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. } if field == "task"
        ));
    }

    #[test]
    fn pure_embedding_conversion_parses_aliyun_text_source_to_openai() {
        let body = json!({
            "model": "qwen3-vl-embedding",
            "input": {
                "contents": [
                    {"text": "alpha"},
                    {"text": "beta"}
                ]
            },
            "parameters": {
                "dimension": 1024
            }
        });

        let converted =
            convert_request_pure("aliyun:multimodal_embedding", "openai:embedding", &body)
                .expect("Aliyun text embedding source should parse")
                .value;

        assert_eq!(converted["model"], "qwen3-vl-embedding");
        assert_eq!(converted["input"], json!(["alpha", "beta"]));
        assert_eq!(converted["dimensions"], 1024);
    }

    #[test]
    fn pure_embedding_conversion_blocks_token_input_to_gemini() {
        let body = json!({
            "model": "text-embedding-3-small",
            "input": [1, 2, 3]
        });

        let error = convert_request_pure("openai:embedding", "gemini:embedding", &body)
            .expect_err("Gemini cannot receive token-array embedding input");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. } if field == "input"
        ));
    }

    #[test]
    fn pure_embedding_conversion_blocks_openai_only_fields_to_doubao() {
        let body = json!({
            "model": "text-embedding-3-small",
            "input": "alpha",
            "encoding_format": "base64"
        });

        let error = convert_request_pure("openai:embedding", "doubao:embedding", &body)
            .expect_err("Doubao cannot carry OpenAI encoding_format");

        assert!(matches!(
            error,
            super::FormatError::LossyConversionBlocked { ref field, .. }
                if field == "encoding_format"
        ));
    }

    #[test]
    fn pure_embedding_conversion_blocks_unknown_provider_fields_cross_format() {
        let body = json!({
            "model": "text-embedding-3-small",
            "input": "alpha",
            "unknown_vendor_field": true
        });

        let error = convert_request_pure("openai:embedding", "jina:embedding", &body)
            .expect_err("unknown provider fields cannot be dropped cross-format");

        assert!(matches!(
            error,
            super::FormatError::UnsupportedField { ref field, .. }
                if field == "embedding.extensions"
        ));
    }

    #[test]
    fn pure_rerank_conversion_blocks_unknown_provider_fields_cross_format() {
        let body = json!({
            "model": "rerank-model",
            "query": "rust",
            "documents": ["rust book"],
            "unknown_vendor_field": true
        });

        let error = convert_request_pure("openai:rerank", "jina:rerank", &body)
            .expect_err("unknown rerank provider fields cannot be dropped cross-format");

        assert!(matches!(
            error,
            super::FormatError::UnsupportedField { ref field, .. }
                if field == "rerank.extensions"
        ));
    }

    #[test]
    fn aliyun_embedding_conversion_rejects_token_arrays() {
        let body = json!({
            "model": "text-embedding-3-small",
            "input": [1, 2, 3]
        });

        assert!(convert_request(
            "openai:embedding",
            "aliyun:multimodal_embedding",
            &body,
            &FormatContext::default().with_mapped_model("qwen3-vl-embedding"),
        )
        .is_err());
    }

    #[test]
    fn multimodal_embedding_conversion_is_aliyun_only() {
        let body = json!({
            "model": "qwen3-vl-embedding",
            "input": [
                {"text": "white running shoes"},
                {"image": "https://example.com/shoe.png"}
            ]
        });
        let ctx = FormatContext::default().with_mapped_model("qwen3-vl-embedding");

        assert!(convert_request("openai:embedding", "openai:embedding", &body, &ctx).is_err());
        assert!(convert_request("openai:embedding", "jina:embedding", &body, &ctx).is_err());
        assert!(convert_request("openai:embedding", "gemini:embedding", &body, &ctx).is_err());
        assert!(convert_request("openai:embedding", "doubao:embedding", &body, &ctx).is_err());
        assert!(convert_request(
            "openai:embedding",
            "aliyun:multimodal_embedding",
            &body,
            &ctx
        )
        .is_ok());
    }

    #[test]
    fn parses_aliyun_embedding_response_to_openai_shape() {
        let body = json!({
            "output": {
                "embeddings": [
                    {
                        "index": 0,
                        "embedding": [0.1, 0.2, 0.3],
                        "type": "fused"
                    }
                ]
            },
            "usage": {
                "input_tokens": 432,
                "input_tokens_details": {
                    "image_tokens": 402,
                    "text_tokens": 30
                },
                "output_tokens": 1,
                "total_tokens": 433
            },
            "request_id": "aliyun-request-1"
        });

        let canonical =
            crate::protocol::canonical::from_embedding_to_canonical_response(&body, "aliyun")
                .expect("aliyun embedding response should parse");
        let emitted =
            crate::protocol::canonical::canonical_to_embedding_response(&canonical, "openai")
                .expect("openai embedding response should emit");

        assert_eq!(emitted["request_id"], "aliyun-request-1");
        assert_eq!(emitted["data"][0]["embedding"], json!([0.1, 0.2, 0.3]));
        assert_eq!(emitted["data"][0]["type"], "fused");
        assert_eq!(emitted["usage"]["prompt_tokens"], 432);
        assert_eq!(emitted["usage"]["completion_tokens"], 1);
        assert_eq!(emitted["usage"]["total_tokens"], 433);
    }

    #[test]
    fn embedding_registry_parses_gemini_and_doubao_sources() {
        let gemini_body = json!({
            "model": "gemini-embedding-001",
            "content": {"parts": [{"text": "alpha"}]}
        });
        let doubao_body = json!({
            "model": "doubao-embedding",
            "input": ["alpha"]
        });
        let ctx = FormatContext::default();

        let gemini = convert_request("gemini:embedding", "openai:embedding", &gemini_body, &ctx)
            .expect("Gemini embedding source should parse");
        assert_eq!(gemini["model"], "gemini-embedding-001");
        assert_eq!(gemini["input"], "alpha");

        let doubao = convert_request("doubao:embedding", "openai:embedding", &doubao_body, &ctx)
            .expect("Doubao embedding source should parse");
        assert_eq!(doubao["model"], "doubao-embedding");
        assert_eq!(doubao["input"], json!(["alpha"]));
    }

    #[test]
    fn embedding_registry_rejects_chat_payload_for_embedding_format() {
        let body = json!({
            "model": "gpt-5",
            "messages": [{"role": "user", "content": "hello"}]
        });
        let ctx = FormatContext::default();

        assert!(convert_request("openai:embedding", "jina:embedding", &body, &ctx).is_err());
    }

    #[test]
    fn converts_openai_rerank_to_jina_without_chat_fields() {
        let body = json!({
            "model": "rerank-source",
            "query": "best document",
            "documents": ["alpha", {"text": "beta"}],
            "top_n": 1,
            "return_documents": true
        });
        let ctx = FormatContext::default().with_mapped_model("jina-reranker-v2-base-multilingual");

        let converted = convert_request("openai:rerank", "jina:rerank", &body, &ctx)
            .expect("rerank request conversion should succeed");

        assert_eq!(converted["model"], "jina-reranker-v2-base-multilingual");
        assert_eq!(converted["query"], "best document");
        assert_eq!(converted["documents"], json!(["alpha", {"text": "beta"}]));
        assert_eq!(converted["top_n"], 1);
        assert_eq!(converted["return_documents"], true);
        assert!(converted.get("messages").is_none());
    }

    #[test]
    fn rerank_registry_rejects_invalid_payloads() {
        let ctx = FormatContext::default();
        for body in [
            json!({"model": "rerank", "documents": ["alpha"]}),
            json!({"model": "rerank", "query": "q", "documents": []}),
            json!({"model": "rerank", "query": "q", "documents": [""]}),
            json!({"model": "rerank", "query": "q", "documents": ["alpha"], "top_n": 0}),
        ] {
            assert!(convert_request("openai:rerank", "jina:rerank", &body, &ctx).is_err());
        }
    }

    #[test]
    fn field_coverage_matrix_covers_all_documented_provider_schema_fields() {
        let definitions = include_str!("../../../../../docs/api/provider-interface-definitions.md");
        let matrix = include_str!("../../../../../docs/api/format-field-coverage-matrix.md");
        let documented = parse_documented_schema_fields(definitions);
        let covered = parse_field_coverage_matrix_fields(matrix);

        let missing = documented
            .difference(&covered)
            .take(20)
            .cloned()
            .collect::<Vec<_>>();
        let extra = covered
            .difference(&documented)
            .take(20)
            .cloned()
            .collect::<Vec<_>>();

        assert!(
            missing.is_empty(),
            "field coverage matrix is missing documented schema fields: {missing:?}"
        );
        assert!(
            extra.is_empty(),
            "field coverage matrix contains fields not present in provider definitions: {extra:?}"
        );
        assert!(
            matrix.contains(&format!(
                "Total covered schema fields: {}.",
                documented.len()
            )),
            "field coverage matrix total must match provider-interface-definitions.md"
        );
        assert_field_coverage_statuses_are_explicit(matrix);
    }

    #[test]
    fn request_root_field_whitelists_cover_documented_generation_request_schemas() {
        let definitions = include_str!("../../../../../docs/api/provider-interface-definitions.md");
        let documented = parse_documented_schema_fields(definitions);

        for (format, provider, schema) in [
            (
                FormatId::OpenAiChat,
                "OpenAI",
                "CreateChatCompletionRequest",
            ),
            (FormatId::OpenAiResponses, "OpenAI", "CreateResponse"),
            (
                FormatId::OpenAiResponsesCompact,
                "OpenAI",
                "CompactResponseMethodPublicBody",
            ),
            (
                FormatId::ClaudeMessages,
                "Claude",
                "MessageCreateParamsBase",
            ),
            (
                FormatId::GeminiGenerateContent,
                "Gemini",
                "GenerateContentRequest",
            ),
        ] {
            let missing = documented
                .iter()
                .filter(|field| field.provider == provider && field.schema == schema)
                .filter(|field| {
                    !super::standard_request_root_field_is_audited(format, &field.field)
                })
                .map(|field| field.field.clone())
                .collect::<Vec<_>>();
            assert!(
                missing.is_empty(),
                "{provider} `{schema}` has root fields missing from runtime audit whitelist: {missing:?}"
            );
        }
    }

    #[test]
    fn format_conversion_audit_has_no_unresolved_field_coverage_markers() {
        let audit = include_str!("../../../../../docs/api/format-conversion-audit.md");
        for forbidden in [
            "strict audit pending",
            "Nested per-field",
            "field-by-field decision pending",
            "is still pending",
            "coverage exists, but strict audit is pending",
        ] {
            assert!(
                !audit.contains(forbidden),
                "format conversion audit still contains unresolved marker: {forbidden}"
            );
        }
    }

    #[test]
    fn registry_does_not_call_wire_specific_canonical_functions_directly() {
        let implementation = include_str!("registry.rs")
            .split("#[cfg(test)]")
            .next()
            .expect("registry implementation should be readable");
        for forbidden in [
            "canonical_to_openai",
            "canonical_to_claude",
            "canonical_to_gemini",
            "from_openai_chat_to_canonical",
            "from_openai_responses_to_canonical",
            "from_claude_to_canonical",
            "from_gemini_to_canonical",
        ] {
            assert!(
                !implementation.contains(forbidden),
                "registry should dispatch through formats::<provider>::<surface> adapters, found {forbidden}"
            );
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
    struct DocumentedSchemaField {
        provider: String,
        schema: String,
        field: String,
    }

    fn parse_documented_schema_fields(
        source: &str,
    ) -> std::collections::BTreeSet<DocumentedSchemaField> {
        let mut fields = std::collections::BTreeSet::new();
        let mut provider: Option<&str> = None;
        let mut schema: Option<String> = None;

        for line in source.lines() {
            if line.starts_with("## ") {
                provider = if line.contains("OpenAI Schema") {
                    Some("OpenAI")
                } else if line.contains("Claude / Anthropic TypeScript") {
                    Some("Claude")
                } else if line.contains("Gemini Schema") {
                    Some("Gemini")
                } else {
                    None
                };
                schema = None;
                continue;
            }
            let Some(active_provider) = provider else {
                continue;
            };
            if let Some(schema_name) = markdown_code_heading(line) {
                schema = Some(schema_name);
                continue;
            }
            let Some(active_schema) = schema.as_ref() else {
                continue;
            };
            if !line.starts_with("| `") {
                continue;
            }
            let cells = split_markdown_row(line);
            if cells.len() < 4 || !matches!(cells[2].as_str(), "是" | "否") {
                continue;
            }
            fields.insert(DocumentedSchemaField {
                provider: active_provider.to_string(),
                schema: active_schema.clone(),
                field: strip_markdown_code(&cells[1]),
            });
        }

        fields
    }

    fn parse_field_coverage_matrix_fields(
        matrix: &str,
    ) -> std::collections::BTreeSet<DocumentedSchemaField> {
        let mut fields = std::collections::BTreeSet::new();
        for line in matrix.lines() {
            if !line.starts_with("| ") {
                continue;
            }
            let cells = split_markdown_row(line);
            if cells.len() < 10 || !matches!(cells[1].as_str(), "OpenAI" | "Claude" | "Gemini") {
                continue;
            }
            fields.insert(DocumentedSchemaField {
                provider: cells[1].to_string(),
                schema: strip_markdown_code(&cells[2]),
                field: strip_markdown_code(&cells[3]),
            });
        }
        fields
    }

    fn assert_field_coverage_statuses_are_explicit(matrix: &str) {
        const VALID_STATUSES: &[&str] = &[
            "native",
            "mapped",
            "mapped/lossy-blocked",
            "extension-preserved",
            "unaudited",
            "unsupported",
            "invalid-enum",
            "lossy-blocked",
            "not-in-conversion-surface",
        ];

        for line in matrix.lines() {
            if !line.starts_with("| ") {
                continue;
            }
            let cells = split_markdown_row(line);
            if cells.len() < 10 || !matches!(cells[1].as_str(), "OpenAI" | "Claude" | "Gemini") {
                continue;
            }
            for index in [7, 8, 9] {
                assert!(
                    VALID_STATUSES.contains(&cells[index].as_str()),
                    "field coverage matrix has invalid status `{}` in row `{line}`",
                    cells[index]
                );
            }
        }
    }

    fn markdown_code_heading(line: &str) -> Option<String> {
        line.strip_prefix("### `")
            .and_then(|rest| rest.split_once('`'))
            .map(|(value, _)| value.to_string())
    }

    fn strip_markdown_code(value: &str) -> String {
        value
            .trim()
            .strip_prefix('`')
            .and_then(|value| value.strip_suffix('`'))
            .unwrap_or_else(|| value.trim())
            .replace("\\|", "|")
    }

    fn split_markdown_row(line: &str) -> Vec<String> {
        let mut cells = Vec::new();
        let mut current = String::new();
        let mut escaped = false;
        for ch in line.chars() {
            if ch == '|' && !escaped {
                cells.push(current.trim().to_string());
                current.clear();
            } else {
                current.push(ch);
            }
            escaped = ch == '\\' && !escaped;
            if escaped && ch != '\\' {
                escaped = false;
            }
        }
        cells.push(current.trim().to_string());
        cells
    }
}

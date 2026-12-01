//! Observations of the actual request sent to a provider. This does not execute
//! conversion again, infer an upstream refusal, or copy user content into logs.
use serde_json::Value;

use crate::{
    CanonicalContentBlock, CanonicalRequest, CanonicalRole, ConversionReport, FormatId,
    RequestConversionAction, RequestConversionRule,
};

pub const MAX_REQUEST_CONVERSION_ACTIONS: usize = 16;

/// Compare supported source and emitted wire shapes. Provider/body-rule edits are
/// observations too: the report deliberately does not attribute them to a retry.
/// Unknown private envelopes are omitted rather than guessed.
pub fn request_conversion_report_for_emitted_body(
    source_format: &str,
    target_format: &str,
    body: &Value,
    emitted: &Value,
) -> Option<ConversionReport> {
    let mut source = generation_format(source_format)?;
    let target = generation_format(target_format)?;
    if source == FormatId::OpenAiChat {
        if body.get("messages").is_none() && body.get("input").is_some() {
            source = FormatId::OpenAiResponses;
        } else if super::shared::standard_normalize::is_claude_messages_shaped_body_on_openai_chat_endpoint(body) {
            source = FormatId::ClaudeMessages;
        }
    }
    let body = if source == FormatId::GeminiGenerateContent
        && body.get("contents").is_none()
        && body.pointer("/request/contents").is_some()
    {
        &body["request"]
    } else {
        body
    };
    let emitted = if target == FormatId::GeminiGenerateContent
        && emitted.get("contents").is_none()
        && emitted.pointer("/request/contents").is_some()
    {
        &emitted["request"]
    } else {
        emitted
    };
    let has_messages = match target {
        FormatId::OpenAiChat | FormatId::ClaudeMessages => emitted.get("messages").is_some(),
        FormatId::GeminiGenerateContent => emitted.get("contents").is_some(),
        _ => emitted.get("input").is_some(),
    };
    if !has_messages {
        return None;
    }
    let before = super::registry::parse_request_pure(source.as_str(), body).ok()?;
    let after = super::registry::parse_request_pure(target.as_str(), emitted).ok()?;
    let mut report = ConversionReport::new(source.as_str(), target.as_str());
    let mut record = |rule, count: usize| {
        if count > 0 && report.actions.len() < MAX_REQUEST_CONVERSION_ACTIONS {
            report.actions.push(RequestConversionAction {
                rule,
                count: count.min(65_535) as u32,
                lossy: true,
            });
        }
    };
    record(
        RequestConversionRule::CustomToolsAsFunctions,
        custom_tools_as_function_count(&before, &after, target),
    );
    if matches!(
        source,
        FormatId::OpenAiChat | FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && matches!(
        target,
        FormatId::ClaudeMessages | FormatId::GeminiGenerateContent
    ) {
        record(
            RequestConversionRule::RefusalAsText,
            refusal_as_text_count(&before, &after, target),
        );
    }
    if matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) {
        record(
            RequestConversionRule::CodexBackendFieldsOmitted,
            crate::provider_compat::codex_backend::backend_field_count(body).saturating_sub(
                crate::provider_compat::codex_backend::backend_field_count(emitted),
            ),
        );
    }
    if source != FormatId::OpenAiChat && target == FormatId::OpenAiChat {
        record(
            RequestConversionRule::ChatHistoryReasoningScoped,
            thinking_history_components(&before)
                .saturating_sub(thinking_history_components(&after)),
        );
    }
    if source != target
        && before.generation.n.is_some_and(|n| n > 1)
        && after.generation.n.unwrap_or(1) == 1
    {
        record(RequestConversionRule::SingleAnswer, 1);
    }
    if source != target && after.response_format.is_none() {
        if let Some(format) = before
            .response_format
            .as_ref()
            .filter(|format| format.format_type == "json_value")
        {
            if let Some(instruction) =
                crate::protocol::canonical::canonical_response_format_instruction(format)
            {
                if after
                    .instructions
                    .iter()
                    .any(|item| item.text.contains(&instruction))
                {
                    record(RequestConversionRule::JsonValueAsInstruction, 1);
                }
            }
        }
    }
    let mut roots = 0;
    let mut unions = 0;
    let mut strict = 0;
    let mut required = 0;
    for original in &before.tools {
        let Some(actual) = after.tools.iter().find(|tool| tool.name == original.name) else {
            continue;
        };
        strict += usize::from(original.strict != Some(false) && actual.strict == Some(false));
        if source != target {
            if let (Some(original), Some(actual)) = (&original.parameters, &actual.parameters) {
                let steps = schema_adaptation_steps(original, actual);
                roots += usize::from(steps & 1 != 0);
                unions += usize::from(steps & 2 != 0);
                required += usize::from(steps & 4 != 0);
            }
        }
    }
    if source == target {
        (roots, unions, required) =
            native_schema_adaptation_counts(source.as_str(), body, emitted).unwrap_or_default();
    }
    record(RequestConversionRule::ToolSchemaRootFolded, roots);
    record(RequestConversionRule::ToolSchemaOneOfRelaxed, unions);
    record(RequestConversionRule::ToolStrictRelaxed, strict);
    if before
        .generation
        .stop_sequences
        .as_ref()
        .is_some_and(|values| !values.is_empty())
        && after
            .generation
            .stop_sequences
            .as_ref()
            .is_none_or(Vec::is_empty)
    {
        record(RequestConversionRule::StopSequencesOmitted, 1);
    }
    if source == FormatId::ClaudeMessages && target == FormatId::ClaudeMessages {
        let system_turns = |body: &Value| {
            body.get("messages")
                .and_then(Value::as_array)
                .map_or(0, |messages| {
                    messages
                        .iter()
                        .filter(|message| {
                            message.get("role").and_then(Value::as_str) == Some("system")
                        })
                        .count()
                })
        };
        record(
            RequestConversionRule::SystemTurnsFolded,
            system_turns(body).saturating_sub(system_turns(emitted)),
        );
    }
    if crate::provider_compat::gemini_free_objects::has_lowered_free_objects(
        source.as_str(),
        body,
        target.as_str(),
        emitted,
    ) {
        record(RequestConversionRule::GeminiFreeObjectString, 1);
    }
    if target == FormatId::ClaudeMessages {
        if let Some(thinking) = before.thinking.as_ref() {
            let effort = crate::protocol::canonical::canonical_openai_reasoning_effort(thinking);
            let budget = thinking.budget_tokens.or_else(|| {
                effort
                    .and_then(super::openai::shared::map_openai_reasoning_effort_to_thinking_budget)
            });
            let requested = effort != Some("none")
                && (thinking.enabled || budget.is_some_and(|budget| budget > 0));
            if requested
                && emitted.pointer("/thinking/type").and_then(Value::as_str) == Some("disabled")
            {
                record(RequestConversionRule::ThinkingDisabled, 1);
            } else if requested
                && budget
                    .zip(
                        emitted
                            .pointer("/thinking/budget_tokens")
                            .and_then(Value::as_u64),
                    )
                    .is_some_and(|(requested, actual)| actual < requested)
            {
                record(RequestConversionRule::ThinkingBudgetReduced, 1);
            }
        }
        let omitted = [
            before.generation.temperature.is_some() && after.generation.temperature.is_none(),
            before.generation.top_p.is_some() && after.generation.top_p.is_none(),
            before.generation.top_k.is_some() && after.generation.top_k.is_none(),
        ]
        .into_iter()
        .filter(|omitted| *omitted)
        .count();
        record(RequestConversionRule::SamplingOmitted, omitted);
        if tool_results(&before) != tool_results(&after)
            || tool_calls(&before) != tool_calls(&after)
            || misplaced_tool_results(&before) > misplaced_tool_results(&after)
        {
            record(RequestConversionRule::ToolHistoryRepaired, 1);
        }
        if before.tools.is_empty()
            && !after.tools.is_empty()
            && emitted.pointer("/tool_choice/type").and_then(Value::as_str) == Some("none")
            && before
                .messages
                .iter()
                .flat_map(|message| &message.content)
                .any(|block| matches!(block, CanonicalContentBlock::ToolUse { .. }))
        {
            record(
                RequestConversionRule::HistoricalToolStubs,
                after.tools.len(),
            );
        }
    }
    if source != target && target == FormatId::GeminiGenerateContent {
        if let (Some(before), Some(after)) = (&before.thinking, &after.thinking) {
            let requested_budget = before.budget_tokens.or_else(|| {
                crate::protocol::canonical::canonical_openai_reasoning_effort(before)
                    .and_then(super::openai::shared::map_openai_reasoning_effort_to_gemini_budget)
            });
            if requested_budget.is_some_and(|budget| {
                after.budget_tokens.is_some_and(|actual| actual > budget)
                    || (budget == 0 && after.enabled)
            }) {
                record(RequestConversionRule::GeminiThinkingMinimum, 1);
            }
        }
    }
    if matches!(
        target,
        FormatId::ClaudeMessages | FormatId::GeminiGenerateContent
    ) {
        let reminders = before
            .messages
            .iter()
            .filter(|message| {
                matches!(
                    message.role,
                    CanonicalRole::System | CanonicalRole::Developer
                )
            })
            .filter(|message| {
                let text = message
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        CanonicalContentBlock::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                let reminder = format!("<system-reminder>\n{text}\n</system-reminder>");
                after
                    .messages
                    .iter()
                    .flat_map(|message| &message.content)
                    .any(|block| match block {
                        CanonicalContentBlock::Text { text, .. } => text.contains(&reminder),
                        _ => false,
                    })
            })
            .count();
        record(RequestConversionRule::LateInstructionReminder, reminders);
    }
    if matches!(
        source,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact
    ) && target == FormatId::OpenAiChat
        && body.get("include").is_some()
        && emitted.get("include").is_none()
    {
        record(RequestConversionRule::IncludeOmitted, 1);
    }
    if required > 0 && report.actions.len() < MAX_REQUEST_CONVERSION_ACTIONS {
        report.actions.push(RequestConversionAction {
            rule: RequestConversionRule::ToolSchemaRequiredFilled,
            count: required.min(65_535) as u32,
            lossy: false,
        });
    }
    if target == FormatId::ClaudeMessages && report.actions.len() < MAX_REQUEST_CONVERSION_ACTIONS {
        let count = crate::provider_compat::prompt_cache::automatic_cache_control_paths(
            source.as_str(),
            body,
            emitted,
        )
        .len();
        if count > 0 {
            report.actions.push(RequestConversionAction {
                rule: RequestConversionRule::ClaudeCacheBreakpoints,
                count: count as u32,
                // Cache writes and retention are an explicit target policy,
                // not a lossless rename of OpenAI's cache key.
                lossy: true,
            });
        }
    }
    Some(report)
}

/// Match the emitted text in its original turn and content-block position.
/// Claude may join known text fragments with newlines, but neither a tool
/// boundary nor a later turn can supply a missing refusal's text.
fn refusal_as_text_count(
    before: &CanonicalRequest,
    after: &CanonicalRequest,
    target: FormatId,
) -> usize {
    enum Part<'a> {
        Role(CanonicalRole),
        Text(Vec<&'a str>, usize),
        Other(&'a CanonicalContentBlock),
    }

    fn parts(request: &CanonicalRequest, project: bool) -> Vec<Part<'_>> {
        let mut parts = Vec::new();
        let mut last_role = None;
        for message in &request.messages {
            if message.content.iter().all(|block| {
                matches!(block, CanonicalContentBlock::Text { text, .. } if text.is_empty())
            }) {
                continue;
            }
            // Both target protocols carry tool results in a user turn.
            let role = if message.role == CanonicalRole::Tool {
                CanonicalRole::User
            } else {
                message.role.clone()
            };
            if last_role.as_ref() != Some(&role) {
                parts.push(Part::Role(role.clone()));
                last_role = Some(role);
            }
            for block in &message.content {
                let text = match block {
                    CanonicalContentBlock::Text { text, .. } if text.is_empty() => continue,
                    CanonicalContentBlock::Text { text, .. } => Some((text.as_str(), 0)),
                    _ if project && message.role == CanonicalRole::Assistant => {
                        crate::protocol::canonical::canonical_refusal_text(block)
                            .map(|text| (text, 1))
                    }
                    _ => None,
                };
                if let Some((text, count)) = text {
                    if let Some(Part::Text(pieces, refusals)) = parts.last_mut() {
                        pieces.push(text);
                        *refusals += count;
                    } else {
                        parts.push(Part::Text(vec![text], count));
                    }
                } else {
                    parts.push(Part::Other(block));
                }
            }
        }
        parts
    }

    fn same_boundary(left: &CanonicalContentBlock, right: &CanonicalContentBlock) -> bool {
        match (left, right) {
            (
                CanonicalContentBlock::ToolUse {
                    id: a,
                    name: an,
                    input: ai,
                    ..
                },
                CanonicalContentBlock::ToolUse {
                    id: b,
                    name: bn,
                    input: bi,
                    ..
                },
            ) => a == b && an == bn && ai == bi,
            (
                CanonicalContentBlock::ToolResult { tool_use_id: a, .. },
                CanonicalContentBlock::ToolResult { tool_use_id: b, .. },
            ) => a == b,
            _ => left == right,
        }
    }

    fn matches_text(pieces: &[&str], actual: &str, allow_newline: bool) -> bool {
        let mut offsets = vec![0];
        for (index, piece) in pieces.iter().enumerate() {
            let mut next = Vec::new();
            for offset in offsets {
                let remaining = &actual[offset..];
                if remaining.starts_with(piece) {
                    next.push(offset + piece.len());
                }
                if allow_newline
                    && index > 0
                    && remaining
                        .strip_prefix('\n')
                        .is_some_and(|rest| rest.starts_with(piece))
                {
                    next.push(offset + 1 + piece.len());
                }
            }
            next.sort_unstable();
            next.dedup();
            // Ambiguous whitespace must not make an observational report
            // expensive. Omit uncertain attribution instead of guessing.
            if next.is_empty() || next.len() > 32 {
                return false;
            }
            offsets = next;
        }
        offsets.contains(&actual.len())
    }

    let expected = parts(before, true);
    let actual = parts(after, false);
    if expected.len() != actual.len() {
        return 0;
    }
    let mut count = 0;
    for (expected, actual) in expected.iter().zip(&actual) {
        match (expected, actual) {
            (Part::Role(left), Part::Role(right)) if left == right => {}
            (Part::Other(left), Part::Other(right)) if same_boundary(left, right) => {}
            (Part::Text(pieces, refusals), Part::Text(actual, _))
                if matches_text(pieces, &actual.concat(), target == FormatId::ClaudeMessages) =>
            {
                count += refusals;
            }
            _ => return 0,
        }
    }
    count
}

/// Count declarations whose identity and string-input wrapper are both visible
/// in the final request. A dropped/custom/ambiguously named declaration is not
/// evidence that a function wrapper was sent.
fn custom_tools_as_function_count(
    before: &CanonicalRequest,
    after: &CanonicalRequest,
    target: FormatId,
) -> usize {
    use super::openai::namespace::{NamespaceToolAliases, gemini_tool_name};
    use crate::protocol::canonical::canonical_tool_is_openai_custom;
    use std::collections::BTreeMap;

    let before_aliases = NamespaceToolAliases::from_canonical_tools(&before.tools);
    let after_aliases = NamespaceToolAliases::from_canonical_tools(&after.tools);
    let mut original = BTreeMap::<String, (usize, bool)>::new();
    let mut note_original = |name: &str, custom: bool| {
        let name = if target == FormatId::GeminiGenerateContent {
            gemini_tool_name(name)
        } else {
            name.to_owned()
        };
        let (count, is_custom) = original.entry(name).or_default();
        *count += 1;
        *is_custom |= custom;
    };
    for (index, tool) in before.tools.iter().enumerate() {
        if before_aliases.is_namespace_tool(index) {
            for child in before_aliases.tools_for_source(index) {
                note_original(&child.chat_name, child.wrapped_custom);
            }
        } else {
            note_original(&tool.name, canonical_tool_is_openai_custom(tool));
        }
    }

    let mut actual = BTreeMap::<String, (usize, bool)>::new();
    let mut note_actual = |name: &str, custom: bool, schema: Option<&Value>| {
        let (count, wrapper) = actual.entry(name.to_owned()).or_default();
        *count += 1;
        *wrapper |= !custom && schema.is_some_and(custom_string_input_schema);
    };
    for (index, tool) in after.tools.iter().enumerate() {
        if after_aliases.is_namespace_tool(index) {
            for child in after_aliases.tools_for_source(index) {
                note_actual(
                    &child.chat_name,
                    child.wrapped_custom,
                    child.parameters.as_ref(),
                );
            }
        } else {
            note_actual(
                &tool.name,
                canonical_tool_is_openai_custom(tool),
                tool.parameters.as_ref(),
            );
        }
    }
    original
        .into_iter()
        .filter(|(name, (count, custom))| {
            *count == 1 && *custom && actual.get(name) == Some(&(1, true))
        })
        .count()
}

fn custom_string_input_schema(schema: &Value) -> bool {
    schema.get("type").and_then(Value::as_str) == Some("object")
        && schema.get("properties").and_then(Value::as_object).is_some_and(|properties| {
            properties.len() == 1
                && properties.get("input").and_then(|input| input.get("type"))
                    .and_then(Value::as_str) == Some("string")
        })
        && schema.get("required").and_then(Value::as_array).is_some_and(|required| {
            required.len() == 1 && required[0].as_str() == Some("input")
        })
        // Gemini's OpenAPI schema has no additionalProperties field. Its
        // omission is separate from the observable string-valued wrapper.
        && schema.get("additionalProperties").is_none_or(|value| value == false)
}

fn thinking_history_components(request: &CanonicalRequest) -> usize {
    request
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .map(|block| {
            if let CanonicalContentBlock::Thinking {
                text,
                signature,
                encrypted_content,
                ..
            } = block
            {
                usize::from(!text.is_empty())
                    + usize::from(signature.as_ref().is_some_and(|value| !value.is_empty()))
                    + usize::from(
                        encrypted_content
                            .as_ref()
                            .is_some_and(|value| !value.is_empty()),
                    )
            } else {
                0
            }
        })
        .sum()
}

/// Explain the complete observed schema with the fewest known steps. Each of
/// three bounded operations is tried at most once per path (15 paths total),
/// and unexplained edits suppress the attribution instead of producing a guess.
fn schema_adaptation_steps(original: &Value, actual: &Value) -> u8 {
    if original == actual {
        return 0;
    }
    let operations: [fn(&mut Value) -> bool; 3] = [
        crate::provider_compat::tool_schema::fold_schema_root,
        crate::provider_compat::tool_schema::one_of_as_any_of,
        crate::provider_compat::request_profile::fill_required,
    ];
    let mut pending = std::collections::VecDeque::from([(original.clone(), 0u8)]);
    while let Some((schema, steps)) = pending.pop_front() {
        for (index, operation) in operations.iter().enumerate() {
            let bit = 1 << index;
            if steps & bit != 0 {
                continue;
            }
            let mut candidate = schema.clone();
            if !operation(&mut candidate) {
                continue;
            }
            let steps = steps | bit;
            if candidate == *actual {
                return steps;
            }
            if steps != 7 {
                pending.push_back((candidate, steps));
            }
        }
    }
    0
}

/// Native declarations retain their full namespace/history identity. Compare
/// the surrounding tool shape as well as every schema so reordered or unknown
/// edits cannot be mistaken for a compatibility action on a same-named child.
fn native_schema_adaptation_counts(
    format: &str,
    original: &Value,
    actual: &Value,
) -> Option<(usize, usize, usize)> {
    fn extract(format: &str, body: &Value) -> (Value, Vec<Value>) {
        let mut body = body.clone();
        let mut schemas = Vec::new();
        crate::provider_compat::tool_schema::visit_tools_with_rules(
            format,
            &mut body,
            None,
            &mut |tool, key| {
                if let Some(schema) = tool.get_mut(key) {
                    schemas.push(std::mem::replace(schema, Value::Null));
                }
                false
            },
        );
        let mut shape = serde_json::Map::new();
        if let Some(tools) = body.get("tools") {
            shape.insert("tools".into(), tools.clone());
        }
        let history = body
            .get("input")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|item| {
                matches!(
                    item.get("type").and_then(Value::as_str),
                    Some("additional_tools" | "tool_search_output")
                )
            })
            .cloned()
            .collect();
        shape.insert("history".into(), Value::Array(history));
        (Value::Object(shape), schemas)
    }
    let (before_shape, before) = extract(format, original);
    let (after_shape, after) = extract(format, actual);
    if before_shape != after_shape || before.len() != after.len() {
        return None;
    }
    let mut counts = (0, 0, 0);
    for (original, actual) in before.iter().zip(&after) {
        let steps = schema_adaptation_steps(original, actual);
        if original != actual && steps == 0 {
            return None;
        }
        counts.0 += usize::from(steps & 1 != 0);
        counts.1 += usize::from(steps & 2 != 0);
        counts.2 += usize::from(steps & 4 != 0);
    }
    Some(counts)
}

fn generation_format(format: &str) -> Option<FormatId> {
    FormatId::parse(format).filter(|format| {
        matches!(
            format,
            FormatId::OpenAiChat
                | FormatId::OpenAiResponses
                | FormatId::OpenAiResponsesCompact
                | FormatId::ClaudeMessages
                | FormatId::GeminiGenerateContent
        )
    })
}

fn tool_results(request: &CanonicalRequest) -> Vec<&str> {
    request
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .filter_map(|block| match block {
            CanonicalContentBlock::ToolResult { tool_use_id, .. } => Some(tool_use_id.as_str()),
            _ => None,
        })
        .collect()
}

fn tool_calls(request: &CanonicalRequest) -> Vec<&str> {
    request
        .messages
        .iter()
        .flat_map(|message| &message.content)
        .filter_map(|block| match block {
            CanonicalContentBlock::ToolUse { id, .. } => Some(id.as_str()),
            _ => None,
        })
        .collect()
}

fn misplaced_tool_results(request: &CanonicalRequest) -> usize {
    request
        .messages
        .iter()
        .map(|message| {
            let mut other_content = false;
            message
                .content
                .iter()
                .filter(|block| {
                    if matches!(block, CanonicalContentBlock::ToolResult { .. }) {
                        other_content
                    } else {
                        other_content = true;
                        false
                    }
                })
                .count()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FormatContext, convert_request_with_report};
    use serde_json::json;

    #[test]
    fn round13_refusal_report_tracks_mixed_text_at_real_fragment_boundaries() {
        let source = json!({"model":"m","messages":[
            {"role":"assistant","content":"prefix","refusal":"cannot comply"},
            {"role":"user","content":"next"}
        ]});
        for target in ["claude:messages", "gemini:generate_content"] {
            let converted = convert_request_with_report(
                "openai:chat",
                target,
                &source,
                &FormatContext::default(),
            )
            .unwrap();
            let parsed =
                super::super::registry::parse_request_pure(target, &converted.value).unwrap();
            let assistants = parsed
                .messages
                .iter()
                .filter(|message| message.role == CanonicalRole::Assistant)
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
                    CanonicalContentBlock::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<String>();
            let expected = if target == "claude:messages" {
                "prefix\ncannot comply"
            } else {
                "prefixcannot comply"
            };
            assert_eq!(actual, expected, "{target}: actual protocol projection");
            let action = converted
                .report
                .actions
                .iter()
                .find(|action| action.rule == RequestConversionRule::RefusalAsText)
                .unwrap_or_else(|| {
                    panic!("{target}: mixed text/refusal projection must be audited")
                });
            assert_eq!(action.count, 1);
            assert!(action.lossy);
        }
    }

    #[test]
    fn round13_refusal_report_does_not_credit_an_existing_sentence() {
        let source = json!({"model":"m","messages":[{"role":"assistant","content":"cannot comply","refusal":"cannot comply"},{"role":"user","content":"next"}]});
        let emitted = json!({"model":"m","messages":[{"role":"assistant","content":[{"type":"text","text":"cannot comply"}]},{"role":"user","content":"next"}]});
        let report = request_conversion_report_for_emitted_body(
            "openai:chat",
            "claude:messages",
            &source,
            &emitted,
        )
        .unwrap();
        assert!(
            !report
                .actions
                .iter()
                .any(|action| action.rule == RequestConversionRule::RefusalAsText)
        );
    }

    #[test]
    fn round13_refusal_report_keeps_turn_tool_and_target_text_boundaries() {
        let cases = [
            (
                "claude:messages",
                json!({"model":"m","messages":[
                    {"role":"assistant","content":"prefix","refusal":"no"},
                    {"role":"user","content":"next"},
                    {"role":"assistant","content":"tail"}
                ]}),
                json!({"model":"m","messages":[
                    {"role":"assistant","content":"prefix"},
                    {"role":"user","content":"next"},
                    {"role":"assistant","content":"notail"}
                ]}),
            ),
            (
                "claude:messages",
                json!({"model":"m","messages":[{
                    "role":"assistant","content":"prefix","refusal":"no",
                    "tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]
                }]}),
                json!({"model":"m","messages":[{"role":"assistant","content":[
                    {"type":"text","text":"prefix"},
                    {"type":"tool_use","id":"call_1","name":"lookup","input":{}},
                    {"type":"text","text":"no"}
                ]}]}),
            ),
            (
                "gemini:generate_content",
                json!({"model":"m","messages":[{"role":"assistant","content":"prefix","refusal":"no"}]}),
                json!({"contents":[{"role":"model","parts":[{"text":"prefix\nno"}]}]}),
            ),
        ];
        for (target, source, emitted) in cases {
            let report = request_conversion_report_for_emitted_body(
                "openai:chat",
                target,
                &source,
                &emitted,
            )
            .unwrap();
            assert!(
                !report
                    .actions
                    .iter()
                    .any(|action| action.rule == RequestConversionRule::RefusalAsText),
                "{target}: a changed content boundary is not a confirmed refusal projection"
            );
        }
    }

    #[test]
    fn custom_wrapper_actions_require_unique_final_function_and_string_input_schema() {
        let schema = json!({"type":"object","properties":{"input":{"type":"string"}},"required":["input"],"additionalProperties":false});
        let source = json!({"model":"m","input":"call it","tools":[
            {"type":"custom","name":"shell","format":{"type":"text"}},
            {"type":"function","name":"ordinary","parameters":schema}
        ]});
        let emitted = json!({"model":"m","messages":[{"role":"user","content":"call it"}],"tools":[
            {"type":"function","function":{"name":"shell","parameters":schema}},
            {"type":"function","function":{"name":"ordinary","parameters":schema}}
        ]});
        let action = |source: &Value, emitted: &Value| {
            request_conversion_report_for_emitted_body(
                "openai:responses",
                "openai:chat",
                source,
                emitted,
            )
            .unwrap()
            .actions
            .into_iter()
            .find(|action| action.rule == RequestConversionRule::CustomToolsAsFunctions)
        };
        let recorded = action(&source, &emitted).unwrap();
        assert_eq!(recorded.count, 1);
        assert!(recorded.lossy);

        let mut wrong_shape = emitted.clone();
        wrong_shape["tools"][0]["function"]["parameters"]["properties"]["input"]["type"] =
            json!("number");
        assert!(action(&source, &wrong_shape).is_none());
        let mut ambiguous = source.clone();
        ambiguous["tools"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"function","name":"shell","parameters":schema}));
        assert!(action(&ambiguous, &emitted).is_none());
        let mut absent = emitted.clone();
        absent["tools"].as_array_mut().unwrap().remove(0);
        assert!(action(&source, &absent).is_none());
        assert!(
            !request_conversion_report_for_emitted_body(
                "openai:responses",
                "openai:responses",
                &source,
                &source
            )
            .unwrap()
            .actions
            .iter()
            .any(|action| action.rule == RequestConversionRule::CustomToolsAsFunctions)
        );
    }

    #[test]
    fn custom_wrapper_actions_follow_namespace_and_gemini_wire_names() {
        let schema = json!({"type":"object","properties":{"input":{"type":"string"}},"required":["input"],"additionalProperties":false});
        let source = json!({"model":"m","input":"call it","tools":[
            {"type":"namespace","name":"terminal","description":"namespace","tools":[
                {"type":"custom","name":"nested","format":{"type":"text"}}
            ]}
        ]});
        let claude = json!({"model":"m","max_tokens":64,"messages":[{"role":"user","content":"call it"}],
            "tools":[{"name":"nested","input_schema":schema}]});
        let report = request_conversion_report_for_emitted_body(
            "openai:responses",
            "claude:messages",
            &source,
            &claude,
        )
        .unwrap();
        assert_eq!(
            report
                .actions
                .iter()
                .find(|action| action.rule == RequestConversionRule::CustomToolsAsFunctions)
                .unwrap()
                .count,
            1
        );

        let source = json!({"model":"m","input":"call it","tools":[{"type":"custom","name":"shell/run","format":{"type":"text"}}]});
        let gemini = json!({"contents":[{"role":"user","parts":[{"text":"call it"}]}],"tools":[{
            "functionDeclarations":[{"name":super::super::openai::namespace::gemini_tool_name("shell/run"),"parametersJsonSchema":schema}]
        }]});
        let report = request_conversion_report_for_emitted_body(
            "openai:responses",
            "gemini:generate_content",
            &source,
            &gemini,
        )
        .unwrap();
        assert_eq!(
            report
                .actions
                .iter()
                .find(|action| action.rule == RequestConversionRule::CustomToolsAsFunctions)
                .unwrap()
                .count,
            1
        );
    }

    #[test]
    fn nameless_responses_history_is_removed_with_its_result_but_keeps_valid_calls() {
        let body = json!({"model":"gpt","input":[
            {"role":"user","content":"start"},
            {"type":"function_call","call_id":"bad","arguments":"{}"},
            {"type":"function_call","call_id":"good","name":"lookup","arguments":"{}"},
            {"type":"function_call_output","call_id":"bad","output":"discarded bad result"},
            {"type":"function_call_output","call_id":"good","output":"kept good result"},
            {"type":"function_call_output","call_id":"orphan","output":"kept orphan text"}
        ]});
        let converted = convert_request_with_report(
            "openai:responses",
            "claude:messages",
            &body,
            &FormatContext::default(),
        )
        .unwrap();
        let actual =
            super::super::registry::parse_request_pure("claude:messages", &converted.value)
                .unwrap();
        let calls: Vec<_> = actual
            .messages
            .iter()
            .flat_map(|message| &message.content)
            .filter_map(|block| match block {
                CanonicalContentBlock::ToolUse { id, name, .. } => {
                    Some((id.as_str(), name.as_str()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(calls, vec![("good", "lookup")]);
        let raw = converted.value.to_string();
        assert!(!raw.contains("discarded bad result"));
        assert!(raw.contains("kept good result"));
        assert!(raw.contains("kept orphan text"));
        assert!(
            converted
                .report
                .actions
                .iter()
                .any(|action| action.rule == RequestConversionRule::ToolHistoryRepaired)
        );
        assert!(
            crate::convert_request(
                "openai:responses",
                "claude:messages",
                &body,
                &FormatContext::default().with_strict_format_conversion(true)
            )
            .is_err()
        );
        let alone = json!({"model":"gpt","input":[{"role":"user","content":"start"},{"type":"function_call","call_id":"bad","name":" ","arguments":"{}"}]});
        let converted = convert_request_with_report(
            "openai:responses",
            "claude:messages",
            &alone,
            &FormatContext::default(),
        )
        .unwrap();
        assert!(
            converted
                .report
                .actions
                .iter()
                .any(|action| action.rule == RequestConversionRule::ToolHistoryRepaired)
        );
    }

    #[test]
    fn runtime_reports_only_observed_actions_without_request_content() {
        let body = json!({"model":"gpt", "n":2, "max_tokens":1000, "reasoning_effort":"high", "temperature":0.5,"top_p":0.9,
            "messages":[{"role":"user","content":"secret prompt"}, {"role":"assistant","tool_calls":[{"id":"bad id","type":"function","function":{"name":"lookup","arguments":"{}"}}]}, {"role":"developer","content":"secret late rule"}]});
        let converted = convert_request_with_report(
            "openai:chat",
            "claude:messages",
            &body,
            &FormatContext::default().with_mapped_model("claude-sonnet-4"),
        )
        .unwrap();
        let rules: Vec<_> = converted
            .report
            .actions
            .iter()
            .map(|action| action.rule)
            .collect();
        for rule in [
            RequestConversionRule::SingleAnswer,
            RequestConversionRule::ThinkingDisabled,
            RequestConversionRule::SamplingOmitted,
            RequestConversionRule::LateInstructionReminder,
            RequestConversionRule::ToolHistoryRepaired,
            RequestConversionRule::HistoricalToolStubs,
        ] {
            assert!(rules.contains(&rule), "missing {rule:?}: {rules:?}");
        }
        let serialized = serde_json::to_string(&converted.report).unwrap();
        assert!(!serialized.contains("secret"));
        let unchanged = request_conversion_report_for_emitted_body(
            "claude:messages",
            "claude:messages",
            &converted.value,
            &converted.value,
        )
        .unwrap();
        assert!(unchanged.actions.is_empty());
    }

    #[test]
    fn detects_budget_reduction_and_preserves_native_candidates() {
        let body = json!({"model":"gpt", "n":2,"max_tokens":5000,"reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]});
        let converted = convert_request_with_report(
            "openai:chat",
            "claude:messages",
            &body,
            &FormatContext::default().with_mapped_model("claude-sonnet-4"),
        )
        .unwrap();
        assert!(
            converted
                .report
                .actions
                .iter()
                .any(|action| action.rule == RequestConversionRule::ThinkingBudgetReduced)
        );
        assert!(
            request_conversion_report_for_emitted_body("openai:chat", "openai:chat", &body, &body)
                .unwrap()
                .actions
                .is_empty()
        );
    }

    #[test]
    fn observes_actual_private_gemini_body_and_responses_three_hop() {
        let body = json!({"model":"gpt", "input":[{"role":"assistant","content":"old"},{"role":"developer","content":"late"}]});
        let chat = crate::convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default(),
        )
        .unwrap();
        let gemini = crate::convert_request(
            "openai:chat",
            "gemini:generate_content",
            &chat,
            &FormatContext::default(),
        )
        .unwrap();
        let report = request_conversion_report_for_emitted_body(
            "openai:responses",
            "gemini:generate_content",
            &body,
            &json!({"request":gemini}),
        )
        .unwrap();
        assert!(
            report
                .actions
                .iter()
                .any(|action| action.rule == RequestConversionRule::LateInstructionReminder)
        );
    }

    #[test]
    fn restricted_free_objects_report_actual_lowering_and_respect_strict_and_operator_rules() {
        let body = json!({"model":"gpt","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"data":{"type":"object","additionalProperties":true}}}}}]});
        let build = |provider: &str, model: &str, strict, rules: Option<&Value>| {
            crate::formats::shared::standard_matrix::build_standard_request_body_with_model_directives_and_request_headers_and_reasoning_replay_policy(
                &body,"openai:chat",model,provider,"gemini:generate_content","",false,rules,None,None,false,
                crate::OpenAiResponsesReasoningReplayPolicy::OpenAiItemIds,strict)
        };
        let actual = build("antigravity", "gemini-2.5-pro", false, None).unwrap();
        assert_eq!(
            actual["tools"][0]["functionDeclarations"][0]["parameters"]["properties"]["data"]["type"],
            "string"
        );
        let report = request_conversion_report_for_emitted_body(
            "openai:chat",
            "gemini:generate_content",
            &body,
            &actual,
        )
        .unwrap();
        assert!(
            report
                .actions
                .iter()
                .any(|action| action.rule == RequestConversionRule::GeminiFreeObjectString)
        );
        assert!(build("antigravity", "gemini-2.5-pro", true, None).is_none());
        let ordinary = build("gemini", "gemini-2.5-pro", false, None).unwrap();
        assert_eq!(
            ordinary["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["properties"]["data"]
                ["type"],
            "object"
        );
        let private = request_conversion_report_for_emitted_body(
            "gemini:generate_content",
            "gemini:generate_content",
            &json!({"request":ordinary}),
            &json!({"request":actual}),
        )
        .unwrap();
        assert!(
            private
                .actions
                .iter()
                .any(|action| action.rule == RequestConversionRule::GeminiFreeObjectString)
        );
        assert!(
            !request_conversion_report_for_emitted_body(
                "openai:chat",
                "gemini:generate_content",
                &body,
                &ordinary
            )
            .unwrap()
            .actions
            .iter()
            .any(|action| action.rule == RequestConversionRule::GeminiFreeObjectString)
        );
        let rules = json!([{"action":"set","path":"tools","value":ordinary["tools"]}]);
        let operator = build("antigravity", "gemini-2.5-pro", true, Some(&rules)).unwrap();
        assert_eq!(operator["tools"], ordinary["tools"]);
        let claude = build("antigravity", "claude-sonnet-4", false, None).unwrap();
        assert_eq!(
            claude["tools"][0]["functionDeclarations"][0]["parameters"]["properties"]["data"]["type"],
            "object"
        );
    }
    #[test]
    fn native_schema_report_counts_namespace_and_history_without_cross_pairing() {
        let function = json!({"type":"function","name":"lookup","parameters":{"type":"object"}});
        let namespace = json!({"type":"namespace","name":"catalog","description":"Catalog tools","tools":[function]});
        let original = json!({"tools":[namespace],"input":[
            {"type":"additional_tools","role":"developer","tools":[namespace]},
            {"type":"tool_search_output","call_id":"search","tools":[function]}
        ]});
        let mut emitted = original.clone();
        for path in [
            "/tools/0/tools/0/parameters",
            "/input/0/tools/0/tools/0/parameters",
            "/input/1/tools/0/parameters",
        ] {
            emitted.pointer_mut(path).unwrap()["required"] = json!([]);
        }
        let report = request_conversion_report_for_emitted_body(
            "openai:responses",
            "openai:responses",
            &original,
            &emitted,
        )
        .unwrap();
        assert_eq!(report.actions.len(), 1);
        assert_eq!(
            report.actions[0].rule,
            RequestConversionRule::ToolSchemaRequiredFilled
        );
        assert_eq!(report.actions[0].count, 3);
        assert!(!report.actions[0].lossy);
        emitted["tools"][0]["name"] = json!("different_namespace");
        assert!(
            request_conversion_report_for_emitted_body(
                "openai:responses",
                "openai:responses",
                &original,
                &emitted
            )
            .unwrap()
            .actions
            .is_empty()
        );
        emitted["tools"][0]["name"] = original["tools"][0]["name"].clone();
        emitted["input"][1]["tools"][0]["parameters"]["title"] = json!("unexplained change");
        assert!(
            request_conversion_report_for_emitted_body(
                "openai:responses",
                "openai:responses",
                &original,
                &emitted
            )
            .unwrap()
            .actions
            .is_empty()
        );
    }

    #[test]
    fn schema_report_identifies_minimal_complete_combinations_without_guessing() {
        let schema = json!({"allOf":[{"type":"object","properties":{
            "payload":{"type":"object","properties":{"choice":{"oneOf":[{"type":"string"},{"type":"number"}]}}}
        }}]});
        let body = json!({"messages":[],"tools":[{"type":"function","function":{"name":"pick","parameters":schema}}]});
        let mut emitted = body.clone();
        emitted["tools"][0]["function"]["parameters"] = json!({"type":"object","required":[],"properties":{
            "payload":{"type":"object","required":[],"properties":{"choice":{"anyOf":[{"type":"string"},{"type":"number"}]}}}
        }});
        let report = request_conversion_report_for_emitted_body(
            "openai:chat",
            "openai:chat",
            &body,
            &emitted,
        )
        .unwrap();
        for rule in [
            RequestConversionRule::ToolSchemaRootFolded,
            RequestConversionRule::ToolSchemaOneOfRelaxed,
            RequestConversionRule::ToolSchemaRequiredFilled,
        ] {
            assert!(
                report
                    .actions
                    .iter()
                    .any(|action| action.rule == rule && action.count == 1),
                "{rule:?}: {:?}",
                report.actions
            );
        }
        assert_eq!(report.actions.len(), 3);
        assert!(
            !report
                .actions
                .iter()
                .find(|action| action.rule == RequestConversionRule::ToolSchemaRequiredFilled)
                .unwrap()
                .lossy
        );
        emitted["tools"][0]["function"]["parameters"]["title"] =
            json!("unexplained operator change");
        assert!(
            request_conversion_report_for_emitted_body(
                "openai:chat",
                "openai:chat",
                &body,
                &emitted
            )
            .unwrap()
            .actions
            .is_empty()
        );
        assert!(
            request_conversion_report_for_emitted_body("openai:chat", "openai:chat", &body, &body)
                .unwrap()
                .actions
                .is_empty()
        );

        let before = json!({"messages":[],"tools":[{"type":"function","function":{"name":"pick","parameters":{"oneOf":[{"type":"object","properties":{"x":{"type":"string"}}}]}}}]});
        let after = json!({"messages":[],"tools":[{"type":"function","function":{"name":"pick","parameters":{"type":"object","properties":{"x":{"type":"string"}}}}}]});
        let report = request_conversion_report_for_emitted_body(
            "openai:chat",
            "openai:chat",
            &before,
            &after,
        )
        .unwrap();
        assert_eq!(report.actions.len(), 1);
        assert_eq!(
            report.actions[0].rule,
            RequestConversionRule::ToolSchemaRootFolded
        );
    }

    #[test]
    fn xai_profile_reports_stop_loss_and_semantic_schema_completion() {
        let original = serde_json::json!({"model":"grok-test","messages":[{"role":"user","content":"private prompt"}],
            "stop":"END", "tools":[{"type":"function","function":{"name":"echo","parameters":{"type":"object"}}}]});
        let mut emitted = original.clone();
        crate::provider_compat::request_profile::finalize_request_profile(
            crate::provider_compat::request_profile::RequestProfileContext {
                format: "openai:chat",
                source_format: Some("openai:chat"),
                provider_type: "openai",
                upstream_url: "https://api.x.ai/v1/chat/completions",
                strict: false,
                body_rules: None,
                headers: &std::collections::BTreeMap::new(),
                header_rules: None,
                reasoning_carry_scope: None,
            },
            &mut emitted,
        )
        .unwrap();
        let report = super::request_conversion_report_for_emitted_body(
            "openai:chat",
            "openai:chat",
            &original,
            &emitted,
        )
        .unwrap();
        assert!(report.actions.iter().any(|action| action.rule
            == crate::RequestConversionRule::StopSequencesOmitted
            && action.lossy));
        assert!(report.actions.iter().any(|action| action.rule
            == crate::RequestConversionRule::ToolSchemaRequiredFilled
            && !action.lossy));
        assert!(
            !serde_json::to_string(&report)
                .unwrap()
                .contains("private prompt")
        );
    }
}

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::formats::gemini::generate_content::response::{
    gemini_candidate_grounding, gemini_prompt_block_reason_from_response, gemini_response_object,
};
use crate::formats::openai::namespace::gemini_original_tool_name;
use crate::formats::shared::AiSurfaceFinalizeError;
use crate::formats::shared::response::{build_generated_tool_call_id, canonicalize_tool_arguments};
use crate::formats::shared::sse::encode_json_sse;
use crate::formats::shared::stream_core::common::*;

#[cfg(test)]
#[path = "partial_args_tests.rs"]
mod partial_args_tests;

#[derive(Default)]
struct GeminiProviderToolState {
    call_id: String,
    name: String,
    arguments: String,
    thought_signature: String,
    started_emitted: bool,
}

#[derive(Default)]
struct GeminiProviderToolResultState {
    index: usize,
    content: String,
    emitted: bool,
    snapshot: Option<crate::protocol::canonical::CanonicalContentBlock>,
}

#[derive(Default)]
pub struct GeminiProviderState {
    pub(crate) observed_end: bool,
    terminal_observation_only: bool,
    observed_tool_calls: bool,
    response_id: Option<String>,
    model: Option<String>,
    started: bool,
    finished: bool,
    selected_candidate: Option<u64>,
    finish_reason: Option<String>,
    usage: Option<CanonicalUsage>,
    text_parts: String,
    grounding_parts: super::grounding::StreamParts,
    reasoning_parts: String,
    reasoning_signatures: BTreeMap<usize, String>,
    content_parts: BTreeMap<usize, CanonicalContentPart>,
    tool_calls: BTreeMap<usize, GeminiProviderToolState>,
    partial_calls: super::partial_args::PartialCalls,
    tool_results: BTreeMap<(String, Option<String>), GeminiProviderToolResultState>,
    tool_result_snapshot_bytes: usize,
    /// Last `groundingMetadata` seen. Gemini resends it cumulatively, so the
    /// newest copy is the complete one; citations are emitted once at finish,
    /// when the answer text they index into is whole.
    grounding: Option<Value>,
}

impl GeminiProviderState {
    pub(crate) fn terminal_observation() -> Self {
        Self {
            terminal_observation_only: true,
            ..Self::default()
        }
    }

    pub(crate) fn selected_candidate(&self) -> Option<u64> {
        self.selected_candidate
    }

    pub(crate) fn remap_aggregated_grounding(
        &self,
        candidate: &mut Map<String, Value>,
        parts: &[Value],
    ) {
        let key = if candidate.contains_key("groundingMetadata") {
            "groundingMetadata"
        } else {
            "grounding_metadata"
        };
        if let Some(grounding) = candidate.get_mut(key) {
            self.grounding_parts
                .remap(grounding, &self.text_parts, parts);
        }
    }

    fn identity(&self, report_context: &Value) -> (String, String) {
        resolve_identity(
            self.response_id.as_deref(),
            self.model.as_deref(),
            report_context,
            "resp-local-stream",
        )
    }

    fn ensure_started(&mut self, report_context: &Value, out: &mut Vec<CanonicalStreamFrame>) {
        if self.started {
            return;
        }
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::Start,
        });
        self.started = true;
    }

    /// Turn the grounding metadata collected over the stream into citations.
    ///
    /// Resolve each original Part's UTF-8 range against the emitted text only
    /// after all of its deltas are available.
    fn push_citations_frame(&mut self, id: &str, model: &str, out: &mut Vec<CanonicalStreamFrame>) {
        let Some(grounding) = self.grounding.take() else {
            return;
        };
        let citations = self.grounding_parts.citations(&grounding, &self.text_parts);
        if citations.is_empty() {
            return;
        }
        out.push(CanonicalStreamFrame {
            id: id.to_string(),
            model: model.to_string(),
            event: CanonicalStreamEvent::Citations(citations),
        });
    }

    fn unknown_frame(&self, report_context: &Value, payload: Value) -> CanonicalStreamFrame {
        let (id, model) = self.identity(report_context);
        CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::UnknownEvent(payload),
        }
    }

    pub fn push_line(
        &mut self,
        report_context: &Value,
        line: Vec<u8>,
    ) -> Result<Vec<CanonicalStreamFrame>, AiSurfaceFinalizeError> {
        let Some(value) = decode_json_data_line(&line) else {
            return Ok(Vec::new());
        };
        let Some(raw_event_object) = value.as_object() else {
            return Ok(Vec::new());
        };
        if let Some(id) = raw_event_object
            .get("responseId")
            .or_else(|| raw_event_object.get("response_id"))
            .and_then(Value::as_str)
        {
            self.response_id = Some(id.to_string());
        }
        let event_object = gemini_response_object(raw_event_object);
        if let Some(id) = event_object
            .get("responseId")
            .or_else(|| event_object.get("response_id"))
            .and_then(Value::as_str)
        {
            self.response_id = Some(id.to_string());
        }
        if let Some(version) = event_object
            .get("modelVersion")
            .or_else(|| event_object.get("model_version"))
            .and_then(Value::as_str)
        {
            self.model = Some(version.to_string());
        }

        let mut out = Vec::new();
        let usage_metadata = event_object
            .get("usageMetadata")
            .or_else(|| event_object.get("usage_metadata"));
        let usage_update = canonical_usage_from_gemini_usage(usage_metadata);
        if let Some(usage) = &usage_update {
            self.usage = Some(usage.clone());
        }
        if gemini_prompt_block_reason_from_response(&value).is_some() {
            self.partial_calls.ensure_closed()?;
            self.observed_end = true;
            self.ensure_started(report_context, &mut out);
            self.finish_reason = Some("content_filter".to_string());
            self.finished = true;
            let (id, model) = self.identity(report_context);
            out.push(CanonicalStreamFrame {
                id,
                model,
                event: CanonicalStreamEvent::Finish {
                    finish_reason: self.finish_reason.clone(),
                    usage: self.usage.clone(),
                },
            });
            return Ok(out);
        }
        let Some(candidates) = event_object.get("candidates").and_then(Value::as_array) else {
            if usage_update.is_some() {
                if self.finished && self.finish_reason.is_some() {
                    let (id, model) = self.identity(report_context);
                    out.push(CanonicalStreamFrame {
                        id,
                        model,
                        event: CanonicalStreamEvent::Finish {
                            finish_reason: self.finish_reason.clone(),
                            usage: self.usage.clone(),
                        },
                    });
                }
                return Ok(out);
            }
            out.push(self.unknown_frame(report_context, value.clone()));
            return Ok(out);
        };

        if candidates.is_empty()
            && usage_update.is_some()
            && self.finished
            && self.finish_reason.is_some()
        {
            let (id, model) = self.identity(report_context);
            out.push(CanonicalStreamFrame {
                id,
                model,
                event: CanonicalStreamEvent::Finish {
                    finish_reason: self.finish_reason.clone(),
                    usage: self.usage.clone(),
                },
            });
        }
        for (position, candidate) in candidates.iter().enumerate() {
            let Some(candidate_object) = candidate.as_object() else {
                continue;
            };
            let parts = candidate_object
                .get("content")
                .and_then(|content| content.get("parts"))
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let terminal_reason = candidate_object
                .get("finishReason")
                .or_else(|| candidate_object.get("finish_reason"))
                .and_then(Value::as_str)
                .filter(|reason| !reason.trim().is_empty());
            if self.selected_candidate.is_none() && parts.is_empty() && terminal_reason.is_none() {
                continue;
            }
            let index = match candidate_object.get("index") {
                None | Some(Value::Null) => position as u64,
                Some(index) => {
                    let Some(index) = index.as_u64().or_else(|| index.as_str()?.parse().ok())
                    else {
                        continue;
                    };
                    index
                }
            };
            if let Some(selected) = self.selected_candidate {
                if selected != index {
                    continue;
                }
            } else {
                // Cross-format streams have one answer. Keep its identity even
                // if later chunks reorder the alternatives; native bytes and
                // JSON response outputs do not pass through this projection.
                self.selected_candidate = Some(index);
            }
            let (response_id, response_model) = self.identity(report_context);
            let terminal_error = gemini_stream_terminal_error_payload(
                candidate_object,
                response_id.as_str(),
                response_model.as_str(),
                usage_metadata,
            );
            if !self.terminal_observation_only {
                if let Some(grounding) = gemini_candidate_grounding(candidate_object) {
                    self.grounding = Some(grounding.clone());
                }
            }
            // A terminal or usage update need not carry a content object.
            if !parts.is_empty() {
                self.ensure_started(report_context, &mut out);
            }
            let (id, model) = self.identity(report_context);
            for (index, part) in parts.iter().enumerate() {
                if !self.terminal_observation_only {
                    self.grounding_parts
                        .observe(index, part, self.text_parts.len());
                }
                let Some(part_object) = part.as_object() else {
                    self.partial_calls.ensure_closed()?;
                    continue;
                };
                if part_object
                    .get("functionCall")
                    .or_else(|| part_object.get("function_call"))
                    .is_none()
                {
                    self.partial_calls.ensure_closed()?;
                }
                let reasoning_signature = if self.terminal_observation_only {
                    None
                } else {
                    part_object
                        .get("thoughtSignature")
                        .or_else(|| part_object.get("thought_signature"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(ToOwned::to_owned)
                };
                if let Some(text) = render_gemini_part_as_text(part_object) {
                    if self.terminal_observation_only {
                        continue;
                    }
                    let is_reasoning = part_object
                        .get("thought")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    // GenerateContent parts are deltas. Equal chunks and chunks
                    // sharing a prefix are still distinct output, not snapshots.
                    if is_reasoning {
                        self.reasoning_parts.clone_from(&text);
                    } else {
                        self.text_parts.push_str(&text);
                    }
                    if !text.is_empty() {
                        out.push(CanonicalStreamFrame {
                            id: id.clone(),
                            model: model.clone(),
                            event: if is_reasoning {
                                CanonicalStreamEvent::ReasoningDelta(text)
                            } else {
                                CanonicalStreamEvent::TextDelta(text)
                            },
                        });
                    }
                    if let Some(signature) = reasoning_signature.as_ref() {
                        if is_reasoning {
                            let previous_signature =
                                self.reasoning_signatures.entry(index).or_default();
                            if previous_signature.as_str() != signature.as_str() {
                                *previous_signature = signature.clone();
                                out.push(CanonicalStreamFrame {
                                    id: id.clone(),
                                    model: model.clone(),
                                    event: CanonicalStreamEvent::ReasoningSignature(
                                        signature.clone(),
                                    ),
                                });
                            }
                        } else {
                            out.push(CanonicalStreamFrame {
                                id: id.clone(),
                                model: model.clone(),
                                event: CanonicalStreamEvent::TextSignature(signature.clone()),
                            });
                        }
                    }
                    continue;
                }
                if let Some(function_response) = part_object
                    .get("functionResponse")
                    .or_else(|| part_object.get("function_response"))
                    .and_then(Value::as_object)
                {
                    if self.terminal_observation_only {
                        continue;
                    }
                    let tool_use_id = ["id", "call_id", "callId"]
                        .iter()
                        .find_map(|field| {
                            function_response
                                .get(*field)
                                .and_then(Value::as_str)
                                .map(str::trim)
                                .filter(|value| !value.is_empty())
                        })
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| build_generated_tool_call_id(index));
                    let name = function_response
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(|name| gemini_original_tool_name(name, report_context));
                    let mut block =
                        crate::protocol::canonical::gemini_part_to_canonical_block(part, index)
                            .ok_or_else(|| {
                                AiSurfaceFinalizeError::new(
                                    "invalid Gemini function response media",
                                )
                            })?;
                    let crate::protocol::canonical::CanonicalContentBlock::ToolResult {
                        tool_use_id: block_id,
                        name: block_name,
                        content_text,
                        is_error,
                        ..
                    } = &mut block
                    else {
                        return Err(AiSurfaceFinalizeError::new(
                            "invalid Gemini function response",
                        ));
                    };
                    *block_id = tool_use_id.clone();
                    *block_name = name.clone();
                    let content = content_text.clone().unwrap_or_default();
                    let typed = *is_error
                        || function_response
                            .get("parts")
                            .and_then(Value::as_array)
                            .is_some_and(|parts| !parts.is_empty());
                    let identity = (tool_use_id.clone(), name.clone());
                    let next_index = self.tool_results.len();
                    if !self.tool_results.contains_key(&identity) && next_index >= 1024 {
                        return Err(AiSurfaceFinalizeError::new("too many Gemini tool results"));
                    }
                    let state = self.tool_results.entry(identity).or_insert_with(|| {
                        GeminiProviderToolResultState {
                            index: next_index,
                            ..Default::default()
                        }
                    });
                    let index = state.index;
                    if let Some(previous) = &state.snapshot {
                        if previous == &block {
                            continue;
                        }
                        return Err(AiSurfaceFinalizeError::new(
                            "Gemini tool result changed after its complete snapshot was emitted",
                        ));
                    }
                    if typed {
                        if state.emitted {
                            return Err(AiSurfaceFinalizeError::new(
                                "Gemini tool result gained media or error semantics after text was emitted",
                            ));
                        }
                        let snapshot_bytes = serde_json::to_vec(&block)
                            .map_err(|_| {
                                AiSurfaceFinalizeError::new("invalid Gemini tool result snapshot")
                            })?
                            .len();
                        let total_bytes = self
                            .tool_result_snapshot_bytes
                            .saturating_add(snapshot_bytes);
                        if snapshot_bytes > 16 * 1024 * 1024 || total_bytes > 64 * 1024 * 1024 {
                            return Err(AiSurfaceFinalizeError::new(
                                "Gemini tool result snapshots exceed the conversion buffer limit",
                            ));
                        }
                        self.tool_result_snapshot_bytes = total_bytes;
                        state.snapshot = Some(block.clone());
                        state.emitted = true;
                        out.push(CanonicalStreamFrame {
                            id: id.clone(),
                            model: model.clone(),
                            event: CanonicalStreamEvent::ToolResultSnapshot {
                                index,
                                block: Box::new(block),
                            },
                        });
                        continue;
                    }
                    let delta = if !state.emitted {
                        content.clone()
                    } else if content.starts_with(&state.content) {
                        content[state.content.len()..].to_string()
                    } else if state.content == content {
                        String::new()
                    } else {
                        content.clone()
                    };
                    if !delta.is_empty() || !state.emitted {
                        state.emitted = true;
                        state.content.push_str(&delta);
                        out.push(CanonicalStreamFrame {
                            id: id.clone(),
                            model: model.clone(),
                            event: CanonicalStreamEvent::ToolResultDelta {
                                index,
                                tool_use_id,
                                name,
                                content: delta,
                            },
                        });
                    }
                    continue;
                }
                let Some(function_call) = part_object
                    .get("functionCall")
                    .or_else(|| part_object.get("function_call"))
                    .and_then(Value::as_object)
                else {
                    if let Some(content_part) = canonical_content_part_from_gemini_part(part_object)
                    {
                        if self.terminal_observation_only {
                            continue;
                        }
                        let should_emit = self
                            .content_parts
                            .get(&index)
                            .map(|existing| existing != &content_part)
                            .unwrap_or(true);
                        if should_emit {
                            self.content_parts.insert(index, content_part.clone());
                            out.push(CanonicalStreamFrame {
                                id: id.clone(),
                                model: model.clone(),
                                event: CanonicalStreamEvent::ContentPart(content_part),
                            });
                        }
                    } else {
                        out.push(
                            self.unknown_frame(report_context, Value::Object(part_object.clone())),
                        );
                    }
                    continue;
                };
                self.partial_calls
                    .validate_part(part_object, function_call)?;
                let normalized_call;
                let (function_call, reasoning_signature) = match self.partial_calls.push(
                    function_call,
                    part_object
                        .get("thoughtSignature")
                        .or_else(|| part_object.get("thought_signature"))
                        .and_then(Value::as_str),
                )? {
                    super::partial_args::Progress::Ordinary => (function_call, reasoning_signature),
                    super::partial_args::Progress::Pending => continue,
                    super::partial_args::Progress::Complete { call, signature } => {
                        normalized_call = call;
                        (&normalized_call, signature)
                    }
                };
                if self.terminal_observation_only {
                    self.observed_tool_calls = true;
                    continue;
                }
                // Ordinary snapshots and explicitly completed partial calls are
                // independent, so calls arriving in separate chunks all
                // sit at parts[0]. Key calls by arrival order, not part position.
                // Ids cannot disambiguate: they are optional, and the Antigravity
                // envelope synthesizes per-chunk ids that repeat across chunks.
                let index = self.tool_calls.len();
                let tool_state = self.tool_calls.entry(index).or_default();
                tool_state.call_id = function_call
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or(tool_state.call_id.as_str())
                    .to_string();
                if let Some(name) = function_call.get("name").and_then(Value::as_str) {
                    tool_state.name = gemini_original_tool_name(name, report_context);
                }
                if let Some(signature) = reasoning_signature {
                    if tool_state.thought_signature != signature {
                        tool_state.thought_signature = signature.clone();
                        out.push(CanonicalStreamFrame {
                            id: id.clone(),
                            model: model.clone(),
                            event: CanonicalStreamEvent::ToolCallSignature { index, signature },
                        });
                    }
                }
                if !tool_state.started_emitted {
                    out.push(CanonicalStreamFrame {
                        id: id.clone(),
                        model: model.clone(),
                        event: CanonicalStreamEvent::ToolCallStart {
                            index,
                            call_id: if tool_state.call_id.is_empty() {
                                build_generated_tool_call_id(index)
                            } else {
                                tool_state.call_id.clone()
                            },
                            name: if tool_state.name.is_empty() {
                                "unknown".to_string()
                            } else {
                                tool_state.name.clone()
                            },
                        },
                    });
                    tool_state.started_emitted = true;
                }
                let mut input = function_call
                    .get("args")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                crate::provider_compat::gemini_free_objects::restore_gemini_tool_input(
                    &tool_state.name,
                    &mut input,
                    report_context,
                );
                let arguments = canonicalize_tool_arguments(Some(input));
                let delta = if arguments.starts_with(&tool_state.arguments) {
                    arguments[tool_state.arguments.len()..].to_string()
                } else if tool_state.arguments == arguments {
                    String::new()
                } else {
                    arguments.clone()
                };
                tool_state.arguments = arguments;
                if !delta.is_empty() {
                    out.push(CanonicalStreamFrame {
                        id: id.clone(),
                        model: model.clone(),
                        event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                            index,
                            arguments: delta,
                        },
                    });
                }
            }
            if terminal_reason.is_some() {
                self.partial_calls.ensure_closed()?;
                self.observed_end = true;
            }
            if let Some(payload) = terminal_error {
                out.push(self.unknown_frame(report_context, payload));
                self.finished = true;
                continue;
            }
            if let Some(finish_reason) = terminal_reason {
                self.ensure_started(report_context, &mut out);
                let has_tool_calls = self.observed_tool_calls || !self.tool_calls.is_empty();
                let mut finish_reason =
                    normalize_openai_finish_reason(map_gemini_stream_finish_reason(finish_reason));
                if has_tool_calls && finish_reason.as_deref().is_none_or(|value| value == "stop") {
                    finish_reason = Some("tool_calls".to_string());
                }
                self.push_citations_frame(&id, &model, &mut out);
                self.finish_reason = finish_reason.clone();
                out.push(CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::Finish {
                        finish_reason,
                        usage: self.usage.clone(),
                    },
                });
                self.finished = true;
            }
        }

        Ok(out)
    }

    pub fn finish(
        &mut self,
        report_context: &Value,
    ) -> Result<Vec<CanonicalStreamFrame>, AiSurfaceFinalizeError> {
        self.partial_calls.ensure_closed()?;
        if !self.started || self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        let (id, model) = self.identity(report_context);
        let mut out = Vec::new();
        self.push_citations_frame(&id, &model, &mut out);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::Finish {
                finish_reason: None,
                usage: self.usage.clone(),
            },
        });
        Ok(out)
    }
}

pub(crate) fn is_gemini_failure_reason(value: &str) -> bool {
    matches!(
        value,
        "MALFORMED_FUNCTION_CALL"
            | "UNEXPECTED_TOOL_CALL"
            | "TOO_MANY_TOOL_CALLS"
            | "MISSING_THOUGHT_SIGNATURE"
            | "MALFORMED_RESPONSE"
    )
}

fn gemini_stream_terminal_error_payload(
    candidate: &Map<String, Value>,
    response_id: &str,
    model: &str,
    usage_metadata: Option<&Value>,
) -> Option<Value> {
    let finish_reason = candidate
        .get("finishReason")
        .or_else(|| candidate.get("finish_reason"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| is_gemini_failure_reason(value))?;
    let message = candidate
        .get("finishMessage")
        .or_else(|| candidate.get("finish_message"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("Gemini stream ended with {finish_reason}"));

    let mut response = json!({
        "id": response_id,
        "object": "response",
        "model": model,
        "status": "failed",
        "error": {
            "type": "upstream_gemini_finish_error",
            "code": finish_reason,
            "message": message,
            "upstream_status": 200
        }
    });
    if let Some(usage) = canonical_usage_from_gemini_usage(usage_metadata)
        .map(|usage| openai_responses_usage_from_usage(&usage))
    {
        response["usage"] = usage;
    }

    Some(json!({
        "type": "response.failed",
        "response": response
    }))
}

fn map_gemini_stream_finish_reason(value: &str) -> Option<&str> {
    match value {
        "STOP" => Some("stop"),
        "MAX_TOKENS" => Some("length"),
        "SAFETY"
        | "RECITATION"
        | "LANGUAGE"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "IMAGE_SAFETY"
        | "IMAGE_PROHIBITED_CONTENT"
        | "IMAGE_RECITATION" => Some("content_filter"),
        other => Some(other),
    }
}

#[derive(Default)]
struct GeminiClientToolState {
    call_id: String,
    name: String,
    arguments: String,
    thought_signature: String,
    emitted: bool,
}

pub struct GeminiClientEmitter {
    response_id: Option<String>,
    model: Option<String>,
    finished: bool,
    tool_calls: BTreeMap<usize, GeminiClientToolState>,
    include_thoughts: bool,
    allow_thought_signatures: bool,
}

impl Default for GeminiClientEmitter {
    fn default() -> Self {
        Self {
            response_id: None,
            model: None,
            finished: false,
            tool_calls: BTreeMap::new(),
            include_thoughts: true,
            allow_thought_signatures: true,
        }
    }
}

impl GeminiClientEmitter {
    pub fn with_report_context(report_context: &Value) -> Self {
        let native = report_context
            .get("provider_stream_event_api_format")
            .or_else(|| report_context.get("provider_api_format"))
            .and_then(Value::as_str)
            .is_some_and(|format| format == "gemini:generate_content");
        Self {
            include_thoughts: native
                || super::response::gemini_response_includes_thoughts(report_context),
            allow_thought_signatures: crate::provider_compat::gemini_signature::is_gemini_route(
                report_context
                    .get("provider_stream_event_api_format")
                    .or_else(|| report_context.get("provider_api_format"))
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                report_context
                    .get("mapped_model")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                report_context
                    .get("provider_type")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                report_context
                    .get("upstream_url")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            ),
            ..Self::default()
        }
    }

    fn update_identity(&mut self, frame: &CanonicalStreamFrame) {
        self.response_id = Some(frame.id.clone());
        self.model = Some(frame.model.clone());
    }

    fn emit_candidate(
        &self,
        parts: Vec<Value>,
        finish_reason: Option<&str>,
        usage: Option<CanonicalUsage>,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut candidate = Map::new();
        candidate.insert(
            "content".to_string(),
            json!({
                "role": "model",
                "parts": parts,
            }),
        );
        candidate.insert("index".to_string(), Value::from(0_u64));
        if let Some(finish_reason) = finish_reason {
            candidate.insert(
                "finishReason".to_string(),
                Value::String(map_openai_finish_reason_to_gemini(Some(finish_reason)).to_string()),
            );
        }
        let mut response = Map::new();
        response.insert(
            "responseId".to_string(),
            Value::String(
                self.response_id
                    .clone()
                    .unwrap_or_else(|| "resp-local-stream".to_string()),
            ),
        );
        response.insert(
            "modelVersion".to_string(),
            Value::String(self.model.clone().unwrap_or_else(|| "unknown".to_string())),
        );
        response.insert(
            "candidates".to_string(),
            Value::Array(vec![Value::Object(candidate)]),
        );
        if let Some(usage) = usage {
            response.insert(
                "usageMetadata".to_string(),
                gemini_usage_metadata_from_usage(&usage),
            );
        }
        encode_json_sse(None, &Value::Object(response))
    }

    fn flush_pending_tool_calls(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = Vec::new();
        let mut pending = Vec::new();
        for (index, tool_call) in &mut self.tool_calls {
            if tool_call.emitted {
                continue;
            }
            let args_value = parse_json_arguments_value(&tool_call.arguments)
                .unwrap_or_else(|| Value::Object(Map::new()));
            tool_call.emitted = true;
            let mut part = json!({
                "functionCall": {
                    "id": if tool_call.call_id.is_empty() {
                        build_generated_tool_call_id(*index)
                    } else {
                        tool_call.call_id.clone()
                    },
                    "name": if tool_call.name.is_empty() {
                        "unknown".to_string()
                    } else {
                        tool_call.name.clone()
                    },
                    "args": args_value,
                }
            });
            if !tool_call.thought_signature.is_empty() {
                part["thoughtSignature"] = Value::String(tool_call.thought_signature.clone());
            }
            pending.push(part);
        }
        for part in pending {
            out.extend(self.emit_candidate(vec![part], None, None)?);
        }
        Ok(out)
    }

    pub fn emit(&mut self, frame: CanonicalStreamFrame) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        self.update_identity(&frame);
        match frame.event {
            CanonicalStreamEvent::Start => Ok(Vec::new()),
            CanonicalStreamEvent::RefusalDelta(_) => Err(AiSurfaceFinalizeError::new(
                "Gemini cannot natively encode a refusal content field; runtime projection is required",
            )),
            CanonicalStreamEvent::TextDelta(text) => {
                self.emit_candidate(vec![json!({ "text": text })], None, None)
            }
            CanonicalStreamEvent::TextSignature(signature) => self.emit_candidate(
                vec![json!({"text": "", "thoughtSignature": signature})],
                None,
                None,
            ),
            CanonicalStreamEvent::ReasoningDelta(text) => {
                if !self.include_thoughts {
                    return Ok(Vec::new());
                }
                self.emit_candidate(vec![json!({ "text": text, "thought": true })], None, None)
            }
            CanonicalStreamEvent::ReasoningSignature(_)
                if !self.include_thoughts || !self.allow_thought_signatures =>
            {
                Ok(Vec::new())
            }
            CanonicalStreamEvent::ReasoningSignature(signature) => self.emit_candidate(
                vec![json!({
                    "text": "",
                    "thought": true,
                    "thoughtSignature": signature,
                })],
                None,
                None,
            ),
            CanonicalStreamEvent::ContentPart(part) => self.emit_candidate(
                vec![gemini_part_from_canonical_content_part(part)],
                None,
                None,
            ),
            CanonicalStreamEvent::AudioOutput { audio, format } => {
                let parts = crate::formats::openai::chat::audio::gemini_audio_parts(
                    &audio,
                    format.as_deref(),
                )?;
                self.emit_candidate(parts, None, None)
            }
            CanonicalStreamEvent::ImageGenerationCall { item, .. } => {
                let Some(part) = content_part_from_openai_image_generation_item(&item) else {
                    return Ok(Vec::new());
                };
                self.emit_candidate(
                    vec![gemini_part_from_canonical_content_part(part)],
                    None,
                    None,
                )
            }
            CanonicalStreamEvent::OpenAiResponsesOutputItem { .. } => {
                Err(AiSurfaceFinalizeError::new(
                    "OpenAI Responses output items cannot be converted losslessly to Gemini GenerateContent",
                ))
            }
            CanonicalStreamEvent::ToolCallStart {
                index,
                call_id,
                name,
            } => {
                let state = self.tool_calls.entry(index).or_default();
                state.call_id = call_id;
                state.name = name;
                Ok(Vec::new())
            }
            CanonicalStreamEvent::ToolCallSignature { index, signature } => {
                self.tool_calls.entry(index).or_default().thought_signature = signature;
                Ok(Vec::new())
            }
            CanonicalStreamEvent::ToolCallArgumentsDelta { index, arguments } => {
                let emitted_part = {
                    let state = self.tool_calls.entry(index).or_default();
                    state.arguments.push_str(&arguments);
                    if state.emitted {
                        None
                    } else {
                        let args_value = parse_json_arguments_value(&state.arguments);
                        args_value.map(|args_value| {
                            state.emitted = true;
                            let mut part = json!({
                                "functionCall": {
                                    "id": if state.call_id.is_empty() {
                                        build_generated_tool_call_id(index)
                                    } else {
                                        state.call_id.clone()
                                    },
                                    "name": if state.name.is_empty() {
                                        "unknown".to_string()
                                    } else {
                                        state.name.clone()
                                    },
                                    "args": args_value,
                                }
                            });
                            if !state.thought_signature.is_empty() {
                                part["thoughtSignature"] =
                                    Value::String(state.thought_signature.clone());
                            }
                            part
                        })
                    }
                };
                let Some(part) = emitted_part else {
                    return Ok(Vec::new());
                };
                self.emit_candidate(vec![part], None, None)
            }
            CanonicalStreamEvent::ToolResultDelta {
                tool_use_id,
                name,
                content,
                ..
            } => self.emit_candidate(
                vec![gemini_function_response_part(tool_use_id, name, content)],
                None,
                None,
            ),
            CanonicalStreamEvent::ToolResultSnapshot { block, .. } => {
                let crate::protocol::canonical::CanonicalContentBlock::ToolResult {
                    tool_use_id,
                    name,
                    output,
                    content_text,
                    is_error,
                    extensions,
                } = *block
                else {
                    return Err(AiSurfaceFinalizeError::new(
                        "invalid typed tool result snapshot",
                    ));
                };
                let response =
                    crate::protocol::canonical::canonical_tool_result_to_gemini_function_response(
                        &tool_use_id,
                        name.as_deref().unwrap_or(&tool_use_id),
                        output.as_ref(),
                        content_text.as_deref(),
                        is_error,
                        &extensions,
                    )
                    .ok_or_else(|| {
                        AiSurfaceFinalizeError::new(
                            "Gemini cannot represent this tool result media",
                        )
                    })?;
                self.emit_candidate(vec![json!({"functionResponse":response})], None, None)
            }
            // Native Gemini bytes retain groundingMetadata in passthrough.
            // Other providers' URL citations have no reliable reverse mapping
            // to Gemini source chunks and original Part byte ranges.
            CanonicalStreamEvent::Citations(_) => Err(AiSurfaceFinalizeError::new(
                "Gemini cannot represent foreign source citations as native grounding",
            )),
            CanonicalStreamEvent::ClaudeCitation { .. } => Err(AiSurfaceFinalizeError::new(
                "Gemini cannot represent a native Claude citation without an answer span",
            )),
            CanonicalStreamEvent::UnknownEvent(_) => Ok(Vec::new()),
            CanonicalStreamEvent::Finish {
                finish_reason,
                usage,
            } => {
                if self.finished {
                    return Ok(Vec::new());
                }
                let mut out = self.flush_pending_tool_calls()?;
                out.extend(self.emit_candidate(vec![], finish_reason.as_deref(), usage)?);
                self.finished = true;
                Ok(out)
            }
            CanonicalStreamEvent::ReasoningSummaryDone => Ok(Vec::new()),
        }
    }

    pub fn finish(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if self.finished {
            return Ok(Vec::new());
        }
        let out = self.flush_pending_tool_calls()?;
        self.finished = true;
        Ok(out)
    }
}

fn gemini_function_response_part(
    tool_use_id: String,
    name: Option<String>,
    content: String,
) -> Value {
    json!({
        "functionResponse": {
            "id": tool_use_id,
            "name": name
                .filter(|value| !value.trim().is_empty())
                .unwrap_or_else(|| "unknown".to_string()),
            "response": gemini_function_response_value(&content),
        }
    })
}

fn gemini_function_response_value(content: &str) -> Value {
    if content.trim().is_empty() {
        return Value::Object(Map::new());
    }
    match serde_json::from_str::<Value>(content) {
        Ok(Value::Object(map)) => Value::Object(map),
        Ok(value) => json!({ "output": value }),
        Err(_) => json!({ "output": content }),
    }
}

fn render_gemini_part_as_text(part: &Map<String, Value>) -> Option<String> {
    if !part.contains_key("text")
        && part.keys().all(|key| {
            matches!(
                key.as_str(),
                "thoughtSignature" | "thought_signature" | "thought"
            )
        })
        && part
            .get("thoughtSignature")
            .or_else(|| part.get("thought_signature"))
            .and_then(Value::as_str)
            .is_some_and(|signature| !signature.is_empty())
    {
        return Some(String::new());
    }
    if let Some(text) = part.get("text").and_then(Value::as_str) {
        return Some(text.to_string());
    }
    if let Some(code) = part.get("executableCode").and_then(Value::as_object) {
        let language = code
            .get("language")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let source = code.get("code").and_then(Value::as_str).unwrap_or_default();
        return Some(format!("```{language}\n{source}\n```"));
    }
    if let Some(result) = part.get("codeExecutionResult").and_then(Value::as_object) {
        let output = result
            .get("output")
            .and_then(Value::as_str)
            .unwrap_or_default();
        return Some(format!("```output\n{output}\n```"));
    }
    None
}

fn canonical_content_part_from_gemini_part(
    part: &Map<String, Value>,
) -> Option<CanonicalContentPart> {
    if let Some(image_url) = extract_gemini_image_url(part) {
        return Some(CanonicalContentPart::ImageUrl(image_url));
    }
    if let Some(inline_data) = part
        .get("inlineData")
        .or_else(|| part.get("inline_data"))
        .and_then(Value::as_object)
    {
        let mime_type = inline_data
            .get("mimeType")
            .or_else(|| inline_data.get("mime_type"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())?;
        let data = inline_data
            .get("data")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())?;
        if let Some(format) = mime_type.strip_prefix("audio/") {
            return Some(CanonicalContentPart::Audio {
                data: data.to_string(),
                format: format.to_string(),
            });
        }
        return Some(CanonicalContentPart::File {
            file_data: Some(format!("data:{mime_type};base64,{data}")),
            reference: None,
            mime_type: Some(mime_type.to_string()),
            filename: None,
        });
    }
    let file_data = part
        .get("fileData")
        .or_else(|| part.get("file_data"))
        .and_then(Value::as_object)?;
    let reference = file_data
        .get("fileUri")
        .or_else(|| file_data.get("file_uri"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())?;
    Some(CanonicalContentPart::File {
        file_data: None,
        reference: Some(reference.to_string()),
        mime_type: file_data
            .get("mimeType")
            .or_else(|| file_data.get("mime_type"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        filename: None,
    })
}

fn gemini_part_from_canonical_content_part(part: CanonicalContentPart) -> Value {
    match part {
        CanonicalContentPart::ImageUrl(url) => {
            if let Some((mime_type, data)) = parse_data_url(url.as_str()) {
                json!({
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": data,
                    }
                })
            } else {
                json!({
                    "fileData": {
                        "fileUri": url.clone(),
                        "mimeType": guess_media_type_from_reference(url.as_str(), "image/jpeg"),
                    }
                })
            }
        }
        CanonicalContentPart::File {
            file_data,
            reference,
            mime_type,
            ..
        } => {
            if let Some(file_data) = file_data {
                if let Some((mime_type, data)) = parse_data_url(file_data.as_str()) {
                    json!({
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": data,
                        }
                    })
                } else {
                    json!({ "text": "[File]" })
                }
            } else if let Some(reference) = reference {
                json!({
                    "fileData": {
                        "fileUri": reference.clone(),
                        "mimeType": mime_type.unwrap_or_else(|| {
                            guess_media_type_from_reference(reference.as_str(), "application/octet-stream")
                        }),
                    }
                })
            } else {
                json!({ "text": "[File]" })
            }
        }
        CanonicalContentPart::Audio { data, format } => json!({
            "inlineData": {
                "mimeType": format!("audio/{format}"),
                "data": data,
            }
        }),
    }
}

fn extract_gemini_image_url(part: &Map<String, Value>) -> Option<String> {
    let inline_data = part
        .get("inlineData")
        .or_else(|| part.get("inline_data"))
        .and_then(Value::as_object)?;
    if !inline_data
        .get("mimeType")
        .or_else(|| inline_data.get("mime_type"))
        .and_then(Value::as_str)
        .is_some_and(|value| value.starts_with("image/"))
    {
        return None;
    }
    if let Some(data) = inline_data
        .get("data")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        let mime_type = inline_data
            .get("mimeType")
            .or_else(|| inline_data.get("mime_type"))
            .and_then(Value::as_str)
            .unwrap_or("image/jpeg");
        return Some(format!("data:{mime_type};base64,{data}"));
    }
    let file_data = part
        .get("fileData")
        .or_else(|| part.get("file_data"))
        .and_then(Value::as_object)?;
    if !file_data
        .get("mimeType")
        .or_else(|| file_data.get("mime_type"))
        .and_then(Value::as_str)
        .is_some_and(|value| value.starts_with("image/"))
    {
        return None;
    }
    file_data
        .get("fileUri")
        .or_else(|| file_data.get("file_uri"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
}

fn parse_data_url(value: &str) -> Option<(String, String)> {
    let rest = value.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime_type = meta.strip_suffix(";base64")?;
    if mime_type.trim().is_empty() || data.trim().is_empty() {
        return None;
    }
    Some((mime_type.to_string(), data.to_string()))
}

fn guess_media_type_from_reference(reference: &str, default_mime: &str) -> String {
    let normalized = reference
        .split('?')
        .next()
        .unwrap_or(reference)
        .to_ascii_lowercase();
    if normalized.ends_with(".png") {
        "image/png".to_string()
    } else if normalized.ends_with(".gif") {
        "image/gif".to_string()
    } else if normalized.ends_with(".webp") {
        "image/webp".to_string()
    } else if normalized.ends_with(".jpg") || normalized.ends_with(".jpeg") {
        "image/jpeg".to_string()
    } else if normalized.ends_with(".pdf") {
        "application/pdf".to_string()
    } else {
        default_mime.to_string()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn round14_gemini_prompt_block_is_a_native_and_translated_stream_terminal() {
        let body = json!({"responseId":"blocked-1","modelVersion":"gemini-model",
            "promptFeedback":{"blockReason":"SAFETY"},
            "usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":0,"totalTokenCount":2}});
        let wire = format!(": keep native bytes\r\ndata: {body}\r\n\r\n").into_bytes();
        let mut context = json!({"provider_api_format":"gemini:generate_content",
            "client_api_format":"gemini:generate_content","needs_conversion":false,
            "upstream_url":"https://generativelanguage.googleapis.com/v1beta/models/m:streamGenerateContent"});
        let mut observer =
            crate::formats::shared::stream_core::StreamingStandardTerminalObserver::default();
        observer
            .push_sse_event(&context, None, &body.to_string())
            .unwrap();
        let summary = observer
            .finish(&context)
            .unwrap()
            .expect("formal block has a terminal summary");
        assert!(summary.observed_finish);
        assert!(
            summary.parser_error.is_none(),
            "a prompt block is not a truncated stream"
        );
        assert_eq!(summary.finish_reason.as_deref(), Some("content_filter"));
        let usage = summary.standardized_usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (2, 0));
        let native = if let Some(mut rewriter) =
            crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
                &context,
            )) {
            let mut out = rewriter.push_chunk(&wire).unwrap();
            out.extend(rewriter.finish().unwrap());
            out
        } else {
            wire.clone()
        };
        assert_eq!(native, wire);
        context["client_api_format"] = json!("openai:chat");
        context["needs_conversion"] = json!(true);
        let mut rewriter =
            crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
                &context,
            ))
            .unwrap();
        let mut out = rewriter.push_chunk(&wire).unwrap();
        out.extend(rewriter.finish().unwrap());
        let text = String::from_utf8(out).unwrap();
        assert!(!text.contains("stream_missing_terminal_event"), "{text}");
        let events = crate::formats::shared::sse_framing::parse_sse_events(text.as_bytes())
            .unwrap()
            .into_iter()
            .filter_map(|event| serde_json::from_str::<Value>(&event.data).ok())
            .collect::<Vec<_>>();
        assert!(
            events
                .iter()
                .any(|event| event["choices"][0]["finish_reason"] == "content_filter"),
            "{text}"
        );
    }

    #[test]
    fn round14_gemini_nonterminal_prompt_feedback_does_not_hide_official_eof() {
        for feedback in [
            json!({}),
            json!({"blockReason":null}),
            json!({"blockReason":""}),
            json!({"blockReason":"BLOCK_REASON_UNSPECIFIED"}),
            json!({"blockReason":"FUTURE_REASON"}),
            json!({"safetyRatings":[{"category":"HARM_CATEGORY_HATE_SPEECH","probability":"LOW"}]}),
        ] {
            let context = json!({"provider_api_format":"gemini:generate_content",
                "client_api_format":"gemini:generate_content",
                "upstream_url":"https://generativelanguage.googleapis.com/v1beta/models/m:streamGenerateContent"});
            let body = json!({"promptFeedback":feedback});
            let mut observer =
                crate::formats::shared::stream_core::StreamingStandardTerminalObserver::default();
            observer
                .push_sse_event(&context, None, &body.to_string())
                .unwrap();
            let summary = observer.finish(&context).unwrap().unwrap();
            assert!(!summary.observed_finish, "{body}");
            assert!(
                summary
                    .parser_error
                    .as_deref()
                    .is_some_and(|error| error.contains("ended before")),
                "{body}"
            );
        }
    }

    fn round10_snake_call_record() -> serde_json::Value {
        serde_json::json!({
            "response_id":"round10_response", "model_version":"gemini-round10",
            "candidates":[{"content":{"role":"model","parts":[{"function_call":{
                "id":"round10_call", "name":"lookup",
                "args":{"business_key":1,"response_id":"business","nested":{"function_call":"literal","finish_reason":"literal"}}
            }}]},"finish_reason":"STOP"}],
            "usage_metadata":{"prompt_token_count":2,"candidates_token_count":3,"total_token_count":5}
        })
    }

    #[test]
    fn round10_gemini_snake_call_preserves_identity_business_args_terminal_and_usage() {
        let source = round10_snake_call_record();
        let context = json!({"mapped_model":"fallback"});
        let mut provider = GeminiProviderState::default();
        let frames = provider
            .push_line(&context, data_line(source.clone()))
            .unwrap();
        assert!(
            provider.observed_end,
            "snake finish_reason is a real terminal"
        );
        assert!(
            frames
                .iter()
                .all(|frame| frame.id == "round10_response" && frame.model == "gemini-round10")
        );
        assert!(frames.iter().any(|frame| matches!(&frame.event,
            CanonicalStreamEvent::ToolCallStart {call_id, name, ..} if call_id == "round10_call" && name == "lookup")));
        let arguments = frames
            .iter()
            .find_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallArgumentsDelta { arguments, .. } => Some(arguments),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(arguments).unwrap(),
            source["candidates"][0]["content"]["parts"][0]["function_call"]["args"]
        );
        let finish = frames
            .iter()
            .find_map(|frame| match &frame.event {
                CanonicalStreamEvent::Finish {
                    finish_reason,
                    usage,
                } => Some((finish_reason, usage.as_ref().unwrap())),
                _ => None,
            })
            .unwrap();
        assert_eq!(finish.0.as_deref(), Some("tool_calls"));
        assert_eq!(
            (
                finish.1.input_tokens,
                finish.1.output_tokens,
                finish.1.total_tokens
            ),
            (2, 3, 5)
        );
        assert!(provider.finish(&context).unwrap().is_empty());
        assert!(
            !frames
                .iter()
                .any(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent(_)))
        );
    }

    #[test]
    fn round10_gemini_snake_usage_only_envelope_updates_finished_stream_and_observer() {
        for observe in [false, true] {
            let mut state = if observe {
                GeminiProviderState::terminal_observation()
            } else {
                GeminiProviderState::default()
            };
            let mut start = round10_snake_call_record();
            start.as_object_mut().unwrap().remove("usage_metadata");
            let context = json!({});
            state
                .push_line(&context, data_line(json!({"response":start})))
                .unwrap();
            assert!(state.observed_end);
            let frames = state.push_line(&context, data_line(json!({"response":{
                "response_id":"round10_response","model_version":"gemini-round10",
                "usage_metadata":{"prompt_token_count":2,"candidates_token_count":3,"total_token_count":5}
            }}))).unwrap();
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].id, "round10_response");
            assert_eq!(frames[0].model, "gemini-round10");
            let CanonicalStreamEvent::Finish {
                finish_reason,
                usage: Some(usage),
            } = &frames[0].event
            else {
                panic!("usage-only envelope must update the terminal")
            };
            assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
            assert_eq!(
                (usage.input_tokens, usage.output_tokens, usage.total_tokens),
                (2, 3, 5)
            );
            if observe {
                assert_observer_has_no_content_buffers(&state);
            }
        }
    }

    #[test]
    fn round10_gemini_snake_stream_reaches_all_client_emitters_in_both_policies() {
        for client in ["openai:chat", "openai:responses", "claude:messages"] {
            for strict in [false, true] {
                let context = json!({"provider_api_format":"gemini:generate_content","client_api_format":client,
                    "needs_conversion":true,"routing_execution_policy":{"strict_format_conversion":strict}});
                let mut matrix = crate::formats::shared::stream_core::format_matrix::StreamingStandardFormatMatrix::default();
                let mut output = matrix
                    .transform_line(&context, data_line(round10_snake_call_record()))
                    .unwrap();
                output.extend(matrix.finish(&context).unwrap());
                let text = String::from_utf8(output).unwrap();
                assert!(
                    !text.contains("stream_missing_terminal_event"),
                    "{client} strict={strict}: {text}"
                );
                assert!(
                    !text.contains("unsupported_stream_event"),
                    "{client} strict={strict}: {text}"
                );
                let events = crate::formats::shared::sse_framing::parse_sse_events(text.as_bytes())
                    .unwrap()
                    .into_iter()
                    .filter_map(|event| serde_json::from_str::<Value>(&event.data).ok())
                    .collect::<Vec<_>>();
                match client {
                    "openai:chat" => {
                        let header = events
                            .iter()
                            .find_map(|event| {
                                event
                                    .pointer("/choices/0/delta/tool_calls/0")
                                    .filter(|tool| tool["function"]["name"] == "lookup")
                            })
                            .unwrap();
                        assert_eq!(header["id"], "round10_call");
                        assert!(
                            events
                                .iter()
                                .any(|event| event["choices"][0]["finish_reason"] == "tool_calls")
                        );
                        assert!(
                            events
                                .iter()
                                .any(|event| event["usage"]["prompt_tokens"] == 2
                                    && event["usage"]["completion_tokens"] == 3)
                        );
                    }
                    "openai:responses" => {
                        let completed = events
                            .iter()
                            .find(|event| event["type"] == "response.completed")
                            .unwrap();
                        assert_eq!(completed["response"]["id"], "round10_response");
                        assert_eq!(completed["response"]["output"][0]["name"], "lookup");
                        assert_eq!(
                            completed["response"]["output"][0]["call_id"],
                            "round10_call"
                        );
                        assert_eq!(completed["response"]["usage"]["input_tokens"], 2);
                        assert_eq!(completed["response"]["usage"]["output_tokens"], 3);
                    }
                    _ => {
                        let header = events
                            .iter()
                            .find(|event| {
                                event["type"] == "content_block_start"
                                    && event["content_block"]["name"] == "lookup"
                            })
                            .unwrap();
                        assert_eq!(header["content_block"]["id"], "round10_call");
                        assert!(events.iter().any(|event| event["type"] == "message_delta"
                            && event["delta"]["stop_reason"] == "tool_use"
                            && event["usage"]["output_tokens"] == 3));
                        assert!(events.iter().any(|event| event["type"] == "message_stop"));
                    }
                }
            }
        }
    }

    #[test]
    fn round10_gemini_camel_fields_keep_priority_over_conflicting_aliases() {
        let mut record = round10_snake_call_record();
        record["responseId"] = json!("camel_response");
        record["modelVersion"] = json!("camel_model");
        record["usageMetadata"] =
            json!({"promptTokenCount":7,"candidatesTokenCount":8,"totalTokenCount":15});
        record["candidates"][0]["finishReason"] = json!("MAX_TOKENS");
        record["candidates"][0]["content"]["parts"][0]["functionCall"] =
            json!({"id":"camel_call","name":"camel_tool","args":{"business_key":2}});
        let mut state = GeminiProviderState::default();
        let frames = state.push_line(&json!({}), data_line(record)).unwrap();
        assert!(state.observed_end);
        assert!(
            frames
                .iter()
                .all(|frame| frame.id == "camel_response" && frame.model == "camel_model")
        );
        assert!(frames.iter().any(|frame| matches!(&frame.event, CanonicalStreamEvent::ToolCallStart {call_id,name,..} if call_id == "camel_call" && name == "camel_tool")));
        assert!(frames.iter().any(|frame| matches!(&frame.event, CanonicalStreamEvent::Finish {finish_reason,usage:Some(usage)} if finish_reason.as_deref()==Some("length") && usage.input_tokens==7 && usage.output_tokens==8)));
    }

    #[test]
    fn round10_gemini_snake_failure_is_observed_with_identity_and_usage() {
        let record = json!({"response_id":"failed_response","model_version":"gemini-round10",
            "candidates":[{"finish_reason":"MALFORMED_FUNCTION_CALL","finish_message":"invalid call"}],
            "usage_metadata":{"prompt_token_count":2,"candidates_token_count":3,"total_token_count":5}});
        for observe in [false, true] {
            let mut state = if observe {
                GeminiProviderState::terminal_observation()
            } else {
                GeminiProviderState::default()
            };
            let frames = state
                .push_line(&json!({}), data_line(record.clone()))
                .unwrap();
            assert!(state.observed_end);
            assert!(frames.iter().any(|frame| matches!(&frame.event, CanonicalStreamEvent::UnknownEvent(payload)
                if payload["response"]["id"]=="failed_response" && payload["response"]["model"]=="gemini-round10"
                && payload["response"]["error"]["message"]=="invalid call" && payload["response"]["usage"]["input_tokens"]==2)));
        }
    }

    #[test]
    fn round9_gemini_tool_result_id_aliases_match_sync_and_stream() {
        for (identity, expected) in [
            (
                serde_json::json!({"id":"id_1","call_id":"ignored_2","callId":"ignored_3"}),
                "id_1",
            ),
            (
                serde_json::json!({"call_id":"id_2","callId":"ignored_3"}),
                "id_2",
            ),
            (serde_json::json!({"callId":"id_3"}), "id_3"),
            (
                serde_json::json!({"id":"  ","call_id":" id_4 ","callId":"ignored_3"}),
                "id_4",
            ),
        ] {
            for media in [false, true] {
                let mut response = identity.clone();
                response["name"] = "lookup".into();
                response["response"] = serde_json::json!({"ok":true});
                if media {
                    response["parts"] =
                        serde_json::json!([{"inlineData":{"mimeType":"image/png","data":"eA=="}}]);
                }
                let part = serde_json::json!({"functionResponse":response});
                let source = serde_json::json!({"responseId":"r","modelVersion":"gemini-3-pro",
                    "candidates":[{"content":{"role":"model","parts":[part.clone()]},"finishReason":"STOP"}]});
                let canonical =
                    crate::formats::gemini::generate_content::response::from_raw(&source).unwrap();
                let sync = crate::formats::claude::messages::response::to_raw(&canonical);
                assert_eq!(sync["content"][0]["tool_use_id"], expected);
                let events = round9_function_response_claude_events(part);
                let result = events
                    .iter()
                    .map(|event| &event["content_block"])
                    .find(|block| block["type"] == "tool_result")
                    .unwrap();
                assert_eq!(
                    result["tool_use_id"], expected,
                    "identity={identity}, media={media}"
                );
            }
        }
    }

    #[test]
    fn round9_gemini_tool_result_snapshot_deduplicates_and_rejects_mutation() {
        let context = serde_json::json!({"provider_api_format":"gemini:generate_content"});
        let event = |id: &str, data: &str| {
            serde_json::json!({"candidates":[{"content":{"parts":[{
                "functionResponse":{"id":id,"name":"lookup","response":{"ok":true},
                    "parts":[{"inlineData":{"mimeType":"image/png","data":data}}]}
            }]}}]})
        };
        let mut provider = super::GeminiProviderState::default();
        let first = provider
            .push_line(&context, data_line(event("a", "eA==")))
            .unwrap();
        assert_eq!(
            first
                .iter()
                .filter(|frame| matches!(
                    frame.event,
                    crate::protocol::stream::CanonicalStreamEvent::ToolResultSnapshot { .. }
                ))
                .count(),
            1
        );
        assert!(
            provider
                .push_line(&context, data_line(event("a", "eA==")))
                .unwrap()
                .is_empty()
        );
        // A separate result at parts[0] must keep its own identity.
        let second = provider
            .push_line(&context, data_line(event("b", "eQ==")))
            .unwrap();
        assert!(second.iter().any(|frame| matches!(&frame.event,
            crate::protocol::stream::CanonicalStreamEvent::ToolResultSnapshot { index:1, block }
            if matches!(block.as_ref(), crate::protocol::canonical::CanonicalContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == "b"))));
        assert!(
            provider
                .push_line(&context, data_line(event("a", "eg==")))
                .is_err()
        );
    }

    #[test]
    fn round9_gemini_isolated_error_is_typed_but_error_siblings_remain_business_json() {
        for (response, error) in [
            (serde_json::json!({"error":"failed"}), true),
            (serde_json::json!({"error":"detail","status":"ok"}), false),
        ] {
            let events =
                round9_function_response_claude_events(serde_json::json!({"functionResponse":{
                    "id":"call_1","name":"lookup","response":response
                }}));
            let result = events
                .iter()
                .map(|event| &event["content_block"])
                .find(|block| block["type"] == "tool_result")
                .unwrap();
            assert_eq!(result["is_error"].as_bool().unwrap_or(false), error);
            let text = result["content"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    result["content"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(|part| part["text"].as_str())
                        .collect()
                });
            if error {
                assert_eq!(text, "failed");
            } else {
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&text).unwrap(),
                    response
                );
            }
        }
    }

    #[test]
    fn round9_gemini_media_responses_stream_and_json_keep_the_same_output() {
        let source = serde_json::json!({"responseId":"r","modelVersion":"gemini-3-pro",
            "candidates":[{"content":{"role":"model","parts":[{"functionResponse":{
                "id":"call_1","name":"lookup","response":{"caption":"preview"},
                "parts":[{"inlineData":{"mimeType":"image/png","data":"eA=="}}]
            }}]},"finishReason":"STOP"}]});
        let context = serde_json::json!({"provider_api_format":"gemini:generate_content","client_api_format":"openai:responses","needs_conversion":true});
        let canonical =
            crate::formats::gemini::generate_content::response::from_raw(&source).unwrap();
        let sync = crate::formats::openai::responses::response::to_raw(&canonical, &context, false);
        let mut matrix = crate::formats::shared::stream_core::format_matrix::StreamingStandardFormatMatrix::default();
        let mut output = matrix.transform_line(&context, data_line(source)).unwrap();
        output.extend(matrix.finish(&context).unwrap());
        let events: Vec<serde_json::Value> =
            crate::formats::shared::sse_framing::parse_sse_events(&output)
                .unwrap()
                .into_iter()
                .filter_map(|event| serde_json::from_str(&event.data).ok())
                .collect();
        let completed = events
            .iter()
            .find(|event| event["type"] == "response.completed")
            .unwrap();
        let result = &completed["response"]["output"][0];
        assert_eq!(result["call_id"], "call_1");
        assert_eq!(result["output"], sync["output"][0]["output"]);
        assert!(
            result["output"]
                .as_array()
                .unwrap()
                .iter()
                .any(|part| part["type"] == "input_image")
        );
    }

    fn round9_function_response_claude_events(part: serde_json::Value) -> Vec<serde_json::Value> {
        let context = serde_json::json!({"provider_api_format":"gemini:generate_content",
            "client_api_format":"claude:messages","needs_conversion":true});
        let event = serde_json::json!({"responseId":"round9","modelVersion":"gemini-3-pro",
            "candidates":[{"index":0,"content":{"role":"model","parts":[part]},"finishReason":"STOP"}],
            "usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":3,"totalTokenCount":10}});
        let mut converter = crate::formats::shared::stream_core::format_matrix::StreamingStandardFormatMatrix::default();
        let mut output = converter
            .transform_line(&context, data_line(event))
            .unwrap();
        output.extend(converter.finish(&context).unwrap());
        crate::formats::shared::sse_framing::parse_sse_events(&output)
            .unwrap()
            .into_iter()
            .filter_map(|event| serde_json::from_str(&event.data).ok())
            .collect()
    }

    #[test]
    fn round9_gemini_stream_keeps_result_siblings_and_business_media_shaped_keys() {
        for business in [
            serde_json::json!({"result":{"value":1},"status":"ok","count":2}),
            serde_json::json!({"result":"text","parts":[{"inlineData":{"mimeType":"image/png","data":"business-only"}}],"inlineData":{"data":"also-business"}}),
        ] {
            let events =
                round9_function_response_claude_events(serde_json::json!({"functionResponse":{
                    "id":"call_1","name":"lookup","response":business
                }}));
            let result = events
                .iter()
                .map(|event| &event["content_block"])
                .find(|block| block["type"] == "tool_result")
                .expect("tool result block");
            let content = &result["content"];
            let text = content.as_str().map(str::to_owned).unwrap_or_else(|| {
                let content = content.as_array().expect("structured tool content");
                assert!(
                    content.iter().all(|block| block["type"] == "text"),
                    "business media-shaped JSON must not become media"
                );
                content
                    .iter()
                    .filter_map(|block| block["text"].as_str())
                    .collect::<String>()
            });
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&text).unwrap(),
                business
            );
        }
    }

    #[test]
    fn round9_gemini_stream_native_function_response_media_reaches_claude_tool_result() {
        for snake in [false, true] {
            let (function_key, inline_key, mime_key) = if snake {
                ("function_response", "inline_data", "mime_type")
            } else {
                ("functionResponse", "inlineData", "mimeType")
            };
            let mut blob = serde_json::json!({"data":"iVBORw0KGgo="});
            blob[mime_key] = "image/png".into();
            let mut media = serde_json::json!({});
            media[inline_key] = blob;
            let mut part = serde_json::json!({});
            part[function_key] = serde_json::json!({"id":"call_1","name":"lookup",
                "response":{"caption":"preview"},"parts":[media]});
            let events = round9_function_response_claude_events(part);
            let result = events
                .iter()
                .map(|event| &event["content_block"])
                .find(|block| block["type"] == "tool_result")
                .expect("tool result block");
            assert_eq!(result["tool_use_id"], "call_1");
            let content = result["content"]
                .as_array()
                .expect("media needs typed tool-result content");
            let image = content
                .iter()
                .find(|block| block["type"] == "image")
                .expect("image must not disappear");
            assert_eq!(image["source"]["type"], "base64");
            assert_eq!(image["source"]["media_type"], "image/png");
            assert_eq!(image["source"]["data"], "iVBORw0KGgo=");
            let text = content
                .iter()
                .filter_map(|block| block["text"].as_str())
                .collect::<String>();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&text).unwrap(),
                serde_json::json!({"caption":"preview"})
            );
        }
    }

    #[test]
    fn wrapped_gemini_clients_control_translated_stream_thoughts_without_changing_native_streams() {
        for (request, expected) in [
            (
                serde_json::json!({"contents":[],"generationConfig":{"thinkingConfig":{"includeThoughts":true}}}),
                true,
            ),
            (
                serde_json::json!({"contents":[],"generation_config":{"thinking_config":{"include_thoughts":true}}}),
                true,
            ),
            (
                serde_json::json!({"contents":[],"generationConfig":{"thinkingConfig":{"includeThoughts":false}}}),
                false,
            ),
            (serde_json::json!({"contents":[]}), false),
        ] {
            for native in [false, true] {
                let context = serde_json::json!({
                    "provider_api_format":if native {"gemini:generate_content"} else {"openai:chat"},
                    "client_api_format":"gemini:generate_content",
                    "original_request_body":{"project":"p","request":request}
                });
                let mut emitter = super::GeminiClientEmitter::with_report_context(&context);
                let output = emitter
                    .emit(crate::protocol::stream::CanonicalStreamFrame {
                        id: "g".into(),
                        model: "gemini".into(),
                        event: crate::protocol::stream::CanonicalStreamEvent::ReasoningDelta(
                            "thought".into(),
                        ),
                    })
                    .unwrap();
                assert_eq!(!output.is_empty(), native || expected);
            }
        }
    }

    #[test]
    fn translated_stream_hides_unrequested_thoughts_but_keeps_text_signatures_and_usage() {
        use crate::formats::shared::stream_core::common::{
            CanonicalStreamEvent, CanonicalStreamFrame, CanonicalUsage,
        };
        for include in [false, true] {
            let context = serde_json::json!({"provider_api_format":"openai:chat", "client_api_format":"gemini:generate_content",
                "original_request_body":{"generationConfig":{"thinkingConfig":{"includeThoughts":include}}}});
            let mut emitter = super::GeminiClientEmitter::with_report_context(&context);
            let mut out = Vec::new();
            for event in [
                CanonicalStreamEvent::ReasoningDelta("hidden thought".into()),
                CanonicalStreamEvent::TextDelta("answer".into()),
                CanonicalStreamEvent::TextSignature("native-text-signature".into()),
                CanonicalStreamEvent::Finish {
                    finish_reason: Some("stop".into()),
                    usage: Some(CanonicalUsage {
                        input_tokens: 2,
                        output_tokens: 7,
                        reasoning_tokens: 5,
                        ..CanonicalUsage::default()
                    }),
                },
            ] {
                out.extend(
                    emitter
                        .emit(CanonicalStreamFrame {
                            id: "g".into(),
                            model: "gemini".into(),
                            event,
                        })
                        .unwrap(),
                );
            }
            let events = String::from_utf8(out)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(
                events
                    .iter()
                    .any(|event| event["candidates"][0]["content"]["parts"][0]["thought"] == true),
                include
            );
            assert!(events.iter().any(
                |event| event["candidates"][0]["content"]["parts"][0]["thoughtSignature"]
                    == "native-text-signature"
            ));
            assert_eq!(
                events.last().unwrap()["usageMetadata"]["thoughtsTokenCount"],
                5
            );
        }
    }

    use super::*;
    use serde_json::json;

    fn data_line(value: Value) -> Vec<u8> {
        format!("data: {}\n", value).into_bytes()
    }

    #[test]
    fn gemini_provider_preserves_repeated_and_prefix_text_deltas() {
        let mut provider = GeminiProviderState::default();
        let mut text = String::new();
        let mut thought = String::new();
        for piece in ["ha", "ha", "a", "ab"] {
            let frames = provider
                .push_line(
                    &json!({}),
                    data_line(json!({"candidates": [{"content": {"parts": [
                        {"text": piece}, {"text": piece, "thought": true}
                    ]}}]})),
                )
                .unwrap();
            for frame in frames {
                match frame.event {
                    CanonicalStreamEvent::TextDelta(delta) => text.push_str(&delta),
                    CanonicalStreamEvent::ReasoningDelta(delta) => thought.push_str(&delta),
                    _ => {}
                }
            }
        }
        assert_eq!(text, "hahaaab");
        assert_eq!(thought, "hahaaab");
    }

    #[test]
    fn gemini_stream_keeps_one_candidate_across_reordered_chunks() {
        let mut provider = GeminiProviderState::default();
        let records = [
            json!({"candidates":[null, {},
                {"index":3,"content":{"parts":[{"text":"chosen"}]}},
                {"index":5,"content":{"parts":[{"text":"wrong"},{"functionCall":{"name":"wrong","args":{}}}]},"finishReason":"MAX_TOKENS"}
            ]}),
            json!({"candidates":[
                {"index":5,"content":{"parts":[{"text":"again"}]}},
                {"index":3,"content":{"parts":[{"text":" answer"}]},"finishReason":"STOP"}
            ],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":2}}),
        ];
        let mut frames = Vec::new();
        for record in records {
            frames.extend(provider.push_line(&json!({}), data_line(record)).unwrap());
        }
        frames.extend(provider.finish(&json!({})).unwrap());
        let text = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::TextDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(text, "chosen answer");
        assert!(
            !frames
                .iter()
                .any(|frame| matches!(frame.event, CanonicalStreamEvent::ToolCallStart { .. }))
        );
        let reasons = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::Finish { finish_reason, .. } => finish_reason.as_deref(),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(reasons, ["stop"]);
    }

    #[test]
    fn gemini_stream_restores_aliased_tool_and_result_names_once() {
        for name in [
            "invalid tool/name".to_string(),
            "aether_gem_e_dGVzdA".to_string(),
            format!("long/{}", "name".repeat(30)),
        ] {
            let alias = crate::formats::openai::namespace::gemini_tool_name(&name);
            let context = json!({"original_request_body": {"tools": [
                {"type":"function","function":{"name":name}}
            ]}});
            let mut provider = GeminiProviderState::default();
            let frames = provider.push_line(&context, data_line(json!({
                "candidates": [{"content": {"parts": [
                    {"functionCall":{"id":"call1","name":alias,"args":{}}},
                    {"functionResponse":{"id":"call1","name":alias,"response":{"result":"ok"}}}
                ]},"finishReason":"STOP"}]
            }))).unwrap();
            let tool_names = frames
                .iter()
                .filter_map(|frame| match &frame.event {
                    CanonicalStreamEvent::ToolCallStart { name, .. } => Some(name.as_str()),
                    CanonicalStreamEvent::ToolResultDelta { name, .. } => name.as_deref(),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(tool_names, [name.as_str(), name.as_str()]);
        }
    }

    #[test]
    fn gemini_stream_restores_adapted_free_object_tool_input() {
        let name = "invalid tool/name";
        let alias = crate::formats::openai::namespace::gemini_tool_name(name);
        for enabled in [false, true] {
            let context = json!({"gemini_free_object_schema":enabled,
                "original_request_body":{"tools":[{"type":"function","function":{"name":name,
                    "parameters":{"type":"object","properties":{"payload":{"type":"object"}}}
                }}]}
            });
            let mut provider = GeminiProviderState::default();
            let frames = provider
                .push_line(
                    &context,
                    data_line(json!({"candidates":[{"content":{"parts":[
                        {"functionCall":{"name":alias,"args":{"payload":"{\"x\":1}"}}}
                    ]}}]})),
                )
                .unwrap();
            let arguments = frames
                .into_iter()
                .find_map(|frame| match frame.event {
                    CanonicalStreamEvent::ToolCallArgumentsDelta { arguments, .. } => {
                        Some(arguments)
                    }
                    _ => None,
                })
                .unwrap();
            let input: Value = serde_json::from_str(&arguments).unwrap();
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

    fn terminal_frames(frames: Vec<CanonicalStreamFrame>) -> Vec<CanonicalStreamFrame> {
        frames
            .into_iter()
            .filter(|frame| {
                matches!(
                    frame.event,
                    CanonicalStreamEvent::Start
                        | CanonicalStreamEvent::Finish { .. }
                        | CanonicalStreamEvent::UnknownEvent(_)
                )
            })
            .collect()
    }

    fn observation_record(parts: Vec<Value>, finish_reason: Option<&str>) -> Value {
        let mut record = json!({
            "responseId": "resp_observation",
            "modelVersion": "gemini-2.5-pro",
            "candidates": [{"content": {"parts": parts}}],
            "usageMetadata": {
                "promptTokenCount": 22,
                "cachedContentTokenCount": 7,
                "candidatesTokenCount": 13,
                "thoughtsTokenCount": 5,
                "totalTokenCount": 40
            }
        });
        if let Some(finish_reason) = finish_reason {
            record["candidates"][0]["finishReason"] = json!(finish_reason);
        }
        record
    }

    fn assert_terminal_record_matches(
        normal: &mut GeminiProviderState,
        observer: &mut GeminiProviderState,
        record: Value,
    ) -> Vec<CanonicalStreamFrame> {
        let context = json!({"mapped_model": "fallback-model"});
        let expected = terminal_frames(
            normal
                .push_line(&context, data_line(record.clone()))
                .expect("normal provider parser"),
        );
        let actual = observer
            .push_line(&context, data_line(record))
            .expect("terminal provider parser");
        assert_eq!(
            actual, expected,
            "terminal frames must retain their full payloads"
        );
        actual
    }

    fn assert_observer_has_no_content_buffers(observer: &GeminiProviderState) {
        assert!(observer.text_parts.is_empty());
        assert!(observer.reasoning_parts.is_empty());
        assert!(observer.reasoning_signatures.is_empty());
        assert!(observer.content_parts.is_empty());
        assert!(observer.tool_calls.is_empty());
        assert!(observer.tool_results.is_empty());
    }

    #[test]
    fn gemini_terminal_observation_does_not_retain_long_stream_content() {
        let mut normal = GeminiProviderState::default();
        let mut observer = GeminiProviderState::terminal_observation();
        let media = "YQ==".repeat(4_096);
        for index in 0..32 {
            let text = format!("record-{index}:{}", "x".repeat(16_384));
            assert_terminal_record_matches(
                &mut normal,
                &mut observer,
                observation_record(
                    vec![
                        json!({"text": text}),
                        json!({"text": text, "thought": true, "thoughtSignature": media}),
                        json!({"functionCall": {"id": format!("call-{index}"), "name": "lookup", "args": {"value": text}}}),
                        json!({"functionResponse": {"name": "lookup", "response": {"result": text}}}),
                        json!({"inlineData": {"mimeType": "image/png", "data": media}}),
                        json!({"inline_data": {"mime_type": "audio/wav", "data": media}}),
                        json!({"inlineData": {"mimeType": "application/pdf", "data": media}}),
                    ],
                    None,
                ),
            );
            assert_observer_has_no_content_buffers(&observer);
            assert!(observer.observed_tool_calls);
        }
        assert!(!normal.text_parts.is_empty());
        assert!(!normal.reasoning_parts.is_empty());
        assert!(!normal.reasoning_signatures.is_empty());
        assert!(!normal.content_parts.is_empty());
        assert!(!normal.tool_calls.is_empty());
        assert!(
            normal
                .tool_results
                .values()
                .any(|state| state.content.len() > 16_384)
        );
        let frames = assert_terminal_record_matches(
            &mut normal,
            &mut observer,
            observation_record(Vec::new(), Some("STOP")),
        );
        assert!(frames.iter().any(|frame| matches!(
            &frame.event,
            CanonicalStreamEvent::Finish { finish_reason: Some(reason), usage: Some(usage) }
                if reason == "tool_calls" && usage.input_tokens == 22 && usage.output_tokens == 18
                    && usage.cache_read_tokens == 7 && usage.reasoning_tokens == 5 && usage.total_tokens == 40
        )));
        assert_observer_has_no_content_buffers(&observer);
    }

    #[test]
    fn gemini_terminal_observation_matches_known_and_unknown_part_classification() {
        let parts = vec![
            Value::Null,
            json!({}),
            json!({"text": ""}),
            json!({"text": 17}),
            json!({"text": "", "thought_signature": "signature"}),
            json!({"thoughtSignature": "signature"}),
            json!({"executableCode": {"language": "python", "code": "print(1)"}}),
            json!({"codeExecutionResult": {"output": "1"}}),
            json!({"functionResponse": {}}),
            json!({"function_response": {"response": ["result"]}}),
            json!({"functionCall": {}}),
            json!({"functionCall": null}),
            json!({"inlineData": {"mimeType": "image/png", "data": "YQ=="}}),
            json!({"inline_data": {"mime_type": "audio/wav", "data": "YQ=="}}),
            json!({"inlineData": {"mimeType": "application/pdf", "data": "YQ=="}}),
            json!({"inlineData": {"mimeType": "", "data": "YQ=="}}),
            json!({"inlineData": {"mimeType": "image/png", "data": ""}}),
            json!({"file_data": {"file_uri": "gs://test/file", "mime_type": "application/pdf"}}),
            json!({"fileData": {"fileUri": ""}}),
            json!({"futurePart": {"kept": true}}),
        ];
        for part in parts {
            let mut normal = GeminiProviderState::default();
            let mut observer = GeminiProviderState::terminal_observation();
            assert_terminal_record_matches(
                &mut normal,
                &mut observer,
                json!({"responseId": "outer", "response": observation_record(vec![part], Some("STOP"))}),
            );
            assert_eq!(observer.response_id.as_deref(), Some("resp_observation"));
            assert_observer_has_no_content_buffers(&observer);
        }
    }

    #[test]
    fn gemini_terminal_observation_preserves_finish_reasons_and_eof() {
        for has_tool in [false, true] {
            for reason in [
                None,
                Some("STOP"),
                Some("MAX_TOKENS"),
                Some("RECITATION"),
                Some("FUTURE_REASON"),
            ] {
                let mut normal = GeminiProviderState::default();
                let mut observer = GeminiProviderState::terminal_observation();
                let part = if has_tool {
                    json!({"functionCall": {"name": "lookup", "args": {"query": "test"}}})
                } else {
                    json!({"text": "partial output"})
                };
                assert_terminal_record_matches(
                    &mut normal,
                    &mut observer,
                    observation_record(vec![part], None),
                );
                if let Some(reason) = reason {
                    assert_terminal_record_matches(
                        &mut normal,
                        &mut observer,
                        observation_record(Vec::new(), Some(reason)),
                    );
                }
                let context = json!({});
                assert_eq!(
                    observer.finish(&context).expect("observer EOF"),
                    terminal_frames(normal.finish(&context).expect("normal EOF"))
                );
                assert!(
                    observer
                        .finish(&context)
                        .expect("idempotent EOF")
                        .is_empty()
                );
                assert_observer_has_no_content_buffers(&observer);
            }
        }
    }

    #[test]
    fn gemini_terminal_observation_preserves_failure_payloads_with_usage() {
        for reason in [
            "MALFORMED_FUNCTION_CALL",
            "UNEXPECTED_TOOL_CALL",
            "TOO_MANY_TOOL_CALLS",
            "MISSING_THOUGHT_SIGNATURE",
            "MALFORMED_RESPONSE",
        ] {
            for content in [
                Value::Null,
                json!({}),
                json!({"parts": []}),
                json!({"parts": [{"text": ""}]}),
            ] {
                let mut normal = GeminiProviderState::default();
                let mut observer = GeminiProviderState::terminal_observation();
                let mut record = observation_record(Vec::new(), Some(reason));
                record["candidates"][0]["content"] = content;
                record["candidates"][0]["finishMessage"] = json!("provider failure details");
                let frames = assert_terminal_record_matches(&mut normal, &mut observer, record);
                assert!(frames.iter().any(|frame| matches!(
                    &frame.event,
                    CanonicalStreamEvent::UnknownEvent(payload)
                        if payload["response"]["error"]["code"] == reason
                            && payload["response"]["error"]["message"] == "provider failure details"
                            && payload["response"]["usage"]["input_tokens"] == 22
                )));
                assert!(observer.finish(&json!({})).expect("failed EOF").is_empty());
                assert_observer_has_no_content_buffers(&observer);
            }
        }
    }

    #[test]
    fn gemini_provider_state_emits_unknown_events_for_unknown_parts() {
        let mut state = GeminiProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "responseId": "resp_unknown_123",
                    "modelVersion": "gemini-2.5-pro",
                    "candidates": [{
                        "index": 0,
                        "content": {
                            "parts": [
                                {
                                    "futurePart": {
                                        "kept": true
                                    }
                                }
                            ]
                        }
                    }]
                })),
            )
            .expect("unknown part should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::UnknownEvent(ref payload)
                if payload.get("futurePart").is_some()
        )));
    }

    #[test]
    fn gemini_provider_state_parses_thoughts_code_and_content_filter_finish() {
        let mut state = GeminiProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "responseId": "resp_123",
                    "modelVersion": "gemini-2.5-pro",
                    "candidates": [{
                        "index": 0,
                        "finishReason": "RECITATION",
                        "content": {
                            "parts": [
                                { "text": "reason", "thought": true, "thoughtSignature": "sig_123" },
                                { "executableCode": { "language": "python", "code": "print(1)" } }
                            ]
                        }
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 5,
                        "cachedContentTokenCount": 4,
                        "candidatesTokenCount": 2,
                        "thoughtsTokenCount": 4,
                        "totalTokenCount": 11
                    }
                })),
            )
            .expect("chunk should parse");

        assert!(matches!(frames[0].event, CanonicalStreamEvent::Start));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ReasoningDelta(ref text) if text == "reason"
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ReasoningSignature(ref signature) if signature == "sig_123"
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::TextDelta(ref text) if text == "```python\nprint(1)\n```"
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::Finish { ref finish_reason, .. }
                if finish_reason.as_deref() == Some("content_filter")
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::Finish {
                usage: Some(CanonicalUsage {
                    input_tokens: 5,
                    input_tokens_include_cache: true,
                    output_tokens: 6,
                    cache_read_tokens: 4,
                    reasoning_tokens: 4,
                    total_tokens: 11,
                    ..
                }),
                ..
            }
        )));
    }

    #[test]
    fn gemini_provider_state_preserves_signature_only_text_terminal() {
        let mut state = GeminiProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "response": {
                        "responseId": "resp_signature_only_123",
                        "modelVersion": "gemini-3.7-flash-tiered",
                        "candidates": [{
                            "index": 0,
                            "finishReason": "MAX_TOKENS",
                            "content": {
                                "role": "model",
                                "parts": [{
                                    "text": "",
                                    "thoughtSignature": "opaque-thought-signature"
                                }]
                            }
                        }],
                        "usageMetadata": {
                            "promptTokenCount": 22,
                            "thoughtsTokenCount": 29,
                            "totalTokenCount": 51
                        }
                    },
                    "traceId": "trace-signature-only"
                })),
            )
            .expect("signature-only reasoning terminal should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::TextSignature(ref signature)
                if signature == "opaque-thought-signature"
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::Finish {
                ref finish_reason,
                usage: Some(CanonicalUsage {
                    reasoning_tokens: 29,
                    ..
                }),
            } if finish_reason.as_deref() == Some("length")
        )));
    }

    #[test]
    fn gemini_provider_state_emits_terminal_error_for_malformed_function_call() {
        let mut state = GeminiProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "response": {
                        "responseId": "resp_malformed_tool_call",
                        "modelVersion": "gemini-3.7-flash-tiered",
                        "candidates": [{
                            "index": 0,
                            "content": {
                                "role": "model",
                                "parts": [{
                                    "text": "",
                                    "thoughtSignature": "opaque-thought-signature"
                                }]
                            },
                            "finishReason": "MALFORMED_FUNCTION_CALL",
                            "finishMessage": "Malformed function call: Function call is empty - no input to parse."
                        }],
                        "usageMetadata": {
                            "promptTokenCount": 206744,
                            "cachedContentTokenCount": 203947,
                            "thoughtsTokenCount": 1130,
                            "totalTokenCount": 207874
                        }
                    }
                })),
            )
            .expect("malformed function call terminal should parse");

        assert!(frames.iter().any(|frame| matches!(
            &frame.event,
            CanonicalStreamEvent::UnknownEvent(payload)
                if payload["type"] == "response.failed"
                    && payload["response"]["status"] == "failed"
                    && payload["response"]["id"] == "resp_malformed_tool_call"
                    && payload["response"]["model"] == "gemini-3.7-flash-tiered"
                    && payload["response"]["error"]["code"] == "MALFORMED_FUNCTION_CALL"
                    && payload["response"]["error"]["message"]
                        == "Malformed function call: Function call is empty - no input to parse."
                    && payload["response"]["usage"]["input_tokens"] == 206744
                    && payload["response"]["usage"]["output_tokens"] == 1130
                    && payload["response"]["usage"]["total_tokens"] == 207874
        )));
        assert!(
            !frames
                .iter()
                .any(|frame| matches!(frame.event, CanonicalStreamEvent::Finish { .. }))
        );
        assert!(
            state
                .finish(&report_context)
                .expect("finished error stream should not synthesize success")
                .is_empty()
        );
    }

    #[test]
    fn gemini_provider_state_parses_function_response_as_tool_result() {
        let mut state = GeminiProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "responseId": "resp_tool_result_123",
                    "modelVersion": "gemini-2.5-pro",
                    "candidates": [{
                        "index": 0,
                        "content": {
                            "parts": [{
                                "functionResponse": {
                                    "id": "call_123",
                                    "name": "lookup",
                                    "response": {"ok": true}
                                }
                            }]
                        }
                    }]
                })),
            )
            .expect("function response should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolResultDelta {
                index: 0,
                ref tool_use_id,
                name: Some(ref name),
                ref content,
            } if tool_use_id == "call_123" && name == "lookup" && content == "{\"ok\":true}"
        )));
    }

    #[test]
    fn gemini_provider_state_preserves_function_call_thought_signature() {
        let mut state = GeminiProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "responseId": "resp_signed_tool_123",
                    "modelVersion": "gemini-3-flash-preview",
                    "candidates": [{
                        "index": 0,
                        "content": {
                            "parts": [{
                                "functionCall": {
                                    "id": "call_123",
                                    "name": "lookup",
                                    "args": {"query": "rust"}
                                },
                                "thoughtSignature": "opaque-tool-signature"
                            }]
                        }
                    }]
                })),
            )
            .expect("signed function call should parse");

        let signature_index = frames
            .iter()
            .position(|frame| {
                matches!(
                    frame.event,
                    CanonicalStreamEvent::ToolCallSignature {
                        index: 0,
                        ref signature,
                    } if signature == "opaque-tool-signature"
                )
            })
            .expect("tool signature event");
        let call_index = frames
            .iter()
            .position(|frame| {
                matches!(
                    frame.event,
                    CanonicalStreamEvent::ToolCallStart { index: 0, .. }
                )
            })
            .expect("tool call start event");
        assert!(signature_index < call_index);
    }

    #[test]
    fn gemini_provider_state_keeps_parallel_function_calls_from_separate_chunks() {
        let mut state = GeminiProviderState::default();
        let report_context = json!({});
        let chunk = |call: Value| {
            data_line(json!({
                "responseId": "resp_parallel_123",
                "modelVersion": "gemini-3.8-flash",
                "candidates": [{
                    "index": 0,
                    "content": {"role": "model", "parts": [{"functionCall": call}]}
                }]
            }))
        };
        let mut frames = Vec::new();
        for call in [
            json!({"id": "call_a", "name": "get_weather", "args": {"city": "Paris"}}),
            json!({"id": "call_b", "name": "get_weather", "args": {"city": "Tokyo"}}),
            json!({"name": "get_time", "args": {"city": "Paris"}}),
            json!({"name": "get_time", "args": {"city": "Tokyo"}}),
        ] {
            frames.extend(
                state
                    .push_line(&report_context, chunk(call))
                    .expect("function call chunk should parse"),
            );
        }

        let starts = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallStart {
                    index,
                    call_id,
                    name,
                } => Some((*index, call_id.clone(), name.clone())),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(starts.len(), 4);
        assert_eq!(
            starts
                .iter()
                .map(|(index, _, _)| *index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(starts[0].1, "call_a");
        assert_eq!(starts[1].1, "call_b");
        assert_eq!(
            starts
                .iter()
                .map(|(_, _, name)| name.as_str())
                .collect::<Vec<_>>(),
            vec!["get_weather", "get_weather", "get_time", "get_time"]
        );
        assert_ne!(starts[2].1, starts[3].1);

        let mut arguments = BTreeMap::<usize, String>::new();
        for frame in &frames {
            if let CanonicalStreamEvent::ToolCallArgumentsDelta {
                index,
                arguments: delta,
            } = &frame.event
            {
                arguments.entry(*index).or_default().push_str(delta);
            }
        }
        assert_eq!(arguments[&0], "{\"city\":\"Paris\"}");
        assert_eq!(arguments[&1], "{\"city\":\"Tokyo\"}");
        assert_eq!(arguments[&2], "{\"city\":\"Paris\"}");
        assert_eq!(arguments[&3], "{\"city\":\"Tokyo\"}");
    }

    #[test]
    fn gemini_client_emitter_marks_reasoning_parts_as_thoughts() {
        let mut emitter = GeminiClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_123".to_string(),
                model: "gemini-2.5-pro".to_string(),
                event: CanonicalStreamEvent::ReasoningDelta("reason".to_string()),
            })
            .expect("reasoning should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_123".to_string(),
                    model: "gemini-2.5-pro".to_string(),
                    event: CanonicalStreamEvent::ReasoningSignature("sig_123".to_string()),
                })
                .expect("signature should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_123".to_string(),
                    model: "gemini-2.5-pro".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".to_string()),
                        usage: Some(CanonicalUsage {
                            input_tokens: 1,
                            output_tokens: 3,
                            reasoning_tokens: 1,
                            total_tokens: 4,
                            cache_read_tokens: 5,
                            ..CanonicalUsage::default()
                        }),
                    },
                })
                .expect("finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"thought\":true"));
        assert!(sse.contains("\"thoughtSignature\":\"sig_123\""));
        assert!(sse.contains("\"promptTokenCount\":6"));
        assert!(sse.contains("\"thoughtsTokenCount\":1"));
        assert!(sse.contains("\"candidatesTokenCount\":2"));
        assert!(sse.contains("\"cachedContentTokenCount\":5"));
        assert!(sse.contains("\"totalTokenCount\":9"));
        assert!(sse.contains("\"finishReason\":\"STOP\""));
    }

    #[test]
    fn gemini_provider_state_parses_inline_image_parts() {
        let mut state = GeminiProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "responseId": "resp_media_123",
                    "modelVersion": "gemini-2.5-pro",
                    "candidates": [{
                        "index": 0,
                        "content": {
                            "parts": [
                                { "inlineData": { "mimeType": "image/png", "data": "iVBORw0KGgo=" } }
                            ]
                        }
                    }]
                })),
            )
            .expect("chunk should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ContentPart(CanonicalContentPart::ImageUrl(ref url))
                if url == "data:image/png;base64,iVBORw0KGgo="
        )));
    }

    #[test]
    fn gemini_client_emitter_emits_inline_image_parts() {
        let mut emitter = GeminiClientEmitter::default();
        let bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_img_123".to_string(),
                model: "gemini-2.5-pro".to_string(),
                event: CanonicalStreamEvent::ContentPart(CanonicalContentPart::ImageUrl(
                    "data:image/png;base64,iVBORw0KGgo=".to_string(),
                )),
            })
            .expect("image should encode");

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(
            sse.contains("\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"iVBORw0KGgo=\"}")
        );
    }

    #[test]
    fn gemini_client_emitter_emits_function_response_for_tool_results() {
        let mut emitter = GeminiClientEmitter::default();
        let bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_tool_result_123".to_string(),
                model: "gemini-2.5-pro".to_string(),
                event: CanonicalStreamEvent::ToolResultDelta {
                    index: 2,
                    tool_use_id: "call_123".to_string(),
                    name: Some("lookup".to_string()),
                    content: "{\"ok\":true}".to_string(),
                },
            })
            .expect("tool result should encode");

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"functionResponse\""));
        assert!(sse.contains("\"id\":\"call_123\""));
        assert!(sse.contains("\"name\":\"lookup\""));
        assert!(sse.contains("\"response\":{\"ok\":true}"));
    }
}

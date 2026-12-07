use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Map, Value};

use crate::formats::shared::citations::canonical_citations_to_claude_citations;
use crate::formats::shared::response::{
    build_generated_tool_call_id, canonicalize_tool_arguments,
    remove_empty_pages_from_tool_arguments,
};
use crate::formats::shared::sse::{encode_json_sse, map_claude_stop_reason};
use crate::formats::shared::stream_core::common::*;
use crate::formats::shared::AiSurfaceFinalizeError;
use crate::protocol::canonical::{claude_compatible_tool_use_id, claude_original_tool_use_id};

#[cfg(test)]
#[path = "citation_delta_tests.rs"]
mod citation_delta_tests;

#[derive(Default)]
struct ClaudeProviderToolState {
    call_id: String,
    name: String,
    started_emitted: bool,
}

#[derive(Default)]
pub struct ClaudeProviderState {
    pub(crate) observed_end: bool,
    message_id: Option<String>,
    model: Option<String>,
    started: bool,
    finished: bool,
    usage: Option<CanonicalUsage>,
    tool_calls: BTreeMap<usize, ClaudeProviderToolState>,
    citation_text_blocks: BTreeSet<usize>,
    citation_bytes: usize,
    citation_count: usize,
    /// True while we are inside a thinking content block. Used to emit
    /// `ReasoningSummaryDone` when the block closes, so that downstream
    /// emitters can insert paragraph separators between distinct thinking
    /// blocks (CPA strategy).
    in_thinking_block: bool,
}

impl ClaudeProviderState {
    fn citation_frame(
        &mut self,
        report_context: &Value,
        index: usize,
        citation: &Value,
    ) -> Result<CanonicalStreamFrame, AiSurfaceFinalizeError> {
        if !self.citation_text_blocks.contains(&index) {
            return Err(AiSurfaceFinalizeError::new(
                "Claude citation does not belong to an open text block",
            ));
        }
        validate_claude_citation(citation)?;
        self.citation_count += 1;
        self.citation_bytes = self
            .citation_bytes
            .saturating_add(citation.to_string().len());
        if self.citation_count > 4096 || self.citation_bytes > 8 * 1024 * 1024 {
            return Err(AiSurfaceFinalizeError::new(
                "Claude citations exceed the conversion buffer limit",
            ));
        }
        let (id, model) = self.identity(report_context);
        Ok(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::ClaudeCitation {
                block_index: index,
                citation: citation.clone(),
            },
        })
    }

    fn identity(&self, report_context: &Value) -> (String, String) {
        resolve_identity(
            self.message_id.as_deref(),
            self.model.as_deref(),
            report_context,
            "msg-local-stream",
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
        let Some(event_object) = value.as_object() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        match event_object
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
        {
            "message_start" => {
                if let Some(message) = event_object.get("message").and_then(Value::as_object) {
                    self.message_id = message
                        .get("id")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);
                    self.model = message
                        .get("model")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned);
                    self.merge_usage(canonical_usage_from_claude_usage(message.get("usage")));
                }
                self.ensure_started(report_context, &mut out);
            }
            "content_block_delta" => {
                let index = event_object
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize)
                    .unwrap_or(0);
                let Some(delta) = event_object.get("delta").and_then(Value::as_object) else {
                    return Ok(out);
                };
                match delta
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                {
                    "citations_delta" => {
                        let index = event_object
                            .get("index")
                            .and_then(Value::as_u64)
                            .and_then(|index| usize::try_from(index).ok())
                            .ok_or_else(|| {
                                AiSurfaceFinalizeError::new(
                                    "Claude citation delta has no valid block index",
                                )
                            })?;
                        let citation = delta.get("citation").ok_or_else(|| {
                            AiSurfaceFinalizeError::new("Claude citation delta has no citation")
                        })?;
                        out.push(self.citation_frame(report_context, index, citation)?);
                    }
                    "text_delta" => {
                        let Some(piece) = delta.get("text").and_then(Value::as_str) else {
                            return Ok(out);
                        };
                        if piece.is_empty() {
                            return Ok(out);
                        }
                        self.ensure_started(report_context, &mut out);
                        let (id, model) = self.identity(report_context);
                        out.push(CanonicalStreamFrame {
                            id,
                            model,
                            event: CanonicalStreamEvent::TextDelta(piece.to_string()),
                        });
                    }
                    "input_json_delta" => {
                        let Some(partial_json) = delta.get("partial_json").and_then(Value::as_str)
                        else {
                            return Ok(out);
                        };
                        if partial_json.is_empty() {
                            return Ok(out);
                        }
                        self.ensure_started(report_context, &mut out);
                        let (id, model) = self.identity(report_context);
                        let tool_state = self.tool_calls.entry(index).or_default();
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
                        out.push(CanonicalStreamFrame {
                            id,
                            model,
                            event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                                index,
                                arguments: partial_json.to_string(),
                            },
                        });
                    }
                    "thinking_delta" => {
                        let Some(piece) = delta
                            .get("thinking")
                            .and_then(Value::as_str)
                            .or_else(|| delta.get("text").and_then(Value::as_str))
                        else {
                            return Ok(out);
                        };
                        if piece.is_empty() {
                            return Ok(out);
                        }
                        self.ensure_started(report_context, &mut out);
                        let (id, model) = self.identity(report_context);
                        out.push(CanonicalStreamFrame {
                            id,
                            model,
                            event: CanonicalStreamEvent::ReasoningDelta(piece.to_string()),
                        });
                    }
                    "signature_delta" => {
                        let Some(signature) = delta.get("signature").and_then(Value::as_str) else {
                            return Ok(out);
                        };
                        if signature.is_empty() {
                            return Ok(out);
                        }
                        self.ensure_started(report_context, &mut out);
                        let (id, model) = self.identity(report_context);
                        out.push(CanonicalStreamFrame {
                            id,
                            model,
                            event: CanonicalStreamEvent::ReasoningSignature(signature.to_string()),
                        });
                    }
                    _ => {
                        out.push(
                            self.unknown_frame(report_context, Value::Object(event_object.clone())),
                        );
                    }
                }
            }
            "content_block_start" => {
                let index = event_object
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize)
                    .unwrap_or(0);
                let Some(block) = event_object.get("content_block").and_then(Value::as_object)
                else {
                    return Ok(out);
                };
                let block_type = block
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if block_type != "text" {
                    self.citation_text_blocks.remove(&index);
                }
                if block_type == "thinking" {
                    self.in_thinking_block = true;
                    let Some(piece) = block
                        .get("thinking")
                        .and_then(Value::as_str)
                        .or_else(|| block.get("text").and_then(Value::as_str))
                    else {
                        return Ok(out);
                    };
                    if piece.is_empty() {
                        return Ok(out);
                    }
                    self.ensure_started(report_context, &mut out);
                    let (id, model) = self.identity(report_context);
                    out.push(CanonicalStreamFrame {
                        id,
                        model,
                        event: CanonicalStreamEvent::ReasoningDelta(piece.to_string()),
                    });
                    return Ok(out);
                }
                if block_type == "text" {
                    self.citation_text_blocks.insert(index);
                    let Some(text) = block.get("text").and_then(Value::as_str) else {
                        return Ok(out);
                    };
                    self.ensure_started(report_context, &mut out);
                    if !text.is_empty() {
                        let (id, model) = self.identity(report_context);
                        out.push(CanonicalStreamFrame {
                            id,
                            model,
                            event: CanonicalStreamEvent::TextDelta(text.to_string()),
                        });
                    }
                    if let Some(citations) = block.get("citations").filter(|value| !value.is_null())
                    {
                        let citations = citations.as_array().ok_or_else(|| {
                            AiSurfaceFinalizeError::new("Claude text citations must be an array")
                        })?;
                        for citation in citations {
                            out.push(self.citation_frame(report_context, index, citation)?);
                        }
                    }
                    return Ok(out);
                }
                if let Some(part) = canonical_content_part_from_claude_block(block) {
                    self.ensure_started(report_context, &mut out);
                    let (id, model) = self.identity(report_context);
                    out.push(CanonicalStreamFrame {
                        id,
                        model,
                        event: CanonicalStreamEvent::ContentPart(part),
                    });
                    return Ok(out);
                }
                if block_type != "tool_use" {
                    out.push(
                        self.unknown_frame(report_context, Value::Object(event_object.clone())),
                    );
                    return Ok(out);
                }
                self.ensure_started(report_context, &mut out);
                let (id, model) = self.identity(report_context);
                let tool_state = self.tool_calls.entry(index).or_default();
                tool_state.call_id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .map(claude_original_tool_use_id)
                    .unwrap_or_else(|| tool_state.call_id.clone());
                tool_state.name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(tool_state.name.as_str())
                    .to_string();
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
                let arguments = canonicalize_tool_arguments(block.get("input").cloned());
                if !arguments.is_empty() && arguments != "{}" {
                    out.push(CanonicalStreamFrame {
                        id,
                        model,
                        event: CanonicalStreamEvent::ToolCallArgumentsDelta { index, arguments },
                    });
                }
            }
            "message_delta" => {
                self.ensure_started(report_context, &mut out);
                let Some(delta) = event_object.get("delta").and_then(Value::as_object) else {
                    return Ok(out);
                };
                if delta
                    .get("stop_reason")
                    .and_then(Value::as_str)
                    .is_none_or(str::is_empty)
                {
                    self.merge_usage(canonical_usage_from_claude_usage(event_object.get("usage")));
                    return Ok(out);
                }
                self.observed_end = true;
                let finish_reason = map_claude_stop_reason(
                    delta.get("stop_reason").and_then(Value::as_str),
                    !self.tool_calls.is_empty()
                        || delta.get("stop_reason").and_then(Value::as_str) == Some("tool_use"),
                );
                let (id, model) = self.identity(report_context);
                out.push(CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::Finish {
                        finish_reason,
                        usage: self.finish_usage(canonical_usage_from_claude_usage(
                            event_object.get("usage"),
                        )),
                    },
                });
                self.finished = true;
            }
            "content_block_stop" => {
                if let Some(index) = event_object
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|index| usize::try_from(index).ok())
                {
                    self.citation_text_blocks.remove(&index);
                }
                // CPA strategy: when a thinking block closes, emit
                // ReasoningSummaryDone so downstream emitters can insert
                // paragraph separators between distinct thinking blocks.
                if self.in_thinking_block {
                    self.in_thinking_block = false;
                    self.ensure_started(report_context, &mut out);
                    let (id, model) = self.identity(report_context);
                    out.push(CanonicalStreamFrame {
                        id,
                        model,
                        event: CanonicalStreamEvent::ReasoningSummaryDone,
                    });
                }
            }
            "message_stop" => self.observed_end = true,
            "ping" => {}
            _ => {
                out.push(self.unknown_frame(report_context, value.clone()));
            }
        }
        Ok(out)
    }

    pub fn finish(
        &mut self,
        report_context: &Value,
    ) -> Result<Vec<CanonicalStreamFrame>, AiSurfaceFinalizeError> {
        if !self.started || self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        let (id, model) = self.identity(report_context);
        Ok(vec![CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::Finish {
                finish_reason: None,
                usage: self.usage.take(),
            },
        }])
    }

    fn merge_usage(&mut self, usage: Option<CanonicalUsage>) {
        let Some(usage) = usage else {
            return;
        };
        let current = self.usage.take().unwrap_or_default();
        self.usage = Some(merge_claude_usage(current, usage));
    }

    fn finish_usage(&mut self, usage: Option<CanonicalUsage>) -> Option<CanonicalUsage> {
        self.merge_usage(usage);
        self.usage.take()
    }
}

/// Validate only the native citation object; never search model content or tool
/// arguments for similarly named business fields. Opaque fields remain intact.
pub(crate) fn validate_claude_citation(citation: &Value) -> Result<(), AiSurfaceFinalizeError> {
    let invalid = || AiSurfaceFinalizeError::new("unsupported or malformed native Claude citation");
    let object = citation.as_object().ok_or_else(invalid)?;
    if object.get("cited_text").and_then(Value::as_str).is_none() {
        return Err(invalid());
    }
    let nullable_string = |key: &str| {
        object
            .get(key)
            .is_none_or(|value| value.is_null() || value.is_string())
    };
    let range = |start: &str, end: &str, minimum: u64| {
        matches!((object.get(start).and_then(Value::as_u64),object.get(end).and_then(Value::as_u64)),
            (Some(start),Some(end)) if start>=minimum && end>start)
    };
    let document = || {
        object
            .get("document_index")
            .and_then(Value::as_u64)
            .is_some()
            && nullable_string("document_title")
            && nullable_string("file_id")
    };
    let valid = match object.get("type").and_then(Value::as_str) {
        Some("char_location") => document() && range("start_char_index", "end_char_index", 0),
        Some("page_location") => document() && range("start_page_number", "end_page_number", 1),
        Some("content_block_location") => {
            document() && range("start_block_index", "end_block_index", 0)
        }
        Some("search_result_location") => {
            object
                .get("search_result_index")
                .and_then(Value::as_u64)
                .is_some()
                && object.get("source").and_then(Value::as_str).is_some()
                && nullable_string("title")
                && range("start_block_index", "end_block_index", 0)
        }
        Some("web_search_result_location") => {
            object
                .get("encrypted_index")
                .and_then(Value::as_str)
                .is_some()
                && object.get("url").and_then(Value::as_str).is_some()
                && nullable_string("title")
        }
        _ => false,
    };
    if !valid || citation.to_string().len() > 8 * 1024 * 1024 {
        return Err(invalid());
    }
    Ok(())
}

enum ClaudeOpenBlock {
    Text {
        block_index: usize,
    },
    Thinking {
        block_index: usize,
    },
    Tool {
        tool_index: usize,
        block_index: usize,
    },
}

#[derive(Default)]
struct ClaudeClientToolState {
    call_id: String,
    name: String,
    buffered_arguments: String,
}

#[derive(Default)]
pub struct ClaudeClientEmitter {
    message_id: Option<String>,
    model: Option<String>,
    started: bool,
    finished: bool,
    next_block_index: usize,
    open_block: Option<ClaudeOpenBlock>,
    active_tool: ClaudeClientToolState,
    pending_tools: BTreeMap<usize, ClaudeClientToolState>,
    closed_tools: BTreeSet<usize>,
}

impl ClaudeClientEmitter {
    fn update_identity(&mut self, frame: &CanonicalStreamFrame) {
        self.message_id = Some(frame.id.clone());
        self.model = Some(frame.model.clone());
    }

    fn ensure_started(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if self.started {
            return Ok(Vec::new());
        }
        self.started = true;
        encode_json_sse(
            Some("message_start"),
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.message_id.as_deref().unwrap_or("msg-local-stream"),
                    "type": "message",
                    "role": "assistant",
                    "model": self.model.as_deref().unwrap_or("unknown"),
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0,
                    },
                }
            }),
        )
    }

    fn close_open_block(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = self.close_current_block()?;
        for (index, tool) in std::mem::take(&mut self.pending_tools) {
            let block_index = self.next_block_index;
            out.extend(self.open_tool(index, tool)?);
            if self.active_tool.name != "Read" && !self.active_tool.buffered_arguments.is_empty() {
                out.extend(Self::tool_delta(
                    block_index,
                    &self.active_tool.buffered_arguments,
                )?);
            }
            out.extend(self.close_current_block()?);
        }
        Ok(out)
    }

    fn close_current_block(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let Some(open_block) = self.open_block.take() else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        let block_index = match open_block {
            ClaudeOpenBlock::Text { block_index } => block_index,
            ClaudeOpenBlock::Thinking { block_index } => block_index,
            ClaudeOpenBlock::Tool {
                tool_index,
                block_index,
            } => {
                self.closed_tools.insert(tool_index);
                let state = std::mem::take(&mut self.active_tool);
                if state.name == "Read" && !state.buffered_arguments.is_empty() {
                    let arguments = remove_empty_pages_from_tool_arguments(
                        &state.name,
                        &state.buffered_arguments,
                    );
                    if !arguments.is_empty() {
                        out.extend(Self::tool_delta(block_index, &arguments)?);
                    }
                }
                block_index
            }
        };
        out.extend(encode_json_sse(
            Some("content_block_stop"),
            &json!({
                "type": "content_block_stop",
                "index": block_index,
            }),
        )?);
        Ok(out)
    }

    fn ensure_text_block(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = Vec::new();
        if let Some(ClaudeOpenBlock::Text { .. }) = self.open_block {
            return Ok(out);
        }
        out.extend(self.close_open_block()?);
        let block_index = self.next_block_index;
        self.next_block_index += 1;
        self.open_block = Some(ClaudeOpenBlock::Text { block_index });
        out.extend(encode_json_sse(
            Some("content_block_start"),
            &json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": {
                    "type": "text",
                    "text": "",
                }
            }),
        )?);
        Ok(out)
    }

    fn ensure_thinking_block(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = Vec::new();
        if let Some(ClaudeOpenBlock::Thinking { .. }) = self.open_block {
            return Ok(out);
        }
        out.extend(self.close_open_block()?);
        let block_index = self.next_block_index;
        self.next_block_index += 1;
        self.open_block = Some(ClaudeOpenBlock::Thinking { block_index });
        out.extend(encode_json_sse(
            Some("content_block_start"),
            &json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": {
                    "type": "thinking",
                    "thinking": "",
                    "signature": "",
                }
            }),
        )?);
        Ok(out)
    }

    fn open_tool(
        &mut self,
        tool_index: usize,
        tool: ClaudeClientToolState,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let block_index = self.next_block_index;
        self.next_block_index += 1;
        self.active_tool = tool;
        self.open_block = Some(ClaudeOpenBlock::Tool {
            tool_index,
            block_index,
        });
        encode_json_sse(
            Some("content_block_start"),
            &json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": {
                    "type": "tool_use",
                    "id": self.active_tool.call_id,
                    "name": self.active_tool.name,
                    "input": {},
                }
            }),
        )
    }

    fn tool_delta(index: usize, arguments: &str) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        encode_json_sse(
            Some("content_block_delta"),
            &json!({
                "type":"content_block_delta","index":index,
                "delta":{"type":"input_json_delta","partial_json":arguments}
            }),
        )
    }

    fn start_tool(
        &mut self,
        index: usize,
        call_id: String,
        name: String,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let call_id = claude_compatible_tool_use_id(&call_id);
        let mut out = self.ensure_started()?;
        if self.closed_tools.contains(&index) {
            return Err(AiSurfaceFinalizeError::new(
                "received a tool call after its Claude content block closed",
            ));
        }
        if let Some(ClaudeOpenBlock::Tool { tool_index, .. }) = self.open_block {
            let existing = if tool_index == index {
                Some(&self.active_tool)
            } else {
                self.pending_tools.get(&index)
            };
            if let Some(tool) = existing {
                if tool.call_id != call_id || tool.name != name {
                    return Err(AiSurfaceFinalizeError::new(
                        "conflicting identity for a streamed tool call",
                    ));
                }
                return Ok(out);
            }
        }
        let tool = ClaudeClientToolState {
            call_id,
            name,
            buffered_arguments: String::new(),
        };
        // Chat can interleave tool arguments. Claude needs one consecutive block per
        // call. Only switch immediately if the active call already has a full value.
        if matches!(self.open_block, Some(ClaudeOpenBlock::Tool { .. }))
            && (!self.pending_tools.is_empty()
                || serde_json::from_str::<serde::de::IgnoredAny>(
                    &self.active_tool.buffered_arguments,
                )
                .is_err())
        {
            self.pending_tools.insert(index, tool);
            return Ok(out);
        }
        out.extend(self.close_current_block()?);
        out.extend(self.open_tool(index, tool)?);
        Ok(out)
    }

    fn emit_tool_result_block(
        &mut self,
        index: usize,
        tool_use_id: String,
        name: Option<String>,
        content: String,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut content_block = Map::new();
        content_block.insert("type".to_string(), Value::String("tool_result".to_string()));
        content_block.insert(
            "tool_use_id".to_string(),
            Value::String(claude_compatible_tool_use_id(&tool_use_id)),
        );
        if let Some(name) = name.filter(|value| !value.trim().is_empty()) {
            content_block.insert("name".to_string(), Value::String(name));
        }
        content_block.insert("content".to_string(), Value::String(content));
        self.emit_tool_result_value(index, Value::Object(content_block))
    }

    fn emit_tool_result_value(
        &mut self,
        index: usize,
        content_block: Value,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = self.ensure_started()?;
        out.extend(self.close_open_block()?);
        let block_index = self.next_block_index;
        self.next_block_index += 1;
        out.extend(encode_json_sse(
            Some("content_block_start"),
            &json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": content_block,
            }),
        )?);
        out.extend(encode_json_sse(
            Some("content_block_stop"),
            &json!({
                "type": "content_block_stop",
                "index": block_index,
                "canonical_index": index,
            }),
        )?);
        Ok(out)
    }

    pub fn emit(&mut self, frame: CanonicalStreamFrame) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        self.update_identity(&frame);
        match frame.event {
            CanonicalStreamEvent::Start => self.ensure_started(),
            CanonicalStreamEvent::RefusalDelta(_) => Err(AiSurfaceFinalizeError::new("Claude cannot natively encode a refusal content field; runtime projection is required")),
            CanonicalStreamEvent::TextDelta(text) => {
                let mut out = self.ensure_started()?;
                out.extend(self.ensure_text_block()?);
                let block_index = match self.open_block {
                    Some(ClaudeOpenBlock::Text { block_index }) => block_index,
                    _ => return Ok(out),
                };
                out.extend(encode_json_sse(
                    Some("content_block_delta"),
                    &json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "text_delta",
                            "text": text,
                        }
                    }),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::ReasoningDelta(text) => {
                let mut out = self.ensure_started()?;
                out.extend(self.ensure_thinking_block()?);
                let block_index = match self.open_block {
                    Some(ClaudeOpenBlock::Thinking { block_index }) => block_index,
                    _ => return Ok(out),
                };
                out.extend(encode_json_sse(
                    Some("content_block_delta"),
                    &json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": text,
                        }
                    }),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::TextSignature(_) => Ok(Vec::new()),
            CanonicalStreamEvent::ReasoningSignature(signature) => {
                let mut out = self.ensure_started()?;
                out.extend(self.ensure_thinking_block()?);
                let block_index = match self.open_block {
                    Some(ClaudeOpenBlock::Thinking { block_index }) => block_index,
                    _ => return Ok(out),
                };
                out.extend(encode_json_sse(
                    Some("content_block_delta"),
                    &json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "signature_delta",
                            "signature": signature,
                        }
                    }),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::ContentPart(part) => self.emit_content_part(part),
            CanonicalStreamEvent::AudioOutput { .. } => Err(AiSurfaceFinalizeError::new("Claude Messages cannot represent output audio")),
            CanonicalStreamEvent::ImageGenerationCall { item, .. } => {
                let Some(part) = content_part_from_openai_image_generation_item(&item) else {
                    return Ok(Vec::new());
                };
                self.emit_content_part(part)
            }
            CanonicalStreamEvent::OpenAiResponsesOutputItem { .. } => {
                Err(AiSurfaceFinalizeError::new(
                    "OpenAI Responses output items cannot be converted losslessly to Claude Messages",
                ))
            }
            CanonicalStreamEvent::ToolCallStart {
                index,
                call_id,
                name,
            } => self.start_tool(index, call_id, name),
            CanonicalStreamEvent::ToolCallSignature { .. } => Ok(Vec::new()),
            CanonicalStreamEvent::ToolCallArgumentsDelta { index, arguments } => {
                if arguments.is_empty() {
                    return Ok(Vec::new());
                }
                let mut out = Vec::new();
                if !matches!(self.open_block, Some(ClaudeOpenBlock::Tool { tool_index, .. }) if tool_index == index)
                    && !self.pending_tools.contains_key(&index)
                {
                    if self.closed_tools.contains(&index) && arguments.trim().is_empty() {
                        return Ok(out);
                    }
                    out.extend(self.start_tool(
                        index,
                        format!("tool_{index}"),
                        "unknown".to_string(),
                    )?);
                }
                if let Some(tool) = self.pending_tools.get_mut(&index) {
                    tool.buffered_arguments.push_str(&arguments);
                } else if let Some(ClaudeOpenBlock::Tool { block_index, .. }) = self.open_block {
                    self.active_tool.buffered_arguments.push_str(&arguments);
                    if self.active_tool.name != "Read" {
                        out.extend(Self::tool_delta(block_index, &arguments)?);
                    }
                }
                Ok(out)
            }
            CanonicalStreamEvent::ToolResultDelta {
                index,
                tool_use_id,
                name,
                content,
            } => self.emit_tool_result_block(index, tool_use_id, name, content),
            CanonicalStreamEvent::ToolResultSnapshot { index, block } => {
                let content = crate::protocol::canonical::canonical_block_to_claude(
                    &block,
                    &crate::protocol::canonical::CanonicalRole::Assistant,
                )
                .flatten()
                .ok_or_else(|| {
                    AiSurfaceFinalizeError::new("Claude cannot represent this tool result media")
                })?;
                self.emit_tool_result_value(index, content)
            }
            CanonicalStreamEvent::ClaudeCitation { block_index, citation } => {
                validate_claude_citation(&citation)?;
                if !matches!(self.open_block, Some(ClaudeOpenBlock::Text { block_index: open }) if open == block_index) {
                    return Err(AiSurfaceFinalizeError::new("native Claude citation cannot be attached to a different text block"));
                }
                encode_json_sse(Some("content_block_delta"),&json!({"type":"content_block_delta","index":block_index,
                    "delta":{"type":"citations_delta","citation":citation}}))
            }
            CanonicalStreamEvent::Citations(citations) => {
                let citations = canonical_citations_to_claude_citations(&citations);
                if citations.is_empty() {
                    return Ok(Vec::new());
                }
                // Citations belong to the answer text. If a tool call or a
                // thinking block closed it, open a fresh text block rather than
                // hang the evidence off an unrelated one.
                let mut out = self.ensure_started()?;
                out.extend(self.ensure_text_block()?);
                let Some(ClaudeOpenBlock::Text { block_index }) = self.open_block else {
                    return Ok(out);
                };
                for citation in citations {
                    out.extend(encode_json_sse(
                        Some("content_block_delta"),
                        &json!({
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {
                                "type": "citations_delta",
                                "citation": citation,
                            }
                        }),
                    )?);
                }
                Ok(out)
            }
            CanonicalStreamEvent::UnknownEvent(payload)
                if crate::formats::shared::stream_core::common::openai_stream_terminal_error_body(&payload).is_some() =>
            {
                self.finished = true;
                let error_body = crate::formats::shared::stream_core::common::openai_stream_terminal_error_body(&payload)
                    .unwrap_or(payload);
                let error = error_body
                    .get("error")
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "api_error", "message": "Upstream stream failed"}));
                encode_json_sse(
                    Some("error"),
                    &json!({
                        "type": "error",
                        "error": error,
                    }),
                )
            }
            CanonicalStreamEvent::UnknownEvent(_) => Ok(Vec::new()),
            CanonicalStreamEvent::Finish {
                finish_reason,
                usage,
            } => {
                if self.finished {
                    return Ok(Vec::new());
                }
                if !self.pending_tools.is_empty()
                    && matches!(
                        finish_reason.as_deref(),
                        Some("tool_calls" | "function_call")
                    )
                {
                    for tool in
                        std::iter::once(&self.active_tool).chain(self.pending_tools.values())
                    {
                        if !tool.buffered_arguments.is_empty()
                            && serde_json::from_str::<serde::de::IgnoredAny>(
                                &tool.buffered_arguments,
                            )
                            .is_err()
                        {
                            return Err(AiSurfaceFinalizeError::new(
                                "upstream completed an interleaved tool call with invalid JSON arguments",
                            ));
                        }
                    }
                }
                let mut out = self.ensure_started()?;
                out.extend(self.close_open_block()?);
                let mut payload = Map::new();
                payload.insert(
                    "type".to_string(),
                    Value::String("message_delta".to_string()),
                );
                let effective_finish_reason = if !self.closed_tools.is_empty()
                    && matches!(finish_reason.as_deref(), None | Some("stop"))
                {
                    Some("tool_calls")
                } else {
                    finish_reason.as_deref()
                };
                payload.insert(
                    "delta".to_string(),
                    json!({
                        "stop_reason": map_openai_finish_reason_to_claude(
                            effective_finish_reason
                        ),
                        "stop_sequence": Value::Null,
                    }),
                );
                let usage = usage.unwrap_or_default();
                payload.insert("usage".to_string(), claude_usage_from_usage(&usage));
                out.extend(encode_json_sse(
                    Some("message_delta"),
                    &Value::Object(payload),
                )?);
                out.extend(encode_json_sse(
                    Some("message_stop"),
                    &json!({
                        "type": "message_stop",
                    }),
                )?);
                self.finished = true;
                Ok(out)
            }
            CanonicalStreamEvent::ReasoningSummaryDone => {
                // Only close an active thinking block so ReasoningSummaryDone can never
                // prematurely close an open text or tool block.
                if matches!(self.open_block, Some(ClaudeOpenBlock::Thinking { .. })) {
                    Ok(self.close_open_block().unwrap_or_default())
                } else {
                    Ok(Vec::new())
                }
            }
        }
    }

    pub fn finish(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if !self.started || self.finished {
            return Ok(Vec::new());
        }
        self.emit(CanonicalStreamFrame {
            id: self
                .message_id
                .clone()
                .unwrap_or_else(|| "msg-local-stream".to_string()),
            model: self.model.clone().unwrap_or_else(|| "unknown".to_string()),
            event: CanonicalStreamEvent::Finish {
                finish_reason: None,
                usage: None,
            },
        })
    }

    fn emit_content_part(
        &mut self,
        part: CanonicalContentPart,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = self.ensure_started()?;
        out.extend(self.close_open_block()?);
        let block_index = self.next_block_index;
        self.next_block_index += 1;
        let content_block = match part {
            CanonicalContentPart::ImageUrl(url) => {
                if let Some((media_type, data)) = parse_data_url(url.as_str()) {
                    json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": data,
                        }
                    })
                } else {
                    json!({
                        "type": "image",
                        "source": {
                            "type": "url",
                            "url": url,
                        }
                    })
                }
            }
            CanonicalContentPart::File {
                file_data,
                reference,
                mime_type: _,
                filename: _,
            } => {
                if let Some(file_data) = file_data {
                    if let Some((media_type, data)) = parse_data_url(file_data.as_str()) {
                        json!({
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": data,
                            }
                        })
                    } else {
                        json!({
                            "type": "text",
                            "text": "[File]",
                        })
                    }
                } else if let Some(reference) = reference {
                    json!({
                        "type": "document",
                        "source": {
                            "type": "url",
                            "url": reference,
                        }
                    })
                } else {
                    json!({
                        "type": "text",
                        "text": "[File]",
                    })
                }
            }
            CanonicalContentPart::Audio { data, format } => json!({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": format!("audio/{format}"),
                    "data": data,
                }
            }),
        };
        out.extend(encode_json_sse(
            Some("content_block_start"),
            &json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": content_block,
            }),
        )?);
        out.extend(encode_json_sse(
            Some("content_block_stop"),
            &json!({
                "type": "content_block_stop",
                "index": block_index,
            }),
        )?);
        Ok(out)
    }
}

fn merge_claude_usage(mut current: CanonicalUsage, next: CanonicalUsage) -> CanonicalUsage {
    current.input_tokens_include_cache |= next.input_tokens_include_cache;
    if next.input_tokens > 0 {
        current.input_tokens = next.input_tokens;
    }
    if next.output_tokens > 0 {
        current.output_tokens = next.output_tokens;
    }
    if next.cache_creation_tokens > 0 {
        current.cache_creation_tokens = next.cache_creation_tokens;
    }
    if next.cache_creation_ephemeral_5m_tokens > 0 {
        current.cache_creation_ephemeral_5m_tokens = next.cache_creation_ephemeral_5m_tokens;
    }
    if next.cache_creation_ephemeral_1h_tokens > 0 {
        current.cache_creation_ephemeral_1h_tokens = next.cache_creation_ephemeral_1h_tokens;
    }
    if next.cache_read_tokens > 0 {
        current.cache_read_tokens = next.cache_read_tokens;
    }
    if next.reasoning_tokens > 0 {
        current.reasoning_tokens = next.reasoning_tokens;
    }
    let cache_input_tokens = current
        .cache_creation_tokens
        .saturating_add(current.cache_read_tokens);
    let input_tokens = if current.input_tokens_include_cache {
        current.input_tokens
    } else {
        current.input_tokens.saturating_add(cache_input_tokens)
    };
    current.total_tokens = input_tokens.saturating_add(current.output_tokens);
    current
}

fn canonical_content_part_from_claude_block(
    block: &Map<String, Value>,
) -> Option<CanonicalContentPart> {
    match block
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
    {
        "image" => {
            let source = block.get("source")?.as_object()?;
            match source.get("type")?.as_str()? {
                "base64" => {
                    let media_type = source
                        .get("media_type")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())?;
                    let data = source
                        .get("data")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())?;
                    Some(CanonicalContentPart::ImageUrl(format!(
                        "data:{media_type};base64,{data}"
                    )))
                }
                "url" => source
                    .get("url")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(|value| CanonicalContentPart::ImageUrl(value.to_string())),
                _ => None,
            }
        }
        "document" => {
            let source = block.get("source")?.as_object()?;
            match source.get("type")?.as_str()? {
                "base64" => {
                    let media_type = source
                        .get("media_type")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())?;
                    let data = source
                        .get("data")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())?;
                    if let Some(format) = media_type.strip_prefix("audio/") {
                        Some(CanonicalContentPart::Audio {
                            data: data.to_string(),
                            format: format.to_string(),
                        })
                    } else {
                        Some(CanonicalContentPart::File {
                            file_data: Some(format!("data:{media_type};base64,{data}")),
                            reference: None,
                            mime_type: Some(media_type.to_string()),
                            filename: None,
                        })
                    }
                }
                "url" => source
                    .get("url")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(|value| CanonicalContentPart::File {
                        file_data: None,
                        reference: Some(value.to_string()),
                        mime_type: None,
                        filename: None,
                    }),
                _ => None,
            }
        }
        _ => None,
    }
}

fn parse_data_url(value: &str) -> Option<(String, String)> {
    let rest = value.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let media_type = meta.strip_suffix(";base64")?;
    if media_type.trim().is_empty() || data.trim().is_empty() {
        return None;
    }
    Some((media_type.to_string(), data.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn data_line(value: Value) -> Vec<u8> {
        format!("data: {}\n", value).into_bytes()
    }

    #[test]
    fn claude_stream_thinking_starts_with_an_explicit_empty_signature() {
        let mut emitter = ClaudeClientEmitter::default();
        let output = emitter
            .emit(CanonicalStreamFrame {
                id: "thinking-message".into(),
                model: "relay".into(),
                event: CanonicalStreamEvent::ReasoningDelta("existing reasoning".into()),
            })
            .unwrap();
        let records = parse_claude_events(&output);
        let start = records
            .iter()
            .find(|event| event["content_block"]["type"] == "thinking")
            .unwrap();
        assert_eq!(start["content_block"].get("signature"), Some(&json!("")));
        assert!(records
            .iter()
            .any(|event| event["delta"]["thinking"] == "existing reasoning"));
    }

    #[test]
    fn claude_stream_tool_ids_are_reversible_and_match_their_results() {
        let original = "provider/call:one with space";
        let mut emitter = ClaudeClientEmitter::default();
        let mut output = Vec::new();
        for event in [
            CanonicalStreamEvent::ToolCallStart {
                index: 0,
                call_id: original.to_string(),
                name: "lookup".to_string(),
            },
            CanonicalStreamEvent::ToolCallArgumentsDelta {
                index: 0,
                arguments: "{}".to_string(),
            },
            CanonicalStreamEvent::ToolResultDelta {
                index: 1,
                tool_use_id: original.to_string(),
                name: Some("lookup".to_string()),
                content: "done".to_string(),
            },
            CanonicalStreamEvent::Finish {
                finish_reason: Some("tool_calls".to_string()),
                usage: None,
            },
        ] {
            output.extend(
                emitter
                    .emit(CanonicalStreamFrame {
                        id: "m".to_string(),
                        model: "claude".to_string(),
                        event,
                    })
                    .unwrap(),
            );
        }
        let records = parse_claude_events(&output);
        let call = records
            .iter()
            .find(|event| event["content_block"]["type"] == "tool_use")
            .unwrap();
        let result = records
            .iter()
            .find(|event| event["content_block"]["type"] == "tool_result")
            .unwrap();
        let encoded = call["content_block"]["id"].as_str().unwrap();
        assert!(encoded
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'));
        assert_eq!(result["content_block"]["tool_use_id"], encoded);
        let mut provider = ClaudeProviderState::default();
        let frames = provider
            .push_line(&json!({}), data_line(call.clone()))
            .unwrap();
        assert!(frames.iter().any(|frame| matches!(&frame.event,
            CanonicalStreamEvent::ToolCallStart { call_id, .. } if call_id == original)));
    }

    #[test]
    fn claude_provider_state_emits_unknown_events_for_unknown_stream_types() {
        let mut state = ClaudeProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "future_event",
                    "payload": {
                        "kept": true
                    }
                })),
            )
            .expect("unknown stream event should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::UnknownEvent(ref payload)
                if payload.get("type").and_then(Value::as_str) == Some("future_event")
        )));
    }

    #[test]
    fn claude_provider_state_parses_thinking_deltas() {
        let mut state = ClaudeProviderState::default();
        let report_context = json!({});
        let _ = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_123",
                        "model": "claude-sonnet-4-5"
                    }
                })),
            )
            .expect("message_start should parse");
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "thinking_delta",
                        "thinking": "step by step"
                    }
                })),
            )
            .expect("thinking delta should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ReasoningDelta(ref text) if text == "step by step"
        )));
    }

    #[test]
    fn claude_provider_state_parses_signature_deltas() {
        let mut state = ClaudeProviderState::default();
        let report_context = json!({});
        let _ = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_123",
                        "model": "claude-sonnet-4-5"
                    }
                })),
            )
            .expect("message_start should parse");
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "signature_delta",
                        "signature": "sig_123"
                    }
                })),
            )
            .expect("signature delta should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ReasoningSignature(ref signature) if signature == "sig_123"
        )));
    }

    #[test]
    fn claude_provider_state_merges_start_and_delta_usage() {
        let mut state = ClaudeProviderState::default();
        let report_context = json!({});
        let _ = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_123",
                        "model": "claude-sonnet-4-5",
                        "usage": {
                            "input_tokens": 5,
                            "cache_creation_input_tokens": 59_573,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 0,
                        },
                    },
                })),
            )
            .expect("message_start should parse");
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": "end_turn",
                    },
                    "usage": {
                        "output_tokens": 162,
                    },
                })),
            )
            .expect("message_delta should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::Finish {
                usage: Some(CanonicalUsage {
                    input_tokens: 5,
                    output_tokens: 162,
                    cache_creation_tokens: 59_573,
                    cache_read_tokens: 0,
                    ..
                }),
                ..
            }
        )));
    }

    #[test]
    fn merge_claude_usage_preserves_inclusive_input_semantics() {
        let merged = super::merge_claude_usage(
            CanonicalUsage::default(),
            CanonicalUsage {
                input_tokens: 110_161,
                input_tokens_include_cache: true,
                output_tokens: 691,
                cache_read_tokens: 107_008,
                ..CanonicalUsage::default()
            },
        );

        assert!(merged.input_tokens_include_cache);
        assert_eq!(merged.total_tokens, 110_852);
    }

    #[test]
    fn interleaved_chat_tools_emit_each_claude_block_once() {
        use crate::formats::shared::stream_core::StreamingStandardFormatMatrix;

        let ctx =
            json!({"provider_api_format":"openai:chat","client_api_format":"claude:messages"});
        let mut matrix = StreamingStandardFormatMatrix::default();
        let mut events = Vec::<Value>::new();
        let calls = [
            json!({"index":0,"id":"call-a","function":{"name":"shell","arguments":"{\"cmd\":"}}),
            json!({"index":1,"id":"call-b","function":{"name":"Read","arguments":"{\"file_path\":"}}),
            json!({"index":2,"id":"call-c","function":{"name":"search","arguments":"{}"}}),
            json!({"index":1,"id":"call-b","function":{"arguments":"\"x\",\"pages\":\"\"}"}}),
            json!({"index":0,"id":"call-a","function":{"arguments":"\"a}b\"}"}}),
        ];
        for (i, call) in calls.iter().enumerate() {
            let chunk = json!({"id":"m","choices":[{"delta":{"tool_calls":[call]}}]});
            let bytes = matrix.transform_line(&ctx, data_line(chunk)).unwrap();
            if i == 0 {
                assert!(String::from_utf8_lossy(&bytes).contains("partial_json"));
            }
            events.extend(parse_claude_events(&bytes));
        }
        let finish = json!({"id":"m","choices":[{"delta":{},"finish_reason":"tool_calls"}]});
        events.extend(parse_claude_events(
            &matrix.transform_line(&ctx, data_line(finish)).unwrap(),
        ));
        events.extend(parse_claude_events(&matrix.finish(&ctx).unwrap()));
        let mut calls = Vec::new();
        let mut open: Option<(String, String, String)> = None;
        for event in events {
            match event["type"].as_str().unwrap() {
                "content_block_start" => {
                    assert!(open.is_none());
                    assert_eq!(event["index"], calls.len());
                    let block = &event["content_block"];
                    open = Some((
                        block["id"].as_str().unwrap().to_owned(),
                        block["name"].as_str().unwrap().to_owned(),
                        String::new(),
                    ));
                }
                "content_block_delta" => {
                    assert_eq!(event["index"], calls.len());
                    open.as_mut()
                        .unwrap()
                        .2
                        .push_str(event["delta"]["partial_json"].as_str().unwrap());
                }
                "content_block_stop" => {
                    assert_eq!(event["index"], calls.len());
                    let (id, name, args) = open.take().unwrap();
                    calls.push(json!([
                        id,
                        name,
                        serde_json::from_str::<Value>(&args).unwrap()
                    ]));
                }
                _ => {}
            }
        }
        assert!(open.is_none());
        assert_eq!(
            calls,
            [
                json!(["call-a", "shell", {"cmd":"a}b"}]),
                json!(["call-b", "Read", {"file_path":"x"}]),
                json!(["call-c", "search", {}]),
            ]
        );
    }

    fn parse_claude_events(bytes: &[u8]) -> Vec<Value> {
        std::str::from_utf8(bytes)
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap())
            .collect()
    }

    #[test]
    fn chat_error_never_flushes_pending_claude_tool_calls() {
        use crate::formats::shared::stream_core::StreamingStandardFormatMatrix;
        let ctx =
            json!({"provider_api_format":"openai:chat","client_api_format":"claude:messages"});
        let mut matrix = StreamingStandardFormatMatrix::default();
        for (index, id) in [(0, "first"), (1, "pending")] {
            let chunk = json!({"id":"m","choices":[{"delta":{"tool_calls":[{
                "index":index,"id":id,"function":{"name":"search","arguments":"{"}
            }]}}]});
            let emitted = matrix.transform_line(&ctx, data_line(chunk)).unwrap();
            assert!(!String::from_utf8_lossy(&emitted).contains("pending"));
        }
        let failure = json!({"error":{"message":"upstream failed","type":"server_error"}});
        let emitted = matrix.transform_line(&ctx, data_line(failure)).unwrap();
        assert!(String::from_utf8_lossy(&emitted).contains("event: error"));
        assert!(matrix.finish(&ctx).unwrap().is_empty());
    }

    #[test]
    fn incomplete_interleaved_tool_arguments_cannot_finish_as_success() {
        let mut emitter = ClaudeClientEmitter::default();
        let mut emit = |event| {
            emitter.emit(CanonicalStreamFrame {
                id: "m".into(),
                model: "m".into(),
                event,
            })
        };
        for (index, args) in [(0, "{"), (1, "{}")] {
            emit(CanonicalStreamEvent::ToolCallStart {
                index,
                call_id: format!("id-{index}"),
                name: "test".into(),
            })
            .unwrap();
            emit(CanonicalStreamEvent::ToolCallArgumentsDelta {
                index,
                arguments: args.into(),
            })
            .unwrap();
        }
        let failure = emit(CanonicalStreamEvent::Finish {
            finish_reason: Some("tool_calls".into()),
            usage: None,
        })
        .unwrap_err();
        assert!(failure.to_string().contains("invalid JSON arguments"));
    }

    #[test]
    fn claude_client_emitter_preserves_tool_identity_and_emits_thinking_blocks() {
        let mut emitter = ClaudeClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "msg_123".to_string(),
                model: "claude-sonnet-4-5".to_string(),
                event: CanonicalStreamEvent::Start,
            })
            .expect("start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "msg_123".to_string(),
                    model: "claude-sonnet-4-5".to_string(),
                    event: CanonicalStreamEvent::ReasoningDelta("step by step".to_string()),
                })
                .expect("reasoning should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "msg_123".to_string(),
                    model: "claude-sonnet-4-5".to_string(),
                    event: CanonicalStreamEvent::ReasoningSignature("sig_123".to_string()),
                })
                .expect("signature should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "msg_123".to_string(),
                    model: "claude-sonnet-4-5".to_string(),
                    event: CanonicalStreamEvent::ToolCallStart {
                        index: 0,
                        call_id: "toolu_1".to_string(),
                        name: "lookup".to_string(),
                    },
                })
                .expect("tool start should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "msg_123".to_string(),
                    model: "claude-sonnet-4-5".to_string(),
                    event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                        index: 0,
                        arguments: "{\"city\":\"Shanghai\"}".to_string(),
                    },
                })
                .expect("tool delta should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"type\":\"thinking\""));
        assert!(sse.contains("\"type\":\"thinking_delta\""));
        assert!(sse.contains("\"type\":\"signature_delta\""));
        assert!(sse.contains("\"signature\":\"sig_123\""));
        assert!(sse.contains("\"id\":\"toolu_1\""));
        assert!(sse.contains("\"name\":\"lookup\""));
        assert!(sse.contains("\"partial_json\":\"{\\\"city\\\":\\\"Shanghai\\\"}\""));
        assert!(sse.contains("\"usage\":{\"input_tokens\":0,\"output_tokens\":0}"));
    }

    #[test]
    fn claude_client_emitter_removes_empty_pages_from_read_tool_arguments() {
        let mut emitter = ClaudeClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "msg_123".to_string(),
                model: "claude-sonnet-4-5".to_string(),
                event: CanonicalStreamEvent::ToolCallStart {
                    index: 0,
                    call_id: "toolu_read".to_string(),
                    name: "Read".to_string(),
                },
            })
            .expect("tool start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "msg_123".to_string(),
                    model: "claude-sonnet-4-5".to_string(),
                    event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                        index: 0,
                        arguments: r#"{"file_path":"/tmp/a.txt","offset":1,"limit":20,"pages":""}"#
                            .to_string(),
                    },
                })
                .expect("tool delta should encode"),
        );

        let pending_sse = String::from_utf8(bytes.clone()).expect("sse should be utf8");
        assert!(!pending_sse.contains("\\\"pages\\\":\\\"\\\""));

        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "msg_123".to_string(),
                    model: "claude-sonnet-4-5".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("tool_calls".to_string()),
                        usage: None,
                    },
                })
                .expect("finish should close read tool block"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"partial_json\":\"{\\\"file_path\\\":\\\"/tmp/a.txt\\\",\\\"offset\\\":1,\\\"limit\\\":20}\""));
        assert!(!sse.contains("\\\"pages\\\":\\\"\\\""));
    }

    #[test]
    fn claude_client_emitter_preserves_empty_pages_for_other_tool_arguments() {
        let mut emitter = ClaudeClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "msg_123".to_string(),
                model: "claude-sonnet-4-5".to_string(),
                event: CanonicalStreamEvent::ToolCallStart {
                    index: 0,
                    call_id: "toolu_search".to_string(),
                    name: "Search".to_string(),
                },
            })
            .expect("tool start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "msg_123".to_string(),
                    model: "claude-sonnet-4-5".to_string(),
                    event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                        index: 0,
                        arguments: r#"{"query":"","pages":""}"#.to_string(),
                    },
                })
                .expect("tool delta should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(
            sse.contains("\"partial_json\":\"{\\\"query\\\":\\\"\\\",\\\"pages\\\":\\\"\\\"}\"")
        );
    }

    #[test]
    fn claude_client_emitter_injects_default_usage_into_finish_events() {
        let mut emitter = ClaudeClientEmitter::default();
        let bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "msg_456".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::Finish {
                    finish_reason: Some("stop".to_string()),
                    usage: None,
                },
            })
            .expect("finish should encode");

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("event: message_start"));
        assert!(sse.contains("event: message_delta"));
        assert!(sse.contains("\"stop_reason\":\"end_turn\""));
        assert!(sse.contains("\"usage\":{\"input_tokens\":0,\"output_tokens\":0}"));
    }

    #[test]
    fn claude_client_emitter_includes_cache_usage_in_finish_events() {
        let mut emitter = ClaudeClientEmitter::default();
        let bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "msg_cache".to_string(),
                model: "claude-sonnet-4-5".to_string(),
                event: CanonicalStreamEvent::Finish {
                    finish_reason: Some("stop".to_string()),
                    usage: Some(CanonicalUsage {
                        input_tokens: 10,
                        output_tokens: 2,
                        total_tokens: 12,
                        cache_creation_tokens: 5,
                        cache_read_tokens: 4,
                        ..CanonicalUsage::default()
                    }),
                },
            })
            .expect("finish should encode");

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"input_tokens\":10"));
        assert!(sse.contains("\"cache_creation_input_tokens\":5"));
        assert!(sse.contains("\"cache_read_input_tokens\":4"));
    }

    #[test]
    fn claude_client_emitter_subtracts_cache_when_input_tokens_include_cache() {
        let mut emitter = ClaudeClientEmitter::default();
        let bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "msg_cache".to_string(),
                model: "claude-sonnet-4-5".to_string(),
                event: CanonicalStreamEvent::Finish {
                    finish_reason: Some("stop".to_string()),
                    usage: Some(CanonicalUsage {
                        input_tokens: 110_161,
                        input_tokens_include_cache: true,
                        output_tokens: 691,
                        total_tokens: 110_852,
                        cache_read_tokens: 107_008,
                        reasoning_tokens: 516,
                        ..CanonicalUsage::default()
                    }),
                },
            })
            .expect("finish should encode");

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"input_tokens\":3153"));
        assert!(sse.contains("\"cache_read_input_tokens\":107008"));
        assert!(sse.contains("\"output_tokens\":691"));
    }

    #[test]
    fn claude_client_emitter_emits_image_blocks_for_media_parts() {
        let mut emitter = ClaudeClientEmitter::default();
        let bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "msg_img_123".to_string(),
                model: "claude-sonnet-4-5".to_string(),
                event: CanonicalStreamEvent::ContentPart(CanonicalContentPart::ImageUrl(
                    "data:image/png;base64,iVBORw0KGgo=".to_string(),
                )),
            })
            .expect("image should encode");

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"type\":\"image\""));
        assert!(sse.contains("\"media_type\":\"image/png\""));
        assert!(sse.contains("\"data\":\"iVBORw0KGgo=\""));
        assert!(sse.contains("event: content_block_stop"));
    }

    #[test]
    fn claude_client_emitter_emits_tool_result_blocks() {
        let mut emitter = ClaudeClientEmitter::default();
        let bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "msg_tool_result_123".to_string(),
                model: "claude-sonnet-4-5".to_string(),
                event: CanonicalStreamEvent::ToolResultDelta {
                    index: 2,
                    tool_use_id: "toolu_1".to_string(),
                    name: Some("lookup".to_string()),
                    content: "{\"ok\":true}".to_string(),
                },
            })
            .expect("tool result should encode");

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"type\":\"tool_result\""));
        assert!(sse.contains("\"tool_use_id\":\"toolu_1\""));
        assert!(sse.contains("\"name\":\"lookup\""));
        assert!(sse.contains("\"content\":\"{\\\"ok\\\":true}\""));
        assert!(sse.contains("\"canonical_index\":2"));
    }
}

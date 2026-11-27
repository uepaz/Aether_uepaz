use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};

use super::first_content::{block_has_content, payload_has_content};
use crate::ai_serving::api::{FormatId, OpenAiUsageFormat};

/// A converter can omit sealed thinking or turn a summary into a thinking block.
/// Remember that distinction for this attempt without recording a delivery time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum UpstreamReasoning {
    #[default]
    None,
    Sealed,
    Summarized,
}

impl UpstreamReasoning {
    fn observe_item(&mut self, item: &Value) {
        if item["type"] != "reasoning" {
            return;
        }
        if ["summary", "content"].iter().any(|key| {
            item[*key].as_array().is_some_and(|parts| {
                parts
                    .iter()
                    .any(|part| part["text"].as_str().is_some_and(|s| !s.is_empty()))
            })
        }) {
            *self = Self::Summarized;
        } else if *self == Self::None
            && item["encrypted_content"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        {
            *self = Self::Sealed;
        }
    }

    fn observe(&mut self, payload: &Value, kind: &str) {
        if *self == Self::Summarized {
            return;
        }
        let nonempty = |v: &Value| v.as_str().is_some_and(|s| !s.is_empty());
        match kind {
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta"
                if nonempty(&payload["delta"]) =>
            {
                *self = Self::Summarized
            }
            "response.reasoning_summary_text.done" | "response.reasoning_text.done"
                if nonempty(&payload["text"]) =>
            {
                *self = Self::Summarized
            }
            "response.output_item.added" | "response.output_item.done" => {
                self.observe_item(&payload["item"])
            }
            "response.completed" | "response.done" => {
                if let Some(items) = payload
                    .pointer("/response/output")
                    .and_then(Value::as_array)
                {
                    for item in items {
                        self.observe_item(item);
                    }
                }
            }
            "content_block_start" if payload["content_block"]["type"] == "redacted_thinking" => {
                *self = Self::Sealed;
            }
            _ => {
                if payload
                    .get("candidates")
                    .or_else(|| payload.pointer("/response/candidates"))
                    .and_then(Value::as_array)
                    .is_some_and(|candidates| {
                        candidates
                            .iter()
                            .filter_map(|c| c.pointer("/content/parts")?.as_array())
                            .flatten()
                            .any(|part| part["thought"] == true && nonempty(&part["text"]))
                    })
                {
                    *self = Self::Summarized;
                }
            }
        }
    }
}

/// Measurements live with one provider attempt and use the monotonic clock at the gateway.
#[derive(Debug, Default)]
pub(crate) struct OutputTiming {
    pub(crate) first: Option<Instant>,
    pub(crate) first_text: Option<Instant>,
    pub(crate) upstream_reasoning: UpstreamReasoning,
    http_upload: Option<std::sync::Arc<crate::request_diagnostics::HttpUpload>>,
    reported_output: Option<(u64, u64)>,
    terminal_seen: bool,
    // Compare snapshot lengths with the deltas already observed, without storing output content.
    parts: BTreeMap<(u64, u64, &'static str), usize>,
}

impl OutputTiming {
    pub(super) fn for_http() -> Self {
        Self {
            http_upload: crate::request_diagnostics::current_request_diagnostics()
                .and_then(|d| d.http_upload()),
            ..Self::default()
        }
    }

    /// Return the protocol's content predicate for the existing first-event watchdog.
    /// An arrival can carry several deltas, a replayed snapshot, or just the final usage.
    pub(crate) fn observe(&mut self, payload: &Value, event: Option<&str>, at: Instant) -> bool {
        let kind = payload["type"].as_str().or(event).unwrap_or("");
        self.upstream_reasoning.observe(payload, kind);
        if let Some(counts) = upstream_output(payload, kind) {
            self.reported_output = Some(counts);
        }
        let was_terminal = self.terminal_seen;
        self.terminal_seen |= matches!(
            kind,
            "response.completed" | "response.done" | "message_stop"
        );
        if !payload_has_content(payload, event) {
            return false;
        }
        let visible_text = has_visible_text(payload, kind);

        if was_terminal || opaque_reasoning_only(payload, kind) || !self.new_output(payload, kind) {
            return true;
        }

        let first = self.first.is_none();
        let first_text = visible_text && self.first_text.is_none();
        if first_text {
            self.first_text = Some(at);
        }
        if first || first_text {
            if let Some(upload) = &self.http_upload {
                upload.observe_output(at, visible_text);
            }
        }
        self.first.get_or_insert(at);

        true
    }

    fn new_output(&mut self, payload: &Value, kind: &str) -> bool {
        let Some(suffix) = kind.strip_prefix("response.") else {
            return true;
        };
        let index = payload["output_index"].as_u64().unwrap_or(0);
        let part = payload["content_index"]
            .as_u64()
            .or_else(|| payload["summary_index"].as_u64())
            .unwrap_or(0);
        match suffix {
            "completed" | "done" => {
                let mut new = false;
                if let Some(items) = payload
                    .pointer("/response/output")
                    .and_then(Value::as_array)
                {
                    for (i, item) in items.iter().enumerate() {
                        new |= self.item_snapshot(i as u64, item);
                    }
                }
                new
            }
            "output_item.added" | "output_item.done" => self.item_snapshot(index, &payload["item"]),
            "content_part.added"
            | "content_part.done"
            | "reasoning_summary_part.added"
            | "reasoning_summary_part.done" => self.part_snapshot(index, part, &payload["part"]),
            _ => {
                let Some((name, action)) = suffix.rsplit_once('.') else {
                    return true;
                };
                let (family, done_field) = match name {
                    "output_text" => ("text", "text"),
                    "refusal" => ("refusal", "refusal"),
                    "reasoning_text" => ("reasoning", "text"),
                    "reasoning_summary_text" => ("summary", "text"),
                    "function_call_arguments" | "mcp_call_arguments" => ("arguments", "arguments"),
                    "custom_tool_call_input" => ("tool input", "input"),
                    _ => return true,
                };
                let delta = action == "delta";
                self.note_part(
                    index,
                    part,
                    family,
                    &payload[if delta { "delta" } else { done_field }],
                    delta,
                )
            }
        }
    }

    fn item_snapshot(&mut self, index: u64, item: &Value) -> bool {
        match item["type"].as_str() {
            Some("message" | "reasoning") => {
                let mut new = false;
                for key in ["content", "summary"] {
                    if let Some(parts) = item[key].as_array() {
                        for (i, part) in parts.iter().enumerate() {
                            new |= self.part_snapshot(index, i as u64, part);
                        }
                    }
                }
                new
            }
            Some("function_call" | "custom_tool_call" | "mcp_call") => {
                let mut new = self.note_part(index, 0, "name", &item["name"], false);
                new |= self.note_part(index, 0, "arguments", &item["arguments"], false);
                new | self.note_part(index, 0, "tool input", &item["input"], false)
            }
            _ => self.part_snapshot(index, 0, item),
        }
    }

    fn part_snapshot(&mut self, index: u64, part: u64, block: &Value) -> bool {
        let (family, field) = match block["type"].as_str() {
            Some("text" | "output_text") => ("text", "text"),
            Some("summary_text") => ("summary", "text"),
            Some("reasoning_text") => ("reasoning", "text"),
            Some("refusal") => ("refusal", "refusal"),
            _ => {
                if block_has_content(block) && !opaque_block(block) {
                    return true;
                }
                return false;
            }
        };
        self.note_part(index, part, family, &block[field], false)
    }

    fn note_part(
        &mut self,
        index: u64,
        part: u64,
        family: &'static str,
        value: &Value,
        delta: bool,
    ) -> bool {
        let Some(text) = value.as_str().filter(|s| !s.is_empty()) else {
            return false;
        };
        let key = (index, part, family);
        if self.parts.len() >= 4096 && !self.parts.contains_key(&key) {
            return true;
        }
        let length = self.parts.entry(key).or_default();
        let next = if delta {
            length.saturating_add(text.len())
        } else {
            text.len()
        };
        let new = next > *length;
        *length = next.max(*length);
        new
    }

    pub(crate) fn sync_counts(body: &Value, provider_format: &str) -> Option<(u64, u64)> {
        let format = FormatId::parse(provider_format)?;
        if let Some(counts) = output_counts(body, format) {
            return Some(counts);
        }
        // A synchronous client can receive a single JSON response assembled from upstream SSE.
        if body.pointer("/metadata/stream")?.as_bool() != Some(true) {
            return None;
        }
        body["chunks"]
            .as_array()?
            .iter()
            .rev()
            .find_map(|event| upstream_output(event, event["type"].as_str().unwrap_or_default()))
    }

    pub(crate) fn counts(
        &self,
        usage: Option<&aether_contracts::StandardizedUsage>,
    ) -> Option<(u64, u64)> {
        self.reported_output.or_else(|| {
            let u = usage
                .filter(|u| u.token_source == Some(aether_contracts::UsageTokenSource::Reported))?;
            Some((
                u64::try_from(u.output_tokens).ok()?,
                u64::try_from(u.reasoning_tokens).ok()?,
            ))
        })
    }

    pub(crate) fn metadata(
        &self,
        accepted: Option<Instant>,
        sent: Option<Instant>,
        ended: Option<Instant>,
    ) -> Value {
        fn elapsed(start: Option<Instant>, end: Option<Instant>) -> Option<u64> {
            end?.checked_duration_since(start?)?
                .as_millis()
                .try_into()
                .ok()
        }
        let sent = sent.or_else(|| self.http_upload.as_ref()?.sent_at());
        let forward = self
            .http_upload
            .as_ref()
            .map(|upload| upload.forward_started_at);
        let wait_ms = |output: Option<Instant>| {
            elapsed(sent, output).or_else(|| self.http_upload.as_ref()?.wait_ms(output?))
        };
        let mut result = json!({});
        if self.first.is_some() {
            result["first_output_observed"] = true.into();
        }
        for (key, value) in [
            ("forward_start_ms", elapsed(accepted, forward)),
            ("upload_ms", elapsed(accepted, sent)),
            ("first_output_wait_ms", wait_ms(self.first)),
            ("first_text_wait_ms", wait_ms(self.first_text)),
            ("total_ms", elapsed(accepted, ended)),
        ] {
            if let Some(n) = value {
                result[key] = n.into();
            }
        }
        result
    }
}

fn upstream_output(v: &Value, kind: &str) -> Option<(u64, u64)> {
    if v.get("usageMetadata").is_some() || v.pointer("/response/usageMetadata").is_some() {
        output_counts(v, FormatId::GeminiGenerateContent)
    } else if let Some(choices) = v["choices"].as_array() {
        if choices.is_empty()
            || choices
                .iter()
                .any(|choice| choice["finish_reason"].is_string())
        {
            output_counts(v, FormatId::OpenAiChat)
        } else {
            None
        }
    } else if matches!(kind, "response.completed" | "response.done") {
        output_counts(&v["response"], FormatId::OpenAiResponses)
    } else if kind == "message_delta" {
        output_counts(v, FormatId::ClaudeMessages)
    } else {
        None
    }
}

fn output_counts(v: &Value, format: FormatId) -> Option<(u64, u64)> {
    if format == FormatId::GeminiGenerateContent {
        let m = v
            .get("usageMetadata")
            .or_else(|| v.pointer("/response/usageMetadata"))?;
        let reasoning = m["thoughtsTokenCount"].as_u64().unwrap_or(0);
        return Some((
            m["candidatesTokenCount"].as_u64()?.checked_add(reasoning)?,
            reasoning,
        ));
    }
    let usage = v.get("usage")?.as_object()?;
    let format = match format {
        FormatId::OpenAiChat => OpenAiUsageFormat::Chat,
        FormatId::OpenAiResponses | FormatId::OpenAiResponsesCompact => {
            OpenAiUsageFormat::Responses
        }
        FormatId::ClaudeMessages => {
            return Some((
                usage.get("output_tokens")?.as_u64()?,
                usage
                    .get("output_tokens_details")
                    .and_then(|d| {
                        d.get("thinking_tokens")
                            .or_else(|| d.get("reasoning_tokens"))
                    })
                    .or_else(|| usage.get("reasoning_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            ))
        }
        _ => return None,
    };
    Some((
        format.output_tokens(usage)?.as_u64()?,
        format
            .reasoning_tokens(usage)
            .and_then(Value::as_u64)
            .unwrap_or(0),
    ))
}

fn has_visible_text(payload: &Value, kind: &str) -> bool {
    fn text(value: &Value) -> bool {
        value.as_str().is_some_and(|s| !s.is_empty())
    }
    fn block(value: &Value) -> bool {
        match value["type"].as_str() {
            Some("text" | "output_text" | "text_delta") => text(&value["text"]),
            Some("refusal") => text(&value["refusal"]),
            Some("message") if value["role"].as_str().is_none_or(|r| r == "assistant") => value
                ["content"]
                .as_array()
                .is_some_and(|items| items.iter().any(block)),
            _ => false,
        }
    }
    if let Some(choices) = payload["choices"].as_array() {
        return choices.iter().any(|c| {
            let delta = c.get("delta").unwrap_or(&c["message"]);
            text(&c["text"])
                || text(&delta["content"])
                || text(&delta["refusal"])
                || delta["content"]
                    .as_array()
                    .is_some_and(|items| items.iter().any(block))
        });
    }
    if let Some(candidates) = payload
        .get("candidates")
        .or_else(|| payload.pointer("/response/candidates"))
        .and_then(Value::as_array)
    {
        return candidates
            .iter()
            .filter_map(|c| c.pointer("/content/parts")?.as_array())
            .flatten()
            .any(|part| part["thought"] != true && text(&part["text"]));
    }
    match kind {
        "response.output_text.delta" | "response.refusal.delta" => text(&payload["delta"]),
        "response.output_text.done" => text(&payload["text"]),
        "response.refusal.done" => text(&payload["refusal"]),
        "response.content_part.added" | "response.content_part.done" => block(&payload["part"]),
        "response.output_item.added" | "response.output_item.done" => block(&payload["item"]),
        "response.completed" | "response.done" => payload
            .pointer("/response/output")
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().any(block)),
        "content_block_delta" => {
            text(&payload["delta"]["text"])
                && payload["delta"]["type"]
                    .as_str()
                    .is_none_or(|s| s == "text_delta")
        }
        "content_block_start" => block(&payload["content_block"]),
        "message_start" => payload
            .pointer("/message/content")
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().any(block)),
        _ => false,
    }
}

fn opaque_block(block: &Value) -> bool {
    block["type"] == "redacted_thinking"
        || (block["type"] == "reasoning"
            && !block["summary"]
                .as_array()
                .is_some_and(|parts| parts.iter().any(block_has_content))
            && !block["content"]
                .as_array()
                .is_some_and(|parts| parts.iter().any(block_has_content)))
}

fn opaque_reasoning_only(payload: &Value, kind: &str) -> bool {
    if matches!(kind, "response.completed" | "response.done") {
        return payload
            .pointer("/response/output")
            .and_then(Value::as_array)
            .is_some_and(|items| {
                items
                    .iter()
                    .filter(|item| block_has_content(item))
                    .all(opaque_block)
            });
    }
    if kind == "message_start" {
        return payload
            .pointer("/message/content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks
                    .iter()
                    .filter(|b| block_has_content(b))
                    .all(opaque_block)
            });
    }
    payload
        .get("item")
        .or_else(|| payload.get("content_block"))
        .is_some_and(opaque_block)
}

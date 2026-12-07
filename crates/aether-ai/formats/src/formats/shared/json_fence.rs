use serde_json::Value;

use crate::protocol::canonical::{CanonicalContentBlock, CanonicalResponse, CanonicalStopReason};
use crate::protocol::stream::{CanonicalStreamEvent, CanonicalStreamFrame};

const MAX_HELD_BYTES: usize = 1024 * 1024;

/// Only explicit client format declarations authorize removing an answer fence.
pub(crate) fn requests_json(context: &Value) -> bool {
    let Some(request) = context.get("original_request_body") else {
        return false;
    };
    [
        "/response_format/type",
        "/text/format/type",
        "/output_config/format/type",
        "/output_format/type",
    ]
    .iter()
    .any(|path| {
        matches!(
            request.pointer(path).and_then(Value::as_str),
            Some("json_schema" | "json_object")
        )
    }) || request
        .pointer("/generationConfig/responseMimeType")
        .and_then(Value::as_str)
        == Some("application/json")
}

fn unfence(text: &str) -> Option<String> {
    if text.len() > MAX_HELD_BYTES {
        return None;
    }
    let trimmed = text.trim();
    let fenced = trimmed.strip_prefix("```")?.strip_suffix("```")?;
    let (tag, inner) = fenced.split_once('\n')?;
    if !tag.trim().is_empty() && !tag.trim().eq_ignore_ascii_case("json") {
        return None;
    }
    let inner = inner.trim();
    serde_json::from_str::<Value>(inner).ok()?;
    Some(inner.to_string())
}

fn complete_reason(reason: Option<&CanonicalStopReason>) -> bool {
    matches!(
        reason,
        None | Some(
            CanonicalStopReason::EndTurn
                | CanonicalStopReason::StopSequence
                | CanonicalStopReason::ToolUse
        )
    )
}

pub(crate) fn unfence_response(response: &mut CanonicalResponse) -> u32 {
    fn content(blocks: &mut [CanonicalContentBlock]) -> u32 {
        // More than one text block is not one uniquely fenced answer. Leave
        // block boundaries and annotations intact rather than guessing a join.
        if blocks
            .iter()
            .filter(|block| matches!(block, CanonicalContentBlock::Text { .. }))
            .count()
            != 1
        {
            return 0;
        }
        for block in blocks {
            if let CanonicalContentBlock::Text { text, .. } = block {
                if let Some(unwrapped) = unfence(text) {
                    *text = unwrapped;
                    return 1;
                }
            }
        }
        0
    }
    let primary = if complete_reason(response.stop_reason.as_ref()) {
        content(&mut response.content)
    } else {
        0
    };
    let mut outputs: u32 = 0;
    for output in &mut response.outputs {
        if complete_reason(
            output
                .stop_reason
                .as_ref()
                .or(response.stop_reason.as_ref()),
        ) {
            outputs = outputs.saturating_add(content(&mut output.content));
        }
    }
    if response.outputs.is_empty() {
        primary
    } else {
        outputs
    }
}

/// Hold only a possible fenced answer. A tool/content boundary flushes the
/// original text, preserving event ordering without buffering tool arguments.
#[derive(Default)]
pub(crate) struct JsonFenceStream {
    held: String,
    identity: Option<(String, String)>,
    past: bool,
    removed: u32,
}

impl JsonFenceStream {
    pub(crate) fn push(&mut self, frame: CanonicalStreamFrame) -> Vec<CanonicalStreamFrame> {
        if let CanonicalStreamEvent::TextDelta(text) = &frame.event {
            if self.past {
                return vec![frame];
            }
            if self.held.len().saturating_add(text.len()) > MAX_HELD_BYTES {
                let mut out = self.flush(false);
                self.past = true;
                out.push(frame);
                return out;
            }
            self.identity
                .get_or_insert_with(|| (frame.id.clone(), frame.model.clone()));
            self.held.push_str(text);
            let lead = self.held.trim_start_matches([' ', '\t', '\r', '\n']);
            let possible = lead.is_empty()
                || "```".starts_with(lead)
                || lead.strip_prefix("```").is_some_and(|rest| {
                    if let Some((tag, _)) = rest.split_once('\n') {
                        tag.trim().is_empty() || tag.trim().eq_ignore_ascii_case("json")
                    } else {
                        let tag = rest.trim().to_ascii_lowercase();
                        "json".starts_with(&tag)
                    }
                });
            if possible {
                Vec::new()
            } else {
                self.flush(false)
            }
        } else {
            let mut out = match &frame.event {
                CanonicalStreamEvent::Start => Vec::new(),
                CanonicalStreamEvent::Finish { finish_reason, .. } => self.flush(matches!(
                    finish_reason.as_deref(),
                    Some("stop" | "tool_calls" | "function_call")
                )),
                _ => self.flush(false),
            };
            out.push(frame);
            out
        }
    }

    pub(crate) fn flush(&mut self, complete: bool) -> Vec<CanonicalStreamFrame> {
        let Some((id, model)) = self.identity.take() else {
            return Vec::new();
        };
        self.past = true;
        let text = std::mem::take(&mut self.held);
        let text = if complete {
            unfence(&text)
                .map(|unwrapped| {
                    self.removed = self.removed.saturating_add(1);
                    unwrapped
                })
                .unwrap_or(text)
        } else {
            text
        };
        if text.is_empty() {
            Vec::new()
        } else {
            vec![CanonicalStreamFrame {
                id,
                model,
                event: CanonicalStreamEvent::TextDelta(text),
            }]
        }
    }

    pub(crate) fn take_count(&mut self) -> u32 {
        std::mem::take(&mut self.removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_fence_requires_an_explicit_request_and_one_complete_json_value() {
        for request in [
            json!({"response_format":{"type":"json_object"}}),
            json!({"text":{"format":{"type":"json_schema"}}}),
            json!({"output_config":{"format":{"type":"json_schema"}}}),
            json!({"generationConfig":{"responseMimeType":"application/json"}}),
        ] {
            assert!(requests_json(&json!({"original_request_body":request})));
        }
        assert!(!requests_json(
            &json!({"original_request_body":{"messages":[{"content":"return JSON"}]}})
        ));
        for text in [
            "```json\n{\"x\":1}\n```",
            "  ```\r\n[1,2]\r\n```  ",
            "```JSON\ntrue\n```",
        ] {
            assert!(unfence(text).is_some());
        }
        for text in [
            "```json\n{\"x\":\n```",
            "```json\n{}",
            "```text\n{}\n```",
            "```json\n{}\n```\n```json\n{}\n```",
            "prefix ```json\n{}\n```",
            "```json\n{} {}\n```",
        ] {
            assert!(unfence(text).is_none());
        }
    }

    fn text_frame(text: &str) -> CanonicalStreamFrame {
        CanonicalStreamFrame {
            id: "r".into(),
            model: "m".into(),
            event: CanonicalStreamEvent::TextDelta(text.into()),
        }
    }
    fn text(frames: Vec<CanonicalStreamFrame>) -> String {
        frames
            .into_iter()
            .filter_map(|frame| {
                if let CanonicalStreamEvent::TextDelta(text) = frame.event {
                    Some(text)
                } else {
                    None
                }
            })
            .collect()
    }

    #[test]
    fn json_fence_stream_preserves_invalid_truncated_and_oversized_answers() {
        for answer in [
            "```json\n{",
            "```json\n{}\n```\n```\n{}\n```",
            "```python\n{}\n```",
        ] {
            let mut stream = JsonFenceStream::default();
            let mut actual = text(stream.push(text_frame(answer)));
            actual.push_str(&text(stream.flush(true)));
            assert_eq!(actual, answer);
        }
        let answer = format!("```json\n\"{}\"\n```", "x".repeat(MAX_HELD_BYTES));
        let mut stream = JsonFenceStream::default();
        assert_eq!(text(stream.push(text_frame(&answer))), answer);
        assert!(stream.held.is_empty());
        let mut stream = JsonFenceStream::default();
        assert!(stream.push(text_frame("```json\n{}\n```")).is_empty());
        let truncated = stream.push(CanonicalStreamFrame {
            id: "r".into(),
            model: "m".into(),
            event: CanonicalStreamEvent::Finish {
                finish_reason: Some("length".into()),
                usage: None,
            },
        });
        assert_eq!(text(truncated), "```json\n{}\n```");
    }

    #[test]
    fn json_fence_stream_flushes_original_text_before_tools_and_unconfirmed_eof() {
        let answer = "```json\n{}\n```";
        let mut stream = JsonFenceStream::default();
        assert!(stream.push(text_frame(answer)).is_empty());
        let tool = CanonicalStreamFrame {
            id: "r".into(),
            model: "m".into(),
            event: CanonicalStreamEvent::ToolCallStart {
                index: 3,
                call_id: "call3".into(),
                name: "lookup".into(),
            },
        };
        let frames = stream.push(tool.clone());
        assert_eq!(frames, vec![text_frame(answer), tool]);
        let mut stream = JsonFenceStream::default();
        assert!(stream.push(text_frame(answer)).is_empty());
        assert_eq!(text(stream.flush(false)), answer);
    }
}

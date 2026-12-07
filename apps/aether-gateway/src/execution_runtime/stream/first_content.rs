use super::output_timing::OutputTiming;
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;

use crate::execution_runtime::StreamCandidateWatchdogProgress;

use super::commit_policy::find_sse_record_boundary;

/// 首字按完整协议事件中的实际输出判定，不把网络分块或保活当作生成进展。
pub(super) struct FirstContentObserver {
    sse: bool,
    buffered: Vec<u8>,
    observed: bool,
    oversized: bool,
    pub(super) timing: OutputTiming,
    watchdog_progress: Option<Arc<StreamCandidateWatchdogProgress>>,
}

impl FirstContentObserver {
    pub(super) fn new(sse: bool) -> Self {
        Self {
            sse,
            buffered: Vec::new(),
            observed: false,
            oversized: false,
            timing: OutputTiming::for_http(),
            // task-local 不跨转发任务传播，进度句柄必须随观察器一起交接。
            watchdog_progress: StreamCandidateWatchdogProgress::current(),
        }
    }

    #[cfg(test)]
    fn observe(&mut self, chunk: &[u8]) -> bool {
        self.observe_at(chunk, Instant::now())
    }

    pub(super) fn observe_at(&mut self, chunk: &[u8], at: Instant) -> bool {
        if chunk.is_empty() || self.oversized {
            return self.timing.first.is_some() || (!self.sse && self.observed);
        }
        if !self.sse {
            self.mark_observed();
            return true;
        }
        // Most network reads contain complete records. Borrow those bytes and retain only
        // the incomplete suffix. Resume a partial record near the longest delimiter (CRLF CRLF).
        let mut partial = std::mem::take(&mut self.buffered);
        let scan_from = partial.len().saturating_sub(3);
        let bytes = if partial.is_empty() {
            chunk
        } else {
            if partial.len().saturating_add(chunk.len())
                > crate::execution_runtime::MAX_STREAM_BODY_CAPTURE_BYTES
            {
                self.oversized = true;

                return self.timing.first.is_some();
            }
            partial.extend_from_slice(chunk);
            &partial
        };
        let mut start = 0;
        let mut scan = scan_from;
        let mut saw_content = false;
        while let Some((end, separator)) = find_sse_record_boundary(&bytes[scan..]) {
            let end = scan + end;
            if let Ok(record) = std::str::from_utf8(&bytes[start..end]) {
                saw_content |= observe_record(&mut self.timing, record, at);
            }
            start = end + separator;
            scan = start;
        }
        let remaining = bytes.len() - start;
        if remaining > crate::execution_runtime::MAX_STREAM_BODY_CAPTURE_BYTES {
            self.oversized = true;
        } else if remaining > 0 {
            if partial.is_empty() {
                self.buffered = chunk[start..].to_vec();
            } else {
                partial.drain(..start);
                self.buffered = partial;
            }
        }
        if !self.observed && saw_content {
            self.mark_observed();
        }
        // Opaque reasoning can satisfy the existing transport watchdog without exposing model output.
        self.timing.first.is_some()
    }

    fn mark_observed(&mut self) {
        if !self.observed {
            self.observed = true;
            if let Some(progress) = &self.watchdog_progress {
                progress.mark_first_content_observed();
            }
        }
    }
}

fn observe_record(timing: &mut OutputTiming, record: &str, at: Instant) -> bool {
    let lines = || record.split(['\r', '\n']);
    let event = lines().find_map(|line| line.strip_prefix("event:").map(str::trim));
    if event.is_some_and(is_control_event) {
        return false;
    }
    let mut data = lines().filter_map(|line| line.strip_prefix("data:").map(str::trim_start));
    let Some(first) = data.next() else {
        return false;
    };
    let joined;
    let json = if let Some(next) = data.next() {
        joined = std::iter::once(first)
            .chain(std::iter::once(next))
            .chain(data)
            .collect::<Vec<_>>()
            .join("\n");
        &joined
    } else {
        first
    };
    serde_json::from_str::<Value>(json).is_ok_and(|payload| timing.observe(&payload, event, at))
}

fn is_control_event(kind: &str) -> bool {
    matches!(
        kind,
        "ping"
            | "heartbeat"
            | "keepalive"
            | "error"
            | "response.created"
            | "response.in_progress"
            | "response.queued"
            | "response.failed"
            | "response.incomplete"
    )
}

fn nonempty(value: Option<&Value>) -> bool {
    value
        .and_then(Value::as_str)
        .is_some_and(|text| !text.is_empty())
}

pub(super) fn payload_has_content(payload: &Value, event: Option<&str>) -> bool {
    let kind = payload
        .get("type")
        .and_then(Value::as_str)
        .or(event)
        .unwrap_or_default();
    if is_control_event(kind) || payload.get("error").is_some_and(|error| !error.is_null()) {
        return false;
    }
    if let Some(choices) = payload.get("choices").and_then(Value::as_array) {
        return choices.iter().any(|choice| {
            nonempty(choice.get("text"))
                || choice
                    .get("delta")
                    .or_else(|| choice.get("message"))
                    .is_some_and(chat_delta_has_content)
        });
    }
    if let Some(response) = payload.get("response") {
        if payload_has_content(response, None) {
            return true;
        }
    }
    if let Some(candidates) = payload.get("candidates").and_then(Value::as_array) {
        return candidates
            .iter()
            .filter_map(|candidate| {
                candidate
                    .pointer("/content/parts")
                    .and_then(Value::as_array)
            })
            .flatten()
            .any(|part| {
                nonempty(part.get("text"))
                    || nonempty(part.pointer("/functionCall/name"))
                    || nonempty(part.pointer("/functionResponse/name"))
                    || nonempty(part.pointer("/inlineData/data"))
                    || nonempty(part.pointer("/fileData/fileUri"))
                    || nonempty(part.pointer("/executableCode/code"))
                    || nonempty(part.pointer("/codeExecutionResult/output"))
            });
    }
    match kind {
        "message_start" => payload
            .pointer("/message/content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| blocks.iter().any(block_has_content)),
        "content_block_start" => payload.get("content_block").is_some_and(block_has_content),
        "content_block_delta" => payload.get("delta").is_some_and(|delta| {
            nonempty(delta.get("text"))
                || nonempty(delta.get("thinking"))
                || nonempty(delta.get("partial_json"))
        }),
        "response.output_text.delta"
        | "response.refusal.delta"
        | "response.reasoning_text.delta"
        | "response.reasoning_summary_text.delta"
        | "response.function_call_arguments.delta"
        | "response.custom_tool_call_input.delta"
        | "response.output_audio.delta"
        | "response.audio.delta"
        | "response.output_audio_transcript.delta"
        | "response.audio_transcript.delta" => nonempty(payload.get("delta")),
        "response.output_item.added" | "response.output_item.done" => {
            payload.get("item").is_some_and(block_has_content)
        }
        "response.content_part.added"
        | "response.content_part.done"
        | "response.reasoning_summary_part.added"
        | "response.reasoning_summary_part.done" => {
            payload.get("part").is_some_and(block_has_content)
        }
        "response.image_generation_call.partial_image"
        | "image_generation.partial_image"
        | "image_generation.completed" => {
            nonempty(payload.get("partial_image_b64")) || nonempty(payload.get("b64_json"))
        }
        "response.completed" | "response.done" => payload
            .pointer("/response/output")
            .and_then(Value::as_array)
            .is_some_and(|items| items.iter().any(block_has_content)),
        kind if kind.starts_with("response.") && kind.ends_with(".delta") => {
            nonempty(payload.get("delta"))
        }
        kind if kind.starts_with("response.") && kind.ends_with(".done") => {
            ["text", "arguments", "input", "refusal", "transcript"]
                .iter()
                .any(|key| nonempty(payload.get(key)))
        }
        _ => false,
    }
}

fn chat_delta_has_content(delta: &Value) -> bool {
    [
        "content",
        "reasoning_content",
        "reasoning",
        "reasoning_text",
        "thinking",
        "refusal",
    ]
    .iter()
    .any(|key| nonempty(delta.get(key)))
        || delta
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| parts.iter().any(block_has_content))
        || delta
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(|calls| {
                calls
                    .iter()
                    .any(|call| call.get("function").is_some_and(function_has_content))
            })
        || delta.get("function_call").is_some_and(function_has_content)
        || nonempty(delta.pointer("/audio/data"))
        || nonempty(delta.pointer("/audio/transcript"))
}

fn function_has_content(function: &Value) -> bool {
    nonempty(function.get("name")) || nonempty(function.get("arguments"))
}

pub(super) fn block_has_content(block: &Value) -> bool {
    match block
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
    {
        "text" | "output_text" | "summary_text" | "reasoning_text" => nonempty(block.get("text")),
        "thinking" => nonempty(block.get("thinking")),
        "redacted_thinking" => nonempty(block.get("data")),
        "refusal" => nonempty(block.get("refusal")),
        "tool_use" | "server_tool_use" | "function_call" | "custom_tool_call" | "mcp_call" => {
            nonempty(block.get("name"))
                || nonempty(block.get("arguments"))
                || nonempty(block.get("input"))
        }
        "reasoning" => {
            nonempty(block.get("encrypted_content"))
                || block
                    .get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|parts| parts.iter().any(block_has_content))
                || block
                    .get("summary")
                    .and_then(Value::as_array)
                    .is_some_and(|parts| parts.iter().any(block_has_content))
        }
        "message" => block
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| parts.iter().any(block_has_content)),
        "image_generation_call" => nonempty(block.get("result")),
        "audio" | "output_audio" => nonempty(block.get("data")),
        "image" | "image_url" | "output_image" => {
            nonempty(block.get("url"))
                || nonempty(block.get("image_url"))
                || nonempty(block.pointer("/image_url/url"))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn reasoning_text_counts_as_output_but_not_visible_answer_text() {
        let mut observer = super::FirstContentObserver::new(true);
        assert!(observer
            .observe(b"data: {\"choices\":[{\"delta\":{\"reasoning_text\":\"thinking\"}}]}\n\n"));
        assert!(observer.timing.first.is_some());
        assert!(observer.timing.first_text.is_none());
        assert!(super::payload_has_content(
            &serde_json::json!({"choices":[{"message":{"reasoning_text":"thinking"}}]}),
            None
        ));
    }

    use super::FirstContentObserver;

    #[test]
    fn speed_uses_provider_reported_usage_in_its_native_protocol() {
        use serde_json::json;
        let read = super::OutputTiming::sync_counts;
        let openai = json!({"usage":{"completion_tokens":101,"output_tokens":99,"completion_tokens_details":{"reasoning_tokens":7},"output_tokens_details":{"reasoning_tokens":9}}});
        assert_eq!(read(&openai, "openai:chat"), Some((101, 7)));
        assert_eq!(read(&openai, "openai:responses"), Some((99, 9)));
        assert_eq!(
            read(
                &json!({"usage":{"output_tokens":42,"output_tokens_details":{"thinking_tokens":5}}}),
                "claude:messages"
            ),
            Some((42, 5))
        );
        assert_eq!(
            read(
                &json!({"response":{"usageMetadata":{"candidatesTokenCount":50,"thoughtsTokenCount":5}}}),
                "gemini:generate_content"
            ),
            Some((55, 5))
        );
        assert_eq!(
            read(&json!({"usage":{"input_tokens":200}}), "openai:responses"),
            None
        );
        let captured = json!({"metadata":{"stream":true},"chunks":[
            {"type":"response.created","response":{"usage":{"output_tokens":1}}},
            {"type":"response.completed","response":{"usage":{
                "output_tokens":1650,"output_tokens_details":{"reasoning_tokens":150}
            }}}
        ]});
        assert_eq!(read(&captured, "openai:responses"), Some((1650, 150)));
        let partial = json!({"metadata":{"stream":true},"chunks":[
            {"choices":[{"delta":{"content":"a"}}],"usage":{"completion_tokens":1}}
        ]});
        assert_eq!(read(&partial, "openai:chat"), None);
    }

    #[tokio::test]
    async fn forwarding_fallback_publishes_reasoning_before_text() {
        use crate::request_diagnostics::{
            current_request_diagnostics, record_request_accepted_at, scope_request_diagnostics,
        };
        use serde_json::json;
        use std::time::{Duration, Instant};

        scope_request_diagnostics(async {
            let start = Instant::now();
            let at = |ms| start + Duration::from_millis(ms);
            record_request_accepted_at(start);
            let diagnostics = current_request_diagnostics().unwrap();
            let (tx, rx) = std::sync::mpsc::channel();
            diagnostics.set_http_timing_publisher(move |timing| tx.send(timing).unwrap());
            diagnostics.start_http_forward(at(1200), false).unwrap();
            let mut timing = super::OutputTiming::for_http();
            for setup in [
                json!({"type":"response.created"}),
                json!({"type":"ping"}),
                json!({"choices":[{"delta":{"role":"assistant"}}]}),
            ] {
                timing.observe(&setup, None, at(1400));
            }
            let started = rx.try_recv().unwrap();
            assert!(started.get("first_output_wait_ms").is_none());
            assert!(rx.try_recv().is_err());
            timing.observe(&json!({"type":"response.reasoning_text.delta","delta":"thinking","usage":{"output_tokens":1}}), None, at(2200));
            let waiting = timing.metadata(Some(start), None, None);
            assert_eq!(waiting["first_output_wait_ms"], 1000);
            assert!(waiting.get("first_text_wait_ms").is_none());
            let reasoning = rx.try_recv().unwrap();
            assert_eq!(reasoning["first_output_wait_ms"], 1000);
            assert!(reasoning.get("first_text_wait_ms").is_none());
            timing.observe(&json!({"type":"response.output_text.delta","delta":"answer"}), None, at(4200));
            let text = rx.try_recv().unwrap();
            assert_eq!(text["first_output_wait_ms"], 1000);
            assert_eq!(text["first_text_wait_ms"], 3000);
            timing.observe(&json!({"type":"response.completed","response":{"usage":{"output_tokens":101}}}), None, at(6200));
            for end in [6600, 16600] {
                let result = timing.metadata(Some(start), None, Some(at(end)));
                assert_eq!(result["forward_start_ms"], 1200);
                assert!(result.get("upload_ms").is_none());
                assert_eq!(result["first_text_wait_ms"], 3000);


                assert_eq!(result["total_ms"], end);
            }
        }).await;
    }

    #[test]
    fn output_interval_ignores_setup_replayed_snapshots_and_downstream_tail() {
        use serde_json::json;
        use std::time::{Duration, Instant};
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut t = super::OutputTiming::default();
        t.observe(
            &json!({"type":"response.created","response":{}}),
            None,
            at(1500),
        );
        t.observe(&json!({"type":"response.reasoning_text.delta","delta":"thinking", "usage":{"output_tokens":1}}), None, at(4200));
        t.observe(
            &json!({"type":"response.output_text.delta","delta":"answer"}),
            None,
            at(6200),
        );
        t.observe(
            &json!({"type":"response.output_text.done","text":"answer"}),
            None,
            at(6300),
        );
        t.observe(&json!({"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"answer"}]}],"usage":{"output_tokens":101,"output_tokens_details":{"reasoning_tokens":0}}}}), None, at(6500));
        for end in [6600, 16600] {
            let m = t.metadata(Some(start), Some(at(1200)), Some(at(end)));
            assert_eq!(
                m,
                json!({"first_output_observed":true,"upload_ms":1200,"first_output_wait_ms":3000,"first_text_wait_ms":5000,"total_ms":end})
            );
        }
    }

    #[test]
    fn a_tool_snapshot_counts_only_new_arguments_and_ignores_the_terminal_replay() {
        use serde_json::json;
        use std::time::{Duration, Instant};
        let start = Instant::now();
        let mut t = super::OutputTiming::default();
        let tool = |args: &str| json!({"type":"function_call","name":"find","arguments":args});
        t.observe(
            &json!({"type":"response.output_item.added","item":tool("")}),
            None,
            start,
        );
        t.observe(
            &json!({"type":"response.output_item.done","item":tool("{}")}),
            None,
            start + Duration::from_secs(2),
        );
        t.observe(&json!({"type":"response.completed","response":{"output":[tool("{}")],"usage":{"output_tokens":3}}}), None, start + Duration::from_secs(12));
        let result = t.metadata(Some(start), Some(start), None);
        assert!(result.get("first_text_wait_ms").is_none());
    }

    #[test]
    fn first_reasoning_or_tool_output_precedes_answer_text_across_stream_protocols() {
        use serde_json::json;
        use std::time::{Duration, Instant};
        let sent = Instant::now();
        for (interim, answer) in [
            (
                json!({"choices":[{"delta":{"reasoning_content":"plan"}}]}),
                json!({"choices":[{"delta":{"content":"answer"}}]}),
            ),
            (
                json!({"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{}"}}),
                json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"answer"}}),
            ),
            (
                json!({"response":{"candidates":[{"content":{"parts":[{"thought":true,"text":"plan"}]}}]}}),
                json!({"response":{"candidates":[{"content":{"parts":[{"text":"answer"}]}}]}}),
            ),
            (
                json!({"type":"response.function_call_arguments.delta","delta":"{}"}),
                json!({"type":"response.output_text.delta","delta":"answer"}),
            ),
        ] {
            let mut timing = super::OutputTiming::default();
            assert!(timing.observe(&interim, None, sent + Duration::from_secs(2)));
            assert!(timing.first_text.is_none());
            assert!(timing.observe(&answer, None, sent + Duration::from_secs(5)));
            timing.observe(&answer, None, sent + Duration::from_secs(7));
            let measured = timing.metadata(Some(sent), Some(sent), None);
            assert_eq!(measured["first_output_wait_ms"], 2000);
            assert_eq!(measured["first_text_wait_ms"], 5000);
        }
    }

    #[tokio::test]
    async fn first_content_progress_survives_forwarding_task_handoff() {
        let progress = crate::execution_runtime::StreamCandidateWatchdogProgress::shared();
        progress
            .clone()
            .scope(async {
                let mut observer = FirstContentObserver::new(true);
                let progress_for_task = progress.clone();
                tokio::spawn(async move {
                    assert!(!observer.observe(b": keepalive\n\n"));
                    assert!(!progress_for_task.first_content_observed());
                    assert!(observer
                        .observe(b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"));
                })
                .await
                .unwrap();
            })
            .await;
        assert!(progress.first_content_observed());
    }

    #[test]
    fn heartbeats_setup_empty_deltas_errors_and_terminal_markers_are_not_first_content() {
        let mut observer = FirstContentObserver::new(true);
        for chunk in [
            ": keepalive\r\n\r\n", "event: ping\ndata: {\"type\":\"ping\"}\n\n",
            "data: {\"type\":\"heartbeat\"}\n\n", "data: {\"type\":\"response.created\"}\n\n",
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0}]}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens_details\":{\"reasoning_tokens\":31}}}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"\"}\n\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"signature_delta\",\"signature\":\"abc\"}}\n\n",
            "data: {\"error\":{\"message\":\"busy\"}}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"output_tokens_details\":{\"reasoning_tokens\":31}}}}\n\n",
            "data: [DONE]\n\n",
        ] { assert!(!observer.observe(chunk.as_bytes()), "{chunk}"); }
    }

    #[test]
    fn fragmented_text_thinking_and_tools_establish_first_content_across_protocols() {
        for chunk in [
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"name\":\"search\"}}]}}]}\n\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello\"}\n\n",
            "data: {\"type\":\"response.refusal.delta\",\"delta\":\"declined\"}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"delta\":\"{}\"}\n\n",
            "data: {\"type\":\"response.output_text.done\",\"text\":\"hello\"}\n\n",
            "data: {\"type\":\"image_generation.completed\",\"b64_json\":\"aGk=\"}\n\n",
            "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"thinking\"}}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hello\"}]}}]}\n\n",
            "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"search\"}}]}}]}}\r\n\r\n",
        ] {
            for split in 1..chunk.len() - 1 {
                let mut observer = FirstContentObserver::new(true);
                observer.observe(&chunk.as_bytes()[..split]);
                assert!(observer.observe(&chunk.as_bytes()[split..]), "split={split}: {chunk}");
            }
        }
    }
}

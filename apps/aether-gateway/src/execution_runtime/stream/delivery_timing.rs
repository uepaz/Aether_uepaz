use super::UpstreamReasoning;
use serde_json::{json, Value};
use std::time::Instant;

const READ_LIMIT: usize = 8 << 20;
const MARK_LIMIT: usize = 1 << 16;

/// Magpie's firstToken observations on the bytes handed to the HTTP writer / WS sink.
/// Retains times and cumulative event sizes, never the body after a complete event.
#[derive(Debug, Default)]
pub(crate) struct DeliveryTiming {
    first: u64,
    text: u64,
    think: u64,
    last_think: u64,
    saw_reasoning: bool,
    marked: bool,
    hidden: bool,
    again: bool,
    read: usize,
    pending: Vec<u8>,
    flow: Vec<(u64, usize)>,
    bytes: usize,
    off: bool,
}

#[derive(Default)]
struct Kind {
    content: bool,
    text: bool,
    reasoning: bool,
    summary: bool,
    hidden: bool,
    marker: bool,
}

fn filled(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        _ => true,
    }
}

fn classify(v: &Value, typ: &str) -> Kind {
    let d = &v["delta"];
    let mut k = Kind::default();
    let item = &v["item"];
    let block_type = v
        .pointer("/content_block/type")
        .and_then(Value::as_str)
        .unwrap_or("");
    k.hidden = item["encrypted_content"]
        .as_str()
        .is_some_and(|s| !s.is_empty())
        || block_type == "redacted_thinking";
    k.marker = (typ.starts_with("response.output_item.") && item["type"] == "reasoning")
        || (typ == "content_block_start" && matches!(block_type, "thinking" | "redacted_thinking"));
    match typ {
        "content_block_delta" => {
            k.text = filled(&d["text"]);
            k.reasoning = !k.text && filled(&d["thinking"]);
            k.content = k.text || k.reasoning || filled(&d["partial_json"]);
        }
        "content_block_start" => k.content = matches!(block_type, "tool_use" | "server_tool_use"),
        "response.output_text.delta" | "response.refusal.delta" => {
            k.text = filled(d);
            k.content = k.text;
        }
        "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
            k.reasoning = filled(d);
            k.content = k.reasoning;
            k.summary = typ == "response.reasoning_summary_text.delta";
        }
        "response.function_call_arguments.delta" | "response.custom_tool_call_input.delta" => {
            k.content = filled(d)
        }
        "response.output_item.added" => {
            k.content = matches!(
                item["type"].as_str(),
                Some("function_call" | "custom_tool_call")
            )
        }
        _ => {
            if let Some(cs) = v["choices"].as_array() {
                for c in cs {
                    let d = &c["delta"];
                    k.reasoning |= filled(&d["reasoning_content"])
                        || filled(&d["reasoning"])
                        || filled(&d["reasoning_text"]);
                    if filled(&d["content"]) || filled(&d["refusal"]) {
                        k.text = true;
                        k.content = true;
                        break;
                    }
                    k.content |=
                        k.reasoning || filled(&d["tool_calls"]) || filled(&d["function_call"]);
                }
            }
            if let Some(cs) = v
                .get("candidates")
                .or_else(|| v.pointer("/response/candidates"))
                .and_then(Value::as_array)
            {
                for p in cs
                    .iter()
                    .filter_map(|c| c.pointer("/content/parts")?.as_array())
                    .flatten()
                {
                    let thought = p["thought"] == true;
                    if filled(&p["text"]) && !thought {
                        k.content = true;
                        k.text = true;
                        break;
                    }
                    if filled(&p["text"]) || filled(&p["functionCall"]) {
                        k.content = true;
                        k.reasoning |= thought && filled(&p["text"]);
                        k.summary |= thought;
                    }
                }
            }
        }
    }
    k
}

fn millis(start: Instant, end: Instant) -> u64 {
    end.saturating_duration_since(start)
        .as_millis()
        .clamp(1, u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    #[test]
    fn reasoning_text_uses_existing_reasoning_delivery_classification() {
        let payload = serde_json::json!({"choices":[{"delta":{"reasoning_text":"thinking"}}]});
        let kind = super::classify(&payload, "");
        assert!(kind.reasoning);
        assert!(kind.content);
        assert!(!kind.text);
    }

    use super::*;
    use std::time::Duration;

    #[test]
    fn hidden_summary_and_answer_use_delivered_time_and_terminal_tail() {
        let start = Instant::now();
        let mut t = DeliveryTiming::default();
        let at = |ms| start + Duration::from_millis(ms);
        t.sse(start, at(500), b"event: response.created\ndata: {}\n\n");
        t.sse(start,at(2200),b"data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"summary\"}\r\n\r\n");
        for i in 0..11 {
            let text = b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"x\"}\n\n";
            let now = at(3000 + i * 100);
            let (prefix, suffix) = text.split_at(10);
            t.sse(start, now, prefix);
            t.sse(start, now, suffix);
        }
        let before = t.facts(
            start,
            at(4100),
            (296, 200),
            "openai:responses",
            "openai:responses",
            UpstreamReasoning::None,
        );
        let after = t.facts(
            start,
            at(14100),
            (296, 200),
            "openai:responses",
            "openai:responses",
            UpstreamReasoning::None,
        );
        assert_eq!(before["ttft_ms"], 2200);
        assert_eq!(before["first_text_ms"], 3000);
        assert_eq!(before["first_reasoning_ms"], 0);
        assert_eq!(before["reasoning_hidden"], true);
        assert_eq!(before["output_tokens"], 296);
        assert_eq!(before["reasoning_tokens"], 200);
        assert_eq!(before["duration_ms"], 4100);
        assert_eq!(before["flow_ms"], 1000);
        assert_eq!(after["duration_ms"], 14100);
        assert_eq!(after["flow_ms"], before["flow_ms"]);
    }

    #[test]
    fn reasoning_start_and_paced_reasoning_are_distinct_from_ttft() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        for (gap, expected) in [(99, 0), (100, 1000)] {
            let mut t = DeliveryTiming::default();
            for ms in [1000, 1000 + gap] {
                t.websocket(
                    start,
                    at(ms),
                    r#"{"choices":[{"delta":{"reasoning_content":"think"}}]}"#,
                );
            }
            let m = t.facts(
                start,
                at(2000),
                (40, 0),
                "openai:chat",
                "openai:chat",
                UpstreamReasoning::None,
            );
            assert_eq!(m["first_reasoning_ms"], expected);
            assert_eq!(m["reasoning_hidden"], true);
            assert_eq!(m["ttft_ms"], 1000);
        }
        let mut t = DeliveryTiming::default();
        t.websocket(
            start,
            at(300),
            r#"{"type":"response.output_item.added","item":{"type":"reasoning"}}"#,
        );
        t.websocket(
            start,
            at(900),
            r#"{"type":"response.output_item.added","item":{"type":"function_call","name":"run"}}"#,
        );
        let m = t.facts(
            start,
            at(2000),
            (40, 20),
            "openai:responses",
            "openai:responses",
            UpstreamReasoning::None,
        );
        assert_eq!(m["first_reasoning_ms"], 300);
        assert_eq!(m["ttft_ms"], 900);
        assert_eq!(m["first_text_ms"], 0);
    }

    #[test]
    fn websocket_observes_the_outer_event_and_nested_events_in_delivery_order() {
        let start = Instant::now();
        let mut t = DeliveryTiming::default();
        let at = start + Duration::from_millis(500);
        let outer = json!({"type":"response.output_text.delta","delta":"answer"});
        let inner = json!({"type":"response.reasoning_text.delta","delta":"thought"});
        let mut frame = outer.clone();
        frame["chunks"] = json!([inner]);
        t.websocket(start, at, &frame.to_string());
        assert_eq!(t.text, 500);
        assert!(t.again, "the nested reasoning followed the outer text");
        assert_eq!(t.bytes, outer.to_string().len() + inner.to_string().len());
    }

    #[test]
    fn text_after_a_translated_summary_supersedes_the_preamble() {
        let start = Instant::now();
        let mut t = DeliveryTiming::default();
        let at = |ms| start + Duration::from_millis(ms);
        for (ms, payload) in [
            (
                100,
                json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"preamble"}}),
            ),
            (
                1000,
                json!({"type":"content_block_start","content_block":{"type":"thinking"}}),
            ),
            (
                1100,
                json!({"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"summary"}}),
            ),
            (
                2000,
                json!({"type":"content_block_delta","delta":{"type":"text_delta","text":"answer"}}),
            ),
        ] {
            t.websocket(start, at(ms), &payload.to_string());
        }
        let m = t.facts(
            start,
            at(3000),
            (40, 20),
            "openai:responses",
            "claude:messages",
            UpstreamReasoning::Summarized,
        );
        assert_eq!(m["ttft_ms"], 100);
        assert_eq!(m["first_reasoning_ms"], 0);
        assert_eq!(m["first_text_ms"], 2000);
        assert_eq!(m["reasoning_hidden"], true);
    }

    #[test]
    fn converted_tool_only_reply_retains_source_reasoning_even_without_a_reasoning_count() {
        use super::super::OutputTiming;
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut delivered = DeliveryTiming::default();
        delivered.sse(start, at(600), b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"name\":\"run\"}}]}}]}\n\n");
        delivered.sse(start, at(1500), b"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"{}\"}}]}}]}\n\n");
        for (source, event, expected) in [
            (
                "openai:responses",
                json!({"type":"response.output_item.done","item":{"type":"reasoning","encrypted_content":"opaque","summary":[]}}),
                true,
            ),
            (
                "openai:responses",
                json!({"type":"response.reasoning_summary_text.delta","delta":"summary"}),
                true,
            ),
            (
                "openai:responses",
                json!({"type":"response.completed","response":{"output":[{"type":"reasoning","summary":[{"type":"summary_text","text":"summary"}]}]}}),
                true,
            ),
            (
                "gemini:generate_content",
                json!({"response":{"candidates":[{"content":{"parts":[{"functionCall":{"name":"run"}},{"thought":true,"text":"summary"}]}}]}}),
                true,
            ),
            (
                "claude:messages",
                json!({"type":"content_block_start","content_block":{"type":"redacted_thinking","data":"opaque"}}),
                true,
            ),
            (
                "openai:responses",
                json!({"type":"response.output_item.added","item":{"type":"reasoning","summary":[]}}),
                false,
            ),
            (
                "openai:responses",
                json!({"type":"response.reasoning_summary_text.delta","delta":""}),
                false,
            ),
        ] {
            let mut upstream = OutputTiming::default();
            upstream.observe(&event, None, at(100));
            let facts = delivered.facts(
                start,
                at(1800),
                (80, 0),
                source,
                "openai:chat",
                upstream.upstream_reasoning,
            );
            assert_eq!(facts["reasoning_hidden"], expected, "{event}");
            assert_eq!(facts["ttft_ms"], 600);
            assert_eq!(facts["first_text_ms"], 0);
            assert_eq!(facts["first_reasoning_ms"], 0);
            assert_eq!(facts["output_tokens"], 80);
            assert_eq!(facts["reasoning_tokens"], 0);
        }
    }
}

impl DeliveryTiming {
    fn accept(&mut self, n: usize) -> bool {
        if self.off {
            return false;
        }
        self.read = self.read.saturating_add(n);
        if self.read > READ_LIMIT {
            self.off = true;
            self.pending = Vec::new();
            self.flow = Vec::new();
            return false;
        }
        true
    }
    pub(crate) fn sse(&mut self, start: Instant, at: Instant, chunk: &[u8]) {
        if chunk.is_empty() || !self.accept(chunk.len()) {
            return;
        }
        let mut buffered = std::mem::take(&mut self.pending);
        let old = buffered.len();
        let data = if old == 0 {
            chunk
        } else {
            buffered.extend_from_slice(chunk);
            &buffered
        };
        let mut from = 0;
        let mut i = old.saturating_sub(3);
        while i < data.len() && !self.off {
            if data[i] == b'\n' {
                let rest = &data[i + 1..];
                let n = if rest.starts_with(b"\n") {
                    1
                } else if rest.starts_with(b"\r\n") {
                    2
                } else {
                    i += 1;
                    continue;
                };
                let end = i + 1 + n;
                self.sse_record(millis(start, at), &data[from..end]);
                from = end;
                i = end;
                continue;
            }
            i += 1;
        }
        if !self.off && from < data.len() {
            if old > 0 && from == 0 {
                self.pending = buffered;
            } else {
                self.pending = data[from..].to_vec();
            }
        }
    }
    fn sse_record(&mut self, ms: u64, ev: &[u8]) {
        let Ok(record) = std::str::from_utf8(ev) else {
            return;
        };
        let mut lines = record
            .lines()
            .filter_map(|l| l.strip_prefix("data:").map(str::trim));
        let Some(first) = lines.next() else { return };
        let joined;
        let data = if let Some(next) = lines.next() {
            joined = std::iter::once(first)
                .chain(std::iter::once(next))
                .chain(lines)
                .collect::<Vec<_>>()
                .join("\n");
            &joined
        } else {
            first
        };
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            return;
        };
        let name = record
            .lines()
            .find_map(|l| l.strip_prefix("event:").map(str::trim))
            .unwrap_or("");
        self.event(
            ms,
            &v,
            name,
            ev.len(),
            record.contains("delta") || record.contains("\"parts\""),
        );
    }
    pub(crate) fn websocket(&mut self, start: Instant, at: Instant, text: &str) {
        if !self.accept(text.len()) {
            return;
        }
        let Ok(mut value) = serde_json::from_str::<Value>(text) else {
            return;
        };
        let ms = millis(start, at);
        if let Some(Value::Array(events)) = value.as_object_mut().and_then(|o| o.remove("chunks")) {
            // A Codex envelope can itself be a protocol event. Keep its bytes
            // separate so the inner events do not inflate its flow mark.
            if value["type"].is_string() {
                self.websocket_event(ms, &value, &value.to_string());
            }
            for event in events {
                self.websocket_event(ms, &event, &event.to_string());
            }
        } else {
            self.websocket_event(ms, &value, text);
        }
    }
    fn websocket_event(&mut self, ms: u64, event: &Value, wire: &str) {
        self.event(
            ms,
            event,
            "",
            wire.len(),
            wire.contains("delta") || wire.contains("\"parts\""),
        );
    }
    fn event(&mut self, ms: u64, v: &Value, name: &str, n: usize, flow_content: bool) {
        if self.off {
            return;
        }
        let typ = v["type"].as_str().unwrap_or(name);
        // A full Responses completion is a replay; keys such as delta in user text do not make it new output.
        if matches!(
            typ,
            "response.completed" | "response.failed" | "response.incomplete" | "response.done"
        ) {
            return;
        }
        let k = classify(v, typ);
        self.hidden |= k.hidden;
        if k.reasoning {
            self.saw_reasoning = true;
        }
        if k.marker || k.hidden || (k.reasoning && !k.summary) {
            if self.think == 0 {
                self.think = ms;
                self.marked = k.marker || k.hidden;
            }
            self.last_think = ms;
        }
        if self.text > 0 {
            if k.marker || k.hidden || k.reasoning {
                self.again = true;
            } else if flow_content && self.again {
                self.text = ms;
                self.again = false;
            }
            if flow_content {
                self.mark(ms, n);
            }
        } else if k.content {
            if self.first == 0 {
                self.first = ms;
            }
            self.mark(ms, n);
            if k.text {
                self.text = ms;
            }
        }
    }
    fn mark(&mut self, ms: u64, n: usize) {
        self.bytes += n;
        if let Some((last, size)) = self.flow.last_mut() {
            if *last == ms {
                *size = self.bytes;
                return;
            }
        }
        if self.flow.len() >= MARK_LIMIT {
            self.flow = Vec::new();
            self.off = true;
            return;
        }
        self.flow.push((ms, self.bytes));
    }
    fn flow_ms(&self, from: u64) -> u64 {
        if self.off || from == 0 {
            return 0;
        }
        let split = self.flow.partition_point(|(t, _)| *t < from);
        let base = split.checked_sub(1).map(|i| self.flow[i].1).unwrap_or(0);
        let total = self.bytes - base;
        if total == 0 {
            return 0;
        }
        let marks = &self.flow[split..];
        let at = |p| marks[marks.partition_point(|(_, sum)| (*sum - base) * 100 < total * p)].0;
        ((at(90) - at(10)) * 10 / 8).max(1)
    }
    pub(crate) fn facts(
        &self,
        start: Instant,
        end: Instant,
        (output, reasoning): (u64, u64),
        source: &str,
        client: &str,
        upstream_reasoning: UpstreamReasoning,
    ) -> Value {
        let summary_source = source.contains("responses")
            || source.starts_with("gemini:")
            || source.starts_with("code_assist:");
        let converted = source != client;
        let translated_summary = converted
            && summary_source
            && (self.saw_reasoning || upstream_reasoning == UpstreamReasoning::Summarized);
        let first_reasoning = if self.think > 0
            && !translated_summary
            && (self.marked || self.last_think.saturating_sub(self.think) >= 100)
        {
            self.think
        } else {
            0
        };
        json!({"output_tokens":output,"reasoning_tokens":reasoning,"duration_ms":millis(start,end),"ttft_ms":self.first,"first_text_ms":self.text,"first_reasoning_ms":first_reasoning,
            "reasoning_hidden":self.hidden || translated_summary
                || converted && upstream_reasoning == UpstreamReasoning::Sealed
                || self.saw_reasoning && (reasoning==0 || summary_source),
            "flow_ms":self.flow_ms(if reasoning>0 && self.text>0{self.text}else{self.first})})
    }
}

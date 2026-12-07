//! Narrow compatibility for native Chat SSE. Unchanged records retain their
//! exact bytes; ambiguous tool identities and unfamiliar payloads are untouched.

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

const MAX_RECORD_BYTES: usize = 16 * 1024 * 1024;
const MAX_CHOICES: usize = 64;
const MAX_CALLS: usize = 1024;
const MAX_IDENTITY_BYTES: usize = 1024;
const MAX_ARGUMENT_PREFIX_BYTES: usize = 64 * 1024;

#[derive(Default)]
pub(crate) struct ChatStreamTidy {
    buffered: Vec<u8>,
    scan: usize,
    line_start: usize,
    disabled: bool,
    choices: BTreeMap<u64, ChoiceState>,
    display_model: Option<String>,
    repaired: usize,
}

impl ChatStreamTidy {
    pub(crate) fn new(display_model: Option<String>) -> Self {
        Self {
            display_model,
            ..Self::default()
        }
    }

    pub(crate) fn push_chunk(&mut self, chunk: &[u8]) -> Vec<u8> {
        if self.disabled {
            return chunk.to_vec();
        }
        let mut output = Vec::new();
        for part in chunk.chunks(8192) {
            if self.disabled {
                output.extend_from_slice(part);
                continue;
            }
            self.buffered.extend_from_slice(part);
            self.drain(false, &mut output);
            if self.buffered.len() > MAX_RECORD_BYTES {
                // This is optional compatibility, not a reason to truncate or
                // reject a native provider's otherwise opaque stream.
                self.disabled = true;
                self.choices.clear();
                output.append(&mut self.buffered);
            }
        }
        output
    }

    pub(crate) fn finish(&mut self) -> Vec<u8> {
        let mut output = Vec::new();
        self.drain(true, &mut output);
        if !self.buffered.is_empty() {
            let record = std::mem::take(&mut self.buffered);
            output.extend(self.transform(record));
        }
        output
    }

    pub(crate) fn take_report(&mut self) -> Option<Value> {
        let count = std::mem::take(&mut self.repaired);
        (count > 0).then(|| {
            json!({"schema_version":1,"actions":[{
                "rule":"chat_stream_shape","count":count,"lossy":false
            }]})
        })
    }

    fn drain(&mut self, eof: bool, output: &mut Vec<u8>) {
        while self.scan < self.buffered.len() {
            let end = match self.buffered[self.scan] {
                b'\r' if self.scan + 1 == self.buffered.len() && !eof => break,
                b'\r' if self.buffered.get(self.scan + 1) == Some(&b'\n') => self.scan + 2,
                b'\r' | b'\n' => self.scan + 1,
                _ => {
                    self.scan += 1;
                    continue;
                }
            };
            if self.scan == self.line_start {
                let record = self.buffered.drain(..end).collect();
                output.extend(self.transform(record));
                self.scan = 0;
                self.line_start = 0;
            } else {
                self.scan = end;
                self.line_start = end;
            }
        }
    }

    fn transform(&mut self, record: Vec<u8>) -> Vec<u8> {
        let mut lines = Vec::new();
        let mut start = 0;
        let mut data = Vec::new();
        let mut had_data = false;
        let mut event = None;
        while start < record.len() {
            let stop = record[start..]
                .iter()
                .position(|byte| matches!(byte, b'\r' | b'\n'))
                .map_or(record.len(), |offset| start + offset);
            let end = if record.get(stop) == Some(&b'\r') && record.get(stop + 1) == Some(&b'\n') {
                stop + 2
            } else {
                (stop + 1).min(record.len())
            };
            let field_start = if start == 0 && record.starts_with(b"\xef\xbb\xbf") {
                3
            } else {
                start
            };
            let line = &record[field_start..stop];
            let is_data = line == b"data" || line.starts_with(b"data:");
            if is_data {
                if had_data {
                    data.push(b'\n');
                }
                had_data = true;
                let value = line.strip_prefix(b"data:").unwrap_or_default();
                data.extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
            } else if let Some(value) = line.strip_prefix(b"event:") {
                event = Some(value.strip_prefix(b" ").unwrap_or(value));
            }
            lines.push((start, field_start, stop, end, is_data));
            start = end;
        }
        if event.is_some_and(|event| {
            event != b"" && event != b"message" && event != b"chat.completion.chunk"
        }) {
            return record;
        }
        let Ok(mut value) = serde_json::from_slice::<Value>(&data) else {
            return record;
        };
        if value
            .get("object")
            .is_some_and(|object| object.as_str() != Some("chat.completion.chunk"))
        {
            return record;
        }
        let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut) else {
            return record;
        };
        let single_choice = choices.len() == 1;
        let mut changed = false;
        for choice in choices {
            let Some(choice) = choice.as_object_mut() else {
                continue;
            };
            if choice.get("finish_reason").and_then(Value::as_str) == Some("") {
                choice.insert("finish_reason".into(), Value::Null);
                changed = true;
            }
            let index = match choice.get("index") {
                Some(index) => index.as_u64(),
                None if single_choice => Some(0),
                None => None,
            };
            let state = index
                .filter(|index| {
                    self.choices.contains_key(index) || self.choices.len() < MAX_CHOICES
                })
                .map(|index| self.choices.entry(index).or_default());
            changed |= repair_choice(choice, state);
        }
        if changed {
            self.repaired = self.repaired.saturating_add(1).min(65_535);
        }
        if let Some(model) = &self.display_model {
            if let Some(actual) = value.get_mut("model") {
                if actual.as_str() != Some(model.as_str()) {
                    *actual = Value::String(model.clone());
                    changed = true;
                }
            }
        }
        if !changed {
            return record;
        }
        let Ok(encoded) = serde_json::to_vec(&value) else {
            return record;
        };
        let mut output = Vec::new();
        let mut written = false;
        for (start, field_start, stop, end, is_data) in lines {
            if !is_data {
                output.extend_from_slice(&record[start..end]);
            } else if !written {
                output.extend_from_slice(&record[start..field_start]);
                output.extend_from_slice(b"data: ");
                output.extend_from_slice(&encoded);
                output.extend_from_slice(&record[stop..end]);
                written = true;
            }
        }
        output
    }
}

#[derive(Default)]
struct ChoiceState {
    calls: BTreeMap<u64, CallState>,
    wire_indexes: BTreeMap<u64, u64>,
    saw_call: bool,
    named_call: bool,
    ambiguous_identity: bool,
}

struct CallState {
    id: Option<String>,
    name: Option<String>,
    arguments: Option<String>,
}

impl CallState {
    fn may_continue(&self, arguments: Option<&str>) -> bool {
        let Some(prefix) = &self.arguments else {
            return false;
        };
        arguments == Some("")
            || prefix.is_empty()
            || serde_json::from_str::<serde::de::IgnoredAny>(prefix)
                .is_err_and(|error| error.is_eof())
    }

    fn append_arguments(&mut self, arguments: Option<&str>) {
        let Some(arguments) = arguments else {
            return;
        };
        if let Some(prefix) = &mut self.arguments {
            if prefix.len().saturating_add(arguments.len()) <= MAX_ARGUMENT_PREFIX_BYTES {
                prefix.push_str(arguments);
            } else {
                self.arguments = None;
            }
        }
    }
}

fn identity(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty() && value.len() <= MAX_IDENTITY_BYTES)
}

impl ChoiceState {
    fn next_index(&self) -> Option<u64> {
        (self.calls.len() < MAX_CALLS)
            .then(|| (0..=MAX_CALLS as u64).find(|index| !self.calls.contains_key(index)))
            .flatten()
    }

    fn repair_call(&mut self, call: &mut Value, single: bool) -> bool {
        // An unidentifiable fragment may belong to another pending call. Once
        // one passes through, do not infer subsequent missing indexes from the
        // calls we happened to understand earlier.
        let was_ambiguous = self.ambiguous_identity;
        self.ambiguous_identity = true;
        let Some(object) = call.as_object() else {
            return false;
        };
        if object
            .get("type")
            .is_some_and(|kind| kind.as_str() != Some("function"))
        {
            return false;
        }
        // A valid first fragment may carry only index/id; its function header
        // can arrive later. Remember that identity without inventing a new ID.
        let empty_function = Map::new();
        let function = match object.get("function") {
            None => &empty_function,
            Some(function) => match function.as_object() {
                Some(function) => function,
                None => return false,
            },
        };
        let name = identity(function.get("name")).map(str::to_owned);
        let id = identity(object.get("id")).map(str::to_owned);
        if object
            .get("id")
            .is_some_and(|id| !id.is_null() && !id.is_string())
            || object
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| id.len() > MAX_IDENTITY_BYTES)
            || function
                .get("name")
                .and_then(Value::as_str)
                .is_some_and(|name| name.len() > MAX_IDENTITY_BYTES)
        {
            return false;
        }
        let arguments = function
            .get("arguments")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let wire_index = match object.get("index") {
            None | Some(Value::Null) => None,
            Some(index) => match index.as_u64() {
                Some(index) => Some(index),
                None => return false,
            },
        };
        if wire_index.is_none() && was_ambiguous {
            return false;
        }
        let index = if let Some(wire) = wire_index {
            let current = self.wire_indexes.get(&wire).copied().unwrap_or(wire);
            match self.calls.get(&current) {
                Some(previous) if id.is_some() && previous.id.is_some() && id != previous.id => {
                    // A new, named ID on an occupied wire index is a separate
                    // call. ID-only disagreement is not permission to merge.
                    if name.is_none() {
                        return false;
                    }
                    let Some(index) = self.next_index() else {
                        return false;
                    };
                    index
                }
                _ => current,
            }
        } else if let Some(id) = &id {
            let matches = self
                .calls
                .iter()
                .filter(|(_, call)| call.id.as_ref() == Some(id))
                .collect::<Vec<_>>();
            match matches.as_slice() {
                [(index, previous)]
                    if arguments.is_none() || previous.may_continue(arguments.as_deref()) =>
                {
                    **index
                }
                [] if name.is_some() => {
                    let Some(index) = self.next_index() else {
                        return false;
                    };
                    index
                }
                _ => return false,
            }
        } else if self.calls.is_empty() && single && name.is_some() {
            0
        } else if self.calls.len() == 1 && single {
            let (&index, previous) = self.calls.first_key_value().expect("one call");
            if (name.is_some() && name != previous.name)
                || !previous.may_continue(arguments.as_deref())
            {
                return false;
            }
            index
        } else {
            return false;
        };
        let new_call = !self.calls.contains_key(&index);
        if new_call && self.calls.len() >= MAX_CALLS {
            return false;
        }
        if let Some(previous) = self.calls.get(&index) {
            if name.is_some() && previous.name.is_some() && name != previous.name {
                return false;
            }
        }
        let state = self.calls.entry(index).or_insert_with(|| CallState {
            id: id.clone(),
            name: name.clone(),
            arguments: Some(String::new()),
        });
        let had_name = state.name.is_some();
        if state.name.is_none() {
            state.name = name;
        }
        if state.id.is_none() {
            state.id = id;
        }
        let mut changed = false;
        let object = call.as_object_mut().expect("call was checked");
        if wire_index != Some(index) {
            object.insert("index".into(), json!(index));
            changed = true;
        }
        if new_call && !was_ambiguous && state.name.is_some() && state.id.is_none() {
            let id = format!("call_aether_{}", uuid::Uuid::new_v4().simple());
            object.insert("id".into(), Value::String(id.clone()));
            object.entry("type").or_insert_with(|| json!("function"));
            state.id = Some(id);
            changed = true;
        } else if !new_call
            && state.id.is_some()
            && object.get("id").and_then(Value::as_str) == Some("")
        {
            object.remove("id");
            changed = true;
        }
        if had_name {
            if let Some(function) = object.get_mut("function").and_then(Value::as_object_mut) {
                if function.get("name").and_then(Value::as_str) == Some("") {
                    function.remove("name");
                    changed = true;
                }
            }
        }
        state.append_arguments(arguments.as_deref());
        self.named_call |= state.name.is_some();
        if let Some(wire) = wire_index {
            self.wire_indexes.insert(wire, index);
        }
        self.ambiguous_identity = was_ambiguous;
        changed
    }
}

fn repair_choice(choice: &mut Map<String, Value>, mut state: Option<&mut ChoiceState>) -> bool {
    let mut changed = false;
    if let Some(delta) = choice.get_mut("delta").and_then(Value::as_object_mut) {
        changed |= flatten_known_content(delta);
        if delta.get("reasoning_content").and_then(Value::as_str) == Some("") {
            delta.remove("reasoning_content");
            changed = true;
        }
        if delta
            .get("tool_calls")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
        {
            delta.remove("tool_calls");
            changed = true;
        }
        if delta
            .get("function_call")
            .and_then(Value::as_object)
            .is_some_and(|call| {
                call.keys()
                    .all(|key| matches!(key.as_str(), "name" | "arguments"))
                    && ["name", "arguments"].iter().all(|key| {
                        call.get(*key)
                            .is_none_or(|value| value.is_null() || value.as_str() == Some(""))
                    })
            })
        {
            delta.remove("function_call");
            changed = true;
        } else if delta
            .get("function_call")
            .is_some_and(|call| !call.is_null())
        {
            if let Some(state) = state.as_deref_mut() {
                state.saw_call = true;
            }
        }
        if delta
            .get("tool_calls")
            .is_some_and(|value| !value.is_null())
        {
            if let Some(state) = state.as_deref_mut() {
                state.saw_call = true;
            }
        }
        if let Some(calls) = delta.get_mut("tool_calls").and_then(Value::as_array_mut) {
            if let Some(state) = state.as_deref_mut() {
                state.saw_call |= !calls.is_empty();
                let single = calls.len() == 1;
                for call in calls {
                    changed |= state.repair_call(call, single);
                }
            }
        }
    }
    if let Some(state) = state {
        match choice.get("finish_reason").and_then(Value::as_str) {
            Some("stop") if state.named_call => {
                choice.insert("finish_reason".into(), json!("tool_calls"));
                changed = true;
            }
            Some("tool_calls") if !state.saw_call => {
                choice.insert("finish_reason".into(), json!("stop"));
                changed = true;
            }
            _ => {}
        }
    }
    changed
}

fn flatten_known_content(delta: &mut Map<String, Value>) -> bool {
    let Some(parts) = delta.get("content").and_then(Value::as_array) else {
        return false;
    };
    if delta
        .get("reasoning_content")
        .is_some_and(|value| !value.is_null() && !value.is_string())
    {
        return false;
    }
    let mut text = String::new();
    let mut thinking = String::new();
    for part in parts {
        let Some(part) = part.as_object() else {
            return false;
        };
        match part.get("type").and_then(Value::as_str) {
            Some("text")
                if part
                    .keys()
                    .all(|key| matches!(key.as_str(), "type" | "text")) =>
            {
                let Some(value) = part.get("text").and_then(Value::as_str) else {
                    return false;
                };
                text.push_str(value);
            }
            Some("thinking")
                if part
                    .keys()
                    .all(|key| matches!(key.as_str(), "type" | "thinking")) =>
            {
                match part.get("thinking") {
                    Some(Value::String(value)) => thinking.push_str(value),
                    Some(Value::Array(parts)) => {
                        for part in parts {
                            let Some(part) = part.as_object() else {
                                return false;
                            };
                            if !part
                                .keys()
                                .all(|key| matches!(key.as_str(), "type" | "text"))
                                || part
                                    .get("type")
                                    .is_some_and(|value| value.as_str() != Some("text"))
                            {
                                return false;
                            }
                            let Some(value) = part.get("text").and_then(Value::as_str) else {
                                return false;
                            };
                            thinking.push_str(value);
                        }
                    }
                    _ => return false,
                }
            }
            _ => return false,
        }
    }
    if text.is_empty() {
        delta.remove("content");
    } else {
        delta.insert("content".into(), json!(text));
    }
    if !thinking.is_empty() {
        let previous = delta
            .get("reasoning_content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        delta.insert(
            "reasoning_content".into(),
            json!(format!("{previous}{thinking}")),
        );
    }
    true
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter;
    use crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream;

    fn context() -> Value {
        json!({"provider_api_format":"openai:chat","client_api_format":"openai:chat","needs_conversion":false})
    }

    fn rewrite(source: &[u8], split: usize, context: &Value) -> (Vec<u8>, Option<Value>) {
        let mut state = maybe_build_ai_surface_stream_rewriter(Some(context)).unwrap();
        let mut output = state.push_chunk(&source[..split]).unwrap();
        output.extend(state.push_chunk(&source[split..]).unwrap());
        output.extend(state.finish().unwrap());
        (output, state.take_response_adaptation_report())
    }

    fn payloads(bytes: &[u8]) -> Vec<Value> {
        let text = String::from_utf8(bytes.to_vec())
            .unwrap()
            .replace("\r\n", "\n")
            .replace('\r', "\n");
        text.lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .filter_map(|data| serde_json::from_str(data.trim()).ok())
            .collect()
    }

    #[test]
    fn native_chat_repairs_empty_fields_across_all_byte_splits_and_line_endings() {
        let raw = "\u{feff}: heartbeat\nid: kept\ndata: {\"choices\":[{\"index\":0,\"delta\":\n\
data: {\"content\":\"你好\",\"reasoning_content\":\"\",\"tool_calls\":[]},\"finish_reason\":\"\"}],\"private\":42}\n\n\
: untouched\n\ndata: [DONE]";
        for ending in ["\n", "\r\n", "\r"] {
            let source = raw.replace('\n', ending);
            for split in 0..=source.len() {
                let (output, report) = rewrite(source.as_bytes(), split, &context());
                let values = payloads(&output);
                assert_eq!(values[0]["choices"][0]["finish_reason"], Value::Null);
                let delta = &values[0]["choices"][0]["delta"];
                assert_eq!(delta["content"], "你好");
                assert!(delta.get("reasoning_content").is_none());
                assert!(delta.get("tool_calls").is_none());
                assert_eq!(values[0]["private"], 42);
                let output = String::from_utf8(output).unwrap();
                assert!(output.starts_with(&format!("\u{feff}: heartbeat{ending}id: kept{ending}")));
                assert!(output.ends_with(&format!(": untouched{ending}{ending}data: [DONE]")));
                assert_eq!(report.unwrap()["actions"][0]["rule"], "chat_stream_shape");
            }
        }
    }

    #[test]
    fn native_chat_leaves_valid_unknown_and_ambiguous_calls_byte_exact() {
        let source = concat!(
            ": hello\r\n\r\n",
            "event: future\r\ndata: {\"object\":\"vendor.event\",\"choices\":[{\"finish_reason\":\"\"}]}\r\n\r\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":3,\"id\":\"a\",\"function\":{\"name\":\"one\",\"arguments\":\"{\"}},{\"index\":7,\"id\":\"b\",\"function\":{\"name\":\"two\",\"arguments\":\"{\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"}連\"}}]}}]}\n\n",
            "data: not-json\n\ndata: [DONE]\n\n"
        );
        let (output, report) = rewrite(source.as_bytes(), 17, &context());
        assert_eq!(output, source.as_bytes());
        assert!(report.is_none());
    }

    #[test]
    fn native_chat_fills_proven_tool_headers_and_retains_separate_choices() {
        let source = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"type\":\"function\",\"function\":{\"name\":\"echo\",\"arguments\":\"{\\\"x\\\":\"}}]}},{\"index\":1,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"other\",\"function\":{\"name\":\"echo\",\"arguments\":\"{}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"\",\"function\":{\"name\":\"\",\"arguments\":\"1}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
        );
        let (output, _) = rewrite(source.as_bytes(), 1, &context());
        let values = payloads(&output);
        let first = &values[0]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(first["index"], 0);
        assert!(first["id"].as_str().unwrap().starts_with("call_aether_"));
        assert_eq!(
            values[0]["choices"][1]["delta"]["tool_calls"][0]["id"],
            "other"
        );
        let continuation = &values[1]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(continuation["index"], 0);
        assert!(continuation.get("id").is_none());
        assert!(continuation["function"].get("name").is_none());
        assert_eq!(values[2]["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn native_chat_preserves_late_names_and_does_not_guess_completed_call_continuations() {
        let source = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"late\",\"function\":{\"arguments\":\"{\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"late_name\",\"arguments\":\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"function\":{\"name\":\"late_name\",\"arguments\":\"{}\"}}]}}]}\n\n"
        );
        let (output, report) = rewrite(source.as_bytes(), source.len(), &context());
        assert_eq!(output, source.as_bytes());
        assert!(report.is_none());
    }

    #[test]
    fn native_chat_id_only_first_fragment_does_not_gain_a_second_id_when_named() {
        let source = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"original\",\"type\":\"function\"}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"late_name\",\"arguments\":\"{}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"original\"}]}}]}\n\n"
        );
        let (output, report) = rewrite(source.as_bytes(), 3, &context());
        assert_eq!(output, source.as_bytes());
        assert!(report.is_none());
    }

    #[test]
    fn native_chat_does_not_merge_reused_complete_ids_without_a_wire_index() {
        let source = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"same\",\"function\":{\"name\":\"echo\",\"arguments\":\"{}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"same\",\"function\":{\"name\":\"echo\",\"arguments\":\"{\\\"second\\\":true}\"}}]}}]}\n\n"
        );
        let (output, report) = rewrite(source.as_bytes(), 5, &context());
        assert_eq!(output, source.as_bytes());
        assert!(report.is_none());
    }

    #[test]
    fn native_chat_unidentified_call_disables_later_single_call_index_guessing() {
        let source = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"known\",\"function\":{\"name\":\"one\",\"arguments\":\"{\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"function\":{\"name\":\"another\",\"arguments\":\"{\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"}\"}}]}}]}\n\n"
        );
        let (output, report) = rewrite(source.as_bytes(), 5, &context());
        assert_eq!(output, source.as_bytes());
        assert!(report.is_none());
    }

    #[test]
    fn native_chat_tracks_parallel_missing_indexes_by_distinct_ids() {
        let source = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"a\",\"function\":{\"name\":\"echo\",\"arguments\":\"{\"}},{\"id\":\"b\",\"function\":{\"name\":\"echo\",\"arguments\":\"{\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"b\",\"function\":{\"arguments\":\"}\"}},{\"id\":\"a\",\"function\":{\"arguments\":\"}\"}}]}}]}\n\n"
        );
        let (output, _) = rewrite(source.as_bytes(), 19, &context());
        let values = payloads(&output);
        let first = &values[0]["choices"][0]["delta"]["tool_calls"];
        let next = &values[1]["choices"][0]["delta"]["tool_calls"];
        assert_eq!(
            (first[0]["index"].as_u64(), first[1]["index"].as_u64()),
            (Some(0), Some(1))
        );
        assert_eq!(
            (next[0]["index"].as_u64(), next[1]["index"].as_u64()),
            (Some(1), Some(0))
        );
    }

    #[test]
    fn native_chat_new_named_ids_on_one_wire_index_remain_separate_calls() {
        let source = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"a\",\"function\":{\"name\":\"echo\",\"arguments\":\"{}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"b\",\"function\":{\"name\":\"echo\",\"arguments\":\"{\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"}\"}}]}}]}\n\n"
        );
        let (output, _) = rewrite(source.as_bytes(), 2, &context());
        let values = payloads(&output);
        assert_eq!(
            values[0]["choices"][0]["delta"]["tool_calls"][0]["index"],
            0
        );
        assert_eq!(
            values[1]["choices"][0]["delta"]["tool_calls"][0]["index"],
            1
        );
        assert_eq!(
            values[2]["choices"][0]["delta"]["tool_calls"][0]["index"],
            1
        );
    }

    #[test]
    fn native_chat_oversized_record_disables_optional_repair_without_dropping_bytes() {
        let mut source = b"data: ".to_vec();
        source.extend(std::iter::repeat_n(b'x', super::MAX_RECORD_BYTES));
        source.extend_from_slice(
            b"\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"\"}]}\n\n",
        );
        let (output, report) = rewrite(&source, 1, &context());
        assert_eq!(output, source);
        assert!(report.is_none());
    }

    #[test]
    fn native_chat_legacy_empty_call_is_removed_without_discarding_named_or_unknown_calls() {
        let empty = b"data: {\"choices\":[{\"delta\":{\"function_call\":{\"name\":\"\",\"arguments\":\"\"}},\"finish_reason\":\"tool_calls\"}]}\n\n";
        let (output, _) = rewrite(empty, 0, &context());
        let values = payloads(&output);
        assert!(values[0]["choices"][0]["delta"]
            .get("function_call")
            .is_none());
        assert_eq!(values[0]["choices"][0]["finish_reason"], "stop");
        for call in [
            json!(null),
            json!({"name":"echo","arguments":""}),
            json!({"name":7}),
            json!({"private":true}),
        ] {
            let source = format!(
                "data: {}\n\n",
                json!({"choices":[{"delta":{"function_call":call},"finish_reason":null}]})
            );
            assert_eq!(
                rewrite(source.as_bytes(), 0, &context()).0,
                source.as_bytes()
            );
        }
    }

    #[test]
    fn native_chat_preserves_typed_unknown_parts_and_flattens_only_text_thinking() {
        let unknown = b"data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"private\"}}]}}]}\n\n";
        assert_eq!(rewrite(unknown, 5, &context()).0, unknown);
        let raw = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"a\",\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"b\"}]},{\"type\":\"text\",\"text\":\"ok\"}]}}]}\n\n";
        let (output, _) = rewrite(raw, 7, &context());
        let values = payloads(&output);
        assert_eq!(values[0]["choices"][0]["delta"]["content"], "ok");
        assert_eq!(values[0]["choices"][0]["delta"]["reasoning_content"], "ab");
    }

    #[test]
    fn native_chat_captured_bridge_shares_shape_and_display_model_repair() {
        let source = "data: {\"model\":\"gpt-5.5\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"\"}]}\n\ndata: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3,\"total_tokens\":10}}\n\ndata: [DONE]\n\n";
        let mut context = context();
        context["model"] = json!("gpt-5.5-xhigh");
        context["mapped_model"] = json!("gpt-5.5");
        let (live, _) = rewrite(source.as_bytes(), 19, &context);
        let bridge = maybe_bridge_standard_sync_json_to_stream(
            &json!({"status_code":200,"headers":{"content-type":"text/event-stream","x-aether-control-endpoint-signature":"openai:chat"},"body":source}),
            "openai:chat", "openai:chat", Some(&context),
        ).unwrap().unwrap();
        assert_eq!(bridge.sse_body, live);
        assert_eq!(payloads(&live)[0]["model"], "gpt-5.5-xhigh");
        assert_eq!(
            bridge.response_adaptation_report.unwrap()["actions"][0]["rule"],
            "chat_stream_shape"
        );
        let usage = bridge.terminal_summary.unwrap().standardized_usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (7, 3));
    }

    #[test]
    fn chat_json_to_stream_bridge_does_not_report_native_sse_repairs() {
        let response = json!({"id":"reply","model":"gpt","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}});
        let bridge = maybe_bridge_standard_sync_json_to_stream(
            &response,
            "openai:chat",
            "openai:chat",
            Some(&context()),
        )
        .unwrap()
        .unwrap();
        assert!(!bridge
            .response_adaptation_report
            .as_ref()
            .is_some_and(|report| report.to_string().contains("chat_stream_shape")));
        assert!(String::from_utf8(bridge.sse_body)
            .unwrap()
            .contains("hello"));
    }
}

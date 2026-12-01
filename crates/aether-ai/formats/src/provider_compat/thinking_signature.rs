//! Messages thinking fields required by clients. Empty signatures describe an
//! unsigned block; they are never evidence that a provider signed its contents.
use serde_json::{json, Value};

const MAX_RECORD_BYTES: usize = 16 * 1024 * 1024;

fn repair_block(block: &mut Value) -> bool {
    if block.get("type").and_then(Value::as_str) != Some("thinking")
        || block.get("signature").is_some_and(Value::is_string)
    {
        return false;
    }
    let Some(block) = block.as_object_mut() else {
        return false;
    };
    block.insert("signature".into(), json!(""));
    block.entry("thinking").or_insert_with(|| json!(""));
    true
}

pub fn repair_response(body: &mut Value) -> usize {
    body.get_mut("content")
        .and_then(Value::as_array_mut)
        .map_or(0, |blocks| {
            blocks
                .iter_mut()
                .map(|block| usize::from(repair_block(block)))
                .sum()
        })
}

pub fn adaptation_report(count: usize) -> Option<Value> {
    (count > 0).then(|| {
        json!({"schema_version":1,"actions":[{
            "rule":"thinking_signature_shape","count":count.min(65_535),"lossy":false
        }]})
    })
}

/// Attribute only an exactly repaired thinking block. Unrelated model display
/// or tool-input compatibility may also change the surrounding response.
pub fn response_adaptation_report(before: &Value, after: &Value) -> Option<Value> {
    let before = before.get("content")?.as_array()?;
    let after = after.get("content")?.as_array()?;
    if before.len() != after.len() {
        return None;
    }
    let count = before
        .iter()
        .zip(after)
        .filter(|(before, after)| {
            let mut expected = (*before).clone();
            repair_block(&mut expected) && expected == **after
        })
        .count();
    adaptation_report(count)
}

/// Buffers one raw SSE record, retaining comments, fields and line endings.
/// Untouched records are returned byte for byte, including malformed or future
/// events. Oversized records disable this optional repair and pass through.
#[derive(Default)]
pub(crate) struct ThinkingSignatureStream {
    buffered: Vec<u8>,
    scan: usize,
    line_start: usize,
    disabled: bool,
    repaired: usize,
}

impl ThinkingSignatureStream {
    pub(crate) fn push_chunk(&mut self, chunk: &[u8]) -> Vec<u8> {
        if self.disabled {
            return chunk.to_vec();
        }
        let mut output = Vec::new();
        // Chunk size is not an event bound: consume bounded slices so many
        // short events received together do not disable compatibility.
        for part in chunk.chunks(8192) {
            if self.disabled {
                output.extend_from_slice(part);
                continue;
            }
            self.buffered.extend_from_slice(part);
            self.drain(false, &mut output);
            if self.buffered.len() > MAX_RECORD_BYTES {
                self.disabled = true;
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
        adaptation_report(std::mem::take(&mut self.repaired))
    }

    fn drain(&mut self, eof: bool, output: &mut Vec<u8>) {
        while self.scan < self.buffered.len() {
            let byte = self.buffered[self.scan];
            let end = match byte {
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
                if !data.is_empty() {
                    data.push(b'\n');
                }
                let value = line.strip_prefix(b"data:").unwrap_or_default();
                data.extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
            }
            lines.push((start, field_start, stop, end, is_data));
            start = end;
        }
        let Ok(mut value) = serde_json::from_slice::<Value>(&data) else {
            return record;
        };
        if value.get("type").and_then(Value::as_str) != Some("content_block_start")
            || !value.get_mut("content_block").is_some_and(repair_block)
        {
            return record;
        }
        let Ok(json) = serde_json::to_vec(&value) else {
            return record;
        };
        self.repaired = self.repaired.saturating_add(1).min(65_535);
        let mut output = Vec::new();
        let mut written = false;
        for (start, field_start, stop, end, is_data) in lines {
            if !is_data {
                output.extend_from_slice(&record[start..end]);
                continue;
            }
            if !written {
                output.extend_from_slice(&record[start..field_start]);
                output.extend_from_slice(b"data: ");
                output.extend_from_slice(&json);
                output.extend_from_slice(&record[stop..end]);
                written = true;
            }
        }
        output
    }
}

//! Bounded, incremental SSE record framing shared by conversion and observation.
//!
//! This parser never owns the downstream bytes. Native passthrough remains byte
//! preserving; consumers opt into interpreting complete events here.

use super::AiSurfaceFinalizeError;

pub const DEFAULT_MAX_SSE_EVENT_BYTES: usize = 16 * 1024 * 1024;
const MAX_BARE_JSON_PROBE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Line endings and UTF-8 may cross any transport chunk boundary. Only complete
/// lines are decoded, and only records with a data field dispatch an event.
pub struct SseEventFramer {
    max_bytes: usize,
    line: Vec<u8>,
    line_prefix_done: bool,
    line_is_bare: bool,
    event: Option<String>,
    data: String,
    has_data: bool,
    bare_json: String,
    first_line: bool,
    after_cr: bool,
    failed: bool,
}

impl SseEventFramer {
    pub fn new(max_event_bytes: usize) -> Self {
        Self {
            max_bytes: max_event_bytes,
            line: Vec::new(),
            line_prefix_done: false,
            line_is_bare: false,
            event: None,
            data: String::new(),
            has_data: false,
            bare_json: String::new(),
            first_line: true,
            after_cr: false,
            failed: false,
        }
    }

    pub fn push_chunk(
        &mut self,
        chunk: &[u8],
        mut emit: impl FnMut(SseEvent) -> Result<(), AiSurfaceFinalizeError>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        if self.failed {
            return Err(AiSurfaceFinalizeError::new("SSE event parser is disabled"));
        }
        let result = self.push_inner(chunk, &mut emit);
        if result.is_err() {
            self.disable();
        }
        result
    }

    fn push_inner(
        &mut self,
        chunk: &[u8],
        emit: &mut impl FnMut(SseEvent) -> Result<(), AiSurfaceFinalizeError>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        for &byte in chunk {
            if self.after_cr {
                self.after_cr = false;
                if byte == b'\n' {
                    continue;
                }
            }
            if byte == b'\r' || byte == b'\n' {
                self.consume_line(emit)?;
                self.after_cr = byte == b'\r';
            } else {
                if self.buffered_bytes().saturating_add(1) > self.max_bytes {
                    return Err(self.limit_error());
                }
                self.line.push(byte);
                if !self.line_prefix_done && !self.has_data && self.event.is_none() {
                    let pending_bom = self.first_line
                        && self.line.len() <= 3
                        && b"\xef\xbb\xbf".starts_with(&self.line);
                    if !pending_bom && !byte.is_ascii_whitespace() {
                        self.line_is_bare = matches!(byte, b'{' | b'[');
                        self.line_prefix_done = true;
                    }
                }
                if (self.line_is_bare || !self.bare_json.is_empty())
                    && self.buffered_bytes() > self.bare_probe_limit()
                {
                    return Err(self.bare_probe_limit_error());
                }
            }
        }
        Ok(())
    }

    pub fn finish(
        &mut self,
        mut emit: impl FnMut(SseEvent) -> Result<(), AiSurfaceFinalizeError>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        if self.failed {
            return Err(AiSurfaceFinalizeError::new("SSE event parser is disabled"));
        }
        let result = (|| {
            if !self.line.is_empty() {
                self.consume_line(&mut emit)?;
            }
            // Existing upstream compatibility accepts a final event at EOF even
            // when its empty separator line was omitted.
            self.bare_json = String::new();
            self.dispatch(&mut emit)
        })();
        if result.is_err() {
            self.disable();
        }
        result
    }

    fn consume_line(
        &mut self,
        emit: &mut impl FnMut(SseEvent) -> Result<(), AiSurfaceFinalizeError>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        self.line_prefix_done = false;
        self.line_is_bare = false;
        let line = std::mem::take(&mut self.line);
        let line = if std::mem::replace(&mut self.first_line, false) {
            line.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&line)
        } else {
            &line
        };
        let line = std::str::from_utf8(line)
            .map_err(|_| AiSurfaceFinalizeError::new("SSE event contains invalid UTF-8"))?;
        // Some providers return an error JSON body after advertising SSE. Only
        // explicit error objects at record boundaries are interpreted this way;
        // ordinary JSON and JSON inside data fields remain untouched.
        if !self.bare_json.is_empty()
            || (!self.has_data && self.event.is_none() && line.trim_start().starts_with(['{', '[']))
        {
            if !self.bare_json.is_empty() {
                self.bare_json.push('\n');
            }
            self.bare_json.push_str(line);
            if self.buffered_bytes() > self.bare_probe_limit() {
                return Err(self.bare_probe_limit_error());
            }
            match serde_json::from_str::<serde_json::Value>(&self.bare_json) {
                Ok(value) => {
                    self.bare_json = String::new();
                    let error = match value.as_array() {
                        Some(values) if values.len() == 1 => &values[0],
                        Some(_) => return Ok(()),
                        None => &value,
                    };
                    if bare_json_is_terminal_error(error) {
                        emit(SseEvent {
                            event: None,
                            data: error.to_string(),
                        })?;
                    }
                }
                Err(error) if error.is_eof() => {}
                Err(_) => self.bare_json = String::new(),
            }
            return Ok(());
        }
        if line.is_empty() {
            return self.dispatch(emit);
        }
        if line.starts_with(':') {
            return Ok(());
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => {
                self.event = (!value.is_empty()).then(|| value.to_string());
            }
            "data" => {
                if self.has_data {
                    self.data.push('\n');
                }
                self.data.push_str(value);
                self.has_data = true;
            }
            // id/retry affect reconnection rather than decoding provider data.
            _ => {}
        }
        if self.buffered_bytes() > self.max_bytes {
            return Err(self.limit_error());
        }
        Ok(())
    }

    fn dispatch(
        &mut self,
        emit: &mut impl FnMut(SseEvent) -> Result<(), AiSurfaceFinalizeError>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        let event = self.event.take();
        if !std::mem::replace(&mut self.has_data, false) {
            return Ok(());
        }
        emit(SseEvent {
            event,
            data: std::mem::take(&mut self.data),
        })
    }

    pub fn buffered_bytes(&self) -> usize {
        self.line
            .len()
            .saturating_add(self.data.len())
            .saturating_add(self.bare_json.len())
            .saturating_add(self.event.as_ref().map_or(0, String::len))
    }

    fn bare_probe_limit(&self) -> usize {
        self.max_bytes.min(MAX_BARE_JSON_PROBE_BYTES)
    }

    fn bare_probe_limit_error(&self) -> AiSurfaceFinalizeError {
        AiSurfaceFinalizeError::new(format!(
            "bare JSON error probe exceeded {} bytes",
            self.bare_probe_limit()
        ))
    }

    fn limit_error(&self) -> AiSurfaceFinalizeError {
        AiSurfaceFinalizeError::new(format!("SSE event exceeded {} bytes", self.max_bytes))
    }

    pub fn disable(&mut self) {
        self.line = Vec::new();
        self.event = None;
        self.data = String::new();
        self.has_data = false;
        self.bare_json = String::new();
        self.failed = true;
    }
}

fn bare_json_is_terminal_error(value: &serde_json::Value) -> bool {
    let explicit_error = |error: &serde_json::Value| {
        error.as_object().is_some_and(|object| !object.is_empty())
            || error
                .as_str()
                .is_some_and(|message| !message.trim().is_empty())
    };
    value.get("error").is_some_and(explicit_error)
        || value.pointer("/response/error").is_some_and(explicit_error)
        || matches!(
            value.get("type").and_then(serde_json::Value::as_str),
            Some("error" | "response.failed")
        )
        || value
            .pointer("/response/status")
            .and_then(serde_json::Value::as_str)
            == Some("failed")
}

impl Default for SseEventFramer {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_SSE_EVENT_BYTES)
    }
}

/// Complete-body callers use exactly the same record semantics as streaming.
pub fn parse_sse_events(body: &[u8]) -> Result<Vec<SseEvent>, AiSurfaceFinalizeError> {
    let mut parser = SseEventFramer::default();
    let mut events = Vec::new();
    parser.push_chunk(body, |event| {
        events.push(event);
        Ok(())
    })?;
    parser.finish(|event| {
        events.push(event);
        Ok(())
    })?;
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::{parse_sse_events, SseEvent, SseEventFramer};

    #[test]
    fn framing_preserves_data_fields_and_resets_record_metadata() {
        let source = "\u{feff}: heartbeat\nevent: stale\n\nid: 7\nretry: 100\nevent: old\nevent: next\ndata:  界\ndata\ndata: tail\n\n: heartbeat\n\ndata: eof";
        let expected = vec![
            SseEvent {
                event: Some("next".into()),
                data: " 界\n\ntail".into(),
            },
            SseEvent {
                event: None,
                data: "eof".into(),
            },
        ];
        for ending in ["\n", "\r\n", "\r"] {
            let source = source.replace('\n', ending);
            for split in 0..=source.len() {
                let mut parser = SseEventFramer::new(256);
                let mut events = Vec::new();
                parser
                    .push_chunk(&source.as_bytes()[..split], |event| {
                        events.push(event);
                        Ok(())
                    })
                    .unwrap();
                parser
                    .push_chunk(&source.as_bytes()[split..], |event| {
                        events.push(event);
                        Ok(())
                    })
                    .unwrap();
                parser
                    .finish(|event| {
                        events.push(event);
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(events, expected, "ending={ending:?} split={split}");
                assert_eq!(parser.buffered_bytes(), 0);
            }
        }
        assert_eq!(
            parse_sse_events(b"data:\n\n").unwrap(),
            vec![SseEvent {
                event: None,
                data: String::new()
            }]
        );
    }

    #[test]
    fn framing_limits_whole_events_and_releases_failed_buffers() {
        let mut parser = SseEventFramer::new(32);
        for _ in 0..100 {
            parser.push_chunk(b": ignored\n", |_| Ok(())).unwrap();
        }
        parser
            .push_chunk(b"data: 123456789012345\n", |_| Ok(()))
            .unwrap();
        assert!(parser
            .push_chunk(b"data: 123456789012345\n", |_| Ok(()))
            .is_err());
        assert_eq!(parser.buffered_bytes(), 0);
        assert!(parser.push_chunk(b"data: later\n\n", |_| Ok(())).is_err());
        let mut parser = SseEventFramer::new(32);
        assert!(parser.push_chunk(b"data: \xff\n", |_| Ok(())).is_err());
        assert_eq!(parser.buffered_bytes(), 0);
    }

    #[test]
    fn bare_error_array_is_precise_and_probe_is_independently_bounded() {
        let events = parse_sse_events(
            br#"[{"answer":"ordinary"}]
[{"error":{"message":"one"}},{"error":{"message":"two"}}]
[{"error":{"message":"quota exceeded"}}]"#,
        )
        .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&events[0].data).unwrap()["error"]["message"],
            "quota exceeded"
        );
        let mut parser = SseEventFramer::default();
        let mut oversized = vec![b' '; 1024 * 1024 + 1];
        oversized[0] = b'{';
        assert!(parser.push_chunk(&oversized, |_| Ok(())).is_err());
        assert_eq!(parser.buffered_bytes(), 0);
        let mut parser = SseEventFramer::new(32);
        assert!(parser
            .push_chunk(b"[{                              ", |_| Ok(()))
            .is_ok());
        assert!(parser.push_chunk(b"x", |_| Ok(())).is_err());
    }

    #[test]
    fn bare_json_only_promotes_explicit_error_objects() {
        let source = "{\"answer\":\"ordinary JSON\"}\n{\"error\":null}\n{\"error\":false}\n{\n  \"error\": {\"message\":\"quota exceeded\",\"type\":\"rate_limit_error\"}\n}\n";
        for split in 0..=source.len() {
            let mut parser = SseEventFramer::default();
            let mut events = Vec::new();
            parser
                .push_chunk(&source.as_bytes()[..split], |event| {
                    events.push(event);
                    Ok(())
                })
                .unwrap();
            parser
                .push_chunk(&source.as_bytes()[split..], |event| {
                    events.push(event);
                    Ok(())
                })
                .unwrap();
            parser
                .finish(|event| {
                    events.push(event);
                    Ok(())
                })
                .unwrap();
            assert_eq!(events.len(), 1);
            let data: serde_json::Value = serde_json::from_str(&events[0].data).unwrap();
            assert_eq!(data["error"]["message"], "quota exceeded");
        }
        assert_eq!(
            parse_sse_events(b"data: {\"error\":null}\n\n")
                .unwrap()
                .len(),
            1
        );
    }
}

//! Best-effort, content-private observation independent of downstream conversion.
use crate::formats::shared::sse_framing::{SseEventFramer, DEFAULT_MAX_SSE_EVENT_BYTES};
use serde_json::Value;

pub fn observe(body: &Value, context: &Value) {
    super::encrypted_history::observe_response(body, context);
    super::encrypted_history::observe_event(body, context);
    super::gemini_signature::observe_response(body, context);
    if matches!(
        context["envelope_name"].as_str(),
        Some(
            super::surfaces::ANTIGRAVITY_V1INTERNAL_ENVELOPE_NAME
                | super::surfaces::GEMINI_CLI_V1INTERNAL_ENVELOPE_NAME
        )
    ) {
        if let Some(response) = body.get("response") {
            super::gemini_signature::observe_response(response, context);
        }
    }
}

pub(crate) struct ResponseObservation {
    events: SseEventFramer,
    disabled: bool,
}
impl Default for ResponseObservation {
    fn default() -> Self {
        Self {
            events: SseEventFramer::new(DEFAULT_MAX_SSE_EVENT_BYTES),
            disabled: false,
        }
    }
}
impl ResponseObservation {
    pub(crate) fn push(&mut self, chunk: &[u8], context: &Value) {
        if self.disabled {
            return;
        }
        self.disabled = self
            .events
            .push_chunk(chunk, |event| {
                if let Ok(body) = serde_json::from_str::<Value>(&event.data) {
                    observe(&body, context);
                }
                Ok(())
            })
            .is_err();
    }
    pub(crate) fn finish(&mut self, context: &Value) {
        if self.disabled {
            return;
        }
        let _ = self.events.finish(|event| {
            if let Ok(body) = serde_json::from_str::<Value>(&event.data) {
                observe(&body, context);
            }
            Ok(())
        });
    }
}

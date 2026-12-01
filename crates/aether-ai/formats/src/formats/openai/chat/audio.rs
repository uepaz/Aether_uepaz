use base64::Engine as _;
use serde_json::{json, Map, Value};

use crate::{
    formats::shared::AiSurfaceFinalizeError,
    protocol::canonical::{CanonicalContentBlock, CanonicalResponse},
};

// The same limit bounds all audio choices together in the sync aggregator.
pub(crate) const MAX_CHAT_AUDIO_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_CHAT_AUDIO_CHOICES: usize = 128;

pub(crate) fn output_audio_format(context: &Value) -> Option<&str> {
    context
        .pointer("/original_request_body/audio/format")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
}

pub(crate) fn block_audio(block: &CanonicalContentBlock) -> Option<&Value> {
    let CanonicalContentBlock::Audio { extensions, .. } = block else {
        return None;
    };
    extensions.get("openai")?.get("audio")
}

pub(crate) fn response_has_output_audio(response: &CanonicalResponse) -> bool {
    response
        .content
        .iter()
        .chain(response.outputs.iter().flat_map(|output| &output.content))
        .any(|block| block_audio(block).is_some())
}

pub(crate) fn validate_metadata_projection(
    audio: &Value,
    strict: bool,
) -> Result<(), AiSurfaceFinalizeError> {
    let object = validate_audio(audio)?;
    if strict && (object.contains_key("id") || object.contains_key("expires_at")) {
        return Err(AiSurfaceFinalizeError::new(
            "target protocol cannot preserve Chat audio identity and expiry in strict mode",
        ));
    }
    Ok(())
}

pub(crate) fn validate_audio(audio: &Value) -> Result<&Map<String, Value>, AiSurfaceFinalizeError> {
    let object = audio
        .as_object()
        .ok_or_else(|| AiSurfaceFinalizeError::new("Chat output audio must be an object"))?;
    if object
        .keys()
        .any(|key| !matches!(key.as_str(), "id" | "data" | "transcript" | "expires_at"))
    {
        return Err(AiSurfaceFinalizeError::new(
            "Chat output audio has unsupported metadata",
        ));
    }
    for key in ["id", "data", "transcript"] {
        if object
            .get(key)
            .is_some_and(|value| !value.is_null() && !value.is_string())
        {
            return Err(AiSurfaceFinalizeError::new(
                "Chat output audio fields must be strings",
            ));
        }
    }
    if object
        .get("expires_at")
        .is_some_and(|value| !value.is_null() && value.as_u64().is_none())
    {
        return Err(AiSurfaceFinalizeError::new(
            "Chat output audio expiry must be a nonnegative integer",
        ));
    }
    Ok(object)
}

pub(crate) fn decode_audio_data(data: &str) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
    if data.len() > MAX_CHAT_AUDIO_BYTES {
        return Err(AiSurfaceFinalizeError::new(
            "Chat audio exceeds compatibility buffer limit",
        ));
    }
    base64::engine::general_purpose::STANDARD
        .decode(data)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(data))
        .map_err(|_| AiSurfaceFinalizeError::new("Chat output audio contains invalid base64 data"))
}

pub(crate) fn gemini_audio_parts(
    audio: &Value,
    format: Option<&str>,
) -> Result<Vec<Value>, AiSurfaceFinalizeError> {
    let object = validate_audio(audio)?;
    // Container formats are explicit. Raw PCM needs a sample rate, which this
    // response does not provide, so do not invent an encoding or sample rate.
    let mime = match format {
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("flac") => "audio/flac",
        _ => {
            return Err(AiSurfaceFinalizeError::new(
                "Gemini output audio requires a known source audio format",
            ))
        }
    };
    let data = object
        .get("data")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            AiSurfaceFinalizeError::new("Chat output audio has no transferable audio bytes")
        })?;
    decode_audio_data(data)?;
    let mut parts = vec![json!({"inlineData":{"mimeType":mime,"data":data}})];
    if let Some(text) = object
        .get("transcript")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
    {
        parts.push(json!({"text":text}));
    }
    Ok(parts)
}

#[derive(Debug, Default)]
pub(crate) struct ChatAudioAccumulator {
    fields: Map<String, Value>,
    bytes: Vec<u8>,
    transcript: String,
    data_seen: bool,
    transcript_seen: bool,
    seen: bool,
}

impl ChatAudioAccumulator {
    pub(crate) fn is_present(&self) -> bool {
        self.seen
    }
    pub(crate) fn retained_bytes(&self) -> usize {
        self.bytes
            .len()
            .saturating_add(self.transcript.len())
            .saturating_add(
                self.fields
                    .values()
                    .filter_map(Value::as_str)
                    .map(str::len)
                    .sum::<usize>(),
            )
    }
    pub(crate) fn observe(
        &mut self,
        audio: &Value,
        remaining: usize,
    ) -> Result<(), AiSurfaceFinalizeError> {
        if audio.is_null() {
            return Ok(());
        }
        let object = validate_audio(audio)?;
        let incoming = object
            .values()
            .filter_map(Value::as_str)
            .map(str::len)
            .sum::<usize>();
        if incoming > remaining {
            return Err(AiSurfaceFinalizeError::new(
                "Chat audio exceeds compatibility buffer limit",
            ));
        }
        self.seen = true;
        if let Some(id) = object.get("id").filter(|value| !value.is_null()) {
            if self.fields.get("id").is_some_and(|previous| previous != id) {
                return Err(AiSurfaceFinalizeError::new(
                    "Chat audio id changed within the same choice",
                ));
            }
            self.fields.insert("id".into(), id.clone());
        }
        if let Some(expiry) = object.get("expires_at") {
            self.fields.insert("expires_at".into(), expiry.clone());
        }
        if let Some(data) = object.get("data").and_then(Value::as_str) {
            self.bytes.extend(decode_audio_data(data)?);
            self.data_seen = true;
        }
        if let Some(text) = object.get("transcript").and_then(Value::as_str) {
            self.transcript.push_str(text);
            self.transcript_seen = true;
        }
        Ok(())
    }
    pub(crate) fn into_value(mut self) -> Option<Value> {
        if !self.seen {
            return None;
        }
        if self.data_seen {
            self.fields.insert(
                "data".into(),
                json!(base64::engine::general_purpose::STANDARD.encode(self.bytes)),
            );
        }
        if self.transcript_seen {
            self.fields
                .insert("transcript".into(), json!(self.transcript));
        }
        Some(Value::Object(self.fields))
    }
}

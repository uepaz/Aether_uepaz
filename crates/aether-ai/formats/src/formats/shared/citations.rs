//! Provider-neutral source citations.
//!
//! Some providers ground an answer server-side (Gemini's native `googleSearch`
//! is the motivating case): the search leaves no client-visible tool call, and
//! the evidence arrives only as provider-specific metadata alongside the text.
//! Dropping it leaves callers with prose that names its sources but nothing
//! they can render, link, or verify.
//!
//! Adapters therefore normalise that metadata into the neutral citation shape
//! below, and each target renders it into its own family's standard shape.
//! Neither side has to learn the other's vocabulary.

use serde_json::{Map, Value};

/// Build one neutral citation.
///
/// `start_index` / `end_index` are character offsets into the answer text —
/// providers that report byte offsets convert before calling. Every field but
/// `url` is optional, because providers routinely ground an answer without
/// anchoring it to a span.
pub(crate) fn canonical_citation(
    url: &str,
    title: Option<&str>,
    start_index: Option<usize>,
    end_index: Option<usize>,
    cited_text: Option<&str>,
) -> Value {
    let mut citation = Map::new();
    citation.insert("url".to_string(), Value::String(url.to_string()));
    if let Some(title) = title {
        citation.insert("title".to_string(), Value::String(title.to_string()));
    }
    if let Some(start_index) = start_index {
        citation.insert("start_index".to_string(), Value::from(start_index as u64));
    }
    if let Some(end_index) = end_index {
        citation.insert("end_index".to_string(), Value::from(end_index as u64));
    }
    if let Some(cited_text) = cited_text {
        citation.insert(
            "cited_text".to_string(),
            Value::String(cited_text.to_string()),
        );
    }
    Value::Object(citation)
}

fn citation_string<'a>(citation: &'a Value, key: &str) -> Option<&'a str> {
    citation
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// Render the flat Responses URL annotation. A missing source span is retained
/// here so checked target writers can reject it instead of silently losing a
/// source or manufacturing an answer location.
pub(crate) fn canonical_citation_to_openai_annotation(citation: &Value) -> Option<Value> {
    let url = citation_string(citation, "url")?;
    let mut annotation = Map::new();
    annotation.insert(
        "type".to_string(),
        Value::String("url_citation".to_string()),
    );
    annotation.insert("url".to_string(), Value::String(url.to_string()));
    annotation.insert(
        "title".to_string(),
        Value::String(
            citation
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        ),
    );
    for key in ["start_index", "end_index"] {
        if let Some(index) = citation.get(key).and_then(Value::as_u64) {
            annotation.insert(key.to_string(), Value::from(index));
        }
    }
    Some(Value::Object(annotation))
}

/// Chat uses a nested URL citation object, unlike Responses.
pub(crate) fn responses_annotation_to_chat(annotation: &Value) -> Option<Value> {
    let mut citation = annotation.as_object()?.clone();
    if citation.remove("type")?.as_str()? != "url_citation" {
        return None;
    }
    Some(serde_json::json!({"type":"url_citation", "url_citation":citation}))
}

pub(crate) fn canonical_citations_to_openai_chat_annotations(citations: &[Value]) -> Vec<Value> {
    canonical_citations_to_openai_annotations(citations)
        .iter()
        .filter_map(responses_annotation_to_chat)
        .collect()
}

pub(crate) fn openai_url_annotation_has_span(annotation: &Value, text_len: Option<usize>) -> bool {
    let citation = annotation.get("url_citation").unwrap_or(annotation);
    let (Some(start), Some(end)) = (
        citation.get("start_index").and_then(Value::as_u64),
        citation.get("end_index").and_then(Value::as_u64),
    ) else {
        return false;
    };
    citation_string(citation, "url").is_some()
        && citation.get("title").is_some_and(Value::is_string)
        && start < end
        && text_len.is_none_or(|len| end <= len as u64)
}

/// Validate newly generated OpenAI citations, including their block-local
/// offsets. Native Responses file annotations remain Responses-only.
pub(crate) fn response_citations_fit_openai(
    response: &crate::protocol::canonical::CanonicalResponse,
    chat: bool,
) -> bool {
    use crate::protocol::canonical::{
        CanonicalContentBlock, OPENAI_RESPONSES_EXTENSION_NAMESPACE,
        OPENAI_RESPONSES_LEGACY_EXTENSION_NAMESPACE,
    };
    response
        .content
        .iter()
        .chain(response.outputs.iter().flat_map(|o| &o.content))
        .all(|block| {
            let CanonicalContentBlock::Text { text, extensions } = block else {
                return true;
            };
            // A native Claude citation can contain document locations and a sealed
            // pointer. Neither is an OpenAI answer-span URL annotation.
            let synthetic = extensions
                .get("aether")
                .and_then(|v| v.get("synthetic_claude_citations"))
                .and_then(Value::as_bool)
                == Some(true);
            if !synthetic
                && extensions
                    .get("claude")
                    .and_then(|v| v.get("citations"))
                    .and_then(Value::as_array)
                    .is_some_and(|v| !v.is_empty())
            {
                return false;
            }
            extensions
                .get(OPENAI_RESPONSES_EXTENSION_NAMESPACE)
                .or_else(|| extensions.get(OPENAI_RESPONSES_LEGACY_EXTENSION_NAMESPACE))
                .and_then(|v| v.get("annotations"))
                .and_then(Value::as_array)
                .is_none_or(|annotations| {
                    annotations.iter().all(|annotation| {
                        if annotation.get("type").and_then(Value::as_str) == Some("url_citation") {
                            openai_url_annotation_has_span(annotation, Some(text.chars().count()))
                        } else {
                            !chat
                        }
                    })
                })
        })
}

/// Render a neutral citation as a Claude `web_search_result_location`, the
/// shape Claude puts in a text block's `citations`.
pub(crate) fn canonical_citation_to_claude_citation(citation: &Value) -> Option<Value> {
    let url = citation_string(citation, "url")?;
    let mut out = Map::new();
    out.insert(
        "type".to_string(),
        Value::String("web_search_result_location".to_string()),
    );
    out.insert("url".to_string(), Value::String(url.to_string()));
    out.insert(
        "title".to_string(),
        citation
            .get("title")
            .and_then(Value::as_str)
            .map(|title| Value::String(title.to_string()))
            .unwrap_or(Value::Null),
    );
    out.insert(
        "cited_text".to_string(),
        Value::String(
            citation
                .get("cited_text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        ),
    );
    // Only the original Claude provider can issue a sealed citation pointer.
    // An empty compatibility placeholder must never be treated as such a seal.
    out.insert("encrypted_index".to_string(), Value::String(String::new()));
    Some(Value::Object(out))
}

/// Render every citation that carries a usable URL.
pub(crate) fn canonical_citations_to_openai_annotations(citations: &[Value]) -> Vec<Value> {
    citations
        .iter()
        .filter_map(canonical_citation_to_openai_annotation)
        .collect()
}

/// Render every citation that carries a usable URL.
pub(crate) fn canonical_citations_to_claude_citations(citations: &[Value]) -> Vec<Value> {
    citations
        .iter()
        .filter_map(canonical_citation_to_claude_citation)
        .collect()
}

/// Read only the two official OpenAI URL shapes, never arbitrary business
/// objects or file/document annotations whose meaning is different.
pub(crate) fn openai_url_annotation_to_canonical(annotation: &Value, chat: bool) -> Option<Value> {
    if annotation.get("type")?.as_str()? != "url_citation" {
        return None;
    }
    let citation = if chat {
        if annotation
            .as_object()?
            .keys()
            .any(|key| !matches!(key.as_str(), "type" | "url_citation"))
        {
            return None;
        }
        annotation.get("url_citation")?
    } else {
        annotation
    };
    if citation.as_object()?.keys().any(|key| {
        !matches!(
            key.as_str(),
            "type" | "url" | "title" | "start_index" | "end_index"
        )
    }) {
        return None;
    }
    if !openai_url_annotation_has_span(annotation, None) {
        return None;
    }
    Some(canonical_citation(
        citation.get("url")?.as_str()?,
        citation.get("title")?.as_str(),
        usize::try_from(citation.get("start_index")?.as_u64()?).ok(),
        usize::try_from(citation.get("end_index")?.as_u64()?).ok(),
        None,
    ))
}

/// Attach already-localized URL evidence to a canonical text block. The two
/// target encodings share evidence, not a wire schema or an authentic seal.
pub(crate) fn attach_canonical_citations(
    extensions: &mut std::collections::BTreeMap<String, Value>,
    citations: &[Value],
) {
    use crate::protocol::canonical::{
        canonical_extension_object_mut, OPENAI_RESPONSES_EXTENSION_NAMESPACE,
    };
    let annotations = canonical_citations_to_openai_annotations(citations);
    let slot = canonical_extension_object_mut(extensions, OPENAI_RESPONSES_EXTENSION_NAMESPACE)
        .entry("annotations")
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Some(existing) = slot.as_array_mut() {
        existing.extend(annotations);
    }
    let claude = canonical_citations_to_claude_citations(citations);
    let slot = canonical_extension_object_mut(extensions, "claude")
        .entry("citations")
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Some(existing) = slot.as_array_mut() {
        existing.extend(claude);
    }
    canonical_extension_object_mut(extensions, "aether")
        .insert("synthetic_claude_citations".into(), Value::Bool(true));
}

/// The stream IR concatenates answer text. Keep the actual output positions
/// so a source part's local span is never attached to an unrelated first part.
#[derive(Default)]
pub(crate) struct OpenAiCitationStream {
    parts: std::collections::BTreeMap<String, Vec<(usize, usize, usize)>>,
    lengths: std::collections::BTreeMap<String, usize>,
    total: usize,
    segments: usize,
    pending: Vec<(String, Value)>,
    seen: std::collections::BTreeSet<String>,
    retained_bytes: usize,
    invalid_parts: std::collections::BTreeSet<String>,
    cited_parts: std::collections::BTreeSet<String>,
    position_overflow: bool,
    error: Option<String>,
}

impl OpenAiCitationStream {
    pub(crate) fn text(&mut self, key: &str, text: &str) {
        let len = text.chars().count();
        if len == 0 {
            return;
        }
        let local = self.lengths.entry(key.to_owned()).or_default();
        let segments = self.parts.entry(key.to_owned()).or_default();
        if let Some(last) = segments
            .last_mut()
            .filter(|last| last.0 + last.2 == *local && last.1 + last.2 == self.total)
        {
            last.2 += len;
        } else if self.segments < 16_384 {
            segments.push((*local, self.total, len));
            self.segments += 1;
        } else {
            self.position_overflow = true;
        }
        *local += len;
        self.total += len;
    }

    pub(crate) fn invalidate_part(&mut self, key: &str) {
        self.invalid_parts.insert(key.to_owned());
        if self.cited_parts.contains(key) {
            self.error = Some("citation source text changed inconsistently".into());
        }
    }

    pub(crate) fn observe(&mut self, key: &str, annotation: &Value, chat: bool) {
        if self.position_overflow {
            self.error = Some("citation text position buffer limit exceeded".into());
            return;
        }
        let Some(citation) = openai_url_annotation_to_canonical(annotation, chat) else {
            self.error = Some("source citation cannot be represented as a URL answer span".into());
            return;
        };
        let identity = format!("{key}:{citation}");
        if self.seen.contains(&identity) {
            return;
        }
        if self.seen.len() >= 4096
            || self.retained_bytes.saturating_add(identity.len()) > 8 * 1024 * 1024
        {
            self.error = Some("citation metadata buffer limit exceeded".into());
            return;
        }
        self.retained_bytes += identity.len();
        self.seen.insert(identity);
        self.cited_parts.insert(key.to_owned());
        self.pending.push((key.to_owned(), citation));
    }

    pub(crate) fn take_ready(
        &mut self,
        finished: bool,
    ) -> Result<Vec<Value>, crate::formats::shared::AiSurfaceFinalizeError> {
        use crate::formats::shared::AiSurfaceFinalizeError;
        if let Some(error) = &self.error {
            return Err(AiSurfaceFinalizeError::new(error.clone()));
        }
        let mut ready = Vec::new();
        let mut pending = Vec::new();
        for (key, mut citation) in std::mem::take(&mut self.pending) {
            let start = citation["start_index"].as_u64().unwrap_or_default() as usize;
            let end = citation["end_index"].as_u64().unwrap_or_default() as usize;
            if self.invalid_parts.contains(&key) {
                return Err(AiSurfaceFinalizeError::new(
                    "citation source text changed inconsistently",
                ));
            }
            if end > self.lengths.get(&key).copied().unwrap_or_default() {
                if finished {
                    return Err(AiSurfaceFinalizeError::new(
                        "citation span exceeds its source text",
                    ));
                }
                pending.push((key, citation));
                continue;
            }
            let segment = self.parts.get(&key).and_then(|parts| {
                parts
                    .iter()
                    .find(|(local, _, len)| start >= *local && end <= local + len)
            });
            let Some((local, global, _)) = segment else {
                return Err(AiSurfaceFinalizeError::new(
                    "citation span crosses interleaved answer parts",
                ));
            };
            citation["start_index"] = Value::from((global + start - local) as u64);
            citation["end_index"] = Value::from((global + end - local) as u64);
            ready.push(citation);
        }
        self.pending = pending;
        Ok(ready)
    }
}

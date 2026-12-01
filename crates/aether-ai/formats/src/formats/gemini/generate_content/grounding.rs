//! Gemini grounding is indexed by original Part and UTF-8 bytes, not by the
//! ordinal of a rendered text block. Invalid anchors retain their source only.

use serde_json::Value;
use std::collections::BTreeMap;

use crate::formats::shared::citations::canonical_citation;

pub(super) fn field<'a>(value: &'a Value, camel: &str, snake: &str) -> Option<&'a Value> {
    value.get(camel).or_else(|| value.get(snake))
}

pub(super) struct Anchor {
    pub part: usize,
    pub start: usize,
    pub end: usize,
    pub text: String,
}

pub(super) fn part_index(segment: &Value) -> Option<usize> {
    match field(segment, "partIndex", "part_index") {
        None => Some(0),
        Some(index) => usize::try_from(index.as_u64()?).ok(),
    }
}

pub(super) fn byte_bounds(segment: &Value) -> Option<(usize, usize)> {
    let start = match field(segment, "startIndex", "start_index") {
        None => 0,
        Some(value) => usize::try_from(value.as_u64()?).ok()?,
    };
    let end = usize::try_from(field(segment, "endIndex", "end_index")?.as_u64()?).ok()?;
    (start < end).then_some((start, end))
}

pub(super) fn text_span<'a>(segment: &Value, text: &'a str) -> Option<(usize, usize, &'a str)> {
    let (start, end) = byte_bounds(segment)?;
    let cited = text.get(start..end)?;
    // A stale provider offset must not silently cite different answer text.
    if segment
        .get("text")
        .is_some_and(|value| value.as_str() != Some(cited))
    {
        return None;
    }
    Some((
        text[..start].chars().count(),
        text[..end].chars().count(),
        cited,
    ))
}

fn source(chunk: &Value) -> Option<(&str, Option<&str>)> {
    let source = chunk
        .get("web")
        .or_else(|| field(chunk, "retrievedContext", "retrieved_context"))?;
    let uri = source
        .get("uri")
        .or_else(|| source.get("url"))?
        .as_str()?
        .trim();
    if uri.is_empty() {
        return None;
    }
    let title = source.get("title").and_then(Value::as_str);
    Some((uri, title))
}

/// The resolver supplies target-local character positions. A failed resolver
/// leaves an unanchored source; it must not be filtered out by target encoders.
pub(super) fn citations(
    grounding: &Value,
    mut resolve: impl FnMut(&Value) -> Option<Anchor>,
) -> Vec<(Option<usize>, Value)> {
    let chunks = field(grounding, "groundingChunks", "grounding_chunks")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let supports = field(grounding, "groundingSupports", "grounding_supports")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let mut result = Vec::new();
    for support in supports {
        let anchor = support.get("segment").and_then(&mut resolve);
        let indices = field(support, "groundingChunkIndices", "grounding_chunk_indices")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        for index in indices {
            let Some((uri, title)) = index
                .as_u64()
                .and_then(|index| usize::try_from(index).ok())
                .and_then(|index| chunks.get(index))
                .and_then(source)
            else {
                continue;
            };
            result.push((
                anchor.as_ref().map(|anchor| anchor.part),
                canonical_citation(
                    uri,
                    title,
                    anchor.as_ref().map(|anchor| anchor.start),
                    anchor.as_ref().map(|anchor| anchor.end),
                    anchor.as_ref().map(|anchor| anchor.text.as_str()),
                ),
            ));
        }
    }
    if result.is_empty() {
        result.extend(
            chunks
                .iter()
                .filter_map(source)
                .map(|(uri, title)| (None, canonical_citation(uri, title, None, None, None))),
        );
    }
    result
}

#[derive(Default)]
struct PartRanges {
    bytes: usize,
    ambiguous: bool,
    // (source start, source end, rendered answer start), all UTF-8 bytes.
    ranges: Vec<(usize, usize, usize)>,
}

/// A repeated text slot across stream chunks is a delta of that Part. Preserve
/// a range only while it maps contiguously into the emitted answer. Interleaved
/// parts or a slot reused for another content kind cannot invent an anchor.
#[derive(Default)]
pub(super) struct StreamParts {
    parts: BTreeMap<usize, PartRanges>,
    ranges: usize,
    exhausted: bool,
}

impl StreamParts {
    pub(super) fn observe(&mut self, index: usize, part: &Value, rendered_start: usize) {
        if self.exhausted {
            return;
        }
        if self.parts.len() >= 4096 && !self.parts.contains_key(&index) {
            self.exhausted = true;
            self.parts.clear();
            return;
        }
        let state = self.parts.entry(index).or_default();
        let Some(text) = part
            .get("text")
            .and_then(Value::as_str)
            .filter(|_| part.get("thought").and_then(Value::as_bool) != Some(true))
        else {
            state.ambiguous = true;
            return;
        };
        if state.ambiguous || text.is_empty() {
            return;
        }
        let start = state.bytes;
        state.bytes += text.len();
        if let Some((local_start, local_end, global_start)) = state.ranges.last_mut() {
            if *global_start + (*local_end - *local_start) == rendered_start {
                *local_end = state.bytes;
                return;
            }
        }
        self.ranges += 1;
        if self.ranges > 8192 {
            self.exhausted = true;
            self.parts.clear();
            return;
        }
        state.ranges.push((start, state.bytes, rendered_start));
    }

    fn global_bounds(&self, segment: &Value, rendered: &str) -> Option<(usize, usize)> {
        if self.exhausted {
            return None;
        }
        let state = self.parts.get(&part_index(segment)?)?;
        if state.ambiguous {
            return None;
        }
        let (start, end) = byte_bounds(segment)?;
        let &(local_start, _, global_start) = state
            .ranges
            .iter()
            .find(|(local_start, local_end, _)| *local_start <= start && end <= *local_end)?;
        let start = global_start + start - local_start;
        let end = global_start + end - local_start;
        let text = rendered.get(start..end)?;
        if segment
            .get("text")
            .is_some_and(|value| value.as_str() != Some(text))
        {
            return None;
        }
        Some((start, end))
    }

    pub(super) fn citations(&self, grounding: &Value, rendered: &str) -> Vec<Value> {
        citations(grounding, |segment| {
            let (start, end) = self.global_bounds(segment, rendered)?;
            Some(Anchor {
                part: 0,
                start: rendered[..start].chars().count(),
                end: rendered[..end].chars().count(),
                text: rendered[start..end].to_owned(),
            })
        })
        .into_iter()
        .map(|(_, citation)| citation)
        .collect()
    }

    /// SSE aggregation may coalesce neighboring text Parts or split them at a
    /// tool/media/thinking boundary. Rewrite only the known segment coordinates
    /// against the actual rebuilt Parts; keep unrepresentable sources unanchored.
    pub(super) fn remap(&self, grounding: &mut Value, rendered: &str, parts: &[Value]) {
        let supports_key = if grounding.get("groundingSupports").is_some() {
            "groundingSupports"
        } else {
            "grounding_supports"
        };
        let Some(supports) = grounding
            .get_mut(supports_key)
            .and_then(Value::as_array_mut)
        else {
            return;
        };
        for support in supports {
            let mapped = support
                .get("segment")
                .and_then(|segment| self.global_bounds(segment, rendered))
                .and_then(|(start, end)| {
                    let mut offset = 0;
                    for (index, part) in parts.iter().enumerate() {
                        let Some(text) = part
                            .get("text")
                            .and_then(Value::as_str)
                            .filter(|_| part.get("thought").and_then(Value::as_bool) != Some(true))
                        else {
                            continue;
                        };
                        if offset <= start && end <= offset + text.len() {
                            return Some((index, start - offset, end - offset));
                        }
                        offset += text.len();
                    }
                    None
                });
            let Some(support) = support.as_object_mut() else {
                continue;
            };
            let Some((index, start, end)) = mapped else {
                support.remove("segment");
                continue;
            };
            if let Some(segment) = support.get_mut("segment").and_then(Value::as_object_mut) {
                for key in ["part_index", "start_index", "end_index"] {
                    segment.remove(key);
                }
                segment.insert("partIndex".into(), Value::from(index));
                segment.insert("startIndex".into(), Value::from(start));
                segment.insert("endIndex".into(), Value::from(end));
            }
        }
    }
}

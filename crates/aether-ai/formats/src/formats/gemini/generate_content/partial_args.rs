//! Assemble only the explicitly streamed FunctionCall dialect. Ordinary calls
//! are complete snapshots and must never be joined by optional/repeated ids.
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use crate::formats::shared::AiSurfaceFinalizeError;

const MAX_BYTES: usize = 8 * 1024 * 1024;
const MAX_FRAGMENTS: usize = 16_384;
const MAX_PATHS: usize = 4_096;
const MAX_NODES: usize = 65_536;

fn invalid(message: &str) -> AiSurfaceFinalizeError {
    AiSurfaceFinalizeError::new(format!(
        "invalid Gemini streamed function arguments: {message}"
    ))
}

fn field<'a>(object: &'a Map<String, Value>, camel: &str, snake: &str) -> Option<&'a Value> {
    object.get(camel).or_else(|| object.get(snake))
}

fn continues(object: &Map<String, Value>) -> Result<bool, AiSurfaceFinalizeError> {
    match field(object, "willContinue", "will_continue") {
        None => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        _ => Err(invalid("willContinue must be a boolean")),
    }
}

pub(super) fn is_partial_call(call: &Map<String, Value>) -> bool {
    field(call, "partialArgs", "partial_args").is_some()
        || field(call, "willContinue", "will_continue") == Some(&Value::Bool(true))
}

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
enum Segment {
    Key(String),
    Index(usize),
}

/// A singular JSONPath can locate a value being constructed. Wildcards,
/// slices, filters and relative/negative indexes cannot identify a new leaf.
fn path(value: &str) -> Result<Vec<Segment>, AiSurfaceFinalizeError> {
    if !value.starts_with('$') || value.len() > 2_048 {
        return Err(invalid("expected a bounded singular JSONPath"));
    }
    let bytes = value.as_bytes();
    let mut at = 1;
    let mut segments = Vec::new();
    while at < bytes.len() {
        if segments.len() >= 64 {
            return Err(invalid("JSONPath exceeds the nesting limit"));
        }
        match bytes[at] {
            b'.' => {
                at += 1;
                let start = at;
                while at < bytes.len() && !matches!(bytes[at], b'.' | b'[') {
                    at += 1;
                }
                let key = &value[start..at];
                if key.is_empty()
                    || key.chars().enumerate().any(|(position, ch)| {
                        !(ch == '_'
                            || ch.is_ascii_alphabetic()
                            || !ch.is_ascii()
                            || (position != 0 && ch.is_ascii_digit()))
                    })
                {
                    return Err(invalid("unsupported JSONPath member selector"));
                }
                segments.push(Segment::Key(key.to_string()));
            }
            b'[' => {
                at += 1;
                if at >= bytes.len() {
                    return Err(invalid("unterminated JSONPath selector"));
                }
                if matches!(bytes[at], b'\'' | b'"') {
                    let quote = bytes[at];
                    at += 1;
                    let mut encoded = String::from("\"");
                    let mut closed = false;
                    while at < bytes.len() {
                        if bytes[at] == quote {
                            at += 1;
                            closed = true;
                            break;
                        }
                        if bytes[at] == b'\\' {
                            at += 1;
                            let Some(&escaped) = bytes.get(at) else {
                                return Err(invalid("unterminated JSONPath escape"));
                            };
                            if !escaped.is_ascii() {
                                return Err(invalid("invalid JSONPath escape"));
                            }
                            if quote == b'\'' && escaped == b'\'' {
                                encoded.push('\'');
                            } else {
                                encoded.push('\\');
                                encoded.push(escaped as char);
                            }
                            at += 1;
                        } else {
                            let ch = value[at..].chars().next().unwrap();
                            if ch == '"' {
                                encoded.push('\\');
                            }
                            encoded.push(ch);
                            at += ch.len_utf8();
                        }
                    }
                    if !closed || bytes.get(at) != Some(&b']') {
                        return Err(invalid("expected a single quoted JSONPath member"));
                    }
                    at += 1;
                    encoded.push('"');
                    let key = serde_json::from_str::<String>(&encoded)
                        .map_err(|_| invalid("invalid JSONPath member escape"))?;
                    segments.push(Segment::Key(key));
                } else {
                    let start = at;
                    while at < bytes.len() && bytes[at].is_ascii_digit() {
                        at += 1;
                    }
                    let digits = &value[start..at];
                    if digits.is_empty()
                        || (digits.len() > 1 && digits.starts_with('0'))
                        || bytes.get(at) != Some(&b']')
                    {
                        return Err(invalid("expected a nonnegative singular array index"));
                    }
                    let index = digits
                        .parse::<usize>()
                        .ok()
                        .filter(|index| *index < 4_096)
                        .ok_or_else(|| invalid("array index exceeds the conversion limit"))?;
                    at += 1;
                    segments.push(Segment::Index(index));
                }
            }
            _ => return Err(invalid("unsupported JSONPath selector")),
        }
    }
    if !matches!(segments.first(), Some(Segment::Key(_))) {
        return Err(invalid("function arguments must be an object"));
    }
    Ok(segments)
}

#[derive(Default)]
enum Node {
    #[default]
    Missing,
    Object(BTreeMap<String, Node>),
    Array(Vec<Node>),
    Scalar(Value),
}

impl Node {
    fn leaf<'a>(
        &'a mut self,
        path: &[Segment],
        nodes: &mut usize,
    ) -> Result<&'a mut Node, AiSurfaceFinalizeError> {
        let Some((segment, rest)) = path.split_first() else {
            return Ok(self);
        };
        if matches!(self, Self::Missing) {
            *self = match segment {
                Segment::Key(_) => Self::Object(BTreeMap::new()),
                Segment::Index(_) => Self::Array(Vec::new()),
            };
        }
        let child = match (self, segment) {
            (Self::Object(object), Segment::Key(key)) => {
                if !object.contains_key(key) {
                    *nodes += 1;
                    if *nodes > MAX_NODES {
                        return Err(invalid("argument tree exceeds the conversion limit"));
                    }
                }
                object.entry(key.clone()).or_default()
            }
            (Self::Array(array), Segment::Index(index)) => {
                if array.len() <= *index {
                    *nodes += index + 1 - array.len();
                    if *nodes > MAX_NODES {
                        return Err(invalid("argument tree exceeds the conversion limit"));
                    }
                    array.resize_with(index + 1, Self::default);
                }
                &mut array[*index]
            }
            _ => return Err(invalid("conflicting argument paths")),
        };
        child.leaf(rest, nodes)
    }

    fn finish(self) -> Result<Value, AiSurfaceFinalizeError> {
        match self {
            Self::Missing => Err(invalid("array contains an unspecified element")),
            Self::Scalar(value) => Ok(value),
            Self::Object(object) => object
                .into_iter()
                .map(|(key, value)| Ok((key, value.finish()?)))
                .collect::<Result<Map<_, _>, _>>()
                .map(Value::Object),
            Self::Array(array) => array
                .into_iter()
                .map(Self::finish)
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Array),
        }
    }
}

struct ActiveCall {
    name: String,
    id: String,
    signature: String,
    arguments: Node,
    open_strings: BTreeSet<Vec<Segment>>,
    paths: usize,
    nodes: usize,
    bytes: usize,
    fragments: usize,
}

impl Default for ActiveCall {
    fn default() -> Self {
        Self {
            name: String::new(),
            id: String::new(),
            signature: String::new(),
            arguments: Node::Object(BTreeMap::new()),
            open_strings: BTreeSet::new(),
            paths: 0,
            nodes: 1,
            bytes: 0,
            fragments: 0,
        }
    }
}

fn merge_identity(
    stored: &mut String,
    incoming: Option<&Value>,
) -> Result<(), AiSurfaceFinalizeError> {
    let Some(incoming) = incoming else {
        return Ok(());
    };
    let incoming = incoming
        .as_str()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| invalid("call name/id must be a nonempty string"))?;
    if !stored.is_empty() && stored != incoming {
        return Err(invalid("call identity changed before it was closed"));
    }
    if stored.is_empty() {
        stored.push_str(incoming);
    }
    Ok(())
}

impl ActiveCall {
    fn push(
        &mut self,
        call: &Map<String, Value>,
        signature: Option<&str>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        self.fragments += 1;
        self.bytes = self
            .bytes
            .saturating_add(
                serde_json::to_vec(call)
                    .map_err(|_| invalid("invalid call JSON"))?
                    .len(),
            )
            .saturating_add(signature.map(str::len).unwrap_or_default());
        if self.bytes > MAX_BYTES || self.fragments > MAX_FRAGMENTS {
            return Err(invalid("partial call exceeds the conversion buffer limit"));
        }
        if call.keys().any(|key| {
            !matches!(
                key.as_str(),
                "id" | "name" | "partialArgs" | "partial_args" | "willContinue" | "will_continue"
            )
        }) {
            return Err(invalid("unsupported field in a partial function call"));
        }
        merge_identity(&mut self.name, call.get("name"))?;
        merge_identity(&mut self.id, call.get("id"))?;
        if let Some(signature) = signature.filter(|signature| !signature.is_empty()) {
            if !self.signature.is_empty() && self.signature != signature {
                return Err(invalid(
                    "thought signature changed before the call was closed",
                ));
            }
            if self.signature.is_empty() {
                self.signature.push_str(signature);
            }
        }
        let Some(partials) = field(call, "partialArgs", "partial_args") else {
            return Ok(());
        };
        let partials = partials
            .as_array()
            .ok_or_else(|| invalid("partialArgs must be an array"))?;
        self.fragments = self.fragments.saturating_add(partials.len());
        if self.fragments > MAX_FRAGMENTS {
            return Err(invalid("too many argument fragments"));
        }
        for partial in partials {
            let partial = partial
                .as_object()
                .ok_or_else(|| invalid("argument fragment must be an object"))?;
            if partial.keys().any(|key| {
                !matches!(
                    key.as_str(),
                    "jsonPath"
                        | "json_path"
                        | "willContinue"
                        | "will_continue"
                        | "nullValue"
                        | "null_value"
                        | "numberValue"
                        | "number_value"
                        | "stringValue"
                        | "string_value"
                        | "boolValue"
                        | "bool_value"
                )
            }) {
                return Err(invalid("unsupported field in an argument fragment"));
            }
            let path = path(
                field(partial, "jsonPath", "json_path")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("argument fragment is missing jsonPath"))?,
            )?;
            let continues = continues(partial)?;
            let mut value = None;
            for (camel, snake, expected) in [
                ("nullValue", "null_value", 0),
                ("numberValue", "number_value", 1),
                ("stringValue", "string_value", 2),
                ("boolValue", "bool_value", 3),
            ] {
                if let Some(candidate) = field(partial, camel, snake) {
                    if value.is_some()
                        || !match expected {
                            0 => candidate.is_null(),
                            1 => candidate.is_number(),
                            2 => candidate.is_string(),
                            _ => candidate.is_boolean(),
                        }
                    {
                        return Err(invalid("fragment must contain one correctly typed delta"));
                    }
                    value = Some(candidate.clone());
                }
            }
            if continues && !value.as_ref().is_some_and(Value::is_string) {
                return Err(invalid("only string fragments can continue"));
            }
            let was_open = self.open_strings.contains(&path);
            let leaf = self.arguments.leaf(&path, &mut self.nodes)?;
            if was_open {
                let Node::Scalar(Value::String(text)) = leaf else {
                    return Err(invalid("invalid continuing string state"));
                };
                match value {
                    Some(Value::String(delta)) => text.push_str(&delta),
                    None => {}
                    _ => return Err(invalid("continuing string changed its value type")),
                }
            } else {
                if !matches!(leaf, Node::Missing) {
                    return Err(invalid("completed argument path was assigned again"));
                }
                *leaf = Node::Scalar(
                    value.ok_or_else(|| invalid("empty fragment does not close an open string"))?,
                );
                self.paths += 1;
                if self.paths > MAX_PATHS {
                    return Err(invalid("too many argument paths"));
                }
            }
            if continues {
                self.open_strings.insert(path);
            } else {
                self.open_strings.remove(&path);
            }
        }
        Ok(())
    }
}

pub(super) enum Progress {
    Ordinary,
    Pending,
    Complete {
        call: Map<String, Value>,
        signature: Option<String>,
    },
}

#[derive(Default)]
pub(super) struct PartialCalls {
    active: Option<ActiveCall>,
}

impl PartialCalls {
    pub(super) fn validate_part(
        &self,
        part: &Map<String, Value>,
        call: &Map<String, Value>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        if self.active.is_some() || is_partial_call(call) {
            if part.keys().any(|key| {
                !matches!(
                    key.as_str(),
                    "functionCall" | "function_call" | "thoughtSignature" | "thought_signature"
                )
            }) {
                return Err(invalid("unsupported metadata on a partial function part"));
            }
            if field(part, "thoughtSignature", "thought_signature")
                .is_some_and(|signature| !signature.is_string())
            {
                return Err(invalid("thought signature must be a string"));
            }
        }
        Ok(())
    }

    pub(super) fn ensure_closed(&self) -> Result<(), AiSurfaceFinalizeError> {
        if self.active.is_some() {
            Err(invalid("function call ended before its final fragment"))
        } else {
            Ok(())
        }
    }

    pub(super) fn push(
        &mut self,
        call: &Map<String, Value>,
        signature: Option<&str>,
    ) -> Result<Progress, AiSurfaceFinalizeError> {
        let continuing = continues(call)?;
        if self.active.is_none() && !is_partial_call(call) {
            return Ok(Progress::Ordinary);
        }
        self.active
            .get_or_insert_with(ActiveCall::default)
            .push(call, signature)?;
        if continuing {
            return Ok(Progress::Pending);
        }
        let active = self.active.take().unwrap();
        if active.name.is_empty() || !active.open_strings.is_empty() {
            return Err(invalid(
                "final function fragment has no name or an unclosed string",
            ));
        }
        let mut call = Map::new();
        call.insert("name".into(), Value::String(active.name));
        if !active.id.is_empty() {
            call.insert("id".into(), Value::String(active.id));
        }
        call.insert("args".into(), active.arguments.finish()?);
        Ok(Progress::Complete {
            call,
            signature: (!active.signature.is_empty()).then_some(active.signature),
        })
    }
}

/// Whole JSON can contain a closed sequence of parts, but cannot contain an
/// unfinished call. Only schema-level functionCall fields enter the assembler.
pub(super) fn normalize_parts(
    parts: &[Value],
) -> Result<Option<Vec<Value>>, AiSurfaceFinalizeError> {
    if !parts.iter().any(|part| {
        part.as_object()
            .and_then(|part| field(part, "functionCall", "function_call"))
            .and_then(Value::as_object)
            .is_some_and(|call| {
                is_partial_call(call) || field(call, "willContinue", "will_continue").is_some()
            })
    }) {
        return Ok(None);
    }
    let mut state = PartialCalls::default();
    let mut normalized = Vec::new();
    for part in parts {
        let Some(object) = part.as_object() else {
            state.ensure_closed()?;
            normalized.push(part.clone());
            continue;
        };
        let Some(call) = field(object, "functionCall", "function_call").and_then(Value::as_object)
        else {
            state.ensure_closed()?;
            normalized.push(part.clone());
            continue;
        };
        state.validate_part(object, call)?;
        let signature =
            field(object, "thoughtSignature", "thought_signature").and_then(Value::as_str);
        match state.push(call, signature)? {
            Progress::Ordinary => normalized.push(part.clone()),
            Progress::Pending => {}
            Progress::Complete { call, signature } => {
                let mut part = object.clone();
                part.remove("function_call");
                part.remove("thought_signature");
                part.insert("functionCall".into(), Value::Object(call));
                if let Some(signature) = signature {
                    part.insert("thoughtSignature".into(), Value::String(signature));
                }
                normalized.push(Value::Object(part));
            }
        }
    }
    state.ensure_closed()?;
    Ok(Some(normalized))
}

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::audio::{output_audio_format, ChatAudioAccumulator, MAX_CHAT_AUDIO_BYTES};
use serde_json::{json, Map, Value};

#[cfg(test)]
#[path = "audio_tests.rs"]
mod audio_tests;
use sha2::{Digest, Sha256};

use crate::formats::context::strict_format_conversion;
use crate::formats::openai::chat::response::openai_chat_reasoning_texts;
use crate::formats::openai::namespace::NamespaceToolAliases;
use crate::formats::openai::responses::{
    decode_gemini_tool_signature_carrier, encode_gemini_tool_signature_carrier_with_direction,
    openai_responses_message_item_id, openai_responses_reasoning_text_parts,
    openai_responses_synthetic_reasoning_item_id,
    response::{
        ensure_modern_openai_responses_response_fields, openai_responses_current_timestamp,
    },
    GeminiToolSignatureCarrierDirection,
};
use crate::formats::openai::usage::merge_chat_stream_usage;
use crate::formats::shared::citations::canonical_citations_to_openai_annotations;
use crate::formats::shared::response::build_generated_tool_call_id;
use crate::formats::shared::sse::{encode_done_sse, encode_json_sse};
use crate::formats::shared::stream_core::common::*;
use crate::formats::shared::AiSurfaceFinalizeError;
use crate::protocol::canonical::{
    openai_content_to_blocks, CanonicalContentBlock, OpenAIChatGoogleThoughtState,
};

fn normalize_openai_service_tier(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty() && value.len() <= 64)
        .map(str::to_ascii_lowercase)
}

fn readable_chat_choice_index(value: Option<&Value>) -> Option<String> {
    let raw = match value? {
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.trim().to_string(),
        _ => return None,
    };
    if let Ok(index) = raw.parse::<u64>() {
        return Some(index.to_string());
    }
    let index = raw.parse::<f64>().ok()?;
    (index.is_finite() && index >= 0.0 && index.fract() == 0.0).then(|| index.to_string())
}

const MAX_CHAT_TOOL_NAME_BYTES: usize = 1024;
const MAX_CHAT_PENDING_NAME_BYTES: usize = 1024 * 1024;
pub(crate) const MAX_CHAT_PENDING_ARGUMENT_BYTES: usize = 64 * 1024 * 1024;

/// Names visible on the upstream Chat wire, derived once from the client tool
/// catalogue, including the namespace aliases already used by request conversion.
pub(crate) fn chat_tool_name_declarations(context: &Value) -> BTreeSet<(String, String)> {
    let tools = crate::provider_compat::tool_search::request_tools_for_aliases(
        &context["original_request_body"],
    );
    let aliases = NamespaceToolAliases::from_report_context(context);
    let mut declarations = BTreeSet::new();
    for (index, tool) in tools.iter().enumerate() {
        for alias in aliases.tools_for_source(index) {
            declarations.insert((String::new(), alias.chat_name.clone()));
            if declarations.len() > 4096 {
                return BTreeSet::new();
            }
        }
        if tool["type"] == "namespace" {
            continue;
        }
        let definition = tool
            .get("function")
            .or_else(|| tool.get("custom"))
            .unwrap_or(tool);
        if let Some(name) = definition
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty() && name.len() <= MAX_CHAT_TOOL_NAME_BYTES)
        {
            declarations.insert((String::new(), name.to_owned()));
        }
        for declaration in tool
            .get("functionDeclarations")
            .or_else(|| tool.get("function_declarations"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(name) = declaration
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty() && name.len() <= MAX_CHAT_TOOL_NAME_BYTES)
            {
                declarations.insert((String::new(), name.to_owned()));
            }
        }
        // Declining the catalogue is safer than retaining a partial list and
        // treating omitted operator/provider tools as invalid declarations.
        if declarations.len() > 4096 {
            return BTreeSet::new();
        }
    }
    // Gemini may put separate declaration groups in several unnamed tool
    // containers; do not let identity-based alias deduplication collapse them.
    for tool in context
        .pointer("/original_request_body/tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        for declaration in tool
            .get("functionDeclarations")
            .or_else(|| tool.get("function_declarations"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(name) = declaration
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty() && name.len() <= MAX_CHAT_TOOL_NAME_BYTES)
            {
                declarations.insert((String::new(), name.to_owned()));
                if declarations.len() > 4096 {
                    return BTreeSet::new();
                }
            }
        }
    }
    for function in context
        .pointer("/original_request_body/functions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let Some(name) = function
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty() && name.len() <= MAX_CHAT_TOOL_NAME_BYTES)
        {
            declarations.insert((String::new(), name.to_owned()));
            if declarations.len() > 4096 {
                return BTreeSet::new();
            }
        }
    }
    declarations
}

/// Shared by the streaming parser and the Chat SSE-to-JSON aggregator. Once a
/// declared prefix has been seen, exhausted candidates never restart at a later
/// fragment. Undeclared complete names retain the existing literal-name path.
#[derive(Debug, Default)]
pub(crate) struct OpenAIChatToolNameState {
    candidates: BTreeSet<String>,
    seen: bool,
    exhausted: bool,
    resolved: Option<String>,
}

impl OpenAIChatToolNameState {
    pub(crate) fn observe(
        &mut self,
        fragment: &str,
        declarations: &BTreeSet<(String, String)>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        use crate::provider_compat::custom_tools::{
            extend_tool_name_candidates, resolve_tool_name_candidates, ToolNameResolution,
        };
        if fragment.is_empty() {
            return Ok(());
        }
        if fragment.len() > MAX_CHAT_TOOL_NAME_BYTES {
            return Err(AiSurfaceFinalizeError::new(
                "tool name exceeds compatibility buffer limit",
            ));
        }
        if let Some(name) = &self.resolved {
            return if name == fragment {
                Ok(())
            } else {
                Err(AiSurfaceFinalizeError::new(
                    "tool name changed after confirmation",
                ))
            };
        }
        if self.exhausted {
            return Ok(());
        }
        let next = extend_tool_name_candidates(&self.candidates, fragment, "", declarations)?;
        if !self.seen && (declarations.is_empty() || next.is_empty()) {
            self.resolved = Some(fragment.to_owned());
            self.seen = true;
            return Ok(());
        }
        self.seen = true;
        self.exhausted = next.is_empty();
        self.candidates = next;
        if let ToolNameResolution::Unique(name) =
            resolve_tool_name_candidates(&self.candidates, "", declarations, false)
        {
            self.resolved = Some(name);
            self.candidates.clear();
        }
        Ok(())
    }

    pub(crate) fn finish(
        &mut self,
        declarations: &BTreeSet<(String, String)>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        use crate::provider_compat::custom_tools::{
            resolve_tool_name_candidates, ToolNameResolution,
        };
        if self.resolved.is_some() {
            return Ok(());
        }
        if self.exhausted || !self.seen {
            return Err(AiSurfaceFinalizeError::new(
                "tool call ended without a complete valid name",
            ));
        }
        match resolve_tool_name_candidates(&self.candidates, "", declarations, true) {
            ToolNameResolution::Unique(name) => {
                self.resolved = Some(name);
                self.candidates.clear();
                Ok(())
            }
            _ => Err(AiSurfaceFinalizeError::new(
                "tool call name is ambiguous or incomplete",
            )),
        }
    }

    pub(crate) fn resolved_name(&self) -> Option<&str> {
        self.resolved.as_deref()
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.candidates
            .iter()
            .map(String::len)
            .sum::<usize>()
            .saturating_add(self.resolved.as_ref().map_or(0, String::len))
    }
}

/// The deprecated wire format has no call index or id. Hold this one call
/// until the selected choice ends so a later modern tool_calls takes priority.
#[derive(Debug, Default)]
pub(crate) struct OpenAIChatLegacyFunctionCall {
    active: bool,
    name_state: OpenAIChatToolNameState,
    literal_name: String,
    arguments: String,
}

impl OpenAIChatLegacyFunctionCall {
    pub(crate) fn retained_bytes(&self) -> usize {
        self.name_state
            .retained_bytes()
            .saturating_add(self.literal_name.len())
            .saturating_add(self.arguments.len())
    }

    pub(crate) fn observe(
        &mut self,
        value: &Value,
        declarations: &BTreeSet<(String, String)>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        if value.is_null() {
            return Ok(());
        }
        let object = value.as_object().ok_or_else(|| {
            AiSurfaceFinalizeError::new("legacy function_call must be an object or null")
        })?;
        if object
            .keys()
            .any(|key| !matches!(key.as_str(), "name" | "arguments"))
        {
            return Err(AiSurfaceFinalizeError::new(
                "legacy function_call contains unsupported fields",
            ));
        }
        for key in ["name", "arguments"] {
            if object
                .get(key)
                .is_some_and(|value| !value.is_string() && !value.is_null())
            {
                return Err(AiSurfaceFinalizeError::new(
                    "legacy function_call name and arguments must be strings",
                ));
            }
        }
        if let Some(name) = object
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
        {
            self.active = true;
            if declarations.is_empty() {
                // With no catalogue, legacy name fragments follow their wire
                // concatenation semantics. No partial name is emitted early.
                if name.len() > MAX_CHAT_TOOL_NAME_BYTES.saturating_sub(self.literal_name.len()) {
                    return Err(AiSurfaceFinalizeError::new(
                        "legacy tool name exceeds compatibility buffer limit",
                    ));
                }
                self.literal_name.push_str(name);
            } else {
                self.name_state.observe(name, declarations)?;
            }
        }
        if let Some(arguments) = object
            .get("arguments")
            .and_then(Value::as_str)
            .filter(|arguments| !arguments.is_empty())
        {
            self.active = true;
            if arguments.len()
                > MAX_CHAT_PENDING_ARGUMENT_BYTES.saturating_sub(self.retained_bytes())
            {
                return Err(AiSurfaceFinalizeError::new(
                    "legacy tool arguments exceed compatibility buffer limit",
                ));
            }
            self.arguments.push_str(arguments);
        }
        Ok(())
    }

    pub(crate) fn into_value(
        mut self,
        declarations: &BTreeSet<(String, String)>,
    ) -> Result<Option<Value>, AiSurfaceFinalizeError> {
        if !self.active {
            return Ok(None);
        }
        let name = if declarations.is_empty() {
            if self.literal_name.trim().is_empty() {
                return Err(AiSurfaceFinalizeError::new(
                    "legacy tool call ended without a complete name",
                ));
            }
            self.literal_name
        } else {
            self.name_state.finish(declarations)?;
            self.name_state
                .resolved_name()
                .expect("finished tool name")
                .to_owned()
        };
        Ok(Some(json!({"name":name,"arguments":self.arguments})))
    }
}

#[derive(Default)]
struct OpenAIChatProviderToolState {
    canonical_index: usize,
    id: Option<String>,
    name: Option<String>,
    name_state: OpenAIChatToolNameState,
    pending_arguments: String,
    started_emitted: bool,
    custom_open: bool,
    custom_input_bytes: usize,
}

impl OpenAIChatProviderToolState {
    fn finish_pending_header(
        &mut self,
        declarations: &BTreeSet<(String, String)>,
        response_id: &str,
        model: &str,
        out: &mut Vec<CanonicalStreamFrame>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        self.name_state.finish(declarations)?;
        self.name = self.name_state.resolved_name().map(str::to_owned);
        if self.started_emitted {
            return Ok(());
        }
        let (Some(call_id), Some(name)) = (self.id.clone(), self.name.clone()) else {
            return Err(AiSurfaceFinalizeError::new(
                "tool call ended before its name or call id",
            ));
        };
        out.push(CanonicalStreamFrame {
            id: response_id.into(),
            model: model.into(),
            event: CanonicalStreamEvent::ToolCallStart {
                index: self.canonical_index,
                call_id,
                name,
            },
        });
        self.started_emitted = true;
        if !self.pending_arguments.is_empty() {
            out.push(CanonicalStreamFrame {
                id: response_id.into(),
                model: model.into(),
                event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                    index: self.canonical_index,
                    arguments: std::mem::take(&mut self.pending_arguments),
                },
            });
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
pub(crate) struct OpenAIChatToolHeaderContinuation {
    wire_index: Option<usize>,
    id: Option<String>,
    name: Option<String>,
    arguments: String,
    disabled: bool,
}

impl OpenAIChatToolHeaderContinuation {
    pub(crate) fn disable(&mut self) {
        self.disabled = true;
        self.arguments = String::new();
    }

    fn unfinished(&self) -> bool {
        !self.disabled
            && serde_json::from_str::<serde::de::IgnoredAny>(&self.arguments)
                .is_err_and(|error| error.is_eof())
    }

    pub(crate) fn begin_batch(&mut self, call_count: usize) {
        if call_count > 1 {
            self.disable();
        }
    }

    pub(crate) fn reassign_from(
        &mut self,
        tool_call: &Map<String, Value>,
        target_exists: bool,
    ) -> Option<usize> {
        let Some(wire_index) = tool_call
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
        else {
            self.disable();
            return None;
        };
        let call_id = tool_call
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.trim().is_empty())?;
        let name = tool_call
            .get("function")?
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())?;
        let previous = self.wire_index?;
        if target_exists
            || previous == wire_index
            || self.id.as_deref() != Some(call_id)
            || self.name.as_deref() != Some(name)
            || tool_call
                .get("type")
                .is_some_and(|kind| kind.as_str() != Some("function"))
            || !self.unfinished()
        {
            return None;
        }
        self.wire_index = Some(wire_index);
        Some(previous)
    }

    pub(crate) fn observe(
        &mut self,
        wire_index: usize,
        new_call: bool,
        id: Option<&str>,
        name: Option<&str>,
        arguments: Option<&str>,
    ) {
        if self.disabled {
            return;
        }
        if new_call {
            // Once another call interleaves, a repeated header is ambiguous,
            // even if that other call later finishes before the first one.
            if self.wire_index.is_some()
                && serde_json::from_str::<serde::de::IgnoredAny>(&self.arguments).is_err()
            {
                self.disable();
                return;
            }
            self.wire_index = Some(wire_index);
            self.arguments.clear();
        }
        if self.wire_index == Some(wire_index) {
            if self.id.as_deref() != id {
                self.id = id.map(ToOwned::to_owned);
            }
            if self.name.as_deref() != name {
                self.name = name.map(ToOwned::to_owned);
            }
            if let Some(arguments) = arguments {
                // This probe only establishes whether reassignment is safe;
                // exceeding its bound leaves normal tool streaming intact.
                const MAX_ARGUMENT_PROBE_BYTES: usize = 1024 * 1024;
                if arguments.len() > MAX_ARGUMENT_PROBE_BYTES.saturating_sub(self.arguments.len()) {
                    self.disable();
                } else {
                    self.arguments.push_str(arguments);
                }
            }
        }
    }
}

#[derive(Default)]
pub struct OpenAIChatProviderState {
    pub(crate) observed_end: bool,
    terminal_only: bool,
    citations_observation_only: bool,
    citations: crate::formats::shared::citations::OpenAiCitationStream,
    response_id: Option<String>,
    model: Option<String>,
    actual_service_tier: Option<String>,
    started: bool,
    finished: bool,
    selected_choice: Option<String>,
    pending_finish_reason: Option<String>,
    usage_snapshot: Option<Value>,
    last_reasoning_index: Option<usize>,
    google_thought: OpenAIChatGoogleThoughtState,
    tool_calls: BTreeMap<usize, OpenAIChatProviderToolState>,
    next_tool_index: usize,
    tool_header_continuation: OpenAIChatToolHeaderContinuation,
    tool_name_declarations: Option<BTreeSet<(String, String)>>,
    tool_name_bytes: usize,
    pending_tool_argument_bytes: usize,
    legacy_function_call: OpenAIChatLegacyFunctionCall,
    audio: ChatAudioAccumulator,
    modern_tool_calls_seen: bool,
}

#[derive(Default)]
struct OpenAIResponsesProviderToolState {
    call_id: String,
    name: String,
    arguments: String,
    emitted_arguments_len: usize,
    started_emitted: bool,
    custom_input: String,
    custom_started: bool,
    custom_finished: bool,
}

#[derive(Default)]
struct OpenAIResponsesProviderToolResultState {
    content: String,
    emitted: bool,
}

#[derive(Default)]
pub struct OpenAIResponsesProviderState {
    terminal_only: bool,
    citations_observation_only: bool,
    citations: crate::formats::shared::citations::OpenAiCitationStream,
    response_id: Option<String>,
    model: Option<String>,
    actual_service_tier: Option<String>,
    started: bool,
    finished: bool,
    text_parts: BTreeMap<String, String>,
    refusal_parts: BTreeMap<String, String>,
    reasoning: String,
    reasoning_parts: BTreeMap<usize, String>,
    tool_calls: BTreeMap<usize, OpenAIResponsesProviderToolState>,
    tool_results: BTreeMap<usize, OpenAIResponsesProviderToolResultState>,
    tool_index_by_key: BTreeMap<String, usize>,
    image_item_keys: BTreeSet<String>,
    opaque_completed_item_keys: BTreeSet<OpenAIResponsesOutputItemKey>,
    seen_tool_signature_carriers: BTreeSet<String>,
    pending_tool_signatures: VecDeque<String>,
    last_tool_index: Option<usize>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum OpenAIResponsesOutputItemKey {
    Full(String),
    Digest([u8; 32]),
}

impl OpenAIChatProviderState {
    pub(crate) fn citation_observation() -> Self {
        Self {
            citations_observation_only: true,
            ..Self::default()
        }
    }

    pub(crate) fn terminal_observation() -> Self {
        Self {
            terminal_only: true,
            citations_observation_only: true,
            ..Self::default()
        }
    }

    pub(crate) fn actual_service_tier(&self) -> Option<&str> {
        self.actual_service_tier.as_deref()
    }

    fn finish_usage(value: Option<&Value>) -> Option<CanonicalUsage> {
        let usage_object = value?.as_object()?;
        let has_token_fields = [
            "input_tokens",
            "prompt_tokens",
            "output_tokens",
            "completion_tokens",
            "total_tokens",
        ]
        .iter()
        .any(|key| usage_object.get(*key).and_then(Value::as_u64).is_some());
        if !has_token_fields {
            return None;
        }
        canonical_usage_from_openai_chat_usage(value)
    }

    fn identity(&self, report_context: &Value) -> (String, String) {
        resolve_identity(
            self.response_id.as_deref(),
            self.model.as_deref(),
            report_context,
            "chatcmpl-local-stream",
        )
    }

    fn ensure_started(&mut self, report_context: &Value, out: &mut Vec<CanonicalStreamFrame>) {
        if self.started {
            return;
        }
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::Start,
        });
        self.started = true;
    }

    fn unknown_frame(&self, report_context: &Value, payload: Value) -> CanonicalStreamFrame {
        let (id, model) = self.identity(report_context);
        CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::UnknownEvent(payload),
        }
    }

    pub fn push_line(
        &mut self,
        report_context: &Value,
        line: Vec<u8>,
    ) -> Result<Vec<CanonicalStreamFrame>, AiSurfaceFinalizeError> {
        self.tool_name_declarations
            .get_or_insert_with(|| chat_tool_name_declarations(report_context));
        let Some(value) = decode_json_data_line(&line) else {
            if line
                .trim_ascii()
                .strip_prefix(b"data:")
                .is_some_and(|data| data.trim_ascii() == b"[DONE]")
            {
                self.observed_end = true;
                let mut out = Vec::new();
                self.flush_google_thought(report_context, &mut out);
                self.finish_pending_tool_headers(report_context, &mut out)?;
                self.flush_audio(report_context, &mut out)?;
                self.flush_citations(report_context, &mut out, true)?;
                return Ok(out);
            }
            return Ok(Vec::new());
        };
        let Some(chunk_object) = value.as_object() else {
            return Ok(Vec::new());
        };
        self.response_id = chunk_object
            .get("id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .or_else(|| self.response_id.clone());
        self.model = chunk_object
            .get("model")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .or_else(|| self.model.clone());
        if let Some(service_tier) =
            normalize_openai_service_tier(chunk_object.get("service_tier").and_then(Value::as_str))
        {
            self.actual_service_tier = Some(service_tier);
        }

        let mut out = Vec::new();
        if openai_stream_payload_is_terminal_error(&value) {
            self.observed_end = true;
            out.push(self.unknown_frame(report_context, value));
            return Ok(out);
        }
        let usage_updated =
            merge_chat_stream_usage(&mut self.usage_snapshot, chunk_object.get("usage"));
        let Some(chunk_choices) = chunk_object.get("choices").and_then(Value::as_array) else {
            if let (true, Some(finish_reason), Some(usage)) = (
                usage_updated,
                self.pending_finish_reason.clone(),
                Self::finish_usage(self.usage_snapshot.as_ref()),
            ) {
                self.ensure_started(report_context, &mut out);
                let (id, model) = self.identity(report_context);
                out.push(CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some(finish_reason),
                        usage: Some(usage),
                    },
                });
                self.finished = true;
            } else if chunk_object.contains_key("choices")
                || (!chunk_object.contains_key("usage")
                    && chunk_object
                        .get("object")
                        .and_then(Value::as_str)
                        .is_some_and(|object| object.contains("chat.completion")))
            {
                out.push(self.unknown_frame(report_context, value.clone()));
            }
            self.close_custom_frames(report_context, &mut out)?;
            return Ok(out);
        };
        if chunk_choices.is_empty() {
            if let (true, Some(finish_reason), Some(usage)) = (
                usage_updated,
                self.pending_finish_reason.clone(),
                Self::finish_usage(self.usage_snapshot.as_ref()),
            ) {
                self.ensure_started(report_context, &mut out);
                let (id, model) = self.identity(report_context);
                out.push(CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some(finish_reason),
                        usage: Some(usage),
                    },
                });
                self.finished = true;
            }
            self.close_custom_frames(report_context, &mut out)?;
            return Ok(out);
        }
        for chunk_choice in chunk_choices {
            let Some(choice_object) = chunk_choice.as_object() else {
                out.push(self.unknown_frame(report_context, chunk_choice.clone()));
                continue;
            };
            // The stream IR describes one answer. Select a readable index,
            // rather than joining parallel alternatives into its text/tools.
            // Unindexed role/usage or continuation chunks do not select one.
            if let Some(index) = readable_chat_choice_index(choice_object.get("index")) {
                if let Some(selected) = &self.selected_choice {
                    if selected != &index {
                        continue;
                    }
                } else {
                    self.selected_choice = Some(index);
                }
            }
            let finish_reason_key_present = choice_object.contains_key("finish_reason");
            self.observed_end |= choice_object
                .get("finish_reason")
                .and_then(Value::as_str)
                .is_some_and(|reason| !reason.trim().is_empty());
            let Some(delta) = choice_object.get("delta").and_then(Value::as_object) else {
                if let Some(finish_reason) = normalize_openai_finish_reason(
                    choice_object.get("finish_reason").and_then(Value::as_str),
                ) {
                    self.pending_finish_reason = Some(finish_reason.clone());
                    if let Some(usage) = Self::finish_usage(self.usage_snapshot.as_ref()) {
                        self.ensure_started(report_context, &mut out);
                        let (id, model) = self.identity(report_context);
                        out.push(CanonicalStreamFrame {
                            id,
                            model,
                            event: CanonicalStreamEvent::Finish {
                                finish_reason: Some(finish_reason),
                                usage: Some(usage),
                            },
                        });
                        self.finished = true;
                    }
                } else if !finish_reason_key_present {
                    out.push(
                        self.unknown_frame(report_context, Value::Object(choice_object.clone())),
                    );
                }
                continue;
            };

            let mut recognized_delta = false;
            if let Some(annotations) = delta.get("annotations") {
                recognized_delta = true;
                if !annotations.is_null() && !self.citations_observation_only {
                    for annotation in annotations.as_array().ok_or_else(|| {
                        AiSurfaceFinalizeError::new("Chat annotations must be an array")
                    })? {
                        self.citations.observe("chat", annotation, true);
                    }
                }
            }
            if let Some(audio) = delta.get("audio") {
                recognized_delta = true;
                if !audio.is_null() {
                    self.ensure_started(report_context, &mut out);
                    if !self.terminal_only {
                        self.audio.observe(
                            audio,
                            MAX_CHAT_AUDIO_BYTES.saturating_sub(self.audio.retained_bytes()),
                        )?;
                    }
                }
            }
            if delta.get("role").and_then(Value::as_str) == Some("assistant") {
                recognized_delta = true;
                self.ensure_started(report_context, &mut out);
            } else if delta.contains_key("role") {
                recognized_delta = true;
            }

            let google_content = self.google_thought.normalize_content(delta);
            let blocks =
                openai_content_to_blocks(google_content.as_ref().or_else(|| delta.get("content")));
            let typed_thinking = self.google_thought.has_pending_thought() || blocks.as_ref().is_some_and(|blocks| blocks.iter().any(|block| {
                matches!(block, CanonicalContentBlock::Thinking { text, .. } if !text.trim().is_empty())
            }));
            if let Some(blocks) = blocks.filter(|_| delta.contains_key("content")) {
                recognized_delta = true;
                for (index, block) in blocks.into_iter().enumerate() {
                    let event = match block {
                        CanonicalContentBlock::Text { text, .. } if !text.is_empty() => {
                            CanonicalStreamEvent::TextDelta(text)
                        }
                        CanonicalContentBlock::Thinking { text, .. } if !text.trim().is_empty() => {
                            CanonicalStreamEvent::ReasoningDelta(text)
                        }
                        CanonicalContentBlock::Text { .. }
                        | CanonicalContentBlock::Thinking { .. } => continue,
                        CanonicalContentBlock::Unknown { payload, .. } => {
                            CanonicalStreamEvent::UnknownEvent(payload)
                        }
                        _ => CanonicalStreamEvent::UnknownEvent(
                            google_content
                                .as_ref()
                                .or_else(|| delta.get("content"))
                                .and_then(Value::as_array)
                                .and_then(|parts| parts.get(index))
                                .cloned()
                                .unwrap_or_else(|| delta["content"].clone()),
                        ),
                    };
                    self.ensure_started(report_context, &mut out);
                    if !self.terminal_only {
                        let (id, model) = self.identity(report_context);
                        out.push(CanonicalStreamFrame { id, model, event });
                    }
                }
            } else if delta.contains_key("content") {
                recognized_delta = true;
                self.flush_google_thought(report_context, &mut out);
                if !self.terminal_only {
                    out.push(self.unknown_frame(report_context, delta["content"].clone()));
                }
            }
            if !typed_thinking
                && (delta.contains_key("reasoning_content")
                    || delta.contains_key("reasoning_details")
                    || delta.contains_key("reasoning")
                    || delta.contains_key("reasoning_text"))
            {
                recognized_delta = true;
                for (reasoning_index, text) in openai_chat_reasoning_texts(delta) {
                    self.ensure_started(report_context, &mut out);
                    if !self.terminal_only {
                        let (id, model) = self.identity(report_context);
                        // A change of reasoning block index closes the part that
                        // is open, so downstream summaries keep the provider's
                        // own segmentation instead of collapsing into one
                        // paragraph.
                        if let Some(reasoning_index) = reasoning_index {
                            if self
                                .last_reasoning_index
                                .is_some_and(|last| last != reasoning_index)
                            {
                                out.push(CanonicalStreamFrame {
                                    id: id.clone(),
                                    model: model.clone(),
                                    event: CanonicalStreamEvent::ReasoningSummaryDone,
                                });
                            }
                            self.last_reasoning_index = Some(reasoning_index);
                        }
                        out.push(CanonicalStreamFrame {
                            id,
                            model,
                            event: CanonicalStreamEvent::ReasoningDelta(text),
                        });
                    }
                }
            }

            if let Some(refusal) = delta.get("refusal") {
                recognized_delta = true;
                if let Some(text) = refusal.as_str().filter(|text| !text.is_empty()) {
                    self.flush_google_thought(report_context, &mut out);
                    self.ensure_started(report_context, &mut out);
                    if !self.terminal_only {
                        let (id, model) = self.identity(report_context);
                        out.push(CanonicalStreamFrame {
                            id,
                            model,
                            event: CanonicalStreamEvent::RefusalDelta(text.to_owned()),
                        });
                    }
                } else if !refusal.is_null() && !refusal.is_string() && !self.terminal_only {
                    out.push(self.unknown_frame(report_context, json!({"refusal":refusal})));
                }
            }

            if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                if !tool_calls.is_empty() {
                    self.modern_tool_calls_seen = true;
                    self.legacy_function_call = OpenAIChatLegacyFunctionCall::default();
                    self.flush_google_thought(report_context, &mut out);
                }
                recognized_delta = true;
                self.ensure_started(report_context, &mut out);
                if !self.terminal_only {
                    let (id, model) = self.identity(report_context);
                    self.tool_header_continuation.begin_batch(tool_calls.len());
                    for tool_call in tool_calls {
                        let Some(tool_call_object) = tool_call.as_object() else {
                            continue;
                        };
                        let explicit_wire_index = tool_call_object
                            .get("index")
                            .and_then(Value::as_u64)
                            .and_then(|value| usize::try_from(value).ok());
                        let wire_index = explicit_wire_index.unwrap_or(0);
                        let call_id = tool_call_object
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|id| !id.is_empty());
                        let function = tool_call_object.get("function").and_then(Value::as_object);
                        let custom = tool_call_object.get("custom").and_then(Value::as_object);
                        if let Some(previous_index) = self.tool_header_continuation.reassign_from(
                            tool_call_object,
                            self.tool_calls.contains_key(&wire_index),
                        ) {
                            let state = self
                                .tool_calls
                                .remove(&previous_index)
                                .expect("matched tool state");
                            self.tool_calls.insert(wire_index, state);
                        }
                        let new_call = self.tool_calls.get(&wire_index).is_none_or(|state| {
                            matches!((state.id.as_deref(), call_id), (Some(previous), Some(next)) if previous != next)
                        });
                        if new_call {
                            if !self.tool_calls.contains_key(&wire_index)
                                && self.tool_calls.len() >= 1024
                            {
                                return Err(AiSurfaceFinalizeError::new(
                                    "too many pending tool calls",
                                ));
                            }
                            if let Some(mut previous) = self.tool_calls.remove(&wire_index) {
                                self.tool_name_bytes = self
                                    .tool_name_bytes
                                    .saturating_sub(previous.name_state.retained_bytes());
                                self.pending_tool_argument_bytes = self
                                    .pending_tool_argument_bytes
                                    .saturating_sub(previous.pending_arguments.len());
                                previous.finish_pending_header(
                                    self.tool_name_declarations
                                        .as_ref()
                                        .expect("initialized catalogue"),
                                    &id,
                                    &model,
                                    &mut out,
                                )?;
                                if previous.custom_open {
                                    out.push(CanonicalStreamFrame {
                                        id: id.clone(),
                                        model: model.clone(),
                                        event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                                            index: previous.canonical_index,
                                            arguments: "\"}".into(),
                                        },
                                    });
                                }
                            }
                            self.tool_calls.insert(
                                wire_index,
                                OpenAIChatProviderToolState {
                                    canonical_index: self.next_tool_index,
                                    ..OpenAIChatProviderToolState::default()
                                },
                            );
                            self.next_tool_index += 1;
                        }
                        let state = self
                            .tool_calls
                            .get_mut(&wire_index)
                            .expect("tool state initialized");
                        let index = state.canonical_index;
                        if let Some(signature) =
                            crate::provider_compat::gemini_signature::tool_signature(tool_call)
                        {
                            out.push(CanonicalStreamFrame {
                                id: id.clone(),
                                model: model.clone(),
                                event: CanonicalStreamEvent::ToolCallSignature {
                                    index,
                                    signature: signature.into(),
                                },
                            });
                        }
                        if let Some(call_id) = call_id {
                            state.id = Some(call_id.to_string());
                        }
                        let mut arguments = None;
                        let mut custom_arguments = String::new();
                        let previous_name_bytes = state.name_state.retained_bytes();
                        if let Some(function) = function {
                            if let Some(name) = function.get("name").and_then(Value::as_str) {
                                state.name_state.observe(
                                    name,
                                    self.tool_name_declarations
                                        .as_ref()
                                        .expect("initialized catalogue"),
                                )?;
                            }
                            arguments = function
                                .get("arguments")
                                .and_then(Value::as_str)
                                .filter(|arguments| !arguments.is_empty());
                        }
                        if let Some(custom) = custom {
                            if let Some(name) = custom.get("name").and_then(Value::as_str) {
                                state.name_state.observe(
                                    name,
                                    self.tool_name_declarations
                                        .as_ref()
                                        .expect("initialized catalogue"),
                                )?;
                            }
                            if !state.custom_open {
                                custom_arguments.push_str("{\"input\":\"");
                                state.custom_open = true;
                            }
                            if let Some(input) = custom.get("input").and_then(Value::as_str) {
                                state.custom_input_bytes =
                                    state.custom_input_bytes.saturating_add(input.len());
                                if state.custom_input_bytes > 16 * 1024 * 1024 {
                                    return Err(AiSurfaceFinalizeError::new(
                                        "custom tool input exceeds compatibility buffer limit",
                                    ));
                                }
                                let quoted =
                                    serde_json::to_string(input).expect("string serialization");
                                custom_arguments.push_str(&quoted[1..quoted.len() - 1]);
                            }
                            arguments = Some(custom_arguments.as_str());
                        }
                        state.name = state.name_state.resolved_name().map(str::to_owned);
                        self.tool_name_bytes = self
                            .tool_name_bytes
                            .saturating_sub(previous_name_bytes)
                            .saturating_add(state.name_state.retained_bytes());
                        if self.tool_name_bytes > MAX_CHAT_PENDING_NAME_BYTES {
                            return Err(AiSurfaceFinalizeError::new(
                                "pending tool names exceed compatibility buffer limit",
                            ));
                        }
                        self.tool_header_continuation.observe(
                            wire_index,
                            new_call,
                            state.id.as_deref(),
                            state.name.as_deref(),
                            arguments,
                        );
                        if !state.started_emitted {
                            if let Some(arguments) = arguments {
                                self.pending_tool_argument_bytes = self
                                    .pending_tool_argument_bytes
                                    .saturating_add(arguments.len());
                                if state
                                    .pending_arguments
                                    .len()
                                    .saturating_add(arguments.len())
                                    > 16 * 1024 * 1024
                                    || self.pending_tool_argument_bytes
                                        > MAX_CHAT_PENDING_ARGUMENT_BYTES
                                {
                                    return Err(AiSurfaceFinalizeError::new(
                                        "pending tool arguments exceed compatibility buffer limit",
                                    ));
                                }
                                state.pending_arguments.push_str(arguments);
                            }
                            if let (Some(call_id), Some(name)) =
                                (state.id.clone(), state.name.clone())
                            {
                                out.push(CanonicalStreamFrame {
                                    id: id.clone(),
                                    model: model.clone(),
                                    event: CanonicalStreamEvent::ToolCallStart {
                                        index,
                                        call_id,
                                        name,
                                    },
                                });
                                state.started_emitted = true;
                                if !state.pending_arguments.is_empty() {
                                    self.pending_tool_argument_bytes = self
                                        .pending_tool_argument_bytes
                                        .saturating_sub(state.pending_arguments.len());
                                    out.push(CanonicalStreamFrame {
                                        id: id.clone(),
                                        model: model.clone(),
                                        event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                                            index,
                                            arguments: std::mem::take(&mut state.pending_arguments),
                                        },
                                    });
                                }
                            }
                        } else if let Some(arguments) = arguments {
                            out.push(CanonicalStreamFrame {
                                id: id.clone(),
                                model: model.clone(),
                                event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                                    index,
                                    arguments: arguments.to_string(),
                                },
                            });
                        }
                    }
                }
            } else if delta.contains_key("tool_calls") {
                recognized_delta = true;
            }

            if let Some(legacy) = delta.get("function_call") {
                recognized_delta = true;
                if !self.modern_tool_calls_seen && !self.terminal_only {
                    self.legacy_function_call.observe(
                        legacy,
                        self.tool_name_declarations
                            .as_ref()
                            .expect("initialized catalogue"),
                    )?;
                    if self
                        .legacy_function_call
                        .retained_bytes()
                        .saturating_add(self.pending_tool_argument_bytes)
                        > MAX_CHAT_PENDING_ARGUMENT_BYTES
                    {
                        return Err(AiSurfaceFinalizeError::new(
                            "pending Chat tool arguments exceed compatibility buffer limit",
                        ));
                    }
                    if self.legacy_function_call.active {
                        self.ensure_started(report_context, &mut out);
                    }
                }
            }

            if let Some(finish_reason) = normalize_openai_finish_reason(
                choice_object.get("finish_reason").and_then(Value::as_str),
            ) {
                recognized_delta = true;
                self.tool_header_continuation.disable();
                self.finish_pending_tool_headers(report_context, &mut out)?;
                self.pending_finish_reason = Some(finish_reason.clone());
                if usage_updated {
                    if let Some(usage) = Self::finish_usage(self.usage_snapshot.as_ref()) {
                        self.ensure_started(report_context, &mut out);
                        let (id, model) = self.identity(report_context);
                        out.push(CanonicalStreamFrame {
                            id,
                            model,
                            event: CanonicalStreamEvent::Finish {
                                finish_reason: Some(finish_reason),
                                usage: Some(usage),
                            },
                        });
                        self.finished = true;
                    }
                }
            }
            if !recognized_delta && !finish_reason_key_present {
                out.push(self.unknown_frame(report_context, Value::Object(choice_object.clone())));
            }
        }

        if usage_updated && !self.finished {
            if let (Some(finish_reason), Some(usage)) = (
                self.pending_finish_reason.clone(),
                Self::finish_usage(self.usage_snapshot.as_ref()),
            ) {
                self.ensure_started(report_context, &mut out);
                let (id, model) = self.identity(report_context);
                out.push(CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some(finish_reason),
                        usage: Some(usage),
                    },
                });
                self.finished = true;
            }
        }

        if self.observed_end {
            self.flush_google_thought(report_context, &mut out);
        }
        self.close_custom_frames(report_context, &mut out)?;
        Ok(out)
    }

    fn flush_google_thought(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
    ) {
        let pending = self.google_thought.finish();
        if self.terminal_only || pending.is_empty() {
            return;
        }
        self.ensure_started(report_context, out);
        let (id, model) = self.identity(report_context);
        let frames = pending
            .into_iter()
            .filter_map(|part| {
                let (thinking, text) = if let Some(text) = part["thinking"].as_str() {
                    (true, text)
                } else {
                    (false, part["text"].as_str()?)
                };
                (!text.is_empty()).then(|| CanonicalStreamFrame {
                    id: id.clone(),
                    model: model.clone(),
                    event: if thinking {
                        CanonicalStreamEvent::ReasoningDelta(text.to_owned())
                    } else {
                        CanonicalStreamEvent::TextDelta(text.to_owned())
                    },
                })
            })
            .collect::<Vec<_>>();
        let position = out
            .iter()
            .position(|frame| matches!(frame.event, CanonicalStreamEvent::Finish { .. }))
            .unwrap_or(out.len());
        out.splice(position..position, frames);
    }

    fn finish_pending_tool_headers(
        &mut self,
        report_context: &Value,
        frames: &mut Vec<CanonicalStreamFrame>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        let (id, model) = self.identity(report_context);
        let declarations = self
            .tool_name_declarations
            .get_or_insert_with(|| chat_tool_name_declarations(report_context));
        for state in self.tool_calls.values_mut() {
            state.finish_pending_header(declarations, &id, &model, frames)?;
        }
        if !self.modern_tool_calls_seen && !self.terminal_only {
            if let Some(call) =
                std::mem::take(&mut self.legacy_function_call).into_value(declarations)?
            {
                let name = call["name"].as_str().expect("validated legacy name");
                let index = self.next_tool_index;
                self.next_tool_index += 1;
                frames.push(CanonicalStreamFrame {
                    id: id.clone(),
                    model: model.clone(),
                    event: CanonicalStreamEvent::ToolCallStart {
                        index,
                        call_id: name.to_owned(),
                        name: name.to_owned(),
                    },
                });
                if let Some(arguments) = call["arguments"]
                    .as_str()
                    .filter(|arguments| !arguments.is_empty())
                {
                    frames.push(CanonicalStreamFrame {
                        id: id.clone(),
                        model: model.clone(),
                        event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                            index,
                            arguments: arguments.to_owned(),
                        },
                    });
                }
            }
        }
        self.tool_name_bytes = self
            .tool_calls
            .values()
            .map(|state| state.name_state.retained_bytes())
            .sum();
        self.pending_tool_argument_bytes = self
            .tool_calls
            .values()
            .map(|state| state.pending_arguments.len())
            .sum();
        Ok(())
    }

    fn close_custom_frames(
        &mut self,
        report_context: &Value,
        frames: &mut Vec<CanonicalStreamFrame>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        self.flush_citations(report_context, frames, self.observed_end)?;
        // Audio metadata may follow a choice's finish_reason. Delay the client
        // terminal until DONE/EOF so its expiry and final usage remain attached.
        if self.audio.is_present() {
            frames.retain(|frame| !matches!(frame.event, CanonicalStreamEvent::Finish { .. }));
            self.finished = false;
        }
        let Some(position) = frames
            .iter()
            .position(|frame| matches!(frame.event, CanonicalStreamEvent::Finish { .. }))
        else {
            return Ok(());
        };
        let (id, model) = self.identity(report_context);
        let mut closes = Vec::new();
        self.finish_pending_tool_headers(report_context, &mut closes)?;
        for state in self
            .tool_calls
            .values_mut()
            .filter(|state| state.custom_open)
        {
            if !self.observed_end {
                return Err(AiSurfaceFinalizeError::new(
                    "custom tool stream ended before its completion marker",
                ));
            }
            if !state.started_emitted {
                return Err(AiSurfaceFinalizeError::new(
                    "custom tool stream ended before its name or call id",
                ));
            }
            closes.push(CanonicalStreamFrame {
                id: id.clone(),
                model: model.clone(),
                event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                    index: state.canonical_index,
                    arguments: "\"}".into(),
                },
            });
            state.custom_open = false;
        }
        frames.splice(position..position, closes);
        Ok(())
    }

    fn finish_frames(&mut self, report_context: &Value) -> Vec<CanonicalStreamFrame> {
        let mut out = Vec::new();
        self.flush_google_thought(report_context, &mut out);
        if !self.started || self.finished {
            return out;
        }
        self.finished = true;
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::Finish {
                finish_reason: self.pending_finish_reason.take(),
                usage: Self::finish_usage(self.usage_snapshot.as_ref()),
            },
        });
        out
    }

    fn flush_audio(
        &mut self,
        report_context: &Value,
        frames: &mut Vec<CanonicalStreamFrame>,
    ) -> Result<(), AiSurfaceFinalizeError> {
        if let Some(audio) = std::mem::take(&mut self.audio).into_value() {
            let (id, model) = self.identity(report_context);
            frames.push(CanonicalStreamFrame {
                id,
                model,
                event: CanonicalStreamEvent::AudioOutput {
                    audio,
                    format: output_audio_format(report_context).map(str::to_owned),
                },
            });
        }
        Ok(())
    }

    /// Observation only needs the terminal metadata. A partial tool identity
    /// must not turn EOF observation into a content conversion failure.
    pub(crate) fn finish_observation(
        &mut self,
        report_context: &Value,
    ) -> Vec<CanonicalStreamFrame> {
        self.finish_frames(report_context)
    }

    pub fn finish(
        &mut self,
        report_context: &Value,
    ) -> Result<Vec<CanonicalStreamFrame>, AiSurfaceFinalizeError> {
        let mut frames = Vec::new();
        self.flush_audio(report_context, &mut frames)?;
        frames.extend(self.finish_frames(report_context));
        self.close_custom_frames(report_context, &mut frames)?;
        if !self.citations_observation_only {
            self.citations.take_ready(true)?;
        }
        Ok(frames)
    }

    fn flush_citations(
        &mut self,
        report_context: &Value,
        frames: &mut Vec<CanonicalStreamFrame>,
        finished: bool,
    ) -> Result<(), AiSurfaceFinalizeError> {
        if self.citations_observation_only {
            return Ok(());
        }
        for frame in frames.iter() {
            if let CanonicalStreamEvent::TextDelta(text) = &frame.event {
                self.citations.text("chat", text);
            }
        }
        let citations = self.citations.take_ready(finished)?;
        if !citations.is_empty() {
            let (id, model) = self.identity(report_context);
            let position = frames
                .iter()
                .position(|frame| matches!(frame.event, CanonicalStreamEvent::Finish { .. }))
                .unwrap_or(frames.len());
            frames.insert(
                position,
                CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::Citations(citations),
                },
            );
        }
        Ok(())
    }
}

impl OpenAIResponsesProviderState {
    pub(crate) fn citation_observation() -> Self {
        Self {
            citations_observation_only: true,
            ..Self::default()
        }
    }
    pub(crate) fn observed_end(&self) -> bool {
        self.finished
    }

    pub(crate) fn terminal_observation() -> Self {
        Self {
            terminal_only: true,
            citations_observation_only: true,
            ..Self::default()
        }
    }

    pub(crate) fn actual_service_tier(&self) -> Option<&str> {
        self.actual_service_tier.as_deref()
    }

    fn identity(&self, report_context: &Value) -> (String, String) {
        resolve_identity(
            self.response_id.as_deref(),
            self.model.as_deref(),
            report_context,
            "resp-local-stream",
        )
    }

    fn ensure_started(&mut self, report_context: &Value, out: &mut Vec<CanonicalStreamFrame>) {
        if self.started {
            return;
        }
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::Start,
        });
        self.started = true;
    }

    fn unknown_frame(&self, report_context: &Value, payload: Value) -> CanonicalStreamFrame {
        let (id, model) = self.identity(report_context);
        CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::UnknownEvent(payload),
        }
    }

    fn tool_index_for_key(&mut self, key: Option<String>, output_index: Option<usize>) -> usize {
        if let Some(output_index) = output_index {
            if let Some(key) = key.as_ref() {
                self.tool_index_by_key
                    .entry(key.clone())
                    .or_insert(output_index);
            }
            self.last_tool_index = Some(output_index);
            return output_index;
        }
        if let Some(key) = key.as_ref() {
            if let Some(index) = self.tool_index_by_key.get(key).copied() {
                self.last_tool_index = Some(index);
                return index;
            }
        }
        let index = self.last_tool_index.unwrap_or(self.tool_calls.len());
        if let Some(key) = key {
            self.tool_index_by_key.insert(key, index);
        }
        self.last_tool_index = Some(index);
        index
    }

    fn text_part_key_from_event(value: &Value) -> String {
        let item_key = value
            .get("output_index")
            .and_then(Value::as_u64)
            .map(|value| format!("output:{value}"))
            .or_else(|| {
                value
                    .get("item_id")
                    .or_else(|| value.get("id"))
                    .and_then(Value::as_str)
                    .map(|value| format!("item:{value}"))
            })
            .unwrap_or_else(|| "output:default".to_string());
        let content_index = value
            .get("content_index")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        format!("{item_key}:content:{content_index}")
    }

    fn text_part_key_from_message_item(
        output_index: Option<usize>,
        item: &Map<String, Value>,
        content_index: usize,
    ) -> String {
        let item_key = output_index
            .map(|value| format!("output:{value}"))
            .or_else(|| {
                item.get("id")
                    .and_then(Value::as_str)
                    .map(|value| format!("item:{value}"))
            })
            .unwrap_or_else(|| "output:default".to_string());
        format!("{item_key}:content:{content_index}")
    }

    fn emit_text_delta(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        key: String,
        text: &str,
    ) {
        if text.is_empty() {
            return;
        }
        if self.terminal_only {
            self.ensure_started(report_context, out);
            return;
        }
        if !self.citations_observation_only {
            self.citations.text(&key, text);
        }
        self.text_parts.entry(key).or_default().push_str(text);
        self.ensure_started(report_context, out);
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::TextDelta(text.to_string()),
        });
    }

    fn emit_missing_text(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        key: String,
        text: &str,
    ) {
        if self.terminal_only {
            if !text.is_empty() {
                self.ensure_started(report_context, out);
            }
            return;
        }
        let missing = {
            let current = self.text_parts.entry(key.clone()).or_default();
            let missing = if text.starts_with(current.as_str()) {
                text[current.len()..].to_string()
            } else if current.as_str() == text || current.starts_with(text) {
                String::new()
            } else {
                if !self.citations_observation_only {
                    self.citations.invalidate_part(&key);
                }
                text.to_string()
            };
            if !missing.is_empty() {
                current.push_str(&missing);
            }
            missing
        };
        if missing.is_empty() {
            return;
        }
        if !self.citations_observation_only {
            self.citations.text(&key, &missing);
        }
        self.ensure_started(report_context, out);
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::TextDelta(missing),
        });
    }

    fn emit_refusal_text(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        key: String,
        text: &str,
        authoritative: bool,
    ) {
        if text.is_empty() {
            return;
        }
        self.ensure_started(report_context, out);
        if self.terminal_only {
            return;
        }
        let current = self.refusal_parts.entry(key).or_default();
        let missing = if !authoritative {
            text.to_owned()
        } else if let Some(rest) = text.strip_prefix(current.as_str()) {
            rest.to_owned()
        } else if current.starts_with(text) {
            String::new()
        } else {
            text.to_owned()
        };
        if missing.is_empty() {
            return;
        }
        current.push_str(&missing);
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::RefusalDelta(missing),
        });
    }

    fn emit_refusal_part(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        key: String,
        part: &Map<String, Value>,
    ) {
        let block = CanonicalContentBlock::Unknown {
            raw_type: "refusal".into(),
            payload: Value::Object(part.clone()),
            extensions: Default::default(),
        };
        if let Some(text) = crate::protocol::canonical::canonical_refusal_text(&block) {
            self.emit_refusal_text(report_context, out, key, text, true);
        } else if !(part
            .keys()
            .all(|key| matches!(key.as_str(), "type" | "refusal"))
            && part
                .get("refusal")
                .and_then(Value::as_str)
                .is_some_and(|text| text.trim().is_empty()))
        {
            out.push(self.unknown_frame(report_context, Value::Object(part.clone())));
        }
    }

    fn emit_missing_reasoning(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        reasoning: &str,
    ) {
        if self.terminal_only {
            if !reasoning.is_empty() {
                self.ensure_started(report_context, out);
            }
            return;
        }
        let missing = if reasoning.starts_with(&self.reasoning) {
            reasoning[self.reasoning.len()..].to_string()
        } else if self.reasoning == reasoning {
            String::new()
        } else {
            reasoning.to_string()
        };
        if missing.is_empty() {
            return;
        }
        self.ensure_started(report_context, out);
        self.reasoning.push_str(&missing);
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::ReasoningDelta(missing),
        });
    }

    fn emit_missing_reasoning_part_text(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        summary_index: usize,
        text: &str,
    ) {
        if text.is_empty() {
            return;
        }
        if self.terminal_only {
            self.ensure_started(report_context, out);
            return;
        }
        let missing = {
            let current = self.reasoning_parts.entry(summary_index).or_default();
            let missing = if text.starts_with(current.as_str()) {
                text[current.len()..].to_string()
            } else if current.as_str() == text {
                String::new()
            } else if current.is_empty() {
                text.to_string()
            } else {
                String::new()
            };
            if !missing.is_empty() {
                current.push_str(&missing);
            }
            missing
        };
        if missing.is_empty() {
            return;
        }
        self.ensure_started(report_context, out);
        self.reasoning.push_str(&missing);
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::ReasoningDelta(missing),
        });
    }

    fn emit_ready_tool_call(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        index: usize,
    ) {
        if self.terminal_only {
            return;
        }
        let (id, model) = self.identity(report_context);
        let Some(state) = self.tool_calls.get_mut(&index) else {
            return;
        };
        if state.name.is_empty() {
            return;
        }
        if !state.started_emitted {
            out.push(CanonicalStreamFrame {
                id: id.clone(),
                model: model.clone(),
                event: CanonicalStreamEvent::ToolCallStart {
                    index,
                    call_id: if state.call_id.is_empty() {
                        build_generated_tool_call_id(index)
                    } else {
                        state.call_id.clone()
                    },
                    name: state.name.clone(),
                },
            });
            state.started_emitted = true;
        }
        if state.emitted_arguments_len > state.arguments.len() {
            state.emitted_arguments_len = 0;
        }
        let pending = state
            .arguments
            .get(state.emitted_arguments_len..)
            .unwrap_or_default()
            .to_string();
        if pending.is_empty() {
            return;
        }
        state.emitted_arguments_len = state.arguments.len();
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                index,
                arguments: pending,
            },
        });
    }

    fn emit_ready_function_call(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        index: usize,
    ) {
        if self
            .tool_calls
            .get(&index)
            .is_none_or(|state| state.call_id.trim().is_empty())
        {
            return;
        }
        self.emit_ready_tool_call(report_context, out, index);
    }

    fn merge_tool_call_arguments(state: &mut OpenAIResponsesProviderToolState, arguments: &str) {
        if arguments.is_empty() {
            return;
        }
        if arguments.starts_with(&state.arguments) {
            state
                .arguments
                .push_str(&arguments[state.arguments.len()..]);
        } else if state.arguments != arguments && state.emitted_arguments_len == 0 {
            state.arguments = arguments.to_string();
        }
    }

    fn resolve_function_call_chat_name(
        report_context: &Value,
        namespace: Option<&Value>,
        incoming_name: Option<&str>,
        existing_chat_name: Option<&str>,
    ) -> Result<Option<String>, ()> {
        let incoming_name = incoming_name.map(str::trim).filter(|name| !name.is_empty());
        let existing_chat_name = existing_chat_name
            .map(str::trim)
            .filter(|name| !name.is_empty());
        let aliases = NamespaceToolAliases::from_report_context(report_context);

        match namespace {
            Some(Value::String(namespace)) if !namespace.trim().is_empty() => {
                if let Some(child_name) = incoming_name {
                    return aliases
                        .chat_name(namespace.trim(), child_name)
                        .map(|chat_name| Some(chat_name.to_string()))
                        .ok_or(());
                }
                existing_chat_name
                    .filter(|chat_name| {
                        aliases
                            .responses_name(chat_name)
                            .is_some_and(|(existing_namespace, _)| {
                                existing_namespace == namespace.trim()
                            })
                    })
                    .map(|chat_name| Some(chat_name.to_string()))
                    .ok_or(())
            }
            Some(_) => Err(()),
            None => {
                if let (Some(child_name), Some(chat_name)) = (incoming_name, existing_chat_name) {
                    if aliases
                        .responses_name(chat_name)
                        .is_some_and(|(_, existing_child_name)| existing_child_name == child_name)
                    {
                        return Ok(Some(chat_name.to_string()));
                    }
                }
                Ok(incoming_name.or(existing_chat_name).map(ToOwned::to_owned))
            }
        }
    }

    fn emit_tool_call_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
    ) {
        if item.get("type").and_then(Value::as_str) != Some("function_call") {
            return;
        }
        // Chat-backed Responses implementations may attach transport-only metadata to
        // function-call items. It does not change the executable tool call, and the
        // sync Responses aggregator retains the original item verbatim. Treat these
        // sidecars as recognized while continuing to fail closed for semantic fields
        // (for example `caller`) that the canonical tool-call events cannot represent.
        // Permissive cross-format streams must still emit the executable call when
        // the target cannot carry these sidecars. Strict conversion keeps rejecting
        // that metadata loss for non-OpenAI targets.
        const EXECUTION_FIELDS: &[&str] = &[
            "type",
            "id",
            "call_id",
            "status",
            "namespace",
            "name",
            "arguments",
        ];
        let has_chat_metadata_passthrough =
            item.contains_key("internal_chat_message_metadata_passthrough");
        let chat_metadata_target_supported = report_context
            .get("client_api_format")
            .and_then(Value::as_str)
            .map(aether_ai_formats::normalize_api_format_alias)
            .is_none_or(|client_api_format| {
                matches!(
                    client_api_format.as_str(),
                    "openai:chat" | "openai:responses" | "openai:responses:compact"
                )
            });
        let allow_chat_metadata = chat_metadata_target_supported
            || !strict_format_conversion(report_context).unwrap_or(false);
        if item.keys().any(|field| {
            !EXECUTION_FIELDS.contains(&field.as_str())
                && !(allow_chat_metadata
                    && (field == "internal_chat_message_metadata_passthrough"
                        || (field == "metadata" && has_chat_metadata_passthrough)))
        }) {
            out.push(self.unknown_frame(report_context, Value::Object(item.clone())));
            return;
        }
        self.ensure_started(report_context, out);
        let call_id_key = item
            .get("call_id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(ToOwned::to_owned);
        let item_id_key = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(ToOwned::to_owned);
        let key = call_id_key.clone().or_else(|| item_id_key.clone());
        let index = self.tool_index_for_key(key, output_index);
        if let Some(call_id_key) = call_id_key {
            self.tool_index_by_key.entry(call_id_key).or_insert(index);
        }
        if let Some(item_id_key) = item_id_key {
            self.tool_index_by_key.entry(item_id_key).or_insert(index);
        }
        let existing_chat_name = self.tool_calls.get(&index).map(|state| state.name.as_str());
        let incoming_chat_name = match Self::resolve_function_call_chat_name(
            report_context,
            item.get("namespace"),
            item.get("name").and_then(Value::as_str),
            existing_chat_name,
        ) {
            Ok(name) => name,
            Err(()) => {
                out.push(self.unknown_frame(report_context, Value::Object(item.clone())));
                return;
            }
        };
        self.emit_pending_tool_signature(report_context, out, index);
        let state = self.tool_calls.entry(index).or_default();
        state.call_id = item
            .get("call_id")
            .and_then(Value::as_str)
            .unwrap_or(state.call_id.as_str())
            .to_string();
        if let Some(name) = incoming_chat_name {
            state.name = name;
        }
        if !self.terminal_only {
            let completed_arguments = item
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or_default();
            Self::merge_tool_call_arguments(state, completed_arguments);
        }
        self.emit_ready_function_call(report_context, out, index);
    }

    fn emit_custom_tool_call_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
        final_item: bool,
    ) {
        if item.get("type").and_then(Value::as_str) != Some("custom_tool_call") {
            return;
        }
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("custom_tool")
            .to_string();
        self.ensure_started(report_context, out);
        let call_id_key = item
            .get("call_id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(ToOwned::to_owned);
        let item_id_key = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(ToOwned::to_owned);
        let key = call_id_key.clone().or_else(|| item_id_key.clone());
        let index = self.tool_index_for_key(key, output_index);
        if let Some(call_id_key) = call_id_key {
            self.tool_index_by_key.entry(call_id_key).or_insert(index);
        }
        if let Some(item_id_key) = item_id_key {
            self.tool_index_by_key.entry(item_id_key).or_insert(index);
        }
        let state = self.tool_calls.entry(index).or_default();
        if let Some(id) = item
            .get("call_id")
            .or_else(|| item.get("id"))
            .and_then(Value::as_str)
        {
            state.call_id = id.to_owned();
        }
        state.name = name;
        if !self.terminal_only
            && !Self::append_custom_input(
                state,
                item.get("input")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                true,
                final_item,
            )
        {
            out.push(self.unknown_frame(report_context, Value::Object(item.clone())));
            return;
        }
        self.emit_ready_tool_call(report_context, out, index);
    }

    fn append_custom_input(
        state: &mut OpenAIResponsesProviderToolState,
        input: &str,
        snapshot: bool,
        done: bool,
    ) -> bool {
        if state.custom_finished {
            return !snapshot || input == state.custom_input;
        }
        let piece = if snapshot {
            let Some(piece) = input.strip_prefix(state.custom_input.as_str()) else {
                return false;
            };
            piece
        } else {
            input
        };
        if state.custom_input.len().saturating_add(piece.len()) > 16 * 1024 * 1024 {
            return false;
        }
        if !state.custom_started {
            state.arguments.push_str("{\"input\":\"");
            state.custom_started = true;
        }
        let quoted = serde_json::to_string(piece).expect("string serialization");
        state.arguments.push_str(&quoted[1..quoted.len() - 1]);
        state.custom_input.push_str(piece);
        if done {
            state.arguments.push_str("\"}");
            state.custom_finished = true;
        }
        true
    }

    fn emit_shell_tool_call_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
    ) {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or_default();
        let name = match item_type {
            "local_shell_call" => "local_shell",
            "shell_call" => "shell",
            _ => return,
        };
        let arguments = if self.terminal_only {
            String::new()
        } else {
            tool_arguments_from_named_fields(
                item,
                &[
                    "action",
                    "environment",
                    "status",
                    "created_by",
                    "max_output_length",
                ],
            )
        };
        self.emit_generic_tool_call_item(
            report_context,
            out,
            item,
            output_index,
            name.to_string(),
            arguments,
        );
    }

    fn emit_apply_patch_tool_call_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
    ) {
        if item.get("type").and_then(Value::as_str) != Some("apply_patch_call") {
            return;
        }
        let arguments = if self.terminal_only {
            String::new()
        } else {
            tool_arguments_from_named_fields(item, &["operation", "status"])
        };
        self.emit_generic_tool_call_item(
            report_context,
            out,
            item,
            output_index,
            "apply_patch".to_string(),
            arguments,
        );
    }

    fn emit_computer_tool_call_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
    ) {
        if item.get("type").and_then(Value::as_str) != Some("computer_call") {
            return;
        }
        let arguments = if self.terminal_only {
            String::new()
        } else {
            tool_arguments_from_named_fields(
                item,
                &["action", "actions", "pending_safety_checks", "status"],
            )
        };
        self.emit_generic_tool_call_item(
            report_context,
            out,
            item,
            output_index,
            "computer".to_string(),
            arguments,
        );
    }

    fn emit_generic_tool_call_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
        name: String,
        arguments: String,
    ) {
        self.ensure_started(report_context, out);
        let call_id_key = item
            .get("call_id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(ToOwned::to_owned);
        let item_id_key = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(ToOwned::to_owned);
        let key = call_id_key.clone().or_else(|| item_id_key.clone());
        let index = self.tool_index_for_key(key, output_index);
        if let Some(call_id_key) = call_id_key {
            self.tool_index_by_key.entry(call_id_key).or_insert(index);
        }
        if let Some(item_id_key) = item_id_key {
            self.tool_index_by_key.entry(item_id_key).or_insert(index);
        }
        let state = self.tool_calls.entry(index).or_default();
        state.call_id = item
            .get("call_id")
            .or_else(|| item.get("id"))
            .and_then(Value::as_str)
            .unwrap_or(state.call_id.as_str())
            .to_string();
        state.name = name;
        if !self.terminal_only {
            Self::merge_tool_call_arguments(state, &arguments);
        }
        self.emit_ready_tool_call(report_context, out, index);
    }

    fn tool_result_content(&self, value: Option<&Value>) -> String {
        if self.terminal_only {
            String::new()
        } else {
            openai_tool_result_content_from_value(value)
        }
    }

    fn emit_missing_tool_result(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        index: usize,
        tool_use_id: String,
        name: Option<String>,
        content: &str,
    ) {
        self.ensure_started(report_context, out);
        if self.terminal_only {
            return;
        }
        let state = self.tool_results.entry(index).or_default();
        let missing = if !state.emitted {
            content.to_string()
        } else if content.starts_with(&state.content) {
            content[state.content.len()..].to_string()
        } else if state.content == content {
            String::new()
        } else {
            content.to_string()
        };
        if missing.is_empty() && state.emitted {
            return;
        }
        state.emitted = true;
        state.content.push_str(&missing);
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::ToolResultDelta {
                index,
                tool_use_id,
                name,
                content: missing,
            },
        });
    }

    fn emit_tool_result_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
    ) {
        if item.get("type").and_then(Value::as_str) != Some("function_call_output") {
            return;
        }
        let tool_use_id = item
            .get("call_id")
            .or_else(|| item.get("tool_call_id"))
            .or_else(|| item.get("id"))
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .unwrap_or("call_auto_0")
            .to_string();
        let index = self.tool_index_for_key(
            Some(format!("function_call_output:{tool_use_id}")),
            output_index,
        );
        let content = self.tool_result_content(
            item.get("output")
                .or_else(|| item.get("content"))
                .or_else(|| item.get("delta")),
        );
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .map(ToOwned::to_owned);
        self.emit_missing_tool_result(report_context, out, index, tool_use_id, name, &content);
    }

    fn emit_generic_tool_result_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
    ) {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or_default();
        let is_supported_result = matches!(
            item_type,
            "custom_tool_call_output"
                | "local_shell_call_output"
                | "shell_call_output"
                | "apply_patch_call_output"
                | "computer_call_output"
        );
        if !is_supported_result {
            return;
        }
        let tool_use_id = item
            .get("call_id")
            .or_else(|| item.get("tool_call_id"))
            .or_else(|| item.get("id"))
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .unwrap_or("call_auto_0")
            .to_string();
        let index =
            self.tool_index_for_key(Some(format!("{item_type}:{tool_use_id}")), output_index);
        let content = self.tool_result_content(
            item.get("output")
                .or_else(|| item.get("content"))
                .or_else(|| item.get("delta")),
        );
        let name = match item_type {
            "local_shell_call_output" => Some("local_shell".to_string()),
            "shell_call_output" => Some("shell".to_string()),
            "apply_patch_call_output" => Some("apply_patch".to_string()),
            "computer_call_output" => Some("computer".to_string()),
            _ => item
                .get("name")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
                .map(ToOwned::to_owned),
        };
        self.emit_missing_tool_result(report_context, out, index, tool_use_id, name, &content);
    }

    fn emit_message_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
    ) {
        if item.get("type").and_then(Value::as_str) != Some("message") {
            return;
        }
        for (content_index, raw_content) in item
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            let Some(content) = raw_content.as_object() else {
                continue;
            };
            if content.get("type").and_then(Value::as_str) == Some("output_text") {
                if let Some(text) = content.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        let key = Self::text_part_key_from_message_item(
                            output_index,
                            item,
                            content_index,
                        );
                        self.emit_missing_text(report_context, out, key, text);
                    }
                }
                if !self.citations_observation_only {
                    if let Some(annotations) = content.get("annotations").and_then(Value::as_array)
                    {
                        let key = Self::text_part_key_from_message_item(
                            output_index,
                            item,
                            content_index,
                        );
                        for annotation in annotations {
                            self.citations.observe(&key, annotation, false);
                        }
                    }
                }
            } else if content.get("type").and_then(Value::as_str) == Some("refusal") {
                let key = Self::text_part_key_from_message_item(output_index, item, content_index);
                self.emit_refusal_part(report_context, out, key, content);
            }
        }
    }

    fn capture_tool_signature_carrier(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
    ) {
        if self.terminal_only {
            return;
        }
        let Some(carrier) = item
            .get("encrypted_content")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        else {
            return;
        };
        let Some((signature, direction)) = decode_gemini_tool_signature_carrier(carrier) else {
            return;
        };
        if !self
            .seen_tool_signature_carriers
            .insert(Self::output_item_key(item))
        {
            return;
        }
        match direction {
            GeminiToolSignatureCarrierDirection::Next => {
                self.pending_tool_signatures.push_back(signature);
            }
            GeminiToolSignatureCarrierDirection::Previous => {
                let Some(index) = self.last_tool_index else {
                    return;
                };
                self.ensure_started(report_context, out);
                let (id, model) = self.identity(report_context);
                out.push(CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::ToolCallSignature { index, signature },
                });
            }
        }
    }

    fn emit_pending_tool_signature(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        index: usize,
    ) {
        let Some(signature) = self.pending_tool_signatures.pop_front() else {
            return;
        };
        self.ensure_started(report_context, out);
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::ToolCallSignature { index, signature },
        });
    }

    fn emit_reasoning_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
    ) {
        if item.get("type").and_then(Value::as_str) != Some("reasoning") {
            return;
        }
        let completed_reasoning = reasoning_item_text(item);
        if self.terminal_only {
            if !completed_reasoning.is_empty() {
                self.ensure_started(report_context, out);
            }
            return;
        }
        if !completed_reasoning.is_empty() {
            self.emit_missing_reasoning(report_context, out, &completed_reasoning);
        }
    }

    fn emit_image_generation_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
        final_item: bool,
    ) {
        if item.get("type").and_then(Value::as_str) != Some("image_generation_call") {
            return;
        }
        if !final_item
            && !item
                .get("status")
                .and_then(Value::as_str)
                .is_some_and(|value| value.eq_ignore_ascii_case("completed"))
        {
            return;
        }
        let has_image_payload = item
            .get("result")
            .or_else(|| item.get("url"))
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|value| !value.is_empty());
        if !has_image_payload {
            return;
        }
        if self.terminal_only {
            self.ensure_started(report_context, out);
            return;
        }
        let index = output_index.unwrap_or(self.image_item_keys.len());
        let key = item
            .get("id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("image_generation_call:{index}"));
        if !self.image_item_keys.insert(key) {
            return;
        }
        self.ensure_started(report_context, out);
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::ImageGenerationCall {
                index,
                item: Value::Object(item.clone()),
            },
        });
    }

    fn retained_output_item_key(&self, item: &Map<String, Value>) -> OpenAIResponsesOutputItemKey {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or_default();
        if self.terminal_only {
            struct DigestWriter(Sha256);

            impl std::io::Write for DigestWriter {
                fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                    self.0.update(bytes);
                    Ok(bytes.len())
                }

                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }

            // Hash exactly the normal key's bytes, without retaining or first
            // serializing an entire encrypted/opaque output item into a string.
            let mut writer = DigestWriter(Sha256::new());
            writer.0.update(item_type.as_bytes());
            if let Some(item_id) = item.get("id").and_then(Value::as_str) {
                writer.0.update(b":id:");
                writer.0.update(item_id.as_bytes());
            } else if let Some(content) = item.get("encrypted_content").and_then(Value::as_str) {
                writer.0.update(b":encrypted_content:");
                writer.0.update(content.as_bytes());
            } else {
                writer.0.update(b":");
                serde_json::to_writer(&mut writer, item)
                    .expect("JSON value serialization into a digest cannot fail");
            }
            return OpenAIResponsesOutputItemKey::Digest(writer.0.finalize().into());
        }
        OpenAIResponsesOutputItemKey::Full(Self::output_item_key(item))
    }

    fn output_item_key(item: &Map<String, Value>) -> String {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or_default();
        if let Some(item_id) = item.get("id").and_then(Value::as_str) {
            return format!("{item_type}:id:{item_id}");
        }
        if let Some(encrypted_content) = item.get("encrypted_content").and_then(Value::as_str) {
            return format!("{item_type}:encrypted_content:{encrypted_content}");
        }
        format!(
            "{item_type}:{}",
            serde_json::to_string(item).unwrap_or_default()
        )
    }

    fn emit_output_item(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        item: &Map<String, Value>,
        output_index: Option<usize>,
        final_item: bool,
    ) -> bool {
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or_default();
        if item_type == "reasoning" {
            // Aether carries Gemini function-call signatures through Responses as
            // encrypted reasoning items. Recover the carrier before the following
            // function item is emitted so Gemini clients can replay it verbatim.
            self.capture_tool_signature_carrier(report_context, out, item);
        }
        match item_type {
            "function_call" => {
                self.emit_tool_call_item(report_context, out, item, output_index);
                true
            }
            "function_call_output" => {
                self.emit_tool_result_item(report_context, out, item, output_index);
                true
            }
            "custom_tool_call" => {
                self.emit_custom_tool_call_item(
                    report_context,
                    out,
                    item,
                    output_index,
                    final_item,
                );
                true
            }
            "local_shell_call" | "shell_call" => {
                self.emit_shell_tool_call_item(report_context, out, item, output_index);
                true
            }
            "apply_patch_call" => {
                self.emit_apply_patch_tool_call_item(report_context, out, item, output_index);
                true
            }
            "computer_call" => {
                self.emit_computer_tool_call_item(report_context, out, item, output_index);
                true
            }
            "custom_tool_call_output"
            | "local_shell_call_output"
            | "shell_call_output"
            | "apply_patch_call_output"
            | "computer_call_output" => {
                self.emit_generic_tool_result_item(report_context, out, item, output_index);
                true
            }
            "message" => {
                self.emit_message_item(report_context, out, item, output_index);
                true
            }
            "reasoning" if final_item => {
                self.emit_reasoning_item(report_context, out, item);
                true
            }
            "reasoning" => {
                self.ensure_started(report_context, out);
                true
            }
            "image_generation_call" => {
                self.emit_image_generation_item(
                    report_context,
                    out,
                    item,
                    output_index,
                    final_item,
                );
                true
            }
            "web_search_call" | "file_search_call" | "code_interpreter_call" | "mcp_call" => {
                if !final_item {
                    self.ensure_started(report_context, out);
                }
                true
            }
            _ => false,
        }
    }

    fn emit_output_item_event(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        raw_event: &Value,
        item: &Map<String, Value>,
        output_index: Option<usize>,
        final_item: bool,
    ) {
        if self.emit_output_item(report_context, out, item, output_index, final_item) {
            return;
        }

        if item
            .get("type")
            .and_then(Value::as_str)
            .is_none_or(str::is_empty)
        {
            out.push(self.unknown_frame(report_context, raw_event.clone()));
            return;
        }

        if final_item {
            let key = self.retained_output_item_key(item);
            self.opaque_completed_item_keys.insert(key);
        }
        self.ensure_started(report_context, out);
        if self.terminal_only {
            return;
        }
        let (id, model) = self.identity(report_context);
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::OpenAiResponsesOutputItem {
                output_index,
                item: Value::Object(item.clone()),
                raw_event: raw_event.clone(),
            },
        });
    }

    fn emit_response_output_items(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        response: &Map<String, Value>,
    ) {
        for (output_index, raw_item) in response
            .get("output")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            let Some(item) = raw_item.as_object() else {
                continue;
            };
            if !self.emit_output_item(report_context, out, item, Some(output_index), true)
                && !self
                    .opaque_completed_item_keys
                    .contains(&self.retained_output_item_key(item))
            {
                if crate::provider_compat::tool_search::native_search_item_type(raw_item).is_some()
                {
                    // Some Responses providers send native search items only in
                    // the terminal snapshot. Keep their native calls/results for
                    // Responses clients; the matrix decides foreign support.
                    let event = json!({"type":"response.output_item.done","output_index":output_index,"item":raw_item});
                    self.emit_output_item_event(
                        report_context,
                        out,
                        &event,
                        item,
                        Some(output_index),
                        true,
                    );
                } else {
                    out.push(self.unknown_frame(report_context, Value::Object(item.clone())));
                }
            }
        }
    }

    /// SSE 入口：剥掉 `data:` 包装后交给 [`Self::push_event`]。
    ///
    /// 解码是这个函数唯一做的事，协议状态机全在 `push_event` 里。已经持有结构化
    /// 事件的传输（Responses WebSocket）应当直接调用 `push_event`，不要为了复用
    /// 这个入口先把事件拼回 SSE 文本。
    pub fn push_line(
        &mut self,
        report_context: &Value,
        line: Vec<u8>,
    ) -> Result<Vec<CanonicalStreamFrame>, AiSurfaceFinalizeError> {
        let Some(value) = decode_json_data_line(&line) else {
            return Ok(Vec::new());
        };
        self.push_event(report_context, &value)
    }

    /// 结构化入口：消费一个已经解析好的 Responses 协议事件。
    ///
    /// 取借用而不是所有权：持有结构化事件的传输不必为了调用它先克隆一份。
    pub fn push_event(
        &mut self,
        report_context: &Value,
        value: &Value,
    ) -> Result<Vec<CanonicalStreamFrame>, AiSurfaceFinalizeError> {
        let mut out = Vec::new();
        if let Some(response) = value.get("response").and_then(Value::as_object) {
            self.response_id = response
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| self.response_id.clone());
            self.model = response
                .get("model")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| self.model.clone());
            if let Some(service_tier) =
                normalize_openai_service_tier(response.get("service_tier").and_then(Value::as_str))
            {
                self.actual_service_tier = Some(service_tier);
            }
        }

        match value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
        {
            "response.created" | "response.in_progress" => {
                self.ensure_started(report_context, &mut out);
            }
            "response.output_text.delta" | "response.outtext.delta" => match value.get("delta") {
                Some(Value::String(piece)) if !piece.is_empty() => {
                    let key = Self::text_part_key_from_event(value);
                    self.emit_text_delta(report_context, &mut out, key, piece);
                }
                Some(Value::Object(delta)) => {
                    if let Some(text) = delta.get("text").and_then(Value::as_str) {
                        let key = Self::text_part_key_from_event(value);
                        self.emit_missing_text(report_context, &mut out, key, text);
                    }
                }
                _ => {}
            },
            "response.output_text.annotation.added" => {
                self.ensure_started(report_context, &mut out);
                if !self.citations_observation_only {
                    let annotation = value.get("annotation").ok_or_else(|| {
                        AiSurfaceFinalizeError::new(
                            "Responses annotation event is missing its annotation",
                        )
                    })?;
                    self.citations.observe(
                        &Self::text_part_key_from_event(value),
                        annotation,
                        false,
                    );
                }
            }
            "response.content_part.added" | "response.content_part.done" => {
                if let Some(part) = value.get("part").and_then(Value::as_object) {
                    if part.get("type").and_then(Value::as_str) == Some("output_text") {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            if !text.is_empty() {
                                let key = Self::text_part_key_from_event(value);
                                self.emit_missing_text(report_context, &mut out, key, text);
                            }
                        }
                        if !self.citations_observation_only {
                            if let Some(annotations) =
                                part.get("annotations").and_then(Value::as_array)
                            {
                                let key = Self::text_part_key_from_event(value);
                                for annotation in annotations {
                                    self.citations.observe(&key, annotation, false);
                                }
                            }
                        }
                    } else if part.get("type").and_then(Value::as_str) == Some("refusal") {
                        let key = Self::text_part_key_from_event(value);
                        self.emit_refusal_part(report_context, &mut out, key, part);
                    }
                }
            }
            "response.reasoning_summary_part.added" | "response.reasoning_summary_part.done" => {
                if let Some(part) = value.get("part").and_then(Value::as_object) {
                    if part.get("type").and_then(Value::as_str) == Some("summary_text") {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            let summary_index = value
                                .get("summary_index")
                                .and_then(Value::as_u64)
                                .map(|value| value as usize)
                                .unwrap_or(0);
                            self.emit_missing_reasoning_part_text(
                                report_context,
                                &mut out,
                                summary_index,
                                text,
                            );
                        }
                    }
                }
            }
            "response.output_text.done" => {
                let text = value
                    .get("text")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        value
                            .get("part")
                            .and_then(Value::as_object)
                            .and_then(|part| part.get("text"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or_default();
                if !text.is_empty() {
                    let key = Self::text_part_key_from_event(value);
                    self.emit_missing_text(report_context, &mut out, key, text);
                }
            }
            "response.refusal.delta" => {
                let piece = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !piece.is_empty() {
                    let key = Self::text_part_key_from_event(value);
                    self.emit_refusal_text(report_context, &mut out, key, piece, false);
                }
            }
            "response.refusal.done" => {
                let key = Self::text_part_key_from_event(value);
                if let Some(refusal) = value.get("refusal").and_then(Value::as_str) {
                    self.emit_refusal_text(report_context, &mut out, key, refusal, true);
                } else if let Some(part) = value.get("part").and_then(Value::as_object) {
                    self.emit_refusal_part(report_context, &mut out, key, part);
                }
            }
            "response.audio.transcript.delta" => {
                let piece = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !piece.is_empty() {
                    let key = Self::text_part_key_from_event(value);
                    self.emit_text_delta(report_context, &mut out, key, piece);
                }
            }
            "response.audio.transcript.done" => {
                let transcript = value
                    .get("transcript")
                    .and_then(Value::as_str)
                    .or_else(|| value.get("text").and_then(Value::as_str))
                    .unwrap_or_default();
                if !transcript.is_empty() {
                    let key = Self::text_part_key_from_event(value);
                    self.emit_missing_text(report_context, &mut out, key, transcript);
                }
            }
            "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
                let piece = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !piece.is_empty() {
                    let summary_index = value
                        .get("content_index")
                        .or_else(|| value.get("summary_index"))
                        .and_then(Value::as_u64)
                        .map(|value| value as usize)
                        .unwrap_or(0);
                    self.ensure_started(report_context, &mut out);
                    if self.terminal_only {
                        return Ok(out);
                    }
                    self.reasoning.push_str(piece);
                    self.reasoning_parts
                        .entry(summary_index)
                        .or_default()
                        .push_str(piece);
                    let (id, model) = self.identity(report_context);
                    out.push(CanonicalStreamFrame {
                        id,
                        model,
                        event: CanonicalStreamEvent::ReasoningDelta(piece.to_string()),
                    });
                }
            }
            "response.reasoning_text.done" | "response.reasoning_summary_text.done" => {
                let text = value
                    .get("text")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        value
                            .get("part")
                            .and_then(Value::as_object)
                            .and_then(|part| part.get("text"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or_default();
                if !text.is_empty() {
                    let summary_index = value
                        .get("content_index")
                        .or_else(|| value.get("summary_index"))
                        .and_then(Value::as_u64)
                        .map(|value| value as usize)
                        .unwrap_or(0);
                    self.emit_missing_reasoning_part_text(
                        report_context,
                        &mut out,
                        summary_index,
                        text,
                    );
                }
                self.ensure_started(report_context, &mut out);
                if self.terminal_only {
                    return Ok(out);
                }
                let (id, model) = self.identity(report_context);
                out.push(CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::ReasoningSummaryDone,
                });
            }
            "response.output_item.added" => {
                let Some(item) = value.get("item").and_then(Value::as_object) else {
                    return Ok(out);
                };
                let output_index = value
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                self.emit_output_item_event(
                    report_context,
                    &mut out,
                    value,
                    item,
                    output_index,
                    false,
                );
            }
            "response.custom_tool_call_input.delta" => {
                let delta = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if delta.is_empty() {
                    return Ok(out);
                }
                self.ensure_started(report_context, &mut out);
                let key = value
                    .get("item_id")
                    .or_else(|| value.get("call_id"))
                    .or_else(|| value.get("id"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let output_index = value
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                let index = self.tool_index_for_key(key, output_index);
                let state = self.tool_calls.entry(index).or_default();
                if state.name.is_empty() {
                    state.name = value
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("custom_tool")
                        .to_string();
                }
                if !self.terminal_only && !Self::append_custom_input(state, delta, false, false) {
                    return Err(AiSurfaceFinalizeError::new(
                        "invalid or oversized custom tool input",
                    ));
                }
                self.emit_ready_tool_call(report_context, &mut out, index);
            }
            "response.custom_tool_call_input.done" => {
                let input = value
                    .get("input")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.ensure_started(report_context, &mut out);
                let key = value
                    .get("item_id")
                    .or_else(|| value.get("call_id"))
                    .or_else(|| value.get("id"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let output_index = value
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                let index = self.tool_index_for_key(key, output_index);
                let state = self.tool_calls.entry(index).or_default();
                if state.name.is_empty() {
                    state.name = value
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("custom_tool")
                        .to_string();
                }
                if !self.terminal_only && !Self::append_custom_input(state, input, true, true) {
                    return Err(AiSurfaceFinalizeError::new(
                        "custom tool input disagrees with streamed fragments",
                    ));
                }
                self.emit_ready_tool_call(report_context, &mut out, index);
            }
            "response.function_call_arguments.delta" => {
                let delta = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if delta.is_empty() {
                    return Ok(out);
                }
                self.ensure_started(report_context, &mut out);
                let key = value
                    .get("item_id")
                    .or_else(|| value.get("call_id"))
                    .or_else(|| value.get("id"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let output_index = value
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                let index = self.tool_index_for_key(key, output_index);
                let state = self.tool_calls.entry(index).or_default();
                if let Some(call_id) = value.get("call_id").and_then(Value::as_str) {
                    state.call_id = call_id.to_string();
                }
                if !self.terminal_only {
                    state.arguments.push_str(delta);
                }
                self.emit_ready_function_call(report_context, &mut out, index);
            }
            "response.function_call_arguments.done" => {
                let nested_item = value.get("item").and_then(Value::as_object);
                let arguments = value
                    .get("arguments")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        nested_item
                            .and_then(|item| item.get("arguments"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or_default();
                self.ensure_started(report_context, &mut out);
                let key = value
                    .get("item_id")
                    .or_else(|| value.get("call_id"))
                    .or_else(|| value.get("id"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
                    .or_else(|| {
                        nested_item
                            .and_then(|item| item.get("call_id").or_else(|| item.get("id")))
                            .and_then(Value::as_str)
                            .map(ToOwned::to_owned)
                    });
                let output_index = value
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                let index = self.tool_index_for_key(key, output_index);
                let incoming_name = value.get("name").and_then(Value::as_str).or_else(|| {
                    nested_item
                        .and_then(|item| item.get("name"))
                        .and_then(Value::as_str)
                });
                let namespace = value
                    .get("namespace")
                    .or_else(|| nested_item.and_then(|item| item.get("namespace")));
                let existing_chat_name =
                    self.tool_calls.get(&index).map(|state| state.name.as_str());
                let incoming_chat_name = match Self::resolve_function_call_chat_name(
                    report_context,
                    namespace,
                    incoming_name,
                    existing_chat_name,
                ) {
                    Ok(name) => name,
                    Err(()) => {
                        out.push(self.unknown_frame(report_context, value.clone()));
                        return Ok(out);
                    }
                };
                let state = self.tool_calls.entry(index).or_default();
                state.call_id = value
                    .get("call_id")
                    .and_then(Value::as_str)
                    .or_else(|| {
                        nested_item
                            .and_then(|item| item.get("call_id"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or(state.call_id.as_str())
                    .to_string();
                if let Some(name) = incoming_chat_name {
                    state.name = name;
                }
                if !self.terminal_only {
                    Self::merge_tool_call_arguments(state, arguments);
                }
                self.emit_ready_function_call(report_context, &mut out, index);
            }
            "response.function_call_output.delta" | "response.function_call_output.done" => {
                let tool_use_id = value
                    .get("call_id")
                    .or_else(|| value.get("tool_call_id"))
                    .or_else(|| value.get("item_id"))
                    .or_else(|| value.get("id"))
                    .and_then(Value::as_str)
                    .filter(|value| !value.trim().is_empty())
                    .unwrap_or("call_auto_0")
                    .to_string();
                let output_index = value
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                let index = self.tool_index_for_key(
                    Some(format!("function_call_output:{tool_use_id}")),
                    output_index,
                );
                let content = self.tool_result_content(
                    value
                        .get("delta")
                        .or_else(|| value.get("output"))
                        .or_else(|| value.get("content")),
                );
                let name = value
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|value| !value.trim().is_empty())
                    .map(ToOwned::to_owned);
                self.emit_missing_tool_result(
                    report_context,
                    &mut out,
                    index,
                    tool_use_id,
                    name,
                    &content,
                );
            }
            event_type if openai_responses_hosted_tool_output_item_type(event_type).is_some() => {
                let item_type = openai_responses_hosted_tool_output_item_type(event_type)
                    .expect("guarded by is_some");
                let tool_use_id = value
                    .get("call_id")
                    .or_else(|| value.get("tool_call_id"))
                    .or_else(|| value.get("item_id"))
                    .or_else(|| value.get("id"))
                    .and_then(Value::as_str)
                    .filter(|value| !value.trim().is_empty())
                    .unwrap_or("call_auto_0")
                    .to_string();
                let output_index = value
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                let index = self
                    .tool_index_for_key(Some(format!("{item_type}:{tool_use_id}")), output_index);
                let content = self.tool_result_content(
                    value
                        .get("delta")
                        .or_else(|| value.get("output"))
                        .or_else(|| value.get("content")),
                );
                let name = openai_responses_hosted_tool_output_name(item_type)
                    .map(ToOwned::to_owned)
                    .or_else(|| {
                        value
                            .get("name")
                            .and_then(Value::as_str)
                            .filter(|value| !value.trim().is_empty())
                            .map(ToOwned::to_owned)
                    });
                self.emit_missing_tool_result(
                    report_context,
                    &mut out,
                    index,
                    tool_use_id,
                    name,
                    &content,
                );
            }
            "response.output_item.done" => {
                let Some(item) = value.get("item").and_then(Value::as_object) else {
                    return Ok(out);
                };
                let output_index = value
                    .get("output_index")
                    .and_then(Value::as_u64)
                    .map(|value| value as usize);
                self.emit_output_item_event(
                    report_context,
                    &mut out,
                    value,
                    item,
                    output_index,
                    true,
                );
            }
            "response.incomplete" => {
                let Some(response) = value.get("response").and_then(Value::as_object) else {
                    return Ok(out);
                };
                self.ensure_started(report_context, &mut out);
                let (id, model) = self.identity(report_context);
                self.emit_response_output_items(report_context, &mut out, response);

                out.push(CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some(openai_responses_incomplete_finish_reason(value)),
                        usage: canonical_usage_from_openai_usage(response.get("usage")),
                    },
                });
                self.finished = true;
            }
            "keepalive" | "ping" => {}
            event_type if openai_responses_stream_event_is_known_noop(event_type) => {
                self.ensure_started(report_context, &mut out);
            }
            event_type if openai_stream_payload_is_terminal_error(value) => {
                self.finished = true;
                let mut payload = value.clone();
                if event_type != "response.failed"
                    && event_type != "response.incomplete"
                    && event_type != "error"
                {
                    payload = openai_stream_terminal_error_body(value).unwrap_or(payload);
                    if let Some(object) = payload.as_object_mut() {
                        object.insert(
                            "type".to_string(),
                            Value::String("response.failed".to_string()),
                        );
                    }
                }
                out.push(self.unknown_frame(report_context, payload));
            }
            "response.completed" | "response.done" => {
                let Some(response) = value.get("response").and_then(Value::as_object) else {
                    return Ok(out);
                };
                self.ensure_started(report_context, &mut out);
                let (id, model) = self.identity(report_context);
                self.emit_response_output_items(report_context, &mut out, response);

                let finish_reason = if self.tool_calls.is_empty() {
                    Some("stop".to_string())
                } else {
                    Some("tool_calls".to_string())
                };
                out.push(CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::Finish {
                        finish_reason,
                        usage: canonical_usage_from_openai_usage(response.get("usage")),
                    },
                });
                self.finished = true;
            }
            _ => {
                out.push(self.unknown_frame(report_context, value.clone()));
            }
        }

        self.flush_citations(report_context, &mut out, self.finished)?;
        Ok(out)
    }

    fn flush_citations(
        &mut self,
        report_context: &Value,
        out: &mut Vec<CanonicalStreamFrame>,
        finished: bool,
    ) -> Result<(), AiSurfaceFinalizeError> {
        if self.citations_observation_only {
            return Ok(());
        }
        let citations = self.citations.take_ready(finished)?;
        if !citations.is_empty() {
            let (id, model) = self.identity(report_context);
            let position = out
                .iter()
                .position(|frame| matches!(frame.event, CanonicalStreamEvent::Finish { .. }))
                .unwrap_or(out.len());
            out.insert(
                position,
                CanonicalStreamFrame {
                    id,
                    model,
                    event: CanonicalStreamEvent::Citations(citations),
                },
            );
        }
        Ok(())
    }

    pub fn finish(
        &mut self,
        report_context: &Value,
    ) -> Result<Vec<CanonicalStreamFrame>, AiSurfaceFinalizeError> {
        let mut out = Vec::new();
        self.flush_citations(report_context, &mut out, true)?;
        if !self.started || self.finished {
            return Ok(out);
        }
        self.finished = true;
        let (id, model) = self.identity(report_context);
        let finish_reason = if self.tool_calls.is_empty() {
            Some("stop".to_string())
        } else {
            Some("tool_calls".to_string())
        };
        out.push(CanonicalStreamFrame {
            id,
            model,
            event: CanonicalStreamEvent::Finish {
                finish_reason,
                usage: None,
            },
        });
        Ok(out)
    }
}

/// Reads a Responses reasoning item's raw chain-of-thought.
///
/// Raw thinking lives on `content` (`reasoning_text` parts); `summary` is the
/// summarised view and is only consulted when `content` carries nothing, so
/// items produced by other Aether versions still yield their thinking.
fn reasoning_item_text(item: &Map<String, Value>) -> String {
    let mut text = reasoning_item_parts_text(item.get("content"), "reasoning_text");
    if text.is_empty() {
        text = reasoning_item_parts_text(item.get("summary"), "summary_text");
    }
    text
}

fn reasoning_item_parts_text(raw: Option<&Value>, expected_type: &str) -> String {
    raw.and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .filter(|part| part.get("type").and_then(Value::as_str) == Some(expected_type))
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect::<String>()
}

#[derive(Default)]
pub struct OpenAIChatClientEmitter {
    response_id: Option<String>,
    model: Option<String>,
    actual_service_tier: Option<String>,
    strict_format_conversion: bool,
    started: bool,
    finished: bool,
    pending_reasoning_separator: bool,
    next_tool_call_index: usize,
    tool_call_index_by_canonical: BTreeMap<usize, usize>,
    pending_tool_signatures: BTreeMap<usize, String>,
    started_tool_calls: BTreeSet<usize>,
    tool_calls_with_arguments: BTreeSet<usize>,
}

#[derive(Clone, Default)]
struct OpenAIResponsesClientToolState {
    item_id: Option<String>,
    call_id: String,
    name: String,
    namespace: Option<String>,
    arguments: String,
    item_started: bool,
    thought_signature_carrier: Option<String>,
    thought_signature_output_index: Option<usize>,
    output_index: Option<usize>,
    web_search: bool,
    wrapped_custom: bool,
    custom_input: Option<String>,
    custom_input_stream: crate::provider_compat::custom_tools::CustomInputStream,
    custom_input_emitted: String,
}

impl OpenAIResponsesClientToolState {
    fn completed_arguments(&self) -> &str {
        if self.arguments.is_empty() {
            "{}"
        } else {
            self.arguments.as_str()
        }
    }

    fn call_item(&self, item_id: &str, call_id: &str, completed: bool) -> Value {
        let mut item = json!({
            "id": item_id, "call_id": call_id, "name": self.name,
            "status": if completed { "completed" } else { "in_progress" },
        });
        if self.wrapped_custom {
            item["type"] = json!("custom_tool_call");
            item["input"] = json!(self.custom_input.as_deref().unwrap_or_default());
        } else {
            item["type"] = json!("function_call");
            item["arguments"] = json!(if completed {
                self.completed_arguments()
            } else {
                ""
            });
        }
        if completed && self.name.is_empty() {
            item["name"] = json!("unknown");
        }
        if let Some(namespace) = &self.namespace {
            item["namespace"] = json!(namespace);
        }
        item
    }
}

#[derive(Clone, Default)]
struct OpenAIResponsesClientToolResultState {
    tool_use_id: String,
    name: Option<String>,
    content: String,
    output_index: Option<usize>,
    item_started: bool,
    snapshot: Option<Value>,
}

fn web_search_query_from_arguments(arguments: &str) -> String {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|value| {
            value
                .get("query")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| value.as_str().map(ToOwned::to_owned))
        })
        .unwrap_or_default()
}

#[derive(Default)]
pub struct OpenAIResponsesClientEmitter {
    response_id: Option<String>,
    model: Option<String>,
    actual_service_tier: Option<String>,
    strict_format_conversion: bool,
    created_at: Option<i64>,
    message_item_id: Option<String>,
    reasoning_item_id: Option<String>,
    started: bool,
    finished: bool,
    sequence_number: u64,
    next_output_index: usize,
    reasoning_item_started: bool,
    reasoning_item_finished: bool,
    reasoning_part_started: bool,
    reasoning_output_index: Option<usize>,
    text_item_started: bool,
    text_item_finished: bool,
    text_part_started: bool,
    message_output_index: Option<usize>,
    completed_output_items: Vec<(usize, Value)>,
    refusal_output_index: Option<usize>,
    refusal_item_id: Option<String>,
    refusal: String,
    /// Citations projected onto the answer text, kept on the finished message
    /// item so non-incremental clients see them too.
    annotations: Vec<Value>,
    text: String,
    reasoning: String,
    reasoning_part: String,
    reasoning_summary_parts: Vec<String>,
    tool_calls: BTreeMap<usize, OpenAIResponsesClientToolState>,
    tool_results: BTreeMap<usize, OpenAIResponsesClientToolResultState>,
    image_generation_items: BTreeMap<usize, Value>,
    opaque_output_items: BTreeMap<usize, Value>,
    opaque_output_indexes: BTreeMap<String, usize>,
    completed_history_response: Option<Value>,
    namespace_tool_aliases: NamespaceToolAliases,
}

impl OpenAIChatClientEmitter {
    pub(crate) fn with_report_context(report_context: &Value) -> Self {
        Self {
            strict_format_conversion: strict_format_conversion(report_context).unwrap_or(false),
            ..Self::default()
        }
    }

    pub(crate) fn set_actual_service_tier(&mut self, value: Option<&str>) {
        if value.is_some_and(|value| {
            self.actual_service_tier
                .as_deref()
                .is_some_and(|current| current.eq_ignore_ascii_case(value.trim()))
        }) {
            return;
        }
        if let Some(value) = normalize_openai_service_tier(value) {
            self.actual_service_tier = Some(value);
        }
    }

    fn encode_chunk(&self, mut chunk: Value) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if let (Some(service_tier), Some(object)) =
            (self.actual_service_tier.as_ref(), chunk.as_object_mut())
        {
            object.insert(
                "service_tier".to_string(),
                Value::String(service_tier.clone()),
            );
        }
        encode_json_sse(None, &chunk)
    }

    fn update_identity(&mut self, frame: &CanonicalStreamFrame) {
        self.response_id = Some(frame.id.clone());
        self.model = Some(frame.model.clone());
    }

    fn ensure_started(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if self.started {
            return Ok(Vec::new());
        }
        self.started = true;
        self.encode_chunk(build_openai_chat_role_chunk(
            self.response_id
                .as_deref()
                .unwrap_or("chatcmpl-local-stream"),
            self.model.as_deref().unwrap_or("unknown"),
        ))
    }

    fn chat_tool_call_index(&mut self, canonical_index: usize) -> usize {
        if let Some(index) = self.tool_call_index_by_canonical.get(&canonical_index) {
            return *index;
        }
        let index = self.next_tool_call_index;
        self.next_tool_call_index += 1;
        self.tool_call_index_by_canonical
            .insert(canonical_index, index);
        index
    }

    pub fn emit(&mut self, frame: CanonicalStreamFrame) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        self.update_identity(&frame);
        match frame.event {
            CanonicalStreamEvent::Start => self.ensure_started(),
            CanonicalStreamEvent::RefusalDelta(text) => {
                let mut out = self.ensure_started()?;
                out.extend(self.encode_chunk(json!({"id":self.response_id.as_deref().unwrap_or("chatcmpl-local-stream"),
                    "object":"chat.completion.chunk","created":openai_responses_current_timestamp(),"model":self.model.as_deref().unwrap_or("unknown"),
                    "choices":[{"index":0,"delta":{"refusal":text},"finish_reason":null}]}))?);
                Ok(out)
            }
            CanonicalStreamEvent::TextDelta(text) => {
                self.pending_reasoning_separator = false;
                let mut out = self.ensure_started()?;
                out.extend(
                    self.encode_chunk(build_openai_chat_chunk(
                        self.response_id
                            .as_deref()
                            .unwrap_or("chatcmpl-local-stream"),
                        self.model.as_deref().unwrap_or("unknown"),
                        text,
                        None,
                        None,
                    ))?,
                );
                Ok(out)
            }
            CanonicalStreamEvent::ReasoningDelta(text) => {
                let mut out = self.ensure_started()?;
                let reasoning_content = if self.pending_reasoning_separator {
                    self.pending_reasoning_separator = false;
                    format!("\n\n{text}")
                } else {
                    text
                };
                out.extend(self.encode_chunk(json!({
                    "id": self.response_id
                        .as_deref()
                        .unwrap_or("chatcmpl-local-stream"),
                    "object": "chat.completion.chunk",
                    "created": openai_responses_current_timestamp(),
                    "model": self.model.as_deref().unwrap_or("unknown"),
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "reasoning_content": reasoning_content,
                        },
                        "finish_reason": Value::Null
                    }]
                }))?);
                Ok(out)
            }
            CanonicalStreamEvent::ReasoningSummaryDone => {
                // Defer paragraph separator until another ReasoningDelta arrives
                // so streams don't end reasoning with a trailing "\n\n".
                self.pending_reasoning_separator = true;
                Ok(Vec::new())
            }
            CanonicalStreamEvent::ClaudeCitation { .. } => {
                if self.strict_format_conversion {
                    Err(AiSurfaceFinalizeError::new(
                        "native Claude citation locations and sealed pointers cannot be represented in Chat annotations",
                    ))
                } else {
                    Ok(Vec::new())
                }
            }
            CanonicalStreamEvent::Citations(citations) => {
                let annotations = crate::formats::shared::citations::canonical_citations_to_openai_chat_annotations(&citations);
                if annotations.iter().any(|annotation| {
                    !crate::formats::shared::citations::openai_url_annotation_has_span(
                        annotation, None,
                    )
                }) {
                    return Err(AiSurfaceFinalizeError::new(
                        "Chat URL citations require a reliable answer span",
                    ));
                }
                if annotations.is_empty() {
                    return Ok(Vec::new());
                }
                let mut out = self.ensure_started()?;
                out.extend(self.encode_chunk(json!({
                    "id": self.response_id
                        .as_deref()
                        .unwrap_or("chatcmpl-local-stream"),
                    "object": "chat.completion.chunk",
                    "created": openai_responses_current_timestamp(),
                    "model": self.model.as_deref().unwrap_or("unknown"),
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "annotations": annotations,
                        },
                        "finish_reason": Value::Null
                    }]
                }))?);
                Ok(out)
            }
            CanonicalStreamEvent::ReasoningSignature(_) => Ok(Vec::new()),
            CanonicalStreamEvent::TextSignature(signature) => {
                let Some(detail) =
                    crate::provider_compat::gemini_signature::text_reference_detail(&signature, 0)
                else {
                    return Ok(Vec::new());
                };
                let mut out = self.ensure_started()?;
                out.extend(self.encode_chunk(json!({"id":self.response_id.as_deref().unwrap_or("chatcmpl-local-stream"), "object":"chat.completion.chunk", "created":openai_responses_current_timestamp(), "model":self.model.as_deref().unwrap_or("unknown"), "choices":[{"index":0,"delta":{"reasoning_details":[detail]},"finish_reason":null}]}))?);
                Ok(out)
            }
            CanonicalStreamEvent::AudioOutput { audio, .. } => {
                let mut out = self.ensure_started()?;
                out.extend(self.encode_chunk(json!({
                    "id":self.response_id.as_deref().unwrap_or("chatcmpl-local-stream"),
                    "object":"chat.completion.chunk", "created":openai_responses_current_timestamp(), "model":self.model.as_deref().unwrap_or("unknown"),
                    "choices":[{"index":0,"delta":{"audio":audio},"finish_reason":Value::Null}],
                }))?);
                Ok(out)
            }
            CanonicalStreamEvent::ContentPart(part) => {
                let placeholder = openai_stream_placeholder_for_content_part(&part);
                let mut out = self.ensure_started()?;
                out.extend(
                    self.encode_chunk(build_openai_chat_chunk(
                        self.response_id
                            .as_deref()
                            .unwrap_or("chatcmpl-local-stream"),
                        self.model.as_deref().unwrap_or("unknown"),
                        placeholder,
                        None,
                        None,
                    ))?,
                );
                Ok(out)
            }
            CanonicalStreamEvent::ImageGenerationCall { item, .. } => {
                let Some(part) = content_part_from_openai_image_generation_item(&item) else {
                    return Ok(Vec::new());
                };
                let placeholder = openai_stream_placeholder_for_content_part(&part);
                let mut out = self.ensure_started()?;
                out.extend(
                    self.encode_chunk(build_openai_chat_chunk(
                        self.response_id
                            .as_deref()
                            .unwrap_or("chatcmpl-local-stream"),
                        self.model.as_deref().unwrap_or("unknown"),
                        placeholder,
                        None,
                        None,
                    ))?,
                );
                Ok(out)
            }
            CanonicalStreamEvent::OpenAiResponsesOutputItem { .. } => {
                Err(AiSurfaceFinalizeError::new(
                    "OpenAI Responses output items cannot be converted losslessly to OpenAI Chat",
                ))
            }
            CanonicalStreamEvent::ToolCallStart {
                index,
                call_id,
                name,
            } => {
                self.pending_reasoning_separator = false;
                let mut out = self.ensure_started()?;
                let chat_index = self.chat_tool_call_index(index);
                self.started_tool_calls.insert(index);
                let mut call = json!({"index":chat_index,"id":call_id,"type":"function","function":{"name":name,"arguments":""}});
                if let Some(signature) = self.pending_tool_signatures.remove(&index) {
                    call["extra_content"] = json!({"google":{"thought_signature":signature}});
                }
                out.extend(
                    self.encode_chunk(build_openai_chat_chunk(
                        self.response_id
                            .as_deref()
                            .unwrap_or("chatcmpl-local-stream"),
                        self.model.as_deref().unwrap_or("unknown"),
                        String::new(),
                        Some(vec![call]),
                        None,
                    ))?,
                );
                Ok(out)
            }
            CanonicalStreamEvent::ToolCallSignature { index, signature } => {
                if !self.started_tool_calls.contains(&index) {
                    if self.pending_tool_signatures.len() < 128 && signature.len() <= 256 * 1024 {
                        self.pending_tool_signatures.insert(index, signature);
                    }
                    return Ok(Vec::new());
                }
                let mut out = self.ensure_started()?;
                let index = self.chat_tool_call_index(index);
                out.extend(self.encode_chunk(json!({"id":self.response_id.as_deref().unwrap_or("chatcmpl-local-stream"), "object":"chat.completion.chunk", "created":openai_responses_current_timestamp(), "model":self.model.as_deref().unwrap_or("unknown"), "choices":[{"index":0,"delta":{"tool_calls":[{"index":index,"extra_content":{"google":{"thought_signature":signature}}}]},"finish_reason":null}]}))?);
                Ok(out)
            }
            CanonicalStreamEvent::ToolCallArgumentsDelta { index, arguments } => {
                let mut out = self.ensure_started()?;
                let chat_index = self.chat_tool_call_index(index);
                if !arguments.is_empty() {
                    self.tool_calls_with_arguments.insert(index);
                }
                out.extend(self.encode_chunk(json!({
                    "id": self.response_id
                        .as_deref()
                        .unwrap_or("chatcmpl-local-stream"),
                    "object": "chat.completion.chunk",
                    "created": openai_responses_current_timestamp(),
                    "model": self.model.as_deref().unwrap_or("unknown"),
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": chat_index,
                                "function": {
                                    "arguments": arguments,
                                }
                            }]
                        },
                        "finish_reason": Value::Null
                    }]
                }))?);
                Ok(out)
            }
            CanonicalStreamEvent::ToolResultDelta {
                index: _,
                tool_use_id,
                name,
                content,
            } => {
                let mut out = self.ensure_started()?;
                let mut delta = Map::new();
                delta.insert("role".to_string(), Value::String("tool".to_string()));
                delta.insert("tool_call_id".to_string(), Value::String(tool_use_id));
                if let Some(name) = name.filter(|value| !value.trim().is_empty()) {
                    delta.insert("name".to_string(), Value::String(name));
                }
                delta.insert("content".to_string(), Value::String(content));
                out.extend(self.encode_chunk(json!({
                    "id": self.response_id
                        .as_deref()
                        .unwrap_or("chatcmpl-local-stream"),
                    "object": "chat.completion.chunk",
                    "created": openai_responses_current_timestamp(),
                    "model": self.model.as_deref().unwrap_or("unknown"),
                    "choices": [{
                        "index": 0,
                        "delta": Value::Object(delta),
                        "finish_reason": Value::Null
                    }]
                }))?);
                Ok(out)
            }
            CanonicalStreamEvent::ToolResultSnapshot { block, .. } => {
                let crate::protocol::canonical::CanonicalContentBlock::ToolResult {
                    tool_use_id,
                    name,
                    output,
                    content_text,
                    is_error,
                    extensions,
                } = *block
                else {
                    return Err(AiSurfaceFinalizeError::new(
                        "invalid typed tool result snapshot",
                    ));
                };
                let blocks = crate::protocol::canonical::canonical_tool_result_content_blocks(
                    output.as_ref(),
                    content_text.as_deref(),
                    &extensions,
                )
                .ok_or_else(|| AiSurfaceFinalizeError::new("invalid typed tool result content"))?;
                if blocks.iter().any(|block| {
                    !matches!(
                        block,
                        crate::protocol::canonical::CanonicalContentBlock::Text { .. }
                    )
                }) {
                    return Err(AiSurfaceFinalizeError::new(
                        "Chat streaming tool results cannot represent native media",
                    ));
                }
                let (content, extra) =
                    crate::formats::openai::responses::request::responses_tool_result_payload(
                        output.as_ref(),
                        content_text.as_deref(),
                        is_error,
                        &extensions,
                    )
                    .ok_or_else(|| {
                        AiSurfaceFinalizeError::new("Chat cannot represent this tool result")
                    })?;
                let content = content
                    .as_str()
                    .filter(|_| extra.is_empty())
                    .ok_or_else(|| {
                        AiSurfaceFinalizeError::new("Chat streaming tool results require text")
                    })?
                    .to_owned();
                self.emit(CanonicalStreamFrame {
                    id: frame.id,
                    model: frame.model,
                    event: CanonicalStreamEvent::ToolResultDelta {
                        index: 0,
                        tool_use_id,
                        name,
                        content,
                    },
                })
            }
            CanonicalStreamEvent::UnknownEvent(payload)
                if openai_stream_terminal_error_body(&payload).is_some() =>
            {
                self.finished = true;
                let error_body = openai_stream_terminal_error_body(&payload).unwrap_or(payload);
                encode_json_sse(None, &error_body)
            }
            CanonicalStreamEvent::UnknownEvent(_) => Ok(Vec::new()),
            CanonicalStreamEvent::Finish {
                finish_reason,
                usage,
            } => {
                if self.finished {
                    return Ok(Vec::new());
                }
                self.pending_reasoning_separator = false;
                let mut out = self.ensure_started()?;
                let zero_arg_tools: Vec<usize> = self
                    .started_tool_calls
                    .iter()
                    .copied()
                    .filter(|index| !self.tool_calls_with_arguments.contains(index))
                    .collect();
                for index in zero_arg_tools {
                    let chat_index = self.chat_tool_call_index(index);
                    self.tool_calls_with_arguments.insert(index);
                    out.extend(self.encode_chunk(json!({
                        "id": self.response_id
                            .as_deref()
                            .unwrap_or("chatcmpl-local-stream"),
                        "object": "chat.completion.chunk",
                        "created": openai_responses_current_timestamp(),
                        "model": self.model.as_deref().unwrap_or("unknown"),
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": chat_index,
                                    "function": {
                                        "arguments": "{}",
                                    }
                                }]
                            },
                            "finish_reason": Value::Null
                        }]
                    }))?);
                }
                let effective_finish_reason = if !self.started_tool_calls.is_empty()
                    && matches!(finish_reason.as_deref(), None | Some("stop"))
                {
                    Some("tool_calls")
                } else {
                    finish_reason.as_deref()
                };
                out.extend(
                    self.encode_chunk(build_openai_chat_finish_chunk(
                        self.response_id
                            .as_deref()
                            .unwrap_or("chatcmpl-local-stream"),
                        self.model.as_deref().unwrap_or("unknown"),
                        effective_finish_reason,
                    ))?,
                );
                if let Some(usage) = usage {
                    out.extend(
                        self.encode_chunk(build_openai_chat_usage_chunk_from_usage(
                            self.response_id
                                .as_deref()
                                .unwrap_or("chatcmpl-local-stream"),
                            self.model.as_deref().unwrap_or("unknown"),
                            &usage,
                        ))?,
                    );
                }
                out.extend(encode_done_sse());
                self.finished = true;
                Ok(out)
            }
        }
    }

    pub fn finish(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if !self.started || self.finished {
            return Ok(Vec::new());
        }
        self.pending_reasoning_separator = false;
        let mut bytes = Vec::new();
        let zero_arg_tools: Vec<usize> = self
            .started_tool_calls
            .iter()
            .copied()
            .filter(|index| !self.tool_calls_with_arguments.contains(index))
            .collect();
        for index in zero_arg_tools {
            let chat_index = self.chat_tool_call_index(index);
            self.tool_calls_with_arguments.insert(index);
            bytes.extend(self.encode_chunk(json!({
                "id": self.response_id
                    .as_deref()
                    .unwrap_or("chatcmpl-local-stream"),
                "object": "chat.completion.chunk",
                "created": openai_responses_current_timestamp(),
                "model": self.model.as_deref().unwrap_or("unknown"),
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": chat_index,
                            "function": {
                                "arguments": "{}",
                            }
                        }]
                    },
                    "finish_reason": Value::Null
                }]
            }))?);
        }
        let fallback_reason = if !self.started_tool_calls.is_empty() {
            Some("tool_calls")
        } else {
            Some("stop")
        };
        bytes.extend(
            self.encode_chunk(build_openai_chat_finish_chunk(
                self.response_id
                    .as_deref()
                    .unwrap_or("chatcmpl-local-stream"),
                self.model.as_deref().unwrap_or("unknown"),
                fallback_reason,
            ))?,
        );
        self.finished = true;
        bytes.extend(encode_done_sse());
        Ok(bytes)
    }
}

impl OpenAIResponsesClientEmitter {
    pub(crate) fn with_report_context(report_context: &Value) -> Self {
        Self {
            strict_format_conversion: strict_format_conversion(report_context).unwrap_or(false),
            namespace_tool_aliases: NamespaceToolAliases::from_report_context(report_context),
            ..Self::default()
        }
    }

    pub(crate) fn set_actual_service_tier(&mut self, value: Option<&str>) {
        if value.is_some_and(|value| {
            self.actual_service_tier
                .as_deref()
                .is_some_and(|current| current.eq_ignore_ascii_case(value.trim()))
        }) {
            return;
        }
        if let Some(value) = normalize_openai_service_tier(value) {
            self.actual_service_tier = Some(value);
        }
    }

    fn response_id(&self) -> &str {
        self.response_id.as_deref().unwrap_or("resp-local-stream")
    }

    pub(crate) fn completed_response_for_history(&self) -> Option<&Value> {
        self.completed_history_response.as_ref()
    }

    fn model(&self) -> &str {
        self.model.as_deref().unwrap_or("unknown")
    }

    fn message_item_id(&self) -> String {
        self.message_item_id
            .clone()
            .unwrap_or_else(|| openai_responses_message_item_id(self.response_id(), 0))
    }

    fn reasoning_item_id(&self) -> String {
        self.reasoning_item_id
            .clone()
            .unwrap_or_else(|| openai_responses_synthetic_reasoning_item_id(self.response_id(), 0))
    }

    fn tool_call_item_id(&self, index: usize) -> String {
        if let Some(item_id) = self
            .tool_calls
            .get(&index)
            .and_then(|state| state.item_id.as_ref())
        {
            return item_id.clone();
        }
        format!(
            "fc_{}_{}",
            self.response_id().trim_start_matches("resp_"),
            index
        )
    }

    fn ensure_tool_call_item_id(&mut self, index: usize) -> String {
        if let Some(item_id) = self
            .tool_calls
            .get(&index)
            .and_then(|state| state.item_id.as_ref())
        {
            return item_id.clone();
        }
        let item_id = format!(
            "fc_{}_{}",
            self.response_id().trim_start_matches("resp_"),
            index
        );
        self.tool_calls.entry(index).or_default().item_id = Some(item_id.clone());
        item_id
    }

    fn in_progress_response(&self) -> Value {
        let mut response = json!({
            "id": self.response_id(),
            "object": "response",
            "model": self.model(),
            "status": "in_progress",
            "output": [],
        });
        if let (Some(created_at), Some(response_object)) =
            (self.created_at, response.as_object_mut())
        {
            response_object.insert("created_at".to_string(), Value::from(created_at));
        }
        if let (Some(service_tier), Some(response_object)) =
            (self.actual_service_tier.as_ref(), response.as_object_mut())
        {
            response_object.insert(
                "service_tier".to_string(),
                Value::String(service_tier.clone()),
            );
        }
        response
    }

    fn ensure_created_at(&mut self) -> i64 {
        if let Some(created_at) = self.created_at {
            return created_at;
        }
        let created_at = openai_responses_current_timestamp();
        self.created_at = Some(created_at);
        created_at
    }

    fn allocate_output_index(&mut self) -> usize {
        let output_index = self.next_output_index;
        self.next_output_index += 1;
        output_index
    }

    fn next_sequence_number(&mut self) -> u64 {
        self.sequence_number += 1;
        self.sequence_number
    }

    fn encode_response_event(
        &mut self,
        event: &str,
        mut payload: Value,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if let Some(object) = payload.as_object_mut() {
            object.insert(
                "sequence_number".to_string(),
                Value::from(self.next_sequence_number()),
            );
        }
        encode_json_sse(Some(event), &payload)
    }

    fn update_identity(&mut self, frame: &CanonicalStreamFrame) {
        self.response_id = Some(frame.id.clone().replace("chatcmpl", "resp"));
        self.model = Some(frame.model.clone());
    }

    fn ensure_started(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if self.started {
            return Ok(Vec::new());
        }
        self.ensure_created_at();
        self.started = true;
        let mut out = self.encode_response_event(
            "response.created",
            json!({
                "type": "response.created",
                "response": self.in_progress_response(),
            }),
        )?;
        out.extend(self.encode_response_event(
            "response.in_progress",
            json!({
                "type": "response.in_progress",
                "response": self.in_progress_response(),
            }),
        )?);
        Ok(out)
    }

    fn ensure_reasoning_output_index(&mut self) -> usize {
        if let Some(output_index) = self.reasoning_output_index {
            return output_index;
        }
        let output_index = self.allocate_output_index();
        self.reasoning_output_index = Some(output_index);
        output_index
    }

    fn current_reasoning_summary_index(&self) -> usize {
        self.reasoning_summary_parts.len()
    }

    fn reasoning_texts(&self) -> Vec<String> {
        if self.reasoning_summary_parts.is_empty() {
            if self.reasoning.trim().is_empty() {
                Vec::new()
            } else {
                vec![self.reasoning.clone()]
            }
        } else {
            self.reasoning_summary_parts.clone()
        }
    }

    fn reasoning_item_value(&self) -> Value {
        let content = openai_responses_reasoning_text_parts(self.reasoning_texts());
        json!({
            "type": "reasoning",
            "id": self.reasoning_item_id(),
            "status": "completed",
            // Raw thinking goes on `content` only. Mirroring it onto `summary`
            // makes Codex (which renders both channels) print it twice.
            "summary": [],
            "content": content,
        })
    }

    fn encode_reasoning_text_delta(
        &mut self,
        text: &str,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let item_id = self.reasoning_item_id();
        let output_index = self.reasoning_output_index.unwrap_or(0);
        let part_index = self.current_reasoning_summary_index();
        self.encode_response_event(
            "response.reasoning_text.delta",
            json!({
                "type": "response.reasoning_text.delta",
                "response_id": self.response_id(),
                "item_id": item_id,
                "output_index": output_index,
                "content_index": part_index,
                "delta": text,
            }),
        )
    }

    fn encode_reasoning_text_done_events(
        &mut self,
        item_id: &str,
        output_index: usize,
        part_index: usize,
        part_text: &str,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        self.encode_response_event(
            "response.reasoning_text.done",
            json!({
                "type": "response.reasoning_text.done",
                "response_id": self.response_id(),
                "item_id": item_id,
                "output_index": output_index,
                "content_index": part_index,
                "text": part_text,
            }),
        )
    }

    fn ensure_message_output_index(&mut self) -> usize {
        if let Some(output_index) = self.message_output_index {
            return output_index;
        }
        let output_index = self.allocate_output_index();
        self.message_output_index = Some(output_index);
        output_index
    }

    fn ensure_tool_output_index(&mut self, index: usize) -> usize {
        if let Some(output_index) = self
            .tool_calls
            .get(&index)
            .and_then(|state| state.output_index)
        {
            return output_index;
        }
        let output_index = self.allocate_output_index();
        self.tool_calls.entry(index).or_default().output_index = Some(output_index);
        output_index
    }

    fn ensure_tool_result_output_index(&mut self, index: usize) -> usize {
        if let Some(output_index) = self
            .tool_results
            .get(&index)
            .and_then(|state| state.output_index)
        {
            return output_index;
        }
        let output_index = self.allocate_output_index();
        self.tool_results.entry(index).or_default().output_index = Some(output_index);
        output_index
    }

    fn ensure_image_generation_output_index(&mut self, index: usize) -> usize {
        self.next_output_index = self.next_output_index.max(index.saturating_add(1));
        index
    }

    fn ensure_reasoning_item_started(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = self.ensure_started()?;
        if self.text_item_started && !self.text_item_finished {
            out.extend(self.finish_text_item()?);
        }
        if self.reasoning_item_started && self.reasoning_item_finished {
            if let Some(prev_idx) = self.reasoning_output_index.take() {
                if !self.reasoning_texts().is_empty() {
                    self.completed_output_items
                        .push((prev_idx, self.reasoning_item_value()));
                }
            }
            self.reasoning_item_started = false;
            self.reasoning_item_finished = false;
            self.reasoning_part_started = false;
            self.reasoning.clear();
            self.reasoning_part.clear();
            self.reasoning_summary_parts.clear();
            self.reasoning_item_id = None;
        }
        let output_index = self.ensure_reasoning_output_index();
        if self.reasoning_item_id.is_none() {
            self.reasoning_item_id = Some(openai_responses_synthetic_reasoning_item_id(
                self.response_id(),
                output_index,
            ));
        }
        let item_id = self.reasoning_item_id();
        if !self.reasoning_item_started {
            out.extend(self.encode_response_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "response_id": self.response_id(),
                    "output_index": output_index,
                    "item": {
                        "type": "reasoning",
                        "id": item_id.clone(),
                        "summary": [],
                        "content": [],
                    }
                }),
            )?);
            self.reasoning_item_started = true;
        }
        if !self.reasoning_part_started {
            self.reasoning_part_started = true;
        }
        Ok(out)
    }

    fn ensure_text_item_started(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = self.ensure_started()?;
        if self.reasoning_item_started && !self.reasoning_item_finished {
            out.extend(self.finish_reasoning_item()?);
        }
        if self.text_item_started && self.text_item_finished {
            if let Some(prev_idx) = self.message_output_index.take() {
                self.completed_output_items.push((
                    prev_idx,
                    json!({
                        "type": "message",
                        "id": self.message_item_id(),
                        "role": "assistant",
                        "status": "completed",
                        "content": [{
                            "type": "output_text",
                            "text": self.text.as_str(),
                            "annotations": self.annotations.as_slice(),
                        }],
                    }),
                ));
            }
            self.text_item_started = false;
            self.text_item_finished = false;
            self.text_part_started = false;
            self.text.clear();
            self.annotations.clear();
            self.message_item_id = None;
        }
        let output_index = self.ensure_message_output_index();
        if self.message_item_id.is_none() {
            let ordinal = if self.completed_output_items.is_empty() {
                0
            } else {
                output_index
            };
            self.message_item_id = Some(openai_responses_message_item_id(
                self.response_id(),
                ordinal,
            ));
        }
        let item_id = self.message_item_id();
        if !self.text_item_started {
            out.extend(self.encode_response_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "response_id": self.response_id(),
                    "output_index": output_index,
                    "item": {
                        "type": "message",
                        "id": item_id.clone(),
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    }
                }),
            )?);
            self.text_item_started = true;
        }
        if !self.text_part_started {
            out.extend(self.encode_response_event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "response_id": self.response_id(),
                    "output_index": output_index,
                    "item_id": item_id,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": "",
                        "annotations": [],
                    }
                }),
            )?);
            self.text_part_started = true;
        }
        Ok(out)
    }

    fn ensure_refusal_item_started(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = self.ensure_started()?;
        if self.refusal_output_index.is_some() {
            return Ok(out);
        }
        let index = self.next_output_index;
        self.next_output_index += 1;
        self.refusal_output_index = Some(index);
        let item_id = format!(
            "{}_refusal",
            openai_responses_message_item_id(self.response_id(), index)
        );
        self.refusal_item_id = Some(item_id.clone());
        out.extend(self.encode_response_event("response.output_item.added",json!({"type":"response.output_item.added","response_id":self.response_id(),
            "output_index":index,"item":{"id":item_id,"type":"message","role":"assistant","status":"in_progress","content":[]}}))?);
        out.extend(self.encode_response_event("response.content_part.added",json!({"type":"response.content_part.added","response_id":self.response_id(),
            "output_index":index,"item_id":self.refusal_item_id,"content_index":0,"part":{"type":"refusal","refusal":""}}))?);
        Ok(out)
    }

    fn refusal_item(&self) -> Value {
        json!({"id":self.refusal_item_id,"type":"message","role":"assistant","status":"completed","content":[{"type":"refusal","refusal":self.refusal}]})
    }

    fn finish_refusal_item(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let Some(index) = self.refusal_output_index else {
            return Ok(Vec::new());
        };
        let mut out=self.encode_response_event("response.refusal.done",json!({"type":"response.refusal.done","response_id":self.response_id(),
            "output_index":index,"item_id":self.refusal_item_id,"content_index":0,"refusal":self.refusal}))?;
        out.extend(self.encode_response_event("response.content_part.done",json!({"type":"response.content_part.done","response_id":self.response_id(),
            "output_index":index,"item_id":self.refusal_item_id,"content_index":0,"part":{"type":"refusal","refusal":self.refusal}}))?);
        out.extend(self.encode_response_event(
            "response.output_item.done",
            json!({"type":"response.output_item.done","response_id":self.response_id(),
            "output_index":index,"item":self.refusal_item()}),
        )?);
        Ok(out)
    }

    fn finish_text_item(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if !self.text_item_started || self.text_item_finished {
            return Ok(Vec::new());
        }
        self.text_item_finished = true;
        let item_id = self.message_item_id();
        let output_index = self.message_output_index.unwrap_or(0);
        let mut out = Vec::new();
        if self.text_part_started {
            out.extend(self.encode_response_event(
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "response_id": self.response_id(),
                    "output_index": output_index,
                    "item_id": item_id.clone(),
                    "content_index": 0,
                    "text": self.text.as_str(),
                }),
            )?);
            out.extend(self.encode_response_event(
                "response.content_part.done",
                json!({
                    "type": "response.content_part.done",
                    "response_id": self.response_id(),
                    "output_index": output_index,
                    "item_id": item_id.clone(),
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": self.text.as_str(),
                        "annotations": self.annotations.as_slice(),
                    }
                }),
            )?);
        }
        out.extend(self.encode_response_event(
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "response_id": self.response_id(),
                "output_index": output_index,
                "item": {
                    "type": "message",
                    "id": item_id,
                    "status": "completed",
                    "role": "assistant",
                    "content": [{
                        "type": "output_text",
                        "text": self.text.as_str(),
                        "annotations": self.annotations.as_slice(),
                    }],
                }
            }),
        )?);
        Ok(out)
    }

    fn finish_reasoning_item(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if !self.reasoning_item_started || self.reasoning_item_finished {
            return Ok(Vec::new());
        }
        self.reasoning_item_finished = true;
        let output_index = self.reasoning_output_index.unwrap_or(0);
        let item_id = self.reasoning_item_id();
        let mut out = Vec::new();
        if self.reasoning_part_started {
            let summary_index = self.current_reasoning_summary_index();
            let part_text = self.reasoning_part.clone();
            out.extend(self.encode_reasoning_text_done_events(
                &item_id,
                output_index,
                summary_index,
                part_text.as_str(),
            )?);
            self.reasoning_summary_parts.push(part_text);
            self.reasoning_part.clear();
            self.reasoning_part_started = false;
        }
        out.extend(self.encode_response_event(
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "response_id": self.response_id(),
                "output_index": output_index,
                "item": self.reasoning_item_value(),
            }),
        )?);
        Ok(out)
    }

    fn finish_tool_items(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = Vec::new();
        let indices = self.tool_calls.keys().copied().collect::<Vec<_>>();
        for index in indices {
            let output_index = self.ensure_tool_output_index(index);
            let tool = self.tool_calls.get_mut(&index).expect("known tool index");
            if tool.wrapped_custom {
                // Chat may split JSON escape sequences between argument fragments.
                tool.custom_input = Some(
                    crate::formats::openai::namespace::wrapped_custom_input(&tool.arguments)
                        .ok_or_else(|| {
                            AiSurfaceFinalizeError::new(
                                "custom tool arguments require a string input",
                            )
                        })?,
                );
            }
            let state = self.tool_calls.get(&index).cloned().unwrap_or_default();
            let call_id = if state.call_id.is_empty() {
                build_generated_tool_call_id(index)
            } else {
                state.call_id.clone()
            };
            let item_id = self.tool_call_item_id(index);
            let name = if state.name.is_empty() {
                "unknown".to_string()
            } else {
                state.name.clone()
            };
            if state.web_search {
                out.extend(self.encode_response_event(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "response_id": self.response_id(),
                        "output_index": output_index,
                        "item": {
                            "type": "web_search_call",
                            "id": item_id,
                            "status": "completed",
                            "action": {
                                "type": "search",
                                "query": web_search_query_from_arguments(&state.arguments),
                            },
                        }
                    }),
                )?);
                continue;
            }
            if let Some(input) = &state.custom_input {
                if !input.starts_with(&state.custom_input_emitted) {
                    return Err(AiSurfaceFinalizeError::new(
                        "custom tool input disagrees with streamed fragments",
                    ));
                }
                for (event, field) in [
                    ("response.custom_tool_call_input.delta", "delta"),
                    ("response.custom_tool_call_input.done", "input"),
                ] {
                    let text = if field == "delta" {
                        &input[state.custom_input_emitted.len()..]
                    } else {
                        input.as_str()
                    };
                    if field == "delta" && text.is_empty() {
                        continue;
                    }
                    out.extend(self.encode_response_event(event, json!({
                        "type": event, "response_id": self.response_id(), "output_index": output_index,
                        "item_id": item_id, "call_id": call_id, (field): text,
                    }))?);
                }
            } else {
                out.extend(self.encode_response_event(
                    "response.function_call_arguments.done",
                    json!({
                        "type": "response.function_call_arguments.done",
                        "response_id": self.response_id(),
                        "output_index": output_index,
                        "item_id": item_id.clone(),
                        "call_id": call_id.clone(),
                        "name": name,
                        "arguments": state.completed_arguments(),
                    }),
                )?);
            }
            let completed_item = state.call_item(&item_id, &call_id, true);
            out.extend(self.encode_response_event(
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "response_id": self.response_id(),
                    "output_index": output_index,
                    "item": completed_item,
                }),
            )?);
        }
        Ok(out)
    }

    fn finish_tool_result_items(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = Vec::new();
        let indices = self.tool_results.keys().copied().collect::<Vec<_>>();
        for index in indices {
            let output_index = self.ensure_tool_result_output_index(index);
            let state = self.tool_results.get(&index).cloned().unwrap_or_default();
            if let Some(item) = state.snapshot {
                out.extend(self.encode_response_event(
                    "response.output_item.done",
                    json!({
                        "type":"response.output_item.done","response_id":self.response_id(),
                        "output_index":output_index,"item":item,
                    }),
                )?);
                continue;
            }
            let item_id = if state.tool_use_id.is_empty() {
                build_generated_tool_call_id(index)
            } else {
                state.tool_use_id.clone()
            };
            let mut item = Map::new();
            item.insert(
                "type".to_string(),
                Value::String("function_call_output".to_string()),
            );
            item.insert("id".to_string(), Value::String(format!("{item_id}_output")));
            item.insert("call_id".to_string(), Value::String(item_id));
            if let Some(name) = state
                .name
                .as_ref()
                .filter(|value| !value.trim().is_empty())
                .cloned()
            {
                item.insert("name".to_string(), Value::String(name));
            }
            item.insert("output".to_string(), Value::String(state.content.clone()));
            out.extend(self.encode_response_event(
                "response.output_item.done",
                json!({
                    "type": "response.output_item.done",
                    "response_id": self.response_id(),
                    "output_index": output_index,
                    "item": Value::Object(item),
                }),
            )?);
        }
        Ok(out)
    }

    fn emit_image_generation_call_item(
        &mut self,
        index: usize,
        item: Value,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = self.ensure_started()?;
        let output_index = self.ensure_image_generation_output_index(index);
        let mut item = item.as_object().cloned().unwrap_or_default();
        item.insert(
            "type".to_string(),
            Value::String("image_generation_call".to_string()),
        );
        if !item.contains_key("id") {
            item.insert(
                "id".to_string(),
                Value::String(format!("{}_ig_{}", self.response_id(), output_index)),
            );
        }
        if !item.contains_key("status") {
            item.insert("status".to_string(), Value::String("completed".to_string()));
        }
        let item = Value::Object(item);
        self.image_generation_items
            .insert(output_index, item.clone());
        out.extend(self.encode_response_event(
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "response_id": self.response_id(),
                "output_index": output_index,
                "item": item,
            }),
        )?);
        Ok(out)
    }

    fn terminal_response(
        &self,
        usage: CanonicalUsage,
        status: &str,
        incomplete_reason: Option<&str>,
    ) -> Value {
        let mut ordered_output = self.completed_output_items.clone();
        if !self.reasoning_texts().is_empty() {
            ordered_output.push((
                self.reasoning_output_index.unwrap_or(0),
                self.reasoning_item_value(),
            ));
        }
        if self.text_item_started || !self.text.is_empty() {
            ordered_output.push((
                self.message_output_index.unwrap_or(0),
                json!({
                    "type": "message",
                    "id": self.message_item_id(),
                    "role": "assistant",
                    "status": "completed",
                    "content": [{
                        "type": "output_text",
                        "text": self.text.as_str(),
                        "annotations": self.annotations.as_slice(),
                    }],
                }),
            ));
        }
        if let Some(index) = self.refusal_output_index {
            ordered_output.push((index, self.refusal_item()));
        }
        for (index, state) in &self.tool_calls {
            if let (Some(output_index), Some(carrier)) = (
                state.thought_signature_output_index,
                state.thought_signature_carrier.as_ref(),
            ) {
                ordered_output.push((
                    output_index,
                    json!({
                        "type": "reasoning",
                        "id": openai_responses_synthetic_reasoning_item_id(
                            self.response_id(),
                            output_index,
                        ),
                        "status": "completed",
                        "encrypted_content": carrier,
                        "summary": [],
                    }),
                ));
            }
            if let Some(output_index) = state.output_index {
                let call_id = if state.call_id.is_empty() {
                    build_generated_tool_call_id(*index)
                } else {
                    state.call_id.clone()
                };
                let item_id = self.tool_call_item_id(*index);
                if state.web_search {
                    ordered_output.push((
                        output_index,
                        json!({
                            "type": "web_search_call",
                            "id": item_id,
                            "status": "completed",
                            "action": {
                                "type": "search",
                                "query": web_search_query_from_arguments(&state.arguments),
                            },
                        }),
                    ));
                    continue;
                }
                let item = state.call_item(&item_id, &call_id, true);
                ordered_output.push((output_index, item));
            }
        }
        for (index, state) in &self.tool_results {
            if let Some(output_index) = state.output_index {
                if let Some(item) = &state.snapshot {
                    ordered_output.push((output_index, item.clone()));
                    continue;
                }
                let item_id = if state.tool_use_id.is_empty() {
                    build_generated_tool_call_id(*index)
                } else {
                    state.tool_use_id.clone()
                };
                let mut item = Map::new();
                item.insert(
                    "type".to_string(),
                    Value::String("function_call_output".to_string()),
                );
                item.insert("id".to_string(), Value::String(format!("{item_id}_output")));
                item.insert("call_id".to_string(), Value::String(item_id));
                if let Some(name) = state
                    .name
                    .as_ref()
                    .filter(|value| !value.trim().is_empty())
                    .cloned()
                {
                    item.insert("name".to_string(), Value::String(name));
                }
                item.insert("output".to_string(), Value::String(state.content.clone()));
                ordered_output.push((output_index, Value::Object(item)));
            }
        }
        for (output_index, item) in &self.image_generation_items {
            ordered_output.push((*output_index, item.clone()));
        }
        for (output_index, item) in &self.opaque_output_items {
            ordered_output.push((*output_index, item.clone()));
        }
        ordered_output.sort_by_key(|(output_index, _)| *output_index);

        let mut response = json!({
            "id": self.response_id(),
            "object": "response",
            "status": status,
            "model": self.model(),
            "output": ordered_output
                .into_iter()
                .map(|(_, item)| item)
                .collect::<Vec<_>>(),
            "usage": openai_responses_usage_from_usage(&usage),
        });
        if let Some(reason) = incomplete_reason {
            response["incomplete_details"] = json!({ "reason": reason });
        }
        if let Some(response_object) = response.as_object_mut() {
            if let Some(created_at) = self.created_at {
                response_object.insert("created_at".to_string(), Value::from(created_at));
            }
            ensure_modern_openai_responses_response_fields(response_object);
            if let Some(service_tier) = self.actual_service_tier.as_ref() {
                response_object.insert(
                    "service_tier".to_string(),
                    Value::String(service_tier.clone()),
                );
            }
        }
        response
    }

    fn completed_response(&self, usage: CanonicalUsage) -> Value {
        self.terminal_response(usage, "completed", None)
    }

    fn incomplete_response(&self, usage: CanonicalUsage, reason: &str) -> Value {
        self.terminal_response(usage, "incomplete", Some(reason))
    }

    pub(crate) fn finish_with_authoritative_response_event(
        &mut self,
        response: Value,
        event_type: &'static str,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if self.finished {
            return Ok(Vec::new());
        }
        if !matches!(
            event_type,
            "response.completed" | "response.incomplete" | "response.failed"
        ) {
            return Err(AiSurfaceFinalizeError::new(format!(
                "unsupported authoritative OpenAI Responses terminal event: {event_type}"
            )));
        }
        let response_object = response.as_object().ok_or_else(|| {
            AiSurfaceFinalizeError::new(
                "authoritative OpenAI Responses terminal payload must be an object",
            )
        })?;
        self.set_actual_service_tier(response_object.get("service_tier").and_then(Value::as_str));
        if let Some(response_id) = response_object
            .get("id")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            self.response_id = Some(response_id.to_string());
        }
        if let Some(model) = response_object
            .get("model")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
        {
            self.model = Some(model.to_string());
        }
        if let Some(created_at) = response_object.get("created_at").and_then(Value::as_i64) {
            self.created_at = Some(created_at);
        }

        let mut out = self.ensure_started()?;
        out.extend(self.finish_reasoning_item()?);
        out.extend(self.finish_text_item()?);
        out.extend(self.finish_refusal_item()?);
        out.extend(self.finish_tool_items()?);
        out.extend(self.finish_tool_result_items()?);
        if event_type == "response.completed" {
            self.completed_history_response = Some(response.clone());
        }
        out.extend(self.encode_response_event(
            event_type,
            json!({
                "type": event_type,
                "response": response,
            }),
        )?);
        self.finished = true;
        Ok(out)
    }

    pub fn emit(&mut self, frame: CanonicalStreamFrame) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        self.update_identity(&frame);
        match frame.event {
            CanonicalStreamEvent::Start => self.ensure_started(),
            CanonicalStreamEvent::RefusalDelta(text) => {
                let mut out = self.ensure_refusal_item_started()?;
                self.refusal.push_str(&text);
                out.extend(self.encode_response_event("response.refusal.delta",json!({"type":"response.refusal.delta","response_id":self.response_id(),
                    "output_index":self.refusal_output_index,"item_id":self.refusal_item_id,"content_index":0,"delta":text}))?);
                Ok(out)
            }
            CanonicalStreamEvent::TextDelta(text) => {
                let mut out = self.ensure_text_item_started()?;
                self.text.push_str(&text);
                out.extend(self.encode_response_event(
                    "response.output_text.delta",
                    json!({
                        "type": "response.output_text.delta",
                        "response_id": self.response_id(),
                        "output_index": self.message_output_index.unwrap_or(0),
                        "item_id": self.message_item_id(),
                        "content_index": 0,
                        "delta": text,
                    }),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::ReasoningDelta(text) => {
                let mut out = self.ensure_reasoning_item_started()?;
                self.reasoning.push_str(&text);
                self.reasoning_part.push_str(&text);
                out.extend(self.encode_reasoning_text_delta(&text)?);
                Ok(out)
            }
            CanonicalStreamEvent::ClaudeCitation { .. } => {
                if self.strict_format_conversion {
                    Err(AiSurfaceFinalizeError::new(
                        "native Claude citation locations and sealed pointers cannot be represented in Responses annotations",
                    ))
                } else {
                    Ok(Vec::new())
                }
            }
            CanonicalStreamEvent::Citations(citations) => {
                let annotations = canonical_citations_to_openai_annotations(&citations);
                if annotations.iter().any(|annotation| {
                    !crate::formats::shared::citations::openai_url_annotation_has_span(
                        annotation, None,
                    )
                }) {
                    return Err(AiSurfaceFinalizeError::new(
                        "Responses URL citations require a reliable answer span",
                    ));
                }
                if annotations.is_empty() {
                    return Ok(Vec::new());
                }
                // The text item has to exist before an annotation can point at
                // it, and the annotations are also kept on the item itself so
                // clients that only read `response.completed` still see them.
                let mut out = self.ensure_text_item_started()?;
                let item_id = self.message_item_id();
                let output_index = self.message_output_index.unwrap_or(0);
                for annotation in annotations {
                    let annotation_index = self.annotations.len();
                    self.annotations.push(annotation.clone());
                    out.extend(self.encode_response_event(
                        "response.output_text.annotation.added",
                        json!({
                            "type": "response.output_text.annotation.added",
                            "response_id": self.response_id(),
                            "output_index": output_index,
                            "item_id": item_id,
                            "content_index": 0,
                            "annotation_index": annotation_index,
                            "annotation": annotation,
                        }),
                    )?);
                }
                Ok(out)
            }
            CanonicalStreamEvent::ReasoningSummaryDone => {
                // Close the current reasoning part and reset state so the next
                // ReasoningDelta starts a fresh part within the same item.
                if !self.reasoning_item_started || !self.reasoning_part_started {
                    return Ok(Vec::new());
                }
                let output_index = self.reasoning_output_index.unwrap_or(0);
                let item_id = self.reasoning_item_id();
                let summary_index = self.current_reasoning_summary_index();
                let part_text = self.reasoning_part.clone();
                let out = self.encode_reasoning_text_done_events(
                    &item_id,
                    output_index,
                    summary_index,
                    part_text.as_str(),
                )?;
                self.reasoning_summary_parts.push(part_text);
                self.reasoning_part.clear();
                self.reasoning_part_started = false;
                Ok(out)
            }
            CanonicalStreamEvent::ReasoningSignature(_)
            | CanonicalStreamEvent::TextSignature(_) => Ok(Vec::new()),
            CanonicalStreamEvent::AudioOutput { audio, .. } => {
                let object = super::audio::validate_audio(&audio)?;
                let data = object
                    .get("data")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty());
                let transcript = object
                    .get("transcript")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty());
                if data.is_none() {
                    return Err(AiSurfaceFinalizeError::new(
                        "Chat output audio has no transferable audio bytes",
                    ));
                }
                let mut out = self.ensure_started()?;
                if let Some(data) = data {
                    super::audio::decode_audio_data(data)?;
                    out.extend(self.encode_response_event("response.audio.delta",json!({"type":"response.audio.delta","response_id":self.response_id(),"delta":data}))?);
                }
                if let Some(text) = transcript {
                    out.extend(self.encode_response_event("response.audio.transcript.delta",json!({"type":"response.audio.transcript.delta","response_id":self.response_id(),"delta":text}))?);
                    out.extend(self.encode_response_event("response.audio.transcript.done",json!({"type":"response.audio.transcript.done","response_id":self.response_id()}))?);
                }
                out.extend(self.encode_response_event(
                    "response.audio.done",
                    json!({"type":"response.audio.done","response_id":self.response_id()}),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::ContentPart(part) => {
                let placeholder = openai_stream_placeholder_for_content_part(&part);
                let mut out = self.ensure_text_item_started()?;
                self.text.push_str(&placeholder);
                out.extend(self.encode_response_event(
                    "response.output_text.delta",
                    json!({
                        "type": "response.output_text.delta",
                        "response_id": self.response_id(),
                        "output_index": self.message_output_index.unwrap_or(0),
                        "item_id": self.message_item_id(),
                        "content_index": 0,
                        "delta": placeholder,
                    }),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::ImageGenerationCall { index, item } => {
                self.emit_image_generation_call_item(index, item)
            }
            CanonicalStreamEvent::OpenAiResponsesOutputItem {
                output_index,
                item,
                raw_event,
            } => {
                let event_type = raw_event
                    .get("type")
                    .and_then(Value::as_str)
                    .filter(|value| {
                        matches!(
                            *value,
                            "response.output_item.added" | "response.output_item.done"
                        )
                    })
                    .ok_or_else(|| {
                        AiSurfaceFinalizeError::new(
                            "OpenAI Responses output item event must be added or done",
                        )
                    })?
                    .to_string();
                let item_key = item
                    .as_object()
                    .map(OpenAIResponsesProviderState::output_item_key)
                    .unwrap_or_else(|| item.to_string());
                let materialized_output_index = if let Some(output_index) = output_index {
                    self.next_output_index =
                        self.next_output_index.max(output_index.saturating_add(1));
                    self.opaque_output_indexes.insert(item_key, output_index);
                    output_index
                } else if let Some(output_index) = self.opaque_output_indexes.get(&item_key) {
                    *output_index
                } else {
                    let output_index = self.allocate_output_index();
                    self.opaque_output_indexes.insert(item_key, output_index);
                    output_index
                };
                let mut out = self.ensure_started()?;
                if event_type == "response.output_item.done" {
                    self.opaque_output_items
                        .insert(materialized_output_index, item);
                }
                out.extend(encode_json_sse(Some(event_type.as_str()), &raw_event)?);
                Ok(out)
            }
            CanonicalStreamEvent::ToolCallStart {
                index,
                call_id,
                name,
            } => {
                let mut out = self.ensure_started()?;
                if self.reasoning_item_started && !self.reasoning_item_finished {
                    out.extend(self.finish_reasoning_item()?);
                }
                if self.text_item_started && !self.text_item_finished {
                    out.extend(self.finish_text_item()?);
                }
                if self
                    .tool_calls
                    .get(&index)
                    .is_some_and(|state| state.item_started)
                {
                    let state = self.tool_calls.entry(index).or_default();
                    if state.call_id.is_empty() && !call_id.is_empty() {
                        state.call_id = call_id;
                    }
                    if state.name.is_empty() && !name.is_empty() {
                        state.name = name;
                    }
                    return Ok(out);
                }
                let output_index = self.ensure_tool_output_index(index);
                let response_id = self.response_id().to_string();
                let item_id = self.ensure_tool_call_item_id(index);
                let namespaced_tool = self.namespace_tool_aliases.responses_name(&name);
                let emitted_name = namespaced_tool
                    .map(|(_, child_name)| child_name.to_string())
                    .unwrap_or_else(|| name.clone());
                let emitted_namespace = namespaced_tool.map(|(namespace, _)| namespace.to_string());
                let web_search = self
                    .namespace_tool_aliases
                    .emits_hosted_web_search_call(&name);
                let state = self.tool_calls.entry(index).or_default();
                state.call_id = call_id.clone();
                state.name = emitted_name;
                state.namespace = emitted_namespace;
                state.web_search = web_search;
                state.wrapped_custom = self.namespace_tool_aliases.is_wrapped_custom(&name);
                state.item_started = true;
                let item = if state.web_search {
                    json!({
                        "type": "web_search_call",
                        "id": item_id,
                        "status": "in_progress",
                        "action": {
                            "type": "search",
                            "query": "",
                        },
                    })
                } else {
                    state.call_item(&item_id, &call_id, false)
                };
                out.extend(self.encode_response_event(
                    "response.output_item.added",
                    json!({
                        "type": "response.output_item.added",
                        "response_id": response_id,
                        "output_index": output_index,
                        "item": item
                    }),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::ToolCallSignature { index, signature } => {
                let direction = if self
                    .tool_calls
                    .get(&index)
                    .and_then(|state| state.output_index)
                    .is_some()
                {
                    GeminiToolSignatureCarrierDirection::Previous
                } else {
                    GeminiToolSignatureCarrierDirection::Next
                };
                let Some(carrier) =
                    encode_gemini_tool_signature_carrier_with_direction(&signature, direction)
                else {
                    return Ok(Vec::new());
                };
                if self
                    .tool_calls
                    .get(&index)
                    .and_then(|state| state.thought_signature_carrier.as_deref())
                    == Some(carrier.as_str())
                {
                    return Ok(Vec::new());
                }

                let mut out = self.ensure_started()?;
                let output_index = self.allocate_output_index();
                let item = json!({
                    "type": "reasoning",
                    "id": openai_responses_synthetic_reasoning_item_id(
                        self.response_id(),
                        output_index,
                    ),
                    "status": "completed",
                    "encrypted_content": carrier,
                    "summary": [],
                });
                let state = self.tool_calls.entry(index).or_default();
                state.thought_signature_carrier = item
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                state.thought_signature_output_index = Some(output_index);
                out.extend(self.encode_response_event(
                    "response.output_item.added",
                    json!({
                        "type": "response.output_item.added",
                        "response_id": self.response_id(),
                        "output_index": output_index,
                        "item": item,
                    }),
                )?);
                out.extend(self.encode_response_event(
                    "response.output_item.done",
                    json!({
                        "type": "response.output_item.done",
                        "response_id": self.response_id(),
                        "output_index": output_index,
                        "item": item,
                    }),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::ToolCallArgumentsDelta { index, arguments } => {
                let mut out = self.ensure_started()?;
                let output_index = self.ensure_tool_output_index(index);
                let response_id = self.response_id().to_string();
                let item_id = self.ensure_tool_call_item_id(index);
                let needs_added = !self
                    .tool_calls
                    .get(&index)
                    .is_some_and(|state| state.item_started);
                if needs_added {
                    let state = self.tool_calls.entry(index).or_default();
                    let call_id = if state.call_id.is_empty() {
                        build_generated_tool_call_id(index)
                    } else {
                        state.call_id.clone()
                    };
                    state.item_started = true;
                    let item = state.call_item(&item_id, &call_id, false);
                    out.extend(self.encode_response_event(
                        "response.output_item.added",
                        json!({
                            "type": "response.output_item.added",
                            "response_id": response_id,
                            "output_index": output_index,
                            "item": item,
                        }),
                    )?);
                }
                let state = self.tool_calls.entry(index).or_default();
                state.arguments.push_str(&arguments);
                if state.wrapped_custom {
                    let text = state.custom_input_stream.feed(&arguments)?;
                    if text.is_empty() {
                        return Ok(out);
                    }
                    state.custom_input_emitted.push_str(&text);
                    let call_id = if state.call_id.is_empty() {
                        build_generated_tool_call_id(index)
                    } else {
                        state.call_id.clone()
                    };
                    out.extend(self.encode_response_event("response.custom_tool_call_input.delta", json!({
                        "type":"response.custom_tool_call_input.delta", "response_id":response_id,
                        "output_index":output_index, "item_id":item_id, "call_id":call_id, "delta":text,
                    }))?);
                    return Ok(out);
                }
                if state.web_search {
                    return Ok(out);
                }
                let call_id = if state.call_id.is_empty() {
                    build_generated_tool_call_id(index)
                } else {
                    state.call_id.clone()
                };
                out.extend(self.encode_response_event(
                    "response.function_call_arguments.delta",
                    json!({
                        "type": "response.function_call_arguments.delta",
                        "response_id": response_id,
                        "output_index": output_index,
                        "item_id": item_id,
                        "call_id": call_id,
                        "delta": arguments,
                    }),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::ToolResultDelta {
                index,
                tool_use_id,
                name,
                content,
            } => {
                if self
                    .tool_results
                    .get(&index)
                    .is_some_and(|state| state.snapshot.is_some())
                {
                    return Err(AiSurfaceFinalizeError::new(
                        "tool result text arrived after its complete snapshot",
                    ));
                }
                let mut out = self.ensure_started()?;
                let output_index = self.ensure_tool_result_output_index(index);
                let response_id = self.response_id().to_string();
                let state = self.tool_results.entry(index).or_default();
                if state.tool_use_id.is_empty() {
                    state.tool_use_id = tool_use_id.clone();
                }
                if name.is_some() {
                    state.name = name.clone();
                }
                let emitted_tool_use_id = if state.tool_use_id.is_empty() {
                    tool_use_id
                } else {
                    state.tool_use_id.clone()
                };
                if !state.item_started {
                    let mut item = Map::new();
                    item.insert(
                        "type".to_string(),
                        Value::String("function_call_output".to_string()),
                    );
                    item.insert(
                        "id".to_string(),
                        Value::String(format!("{emitted_tool_use_id}_output")),
                    );
                    item.insert(
                        "call_id".to_string(),
                        Value::String(emitted_tool_use_id.clone()),
                    );
                    if let Some(name) = state
                        .name
                        .as_ref()
                        .filter(|value| !value.trim().is_empty())
                        .cloned()
                    {
                        item.insert("name".to_string(), Value::String(name));
                    }
                    item.insert("output".to_string(), Value::String(String::new()));
                    out.extend(self.encode_response_event(
                        "response.output_item.added",
                        json!({
                            "type": "response.output_item.added",
                            "response_id": response_id,
                            "output_index": output_index,
                            "item": Value::Object(item),
                        }),
                    )?);
                    self.tool_results.entry(index).or_default().item_started = true;
                }
                self.tool_results
                    .entry(index)
                    .or_default()
                    .content
                    .push_str(&content);
                if !content.is_empty() {
                    out.extend(self.encode_response_event(
                        "response.function_call_output.delta",
                        json!({
                            "type": "response.function_call_output.delta",
                            "response_id": self.response_id(),
                            "output_index": output_index,
                            "item_id": format!("{emitted_tool_use_id}_output"),
                            "call_id": emitted_tool_use_id,
                            "delta": content,
                        }),
                    )?);
                }
                Ok(out)
            }
            CanonicalStreamEvent::ToolResultSnapshot { index, block } => {
                let crate::protocol::canonical::CanonicalContentBlock::ToolResult {
                    tool_use_id,
                    name,
                    output,
                    content_text,
                    is_error,
                    extensions,
                } = *block
                else {
                    return Err(AiSurfaceFinalizeError::new(
                        "invalid typed tool result snapshot",
                    ));
                };
                let (payload, extra) =
                    crate::formats::openai::responses::request::responses_tool_result_payload(
                        output.as_ref(),
                        content_text.as_deref(),
                        is_error,
                        &extensions,
                    )
                    .ok_or_else(|| {
                        AiSurfaceFinalizeError::new(
                            "Responses cannot represent this tool result media",
                        )
                    })?;
                if !extra.is_empty() {
                    return Err(AiSurfaceFinalizeError::new(
                        "Responses tool-result media requires unsupported extra user content",
                    ));
                }
                let mut item = json!({"id":format!("{tool_use_id}_output"),"type":"function_call_output",
                    "call_id":tool_use_id,"output":payload});
                if let Some(name) = &name {
                    item["name"] = name.clone().into();
                }
                let state = self.tool_results.entry(index).or_default();
                if let Some(previous) = &state.snapshot {
                    return if previous == &item {
                        Ok(Vec::new())
                    } else {
                        Err(AiSurfaceFinalizeError::new(
                            "tool result snapshot changed after emission",
                        ))
                    };
                }
                if state.item_started || !state.content.is_empty() {
                    return Err(AiSurfaceFinalizeError::new(
                        "tool result changed from text deltas to a typed snapshot",
                    ));
                }
                state.tool_use_id = tool_use_id;
                state.name = name;
                state.snapshot = Some(item.clone());
                state.item_started = true;
                let mut out = self.ensure_started()?;
                let output_index = self.ensure_tool_result_output_index(index);
                out.extend(self.encode_response_event(
                    "response.output_item.added",
                    json!({
                        "type":"response.output_item.added","response_id":self.response_id(),
                        "output_index":output_index,"item":item,
                    }),
                )?);
                Ok(out)
            }
            CanonicalStreamEvent::UnknownEvent(payload)
                if openai_stream_terminal_error_body(&payload).is_some() =>
            {
                self.finished = true;
                let raw_event = payload.get("type").and_then(Value::as_str);
                let event = raw_event
                    .filter(|event| {
                        matches!(*event, "response.failed" | "response.incomplete" | "error")
                    })
                    .unwrap_or("response.failed")
                    .to_string();
                let mut payload = if raw_event == Some(event.as_str()) {
                    payload
                } else {
                    openai_stream_terminal_error_body(&payload).unwrap_or(payload)
                };
                if event == "response.failed" && payload.get("response").is_none() {
                    let error = payload.get("error").cloned().unwrap_or_else(
                        || json!({"type": "server_error", "message": "Upstream stream failed"}),
                    );
                    payload = json!({
                        "type": "response.failed",
                        "error": error.clone(),
                        "response": {
                            "id": self.response_id(),
                            "object": "response",
                            "status": "failed",
                            "model": self.model(),
                            "error": error,
                            "output": [],
                        },
                    });
                } else if payload.get("type").is_none() {
                    if let Some(object) = payload.as_object_mut() {
                        object.insert("type".to_string(), Value::String(event.clone()));
                    }
                }
                self.encode_response_event(event.as_str(), payload)
            }
            CanonicalStreamEvent::UnknownEvent(_) => Ok(Vec::new()),
            CanonicalStreamEvent::Finish {
                finish_reason,
                usage,
            } => {
                if self.finished {
                    return Ok(Vec::new());
                }
                let mut out = self.ensure_started()?;
                out.extend(self.finish_reasoning_item()?);
                out.extend(self.finish_text_item()?);
                out.extend(self.finish_refusal_item()?);
                out.extend(self.finish_tool_items()?);
                out.extend(self.finish_tool_result_items()?);
                let usage = usage.unwrap_or_default();
                let (event_type, response) = match finish_reason.as_deref() {
                    Some("length") => (
                        "response.incomplete",
                        self.incomplete_response(usage, "max_output_tokens"),
                    ),
                    Some("content_filter") => (
                        "response.incomplete",
                        self.incomplete_response(usage, "content_filter"),
                    ),
                    _ => ("response.completed", self.completed_response(usage)),
                };
                if event_type == "response.completed" {
                    self.completed_history_response = Some(response.clone());
                }
                out.extend(self.encode_response_event(
                    event_type,
                    json!({
                        "type": event_type,
                        "response": response,
                    }),
                )?);
                self.finished = true;
                Ok(out)
            }
        }
    }

    pub fn emit_error(&mut self, error_body: Value) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let Some(error) = error_body.get("error").cloned() else {
            return Ok(Vec::new());
        };
        self.finished = true;
        self.encode_response_event(
            "response.failed",
            json!({
                "type": "response.failed",
                "error": error.clone(),
                "response": {
                    "id": self.response_id(),
                    "object": "response",
                    "status": "failed",
                    "model": self.model(),
                    "error": error,
                    "output": [],
                },
            }),
        )
    }

    pub fn finish(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if !self.started || self.finished {
            return Ok(Vec::new());
        }
        self.emit(CanonicalStreamFrame {
            id: self
                .response_id
                .clone()
                .unwrap_or_else(|| "resp-local-stream".to_string()),
            model: self.model.clone().unwrap_or_else(|| "unknown".to_string()),
            event: CanonicalStreamEvent::Finish {
                finish_reason: None,
                usage: None,
            },
        })
    }
}

fn openai_stream_placeholder_for_content_part(part: &CanonicalContentPart) -> String {
    match part {
        CanonicalContentPart::ImageUrl(url) => {
            if url.starts_with("data:") {
                "[Image]".to_string()
            } else {
                format!("[Image: {url}]")
            }
        }
        CanonicalContentPart::File {
            reference,
            mime_type,
            filename,
            ..
        } => reference
            .as_ref()
            .map(|value| format!("[File: {value}]"))
            .or_else(|| filename.as_ref().map(|value| format!("[File: {value}]")))
            .or_else(|| mime_type.as_ref().map(|value| format!("[File: {value}]")))
            .unwrap_or_else(|| "[File]".to_string()),
        CanonicalContentPart::Audio { format, .. } => format!("[Audio: {format}]"),
    }
}

fn openai_tool_result_content_from_value(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Null) | None => String::new(),
        Some(value) => value.to_string(),
    }
}

fn tool_arguments_from_named_fields(item: &Map<String, Value>, field_names: &[&str]) -> String {
    let mut arguments = Map::new();
    for field_name in field_names {
        if let Some(value) = item.get(*field_name) {
            arguments.insert((*field_name).to_string(), value.clone());
        }
    }
    if arguments.is_empty() {
        String::new()
    } else {
        Value::Object(arguments).to_string()
    }
}

fn openai_responses_stream_event_is_known_noop(event_type: &str) -> bool {
    matches!(
        event_type,
        "response.queued"
            | "response.metadata"
            | "response.output_text.annotation.added"
            | "response.audio.delta"
            | "response.audio.done"
            | "response.code_interpreter_call.in_progress"
            | "response.code_interpreter_call.interpreting"
            | "response.code_interpreter_call.completed"
            | "response.code_interpreter_call_code.delta"
            | "response.code_interpreter_call_code.done"
            | "response.file_search_call.in_progress"
            | "response.file_search_call.searching"
            | "response.file_search_call.completed"
            | "response.image_generation_call.in_progress"
            | "response.image_generation_call.generating"
            | "response.image_generation_call.partial_image"
            | "response.image_generation_call.completed"
            | "response.mcp_call.in_progress"
            | "response.mcp_call.completed"
            | "response.mcp_call.failed"
            | "response.mcp_call_arguments.delta"
            | "response.mcp_call_arguments.done"
            | "response.mcp_list_tools.in_progress"
            | "response.mcp_list_tools.completed"
            | "response.mcp_list_tools.failed"
            | "response.web_search_call.in_progress"
            | "response.web_search_call.searching"
            | "response.web_search_call.completed"
            | "response.local_shell_call.in_progress"
            | "response.local_shell_call.running"
            | "response.local_shell_call.completed"
            | "response.local_shell_call.failed"
            | "response.shell_call.in_progress"
            | "response.shell_call.running"
            | "response.shell_call.completed"
            | "response.shell_call.failed"
            | "response.apply_patch_call.in_progress"
            | "response.apply_patch_call.running"
            | "response.apply_patch_call.completed"
            | "response.apply_patch_call.failed"
            | "response.computer_call.in_progress"
            | "response.computer_call.running"
            | "response.computer_call.completed"
            | "response.computer_call.failed"
    )
}

fn openai_responses_hosted_tool_output_item_type(event_type: &str) -> Option<&'static str> {
    match event_type {
        "response.custom_tool_call_output.delta" | "response.custom_tool_call_output.done" => {
            Some("custom_tool_call_output")
        }
        "response.local_shell_call_output.delta" | "response.local_shell_call_output.done" => {
            Some("local_shell_call_output")
        }
        "response.shell_call_output.delta" | "response.shell_call_output.done" => {
            Some("shell_call_output")
        }
        "response.apply_patch_call_output.delta" | "response.apply_patch_call_output.done" => {
            Some("apply_patch_call_output")
        }
        "response.computer_call_output.delta" | "response.computer_call_output.done" => {
            Some("computer_call_output")
        }
        _ => None,
    }
}

fn openai_responses_hosted_tool_output_name(item_type: &str) -> Option<&'static str> {
    match item_type {
        "local_shell_call_output" => Some("local_shell"),
        "shell_call_output" => Some("shell"),
        "apply_patch_call_output" => Some("apply_patch"),
        "computer_call_output" => Some("computer"),
        _ => None,
    }
}

fn openai_responses_incomplete_finish_reason(payload: &Value) -> String {
    let reason = payload
        .get("response")
        .and_then(Value::as_object)
        .and_then(|response| response.get("incomplete_details"))
        .and_then(Value::as_object)
        .and_then(|details| details.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    match reason {
        "content_filter" => "content_filter",
        "tool_calls" | "function_call" => "tool_calls",
        _ => "length",
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    #[test]
    fn reasoning_text_only_delta_is_recognized_as_reasoning() {
        let mut state = super::OpenAIChatProviderState::default();
        let frames = state.push_line(&serde_json::json!({}),
            b"data: {\"id\":\"c\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_text\":\"thought\"}}]}\n".to_vec()).unwrap();
        assert!(frames.iter().any(|frame| matches!(&frame.event,
            crate::protocol::stream::CanonicalStreamEvent::ReasoningDelta(text) if text == "thought")));
        assert!(!frames.iter().any(|frame| matches!(
            &frame.event,
            crate::protocol::stream::CanonicalStreamEvent::UnknownEvent(_)
        )));
    }

    use super::*;
    use crate::formats::claude::messages::stream::ClaudeClientEmitter;
    use crate::formats::gemini::generate_content::stream::GeminiClientEmitter;
    use crate::formats::openai::responses::encode_gemini_tool_signature_carrier;

    fn data_line(value: Value) -> Vec<u8> {
        format!("data: {}\n", value).into_bytes()
    }

    fn round14_wire(events: Vec<Value>) -> Vec<u8> {
        (events
            .iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect::<String>()
            + "data: [DONE]\n\n")
            .into_bytes()
    }

    fn round14_legacy_wire() -> Vec<u8> {
        round14_wire(vec![
            json!({"id":"round14-call","model":"m","choices":[{"index":0,"delta":{"role":"assistant","function_call":{"name":"lookup","arguments":"{\"q\":\"a"}}}]}),
            json!({"choices":[{"index":0,"delta":{"function_call":{"arguments":"bc\"}"}},"finish_reason":"function_call"}],"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}),
        ])
    }

    fn round14_legacy_json() -> Value {
        json!({"id":"round14-call","model":"m","choices":[{"index":0,
            "message":{"role":"assistant","content":null,"function_call":{"name":"lookup","arguments":"{\"q\":\"abc\"}"}},
            "finish_reason":"function_call"}],"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}})
    }

    fn round14_context(target: &str) -> Value {
        json!({"provider_api_format":"openai:chat","client_api_format":target,"needs_conversion":target!="openai:chat",
            "original_request_body":{"functions":[{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}}}}]}})
    }

    fn round14_rewrite(wire: &[u8], target: &str) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let context = round14_context(target);
        let mut rewriter =
            crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
                &context,
            ))
            .unwrap();
        // Exercise transport chunking independently from the two tool fragments.
        let cut = wire.len() / 2;
        let mut out = rewriter.push_chunk(&wire[..cut])?;
        out.extend(rewriter.push_chunk(&wire[cut..])?);
        out.extend(rewriter.finish()?);
        Ok(out)
    }

    fn round14_assert_call(body: &Value, target: &str, name: &str, input: Value) {
        let parsed = crate::formats::registry::parse_response_pure(target, body).unwrap();
        let calls = parsed
            .content
            .iter()
            .filter_map(|block| match block {
                CanonicalContentBlock::ToolUse {
                    id, name, input, ..
                } => Some((id, name, input)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(calls.len(), 1, "{target}: {body}");
        assert!(!calls[0].0.is_empty());
        assert_eq!(calls[0].1, name);
        assert_eq!(calls[0].2, &input);
    }

    #[test]
    fn round14_legacy_function_call_survives_all_four_bridges() {
        use crate::formats::{
            registry::{convert_response, FormatContext},
            shared::{
                sync_products::aggregate_standard_chat_stream_sync_response,
                sync_to_stream::maybe_bridge_standard_sync_json_to_stream,
            },
        };
        for target in [
            "openai:responses",
            "claude:messages",
            "gemini:generate_content",
        ] {
            for source_stream in [false, true] {
                for client_stream in [false, true] {
                    let body = match (source_stream, client_stream) {
                        (false, false) => convert_response(
                            "openai:chat",
                            target,
                            &round14_legacy_json(),
                            &FormatContext::default(),
                        )
                        .unwrap(),
                        (true, false) => {
                            let source = aggregate_standard_chat_stream_sync_response(
                                &round14_legacy_wire(),
                                "openai:chat",
                            )
                            .unwrap();
                            convert_response(
                                "openai:chat",
                                target,
                                &source,
                                &FormatContext::default(),
                            )
                            .unwrap()
                        }
                        (false, true) => {
                            let wire = maybe_bridge_standard_sync_json_to_stream(
                                &round14_legacy_json(),
                                "openai:chat",
                                target,
                                Some(&round14_context(target)),
                            )
                            .unwrap()
                            .unwrap()
                            .sse_body;
                            aggregate_standard_chat_stream_sync_response(&wire, target).unwrap()
                        }
                        (true, true) => {
                            let wire = round14_rewrite(&round14_legacy_wire(), target).unwrap();
                            aggregate_standard_chat_stream_sync_response(&wire, target).unwrap()
                        }
                    };
                    round14_assert_call(&body, target, "lookup", json!({"q":"abc"}));
                    let parsed =
                        crate::formats::registry::parse_response_pure(target, &body).unwrap();
                    let usage = parsed.usage.unwrap();
                    assert_eq!(
                        (usage.input_tokens, usage.output_tokens),
                        (2, 3),
                        "{target} SSE source={source_stream} client={client_stream}"
                    );
                    match target {
                        "claude:messages" => assert_eq!(body["stop_reason"], "tool_use"),
                        "openai:responses" => assert_eq!(body["status"], "completed"),
                        _ => assert_eq!(body["candidates"][0]["finishReason"], "STOP"),
                    }
                }
            }
        }
    }

    #[test]
    fn round14_native_legacy_aggregation_retains_original_shape_and_choices() {
        let wire = round14_wire(vec![
            json!({"id":"r","model":"m","choices":[{"index":7,"delta":{"role":"assistant","function_call":{"name":"lookup","arguments":"{\"q\":"}}},{"index":1,"delta":{"role":"assistant","function_call":{"name":"other","arguments":"{}"}}}]}),
            json!({"choices":[{"index":7,"delta":{"function_call":{"arguments":"\"abc\"}"}},"finish_reason":"function_call"},{"index":1,"delta":{},"finish_reason":"function_call"}]}),
        ]);
        let native =
            crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
                &wire,
            )
            .unwrap();
        let choices = native["choices"].as_array().unwrap();
        assert_eq!(choices.len(), 2);
        let selected = choices.iter().find(|choice| choice["index"] == 7).unwrap();
        assert_eq!(
            selected["message"]["function_call"],
            json!({"name":"lookup","arguments":"{\"q\":\"abc\"}"})
        );
        assert!(selected["message"].get("tool_calls").is_none());
        assert_eq!(selected["finish_reason"], "function_call");
        assert_eq!(
            choices.iter().find(|choice| choice["index"] == 1).unwrap()["message"]["function_call"]
                ["name"],
            "other"
        );
        let rewritten = round14_rewrite(&wire, "openai:chat").unwrap();
        assert_eq!(
            rewritten, wire,
            "valid native legacy SSE stays byte-for-byte"
        );
        let cross = round14_rewrite(&wire, "openai:responses").unwrap();
        let result =
            crate::formats::shared::sync_products::aggregate_openai_responses_stream_sync_response(
                &cross,
            )
            .unwrap();
        round14_assert_call(&result, "openai:responses", "lookup", json!({"q":"abc"}));
    }

    #[test]
    fn round14_legacy_arguments_before_late_name_are_held_until_identity_is_complete() {
        let wire = round14_wire(vec![
            json!({"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant","function_call":{"name":"","arguments":"{\"q\":"}}}]}),
            json!({"choices":[{"index":0,"delta":{"function_call":{}}}]}),
            json!({"choices":[{"index":0,"delta":{"function_call":{"arguments":"\"abc\"}"}}}]}),
            json!({"choices":[{"index":0,"delta":{"function_call":{"name":"lookup"}},"finish_reason":"function_call"}]}),
        ]);
        for target in ["openai:responses", "claude:messages"] {
            let converted = round14_rewrite(&wire, target).unwrap();
            let result = crate::formats::shared::sync_products::aggregate_standard_chat_stream_sync_response(&converted,target).unwrap();
            round14_assert_call(&result, target, "lookup", json!({"q":"abc"}));
            let events = String::from_utf8(converted)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .collect::<Vec<_>>();
            let names = events
                .iter()
                .filter_map(|event| {
                    if event["type"] == "response.output_item.added"
                        && event["item"]["type"] == "function_call"
                    {
                        event["item"]["name"].as_str()
                    } else if event["type"] == "content_block_start"
                        && event["content_block"]["type"] == "tool_use"
                    {
                        event["content_block"]["name"].as_str()
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(
                names,
                vec!["lookup"],
                "never emit an empty or partial tool name"
            );
        }
    }

    #[test]
    fn round14_declared_legacy_names_accept_repeated_headers_and_split_names() {
        for names in [vec!["lookup", "lookup"], vec!["look", "up"]] {
            let wire = round14_wire(vec![
                json!({"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant","function_call":{"name":names[0],"arguments":"{\"q\":"}}}]}),
                json!({"choices":[{"index":0,"delta":{"function_call":{"name":names[1],"arguments":"\"abc\"}"}},"finish_reason":"function_call"}]}),
            ]);
            for target in [
                "openai:responses",
                "claude:messages",
                "gemini:generate_content",
            ] {
                let converted = round14_rewrite(&wire, target).unwrap();
                let result = crate::formats::shared::sync_products::aggregate_standard_chat_stream_sync_response(&converted, target).unwrap();
                round14_assert_call(&result, target, "lookup", json!({"q":"abc"}));
            }
            let context = round14_context("openai:chat");
            use base64::Engine as _;
            let encoded = base64::engine::general_purpose::STANDARD.encode(&wire);
            let native = crate::formats::shared::sync_products::maybe_build_standard_same_format_sync_body_from_normalized_payload("openai_chat_sync_finalize", 200, Some(&context), None, Some(&encoded)).unwrap().unwrap();
            assert_eq!(
                native["choices"][0]["message"]["function_call"],
                json!({"name":"lookup","arguments":"{\"q\":\"abc\"}"})
            );
            assert!(native["choices"][0]["message"].get("tool_calls").is_none());
        }
    }

    #[test]
    fn round14_modern_tools_win_over_legacy_on_the_same_choice_in_every_order() {
        let legacy =
            json!({"function_call":{"name":"legacy_ignored","arguments":"{\"ignored\":true}"}});
        let modern = json!({"tool_calls":[{"index":0,"id":"modern_id","type":"function","function":{"name":"modern","arguments":"{\"ok\":true}"}}]});
        let mut both = modern.clone();
        both["function_call"] = legacy["function_call"].clone();
        for deltas in [
            vec![both],
            vec![legacy.clone(), modern.clone()],
            vec![modern.clone(), legacy.clone()],
        ] {
            let mut events = vec![
                json!({"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant"}}]}),
            ];
            events.extend(
                deltas
                    .into_iter()
                    .map(|delta| json!({"choices":[{"index":0,"delta":delta}]})),
            );
            events.push(json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}));
            let wire = round14_wire(events);
            let native =
                crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
                    &wire,
                )
                .unwrap();
            assert!(native["choices"][0]["message"]
                .get("function_call")
                .is_none());
            round14_assert_call(&native, "openai:chat", "modern", json!({"ok":true}));
            for target in ["claude:messages", "openai:responses"] {
                let converted = round14_rewrite(&wire, target).unwrap();
                let result = crate::formats::shared::sync_products::aggregate_standard_chat_stream_sync_response(&converted,target).unwrap();
                round14_assert_call(&result, target, "modern", json!({"ok":true}));
                assert!(!String::from_utf8(converted)
                    .unwrap()
                    .contains("legacy_ignored"));
            }
        }
    }

    #[test]
    fn round14_no_legacy_payload_never_invents_a_tool_call() {
        for function in [Value::Null, json!({}), json!({"name":"","arguments":""})] {
            let wire = round14_wire(vec![
                json!({"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"{\"function_call\":{\"name\":\"business\"}}","function_call":function},"finish_reason":"function_call"}]}),
            ]);
            for target in [
                "openai:responses",
                "claude:messages",
                "gemini:generate_content",
            ] {
                let converted = round14_rewrite(&wire, target).unwrap();
                let result = crate::formats::shared::sync_products::aggregate_standard_chat_stream_sync_response(&converted,target).unwrap();
                let parsed =
                    crate::formats::registry::parse_response_pure(target, &result).unwrap();
                assert!(!parsed
                    .content
                    .iter()
                    .any(|block| matches!(block, CanonicalContentBlock::ToolUse { .. })));
                assert!(parsed.content.iter().any(|block|matches!(block,CanonicalContentBlock::Text{text,..} if text.contains("business"))));
            }
        }
    }

    #[test]
    fn round14_legacy_history_pairs_function_results_after_each_conversion() {
        let source = json!({"model":"m","messages":[
            {"role":"assistant","content":null,"function_call":{"name":"lookup","arguments":"{\"q\":\"abc\"}"}},
            {"role":"function","name":"lookup","content":"result"}
        ]});
        for target in [
            "openai:responses",
            "claude:messages",
            "gemini:generate_content",
        ] {
            let converted = crate::formats::registry::convert_request(
                "openai:chat",
                target,
                &source,
                &crate::formats::registry::FormatContext::default(),
            )
            .unwrap();
            let parsed = crate::formats::registry::parse_request_pure(target, &converted).unwrap();
            let blocks = parsed
                .messages
                .iter()
                .flat_map(|message| &message.content)
                .collect::<Vec<_>>();
            let call_id = blocks
                .iter()
                .find_map(|block| match block {
                    CanonicalContentBlock::ToolUse { id, name, .. } if name == "lookup" => Some(id),
                    _ => None,
                })
                .unwrap();
            let result_id = blocks
                .iter()
                .find_map(|block| match block {
                    CanonicalContentBlock::ToolResult {
                        tool_use_id,
                        content_text,
                        ..
                    } if content_text.as_deref() == Some("result") => Some(tool_use_id),
                    _ => None,
                })
                .unwrap();
            assert_eq!(
                call_id, result_id,
                "{target}: preserve legacy call/result association"
            );
        }
    }

    #[test]
    fn round14_legacy_tool_header_overflow_is_an_explicit_conversion_failure() {
        let wire = round14_wire(vec![
            json!({"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant","function_call":{"name":"n".repeat(2048),"arguments":"{}"}},"finish_reason":"function_call"}]}),
        ]);
        assert!(round14_rewrite(&wire, "openai:responses").is_err());
        assert!(
            crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
                &wire
            )
            .is_none()
        );
    }

    #[test]
    fn round14_native_json_provider_bridge_reaches_outer_legacy_conversion() {
        let context = json!({"provider_api_format":"openai:chat","client_api_format":"openai:chat","needs_conversion":false,"_aether_provider_frames_only":true});
        let provider =
            crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream(
                &round14_legacy_json(),
                "openai:chat",
                "openai:chat",
                Some(&context),
            )
            .unwrap()
            .unwrap();
        for target in [
            "claude:messages",
            "openai:responses",
            "gemini:generate_content",
        ] {
            let converted = round14_rewrite(&provider.sse_body, target).unwrap();
            let body = crate::formats::shared::sync_products::aggregate_standard_chat_stream_sync_response(&converted, target).unwrap();
            round14_assert_call(&body, target, "lookup", json!({"q":"abc"}));
        }
    }

    #[test]
    fn round14_legacy_wrong_types_and_missing_name_fail_without_fabricating_identity() {
        for function in [
            json!({"name":7,"arguments":"{}"}),
            json!({"name":"lookup","arguments":{}}),
            json!({"arguments":"{}"}),
            json!({"name":"lookup","arguments":"{}","unknown":"must not disappear"}),
        ] {
            let wire = round14_wire(vec![
                json!({"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant","function_call":function},"finish_reason":"function_call"}]}),
            ]);
            assert!(round14_rewrite(&wire, "openai:responses").is_err());
            assert!(
                crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
                    &wire
                )
                .is_none()
            );
        }
    }

    fn round13_chat_refusal_wire() -> Vec<u8> {
        let events = [
            json!({"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"prefix","refusal":"cannot "}}]}),
            json!({"choices":[{"index":0,"delta":{"refusal":"comply"}}]}),
            json!({"choices":[{"index":0,"delta":{"refusal":null},"finish_reason":"stop"}]}),
        ];
        (events
            .iter()
            .map(|value| format!("data: {value}\n\n"))
            .collect::<String>()
            + "data: [DONE]\n\n")
            .into_bytes()
    }

    fn round13_convert_refusal_stream(target: &str, strict: bool, wire: &[u8]) -> String {
        let context = json!({"provider_api_format":"openai:chat","client_api_format":target,"needs_conversion":target!="openai:chat","routing_execution_policy":{"strict_format_conversion":strict}});
        let mut rewriter =
            crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
                &context,
            ))
            .unwrap();
        let mut output = rewriter.push_chunk(wire).unwrap();
        output.extend(rewriter.finish().unwrap());
        String::from_utf8(output).unwrap()
    }

    #[test]
    fn round13_chat_refusal_stream_keeps_responses_native_refusal() {
        for strict in [false, true] {
            let output = round13_convert_refusal_stream(
                "openai:responses",
                strict,
                &round13_chat_refusal_wire(),
            );
            assert!(output.contains("response.refusal.delta"), "{output}");
            assert!(output.contains("response.refusal.done"), "{output}");
            assert!(!output.contains("response.failed"), "{output}");
            let result=crate::formats::shared::sync_products::aggregate_openai_responses_stream_sync_response(output.as_bytes()).unwrap();
            let content = result["output"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|item| item["content"].as_array())
                .flatten()
                .collect::<Vec<_>>();
            assert!(content
                .iter()
                .any(|part| part["type"] == "output_text" && part["text"] == "prefix"));
            assert!(content
                .iter()
                .any(|part| part["type"] == "refusal" && part["refusal"] == "cannot comply"));
            assert_eq!(result["status"], "completed");
        }
    }

    #[test]
    fn round13_chat_refusal_stream_lenient_projection_and_strict_protection() {
        for target in ["claude:messages", "gemini:generate_content"] {
            let output =
                round13_convert_refusal_stream(target, false, &round13_chat_refusal_wire());
            assert!(
                output.contains("cannot ") && output.contains("comply"),
                "{target}: {output}"
            );
            assert!(
                output.contains(if target == "claude:messages" {
                    "refusal"
                } else {
                    "SAFETY"
                }),
                "{output}"
            );
            assert!(!output.contains("\"error\""), "{output}");
            let strict = round13_convert_refusal_stream(target, true, &round13_chat_refusal_wire());
            assert!(strict.contains("\"error\""), "{target}: {strict}");
        }
        let native =
            round13_convert_refusal_stream("openai:chat", false, &round13_chat_refusal_wire());
        assert_eq!(native.as_bytes(), round13_chat_refusal_wire());
    }

    #[test]
    fn round13_chat_json_refusal_bridges_as_native_responses_refusal() {
        let source = json!({"id":"r","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"refusal":"cannot comply"},"finish_reason":"stop"}]});
        let output =
            crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream(
                &source,
                "openai:chat",
                "openai:responses",
                Some(&json!({"routing_execution_policy":{"strict_format_conversion":true}})),
            )
            .unwrap()
            .unwrap();
        let wire = String::from_utf8(output.sse_body).unwrap();
        assert!(wire.contains("response.refusal.delta"), "{wire}");
        let result =
            crate::formats::shared::sync_products::aggregate_openai_responses_stream_sync_response(
                wire.as_bytes(),
            )
            .unwrap();
        assert_eq!(result["output"][0]["content"][0]["type"], "refusal");
        assert_eq!(
            result["output"][0]["content"][0]["refusal"],
            "cannot comply"
        );
    }

    #[test]
    fn round13_refusal_snapshot_unknown_metadata_keeps_strict_boundary() {
        let part = json!({"type":"refusal","refusal":"no","provider_detail":{"opaque":true}});
        let context = json!({"provider_api_format":"openai:responses","client_api_format":"openai:chat","needs_conversion":true,"routing_execution_policy":{"strict_format_conversion":true}});
        for event_type in ["response.content_part.done", "response.refusal.done"] {
            let mut rewriter =
                crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(
                    Some(&context),
                )
                .unwrap();
            let wire = format!(
                "data: {}\n\n",
                json!({"type":event_type,"output_index":0,"content_index":0,"part":part})
            );
            let output = String::from_utf8(rewriter.push_chunk(wire.as_bytes()).unwrap()).unwrap();
            assert!(output.contains("\"error\""), "{output}");
            assert!(!output.contains("\"delta\":{\"refusal\""), "{output}");
        }
    }

    fn round11_chat_frames(chunks: Vec<Value>, observer: bool) -> Vec<CanonicalStreamFrame> {
        let context = json!({});
        let mut state = if observer {
            OpenAIChatProviderState::terminal_observation()
        } else {
            OpenAIChatProviderState::default()
        };
        let mut frames = Vec::new();
        for chunk in chunks {
            frames.extend(state.push_line(&context, data_line(chunk)).unwrap());
        }
        frames.extend(
            state
                .push_line(&context, b"data: [DONE]\n".to_vec())
                .unwrap(),
        );
        assert!(state.observed_end);
        frames.extend(if observer {
            state.finish_observation(&context)
        } else {
            state.finish(&context).unwrap()
        });
        frames
    }

    #[test]
    fn round12_google_marked_thought_stream_strips_only_its_split_wrapper() {
        for pieces in [
            vec![("<thought>plan", true), ("</thought>answer", false)],
            vec![
                ("<tho", true),
                ("ught>pl", false),
                ("an</th", false),
                ("ought>answer", false),
            ],
            vec![("plan", true), ("answer", false)],
        ] {
            let mut events = pieces
                .into_iter()
                .map(|(text, marked)| {
                    let mut delta = json!({"content":text});
                    if marked {
                        delta["extra_content"] = json!({"google":{"thought":true}});
                    }
                    json!({"choices":[{"index":0,"delta":delta}]})
                })
                .collect::<Vec<_>>();
            events.push(json!({"choices":[{"index":0,"delta":{"content":" <thought>quoted</thought>"},"finish_reason":"stop"}]}));
            let frames = round11_chat_frames(events, false);
            let mut pieces = Vec::<(&str, String)>::new();
            for frame in &frames {
                let (kind, text) = match &frame.event {
                    CanonicalStreamEvent::TextDelta(text) => ("text", text),
                    CanonicalStreamEvent::ReasoningDelta(text) => ("thinking", text),
                    _ => continue,
                };
                if let Some((last_kind, last_text)) = pieces.last_mut() {
                    if *last_kind == kind {
                        last_text.push_str(text);
                        continue;
                    }
                }
                pieces.push((kind, text.clone()));
            }
            assert_eq!(
                pieces,
                vec![
                    ("thinking", "plan".into()),
                    ("text", "answer <thought>quoted</thought>".into())
                ]
            );
        }
    }

    #[test]
    fn round12_google_marked_thought_stream_keeps_typed_unknown_and_one_reasoning_source() {
        let frames = round11_chat_frames(
            vec![json!({"choices":[{"index":0,"delta":{
            "content":[{"type":"text","text":"plan"},{"type":"future_media","data":{"thought":true,"text":"business"}}],
            "extra_content":{"google":{"thought":true}},"reasoning_content":"plan"},"finish_reason":"stop"}]})],
            false,
        );
        let texts = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ReasoningDelta(text) => Some(("thinking", text.as_str())),
                CanonicalStreamEvent::TextDelta(text) => Some(("text", text.as_str())),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(texts, vec![("thinking", "plan")]);
        assert!(frames.iter().any(|frame|matches!(&frame.event,CanonicalStreamEvent::UnknownEvent(value) if value["type"]=="future_media")));
    }

    #[test]
    fn round12_google_thought_pending_prefix_is_flushed_before_content_boundaries() {
        for prefix in ["<tho", "<thought>plan</th"] {
            let expected = if prefix == "<tho" { "<tho" } else { "plan</th" };
            for boundary in [
                json!({}),
                json!({"tool_calls":[{"index":0,"id":"c","type":"function","function":{"name":"exec","arguments":"{}"}}]}),
                json!({"content":[{"type":"future_media","data":"opaque"}]}),
            ] {
                let frames = round11_chat_frames(
                    vec![
                        json!({"choices":[{"index":0,"delta":{"content":prefix,"extra_content":{"google":{"thought":true}}}}]}),
                        json!({"choices":[{"index":0,"delta":boundary,"finish_reason":"stop"}]}),
                    ],
                    false,
                );
                let reasoning = frames
                    .iter()
                    .filter_map(|frame| match &frame.event {
                        CanonicalStreamEvent::ReasoningDelta(text) => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<String>();
                assert_eq!(reasoning, expected);
                let first_boundary = frames
                    .iter()
                    .position(|frame| {
                        matches!(
                            frame.event,
                            CanonicalStreamEvent::ToolCallStart { .. }
                                | CanonicalStreamEvent::UnknownEvent(_)
                                | CanonicalStreamEvent::Finish { .. }
                        )
                    })
                    .unwrap();
                assert!(frames
                    .iter()
                    .enumerate()
                    .filter(|(_, frame)| matches!(
                        frame.event,
                        CanonicalStreamEvent::ReasoningDelta(_)
                    ))
                    .all(|(i, _)| i < first_boundary));
            }
        }
    }

    #[test]
    fn round12_google_false_marker_and_parallel_choice_cannot_start_thought() {
        for google in [
            json!({"thought":false,"thought_tag_marker":true}),
            json!({"thought":"true"}),
            json!({"thought_signature":"s"}),
        ] {
            let frames = round11_chat_frames(
                vec![json!({"choices":[
                    {"index":0,"delta":{"content":"<thought>literal</thought>","extra_content":{"google":google}},"finish_reason":"stop"},
                    {"index":1,"delta":{"content":"private","extra_content":{"google":{"thought":true}}},"finish_reason":"stop"}
                ]})],
                false,
            );
            assert!(!frames
                .iter()
                .any(|frame| matches!(frame.event, CanonicalStreamEvent::ReasoningDelta(_))));
            let text = frames
                .iter()
                .filter_map(|frame| match &frame.event {
                    CanonicalStreamEvent::TextDelta(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect::<String>();
            assert_eq!(text, "<thought>literal</thought>");
        }
    }

    #[test]
    fn round12_google_false_marker_overrides_an_open_wrapper() {
        for parts in [
            vec!["answer"],
            vec!["</thought>answer"],
            vec!["</th", "ought>answer"],
        ] {
            let mut events = vec![
                json!({"choices":[{"index":0,"delta":{"content":"<thought>plan","extra_content":{"google":{"thought":true}}}}]}),
            ];
            for part in parts {
                events.push(json!({"choices":[{"index":0,"delta":{"content":part,"extra_content":{"google":{"thought":false}}}}]}));
            }
            events.push(json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}));
            let frames = round11_chat_frames(events, false);
            let thinking = frames
                .iter()
                .filter_map(|frame| match &frame.event {
                    CanonicalStreamEvent::ReasoningDelta(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect::<String>();
            let text = frames
                .iter()
                .filter_map(|frame| match &frame.event {
                    CanonicalStreamEvent::TextDelta(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect::<String>();
            assert_eq!(thinking, "plan");
            assert_eq!(text, "answer");
        }
    }

    #[test]
    fn round12_google_empty_typed_text_keeps_wrapper() {
        fn coalesce(
            parts: impl Iterator<Item = (&'static str, String)>,
        ) -> Vec<(&'static str, String)> {
            let mut out: Vec<(&'static str, String)> = Vec::new();
            for (kind, text) in parts {
                if text.is_empty() {
                    continue;
                }
                if let Some((last_kind, last_text)) = out.last_mut() {
                    if *last_kind == kind {
                        last_text.push_str(&text);
                        continue;
                    }
                }
                out.push((kind, text));
            }
            out
        }
        for empty in [Value::Null, json!([]), json!([{"type":"text","text":""}])] {
            let events = vec![
                json!({"choices":[{"index":0,"delta":{"role":"assistant","content":"<thought>plan","extra_content":{"google":{"thought":true}}}}]}),
                json!({"choices":[{"index":0,"delta":{"content":empty}}]}),
                json!({"choices":[{"index":0,"delta":{"content":"</thought>answer"},"finish_reason":"stop"}]}),
            ];
            let wire = events
                .iter()
                .map(|event| format!("data: {event}\n\n"))
                .collect::<String>()
                + "data: [DONE]\n\n";
            let frames = round11_chat_frames(events, false);
            let stream = coalesce(frames.into_iter().filter_map(|frame| match frame.event {
                CanonicalStreamEvent::ReasoningDelta(text) => Some(("thinking", text)),
                CanonicalStreamEvent::TextDelta(text) => Some(("text", text)),
                _ => None,
            }));
            let response =
                crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
                    wire.as_bytes(),
                )
                .unwrap();
            let response = crate::formats::openai::chat::response::from_raw(&response).unwrap();
            let aggregate = coalesce(response.content.into_iter().filter_map(
                |block| match block {
                    CanonicalContentBlock::Thinking { text, .. } => Some(("thinking", text)),
                    CanonicalContentBlock::Text { text, .. } => Some(("text", text)),
                    _ => None,
                },
            ));
            let expected = vec![("thinking", "plan".into()), ("text", "answer".into())];
            assert_eq!(
                (stream, aggregate),
                (expected.clone(), expected),
                "empty content {empty}"
            );
        }
    }

    #[test]
    fn round12_google_json_provider_bridge_keeps_marker_for_outer_conversion() {
        let body = json!({"id":"r","model":"gemini","choices":[{"index":0,"message":{"role":"assistant","content":"<thought>plan</thought>",
            "extra_content":{"google":{"thought":true}}},"finish_reason":"stop"}]});
        let provider_context = json!({"provider_api_format":"openai:chat","client_api_format":"openai:chat","needs_conversion":false,"_aether_provider_frames_only":true});
        let provider =
            crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream(
                &body,
                "openai:chat",
                "openai:chat",
                Some(&provider_context),
            )
            .unwrap()
            .unwrap();
        assert!(String::from_utf8_lossy(&provider.sse_body).contains("extra_content"));
        for target in ["claude:messages", "openai:responses"] {
            let context = json!({"provider_api_format":"openai:chat","client_api_format":target,"needs_conversion":true});
            let mut rewriter =
                crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(
                    Some(&context),
                )
                .unwrap();
            let mut output = rewriter.push_chunk(&provider.sse_body).unwrap();
            output.extend(rewriter.finish().unwrap());
            let wire = String::from_utf8(output).unwrap();
            assert!(!wire.contains("<thought>"), "{wire}");
            assert!(wire.contains("plan"));
            assert!(
                wire.contains(if target == "claude:messages" {
                    "thinking_delta"
                } else {
                    "reasoning_text.delta"
                }),
                "{wire}"
            );
        }
    }

    #[test]
    fn round11_chat_invalid_empty_usage_never_consumes_pending_finish() {
        for reason in ["stop", "length", "tool_calls"] {
            for invalid in [
                json!({"choices":[]}),
                json!({"choices":[],"usage":null}),
                json!({"choices":[],"usage":{}}),
                json!({"choices":[],"usage":{"prompt_tokens":null}}),
            ] {
                for observer in [false, true] {
                    let frames = round11_chat_frames(
                        vec![
                            json!({"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"answer"}}]}),
                            json!({"choices":[{"index":0,"delta":{},"finish_reason":reason}],"usage":null}),
                            invalid.clone(),
                            invalid.clone(),
                            json!({"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}),
                            invalid.clone(),
                        ],
                        observer,
                    );
                    let terminals: Vec<_> = frames
                        .iter()
                        .filter_map(|frame| match &frame.event {
                            CanonicalStreamEvent::Finish {
                                finish_reason,
                                usage,
                            } => Some((finish_reason, usage)),
                            _ => None,
                        })
                        .collect();
                    assert_eq!(
                        terminals.len(),
                        1,
                        "{reason}; observer={observer}; {invalid}"
                    );
                    assert_eq!(terminals[0].0.as_deref(), Some(reason));
                    let usage = terminals[0]
                        .1
                        .as_ref()
                        .expect("known usage survives empty events");
                    assert_eq!(
                        (usage.input_tokens, usage.output_tokens, usage.total_tokens),
                        (2, 3, 5)
                    );
                }
            }
        }
    }

    #[test]
    fn round11_chat_partial_usage_snapshots_merge_without_summing() {
        let frames = round11_chat_frames(
            vec![
                json!({"choices":[],"usage":{"prompt_tokens":2}}),
                json!({"choices":[{"index":0,"delta":{"role":"assistant","content":"answer"}}]}),
                json!({"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{"completion_tokens":3}}),
                json!({"choices":[],"usage":null}),
            ],
            false,
        );
        let (reason, usage) = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::Finish {
                    finish_reason,
                    usage,
                } => Some((finish_reason, usage)),
                _ => None,
            })
            .next_back()
            .unwrap();
        assert_eq!(reason.as_deref(), Some("length"));
        let usage = usage.as_ref().unwrap();
        assert_eq!(
            (usage.input_tokens, usage.output_tokens, usage.total_tokens),
            (2, 3, 5)
        );
    }

    #[test]
    fn round11_chat_typed_content_keeps_thinking_text_order_and_one_reasoning_source() {
        for thinking in [
            json!("plan"),
            json!([{"type":"text","text":"pl"},{"type":"text","text":"an"}]),
        ] {
            let frames = round11_chat_frames(
                vec![
                    json!({"id":"r","model":"m","choices":[{"index":0,"delta":{"role":"assistant",
                    "content":[{"type":"thinking","thinking":thinking},{"type":"text","text":"answer-prefix"}],
                    "reasoning_content":"plan"}}]}),
                    json!({"choices":[{"index":0,"delta":{"content":" answer-tail"},"finish_reason":"stop"}],
                    "usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}),
                ],
                false,
            );
            let order: Vec<_> = frames
                .iter()
                .filter_map(|frame| match &frame.event {
                    CanonicalStreamEvent::ReasoningDelta(text) => Some(("thinking", text.as_str())),
                    CanonicalStreamEvent::TextDelta(text) => Some(("text", text.as_str())),
                    _ => None,
                })
                .collect();
            assert_eq!(
                order,
                vec![
                    ("thinking", "plan"),
                    ("text", "answer-prefix"),
                    ("text", " answer-tail")
                ]
            );
        }
    }

    #[test]
    fn round11_chat_content_arrays_recognize_only_known_blocks() {
        let mut state = OpenAIChatProviderState::default();
        let frames=state.push_line(&json!({}),data_line(json!({"choices":[{"index":0,"delta":{
            "content":[{"type":"text","text":"A"},{"type":"vendor_media","text":"not ordinary text","data":{"text":"not nested text"}}]
        }}]}))).unwrap();
        assert!(frames.iter().any(
            |frame| matches!(&frame.event,CanonicalStreamEvent::TextDelta(text) if text=="A")
        ));
        assert!(frames.iter().any(|frame|matches!(&frame.event,CanonicalStreamEvent::UnknownEvent(value) if value["type"]=="vendor_media")));
        assert!(!frames.iter().any(|frame|matches!(&frame.event,CanonicalStreamEvent::TextDelta(text) if text.contains("not"))));
        for content in [
            Value::Null,
            json!([]),
            json!([{"type":"thinking","thinking":[]}]),
        ] {
            let frames = state
                .push_line(
                    &json!({}),
                    data_line(json!({"choices":[{"index":0,"delta":{
                        "content":content,"reasoning_text":"fallback"
                    }}]})),
                )
                .unwrap();
            assert_eq!(frames.iter().filter(|frame|matches!(&frame.event,CanonicalStreamEvent::ReasoningDelta(text) if text=="fallback")).count(),1);
        }
    }

    #[test]
    fn round11_chat_usage_does_not_create_an_observed_terminal() {
        let context = json!({"provider_api_format":"openai:chat","client_api_format":"claude:messages",
            "upstream_url":"https://api.openai.com/v1/chat/completions"});
        assert!(required_stream_end("openai:chat", &context).is_some());
        for observer in [false, true] {
            let mut state = if observer {
                OpenAIChatProviderState::terminal_observation()
            } else {
                OpenAIChatProviderState::default()
            };
            for chunk in [
                json!({"choices":[{"index":0,"delta":{"content":"partial"}}]}),
                json!({"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}}),
                json!({"choices":[],"usage":null}),
            ] {
                state.push_line(&context, data_line(chunk)).unwrap();
            }
            assert!(!state.observed_end, "usage is not a completion marker");
            state
                .push_line(
                    &context,
                    data_line(json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})),
                )
                .unwrap();
            assert!(
                state.observed_end,
                "existing Chat contract accepts finish_reason or DONE"
            );
        }
    }

    fn round8_chat_name_context(target: &str, custom: bool) -> Value {
        let tool = if target == "claude:messages" {
            json!({"name":"exec","input_schema":{"type":"object","properties":{"value":{"type":"string"}}}})
        } else if custom {
            json!({"type":"custom","name":"exec","format":{"type":"text"}})
        } else {
            json!({"type":"function","name":"exec","parameters":{"type":"object","properties":{"value":{"type":"string"}}}})
        };
        json!({"provider_api_format":"openai:chat","client_api_format":target,"needs_conversion":true,
            "original_request_body":{"model":"m","tools":[tool]}})
    }

    fn round8_chat_name_wire(first: &str, second: &str, custom: bool) -> (Vec<u8>, Value) {
        let arguments = if custom {
            json!({"input":"echo 184467440737095516160\n"})
        } else {
            json!({"value":"argument before complete name"})
        };
        let encoded = serde_json::to_string(&arguments).unwrap();
        let split = encoded.len() / 2;
        let chunks = [
            json!({"id":"chatcmpl-round8","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-round8","type":"function","function":{"name":first,"arguments":&encoded[..split]}}]},"finish_reason":null}]}),
            json!({"id":"chatcmpl-round8","model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":second,"arguments":&encoded[split..]}}]},"finish_reason":null}]}),
            json!({"id":"chatcmpl-round8","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}),
        ];
        let mut wire = Vec::new();
        for chunk in chunks {
            wire.extend(format!("data: {chunk}\n\n").as_bytes());
        }
        wire.extend_from_slice(b"data: [DONE]\n\n");
        (wire, arguments)
    }

    fn round8_assert_chat_name_stream(first: &str, second: &str) {
        use crate::formats::shared::sse_framing::parse_sse_events;
        use crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter;
        for target in ["openai:responses", "claude:messages"] {
            for custom in [false, true]
                .into_iter()
                .filter(|custom| target != "claude:messages" || !*custom)
            {
                let context = round8_chat_name_context(target, custom);
                let (wire, arguments) = round8_chat_name_wire(first, second, custom);
                let mut rewriter = maybe_build_ai_surface_stream_rewriter(Some(&context)).unwrap();
                let mut output = Vec::new();
                for chunk in wire.chunks(7) {
                    output.extend(rewriter.push_chunk(chunk).unwrap());
                }
                output.extend(rewriter.finish().unwrap());
                let events: Vec<Value> = parse_sse_events(&output)
                    .unwrap()
                    .into_iter()
                    .filter_map(|record| serde_json::from_str(&record.data).ok())
                    .collect();
                let calls: Vec<_> = events
                    .iter()
                    .filter_map(|event| match target {
                        "openai:responses" if event["type"] == "response.output_item.added" => {
                            event.get("item")
                        }
                        "claude:messages"
                            if event["type"] == "content_block_start"
                                && event["content_block"]["type"] == "tool_use" =>
                        {
                            event.get("content_block")
                        }
                        _ => None,
                    })
                    .collect();
                assert_eq!(calls.len(), 1, "{target}; custom={custom}");
                assert_eq!(
                    calls[0]["name"], "exec",
                    "only the complete name reaches a client start: {target}; custom={custom}"
                );
                if target == "openai:responses" {
                    let expected_type = if custom {
                        "custom_tool_call"
                    } else {
                        "function_call"
                    };
                    assert_eq!(calls[0]["type"], expected_type);
                    assert_eq!(calls[0]["call_id"], "call-round8");
                    let terminal: Vec<_> = events
                        .iter()
                        .filter(|event| event["type"] == "response.completed")
                        .collect();
                    assert_eq!(terminal.len(), 1);
                    let items = terminal[0]["response"]["output"].as_array().unwrap();
                    let call = items
                        .iter()
                        .find(|item| item["type"] == expected_type)
                        .unwrap();
                    assert_eq!(call["name"], "exec");
                    if custom {
                        assert_eq!(call["input"], arguments["input"]);
                    } else {
                        assert_eq!(
                            serde_json::from_str::<Value>(call["arguments"].as_str().unwrap())
                                .unwrap(),
                            arguments
                        );
                    }
                    assert_eq!(terminal[0]["response"]["usage"]["total_tokens"], 10);
                } else {
                    assert_eq!(calls[0]["id"], "call-round8");
                    let arguments_text: String = events
                        .iter()
                        .filter_map(|event| event["delta"]["partial_json"].as_str())
                        .collect();
                    assert_eq!(
                        serde_json::from_str::<Value>(&arguments_text).unwrap(),
                        arguments
                    );
                    assert_eq!(
                        events
                            .iter()
                            .filter(|event| event["type"] == "message_stop")
                            .count(),
                        1
                    );
                }
            }
        }
    }

    #[test]
    fn round8_cross_chat_empty_tool_name_never_emits_an_empty_start() {
        round8_assert_chat_name_stream("", "exec");
    }

    #[test]
    fn round8_cross_chat_split_tool_name_and_early_arguments_reach_one_complete_call() {
        round8_assert_chat_name_stream("ex", "ec");
    }

    #[test]
    fn round8_cross_chat_sse_aggregation_keeps_split_name_and_arguments() {
        use crate::formats::shared::sync_products::{
            maybe_build_standard_sync_finalize_product_from_normalized_payload,
            StandardSyncFinalizeNormalizedProduct,
        };
        use base64::Engine as _;
        for target in ["openai:responses", "claude:messages"] {
            for custom in [false, true]
                .into_iter()
                .filter(|custom| target != "claude:messages" || !*custom)
            {
                let context = round8_chat_name_context(target, custom);
                let (wire, arguments) = round8_chat_name_wire("ex", "ec", custom);
                let body = base64::engine::general_purpose::STANDARD.encode(wire);
                let report_kind = if target == "openai:responses" {
                    "openai_responses_sync_finalize"
                } else {
                    "claude_chat_sync_finalize"
                };
                let product = maybe_build_standard_sync_finalize_product_from_normalized_payload(
                    report_kind,
                    200,
                    Some(&context),
                    None,
                    Some(&body),
                )
                .unwrap()
                .unwrap();
                let response = match product {
                    StandardSyncFinalizeNormalizedProduct::SuccessBody(body) => body,
                    StandardSyncFinalizeNormalizedProduct::CrossFormat(product) => {
                        product.client_body_json
                    }
                    StandardSyncFinalizeNormalizedProduct::UnconvertibleOutput { .. } => {
                        panic!("a declared split tool name must be convertible")
                    }
                };
                let calls = if target == "openai:responses" {
                    &response["output"]
                } else {
                    &response["content"]
                };
                let calls: Vec<_> = calls
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|item| {
                        matches!(
                            item["type"].as_str(),
                            Some("function_call" | "custom_tool_call" | "tool_use")
                        )
                    })
                    .collect();
                assert_eq!(calls.len(), 1);
                assert_eq!(
                    calls[0]["name"], "exec",
                    "aggregated name: {target}; custom={custom}"
                );
                if target == "claude:messages" {
                    assert_eq!(calls[0]["input"], arguments);
                } else if custom {
                    assert_eq!(calls[0]["type"], "custom_tool_call");
                    assert_eq!(calls[0]["input"], arguments["input"]);
                } else {
                    assert_eq!(
                        serde_json::from_str::<Value>(calls[0]["arguments"].as_str().unwrap())
                            .unwrap(),
                        arguments
                    );
                }
            }
        }
    }

    #[test]
    fn round8_chat_catalogue_keeps_multiple_gemini_groups_and_namespace_aliases() {
        let gemini = json!({"original_request_body":{"tools":[
            {"functionDeclarations":[{"name":"first","parameters":{"type":"OBJECT"}}]},
            {"function_declarations":[{"name":"second","parameters":{"type":"OBJECT"}}]}
        ]}});
        assert_eq!(
            chat_tool_name_declarations(&gemini),
            BTreeSet::from([
                (String::new(), "first".into()),
                (String::new(), "second".into())
            ])
        );
        let namespaces = json!({"original_request_body":{"model":"source","tools":[
            {"type":"function","name":"exec","parameters":{"type":"object"}},
            {"type":"namespace","name":"editing","description":"Editing tools","tools":[{"type":"custom","name":"exec"}]}
        ],"input":[
            {"type":"additional_tools","role":"developer","tools":[{"type":"function","name":"later","parameters":{"type":"object"}}]},
            {"role":"user","content":"Use the declared tools."}
        ]}});
        let names = chat_tool_name_declarations(&namespaces);
        for name in ["exec", "editing__exec", "later"] {
            assert!(
                names.contains(&(String::new(), name.into())),
                "missing {name}"
            );
        }
        let converted = crate::formats::registry::convert_request(
            "openai:responses",
            "openai:chat",
            &namespaces["original_request_body"],
            &crate::formats::registry::FormatContext::default()
                .with_report_context(namespaces.clone()),
        )
        .unwrap();
        let converted_names = converted["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| {
                (
                    String::new(),
                    tool["function"]["name"].as_str().unwrap().to_owned(),
                )
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(names, converted_names);
    }

    #[test]
    fn round8_cross_name_candidates_do_not_restart_after_invalid_continuations() {
        let declarations = BTreeSet::from([(String::new(), "exec".into())]);
        let mut name = OpenAIChatToolNameState::default();
        for fragment in ["", "ex", "invalid", "exec"] {
            name.observe(fragment, &declarations).unwrap();
            assert_eq!(name.resolved_name(), None);
        }
        assert!(name.finish(&declarations).is_err());
        let mut operator_name = OpenAIChatToolNameState::default();
        operator_name
            .observe("operator_tool", &declarations)
            .unwrap();
        operator_name
            .observe("operator_tool", &declarations)
            .unwrap();
        operator_name.finish(&declarations).unwrap();
        assert_eq!(operator_name.resolved_name(), Some("operator_tool"));
        let mut repeated = OpenAIChatToolNameState::default();
        for fragment in ["", "exec", "exec", ""] {
            repeated.observe(fragment, &declarations).unwrap();
        }
        repeated.finish(&declarations).unwrap();
        assert_eq!(repeated.resolved_name(), Some("exec"));
    }

    #[test]
    fn round8_cross_ambiguous_name_never_emits_a_guessed_tool_start() {
        let context = json!({"provider_api_format":"openai:chat","client_api_format":"openai:responses",
            "original_request_body":{"tools":[{"type":"custom","name":"abab"},{"type":"function","name":"ab","parameters":{"type":"object"}}]}});
        let mut parser = OpenAIChatProviderState::default();
        for (name, args) in [("ab", "{\"input\":"), ("ab", "\"x\"}")] {
            let frames = parser.push_line(&context, data_line(json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"ambiguous","function":{"name":name,"arguments":args}}]},"finish_reason":""}]}))).unwrap();
            assert!(!frames.iter().any(|frame| matches!(
                frame.event,
                CanonicalStreamEvent::ToolCallStart { .. }
                    | CanonicalStreamEvent::ToolCallArgumentsDelta { .. }
            )));
        }
        assert!(parser
            .push_line(
                &context,
                data_line(json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}))
            )
            .is_err());
    }

    #[test]
    fn round8_native_custom_pending_name_closes_before_terminal_with_usage() {
        let context = json!({"provider_api_format":"openai:chat","client_api_format":"openai:responses",
            "original_request_body":{"tools":[{"type":"custom","name":"aaaaa"}]}});
        let mut parser = OpenAIChatProviderState::default();
        let mut frames = Vec::new();
        for name in ["a", "aa", "aaa"] {
            let chunk = parser.push_line(&context, data_line(json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"custom-late","type":"custom","custom":{"name":name,"input":"x"}}]},"finish_reason":""}]}))).unwrap();
            assert!(!chunk
                .iter()
                .any(|frame| matches!(frame.event, CanonicalStreamEvent::ToolCallStart { .. })));
            frames.extend(chunk);
        }
        frames.extend(parser.push_line(&context, data_line(json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}))).unwrap());
        let start = frames.iter().position(|frame| matches!(&frame.event, CanonicalStreamEvent::ToolCallStart { name, .. } if name == "aaaaa")).unwrap();
        let finish = frames
            .iter()
            .position(|frame| matches!(frame.event, CanonicalStreamEvent::Finish { .. }))
            .unwrap();
        let arguments: String = frames[start + 1..finish]
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallArgumentsDelta { arguments, .. } => {
                    Some(arguments.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            serde_json::from_str::<Value>(&arguments).unwrap(),
            json!({"input":"xxx"})
        );
        assert!(frames[finish + 1..].is_empty());
        assert!(
            matches!(&frames[finish].event, CanonicalStreamEvent::Finish { usage:Some(usage), .. } if usage.total_tokens == 10)
        );
    }

    #[test]
    fn round8_cross_reused_wire_index_flushes_pending_old_name_before_new_call() {
        let context = json!({"original_request_body":{"tools":[
            {"type":"function","name":"abab","parameters":{"type":"object"}},
            {"type":"function","name":"exec","parameters":{"type":"object"}}
        ]}});
        let mut parser = OpenAIChatProviderState::default();
        for (name, args) in [("ab", "{\"value\":"), ("ab", "\"first\"}")] {
            let frames = parser.push_line(&context, data_line(json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"old","function":{"name":name,"arguments":args}}]}}]}))).unwrap();
            assert!(!frames
                .iter()
                .any(|frame| matches!(frame.event, CanonicalStreamEvent::ToolCallStart { .. })));
        }
        let frames = parser.push_line(&context, data_line(json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"new","function":{"name":"exec","arguments":"{}"}}]}}]}))).unwrap();
        let starts: Vec<_> = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallStart { call_id, name, .. } => {
                    Some((call_id.as_str(), name.as_str()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(starts, [("old", "abab"), ("new", "exec")]);
        assert_eq!(parser.pending_tool_argument_bytes, 0);
        assert_eq!(parser.tool_name_bytes, "exec".len());
    }

    #[test]
    fn native_chat_custom_input_is_escaped_into_one_function_string() {
        let mut provider = OpenAIChatProviderState::default();
        let ctx =
            json!({"provider_api_format":"openai:chat","client_api_format":"claude:messages"});
        let raw = "{ \"ticket\":18446744073709551617 }\n";
        let mut frames = provider.push_line(&ctx, data_line(json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c","type":"custom","custom":{"name":"exec","input":raw}}]},"finish_reason":null}]}))).unwrap();
        frames.extend(
            provider
                .push_line(
                    &ctx,
                    data_line(
                        json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
                    ),
                )
                .unwrap(),
        );
        frames.extend(provider.finish(&ctx).unwrap());
        let arguments = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallArgumentsDelta { arguments, .. } => {
                    Some(arguments.as_str())
                }
                _ => None,
            })
            .collect::<String>();
        assert_eq!(
            crate::provider_compat::custom_tools::custom_input(&arguments).as_deref(),
            Some(raw)
        );
    }

    #[test]
    fn native_responses_custom_input_preserves_json_text_through_deltas_and_snapshot() {
        let mut provider = OpenAIResponsesProviderState::default();
        let ctx =
            json!({"provider_api_format":"openai:responses","client_api_format":"claude:messages"});
        let raw = "{ \"ticket\":18446744073709551617 }";
        let events = [
            json!({"type":"response.output_item.added","output_index":0,"item":{"type":"custom_tool_call","id":"fc","call_id":"c","name":"exec","input":"","status":"in_progress"}}),
            json!({"type":"response.custom_tool_call_input.delta","output_index":0,"item_id":"fc","delta":raw}),
            json!({"type":"response.custom_tool_call_input.done","output_index":0,"item_id":"fc","input":raw}),
            json!({"type":"response.output_item.done","output_index":0,"item":{"type":"custom_tool_call","id":"fc","call_id":"c","name":"exec","input":raw,"status":"completed"}}),
        ];
        let mut frames = Vec::new();
        for event in events {
            frames.extend(provider.push_line(&ctx, data_line(event)).unwrap());
        }
        let arguments = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallArgumentsDelta { arguments, .. } => {
                    Some(arguments.as_str())
                }
                _ => None,
            })
            .collect::<String>();
        assert_eq!(
            crate::provider_compat::custom_tools::custom_input(&arguments).as_deref(),
            Some(raw)
        );
    }

    #[test]
    fn chat_signature_waits_for_named_tool_header() {
        let mut emitter = OpenAIChatClientEmitter::default();
        assert!(emitter
            .emit(CanonicalStreamFrame {
                id: "r".into(),
                model: "gemini".into(),
                event: CanonicalStreamEvent::ToolCallSignature {
                    index: 0,
                    signature: "signed".into()
                }
            })
            .unwrap()
            .is_empty());
        let output = emitter
            .emit(CanonicalStreamFrame {
                id: "r".into(),
                model: "gemini".into(),
                event: CanonicalStreamEvent::ToolCallStart {
                    index: 0,
                    call_id: "c".into(),
                    name: "exec".into(),
                },
            })
            .unwrap();
        let output = String::from_utf8(output).unwrap();
        let tool = output
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .find_map(|event| event.pointer("/choices/0/delta/tool_calls/0").cloned())
            .unwrap();
        assert_eq!(tool["id"], "c");
        assert_eq!(tool["function"]["name"], "exec");
        assert_eq!(
            tool["extra_content"]["google"]["thought_signature"],
            "signed"
        );
    }

    #[test]
    fn chat_repeated_tool_header_continues_unfinished_arguments_at_new_wire_index() {
        let mut provider = OpenAIChatProviderState::default();
        let mut frames = Vec::new();
        for call in [
            json!({"index":0,"id":"call_1","function":{"name":"exec","arguments":"{\"cmd\":\"ls"}}),
            json!({"index":1,"id":"call_1","function":{"name":"exec","arguments":" -la\"}"}}),
        ] {
            frames.extend(
                provider
                    .push_line(
                        &json!({}),
                        data_line(json!({
                            "choices":[{"index":0,"delta":{"tool_calls":[call]}}]
                        })),
                    )
                    .unwrap(),
            );
        }
        let starts = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallStart {
                    index,
                    call_id,
                    name,
                } => Some((*index, call_id.as_str(), name.as_str())),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(starts, vec![(0, "call_1", "exec")]);
        let deltas = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallArgumentsDelta { index, arguments } => {
                    Some((*index, arguments.as_str()))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(deltas, vec![(0, "{\"cmd\":\"ls"), (0, " -la\"}")]);
    }

    fn chat_tool_frames(calls: &[Value]) -> Vec<CanonicalStreamFrame> {
        let mut provider = OpenAIChatProviderState::default();
        calls
            .iter()
            .flat_map(|call| {
                provider
                    .push_line(
                        &json!({}),
                        data_line(json!({
                            "choices":[{"index":0,"delta":{"tool_calls":[call]}}]
                        })),
                    )
                    .unwrap()
            })
            .collect()
    }

    fn chat_started_calls(frames: &[CanonicalStreamFrame]) -> Vec<(usize, String, String)> {
        frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallStart {
                    index,
                    call_id,
                    name,
                } => Some((*index, call_id.clone(), name.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn chat_repeated_tool_header_keeps_complete_or_ambiguous_calls_separate() {
        let repeated =
            json!({"index":1,"id":"call_1","function":{"name":"exec","arguments":"{\"next\":2}"}});
        for whole in [
            "{}",
            "[]",
            "null",
            "false",
            "42",
            "\"text\"",
            " {\"nested\":[{\"x\":\"}\"}]} \n",
        ] {
            let frames = chat_tool_frames(&[
                json!({"index":0,"id":"call_1","function":{"name":"exec","arguments":whole}}),
                repeated.clone(),
            ]);
            assert_eq!(
                chat_started_calls(&frames).len(),
                2,
                "whole arguments: {whole}"
            );
        }
        for second in [
            json!({"index":1,"id":"call_2","function":{"name":"exec","arguments":"{}"}}),
            json!({"index":1,"id":"call_1","function":{"name":"read","arguments":"{}"}}),
            json!({"index":1,"function":{"name":"exec","arguments":"{}"}}),
            json!({"index":1,"id":"","function":{"name":"exec","arguments":"{}"}}),
            json!({"index":1,"id":"call_1","function":{"arguments":"{}"}}),
            json!({"index":1,"id":"call_1","function":{"name":"","arguments":"{}"}}),
        ] {
            let repeated_name = second["function"]["name"]
                .as_str()
                .filter(|name| !name.is_empty())
                .unwrap_or("exec");
            let frames = chat_tool_frames(&[
                json!({"index":0,"id":"call_1","function":{"name":"exec","arguments":"{\"first\":"}}),
                second.clone(),
                json!({"index":1,"id":"call_1","function":{"name":repeated_name}}),
            ]);
            assert!(
                chat_started_calls(&frames)
                    .iter()
                    .any(|(index, _, name)| *index == 1 && name == repeated_name),
                "ambiguous header: {second}"
            );
            assert!(frames.iter().any(|frame| matches!(&frame.event,
                CanonicalStreamEvent::ToolCallArgumentsDelta { index: 1, arguments } if arguments == "{}")));
        }
        for prefix in ["{\"x\":no", "{\"x\":}", "{} trailing"] {
            let frames = chat_tool_frames(&[
                json!({"index":0,"id":"call_1","function":{"name":"exec","arguments":prefix}}),
                repeated.clone(),
            ]);
            assert_eq!(
                chat_started_calls(&frames).len(),
                2,
                "invalid arguments: {prefix}"
            );
        }
        let oversized = format!("{{\"x\":\"{}", "x".repeat(1024 * 1024));
        let frames = chat_tool_frames(&[
            json!({"index":0,"id":"call_1","function":{"name":"exec","arguments":oversized}}),
            repeated,
        ]);
        assert_eq!(chat_started_calls(&frames).len(), 2);
    }

    #[test]
    fn round8_cross_confirmed_tool_name_cannot_change_identity() {
        for context in [
            json!({}),
            json!({"original_request_body":{"tools":[
                {"type":"function","name":"exec","parameters":{"type":"object"}},
                {"type":"function","name":"read","parameters":{"type":"object"}}
            ]}}),
        ] {
            let mut provider = OpenAIChatProviderState::default();
            let frames = provider
                .push_line(
                    &context,
                    data_line(json!({"choices":[{"delta":{"tool_calls":[
                        {"index":0,"id":"call_1","function":{"name":"exec","arguments":"{}"}}
                    ]}}]})),
                )
                .unwrap();
            assert_eq!(
                chat_started_calls(&frames),
                vec![(0, "call_1".into(), "exec".into())]
            );
            let error = provider
                .push_line(
                    &context,
                    data_line(json!({"choices":[{"delta":{"tool_calls":[
                        {"index":0,"id":"call_1","function":{"name":"read"}}
                    ]}}]})),
                )
                .unwrap_err();
            assert!(format!("{error}").contains("tool name changed after confirmation"));
        }
    }

    #[test]
    fn chat_repeated_tool_header_does_not_merge_after_interleaving_or_parallel_headers() {
        let frames = chat_tool_frames(&[
            json!({"index":0,"id":"call_1","function":{"name":"exec","arguments":"{\"first\":"}}),
            json!({"index":1,"id":"call_2","function":{"name":"read","arguments":"{\"other\":1}"}}),
            json!({"index":2,"id":"call_1","function":{"name":"exec","arguments":"{\"last\":2}"}}),
            json!({"index":0,"function":{"arguments":"0}"}}),
        ]);
        assert_eq!(
            chat_started_calls(&frames),
            vec![
                (0, "call_1".into(), "exec".into()),
                (1, "call_2".into(), "read".into()),
                (2, "call_1".into(), "exec".into()),
            ]
        );
        let mut arguments = BTreeMap::<usize, String>::new();
        for frame in &frames {
            if let CanonicalStreamEvent::ToolCallArgumentsDelta {
                index,
                arguments: delta,
            } = &frame.event
            {
                arguments.entry(*index).or_default().push_str(delta);
            }
        }
        assert_eq!(arguments.get(&0).unwrap(), "{\"first\":0}");
        assert_eq!(arguments.get(&1).unwrap(), "{\"other\":1}");
        assert_eq!(arguments.get(&2).unwrap(), "{\"last\":2}");

        let mut provider = OpenAIChatProviderState::default();
        let frames = provider
            .push_line(
                &json!({}),
                data_line(json!({"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"call_1","function":{"name":"exec","arguments":""}},
                    {"index":1,"id":"call_1","function":{"name":"exec","arguments":""}}
                ]}}]})),
            )
            .unwrap();
        assert_eq!(chat_started_calls(&frames).len(), 2);
    }

    #[test]
    fn chat_repeated_tool_header_requires_unambiguous_original_identity_and_index() {
        for first in [
            json!({"index":0,"function":{"name":"exec","arguments":"{\"x\":"}}),
            json!({"index":0,"id":"","function":{"name":"exec","arguments":"{\"x\":"}}),
            json!({"index":0,"id":"call_1","function":{"arguments":"{\"x\":"}}),
            json!({"index":0,"id":"call_1","function":{"name":"","arguments":"{\"x\":"}}),
            json!({"id":"call_1","function":{"name":"exec","arguments":"{\"x\":"}}),
        ] {
            let frames = chat_tool_frames(&[
                first.clone(),
                json!({"index":1,"id":"call_1","function":{"name":"exec","arguments":"{\"y\":2}"}}),
                json!({"index":0,"id":"call_1","function":{"name":"exec","arguments":"1}"}}),
            ]);
            assert_eq!(
                chat_started_calls(&frames).len(),
                2,
                "initial header: {first}"
            );
        }
        let frames = chat_tool_frames(&[
            json!({"index":4,"id":"call_1","function":{"name":"exec","arguments":"{\"x\":"}}),
            json!({"id":"call_1","function":{"name":"exec","arguments":"{\"y\":2}"}}),
        ]);
        assert_eq!(chat_started_calls(&frames).len(), 2);
    }

    #[test]
    fn chat_repeated_tool_header_streams_one_call_to_responses_claude_and_gemini() {
        use crate::formats::shared::stream_core::StreamingStandardFormatMatrix;
        for target in [
            "openai:responses",
            "claude:messages",
            "gemini:generate_content",
        ] {
            let context = json!({"provider_api_format":"openai:chat","client_api_format":target});
            let mut matrix = StreamingStandardFormatMatrix::default();
            let chunks = [
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"exec","arguments":"{\"cmd\":\"a\\"}}]}}]}),
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":4,"id":"call_1","function":{"name":"exec","arguments":""}}]}}]}),
                json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":4,"function":{"arguments":"\"b\"}"}}]}}]}),
                json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}),
            ];
            let mut output = Vec::new();
            for (index, chunk) in chunks.iter().enumerate() {
                let emitted = matrix
                    .transform_event(&context, None, &chunk.to_string())
                    .unwrap();
                if index == 2 && target != "gemini:generate_content" {
                    let text = String::from_utf8_lossy(&emitted);
                    assert!(
                        text.contains("delta"),
                        "continuation should stream before finish: {target}: {text}"
                    );
                    assert!(
                        !text.contains("output_item.added")
                            && !text.contains("content_block_start")
                    );
                }
                output.extend(emitted);
            }
            output.extend(matrix.transform_event(&context, None, "[DONE]").unwrap());
            output.extend(matrix.finish(&context).unwrap());
            let text = String::from_utf8(output).unwrap();
            let events = text
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|data| serde_json::from_str::<Value>(data).ok())
                .collect::<Vec<_>>();
            match target {
                "openai:responses" => {
                    let items = events
                        .iter()
                        .filter(|event| event["type"] == "response.output_item.done")
                        .map(|event| &event["item"])
                        .filter(|item| item["type"] == "function_call")
                        .collect::<Vec<_>>();
                    assert_eq!(items.len(), 1, "{text}");
                    assert_eq!(items[0]["call_id"], "call_1");
                    assert_eq!(items[0]["arguments"], "{\"cmd\":\"a\\\"b\"}");
                    assert_eq!(
                        events
                            .iter()
                            .find(|event| event["type"] == "response.completed")
                            .unwrap()["response"]["usage"]["total_tokens"],
                        10
                    );
                }
                "claude:messages" => {
                    assert_eq!(
                        events
                            .iter()
                            .filter(|event| event["type"] == "content_block_start"
                                && event["content_block"]["type"] == "tool_use")
                            .count(),
                        1,
                        "{text}"
                    );
                    let arguments = events
                        .iter()
                        .filter_map(|event| event["delta"]["partial_json"].as_str())
                        .collect::<String>();
                    assert_eq!(arguments, "{\"cmd\":\"a\\\"b\"}");
                    let usage = &events
                        .iter()
                        .find(|event| event["type"] == "message_delta")
                        .unwrap()["usage"];
                    assert_eq!(usage["output_tokens"], 3);
                }
                _ => {
                    let calls = events
                        .iter()
                        .filter_map(|event| event["candidates"][0]["content"]["parts"].as_array())
                        .flatten()
                        .filter_map(|part| part.get("functionCall"))
                        .collect::<Vec<_>>();
                    assert_eq!(calls.len(), 1, "{text}");
                    assert_eq!(calls[0]["name"], "exec");
                    assert_eq!(calls[0]["args"], json!({"cmd":"a\"b"}));
                    assert!(events
                        .iter()
                        .any(|event| event["usageMetadata"]["totalTokenCount"] == 10));
                }
            }
        }
    }

    #[test]
    fn chat_repeated_tool_header_rewriter_handles_byte_splits_without_changing_native_mode() {
        use crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter;
        let native = json!({"provider_api_format":"openai:chat","client_api_format":"openai:chat","needs_conversion":false});
        let context = json!({"provider_api_format":"openai:chat","client_api_format":"openai:responses","needs_conversion":true});
        let mut wire = Vec::new();
        for chunk in [
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"exec","arguments":"{\"cmd\":\"你\\"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":4,"id":"call_1","function":{"name":"exec","arguments":"\"好\"}"}}]}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]}),
        ] {
            wire.extend(data_line(chunk));
            wire.push(b'\n');
        }
        wire.extend_from_slice(b"data: [DONE]\n\n");
        let mut native_rewriter = maybe_build_ai_surface_stream_rewriter(Some(&native)).unwrap();
        let mut native_output = native_rewriter.push_chunk(&wire).unwrap();
        native_output.extend(native_rewriter.finish().unwrap());
        assert_eq!(native_output, wire);
        assert!(native_rewriter.take_response_adaptation_report().is_none());
        for split in 0..=wire.len() {
            let mut rewriter = maybe_build_ai_surface_stream_rewriter(Some(&context)).unwrap();
            let mut output = rewriter.push_chunk(&wire[..split]).unwrap();
            output.extend(rewriter.push_chunk(&wire[split..]).unwrap());
            output.extend(rewriter.finish().unwrap());
            let text = String::from_utf8(output).unwrap();
            let events = text
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .collect::<Vec<_>>();
            let items = events
                .iter()
                .filter(|event| event["type"] == "response.output_item.done")
                .map(|event| &event["item"])
                .filter(|item| item["type"] == "function_call")
                .collect::<Vec<_>>();
            assert_eq!(items.len(), 1, "split {split}");
            assert_eq!(
                items[0]["arguments"], "{\"cmd\":\"你\\\"好\"}",
                "split {split}"
            );
        }
    }

    #[test]
    fn chat_repeated_tool_header_sync_aggregation_keeps_one_complete_call() {
        use crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response;
        let mut wire = Vec::new();
        for chunk in [
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"exec","arguments":"{\"cmd\":\"ls"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":4,"id":"call_1","function":{"name":"exec","arguments":" -la\"}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}),
        ] {
            wire.extend(data_line(chunk));
            wire.push(b'\n');
        }
        wire.extend_from_slice(b"data: [DONE]\n\n");
        let response = aggregate_openai_chat_stream_sync_response(&wire).unwrap();
        let calls = response["choices"][0]["message"]["tool_calls"]
            .as_array()
            .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], "call_1");
        assert_eq!(calls[0]["function"]["arguments"], "{\"cmd\":\"ls -la\"}");
        assert_eq!(response["usage"]["total_tokens"], 10);
    }

    #[test]
    fn chat_repeated_tool_header_sync_aggregation_isolates_choices_and_keeps_separate_calls() {
        use crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response;
        let mut wire = Vec::new();
        for choices in [
            json!([
                {"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"exec","arguments":"{\"left\":"}}]}},
                {"index":1,"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"exec","arguments":"{\"right\":"}}]}}
            ]),
            json!([
                {"index":0,"delta":{"tool_calls":[{"index":4,"id":"call_1","function":{"name":"exec","arguments":"1}"}}]}},
                {"index":1,"delta":{"tool_calls":[{"index":4,"id":"call_1","function":{"name":"exec","arguments":"2}"}}]}}
            ]),
            json!([
                {"index":0,"delta":{"tool_calls":[{"index":5,"id":"call_1","function":{"name":"exec","arguments":"{}"}}]},"finish_reason":"tool_calls"},
                {"index":1,"delta":{},"finish_reason":"tool_calls"}
            ]),
        ] {
            wire.extend(data_line(json!({"choices":choices})));
            wire.push(b'\n');
        }
        let response = aggregate_openai_chat_stream_sync_response(&wire).unwrap();
        let choices = response["choices"].as_array().unwrap();
        assert_eq!(choices.len(), 2);
        let first_calls = choices[0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(first_calls.len(), 2);
        assert_eq!(first_calls[0]["function"]["arguments"], "{\"left\":1}");
        assert_eq!(first_calls[1]["function"]["arguments"], "{}");
        let second_calls = choices[1]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(second_calls.len(), 1);
        assert_eq!(second_calls[0]["function"]["arguments"], "{\"right\":2}");
    }

    #[test]
    fn chat_stream_selects_first_readable_choice_without_mixing_other_outputs() {
        let mut provider = OpenAIChatProviderState::default();
        let records = [
            json!({"choices":[{"delta":{"role":"assistant"}}]}),
            json!({"choices":[
                {"index":"1","delta":{"content":"first","tool_calls":[{"index":0,"id":"chosen","function":{"name":"right","arguments":"{}"}}]}},
                {"index":0,"delta":{"content":"wrong","tool_calls":[{"index":0,"id":"other","function":{"name":"wrong","arguments":"{}"}}]},"finish_reason":"length"}
            ]}),
            json!({"choices":[{"index":1.0,"delta":{"content":" continued"}}]}),
            json!({"choices":[{"index":null,"delta":{"content":"!"}}]}),
            json!({"choices":[{"index":1,"delta":{},"finish_reason":"tool_calls"}]}),
        ];
        let mut frames = Vec::new();
        for record in records {
            frames.extend(provider.push_line(&json!({}), data_line(record)).unwrap());
        }
        frames.extend(provider.finish(&json!({})).unwrap());
        let text = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::TextDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        let calls = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ToolCallStart { call_id, name, .. } => {
                    Some((call_id.as_str(), name.as_str()))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(text, "first continued!");
        assert_eq!(calls, vec![("chosen", "right")]);
        assert!(frames.iter().any(|frame| matches!(&frame.event,
            CanonicalStreamEvent::Finish { finish_reason: Some(reason), .. } if reason == "tool_calls")));
    }

    fn terminal_frames(frames: Vec<CanonicalStreamFrame>) -> Vec<CanonicalStreamFrame> {
        frames
            .into_iter()
            .filter(|frame| {
                matches!(
                    frame.event,
                    CanonicalStreamEvent::Start
                        | CanonicalStreamEvent::UnknownEvent(_)
                        | CanonicalStreamEvent::Finish { .. }
                )
            })
            .collect()
    }

    fn assert_no_responses_observation_content(state: &OpenAIResponsesProviderState) {
        assert!(state.text_parts.is_empty());
        assert_eq!(state.reasoning.capacity(), 0);
        assert!(state.reasoning_parts.is_empty());
        assert!(state
            .tool_calls
            .values()
            .all(|tool| tool.arguments.capacity() == 0));
        assert!(state.tool_results.is_empty());
        assert!(state.image_item_keys.is_empty());
        assert!(state
            .opaque_completed_item_keys
            .iter()
            .all(|key| matches!(key, OpenAIResponsesOutputItemKey::Digest(_))));
    }

    #[test]
    fn openai_responses_terminal_observation_does_not_retain_long_stream_content() {
        let context = json!({"provider_api_format": "openai:responses"});
        let mut observed = OpenAIResponsesProviderState::terminal_observation();
        let mut full = OpenAIResponsesProviderState::default();
        let initial = json!({
            "type": "response.output_item.added", "output_index": 0,
            "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read", "arguments": ""}
        });
        assert_eq!(
            observed.push_event(&context, &initial).unwrap(),
            terminal_frames(full.push_event(&context, &initial).unwrap())
        );
        let text = "x".repeat(1024);
        let events = [
            json!({"type": "response.output_text.delta", "delta": text, "output_index": 3}),
            json!({"type": "response.reasoning_summary_text.delta", "delta": text, "summary_index": 0}),
            json!({"type": "response.function_call_arguments.delta", "delta": text, "output_index": 0}),
            json!({"type": "response.custom_tool_call_input.delta", "delta": text, "output_index": 1}),
            json!({"type": "response.function_call_output.delta", "delta": text, "output_index": 2, "call_id": "call_1"}),
        ];
        for iteration in 0..2048 {
            for event in &events {
                let frames = observed.push_event(&context, event).unwrap();
                assert!(frames.is_empty());
                if iteration < 32 {
                    assert_eq!(
                        frames,
                        terminal_frames(full.push_event(&context, event).unwrap())
                    );
                }
            }
            assert_no_responses_observation_content(&observed);
        }
        assert_eq!(observed.tool_calls.len(), 2);
        assert_eq!(observed.tool_index_by_key, full.tool_index_by_key);
        assert!(full.text_parts.values().any(|text| text.len() == 32 * 1024));
        assert_eq!(full.reasoning.len(), 32 * 1024);
        assert_eq!(full.reasoning_parts[&0].len(), 32 * 1024);
        assert_eq!(full.tool_calls[&0].arguments.len(), 32 * 1024);
        assert!(!full.tool_results.is_empty());
        assert_eq!(
            observed.finish(&context).unwrap(),
            full.finish(&context).unwrap()
        );
    }

    #[test]
    fn openai_responses_terminal_observation_skips_completed_content_and_images() {
        let context = json!({});
        let text = "x".repeat(64 * 1024);
        let items = [
            json!({"type": "message", "content": [{"type": "output_text", "text": text}]}),
            json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": text}]}),
            json!({"type": "custom_tool_call", "input": text, "name": "custom"}),
            json!({"type": "shell_call", "action": {"command": text}}),
            json!({"type": "apply_patch_call", "operation": {"patch": text}}),
            json!({"type": "computer_call", "action": {"keys": [text]}}),
            json!({"type": "function_call_output", "output": text}),
            json!({"type": "custom_tool_call_output", "output": {"text": text}}),
            json!({"type": "image_generation_call", "result": text, "status": "completed"}),
        ];
        let mut observed = OpenAIResponsesProviderState::terminal_observation();
        let mut full = OpenAIResponsesProviderState::default();
        for (index, item) in items.iter().enumerate() {
            let event =
                json!({"type": "response.output_item.done", "output_index": index, "item": item});
            assert_eq!(
                observed.push_event(&context, &event).unwrap(),
                terminal_frames(full.push_event(&context, &event).unwrap())
            );
            assert_no_responses_observation_content(&observed);
        }
        let completed = json!({"type": "response.completed", "response": {
            "id": "resp_complete", "model": "model", "service_tier": "Priority",
            "output": items, "usage": {"input_tokens": 100, "output_tokens": 20, "input_tokens_details": {"cached_tokens": 0}}
        }});
        assert_eq!(
            observed.push_event(&context, &completed).unwrap(),
            terminal_frames(full.push_event(&context, &completed).unwrap())
        );
        assert_eq!(observed.actual_service_tier(), Some("priority"));
        assert_no_responses_observation_content(&observed);
    }

    #[test]
    fn openai_responses_terminal_observation_hashes_opaque_keys_without_changing_deduplication() {
        let context = json!({});
        let text = "x".repeat(64 * 1024);
        let items = [
            json!({"type": "future_item", "id": "id:with:separators", "encrypted_content": text}),
            json!({"type": "compaction", "encrypted_content": text}),
            json!({"type": "future_item", "payload": {"text": text, "escaped": "\n\"\\"}}),
        ];
        let mut observed = OpenAIResponsesProviderState::terminal_observation();
        let mut full = OpenAIResponsesProviderState::default();
        for item in &items {
            let object = item.as_object().unwrap();
            let normal_key = OpenAIResponsesProviderState::output_item_key(object);
            let expected: [u8; 32] = Sha256::digest(normal_key.as_bytes()).into();
            let OpenAIResponsesOutputItemKey::Digest(actual) =
                observed.retained_output_item_key(object)
            else {
                panic!("observation must retain only an opaque item digest");
            };
            assert_eq!(actual, expected);
            let event = json!({"type": "response.output_item.done", "item": item});
            for _ in 0..2 {
                assert_eq!(
                    observed.push_event(&context, &event).unwrap(),
                    terminal_frames(full.push_event(&context, &event).unwrap())
                );
            }
        }
        assert_eq!(observed.opaque_completed_item_keys.len(), items.len());
        assert_no_responses_observation_content(&observed);
        let mut final_items = items.to_vec();
        final_items.push(json!({"type": "future_item", "id": "new_item"}));
        let final_event =
            json!({"type": "response.completed", "response": {"output": final_items}});
        let frames = observed.push_event(&context, &final_event).unwrap();
        assert_eq!(
            frames,
            terminal_frames(full.push_event(&context, &final_event).unwrap())
        );
        assert_eq!(
            frames
                .iter()
                .filter(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent(_)))
                .count(),
            1
        );
    }

    #[test]
    fn openai_responses_terminal_observation_preserves_tool_identity_validation() {
        let context = json!({"original_request_body": {"tools": [{
            "type": "namespace", "name": "reports", "description": "Reporting tools", "tools": [{
                "type": "function", "name": "write_report", "parameters": {"type": "object"}
            }]
        }]}});
        let expected_alias = NamespaceToolAliases::from_report_context(&context)
            .chat_name("reports", "write_report")
            .expect("fixture must contain a valid namespace tool")
            .to_owned();
        let mut observed = OpenAIResponsesProviderState::terminal_observation();
        let mut full = OpenAIResponsesProviderState::default();
        let events = [
            json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 0, "delta": "{"}),
            json!({"type": "response.output_item.added", "output_index": 0, "item": {
                "type": "function_call", "id": "fc_1", "namespace": "reports", "name": "write_report", "arguments": ""
            }}),
            json!({"type": "response.function_call_arguments.done", "item_id": "fc_1", "call_id": "call_1", "namespace": "reports", "arguments": "{}"}),
            json!({"type": "response.function_call_output.delta", "call_id": "call_1", "output_index": 7, "delta": "result"}),
            json!({"type": "response.function_call_arguments.done", "item_id": "fc_other", "name": "ordinary", "arguments": "{}"}),
            json!({"type": "response.function_call_arguments.done", "item_id": "fc_1", "namespace": "missing", "arguments": "{}"}),
            json!({"type": "response.output_item.done", "item": {
                "type": "function_call", "id": "invalid", "name": "read", "caller": {"type": "future"}, "arguments": "{}"
            }}),
            json!({"type": "response.output_item.done", "item": {"content": "missing type"}}),
            json!({"type": "response.future.delta", "payload": "unsupported"}),
        ];
        let mut unknowns = 0;
        for (step, event) in events.into_iter().enumerate() {
            let frames = observed.push_event(&context, &event).unwrap();
            assert_eq!(
                frames,
                terminal_frames(full.push_event(&context, &event).unwrap())
            );
            unknowns += frames
                .iter()
                .filter(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent(_)))
                .count();
            assert_eq!(observed.tool_index_by_key, full.tool_index_by_key);
            assert_eq!(observed.last_tool_index, full.last_tool_index);
            assert_eq!(observed.tool_calls.len(), full.tool_calls.len());
            for (index, tool) in &observed.tool_calls {
                assert_eq!(tool.name, full.tool_calls[index].name);
                assert_eq!(tool.call_id, full.tool_calls[index].call_id);
            }
            if step == 1 || step == 2 {
                assert_eq!(unknowns, 0);
                assert_eq!(observed.tool_calls[&0].name, expected_alias);
                assert_eq!(
                    observed.tool_calls[&0].call_id,
                    if step == 1 { "" } else { "call_1" }
                );
            }
            assert_no_responses_observation_content(&observed);
        }
        assert_eq!(unknowns, 4);
        assert_eq!(
            observed.finish(&context).unwrap(),
            full.finish(&context).unwrap()
        );
    }

    #[test]
    fn openai_chat_terminal_observation_does_not_buffer_arguments_before_identity() {
        let context = json!({});
        let mut observed = OpenAIChatProviderState::terminal_observation();
        let mut full = OpenAIChatProviderState::default();
        let delta = json!({"choices": [{"delta": {
            "content": "x".repeat(1024), "reasoning_content": "r".repeat(1024),
            "tool_calls": [{"index": 0, "function": {"arguments": "a".repeat(1024)}}]
        }}]});
        for iteration in 0..2048 {
            let frames = observed
                .push_line(&context, data_line(delta.clone()))
                .unwrap();
            if iteration < 32 {
                assert_eq!(
                    frames,
                    terminal_frames(full.push_line(&context, data_line(delta.clone())).unwrap())
                );
            }
            assert!(observed.tool_calls.is_empty());
        }
        assert_eq!(full.tool_calls[&0].pending_arguments.len(), 32 * 1024);
        for event in [
            json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read", "arguments": "end"}}]}}]}),
            json!({"choices": [{"delta": {"future": "unknown"}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            json!({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 0}}, "service_tier": "Flex"}),
        ] {
            assert_eq!(
                observed
                    .push_line(&context, data_line(event.clone()))
                    .unwrap(),
                terminal_frames(full.push_line(&context, data_line(event)).unwrap())
            );
        }
        assert_eq!(observed.actual_service_tier(), Some("flex"));
        assert!(observed.tool_calls.is_empty());
        assert_eq!(
            observed.finish(&context).unwrap(),
            full.finish(&context).unwrap()
        );
    }

    fn response_sequence_numbers(sse: &str) -> Vec<u64> {
        let mut sequence_numbers = Vec::new();
        for payload in sse.lines().filter_map(|line| line.strip_prefix("data: ")) {
            let Ok(value) = serde_json::from_str::<Value>(payload) else {
                continue;
            };
            let Some(ty) = value.get("type").and_then(Value::as_str) else {
                continue;
            };
            if !ty.starts_with("response.") {
                continue;
            }
            if let Some(sequence_number) = value.get("sequence_number").and_then(Value::as_u64) {
                sequence_numbers.push(sequence_number);
            }
        }
        sequence_numbers
    }

    fn response_reasoning_text_done_parts(sse: &str) -> Vec<(u64, String)> {
        let mut parts = Vec::new();
        for block in sse.split("\n\n") {
            let mut event_name = None;
            let mut data = None;
            for line in block.lines() {
                if let Some(value) = line.strip_prefix("event: ") {
                    event_name = Some(value);
                } else if let Some(value) = line.strip_prefix("data: ") {
                    data = Some(value);
                }
            }
            if event_name != Some("response.reasoning_text.done") {
                continue;
            }
            let Some(data) = data else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            let Some(part_index) = value
                .get("content_index")
                .or_else(|| value.get("summary_index"))
                .and_then(Value::as_u64)
            else {
                continue;
            };
            let Some(text) = value.get("text").and_then(Value::as_str) else {
                continue;
            };
            parts.push((part_index, text.to_string()));
        }
        parts
    }

    fn openai_chat_tool_call_indices(sse: &str) -> Vec<u64> {
        let mut indices = Vec::new();
        for payload in sse.lines().filter_map(|line| line.strip_prefix("data: ")) {
            let Ok(value) = serde_json::from_str::<Value>(payload) else {
                continue;
            };
            let Some(tool_calls) = value
                .pointer("/choices/0/delta/tool_calls")
                .and_then(Value::as_array)
            else {
                continue;
            };
            for tool_call in tool_calls {
                if let Some(index) = tool_call.get("index").and_then(Value::as_u64) {
                    indices.push(index);
                }
            }
        }
        indices
    }

    #[test]
    fn openai_chat_provider_state_emits_unknown_events_for_unrecognized_deltas() {
        let mut state = OpenAIChatProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "id": "chatcmpl_unknown_123",
                    "model": "gpt-5.4",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "future_delta_type": {
                                "payload": true
                            }
                        }
                    }]
                })),
            )
            .expect("unknown delta should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::UnknownEvent(ref payload)
                if payload.get("delta")
                    .and_then(|delta| delta.get("future_delta_type"))
                    .is_some()
        )));
    }

    #[test]
    fn openai_chat_provider_state_reads_openrouter_reasoning_once() {
        let mut state = OpenAIChatProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "id": "gen-openrouter-123",
                    "model": "stealth/ox-alpha",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "content": "",
                            "role": "assistant",
                            "reasoning": " me translate the",
                            "reasoning_details": [{
                                "type": "reasoning.text",
                                "text": " me translate the",
                                "format": "unknown",
                                "index": 0
                            }]
                        },
                        "finish_reason": Value::Null
                    }]
                })),
            )
            .expect("openrouter reasoning delta should parse");

        let reasoning = frames
            .iter()
            .filter_map(|frame| match frame.event {
                CanonicalStreamEvent::ReasoningDelta(ref text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        // `reasoning` and `reasoning_details` repeat the same text, so only one
        // of the two may reach the client.
        assert_eq!(reasoning, vec![" me translate the"]);
        assert!(!frames
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent(_))));
    }

    #[test]
    fn openai_chat_provider_state_still_reads_deepseek_reasoning_content() {
        let mut state = OpenAIChatProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "id": "chatcmpl-deepseek",
                    "model": "deepseek-reasoner",
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "reasoning_content": "let me work it out"},
                        "finish_reason": Value::Null
                    }]
                })),
            )
            .expect("deepseek reasoning delta should parse");

        let reasoning = frames
            .iter()
            .filter_map(|frame| match frame.event {
                CanonicalStreamEvent::ReasoningDelta(ref text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(reasoning, vec!["let me work it out"]);
        // A single reasoning block carries no index, so nothing may close a part.
        assert!(!frames
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::ReasoningSummaryDone)));
        assert!(!frames
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent(_))));
    }

    #[test]
    fn openai_chat_provider_state_splits_reasoning_details_on_block_index() {
        let mut state = OpenAIChatProviderState::default();
        let report_context = json!({});
        let reasoning_chunk = |index: u64, text: &str| {
            data_line(json!({
                "id": "gen-openrouter-123",
                "model": "stealth/ox-alpha",
                "choices": [{
                    "index": 0,
                    "delta": {
                        "content": "",
                        "role": "assistant",
                        "reasoning_details": [{
                            "type": "reasoning.text",
                            "text": text,
                            "index": index
                        }]
                    },
                    "finish_reason": Value::Null
                }]
            }))
        };
        let mut frames = state
            .push_line(&report_context, reasoning_chunk(0, "first"))
            .expect("first reasoning block should parse");
        frames.extend(
            state
                .push_line(&report_context, reasoning_chunk(1, "second"))
                .expect("second reasoning block should parse"),
        );

        let reasoning = frames
            .iter()
            .filter_map(|frame| match frame.event {
                CanonicalStreamEvent::ReasoningDelta(ref text) => Some(text.as_str()),
                CanonicalStreamEvent::ReasoningSummaryDone => Some("<part-done>"),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(reasoning, vec!["first", "<part-done>", "second"]);
    }

    #[test]
    fn openai_chat_reasoning_only_stream_reaches_responses_clients() {
        // Regression: OpenRouter streams a long reasoning phase as chunks whose
        // `delta.content` is an empty string and whose text sits under
        // `reasoning`.  Dropping those chunks left Responses clients with
        // nothing after `response.in_progress` until they timed the stream out.
        let mut state = OpenAIChatProviderState::default();
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let report_context = json!({});
        let mut bytes = Vec::new();
        for piece in ["Let", " me think."] {
            let frames = state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "id": "gen-openrouter-123",
                        "model": "stealth/ox-alpha",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "content": "",
                                "role": "assistant",
                                "reasoning": piece,
                                "reasoning_details": [{
                                    "type": "reasoning.text",
                                    "text": piece,
                                    "format": "unknown",
                                    "index": 0
                                }]
                            },
                            "finish_reason": Value::Null
                        }]
                    })),
                )
                .expect("reasoning chunk should parse");
            for frame in frames {
                bytes.extend(emitter.emit(frame).expect("frame should encode"));
            }
        }

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("event: response.reasoning_text.delta\n"));
        assert!(!sse.contains("event: response.reasoning_summary_text.delta\n"));
        assert!(sse.contains("\"delta\":\"Let\""));
        assert!(sse.contains("\"delta\":\" me think.\""));
    }

    #[test]
    fn openai_chat_provider_state_waits_for_real_tool_call_identity() {
        let mut state = OpenAIChatProviderState::default();
        let report_context = json!({});
        let mut frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "id": "chatcmpl_tool_123",
                    "model": "deepseek-v4-flash",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": {"arguments": "{\"path\":"}
                            }]
                        }
                    }]
                })),
            )
            .expect("arguments-first delta should parse");
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "id": "chatcmpl_tool_123",
                        "model": "deepseek-v4-flash",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "function": {"name": "security_scan", "arguments": "\"src\"}"}
                                }]
                            }
                        }]
                    })),
                )
                .expect("name delta should parse"),
        );

        assert!(!frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart { .. }
                | CanonicalStreamEvent::ToolCallArgumentsDelta { .. }
        )));

        let identified = state
            .push_line(
                &report_context,
                data_line(json!({
                    "id": "chatcmpl_tool_123",
                    "model": "deepseek-v4-flash",
                    "choices": [{
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "id": "call_security_123"}]}
                    }]
                })),
            )
            .expect("id delta should parse");

        assert!(matches!(
            identified.first().map(|frame| &frame.event),
            Some(CanonicalStreamEvent::ToolCallStart { call_id, name, .. })
                if call_id == "call_security_123" && name == "security_scan"
        ));
        assert!(matches!(
            identified.get(1).map(|frame| &frame.event),
            Some(CanonicalStreamEvent::ToolCallArgumentsDelta { arguments, .. })
                if arguments == "{\"path\":\"src\"}"
        ));
    }

    #[test]
    fn openai_responses_provider_state_emits_unknown_events_for_unknown_response_types() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.future.delta",
                    "response": {
                        "id": "resp_unknown_123",
                        "model": "gpt-5.4"
                    },
                    "delta": {
                        "payload": true
                    }
                })),
            )
            .expect("unknown response event should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::UnknownEvent(ref payload)
                if payload.get("type").and_then(Value::as_str) == Some("response.future.delta")
        )));
    }

    #[test]
    fn openai_responses_provider_state_recognizes_compaction_output_without_index() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let raw_event = json!({
            "type": "response.output_item.done",
            "item": {
                "type": "compaction",
                "encrypted_content": "ENCRYPTED_CONTEXT_COMPACTION_SUMMARY"
            }
        });
        let frames = state
            .push_line(&report_context, data_line(raw_event.clone()))
            .expect("compaction output item should parse");

        assert!(frames.iter().any(|frame| matches!(
            &frame.event,
            CanonicalStreamEvent::OpenAiResponsesOutputItem {
                output_index: None,
                item,
                raw_event: emitted_event,
            } if item["type"] == "compaction" && emitted_event == &raw_event
        )));
        assert!(!frames
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent(_))));

        let terminal = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp-compact",
                        "usage": {
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "total_tokens": 0
                        }
                    }
                })),
            )
            .expect("completed response should parse");
        assert!(terminal
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::Finish { .. })));
        assert!(!terminal
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent(_))));
    }

    #[test]
    fn openai_responses_provider_state_rejects_function_call_provenance() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.output_item.added",
                    "response_id": "resp_ptc_123",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_123",
                        "call_id": "call_123",
                        "status": "completed",
                        "name": "lookup",
                        "arguments": "{}",
                        "caller": {"type": "program", "id": "program_123"}
                    }
                })),
            )
            .expect("function call event should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::UnknownEvent(ref payload)
                if payload.get("caller").is_some()
        )));
        assert!(!frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart { .. }
                | CanonicalStreamEvent::ToolCallArgumentsDelta { .. }
        )));
    }

    #[test]
    fn openai_responses_provider_state_accepts_chat_backed_function_call_metadata() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.output_item.added",
                    "response_id": "resp_chat_metadata_123",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_chat_metadata_123",
                        "call_id": "call_chat_metadata_123",
                        "status": "completed",
                        "name": "lookup",
                        "arguments": "{\"query\":\"aether\"}",
                        "internal_chat_message_metadata_passthrough": {
                            "turn_id": "turn_123"
                        },
                        "metadata": {
                            "source": "chat"
                        }
                    }
                })),
            )
            .expect("chat-backed function call event should parse");

        assert!(!frames
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent(_))));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart {
                index: 0,
                ref call_id,
                ref name,
            } if call_id == "call_chat_metadata_123" && name == "lookup"
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallArgumentsDelta {
                index: 0,
                ref arguments,
            } if arguments == "{\"query\":\"aether\"}"
        )));
    }

    #[test]
    fn openai_responses_provider_state_rejects_unpaired_function_call_metadata() {
        let mut state = OpenAIResponsesProviderState::default();
        let frames = state
            .push_line(
                &json!({}),
                data_line(json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_metadata_only_123",
                        "call_id": "call_metadata_only_123",
                        "status": "completed",
                        "name": "lookup",
                        "arguments": "{}",
                        "metadata": {"semantic": true}
                    }
                })),
            )
            .expect("function call event should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::UnknownEvent(ref payload)
                if payload.get("metadata").is_some()
        )));
        assert!(!frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart { .. }
                | CanonicalStreamEvent::ToolCallArgumentsDelta { .. }
        )));
    }

    #[test]
    fn openai_responses_provider_state_strict_rejects_chat_metadata_for_non_openai_clients() {
        let mut state = OpenAIResponsesProviderState::default();
        let frames = state
            .push_line(
                &json!({"client_api_format": "claude:messages",
                    "routing_execution_policy": {"strict_format_conversion": true}}),
                data_line(json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_chat_metadata_123",
                        "call_id": "call_chat_metadata_123",
                        "status": "completed",
                        "name": "lookup",
                        "arguments": "{}",
                        "metadata": {"source": "chat"},
                        "internal_chat_message_metadata_passthrough": {
                            "turn_id": "turn_123"
                        }
                    }
                })),
            )
            .expect("function call event should parse");

        assert!(frames
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent(_))));
    }

    #[test]
    fn openai_responses_provider_state_treats_failed_event_as_terminal() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.failed",
                    "response": {
                        "id": "resp_failed_123",
                        "model": "gpt-5.4",
                        "status": "failed",
                        "error": {
                            "message": "policy failure",
                            "type": "invalid_request_error",
                            "code": "cyber_policy"
                        }
                    }
                })),
            )
            .expect("failed response event should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::UnknownEvent(ref payload)
                if payload.get("type").and_then(Value::as_str) == Some("response.failed")
        )));
        assert!(state
            .finish(&report_context)
            .expect("terminal failure should not synthesize completion")
            .is_empty());
    }

    #[test]
    fn openai_usage_derives_missing_input_tokens_from_total() {
        let usage = canonical_usage_from_openai_usage(Some(&json!({
            "output_tokens": 177,
            "output_tokens_details": {
                "reasoning_tokens": 7,
            },
            "total_tokens": 20_612,
            "input_tokens_details": {
                "cached_tokens": 19_840,
            },
        })))
        .expect("usage should parse");

        assert_eq!(usage.input_tokens, 20_435);
        assert!(usage.input_tokens_include_cache);
        assert_eq!(usage.output_tokens, 177);
        assert_eq!(usage.cache_read_tokens, 19_840);
        assert_eq!(usage.reasoning_tokens, 7);
    }

    #[test]
    fn openai_chat_provider_state_accepts_usage_only_terminal_chunk() {
        let mut state = OpenAIChatProviderState::default();
        let report_context = json!({});
        let _ = state
            .push_line(
                &report_context,
                data_line(json!({
                    "id": "chatcmpl_123",
                    "object": "chat.completion.chunk",
                    "model": "gpt-5.4",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }],
                })),
            )
            .expect("finish chunk should parse");
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "usage": {
                        "input_tokens": 26,
                        "input_tokens_details": {
                            "cached_tokens": 0,
                        },
                        "output_tokens": 144,
                        "output_tokens_details": {
                            "reasoning_tokens": 10,
                        },
                        "total_tokens": 170,
                    },
                })),
            )
            .expect("usage-only chunk should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::Finish {
                finish_reason: Some(ref reason),
                usage: Some(CanonicalUsage {
                    input_tokens: 26,
                    output_tokens: 144,
                    cache_read_tokens: 0,
                    reasoning_tokens: 10,
                    ..
                }),
            } if reason == "stop"
        )));
    }

    #[test]
    fn openai_responses_provider_state_extracts_response_completed_usage() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_063494bbd780be940169eb8191c4ec8191916347b2080805ee",
                        "object": "response",
                        "model": "gpt-5.5",
                        "status": "completed",
                        "output": [],
                        "usage": {
                            "input_tokens": 26,
                            "input_tokens_details": {
                                "cached_tokens": 0,
                                "cache_write_tokens": 6,
                            },
                            "output_tokens": 137,
                            "output_tokens_details": {
                                "reasoning_tokens": 0,
                            },
                            "total_tokens": 163,
                        },
                    },
                    "sequence_number": 139,
                })),
            )
            .expect("completed event should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::Finish {
                usage: Some(CanonicalUsage {
                    input_tokens: 26,
                    output_tokens: 137,
                    cache_creation_tokens: 6,
                    cache_read_tokens: 0,
                    ..
                }),
                ..
            }
        )));
    }

    #[test]
    fn openai_responses_client_emitter_emits_doc_like_text_events() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let start = CanonicalStreamFrame {
            id: "chatcmpl_stream_123".to_string(),
            model: "gpt-5.4".to_string(),
            event: CanonicalStreamEvent::Start,
        };
        let text = CanonicalStreamFrame {
            id: "chatcmpl_stream_123".to_string(),
            model: "gpt-5.4".to_string(),
            event: CanonicalStreamEvent::TextDelta("Hello".to_string()),
        };
        let finish = CanonicalStreamFrame {
            id: "chatcmpl_stream_123".to_string(),
            model: "gpt-5.4".to_string(),
            event: CanonicalStreamEvent::Finish {
                finish_reason: Some("stop".to_string()),
                usage: Some(CanonicalUsage {
                    input_tokens: 1,
                    output_tokens: 2,
                    total_tokens: 3,
                    ..CanonicalUsage::default()
                }),
            },
        };

        let mut bytes = emitter.emit(start).expect("start should encode");
        bytes.extend(emitter.emit(text).expect("text should encode"));
        bytes.extend(emitter.emit(finish).expect("finish should encode"));

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("event: response.created\n"));
        assert!(sse.contains("event: response.in_progress\n"));
        assert!(sse.contains("event: response.output_item.added\n"));
        assert!(sse.contains("event: response.content_part.added\n"));
        assert!(sse.contains("event: response.output_text.delta\n"));
        assert!(sse.contains("event: response.output_text.done\n"));
        assert!(sse.contains("event: response.content_part.done\n"));
        assert!(sse.contains("event: response.output_item.done\n"));
        assert!(sse.contains("event: response.completed\n"));
        assert!(sse.contains("\"response_id\":\"resp_stream_123\""));
        assert!(sse.contains("\"item_id\":\"msg_aether_"));
        assert!(sse.contains("\"text\":\"Hello\""));
        assert!(sse.contains("\"output_text\":\"Hello\""));
        assert!(sse.contains("\"created_at\":"));
        assert!(sse.contains("\"completed_at\":"));
        assert_eq!(response_sequence_numbers(&sse), (1..=9).collect::<Vec<_>>());
    }

    #[test]
    fn openai_responses_client_emitter_forwards_failed_unknown_event() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_failed_123".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::UnknownEvent(json!({
                    "type": "response.failed",
                    "response": {
                        "id": "resp_failed_123",
                        "model": "gpt-5.4",
                        "status": "failed",
                        "error": {
                            "message": "policy failure",
                            "type": "invalid_request_error",
                            "code": "cyber_policy"
                        }
                    }
                })),
            })
            .expect("failed response event should encode");
        let mut all = bytes;
        all.extend(
            emitter
                .finish()
                .expect("failed stream should not synthesize completion"),
        );

        let sse = String::from_utf8(all).expect("sse should be utf8");
        assert!(sse.contains("event: response.failed\n"));
        assert!(sse.contains("\"message\":\"policy failure\""));
        assert!(!sse.contains("event: response.completed\n"));
    }

    #[test]
    fn openai_responses_client_emitter_keeps_text_item_id_stable_after_text_started() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "msg_first".to_string(),
                model: "claude-haiku-4-5-20251001".to_string(),
                event: CanonicalStreamEvent::TextDelta("Hel".to_string()),
            })
            .expect("first text should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "msg_second".to_string(),
                    model: "claude-haiku-4-5-20251001".to_string(),
                    event: CanonicalStreamEvent::TextDelta("lo".to_string()),
                })
                .expect("second text should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"item_id\":\"msg_aether_"));
        assert!(!sse.contains("msg_second_msg"));
    }

    #[test]
    fn openai_responses_provider_state_accepts_done_events_without_deltas() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.created",
                        "response": {
                            "id": "resp_123",
                            "model": "gpt-5.4",
                        }
                    })),
                )
                .expect("created should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.output_text.done",
                        "response_id": "resp_123",
                        "output_index": 0,
                        "item_id": "resp_123_msg",
                        "content_index": 0,
                        "text": "Hello",
                    })),
                )
                .expect("text done should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.function_call_arguments.done",
                        "response_id": "resp_123",
                        "output_index": 1,
                        "item_id": "call_123",
                        "call_id": "call_123",
                        "arguments": "{\"city\":\"SF\"}",
                    })),
                )
                .expect("arguments done should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.completed",
                        "response": {
                            "id": "resp_123",
                            "object": "response",
                            "model": "gpt-5.4",
                            "status": "completed",
                            "output": [{
                                "type": "message",
                                "id": "resp_123_msg",
                                "role": "assistant",
                                "status": "completed",
                                "content": [{
                                    "type": "output_text",
                                    "text": "Hello",
                                    "annotations": [],
                                }]
                            }, {
                                "type": "function_call",
                                "id": "call_123",
                                "call_id": "call_123",
                                "name": "get_weather",
                                "arguments": "{\"city\":\"SF\"}",
                            }],
                            "usage": {
                                "input_tokens": 1,
                                "output_tokens": 2,
                                "total_tokens": 3,
                            }
                        }
                    })),
                )
                .expect("completed should parse"),
        );

        assert!(matches!(
            frames.first().map(|frame| &frame.event),
            Some(CanonicalStreamEvent::Start)
        ));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::TextDelta(ref text) if text == "Hello"
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart { ref call_id, .. } if call_id == "call_123"
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallArgumentsDelta { ref arguments, .. }
                if arguments == "{\"city\":\"SF\"}"
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::Finish {
                finish_reason: Some(ref reason),
                usage: Some(CanonicalUsage {
                    input_tokens: 1,
                    output_tokens: 2,
                    total_tokens: 3,
                    ..
                }),
            } if reason == "tool_calls"
        )));
    }

    #[test]
    fn openai_responses_provider_state_accepts_refusal_events() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.refusal.delta",
                        "response_id": "resp_refusal_123",
                        "output_index": 0,
                        "item_id": "msg_refusal_123",
                        "content_index": 0,
                        "delta": "I can't",
                    })),
                )
                .expect("refusal delta should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.refusal.done",
                        "response_id": "resp_refusal_123",
                        "output_index": 0,
                        "item_id": "msg_refusal_123",
                        "content_index": 0,
                        "refusal": "I can't help with that.",
                    })),
                )
                .expect("refusal done should parse"),
        );

        assert!(frames.iter().any(|frame| matches!(
            &frame.event,
            CanonicalStreamEvent::RefusalDelta(text) if text == "I can't"
        )));
        assert!(frames.iter().any(|frame| matches!(
            &frame.event,
            CanonicalStreamEvent::RefusalDelta(text) if text == " help with that."
        )));
    }

    #[test]
    fn openai_responses_provider_state_does_not_duplicate_text_snapshot_deltas() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        for event in [
            json!({
                "type": "response.output_text.delta",
                "response_id": "resp_snapshot_delta",
                "output_index": 0,
                "content_index": 0,
                "delta": {
                    "text": "Hello",
                }
            }),
            json!({
                "type": "response.output_text.delta",
                "response_id": "resp_snapshot_delta",
                "output_index": 0,
                "content_index": 0,
                "delta": {
                    "text": "Hello world",
                }
            }),
            json!({
                "type": "response.output_text.delta",
                "response_id": "resp_snapshot_delta",
                "output_index": 0,
                "content_index": 0,
                "delta": {
                    "text": "Hello",
                }
            }),
            json!({
                "type": "response.output_text.done",
                "response_id": "resp_snapshot_delta",
                "output_index": 0,
                "content_index": 0,
                "text": "Hello world",
            }),
            json!({
                "type": "response.completed",
                "response": {
                    "id": "resp_snapshot_delta",
                    "object": "response",
                    "model": "gpt-5.4",
                    "status": "completed",
                    "output": [{
                        "type": "message",
                        "id": "msg_snapshot_delta",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{
                            "type": "output_text",
                            "text": "Hello world",
                            "annotations": [],
                        }]
                    }],
                }
            }),
        ] {
            frames.extend(
                state
                    .push_line(&report_context, data_line(event))
                    .expect("responses text event should parse"),
            );
        }

        let text = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::TextDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(text, "Hello world");
    }

    #[test]
    fn openai_responses_provider_state_dedupes_text_snapshots_per_output_item() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        for event in [
            json!({
                "type": "response.output_text.delta",
                "response_id": "resp_multi_message",
                "output_index": 0,
                "item_id": "msg_1",
                "content_index": 0,
                "delta": "First message.",
            }),
            json!({
                "type": "response.output_text.done",
                "response_id": "resp_multi_message",
                "output_index": 0,
                "item_id": "msg_1",
                "content_index": 0,
                "text": "First message.",
            }),
            json!({
                "type": "response.output_item.done",
                "response_id": "resp_multi_message",
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "content": [{
                        "type": "output_text",
                        "text": "First message.",
                    }],
                },
            }),
            json!({
                "type": "response.output_text.delta",
                "response_id": "resp_multi_message",
                "output_index": 1,
                "item_id": "msg_2",
                "content_index": 0,
                "delta": "Second message.",
            }),
            json!({
                "type": "response.output_text.done",
                "response_id": "resp_multi_message",
                "output_index": 1,
                "item_id": "msg_2",
                "content_index": 0,
                "text": "Second message.",
            }),
            json!({
                "type": "response.content_part.done",
                "response_id": "resp_multi_message",
                "output_index": 1,
                "item_id": "msg_2",
                "content_index": 0,
                "part": {
                    "type": "output_text",
                    "text": "Second message.",
                },
            }),
            json!({
                "type": "response.output_item.done",
                "response_id": "resp_multi_message",
                "output_index": 1,
                "item": {
                    "type": "message",
                    "id": "msg_2",
                    "status": "completed",
                    "content": [{
                        "type": "output_text",
                        "text": "Second message.",
                    }],
                },
            }),
        ] {
            frames.extend(
                state
                    .push_line(&report_context, data_line(event))
                    .expect("responses text event should parse"),
            );
        }

        let text = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::TextDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(text, "First message.Second message.");
    }

    #[test]
    fn openai_responses_provider_state_replays_gemini_signature_carrier_to_client() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let signature = "skip_thought_signature_validator";
        let carrier = encode_gemini_tool_signature_carrier(signature)
            .expect("signature carrier should encode");
        let reasoning_item = json!({
            "type": "reasoning",
            "id": "rs_signature_0",
            "status": "completed",
            "encrypted_content": carrier,
            "summary": []
        });
        let events = [
            json!({
                "type": "response.output_item.added",
                "response_id": "resp_signed_fallback",
                "output_index": 0,
                "item": reasoning_item
            }),
            json!({
                "type": "response.output_item.done",
                "response_id": "resp_signed_fallback",
                "output_index": 0,
                "item": reasoning_item
            }),
            json!({
                "type": "response.output_item.added",
                "response_id": "resp_signed_fallback",
                "output_index": 1,
                "item": {
                    "type": "function_call",
                    "id": "fc_signed_1",
                    "call_id": "call_signed_1",
                    "name": "fabric_exec",
                    "arguments": "{\"code\":\"return 1\"}",
                    "status": "completed"
                }
            }),
        ];
        let mut frames = Vec::new();
        for event in events {
            frames.extend(
                state
                    .push_line(&report_context, data_line(event))
                    .expect("Responses event should parse"),
            );
        }

        let signature_index = frames
            .iter()
            .position(|frame| {
                matches!(
                    frame.event,
                    CanonicalStreamEvent::ToolCallSignature {
                        index: 1,
                        ref signature
                    } if signature == "skip_thought_signature_validator"
                )
            })
            .expect("signature event should be restored");
        let call_index = frames
            .iter()
            .position(|frame| {
                matches!(
                    frame.event,
                    CanonicalStreamEvent::ToolCallStart { index: 1, .. }
                )
            })
            .expect("tool call should be emitted");
        assert!(signature_index < call_index);
        assert_eq!(
            frames
                .iter()
                .filter(|frame| matches!(
                    frame.event,
                    CanonicalStreamEvent::ToolCallSignature { .. }
                ))
                .count(),
            1,
            "added and done snapshots must not duplicate the signature"
        );

        let mut emitter = GeminiClientEmitter::default();
        let mut bytes = Vec::new();
        for frame in frames {
            bytes.extend(emitter.emit(frame).expect("Gemini frame should encode"));
        }
        let sse = String::from_utf8(bytes).expect("Gemini SSE should be UTF-8");
        assert!(sse.contains("\"name\":\"fabric_exec\""));
        assert!(sse.contains("\"thoughtSignature\":\"skip_thought_signature_validator\""));
    }

    #[test]
    fn openai_responses_provider_state_delays_arguments_until_tool_name_is_known() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let arguments = r#"{"file_path":"D:/projects/UIAutoTest/docs/prd/msr.md","offset":0,"limit":2000,"pages":""}"#;
        let mut frames = Vec::new();

        let delta_frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.function_call_arguments.delta",
                    "response_id": "resp_read_123",
                    "output_index": 0,
                    "item_id": "fc_read_123",
                    "delta": arguments,
                })),
            )
            .expect("arguments delta should parse");

        assert!(matches!(
            delta_frames.first().map(|frame| &frame.event),
            Some(CanonicalStreamEvent::Start)
        ));
        assert!(!delta_frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart { .. }
                | CanonicalStreamEvent::ToolCallArgumentsDelta { .. }
        )));
        frames.extend(delta_frames);

        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.function_call_arguments.done",
                        "response_id": "resp_read_123",
                        "output_index": 0,
                        "item_id": "fc_read_123",
                        "item": {
                            "type": "function_call",
                            "id": "fc_read_123",
                            "call_id": "call_read_123",
                            "name": "Read",
                            "arguments": arguments,
                        }
                    })),
                )
                .expect("arguments done should parse"),
        );

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart {
                ref call_id,
                ref name,
                ..
            } if call_id == "call_read_123" && name == "Read"
        )));
        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallArgumentsDelta {
                ref arguments,
                ..
            } if arguments.contains(r#""pages":"""#)
        )));

        let mut emitter = ClaudeClientEmitter::default();
        let mut bytes = Vec::new();
        for frame in frames {
            bytes.extend(emitter.emit(frame).expect("claude frame should encode"));
        }
        bytes.extend(
            emitter
                .finish()
                .expect("claude stream finish should encode"),
        );
        let sse = String::from_utf8(bytes).expect("claude sse should be utf8");

        assert!(sse.contains("\"name\":\"Read\""));
        assert!(sse.contains("\\\"limit\\\":2000"));
        assert!(!sse.contains("\\\"pages\\\":\\\"\\\""));
    }

    #[test]
    fn openai_responses_provider_state_resolves_done_only_namespace_identity() {
        let report_context = json!({
            "original_request_body": {
                "tools": [
                    {
                        "type": "function",
                        "name": "write_report",
                        "parameters": {"type": "object"}
                    },
                    {
                        "type": "namespace",
                        "name": "reports",
                        "description": "Reporting tools",
                        "tools": [{
                            "type": "function",
                            "name": "write_report",
                            "parameters": {"type": "object"}
                        }]
                    }
                ]
            }
        });
        let expected_alias = NamespaceToolAliases::from_report_context(&report_context)
            .chat_name("reports", "write_report")
            .expect("namespace alias")
            .to_string();
        let mut state = OpenAIResponsesProviderState::default();

        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp_done_only_namespace",
                    "output_index": 0,
                    "item_id": "fc_done_only_namespace",
                    "call_id": "call_done_only_namespace",
                    "namespace": "reports",
                    "name": "write_report",
                    "arguments": "{}"
                })),
            )
            .expect("done-only namespace call should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart {
                ref call_id,
                ref name,
                ..
            } if call_id == "call_done_only_namespace" && name == &expected_alias
        )));
    }

    #[test]
    fn openai_responses_provider_state_keeps_namespace_alias_until_delayed_call_id() {
        let report_context = json!({
            "original_request_body": {
                "tools": [
                    {
                        "type": "function",
                        "name": "write_report",
                        "parameters": {"type": "object"}
                    },
                    {
                        "type": "namespace",
                        "name": "reports",
                        "description": "Reporting tools",
                        "tools": [{
                            "type": "function",
                            "name": "write_report",
                            "parameters": {"type": "object"}
                        }]
                    }
                ]
            }
        });
        let expected_alias = NamespaceToolAliases::from_report_context(&report_context)
            .chat_name("reports", "write_report")
            .expect("namespace alias")
            .to_string();
        let mut state = OpenAIResponsesProviderState::default();

        let added = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.output_item.added",
                    "response_id": "resp_delayed_namespace",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_delayed_namespace",
                        "namespace": "reports",
                        "name": "write_report",
                        "arguments": ""
                    }
                })),
            )
            .expect("namespace item should parse");
        assert!(!added
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::ToolCallStart { .. })));

        let done = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp_delayed_namespace",
                    "output_index": 0,
                    "item_id": "fc_delayed_namespace",
                    "call_id": "call_delayed_namespace",
                    "name": "write_report",
                    "arguments": "{\"path\":\"reports/finding.md\"}"
                })),
            )
            .expect("delayed namespace call identity should parse");

        assert!(done.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart {
                ref call_id,
                ref name,
                ..
            } if call_id == "call_delayed_namespace" && name == &expected_alias
        )));
        assert!(!done.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart { ref name, .. }
                if name == "write_report" && name != &expected_alias
        )));
    }

    #[test]
    fn openai_responses_provider_state_waits_for_call_id_distinct_from_item_id() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});

        let item_frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.output_item.added",
                    "response_id": "resp_delayed_call_id",
                    "output_index": 0,
                    "item": {
                        "type": "function_call",
                        "id": "fc_delayed_call_id",
                        "name": "Read",
                        "arguments": ""
                    }
                })),
            )
            .expect("function-call item should parse");
        assert!(!item_frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart { .. }
                | CanonicalStreamEvent::ToolCallArgumentsDelta { .. }
        )));

        let delta_frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.function_call_arguments.delta",
                    "response_id": "resp_delayed_call_id",
                    "output_index": 0,
                    "item_id": "fc_delayed_call_id",
                    "delta": "{\"path\":"
                })),
            )
            .expect("arguments delta should be buffered");
        assert!(!delta_frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart { .. }
                | CanonicalStreamEvent::ToolCallArgumentsDelta { .. }
        )));

        let identity_frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.function_call_arguments.done",
                    "response_id": "resp_delayed_call_id",
                    "output_index": 0,
                    "item_id": "fc_delayed_call_id",
                    "item": {
                        "type": "function_call",
                        "id": "fc_delayed_call_id",
                        "call_id": "call_delayed_call_id",
                        "name": "Read",
                        "arguments": "{\"path\":\"src/lib.rs\"}"
                    },
                    "arguments": "{\"path\":\"src/lib.rs\"}"
                })),
            )
            .expect("real call identity should flush buffered arguments");

        assert!(identity_frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart {
                ref call_id,
                ref name,
                ..
            } if call_id == "call_delayed_call_id" && name == "Read"
        )));
        assert!(!identity_frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallStart { ref call_id, .. }
                if call_id == "fc_delayed_call_id"
        )));
        assert!(identity_frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolCallArgumentsDelta { ref arguments, .. }
                if arguments == "{\"path\":\"src/lib.rs\"}"
        )));
    }

    #[test]
    fn openai_responses_provider_state_parses_function_call_output_as_tool_result() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.created",
                        "response": {
                            "id": "resp_123",
                            "model": "gpt-5.4",
                        }
                    })),
                )
                .expect("created should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.function_call_output.done",
                        "response_id": "resp_123",
                        "output_index": 2,
                        "call_id": "call_123",
                        "name": "lookup",
                        "output": {"ok": true},
                    })),
                )
                .expect("tool result should parse"),
        );

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolResultDelta {
                index: 2,
                ref tool_use_id,
                name: Some(ref name),
                ref content,
            } if tool_use_id == "call_123" && name == "lookup" && content == "{\"ok\":true}"
        )));
    }

    #[test]
    fn openai_responses_provider_state_ignores_hosted_tool_progress_events() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        for event_type in [
            "response.local_shell_call.in_progress",
            "response.local_shell_call.running",
            "response.local_shell_call.completed",
            "response.apply_patch_call.in_progress",
            "response.apply_patch_call.completed",
            "response.computer_call.in_progress",
            "response.computer_call.completed",
        ] {
            frames.extend(
                state
                    .push_line(
                        &report_context,
                        data_line(json!({
                            "type": event_type,
                            "response_id": "resp_123",
                            "output_index": 0,
                            "item_id": "call_123",
                        })),
                    )
                    .expect("hosted tool progress event should parse"),
            );
        }

        assert!(frames
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::Start)));
        assert!(!frames
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::UnknownEvent { .. })));
    }

    #[test]
    fn openai_responses_provider_state_parses_hosted_tool_output_as_tool_result() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.local_shell_call_output.done",
                    "response_id": "resp_123",
                    "output_index": 3,
                    "call_id": "call_shell_123",
                    "output": {
                        "stdout": "ok\n",
                        "stderr": "",
                        "outcome": "success"
                    },
                })),
            )
            .expect("hosted tool result should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ToolResultDelta {
                index: 3,
                ref tool_use_id,
                name: Some(ref name),
                ref content,
            } if tool_use_id == "call_shell_123"
                && name == "local_shell"
                && content.contains("\"stdout\":\"ok\\n\"")
        )));
    }

    #[test]
    fn openai_responses_provider_state_preserves_image_generation_calls() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_img_123",
                        "model": "gpt-image-2",
                        "output": [{
                            "id": "ig_123",
                            "type": "image_generation_call",
                            "status": "completed",
                            "output_format": "png",
                            "result": "aGVsbG8="
                        }],
                        "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
                    }
                })),
            )
            .expect("completed event should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ImageGenerationCall {
                index: 0,
                ref item,
            } if item["type"] == json!("image_generation_call")
                && item["result"] == json!("aGVsbG8=")
        )));
    }

    #[test]
    fn openai_responses_provider_state_waits_for_final_image_generation_item() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});

        let added_frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {
                        "id": "ig_123",
                        "type": "image_generation_call",
                        "status": "generating",
                        "output_format": "png",
                        "result": "early"
                    }
                })),
            )
            .expect("added event should parse");

        assert!(!added_frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ImageGenerationCall { .. }
        )));

        let done_frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": {
                        "id": "ig_123",
                        "type": "image_generation_call",
                        "status": "completed",
                        "output_format": "png",
                        "result": "final"
                    }
                })),
            )
            .expect("done event should parse");

        assert!(done_frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ImageGenerationCall {
                index: 0,
                ref item,
            } if item["status"] == json!("completed") && item["result"] == json!("final")
        )));
    }

    #[test]
    fn openai_responses_client_emitter_emits_image_generation_call_events() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_img_123".to_string(),
                model: "gpt-image-2".to_string(),
                event: CanonicalStreamEvent::ImageGenerationCall {
                    index: 0,
                    item: json!({
                        "id": "ig_123",
                        "type": "image_generation_call",
                        "status": "completed",
                        "output_format": "png",
                        "result": "aGVsbG8="
                    }),
                },
            })
            .expect("image event should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_img_123".to_string(),
                    model: "gpt-image-2".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".to_string()),
                        usage: None,
                    },
                })
                .expect("finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("event: response.output_item.done\n"));
        assert!(sse.contains("\"type\":\"image_generation_call\""));
        assert!(sse.contains("\"result\":\"aGVsbG8=\""));
        assert!(sse.contains("\"output\":["));
        assert!(sse.contains("\"id\":\"ig_123\""));
    }

    #[test]
    fn openai_responses_client_emitter_emits_function_call_output_events() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_123".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::ToolResultDelta {
                    index: 1,
                    tool_use_id: "call_123".to_string(),
                    name: Some("lookup".to_string()),
                    content: "{\"ok\":true}".to_string(),
                },
            })
            .expect("tool result should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_123".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".to_string()),
                        usage: None,
                    },
                })
                .expect("finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("event: response.function_call_output.delta\n"));
        assert!(sse.contains("\"type\":\"function_call_output\""));
        assert!(sse.contains("\"call_id\":\"call_123\""));
        assert!(sse.contains("\"output\":\"{\\\"ok\\\":true}\""));
    }

    #[test]
    fn streamed_chat_wrapped_custom_call_restores_raw_input() {
        use crate::formats::shared::stream_core::StreamingStandardFormatMatrix;

        let context = json!({
            "provider_api_format": "openai:chat", "client_api_format": "openai:responses",
            "original_request_body": {"tools":[{"type":"namespace","name":"notes",
                "description":"Notes","tools":[{"type":"custom","name":"write","format":{"type":"text"}}]}]}
        });
        let mut matrix = StreamingStandardFormatMatrix::default();
        let payload = "a\nb \"c\"";
        let args = json!({"input":payload}).to_string();
        let split = args.find('\\').unwrap() + 1;
        let mut output = Vec::new();
        for (delta, reason) in [
            (
                json!({"tool_calls":[{"index":0,"type":"function","id":"call_note","function":{"name":"write","arguments": &args[..split]}}]}),
                Value::Null,
            ),
            (
                json!({"tool_calls":[{"index":0,"function":{"arguments": &args[split..]}}]}),
                Value::Null,
            ),
            (json!({}), json!("tool_calls")),
        ] {
            output.extend(
                matrix
                    .transform_line(
                        &context,
                        data_line(json!({
                            "id":"chatcmpl_notes", "model":"test",
                            "choices":[{"index":0,"delta":delta,"finish_reason":reason}]
                        })),
                    )
                    .unwrap(),
            );
        }
        output.extend(
            matrix
                .transform_line(&context, b"data: [DONE]".to_vec())
                .unwrap(),
        );
        output.extend(matrix.finish(&context).unwrap());
        let events: Vec<Value> = std::str::from_utf8(&output)
            .unwrap()
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        let event = |kind: &str| events.iter().find(|value| value["type"] == kind).unwrap();
        let start = &event("response.output_item.added")["item"];
        let done = &event("response.output_item.done")["item"];
        assert_eq!(start["type"], "custom_tool_call");
        assert_eq!(start["namespace"], "notes");
        assert_eq!(start["input"], "");
        assert_eq!(done["call_id"], "call_note");
        assert_eq!(done["name"], "write");
        assert_eq!(done["input"], payload);
        assert_eq!(
            events
                .iter()
                .filter(|value| value["type"] == "response.custom_tool_call_input.delta")
                .filter_map(|value| value["delta"].as_str())
                .collect::<String>(),
            payload
        );
        assert_eq!(
            event("response.custom_tool_call_input.done")["input"],
            payload
        );
        assert_eq!(&event("response.completed")["response"]["output"][0], done);
        assert!(!events
            .iter()
            .any(|value| value["type"] == "response.function_call_arguments.delta"));
    }

    #[test]
    fn openai_responses_client_emitter_keeps_call_id_distinct_and_stable() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_tool_identity_123".to_string(),
                model: "deepseek-v4-flash".to_string(),
                event: CanonicalStreamEvent::ToolCallStart {
                    index: 0,
                    call_id: "call_security_123".to_string(),
                    name: "security_scan".to_string(),
                },
            })
            .expect("tool start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_tool_identity_123".to_string(),
                    model: "deepseek-v4-flash".to_string(),
                    event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                        index: 0,
                        arguments: "{\"depth\":\"deep\"}".to_string(),
                    },
                })
                .expect("tool arguments should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_tool_identity_123".to_string(),
                    model: "deepseek-v4-flash".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("tool_calls".to_string()),
                        usage: None,
                    },
                })
                .expect("tool finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        let item_id = "fc_tool_identity_123_0";
        assert!(sse.contains(&format!("\"id\":\"{item_id}\"")));
        assert!(sse.contains(&format!("\"item_id\":\"{item_id}\"")));
        assert!(sse.contains("\"call_id\":\"call_security_123\""));
        assert!(!sse.contains("\"id\":\"call_security_123\""));
        assert!(
            sse.find("event: response.output_item.added")
                < sse.find("event: response.function_call_arguments.delta")
        );
        assert!(
            sse.find("event: response.function_call_arguments.delta")
                < sse.find("event: response.function_call_arguments.done")
        );
        assert!(
            sse.find("event: response.function_call_arguments.done")
                < sse.find("event: response.output_item.done")
        );
        assert!(
            sse.find("event: response.output_item.done") < sse.find("event: response.completed")
        );
    }

    #[test]
    fn openai_responses_client_emitter_carries_gemini_tool_signature() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_signed_tool_123".to_string(),
                model: "gemini-3-flash-preview".to_string(),
                event: CanonicalStreamEvent::ToolCallSignature {
                    index: 0,
                    signature: "opaque-tool-signature".to_string(),
                },
            })
            .expect("tool signature should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_signed_tool_123".to_string(),
                    model: "gemini-3-flash-preview".to_string(),
                    event: CanonicalStreamEvent::ToolCallStart {
                        index: 0,
                        call_id: "call_123".to_string(),
                        name: "lookup".to_string(),
                    },
                })
                .expect("tool call should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_signed_tool_123".to_string(),
                    model: "gemini-3-flash-preview".to_string(),
                    event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                        index: 0,
                        arguments: "{\"query\":\"rust\"}".to_string(),
                    },
                })
                .expect("tool arguments should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_signed_tool_123".to_string(),
                    model: "gemini-3-flash-preview".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("tool_calls".to_string()),
                        usage: None,
                    },
                })
                .expect("tool finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        let carrier = encode_gemini_tool_signature_carrier("opaque-tool-signature")
            .expect("signature carrier");
        let carrier_index = sse.find(&carrier).expect("carrier in Responses stream");
        let call_index = sse
            .find("\"call_id\":\"call_123\"")
            .expect("function call in Responses stream");
        assert!(carrier_index < call_index);
        assert!(sse.contains("\"encrypted_content\""));
        assert!(sse.contains("event: response.completed\n"));
    }

    #[test]
    fn openai_responses_client_emitter_carries_late_gemini_tool_signature() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_late_signed_tool_123".to_string(),
                model: "gemini-3-flash-preview".to_string(),
                event: CanonicalStreamEvent::ToolCallStart {
                    index: 0,
                    call_id: "call_123".to_string(),
                    name: "lookup".to_string(),
                },
            })
            .expect("tool call should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_late_signed_tool_123".to_string(),
                    model: "gemini-3-flash-preview".to_string(),
                    event: CanonicalStreamEvent::ToolCallSignature {
                        index: 0,
                        signature: "opaque-late-tool-signature".to_string(),
                    },
                })
                .expect("late tool signature should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_late_signed_tool_123".to_string(),
                    model: "gemini-3-flash-preview".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("tool_calls".to_string()),
                        usage: None,
                    },
                })
                .expect("tool finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        let carrier = encode_gemini_tool_signature_carrier_with_direction(
            "opaque-late-tool-signature",
            GeminiToolSignatureCarrierDirection::Previous,
        )
        .expect("late signature carrier");
        let call_index = sse
            .find("\"call_id\":\"call_123\"")
            .expect("function call in Responses stream");
        let carrier_index = sse
            .find(&carrier)
            .expect("late carrier in Responses stream");
        assert!(call_index < carrier_index);
        assert!(sse.contains("event: response.completed\n"));
    }

    #[test]
    fn openai_responses_client_emitter_emits_web_search_call_item() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_123".to_string(),
                model: "gpt-5-5-low".to_string(),
                event: CanonicalStreamEvent::ToolCallStart {
                    index: 0,
                    call_id: "call_ws_1".to_string(),
                    name: "web_search".to_string(),
                },
            })
            .expect("tool start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_123".to_string(),
                    model: "gpt-5-5-low".to_string(),
                    event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                        index: 0,
                        arguments: r#"{"query":"today tech"}"#.to_string(),
                    },
                })
                .expect("arguments should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_123".to_string(),
                    model: "gpt-5-5-low".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("tool_calls".to_string()),
                        usage: None,
                    },
                })
                .expect("finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("event: response.output_item.added\n"));
        assert!(sse.contains(r#""type":"web_search_call""#));
        assert!(sse.contains(r#""status":"in_progress""#));
        assert!(sse.contains(r#""query":"""#));
        assert!(sse.contains(r#""type":"search""#));
        assert!(sse.contains("event: response.output_item.done\n"));
        assert!(sse.contains(r#""query":"today tech""#));
        assert!(!sse.contains("response.function_call_arguments.delta"));
    }

    #[test]
    fn openai_responses_client_emitter_keeps_client_declared_web_search_function_as_function_call()
    {
        let mut emitter = OpenAIResponsesClientEmitter::with_report_context(&json!({
            "original_request_body": {
                "tools": [{
                    "type": "function",
                    "name": "web_search",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
                }]
            }
        }));
        let mut bytes = Vec::new();
        for event in [
            CanonicalStreamEvent::ToolCallStart {
                index: 0,
                call_id: "call_ws_1".to_string(),
                name: "web_search".to_string(),
            },
            CanonicalStreamEvent::ToolCallArgumentsDelta {
                index: 0,
                arguments: r#"{"query":"today tech"}"#.to_string(),
            },
            CanonicalStreamEvent::Finish {
                finish_reason: Some("tool_calls".to_string()),
                usage: None,
            },
        ] {
            bytes.extend(
                emitter
                    .emit(CanonicalStreamFrame {
                        id: "resp_123".to_string(),
                        model: "gemini-3.8-flash".to_string(),
                        event,
                    })
                    .expect("event should encode"),
            );
        }

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(!sse.contains("web_search_call"));
        assert!(sse.contains(r#""type":"function_call""#));
        assert!(sse.contains(r#""call_id":"call_ws_1""#));
        assert!(sse.contains(r#""name":"web_search""#));
        assert!(sse.contains("response.function_call_arguments.delta"));
    }

    #[test]
    fn openai_responses_provider_state_accepts_legacy_outtext_delta_alias() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.created",
                        "response": {
                            "id": "resp_legacy_123",
                            "model": "gpt-5.4",
                        }
                    })),
                )
                .expect("created should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.outtext.delta",
                        "response_id": "resp_legacy_123",
                        "output_index": 0,
                        "item_id": "resp_legacy_123_msg",
                        "content_index": 0,
                        "delta": "Hello from legacy alias",
                    })),
                )
                .expect("legacy text delta should parse"),
        );

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::TextDelta(ref text) if text == "Hello from legacy alias"
        )));
    }

    #[test]
    fn openai_chat_client_emitter_emits_reasoning_content_chunks() {
        let mut emitter = OpenAIChatClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "chatcmpl_123".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::Start,
            })
            .expect("start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "chatcmpl_123".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::ReasoningDelta("because".to_string()),
                })
                .expect("reasoning should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"reasoning_content\":\"because\""));
    }

    #[test]
    fn openai_chat_client_emitter_renders_image_parts_as_placeholder() {
        let mut emitter = OpenAIChatClientEmitter::default();
        let bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "chatcmpl_img_123".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::ContentPart(CanonicalContentPart::ImageUrl(
                    "data:image/png;base64,iVBORw0KGgo=".to_string(),
                )),
            })
            .expect("image should encode");

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("[Image]"));
    }

    #[test]
    fn openai_chat_client_emitter_normalizes_sparse_tool_call_indices() {
        let mut emitter = OpenAIChatClientEmitter::default();
        let mut bytes = Vec::new();

        for event in [
            CanonicalStreamEvent::ToolCallStart {
                index: 1,
                call_id: "call_first".to_string(),
                name: "first_tool".to_string(),
            },
            CanonicalStreamEvent::ToolCallArgumentsDelta {
                index: 1,
                arguments: "{\"first\":".to_string(),
            },
            CanonicalStreamEvent::ToolCallStart {
                index: 3,
                call_id: "call_second".to_string(),
                name: "second_tool".to_string(),
            },
            CanonicalStreamEvent::ToolCallArgumentsDelta {
                index: 3,
                arguments: "{\"second\":true}".to_string(),
            },
            CanonicalStreamEvent::ToolCallArgumentsDelta {
                index: 1,
                arguments: "true}".to_string(),
            },
        ] {
            bytes.extend(
                emitter
                    .emit(CanonicalStreamFrame {
                        id: "chatcmpl_sparse".to_string(),
                        model: "claude-opus-4-6".to_string(),
                        event,
                    })
                    .expect("tool event should encode"),
            );
        }

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert_eq!(openai_chat_tool_call_indices(&sse), vec![0, 0, 1, 1, 0]);
    }

    #[test]
    fn openai_chat_client_emitter_emits_usage_only_final_chunk() {
        let mut emitter = OpenAIChatClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "chatcmpl_789".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::Start,
            })
            .expect("start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "chatcmpl_789".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::TextDelta("Hello".to_string()),
                })
                .expect("text should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "chatcmpl_789".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".to_string()),
                        usage: Some(CanonicalUsage {
                            input_tokens: 1,
                            input_tokens_include_cache: true,
                            output_tokens: 2,
                            total_tokens: 3,
                            cache_creation_tokens: 5,
                            cache_read_tokens: 4,
                            reasoning_tokens: 1,
                            ..CanonicalUsage::default()
                        }),
                    },
                })
                .expect("finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"finish_reason\":\"stop\""));
        assert!(sse.contains("\"choices\":[]"));
        assert!(sse.contains("\"prompt_tokens\":1"));
        assert!(sse.contains("\"completion_tokens\":2"));
        assert!(sse.contains("\"completion_tokens_details\":{\"reasoning_tokens\":1}"));
        assert!(sse.contains("\"cache_write_tokens\":5"));
        assert!(!sse.contains("\"cached_creation_tokens\""));
        assert!(sse.contains("\"cached_tokens\":4"));
        assert!(sse.contains("\"total_tokens\":3"));
        assert!(sse.contains("data: [DONE]\n\n"));
    }

    #[test]
    fn openai_chat_provider_state_accepts_usage_only_final_chunk() {
        let mut state = OpenAIChatProviderState::default();
        let report_context = json!({});
        let mut frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "id": "chatcmpl_456",
                    "object": "chat.completion.chunk",
                    "model": "gpt-5.4",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": "Hello",
                        },
                        "finish_reason": Value::Null,
                    }]
                })),
            )
            .expect("first chunk should parse");
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "id": "chatcmpl_456",
                        "object": "chat.completion.chunk",
                        "model": "gpt-5.4",
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }],
                        "usage": {},
                    })),
                )
                .expect("stop chunk should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "id": "chatcmpl_456",
                        "object": "chat.completion.chunk",
                        "model": "gpt-5.4",
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 1,
                            "completion_tokens": 2,
                            "total_tokens": 3,
                        }
                    })),
                )
                .expect("usage chunk should parse"),
        );

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::Finish {
                finish_reason: Some(ref reason),
                usage: Some(CanonicalUsage {
                    input_tokens: 1,
                    output_tokens: 2,
                    total_tokens: 3,
                    ..
                }),
            } if reason == "stop"
        )));
    }

    #[test]
    fn openai_responses_client_emitter_includes_reasoning_in_completed_response() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_123".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::Start,
            })
            .expect("start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_123".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::ReasoningDelta("because".to_string()),
                })
                .expect("reasoning should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_123".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".to_string()),
                        usage: Some(CanonicalUsage {
                            input_tokens: 1,
                            output_tokens: 2,
                            total_tokens: 3,
                            cache_creation_tokens: 5,
                            cache_read_tokens: 4,
                            reasoning_tokens: 1,
                            ..CanonicalUsage::default()
                        }),
                    },
                })
                .expect("finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("\"type\":\"reasoning\""));
        assert!(sse.contains("\"text\":\"because\""));
        assert!(sse.contains("\"output_tokens_details\":{\"reasoning_tokens\":1}"));
        assert!(sse.contains("\"input_tokens_details\""));
        assert!(sse.contains("\"cache_write_tokens\":5"));
        assert!(!sse.contains("\"cached_creation_tokens\""));
        assert!(sse.contains("\"cached_tokens\":4"));
    }

    #[test]
    fn openai_responses_client_emitter_emits_doc_like_reasoning_events() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_456".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::Start,
            })
            .expect("start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_456".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::ReasoningDelta("step".to_string()),
                })
                .expect("reasoning should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_456".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".to_string()),
                        usage: None,
                    },
                })
                .expect("finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("event: response.reasoning_text.delta\n"));
        assert!(sse.contains("event: response.reasoning_text.done\n"));
        assert!(sse.contains("\"type\":\"reasoning_text\""));
        // Raw chain-of-thought must not be duplicated onto the summary channel:
        // Codex renders both, so emitting both makes the thinking panel repeat.
        assert!(!sse.contains("event: response.reasoning_summary_text.delta\n"));
        assert!(!sse.contains("event: response.reasoning_summary_text.done\n"));
        assert!(!sse.contains("event: response.reasoning_summary_part.added\n"));
        assert!(!sse.contains("event: response.reasoning_summary_part.done\n"));
        let reasoning_item_id = openai_responses_synthetic_reasoning_item_id("resp_456", 0);
        assert!(sse.contains(&format!("\"item_id\":\"{reasoning_item_id}\"")));
        assert!(sse.contains("\"type\":\"reasoning\""));
        assert_eq!(response_sequence_numbers(&sse), (1..=7).collect::<Vec<_>>());
    }

    #[test]
    fn openai_responses_client_emitter_closes_distinct_reasoning_parts() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_789".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::Start,
            })
            .expect("start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_789".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::ReasoningDelta("alpha".to_string()),
                })
                .expect("first reasoning should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_789".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::ReasoningSummaryDone,
                })
                .expect("first boundary should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_789".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::ReasoningDelta("beta".to_string()),
                })
                .expect("second reasoning should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_789".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::ReasoningSummaryDone,
                })
                .expect("second boundary should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_789".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".to_string()),
                        usage: None,
                    },
                })
                .expect("finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert_eq!(
            response_reasoning_text_done_parts(&sse),
            vec![(0, "alpha".to_string()), (1, "beta".to_string())]
        );
    }

    /// Regression: raw thinking must reach the client exactly once.
    ///
    /// Codex renders both the `content` (`reasoning_text`) and `summary`
    /// (`summary_text`) channels, so emitting the same chain-of-thought on both
    /// made its thinking panel print every line twice.
    #[test]
    fn openai_responses_client_emitter_sends_raw_thinking_once() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_once".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::Start,
            })
            .expect("start should encode");
        for text in ["Let", " me", " think."] {
            bytes.extend(
                emitter
                    .emit(CanonicalStreamFrame {
                        id: "resp_once".to_string(),
                        model: "gpt-5.4".to_string(),
                        event: CanonicalStreamEvent::ReasoningDelta(text.to_string()),
                    })
                    .expect("reasoning delta should encode"),
            );
        }
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_once".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::ReasoningSummaryDone,
                })
                .expect("reasoning boundary should encode"),
        );
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_once".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::Finish {
                        finish_reason: Some("stop".to_string()),
                        usage: None,
                    },
                })
                .expect("finish should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        // Each thinking chunk is streamed on exactly one channel. The same delta
        // used to be mirrored onto `reasoning_summary_text.delta`, so clients that
        // render both channels (Codex) printed every chunk twice.
        assert_eq!(
            sse.matches("event: response.reasoning_text.delta\n")
                .count(),
            3,
            "one delta event per thinking chunk: {sse}"
        );
        assert!(!sse.contains("event: response.reasoning_summary_text.delta\n"));
        assert!(!sse.contains("event: response.reasoning_summary_text.done\n"));
        assert!(!sse.contains("\"type\":\"summary_text\""));
        // The completed item carries the thinking on `content`, not `summary`.
        assert!(
            sse.contains("\"content\":[{\"type\":\"reasoning_text\",\"text\":\"Let me think.\"}]"),
            "{sse}"
        );
        assert!(sse.contains("\"summary\":[]"), "{sse}");
    }

    #[test]
    fn openai_responses_client_emitter_emits_failed_event_with_sequence_number() {
        let mut emitter = OpenAIResponsesClientEmitter::default();
        let mut bytes = emitter
            .emit(CanonicalStreamFrame {
                id: "resp_err_123".to_string(),
                model: "gpt-5.4".to_string(),
                event: CanonicalStreamEvent::Start,
            })
            .expect("start should encode");
        bytes.extend(
            emitter
                .emit(CanonicalStreamFrame {
                    id: "resp_err_123".to_string(),
                    model: "gpt-5.4".to_string(),
                    event: CanonicalStreamEvent::TextDelta("Hi".to_string()),
                })
                .expect("text should encode"),
        );
        bytes.extend(
            emitter
                .emit_error(json!({
                    "error": {
                        "message": "boom",
                        "type": "server_error",
                        "code": "internal",
                    }
                }))
                .expect("error should encode"),
        );

        let sse = String::from_utf8(bytes).expect("sse should be utf8");
        assert!(sse.contains("event: response.failed\n"));
        assert!(sse.contains("\"message\":\"boom\""));
        assert!(!sse.contains("event: response.completed\n"));
        assert_eq!(response_sequence_numbers(&sse), (1..=6).collect::<Vec<_>>());
    }

    #[test]
    fn openai_responses_provider_state_accepts_reasoning_summary_events() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.created",
                        "response": {
                            "id": "resp_456",
                            "model": "gpt-5.4",
                        }
                    })),
                )
                .expect("created should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.reasoning_summary_part.added",
                        "response_id": "resp_456",
                        "item_id": "resp_456_rs_0",
                        "output_index": 0,
                        "summary_index": 0,
                        "part": {
                            "type": "summary_text",
                            "text": "",
                        }
                    })),
                )
                .expect("part added should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.reasoning_summary_text.delta",
                        "response_id": "resp_456",
                        "item_id": "resp_456_rs_0",
                        "output_index": 0,
                        "summary_index": 0,
                        "delta": "step",
                    })),
                )
                .expect("delta should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.reasoning_summary_text.done",
                        "response_id": "resp_456",
                        "item_id": "resp_456_rs_0",
                        "output_index": 0,
                        "summary_index": 0,
                        "text": "step",
                    })),
                )
                .expect("done should parse"),
        );

        let reasoning = frames
            .iter()
            .filter(|frame| matches!(frame.event, CanonicalStreamEvent::ReasoningDelta(_)))
            .collect::<Vec<_>>();
        assert_eq!(reasoning.len(), 1);
        assert!(matches!(
            reasoning[0].event,
            CanonicalStreamEvent::ReasoningDelta(ref text) if text == "step"
        ));
    }

    #[test]
    fn openai_responses_provider_state_accepts_reasoning_done_without_delta() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.created",
                        "response": {
                            "id": "resp_done_only",
                            "model": "gpt-5.4",
                        }
                    })),
                )
                .expect("created should parse"),
        );
        frames.extend(
            state
                .push_line(
                    &report_context,
                    data_line(json!({
                        "type": "response.reasoning_summary_text.done",
                        "response_id": "resp_done_only",
                        "item_id": "resp_done_only_rs_0",
                        "output_index": 0,
                        "summary_index": 0,
                        "text": "fallback reasoning",
                    })),
                )
                .expect("reasoning done should parse"),
        );

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ReasoningDelta(ref text) if text == "fallback reasoning"
        )));
        assert!(frames
            .iter()
            .any(|frame| matches!(frame.event, CanonicalStreamEvent::ReasoningSummaryDone)));
    }

    #[test]
    fn openai_responses_provider_state_does_not_duplicate_part_scoped_reasoning_done() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        for event in [
            json!({
                "type": "response.reasoning_summary_text.delta",
                "response_id": "resp_parts",
                "item_id": "resp_parts_rs_0",
                "output_index": 0,
                "summary_index": 0,
                "delta": "alpha",
            }),
            json!({
                "type": "response.reasoning_summary_text.done",
                "response_id": "resp_parts",
                "item_id": "resp_parts_rs_0",
                "output_index": 0,
                "summary_index": 0,
                "text": "alpha",
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "response_id": "resp_parts",
                "item_id": "resp_parts_rs_0",
                "output_index": 0,
                "summary_index": 1,
                "delta": "beta",
            }),
            json!({
                "type": "response.reasoning_summary_text.done",
                "response_id": "resp_parts",
                "item_id": "resp_parts_rs_0",
                "output_index": 0,
                "summary_index": 1,
                "text": "beta",
            }),
        ] {
            frames.extend(
                state
                    .push_line(&report_context, data_line(event))
                    .expect("reasoning event should parse"),
            );
        }

        let reasoning = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ReasoningDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(reasoning, vec!["alpha", "beta"]);
    }

    #[test]
    fn openai_responses_provider_state_does_not_duplicate_added_reasoning_item_summary() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let mut frames = Vec::new();

        for event in [
            json!({
                "type": "response.output_item.added",
                "response_id": "resp_added_summary",
                "output_index": 0,
                "item": {
                    "type": "reasoning",
                    "id": "resp_added_summary_rs_0",
                    "summary": [{
                        "type": "summary_text",
                        "text": "alpha",
                    }]
                }
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "response_id": "resp_added_summary",
                "item_id": "resp_added_summary_rs_0",
                "output_index": 0,
                "summary_index": 0,
                "delta": "alpha",
            }),
        ] {
            frames.extend(
                state
                    .push_line(&report_context, data_line(event))
                    .expect("reasoning event should parse"),
            );
        }

        let reasoning = frames
            .iter()
            .filter_map(|frame| match &frame.event {
                CanonicalStreamEvent::ReasoningDelta(text) => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(reasoning, vec!["alpha"]);
    }

    #[test]
    fn openai_responses_provider_state_uses_reasoning_item_as_fallback() {
        let mut state = OpenAIResponsesProviderState::default();
        let report_context = json!({});
        let frames = state
            .push_line(
                &report_context,
                data_line(json!({
                    "type": "response.output_item.done",
                    "response_id": "resp_item_fallback",
                    "output_index": 0,
                    "item": {
                        "type": "reasoning",
                        "id": "resp_item_fallback_rs_0",
                        "summary": [{
                            "type": "summary_text",
                            "text": "item fallback reasoning",
                        }]
                    }
                })),
            )
            .expect("reasoning item should parse");

        assert!(frames.iter().any(|frame| matches!(
            frame.event,
            CanonicalStreamEvent::ReasoningDelta(ref text) if text == "item fallback reasoning"
        )));
    }
}

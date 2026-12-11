//! Small, deterministic repairs for explicit protocol-field refusals.
//!
//! This module never sends a request or decides whether replay is safe. The
//! request coordinator owns that decision and the per-request repair budget.
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub use super::request_refusal::{converted_root_field_provenance, REQUEST_REPAIR_ROOT_PROVENANCE};

const MAX_ERROR_BYTES: usize = 1024 * 1024;
pub const MAX_REQUEST_REPAIR_ACTIONS: usize = 16;
use crate::protocol::canonical::{
    canonical_response_format_instruction, canonical_response_format_to_openai,
    gemini_response_format_to_canonical, openai_response_format_to_canonical,
    JSON_FORMAT_INSTRUCTION_PREFIX as FORMAT_INSTRUCTION,
};
static STRICT_PATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\btools(?:\[\d+\]|\.\d+)(?:\.function)?\.strict\b")
        .expect("constant tool strict path")
});
static TOKEN_WANTED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:use|supports?|requires?|expected)\s+(?:the\s+)?(?:parameter\s+)?['"\x60]?(max_completion_tokens|max_tokens)\b"#)
        .expect("constant token field refusal")
});
static THINKING_NEEDED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)thinking[._ ]type\W+(?:must|should|has to) be\W+enabled\b")
        .expect("constant thinking refusal")
});
static ADAPTIVE_THINKING_NEEDED: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)thinking\.type\.enabled\W+is not supported|requires adaptive thinking\W+omit thinking|use\W+thinking\.type\W?[=.:]\W?adaptive\b|thinking[._ ]type\W+(?:must|should|has to)\s+be\W+adaptive\b")
        .expect("constant adaptive thinking refusal")
});
static THINKING_BACK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)`?(content\[\]\.thinking|reasoning_content)`? in the thinking mode must be passed back\b")
        .expect("constant historical thinking refusal")
});
static BOUND_THINKING: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)invalid `?signature`? in `?thinking`? block|bound to a different conversation|not created in this conversation|invalid data in `?redacted_thinking`? block")
        .expect("constant thinking signature refusal")
});
static THINKING_BLOCK_PATH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\bmessages(?:\.(\d+)|\[(\d+)\])\.content(?:\.(\d+)|\[(\d+)\])")
        .expect("constant thinking block path")
});
static IMAGE_CAP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:too many images: maximum allowed for model \S+ is (\d+)|(?:at most|maximum(?: of)?) (\d+) images)")
        .expect("constant image cap refusal")
});
static BYTE_CAP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(\d+(?:\.\d+)?)\s*(bytes|b|kb|kib|mb|mib|gb|gib)\b")
        .expect("constant byte cap refusal")
});
static ENCRYPTED_REFUSAL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)invalid_encrypted_content|invalid[ _]encrypted[ _](?:summary|content)|encrypted[ _]content.{0,80}could not be (?:verified|decrypted)|could not (?:decrypt|verify).{0,40}encrypted[ _]content|requested[ _]item.{0,80}created[ _]under[ _]a[ _]different[ _](?:azure|\*\*\*)[ _]openai[ _]resource")
        .expect("constant encrypted history refusal")
});
static TOKEN_FLOOR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|[^a-z0-9_.])(?P<field>max_(?:completion_|output_)?tokens|maxOutputTokens)\b.{0,60}?(?P<op>greater than(?: or equal to)?|more than|larger than|at least|>=|>)\s*(?P<minimum>\d+)").expect("constant output token floor")
});
static TOKEN_FLOOR_VALUE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?P<op>greater than(?: or equal to)?|more than|larger than|at least|>=|>)\s*(?P<minimum>\d+)").expect("constant located output token floor")
});
static EFFORT_FIELD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\breasoning[_. -]*effort\b|\bthinking[_. -]*(?:level|mode)\b")
        .expect("constant reasoning level field")
});
static EFFORT_VALUES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:supported (?:values|levels)|allowed (?:values|levels)|valid (?:values|levels)|expected one of|must be one of|should be|input should be)\s*(?:are\s*)?[:=]?\s*\[?\s*((?:['"\x60]?(?:none|minimal|low|medium|high|xhigh|max)['"\x60]?)(?:\s*(?:,|\bor\b|\|)\s*['"\x60]?(?:none|minimal|low|medium|high|xhigh|max)['"\x60]?)*)"#).expect("constant accepted reasoning levels")
});
static EFFORT_LEVEL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(none|minimal|low|medium|high|xhigh|max)\b")
        .expect("constant reasoning level")
});

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestRepair {
    UseMaxTokens,
    UseMaxCompletionTokens,
    OmitToolStrict,
    SchemaAsJsonObject,
    FormatAsInstruction,
    RequireStream,
    EnableThinking,
    UseAdaptiveThinking,
    ReplayToolThinking,
    ClaudeCacheTtlAsDefault,
    DropRefusedRootField {
        field: String,
    },
    DropRejectedMessageReasoning {
        message_index: u32,
        field: String,
    },
    RemoveReasoningDetailStreamIndex {
        message_index: u32,
        entry_index: u32,
    },
    ContinueAfterAssistant,
    DropForeignEncryptedContent,
    DropEncryptedContent,
    CustomToolsAsFunctions,
    ClaudeDeferredToolsAsDirect,
    OmitGoogleThoughtSignatures,
    UseMinimumReasoningEffort {
        effort: String,
    },
    RaiseOutputTokenFloor {
        field: String,
        min_tokens: u32,
    },
    DropRejectedThinking {
        message_index: u32,
        block_index: u32,
    },
    TrimHistoryImages {
        max_images: u32,
    },
    TrimHistoryImageBytes {
        max_bytes: u32,
    },
    FoldToolSchemaRoots,
    ToolOneOfAsAnyOf,
}

impl RequestRepair {
    /// Both token spellings consume one step, preventing A -> B -> A loops.
    pub fn budget_key(&self) -> &'static str {
        match self {
            Self::UseMaxTokens | Self::UseMaxCompletionTokens => "token_field",
            Self::OmitToolStrict => "tool_strict",
            Self::SchemaAsJsonObject => "schema_as_json_object",
            Self::FormatAsInstruction => "format_as_instruction",
            Self::RequireStream => "require_stream",
            Self::EnableThinking => "enable_thinking",
            Self::UseAdaptiveThinking => "adaptive_thinking",
            Self::ReplayToolThinking => "thinking_back",
            Self::ClaudeCacheTtlAsDefault => "claude_cache_ttl",
            Self::DropRefusedRootField { .. } => "refused_root_field",
            Self::DropRejectedMessageReasoning { .. } => "rejected_message_reasoning",
            Self::RemoveReasoningDetailStreamIndex { .. } => "reasoning_detail_stream_index",
            Self::ContinueAfterAssistant => "assistant_tail",
            Self::DropForeignEncryptedContent => "foreign_encrypted_content",
            Self::DropEncryptedContent => "encrypted_content",
            Self::CustomToolsAsFunctions => "custom_tools",
            Self::ClaudeDeferredToolsAsDirect => "claude_deferred_tools",
            Self::OmitGoogleThoughtSignatures => "google_thought_signatures",
            Self::UseMinimumReasoningEffort { .. } => "minimum_reasoning_effort",
            Self::RaiseOutputTokenFloor { .. } => "output_token_floor",
            Self::DropRejectedThinking { .. } => "rejected_thinking",
            Self::TrimHistoryImages { .. } => "history_image_count",
            Self::TrimHistoryImageBytes { .. } => "history_image_bytes",
            Self::FoldToolSchemaRoots => "tool_schema_object_root",
            Self::ToolOneOfAsAnyOf => "tool_schema_one_of",
        }
    }

    /// Independent optional fields may each be refused, while the coordinator's
    /// total repair bound still limits the request across every category.
    pub fn budget_identity(&self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::DropRefusedRootField { field } => {
                std::borrow::Cow::Owned(format!("{}:{field}", self.budget_key()))
            }
            _ => std::borrow::Cow::Borrowed(self.budget_key()),
        }
    }

    pub fn is_lossy(&self) -> bool {
        matches!(
            self,
            Self::OmitToolStrict
                | Self::SchemaAsJsonObject
                | Self::FormatAsInstruction
                | Self::EnableThinking
                | Self::UseAdaptiveThinking
                | Self::ReplayToolThinking
                | Self::ClaudeCacheTtlAsDefault
                | Self::DropRefusedRootField { .. }
                | Self::DropRejectedMessageReasoning { .. }
                | Self::RemoveReasoningDetailStreamIndex { .. }
                | Self::ContinueAfterAssistant
                | Self::DropForeignEncryptedContent
                | Self::DropEncryptedContent
                | Self::CustomToolsAsFunctions
                | Self::ClaudeDeferredToolsAsDirect
                | Self::OmitGoogleThoughtSignatures
                | Self::UseMinimumReasoningEffort { .. }
                | Self::RaiseOutputTokenFloor { .. }
                | Self::DropRejectedThinking { .. }
                | Self::TrimHistoryImages { .. }
                | Self::TrimHistoryImageBytes { .. }
                | Self::FoldToolSchemaRoots
                | Self::ToolOneOfAsAnyOf
        )
    }

    pub fn is_valid(&self) -> bool {
        match self {
            Self::UseMinimumReasoningEffort { effort } => matches!(
                effort.as_str(),
                "none" | "minimal" | "low" | "medium" | "high"
            ),
            Self::RaiseOutputTokenFloor { field, min_tokens } => {
                matches!(
                    field.as_str(),
                    "max_tokens"
                        | "max_completion_tokens"
                        | "max_output_tokens"
                        | "maxOutputTokens"
                ) && (1..=1024).contains(min_tokens)
            }
            Self::DropRefusedRootField { field } => super::request_refusal::valid_field_name(field),
            Self::DropRejectedMessageReasoning {
                message_index,
                field,
            } => *message_index <= 65_535 && super::request_refusal::reasoning_field(field),
            Self::RemoveReasoningDetailStreamIndex {
                message_index,
                entry_index,
            } => *message_index <= 65_535 && *entry_index <= 65_535,
            Self::DropRejectedThinking {
                message_index,
                block_index,
            } => *message_index <= 65_535 && *block_index <= 65_535,
            Self::TrimHistoryImages { max_images } => (1..=4096).contains(max_images),
            Self::TrimHistoryImageBytes { max_bytes } => {
                (1024..=64 * 1024 * 1024).contains(max_bytes)
            }
            _ => true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RepairedRequest {
    pub rule: RequestRepair,
    pub body: Value,
}

/// Select only a rule supported by an explicit field refusal. Invalid schema
/// values, auth/rate-limit failures, and arbitrary server failures do not match.
pub fn repair_refused_request(
    protocol: &str,
    body: &Value,
    status: u16,
    error: &str,
    strict: bool,
) -> Option<RepairedRequest> {
    repair_refused_request_with_context(protocol, body, status, error, strict, None)
}

/// Internal provenance is required before a repair may change automatic cache
/// marks. Callers without that evidence retain the context-free behavior.
pub fn repair_refused_request_with_context(
    protocol: &str,
    body: &Value,
    status: u16,
    error: &str,
    strict: bool,
    report_context: Option<&Value>,
) -> Option<RepairedRequest> {
    if !matches!(status, 400 | 413 | 422) || error.len() > MAX_ERROR_BYTES {
        return None;
    }
    let evidence = error_evidence(error)?;
    let lower = evidence.to_ascii_lowercase();
    if let Some(rule) = media_cap_rule(body, &evidence) {
        if strict {
            return None;
        }
        return Some(RepairedRequest {
            body: apply_request_repair(protocol, body, rule.clone())?,
            rule,
        });
    }
    // Only an explicit size limit can turn a 413 into a media repair.
    if status == 413 {
        return None;
    }
    let unsupported = [
        "unsupported",
        "not supported",
        "does not support",
        "not allowed",
        "not permitted",
        "unrecognized",
        "unknown parameter",
        "unknown field",
        "unavailable",
        "not available",
        "extra_forbidden",
        "extra fields",
        "extra inputs",
        "forbidden",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase));

    let thinking_back = THINKING_BACK.captures(&evidence).is_some_and(|captures| {
        matches!(
            (protocol, captures[1].to_ascii_lowercase().as_str()),
            ("openai:chat", "reasoning_content") | ("claude:messages", "content[].thinking")
        )
    });
    let reasoning_refusal = (protocol == "openai:chat")
        .then(|| super::request_refusal::refused_message_reasoning(error))
        .flatten();
    let reasoning_index_refusal = (protocol == "openai:chat")
        .then(|| super::request_refusal::refused_reasoning_index(&evidence, body))
        .flatten();
    let rule = if protocol == "openai:responses" && ENCRYPTED_REFUSAL.is_match(&evidence) {
        if super::encrypted_history::remove_refused(body, report_context, true).is_some() {
            RequestRepair::DropForeignEncryptedContent
        } else {
            RequestRepair::DropEncryptedContent
        }
    } else if matches!(protocol, "openai:chat" | "openai:responses")
        && super::custom_tools::custom_tools_refused(&evidence)
    {
        RequestRepair::CustomToolsAsFunctions
    } else if protocol == "claude:messages"
        && super::deferred_tools::deferred_tools_refused(&evidence)
    {
        RequestRepair::ClaudeDeferredToolsAsDirect
    } else if protocol == "openai:chat"
        && super::request_refusal::refuses_google_thought_signature(error)
    {
        RequestRepair::OmitGoogleThoughtSignatures
    } else if let Some(rule) = minimum_effort_rule(protocol, body, error, &evidence) {
        rule
    } else if let Some(rule) = token_floor_rule(protocol, body, error, &evidence) {
        rule
    } else if let Some((message_index, entry_index)) = reasoning_index_refusal {
        RequestRepair::RemoveReasoningDetailStreamIndex {
            message_index,
            entry_index,
        }
    } else if let Some((message_index, field)) = reasoning_refusal {
        RequestRepair::DropRejectedMessageReasoning {
            message_index,
            field,
        }
    } else if protocol == "claude:messages" && BOUND_THINKING.is_match(&evidence) {
        let mut positions = std::collections::BTreeSet::new();
        for captures in THINKING_BLOCK_PATH.captures_iter(&evidence) {
            let message_index = captures
                .get(1)
                .or_else(|| captures.get(2))?
                .as_str()
                .parse()
                .ok()?;
            let block_index = captures
                .get(3)
                .or_else(|| captures.get(4))?
                .as_str()
                .parse()
                .ok()?;
            positions.insert((message_index, block_index));
            if positions.len() > 1 {
                return None;
            }
        }
        // Never interpret an unlocated signature error as permission to erase history.
        let (message_index, block_index) = positions.into_iter().next()?;
        RequestRepair::DropRejectedThinking {
            message_index,
            block_index,
        }
    } else if thinking_back {
        RequestRepair::ReplayToolThinking
    } else if protocol == "claude:messages" && cache_ttl_refusal(error, &lower, unsupported) {
        RequestRepair::ClaudeCacheTtlAsDefault
    } else if super::request_refusal::refuses_prefill(&evidence) {
        RequestRepair::ContinueAfterAssistant
    } else if [
        "tool parameter root must be an object type",
        "does not support oneof, allof, or anyof at the top level",
        "schema must have type 'object' and not have 'oneof'",
        "schema must be a json schema of 'type: \"object\"'",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase))
    {
        RequestRepair::FoldToolSchemaRoots
    } else if lower.contains("unsupported schema keyword: oneof") {
        RequestRepair::ToolOneOfAsAnyOf
    } else if protocol == "claude:messages" && ADAPTIVE_THINKING_NEEDED.is_match(&evidence) {
        RequestRepair::UseAdaptiveThinking
    } else if protocol == "claude:messages" && THINKING_NEEDED.is_match(&evidence) {
        RequestRepair::EnableThinking
    } else if protocol == "openai:chat"
        && unsupported
        && lower.contains("max_tokens")
        && lower.contains("max_completion_tokens")
    {
        match TOKEN_WANTED
            .captures(&evidence)?
            .get(1)?
            .as_str()
            .to_ascii_lowercase()
            .as_str()
        {
            "max_tokens" => RequestRepair::UseMaxTokens,
            "max_completion_tokens" => RequestRepair::UseMaxCompletionTokens,
            _ => return None,
        }
    } else if matches!(protocol, "openai:chat" | "openai:responses")
        && unsupported
        && (STRICT_PATH.is_match(&evidence) || located_tool_strict_refusal(error))
    {
        RequestRepair::OmitToolStrict
    } else if matches!(protocol, "openai:chat" | "openai:responses")
        && [
            "stream must be set to true",
            "stream must be true",
            "only supports streaming",
            "only streaming is supported",
            "streaming is required",
            "stream=true is required",
        ]
        .iter()
        .any(|phrase| lower.contains(phrase))
    {
        RequestRepair::RequireStream
    } else if unsupported
        && [
            "response_format",
            "text.format",
            "output_config.format",
            "json_schema",
            "json_object",
            "responsemimetype",
            "response_mime_type",
            "responseschema",
            "response_schema",
            "responsejsonschema",
        ]
        .iter()
        .any(|phrase| lower.contains(phrase))
    {
        let format = request_format(protocol, body)?;
        if matches!(protocol, "openai:chat" | "openai:responses")
            && format.get("type").and_then(Value::as_str) == Some("json_schema")
        {
            RequestRepair::SchemaAsJsonObject
        } else {
            RequestRepair::FormatAsInstruction
        }
    } else if let Some(field) =
        super::request_refusal::refused_root_field(protocol, body, error, report_context)
    {
        RequestRepair::DropRefusedRootField { field }
    } else {
        return None;
    };
    if strict && rule.is_lossy() {
        return None;
    }
    let body = apply_request_repair_with_context(protocol, body, rule.clone(), report_context)?;
    Some(RepairedRequest { rule, body })
}

fn effort_path(protocol: &str) -> Option<&'static str> {
    match protocol {
        "openai:chat" => Some("/reasoning_effort"),
        "openai:responses" => Some("/reasoning/effort"),
        "claude:messages" => Some("/output_config/effort"),
        "gemini:generate_content" => Some("/generationConfig/thinkingConfig/thinkingLevel"),
        _ => None,
    }
}

fn minimum_effort_rule(
    protocol: &str,
    body: &Value,
    error: &str,
    evidence: &str,
) -> Option<RequestRepair> {
    fn locations_match(value: &Value, expected: &str, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        if let Some(values) = value.as_array() {
            return values
                .iter()
                .all(|value| locations_match(value, expected, depth + 1));
        }
        let Some(object) = value.as_object() else {
            return true;
        };
        if let Some(param) = object
            .get("param")
            .and_then(Value::as_str)
            .filter(|param| !param.is_empty())
        {
            if param != expected {
                return false;
            }
        }
        if let Some(loc) = object.get("loc") {
            let Some(loc) = loc.as_array() else {
                return false;
            };
            let loc = if loc.first().and_then(Value::as_str) == Some("body") {
                &loc[1..]
            } else {
                loc.as_slice()
            };
            let Some(parts) = loc.iter().map(Value::as_str).collect::<Option<Vec<_>>>() else {
                return false;
            };
            if parts.join(".") != expected {
                return false;
            }
        }
        ["error", "errors", "detail", "details"].iter().all(|key| {
            object
                .get(*key)
                .is_none_or(|value| locations_match(value, expected, depth + 1))
        })
    }
    let expected = effort_path(protocol)?
        .trim_start_matches('/')
        .replace('/', ".");
    if serde_json::from_str::<Value>(error)
        .ok()
        .is_some_and(|fault| !locations_match(&fault, &expected, 0))
    {
        return None;
    }
    let current = body
        .pointer(effort_path(protocol)?)?
        .as_str()?
        .to_ascii_lowercase();
    if !matches!(current.as_str(), "none" | "minimal") {
        return None;
    }
    let lower = evidence.to_ascii_lowercase();
    let explicitly_rejected = [
        "unsupported",
        "not supported",
        "invalid",
        "expected one of",
        "must be one of",
        "input should be",
    ]
    .iter()
    .any(|word| lower.contains(word));
    if !explicitly_rejected || !EFFORT_FIELD.is_match(evidence) {
        return None;
    }
    let mut supported = std::collections::BTreeSet::new();
    for list in EFFORT_VALUES.captures_iter(evidence) {
        for level in EFFORT_LEVEL.captures_iter(&list[1]) {
            supported.insert(level[1].to_ascii_lowercase());
        }
    }
    // Require the upstream to actually name its supported levels. Deployment
    // aliases do not establish a model capability, and value errors in other
    // fields never authorize increasing reasoning.
    if supported.contains(&current) {
        return None;
    }
    let effort = ["none", "minimal", "low", "medium", "high"]
        .into_iter()
        .find(|level| supported.contains(*level))?;
    Some(RequestRepair::UseMinimumReasoningEffort {
        effort: effort.into(),
    })
}

fn token_field_path(protocol: &str, field: &str) -> Option<String> {
    match (protocol, field) {
        ("openai:chat", "max_tokens" | "max_completion_tokens")
        | ("openai:responses", "max_output_tokens")
        | ("claude:messages", "max_tokens") => Some(format!("/{field}")),
        ("gemini:generate_content", "maxOutputTokens") => {
            Some(format!("/generationConfig/{field}"))
        }
        _ => None,
    }
}

fn token_floor_rule(
    protocol: &str,
    body: &Value,
    error: &str,
    evidence: &str,
) -> Option<RequestRepair> {
    fn floor(captures: &regex::Captures<'_>) -> Option<u32> {
        let number: u32 = captures.name("minimum")?.as_str().parse().ok()?;
        let op = captures.name("op")?.as_str().to_ascii_lowercase();
        let minimum = if matches!(op.as_str(), "at least" | "greater than or equal to" | ">=") {
            number
        } else {
            number.checked_add(1)?
        };
        (1..=1024).contains(&minimum).then_some(minimum)
    }
    let mut candidates = std::collections::BTreeSet::new();
    fn has_location(fault: &Value, depth: usize) -> bool {
        if depth > 8 {
            return true;
        }
        if let Some(values) = fault.as_array() {
            return values.iter().any(|value| has_location(value, depth + 1));
        }
        let Some(object) = fault.as_object() else {
            return false;
        };
        object
            .get("param")
            .and_then(Value::as_str)
            .is_some_and(|param| !param.is_empty())
            || object.get("loc").is_some()
            || ["error", "errors", "detail", "details"].iter().any(|key| {
                object
                    .get(*key)
                    .is_some_and(|value| has_location(value, depth + 1))
            })
    }
    let fault = serde_json::from_str::<Value>(error).ok();
    if !fault.as_ref().is_some_and(|fault| has_location(fault, 0)) {
        for captures in TOKEN_FLOOR.captures_iter(evidence) {
            if let Some(minimum) = floor(&captures) {
                candidates.insert((captures["field"].to_owned(), minimum));
            }
        }
    }
    fn located_floors(
        protocol: &str,
        fault: &Value,
        depth: usize,
        candidates: &mut std::collections::BTreeSet<(String, u32)>,
    ) {
        if depth > 8 || candidates.len() > 16 {
            return;
        }
        if let Some(values) = fault.as_array() {
            for value in values {
                located_floors(protocol, value, depth + 1, candidates);
            }
            return;
        }
        let Some(object) = fault.as_object() else {
            return;
        };
        let location = object.get("loc").and_then(Value::as_array).and_then(|loc| {
            let loc = if loc.first().and_then(Value::as_str) == Some("body") {
                &loc[1..]
            } else {
                loc.as_slice()
            };
            match loc {
                [field] => field.as_str(),
                [generation, field]
                    if generation.as_str() == Some("generationConfig")
                        && protocol == "gemini:generate_content" =>
                {
                    field.as_str()
                }
                _ => None,
            }
        });
        // OpenAI param and FastAPI loc identify an actual output cap. Business
        // input, nested tool parameters and echoed request values are not read.
        if let (Some(field), Some(message)) = (
            object.get("param").and_then(Value::as_str).or(location),
            object
                .get("message")
                .or_else(|| object.get("msg"))
                .and_then(Value::as_str),
        ) {
            if token_field_path(protocol, field).is_some() {
                for captures in TOKEN_FLOOR_VALUE.captures_iter(message) {
                    if let Some(minimum) = floor(&captures) {
                        candidates.insert((field.into(), minimum));
                    }
                }
            }
        }
        for key in ["error", "errors", "detail", "details"] {
            if let Some(value) = object.get(key) {
                located_floors(protocol, value, depth + 1, candidates);
            }
        }
    }
    if let Some(fault) = fault {
        located_floors(protocol, &fault, 0, &mut candidates);
    }
    if candidates.len() != 1 {
        return None;
    }
    let (field, min_tokens) = candidates.into_iter().next()?;
    let path = token_field_path(protocol, &field)?;
    (body.pointer(&path)?.as_u64()? < u64::from(min_tokens))
        .then_some(RequestRepair::RaiseOutputTokenFloor { field, min_tokens })
}

/// An uncommitted HTTP 200 SSE error can have no numeric status (classifiers
/// infer 500 for api_error and 502 for an untyped failure). Only the precise
/// semantic refusals below may use those fallbacks; an explicit numeric error
/// status, authentication error or rate limit is never reclassified.
pub fn repair_refused_stream_request_with_context(
    protocol: &str,
    body: &Value,
    status: u16,
    error: &str,
    strict: bool,
    context: Option<&Value>,
) -> Option<RepairedRequest> {
    if error.len() > MAX_ERROR_BYTES {
        return None;
    }
    if !matches!(status, 500 | 502) {
        return repair_refused_request_with_context(protocol, body, status, error, strict, context);
    }
    let fault: Value = serde_json::from_str(error).ok()?;
    fn incompatible_status(value: &Value, depth: usize) -> bool {
        if depth > 8 {
            return true;
        }
        let Some(object) = value.as_object() else {
            return false;
        };
        for key in [
            "status",
            "status_code",
            "http_status",
            "http_status_code",
            "code",
        ] {
            if let Some(value) = object.get(key) {
                let code = value
                    .as_u64()
                    .or_else(|| value.as_str().and_then(|value| value.parse().ok()));
                if code.is_some_and(|code| code != 400 && code != 422) {
                    return true;
                }
            }
        }
        object
            .get("error")
            .is_some_and(|error| incompatible_status(error, depth + 1))
    }
    if incompatible_status(&fault, 0) {
        return None;
    }
    let evidence = error_evidence(error)?;
    let lower = evidence.to_ascii_lowercase();
    if [
        "authentication",
        "unauthorized",
        "permission_denied",
        "rate_limit",
        "quota",
        "overloaded",
    ]
    .iter()
    .any(|word| lower.contains(word))
    {
        return None;
    }
    let repaired =
        repair_refused_request_with_context(protocol, body, 400, error, strict, context)?;
    matches!(
        repaired.rule,
        RequestRepair::UseMinimumReasoningEffort { .. }
            | RequestRepair::UseAdaptiveThinking
            | RequestRepair::DropForeignEncryptedContent
            | RequestRepair::DropEncryptedContent
    )
    .then_some(repaired)
}

/// Reapply a previously verified capability without parsing an error message.
/// Returns None when the request is inapplicable or already has the desired shape.
pub fn apply_request_repair(protocol: &str, body: &Value, rule: RequestRepair) -> Option<Value> {
    apply_request_repair_with_context(protocol, body, rule, None)
}

/// Reapply a verified rule against the current request's internal provenance.
/// A previous successful downgrade never authorizes changing explicit marks in
/// a later request that has no automatic-mark proof of its own.
pub fn apply_request_repair_with_context(
    protocol: &str,
    body: &Value,
    rule: RequestRepair,
    report_context: Option<&Value>,
) -> Option<Value> {
    if !rule.is_valid() {
        return None;
    }
    match &rule {
        RequestRepair::OmitGoogleThoughtSignatures => {
            if protocol != "openai:chat" {
                return None;
            }
            return super::request_refusal::omit_google_thought_signatures(body);
        }
        RequestRepair::DropForeignEncryptedContent | RequestRepair::DropEncryptedContent => {
            if protocol != "openai:responses" {
                return None;
            }
            return super::encrypted_history::remove_refused(
                body,
                report_context,
                rule == RequestRepair::DropForeignEncryptedContent,
            );
        }
        RequestRepair::CustomToolsAsFunctions => {
            return super::custom_tools::wrap_custom_tools(protocol, body);
        }
        RequestRepair::ClaudeDeferredToolsAsDirect => {
            if protocol != "claude:messages" {
                return None;
            }
            return super::deferred_tools::inline_deferred_tools(body);
        }
        RequestRepair::UseMinimumReasoningEffort { effort } => {
            let path = effort_path(protocol)?;
            let current = body.pointer(path)?.as_str()?;
            if !matches!(current.to_ascii_lowercase().as_str(), "none" | "minimal")
                || current.eq_ignore_ascii_case(effort)
            {
                return None;
            }
            let mut output = body.clone();
            *output.pointer_mut(path)? = Value::String(effort.clone());
            return Some(output);
        }
        RequestRepair::RaiseOutputTokenFloor { field, min_tokens } => {
            let path = token_field_path(protocol, field)?;
            if body.pointer(&path)?.as_u64()? >= u64::from(*min_tokens) {
                return None;
            }
            let mut output = body.clone();
            *output.pointer_mut(&path)? = json!(min_tokens);
            return Some(output);
        }
        RequestRepair::RemoveReasoningDetailStreamIndex {
            message_index,
            entry_index,
        } => {
            if protocol != "openai:chat" {
                return None;
            }
            return super::chat_reasoning::remove_refused_reasoning_detail_index(
                body,
                *message_index,
                *entry_index,
            );
        }
        RequestRepair::DropRefusedRootField { field } => {
            return super::request_refusal::omit_root_field(protocol, body, field, report_context);
        }
        RequestRepair::DropRejectedMessageReasoning {
            message_index,
            field,
        } => {
            if protocol != "openai:chat" {
                return None;
            }
            return super::chat_reasoning::remove_refused_message_reasoning(
                body,
                *message_index,
                field,
            );
        }
        RequestRepair::ContinueAfterAssistant => {
            return super::request_refusal::continue_after_assistant(
                protocol,
                body,
                report_context,
            );
        }
        RequestRepair::ClaudeCacheTtlAsDefault => {
            if protocol != "claude:messages" {
                return None;
            }
            return super::prompt_cache::downgrade_automatic_cache_ttl(body, report_context);
        }
        RequestRepair::DropRejectedThinking {
            message_index,
            block_index,
        } => {
            if protocol != "claude:messages" {
                return None;
            }
            return super::thinking_history::remove_rejected_thinking_from(
                body,
                *message_index,
                *block_index,
            );
        }
        RequestRepair::ReplayToolThinking => {
            return super::thinking_history::fill_tool_turn_thinking(protocol, body)
        }
        RequestRepair::FoldToolSchemaRoots | RequestRepair::ToolOneOfAsAnyOf => {
            let mut output = body.clone();
            let changed = if rule == RequestRepair::FoldToolSchemaRoots {
                super::tool_schema::fold_tool_schema_roots(protocol, &mut output)
            } else {
                super::tool_schema::tool_one_of_as_any_of(protocol, &mut output)
            };
            return changed.then_some(output);
        }
        RequestRepair::TrimHistoryImages { max_images } => {
            return super::history_images::fit_count(protocol, body, *max_images)
        }
        RequestRepair::TrimHistoryImageBytes { max_bytes } => {
            return super::history_images::fit_bytes(protocol, body, *max_bytes)
        }
        _ => {}
    }
    let mut output = body.clone();
    let root = output.as_object_mut()?;
    match rule {
        RequestRepair::EnableThinking => {
            if protocol != "claude:messages"
                || matches!(
                    root.get("thinking")
                        .and_then(|t| t.get("type"))
                        .and_then(Value::as_str),
                    Some("enabled" | "adaptive")
                )
            {
                return None;
            }
            // The vendor requires enabled thinking, but that never authorizes raising the user's cap.
            if root.get("max_tokens").and_then(Value::as_u64)? <= 1024 {
                return None;
            }
            root.insert(
                "thinking".into(),
                json!({"type":"enabled", "budget_tokens":1024}),
            );
            for key in ["temperature", "top_p", "top_k"] {
                root.remove(key);
            }
        }
        RequestRepair::UseAdaptiveThinking => {
            if protocol != "claude:messages" {
                return None;
            }
            let thinking = root.get("thinking")?;
            let thinking_type = thinking.get("type").and_then(Value::as_str);
            if thinking_type == Some("disabled") {
                root.remove("thinking");
                let remove_output_config = root
                    .get_mut("output_config")
                    .and_then(Value::as_object_mut)
                    .is_some_and(|output_config| {
                        output_config.remove("effort");
                        output_config.is_empty()
                    });
                if remove_output_config {
                    root.remove("output_config");
                }
            } else {
                if !super::claude_thinking::rewrite_claude_thinking_to_adaptive(&mut output) {
                    return None;
                }
                let root = output.as_object_mut()?;
                for key in ["temperature", "top_p", "top_k"] {
                    root.remove(key);
                }
            }
        }
        RequestRepair::TrimHistoryImages { .. }
        | RequestRepair::TrimHistoryImageBytes { .. }
        | RequestRepair::FoldToolSchemaRoots
        | RequestRepair::ToolOneOfAsAnyOf
        | RequestRepair::ReplayToolThinking
        | RequestRepair::ClaudeCacheTtlAsDefault
        | RequestRepair::DropRefusedRootField { .. }
        | RequestRepair::DropRejectedMessageReasoning { .. }
        | RequestRepair::RemoveReasoningDetailStreamIndex { .. }
        | RequestRepair::ContinueAfterAssistant
        | RequestRepair::DropForeignEncryptedContent
        | RequestRepair::DropEncryptedContent
        | RequestRepair::CustomToolsAsFunctions
        | RequestRepair::ClaudeDeferredToolsAsDirect
        | RequestRepair::OmitGoogleThoughtSignatures
        | RequestRepair::UseMinimumReasoningEffort { .. }
        | RequestRepair::RaiseOutputTokenFloor { .. }
        | RequestRepair::DropRejectedThinking { .. } => {
            unreachable!("media rules return above")
        }
        RequestRepair::UseMaxTokens | RequestRepair::UseMaxCompletionTokens => {
            if protocol != "openai:chat" {
                return None;
            }
            let (old, new) = if rule == RequestRepair::UseMaxTokens {
                ("max_completion_tokens", "max_tokens")
            } else {
                ("max_tokens", "max_completion_tokens")
            };
            // Conflicting explicit caps are not a field-name compatibility issue.
            let cap = root.get(old)?.clone();
            if root.get(new).is_some_and(|value| value != &cap) {
                return None;
            }
            root.remove(old);
            root.insert(new.into(), cap);
        }
        RequestRepair::OmitToolStrict => {
            if !matches!(protocol, "openai:chat" | "openai:responses") {
                return None;
            }
            let tools = root.get_mut("tools")?.as_array_mut()?;
            if !omit_tool_strict(protocol, tools) {
                return None;
            }
        }
        RequestRepair::RequireStream => {
            if !matches!(protocol, "openai:chat" | "openai:responses")
                || root.get("stream").and_then(Value::as_bool) == Some(true)
            {
                return None;
            }
            root.insert("stream".into(), Value::Bool(true));
        }
        RequestRepair::SchemaAsJsonObject | RequestRepair::FormatAsInstruction => {
            let format = request_format(protocol, body)?;
            if rule == RequestRepair::SchemaAsJsonObject
                && (!matches!(protocol, "openai:chat" | "openai:responses")
                    || format.get("type").and_then(Value::as_str) != Some("json_schema"))
            {
                return None;
            }
            let instruction = format_instruction(&format);
            let carries_schema = format
                .pointer("/json_schema/schema")
                .or_else(|| format.get("schema"))
                .is_some();
            let already_told = |text: &str| {
                if carries_schema
                    || format.get("type").and_then(Value::as_str) == Some("json_value")
                {
                    text.contains(&instruction)
                } else {
                    text.contains(FORMAT_INSTRUCTION)
                }
            };
            match protocol {
                "openai:chat" => {
                    if rule == RequestRepair::SchemaAsJsonObject {
                        root.insert("response_format".into(), json!({"type":"json_object"}));
                    } else {
                        root.remove("response_format");
                    }
                    let messages = root.get_mut("messages")?.as_array_mut()?;
                    // A second fallback must not add a weaker duplicate of the schema instruction.
                    if !messages.iter().any(|m| {
                        m.get("role").and_then(Value::as_str) == Some("system")
                            && m.get("content")
                                .and_then(Value::as_str)
                                .is_some_and(already_told)
                    }) {
                        messages.insert(0, json!({"role":"system","content":instruction}));
                    }
                }
                "openai:responses" => {
                    let text = root.get_mut("text")?.as_object_mut()?;
                    if rule == RequestRepair::SchemaAsJsonObject {
                        text.insert("format".into(), json!({"type":"json_object"}));
                    } else {
                        text.remove("format");
                    }
                    let current = root
                        .get("instructions")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if !already_told(current) {
                        let combined = if current.is_empty() {
                            instruction
                        } else {
                            format!("{current}\n\n{instruction}")
                        };
                        root.insert("instructions".into(), Value::String(combined));
                    }
                }
                "claude:messages" => {
                    root.get_mut("output_config")?
                        .as_object_mut()?
                        .remove("format");
                    match root.get_mut("system") {
                        Some(Value::String(text)) => {
                            if !already_told(text) {
                                text.push_str("\n\n");
                                text.push_str(&instruction);
                            }
                        }
                        Some(Value::Array(blocks)) => {
                            if !blocks.iter().any(|b| {
                                b.get("text")
                                    .and_then(Value::as_str)
                                    .is_some_and(already_told)
                            }) {
                                blocks.push(json!({"type":"text","text":instruction}));
                            }
                        }
                        None => {
                            root.insert("system".into(), Value::String(instruction));
                        }
                        _ => return None,
                    }
                }
                "gemini:generate_content" => {
                    let generation = root.get_mut("generationConfig")?.as_object_mut()?;
                    generation.remove("responseMimeType");
                    generation.remove("responseSchema");
                    generation.remove("responseJsonSchema");
                    let system = root
                        .entry("systemInstruction")
                        .or_insert_with(|| json!({"parts":[]}));
                    let parts = system.get_mut("parts")?.as_array_mut()?;
                    if !parts.iter().any(|b| {
                        b.get("text")
                            .and_then(Value::as_str)
                            .is_some_and(already_told)
                    }) {
                        parts.push(json!({"text":instruction}));
                    }
                }
                _ => return None,
            }
        }
    }
    (output != *body).then_some(output)
}

fn media_cap_rule(body: &Value, evidence: &str) -> Option<RequestRepair> {
    let lower = evidence.to_ascii_lowercase();
    if lower.contains("images")
        && (lower.contains("too many images")
            || lower.contains("images per request")
            || lower.contains("request may carry at most"))
    {
        if let Some(captures) = IMAGE_CAP.captures(evidence) {
            let cap = captures
                .get(1)
                .or_else(|| captures.get(2))?
                .as_str()
                .parse()
                .ok()?;
            let rule = RequestRepair::TrimHistoryImages { max_images: cap };
            return rule.is_valid().then_some(rule);
        }
    }
    if ![
        "request body",
        "request_body",
        "request payload",
        "payload too large",
        "entity too large",
        "request_too_large",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase))
        || ["context length", "context window", "token limit"]
            .iter()
            .any(|phrase| lower.contains(phrase))
    {
        return None;
    }
    let sent = serde_json::to_vec(body).ok()?.len();
    let cap = BYTE_CAP
        .captures_iter(evidence)
        .filter_map(|captures| {
            let value = captures[1].parse::<f64>().ok()?;
            let unit = match captures[2].to_ascii_lowercase().as_str() {
                "b" | "bytes" => 1.0,
                "kb" | "kib" => 1024.0,
                "mb" | "mib" => 1024.0 * 1024.0,
                "gb" | "gib" => 1024.0 * 1024.0 * 1024.0,
                _ => return None,
            };
            let bytes = value * unit;
            (bytes >= 1024.0 && bytes < sent as f64 && bytes <= 64.0 * 1024.0 * 1024.0)
                .then_some(bytes as u32)
        })
        .min()?;
    let rule = RequestRepair::TrimHistoryImageBytes {
        max_bytes: cap / 4 * 3,
    };
    rule.is_valid().then_some(rule)
}

fn omit_tool_strict(protocol: &str, tools: &mut [Value]) -> bool {
    let mut changed = false;
    for tool in tools {
        if protocol == "openai:responses"
            && tool.get("type").and_then(Value::as_str) == Some("namespace")
        {
            if let Some(nested) = tool.get_mut("tools").and_then(Value::as_array_mut) {
                changed |= omit_tool_strict(protocol, nested);
            }
            continue;
        }
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            continue;
        }
        let function = if protocol == "openai:chat" {
            tool.get_mut("function").and_then(Value::as_object_mut)
        } else {
            tool.as_object_mut()
        };
        if let Some(function) = function {
            changed |= function.remove("strict").is_some();
        }
    }
    changed
}

fn request_format(protocol: &str, body: &Value) -> Option<Value> {
    let format = match protocol {
        "openai:chat" => body.get("response_format")?.clone(),
        "openai:responses" => body.pointer("/text/format")?.clone(),
        "claude:messages" => body.pointer("/output_config/format")?.clone(),
        "gemini:generate_content" => {
            let format = gemini_response_format_to_canonical(body.get("generationConfig"))?;
            canonical_response_format_to_openai(&format)
        }
        _ => return None,
    };
    matches!(
        format.get("type").and_then(Value::as_str),
        Some("json_schema" | "json_object" | "json_value")
    )
    .then_some(format)
}

fn format_instruction(format: &Value) -> String {
    openai_response_format_to_canonical(Some(format))
        .as_ref()
        .and_then(canonical_response_format_instruction)
        .expect("request_format must describe a supported structured output format")
}

fn cache_ttl_refusal(error: &str, lower: &str, unsupported: bool) -> bool {
    if located_cache_ttl_refusal(error) {
        return true;
    }
    let names_field = |field| {
        lower
            .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
            .any(|word| word == field)
    };
    if !names_field("cache_control") || !names_field("ttl") {
        return false;
    }
    unsupported
        || [
            "invalid ttl",
            "invalid cache_control.ttl",
            "ttl is invalid",
            "ttl must be",
            "ttl should be",
            "ttl can only be",
        ]
        .iter()
        .any(|phrase| lower.contains(phrase))
        || (lower.contains("1h")
            && lower.contains("5m")
            && [
                "must not come after",
                "cannot come after",
                "must come before",
            ]
            .iter()
            .any(|phrase| lower.contains(phrase)))
}

fn located_cache_ttl_refusal(error: &str) -> bool {
    fn visit(value: &Value, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        if let Some(object) = value.as_object() {
            if object.get("type").and_then(Value::as_str) == Some("extra_forbidden") {
                if let Some(loc) = object.get("loc").and_then(Value::as_array) {
                    let loc = if loc.first().and_then(Value::as_str) == Some("body") {
                        &loc[1..]
                    } else {
                        loc.as_slice()
                    };
                    let tail = match loc.first().and_then(Value::as_str) {
                        Some("cache_control") => Some(loc),
                        Some("system" | "tools")
                            if loc.get(1).is_some_and(|index| index.as_u64().is_some()) =>
                        {
                            Some(&loc[2..])
                        }
                        Some("messages")
                            if loc.get(1).is_some_and(|index| index.as_u64().is_some())
                                && loc.get(2).and_then(Value::as_str) == Some("content")
                                && loc.get(3).is_some_and(|index| index.as_u64().is_some()) =>
                        {
                            Some(&loc[4..])
                        }
                        _ => None,
                    };
                    if tail.is_some_and(|tail| {
                        tail.len() == 2
                            && tail[0].as_str() == Some("cache_control")
                            && tail[1].as_str() == Some("ttl")
                    }) {
                        return true;
                    }
                }
            }
            return ["error", "errors", "detail"]
                .iter()
                .filter_map(|key| object.get(*key))
                .any(|value| visit(value, depth + 1));
        }
        value
            .as_array()
            .is_some_and(|values| values.iter().any(|value| visit(value, depth + 1)))
    }
    serde_json::from_str::<Value>(error)
        .ok()
        .is_some_and(|value| visit(&value, 0))
}

fn error_evidence(error: &str) -> Option<String> {
    let Ok(value) = serde_json::from_str::<Value>(error) else {
        return (!error.trim().is_empty()).then(|| error.to_string());
    };
    // Read validation/error metadata, never echoed input or arbitrary payload fields.
    let mut messages = Vec::new();
    collect_error_evidence(&value, &mut messages, 0);
    (!messages.is_empty()).then(|| messages.join(" "))
}

fn collect_error_evidence(value: &Value, messages: &mut Vec<String>, depth: usize) {
    if depth > 8 {
        return;
    }
    match value {
        Value::String(text) => messages.push(text.clone()),
        Value::Array(values) => {
            for value in values {
                collect_error_evidence(value, messages, depth + 1);
            }
        }
        Value::Object(object) => {
            for key in [
                "error", "errors", "message", "msg", "detail", "type", "code", "param",
            ] {
                if let Some(value) = object.get(key) {
                    collect_error_evidence(value, messages, depth + 1);
                }
            }
        }
        _ => {}
    }
}

fn located_tool_strict_refusal(error: &str) -> bool {
    fn visit(value: &Value, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        if let Some(object) = value.as_object() {
            if object.get("type").and_then(Value::as_str) == Some("extra_forbidden") {
                if let Some(loc) = object.get("loc").and_then(Value::as_array) {
                    let loc = if loc.first().and_then(Value::as_str) == Some("body") {
                        &loc[1..]
                    } else {
                        loc
                    };
                    let mut tail = loc;
                    while tail.first().and_then(Value::as_str) == Some("tools")
                        && tail.get(1).is_some_and(Value::is_number)
                    {
                        tail = &tail[2..];
                    }
                    if tail.len() < loc.len()
                        && (tail == [json!("strict")]
                            || tail == [json!("function"), json!("strict")])
                    {
                        return true;
                    }
                }
            }
            return ["error", "errors", "detail"]
                .iter()
                .filter_map(|key| object.get(*key))
                .any(|value| visit(value, depth + 1));
        }
        value
            .as_array()
            .is_some_and(|values| values.iter().any(|value| visit(value, depth + 1)))
    }
    serde_json::from_str::<Value>(error)
        .ok()
        .is_some_and(|value| visit(&value, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_parameter_lists_are_root_only_and_independent() {
        let body = json!({"messages":[],"enable_thinking":true,"metadata":{}});
        for error in [
            "Unsupported parameter(s): `enable_thinking`, `metadata`",
            "Unsupported parameters: enable_thinking, metadata.",
        ] {
            let first = repair_refused_request("openai:chat", &body, 400, error, false).unwrap();
            assert!(first.body.get("enable_thinking").is_none());
            let second =
                repair_refused_request("openai:chat", &first.body, 400, error, false).unwrap();
            assert!(second.body.get("metadata").is_none());
        }
        for error in [
            "Unsupported parameter(s): metadata.foo",
            "Unsupported parameter(s): metadata at 'messages[0]'",
            "Unsupported parameter(s): metadata; invalid value",
            r#"{"error":{"message":"not accepted"},"input":{"message":"Unsupported parameter(s): metadata"}}"#,
        ] {
            assert!(
                repair_refused_request("openai:chat", &body, 400, error, false).is_none(),
                "{error}"
            );
        }
    }

    #[test]
    fn token_floor_requires_a_named_output_cap_and_bounded_minimum() {
        let body = json!({"messages":[],"max_tokens":1});
        for (error, expected) in [
            ("max_tokens must be greater than or equal to 16", 16),
            ("max_tokens must be greater than 16", 17),
            (
                r#"{"error":{"param":"max_tokens","message":"Expected a value >= 16"}}"#,
                16,
            ),
            (
                r#"{"detail":[{"loc":["body","max_tokens"],"type":"greater_than_equal","msg":"Input should be greater than or equal to 16"}]}"#,
                16,
            ),
        ] {
            let repaired = repair_refused_request("openai:chat", &body, 400, error, false).unwrap();
            assert_eq!(repaired.body["max_tokens"], expected);
            assert!(repair_refused_request("openai:chat", &body, 400, error, true).is_none());
        }
        for error in [
            "max_tokens must be at least 2048",
            "messages.0.max_tokens must be at least 16",
            "max_tokens must be at least 1",
            "prompt_tokens must be at least 16",
            r#"{"detail":[{"loc":["body","messages",0,"max_tokens"],"msg":"max_tokens must be at least 16"}]}"#,
        ] {
            assert!(
                repair_refused_request("openai:chat", &body, 400, error, false).is_none(),
                "{error}"
            );
        }
    }

    #[test]
    fn refused_off_effort_uses_explicit_supported_minimum() {
        let body = json!({"input":[],"reasoning":{"effort":"none","summary":"auto"}});
        let error = "Invalid reasoning_effort 'none'. Supported values: 'low', 'medium', 'high'.";
        let repaired =
            repair_refused_request("openai:responses", &body, 400, error, false).unwrap();
        assert_eq!(
            repaired.body["reasoning"],
            json!({"effort":"low","summary":"auto"})
        );
        assert!(repair_refused_request("openai:responses", &body, 400, error, true).is_none());
        assert!(repair_refused_request(
            "openai:responses",
            &body,
            400,
            "Invalid reasoning_effort 'none'",
            false
        )
        .is_none());
        let nested = format!(
            "{}",
            json!({"error":{"param":"messages[0].reasoning_effort","message":error}})
        );
        assert!(repair_refused_request("openai:responses", &body, 400, &nested, false).is_none());
        let stream_error = format!("{}", json!({"error":{"type":"api_error","message":error}}));
        for inferred_status in [500, 502] {
            assert!(repair_refused_stream_request_with_context(
                "openai:responses",
                &body,
                inferred_status,
                &stream_error,
                false,
                None
            )
            .is_some());
            for explicit_status in [401, 403, 429, 500, 502] {
                let denied = format!(
                    "{}",
                    json!({"error":{"status":explicit_status,"message":error}})
                );
                assert!(repair_refused_stream_request_with_context(
                    "openai:responses",
                    &body,
                    inferred_status,
                    &denied,
                    false,
                    None
                )
                .is_none());
            }
            assert!(repair_refused_stream_request_with_context(
                "openai:responses",
                &body,
                inferred_status,
                &stream_error,
                true,
                None
            )
            .is_none());
            assert!(repair_refused_request(
                "openai:responses",
                &body,
                inferred_status,
                &stream_error,
                false
            )
            .is_none());
        }
    }

    #[test]
    fn encrypted_refusal_is_context_scoped_and_does_not_drop_compaction() {
        let context = json!({"reasoning_carry_scope":"b".repeat(64)});
        let body = json!({"input":[{"type":"reasoning","encrypted_content":"foreign-repair-test"},{"type":"compaction","encrypted_content":"keep"},{"type":"message","role":"user","content":"hello"}]});
        let error = "The requested item was created under a different Azure OpenAI resource";
        let repaired = repair_refused_request_with_context(
            "openai:responses",
            &body,
            400,
            error,
            false,
            Some(&context),
        )
        .unwrap();
        assert_eq!(repaired.rule, RequestRepair::DropForeignEncryptedContent);
        assert_eq!(repaired.body["input"][0]["type"], "compaction");
        assert!(repair_refused_request("openai:responses", &body, 400, error, false).is_none());
        assert!(repair_refused_request_with_context(
            "openai:responses",
            &body,
            400,
            error,
            true,
            Some(&context)
        )
        .is_none());
        assert!(repair_refused_request_with_context(
            "openai:responses",
            &repaired.body,
            400,
            error,
            false,
            Some(&context)
        )
        .is_none());
    }

    #[test]
    fn google_refusal_only_omits_tool_signature_envelope() {
        let body = json!({"messages":[{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"go","arguments":"{}"},"extra_content":{"google":{"thought_signature":"sealed","other":"keep"},"vendor":"keep"}}]}]});
        let error = r#"{"error":{"code":"unsupported_parameter","param":"messages[0].tool_calls[0].extra_content.google","message":"unsupported"}}"#;
        let repaired = repair_refused_request("openai:chat", &body, 400, error, false).unwrap();
        assert_eq!(
            repaired.body["messages"][0]["tool_calls"][0]["extra_content"],
            json!({"google":{"other":"keep"},"vendor":"keep"})
        );
        assert!(repair_refused_request("openai:chat", &body, 400, error, true).is_none());
        assert!(repair_refused_request(
            "openai:chat",
            &body,
            400,
            "Invalid google thought_signature",
            false
        )
        .is_none());
    }

    #[test]
    fn optional_root_refusal_requires_field_support_evidence_not_bad_values() {
        let original = json!({"model":"m","messages":[],"metadata":{"tag":"keep unless unsupported"},"max_tokens":32});
        for status in [400, 422] {
            for error in [
                r#"{"error":{"code":"unsupported_parameter","param":"metadata","message":"Unsupported parameter: metadata"}}"#,
                r#"{"detail":[{"loc":["body","metadata"],"type":"extra_forbidden","msg":"Extra inputs are not permitted"}]}"#,
                "metadata is not supported on this model",
            ] {
                let repaired =
                    repair_refused_request("openai:chat", &original, status, error, false).unwrap();
                assert_eq!(
                    repaired.rule,
                    RequestRepair::DropRefusedRootField {
                        field: "metadata".into()
                    }
                );
                assert!(repaired.body.get("metadata").is_none());
                assert_eq!(repaired.body["messages"], original["messages"]);
                assert_eq!(repaired.body["max_tokens"], 32);
                assert!(
                    repair_refused_request("openai:chat", &original, status, error, true).is_none()
                );
            }
        }
        for error in [
            r#"{"error":{"code":"unsupported_value","param":"metadata","message":"Unsupported parameter: metadata"}}"#,
            r#"{"detail":[{"loc":["body","metadata"],"type":"dict_type","msg":"Unsupported parameter: metadata","input":{"metadata":"bad"}}]}"#,
            r#"{"error":{"param":"model","message":"Unsupported parameter: metadata"}}"#,
            r#"{"error":{"message":"prompt too long"},"input":{"message":"Unsupported parameter: metadata"}}"#,
            "Unknown name 'metadata' at 'messages[0]': Cannot find field",
            "Unsupported parameter: 'metadata'; invalid value",
            "不支持参数 metadata.foo",
            "未知请求字段：metadata[0]",
            "Unsupported parameter: metadata-other",
            "Unsupported parameter: 'model'",
            "Unsupported parameter: 'max_tokens'",
        ] {
            assert!(
                repair_refused_request("openai:chat", &original, 400, error, false).is_none(),
                "{error}"
            );
        }
        for status in [401, 403, 413, 429, 500] {
            assert!(repair_refused_request(
                "openai:chat",
                &original,
                status,
                "Unsupported parameter: metadata",
                false
            )
            .is_none());
        }
    }

    #[test]
    fn converted_unknown_root_refusal_rechecks_current_private_proof() {
        let original = json!({"messages":[{"role":"user","content":"hello"}],"vendor_hint":{"level":3},"max_tokens":32});
        let emitted = original.clone();
        let proof =
            converted_root_field_provenance("openai:chat", "claude:messages", &original, &emitted)
                .unwrap();
        assert_eq!(proof["fields"], json!(["vendor_hint"]));
        let mut context = json!({"client_api_format":"openai:chat","provider_api_format":"claude:messages","original_request_body":original});
        context[REQUEST_REPAIR_ROOT_PROVENANCE] = proof;
        let repaired = repair_refused_request_with_context(
            "claude:messages",
            &emitted,
            400,
            "Unsupported parameter: 'vendor_hint'",
            false,
            Some(&context),
        )
        .unwrap();
        assert!(repaired.body.get("vendor_hint").is_none());
        assert!(apply_request_repair("claude:messages", &emitted, repaired.rule.clone()).is_none());
        context
            .as_object_mut()
            .unwrap()
            .remove(REQUEST_REPAIR_ROOT_PROVENANCE);
        assert!(apply_request_repair_with_context(
            "claude:messages",
            &emitted,
            repaired.rule.clone(),
            Some(&context)
        )
        .is_none());
        context[REQUEST_REPAIR_ROOT_PROVENANCE] = json!({"source_format":"openai:chat","target_format":"openai:responses","fields":["vendor_hint"]});
        assert!(apply_request_repair_with_context(
            "claude:messages",
            &emitted,
            repaired.rule,
            Some(&context)
        )
        .is_none());
        let mut changed = emitted.clone();
        changed["vendor_hint"] = json!("operator replacement");
        assert!(converted_root_field_provenance(
            "openai:chat",
            "claude:messages",
            &original,
            &changed
        )
        .is_none());
        assert!(
            converted_root_field_provenance("openai:chat", "openai:chat", &original, &emitted)
                .is_none()
        );
        assert!(!RequestRepair::DropRefusedRootField {
            field: "messages[0]".into()
        }
        .is_valid());
    }

    #[test]
    fn located_chat_reasoning_refusal_only_removes_the_named_readable_field() {
        let original = json!({"messages":[
            {"role":"assistant","reasoning_content":"keep earlier","content":"first"},
            {"role":"assistant","reasoning_content":"remove this","content":"last","tool_calls":[{"function":{"arguments":"{\"reasoning_content\":\"business\"}"}}]}
        ]});
        let error = r#"{"detail":[{"loc":["body","messages",1,"assistant","reasoning_content"],"type":"extra_forbidden","msg":"Extra inputs are not permitted"}]}"#;
        let repaired = repair_refused_request("openai:chat", &original, 422, error, false).unwrap();
        assert_eq!(repaired.body["messages"][0], original["messages"][0]);
        assert!(repaired.body["messages"][1]
            .get("reasoning_content")
            .is_none());
        assert_eq!(
            repaired.body["messages"][1]["tool_calls"],
            original["messages"][1]["tool_calls"]
        );
        assert!(repair_refused_request("openai:chat", &original, 422, error, true).is_none());
        for error in [
            r#"{"detail":[{"loc":["body","messages",1,"reasoning_content"],"type":"string_type","msg":"invalid value"}]}"#,
            "the reasoning_details at position 1 entry 0 must not contain streaming index",
            "Unknown parameter: reasoning_content",
        ] {
            assert!(repair_refused_request("openai:chat", &original, 400, error, false).is_none());
        }
        let opaque = json!({"messages":[{"role":"assistant","reasoning_details":[{"type":"reasoning.encrypted","data":"sealed"}],"content":"answer"}]});
        assert!(repair_refused_request(
            "openai:chat",
            &opaque,
            400,
            "Unsupported field: 'messages.0.reasoning_details'",
            false
        )
        .is_none());
    }

    #[test]
    fn positioned_streaming_reasoning_index_refusal_requires_the_actual_readable_entry() {
        let body = json!({"messages":[{"role":"assistant","content":"answer","reasoning_details":[{"type":"reasoning.text","text":"thought","index":0}]}]});
        let refusal =
            "the reasoning_details at position 0 entry 0 must not contain streaming index";
        let repaired = repair_refused_request("openai:chat", &body, 400, refusal, false).unwrap();
        assert!(repaired.body["messages"][0]["reasoning_details"][0]
            .get("index")
            .is_none());
        assert_eq!(
            repaired.body["messages"][0]["reasoning_details"][0]["text"],
            "thought"
        );
        assert_eq!(repaired.body["messages"][0]["content"], "answer");
        assert!(repair_refused_request("openai:chat", &body, 400, refusal, true).is_none());
        for error in [
            "the reasoning_details at position 0 entry 1 must not contain streaming index",
            "the reasoning_details at position 1 entry 0 must not contain streaming index",
            "the reasoning_details at position 0 must be an array",
        ] {
            assert!(repair_refused_request("openai:chat", &body, 400, error, false).is_none());
        }
        let mut opaque = body.clone();
        opaque["messages"][0]["reasoning_details"][0]["signature"] = json!("sealed");
        assert!(repair_refused_request("openai:chat", &opaque, 400, refusal, false).is_none());
        let echo = json!({"error":{"message":"unrelated"},"input":{"message":refusal}});
        assert!(repair_refused_request(
            "openai:chat",
            &body,
            400,
            &serde_json::to_string(&echo).unwrap(),
            false
        )
        .is_none());
    }

    #[test]
    fn assistant_prefill_refusal_appends_a_turn_only_for_openai_client_history() {
        let chat = json!({"messages":[{"role":"assistant","content":"already said"}]});
        let responses = json!({"input":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"already said"}]}]});
        let refusal = "This model does not support assistant message prefill. The conversation must end with a user message.";
        for (source, original) in [("openai:chat", &chat), ("openai:responses", &responses)] {
            for (target, emitted, key) in [
                ("openai:chat", chat.clone(), "messages"),
                ("claude:messages", chat.clone(), "messages"),
                ("openai:responses", responses.clone(), "input"),
                (
                    "gemini:generate_content",
                    json!({"contents":[{"role":"model","parts":[{"text":"already said"}]}]}),
                    "contents",
                ),
            ] {
                let context = json!({"client_api_format":source,"provider_api_format":target,"original_request_body":original});
                let repaired = repair_refused_request_with_context(
                    target,
                    &emitted,
                    400,
                    refusal,
                    false,
                    Some(&context),
                )
                .unwrap();
                assert_eq!(repaired.rule, RequestRepair::ContinueAfterAssistant);
                assert_eq!(repaired.body[key][0], emitted[key][0]);
                assert_eq!(repaired.body[key][1]["role"], "user");
                assert_eq!(repaired.body[key].as_array().unwrap().len(), 2);
                assert!(repair_refused_request_with_context(
                    target,
                    &emitted,
                    400,
                    refusal,
                    true,
                    Some(&context)
                )
                .is_none());
                assert!(apply_request_repair_with_context(
                    target,
                    &repaired.body,
                    repaired.rule,
                    Some(&context)
                )
                .is_none());
            }
        }
        let native = json!({"client_api_format":"claude:messages","provider_api_format":"claude:messages","original_request_body":chat});
        assert!(repair_refused_request_with_context(
            "claude:messages",
            &chat,
            400,
            refusal,
            false,
            Some(&native)
        )
        .is_none());
        assert!(repair_refused_request("claude:messages", &chat, 400, refusal, false).is_none());
        for context in [
            json!({"client_api_format":"openai:chat","provider_api_format":"claude:messages","original_request_body":chat,"chat_pii_redaction":true}),
            json!({"client_api_format":"openai:chat","provider_api_format":"claude:messages","original_request_body":{"messages":chat["messages"],"truncated":true,"reason":"body_capture_limit_exceeded"}}),
            json!({"client_api_format":"openai:chat","provider_api_format":"claude:messages","original_request_body":{"messages":chat["messages"],"tools":[{"name":"echo","input_schema":{"type":"object"}}]}}),
        ] {
            assert!(repair_refused_request_with_context(
                "claude:messages",
                &chat,
                400,
                refusal,
                false,
                Some(&context)
            )
            .is_none());
        }
        for (original, emitted) in [
            (
                json!({"input":responses["input"],"previous_response_id":"prior"}),
                responses.clone(),
            ),
            (
                json!({"input":[{"type":"function_call","call_id":"c","name":"tool","arguments":"{}"}]}),
                responses.clone(),
            ),
        ] {
            let context = json!({"client_api_format":"openai:responses","provider_api_format":"openai:responses","original_request_body":original});
            assert!(repair_refused_request_with_context(
                "openai:responses",
                &emitted,
                400,
                refusal,
                false,
                Some(&context)
            )
            .is_none());
        }
    }

    #[test]
    fn explicit_reasoning_back_refusal_reuses_tool_turn_reasoning() {
        let body = json!({"model":"relay-model", "messages":[
            {"role":"user","content":"check"},
            {"role":"assistant","reasoning":"existing reasoning", "content":null,
             "tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"result"}
        ]});
        let refusal = r#"{"error":{"message":"The `reasoning_content` in the thinking mode must be passed back to the API."}}"#;
        let repaired = repair_refused_request("openai:chat", &body, 400, refusal, false)
            .expect("an explicit reasoning replay refusal should repair the affected tool history");
        assert_eq!(
            repaired.body["messages"][1]["reasoning_content"],
            "existing reasoning"
        );
        assert!(repaired.body["messages"][1].get("reasoning").is_none());
        assert_eq!(
            repaired.body["messages"][1]["tool_calls"],
            body["messages"][1]["tool_calls"]
        );
        assert_eq!(repaired.body["messages"][2], body["messages"][2]);
    }

    #[test]
    fn bound_thinking_refusal_removes_only_the_named_block_and_dependent_thinking() {
        let body = json!({"messages":[
            {"role":"user","content":"check"},
            {"role":"assistant","content":[
                {"type":"thinking","thinking":"earlier","signature":"valid-earlier"},
                {"type":"text","text":"keep text"},
                {"type":"thinking","thinking":"rejected","signature":"wrong-account"},
                {"type":"tool_use","id":"call_1","name":"lookup","input":{}}
            ]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":"result"}]},
            {"role":"assistant","content":[
                {"type":"redacted_thinking","data":"dependent-opaque"},
                {"type":"text","text":"keep answer"}
            ]}
        ]});
        let refusal = "messages.1.content.2: Invalid signature in thinking block. The block is bound to a different conversation.";
        let repaired = repair_refused_request("claude:messages", &body, 400, refusal, false)
            .expect(
                "a refusal naming an existing thinking block can remove its dependent thinking",
            );
        assert_eq!(
            repaired.body["messages"][1]["content"],
            json!([
                body["messages"][1]["content"][0],
                body["messages"][1]["content"][1],
                body["messages"][1]["content"][3]
            ])
        );
        assert_eq!(repaired.body["messages"][2], body["messages"][2]);
        assert_eq!(
            repaired.body["messages"][3]["content"],
            json!([{"type":"text","text":"keep answer"}])
        );
    }

    #[test]
    fn thinking_repairs_require_exact_evidence_and_preserve_signed_or_opaque_history() {
        let body = json!({"messages":[
            {"role":"assistant","content":[
                {"type":"thinking","thinking":"signed","signature":"keep-signature"},
                {"type":"tool_use","id":"c1","name":"lookup","input":{}}
            ]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"ok"}]},
            {"role":"assistant","content":[
                {"type":"redacted_thinking","data":"keep-opaque"},
                {"type":"tool_use","id":"c2","name":"lookup","input":{}}
            ]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c2","content":"ok"}]},
            {"role":"assistant","content":[{"type":"text","text":"answer"}]}
        ]});
        let back = "The `content[].thinking` in the thinking mode must be passed back to the API.";
        let repaired = repair_refused_request("claude:messages", &body, 400, back, false).unwrap();
        assert_eq!(repaired.body["messages"][0], body["messages"][0]);
        assert_eq!(repaired.body["messages"][2], body["messages"][2]);
        assert_eq!(
            repaired.body["messages"][4]["content"][0],
            json!({"type":"thinking","thinking":" ","signature":""})
        );
        assert_eq!(
            repaired.body["messages"][4]["content"][1],
            body["messages"][4]["content"][0]
        );
        assert!(repair_refused_request("claude:messages", &body, 400, back, true).is_none());
        assert!(repair_refused_request("openai:chat", &body, 400, back, false).is_none());

        let exact = "messages.0.content.0: Invalid signature in thinking block";
        assert!(repair_refused_request("claude:messages", &body, 400, exact, true).is_none());
        for error in [
            "Invalid signature in thinking block",
            "messages.0.content.1: Invalid signature in thinking block",
            "messages.99.content.0: Invalid signature in thinking block",
            "messages.0.content.0 and messages.2.content.0: Invalid signature in thinking block",
            "messages.0.content.0: Expected thinking or redacted_thinking but found tool_use",
            "thinking budget is invalid",
        ] {
            assert!(
                repair_refused_request("claude:messages", &body, 400, error, false).is_none(),
                "{error}"
            );
        }
        for status in [200, 401, 403, 413, 429, 500] {
            assert!(
                repair_refused_request("claude:messages", &body, status, exact, false).is_none()
            );
            assert!(
                repair_refused_request("claude:messages", &body, status, back, false).is_none()
            );
        }
        let echoed =
            json!({"error":{"message":"invalid request","input":{"message":exact}}}).to_string();
        assert!(repair_refused_request("claude:messages", &body, 400, &echoed, false).is_none());
    }

    #[test]
    fn schema_repairs_require_specific_refusals_and_respect_strict_mode() {
        let body = json!({"messages":[], "tools":[{"type":"function","function":{"name":"f","parameters":{"oneOf":[
            {"type":"object","properties":{"oneOf":{"type":"string"}}},
            {"type":"object","properties":{"x":{"type":"integer"}}}
        ]}}}]});
        let error = "tool parameter root must be an object type";
        let repaired = repair_refused_request("openai:chat", &body, 400, error, false).unwrap();
        assert_eq!(repaired.rule, RequestRepair::FoldToolSchemaRoots);
        assert_eq!(
            repaired.body.pointer("/tools/0/function/parameters/type"),
            Some(&json!("object"))
        );
        assert_eq!(
            repaired
                .body
                .pointer("/tools/0/function/parameters/properties/oneOf/type"),
            Some(&json!("string"))
        );
        assert!(repair_refused_request("openai:chat", &body, 400, error, true).is_none());
        let repaired = repair_refused_request(
            "openai:chat",
            &body,
            400,
            "unsupported schema keyword: oneOf with overlapping or non-provably-disjoint branches",
            false,
        )
        .unwrap();
        assert_eq!(repaired.rule, RequestRepair::ToolOneOfAsAnyOf);
        assert!(repaired
            .body
            .pointer("/tools/0/function/parameters/anyOf")
            .is_some());
        assert_eq!(
            repaired
                .body
                .pointer("/tools/0/function/parameters/anyOf/0/properties/oneOf/type"),
            Some(&json!("string"))
        );
        assert!(repair_refused_request(
            "openai:chat",
            &body,
            400,
            "Invalid property value oneOf",
            false
        )
        .is_none());
    }

    #[test]
    fn required_thinking_never_raises_an_explicit_output_cap() {
        let error = "thinking.type must be \"enabled\"";
        let body = json!({"messages":[],"max_tokens":4096,"thinking":{"type":"disabled"},"temperature":0.5});
        let repaired = repair_refused_request("claude:messages", &body, 400, error, false).unwrap();
        assert_eq!(repaired.body["max_tokens"], 4096);
        assert_eq!(repaired.body["thinking"]["budget_tokens"], 1024);
        assert!(repaired.body.get("temperature").is_none());
        assert!(repair_refused_request("claude:messages", &body, 400, error, true).is_none());
        assert!(repair_refused_request(
            "claude:messages",
            &json!({"max_tokens":1}),
            400,
            error,
            false
        )
        .is_none());
        assert!(
            repair_refused_request("claude:messages", &repaired.body, 400, error, false).is_none()
        );
        assert!(repair_refused_request(
            "claude:messages",
            &body,
            400,
            "thinking budget is invalid",
            false
        )
        .is_none());
    }

    #[test]
    fn adaptive_thinking_refusal_switches_enabled_to_adaptive_and_omits_disabled() {
        let sse_error = r#"{"type":"error","error":{"type":"<nil>","message":"claude-fable-5-2 requires adaptive thinking; omit thinking or use =adaptive and (request id: 202612111020378819418288268d9d639Q7igqz)"}}"#;
        let enabled_body = json!({
            "model": "claude-fable-5-2",
            "messages": [],
            "max_tokens": 4096,
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "temperature": 0.5
        });
        let repaired = repair_refused_stream_request_with_context(
            "claude:messages",
            &enabled_body,
            502,
            sse_error,
            false,
            None,
        )
        .expect("untyped SSE refusal should repair to adaptive thinking");
        assert_eq!(repaired.rule, RequestRepair::UseAdaptiveThinking);
        assert_eq!(repaired.body["thinking"], json!({"type": "adaptive"}));
        assert_eq!(repaired.body["output_config"]["effort"], "low");
        assert!(repaired.body.get("temperature").is_none());
        assert!(
            repair_refused_request("claude:messages", &enabled_body, 400, sse_error, true)
                .is_none()
        );
        assert!(apply_request_repair(
            "claude:messages",
            &repaired.body,
            RequestRepair::UseAdaptiveThinking
        )
        .is_none());

        // Masked relay wording (`***.type=adaptive`) and Anthropic's wording both match.
        let masked_error = "claude-opus-5-5 requires adaptive thinking; omit thinking or use ***.type=adaptive and output_config.effort";
        let medium_body = json!({
            "model": "opus-latest",
            "messages": [],
            "max_tokens": 32000,
            "thinking": {"type": "enabled", "budget_tokens": 10000}
        });
        let medium_repaired =
            repair_refused_request("claude:messages", &medium_body, 400, masked_error, false)
                .expect("masked adaptive refusal should repair");
        assert_eq!(medium_repaired.rule, RequestRepair::UseAdaptiveThinking);
        assert_eq!(
            medium_repaired.body["thinking"],
            json!({"type": "adaptive"})
        );
        assert_eq!(medium_repaired.body["output_config"]["effort"], "medium");

        // MiniMax's "disabled is not allowed" refusal must not trigger adaptive rewrite.
        let minimax_error = r#"invalid params, model "MiniMax-M3.1-Flash-Preview" requires adaptive thinking; thinking.type="disabled" (including reasoning.effort=none) is not allowed (2013)"#;
        assert!(repair_refused_request(
            "claude:messages",
            &enabled_body,
            400,
            minimax_error,
            false
        )
        .is_none());

        // EnableThinking followed by UseAdaptiveThinking composes cleanly for relays that
        // first demand enabled thinking and then reject manual budgets.
        let title_body = json!({"model": "opus-latest", "messages": [], "max_tokens": 4096});
        let step1 = apply_request_repair(
            "claude:messages",
            &title_body,
            RequestRepair::EnableThinking,
        )
        .expect("step 1 should enable thinking");
        let step2 = apply_request_repair(
            "claude:messages",
            &step1,
            RequestRepair::UseAdaptiveThinking,
        )
        .expect("step 2 should convert enabled thinking to adaptive");
        assert_eq!(step2["thinking"], json!({"type": "adaptive"}));
        assert_eq!(step2["output_config"]["effort"], "low");

        let disabled_body = json!({
            "model": "claude-fable-5-2",
            "messages": [],
            "max_tokens": 4096,
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "high"},
            "temperature": 0.5
        });
        let omitted =
            repair_refused_request("claude:messages", &disabled_body, 400, sse_error, false)
                .expect("disabled thinking should be omitted for adaptive-only model");
        assert_eq!(omitted.rule, RequestRepair::UseAdaptiveThinking);
        assert!(omitted.body.get("thinking").is_none());
        assert!(omitted.body.get("output_config").is_none());
        assert_eq!(omitted.body["temperature"], 0.5);
        assert!(apply_request_repair(
            "claude:messages",
            &omitted.body,
            RequestRepair::UseAdaptiveThinking
        )
        .is_none());
    }

    #[test]
    fn explicit_image_limits_fit_only_history_and_are_reusable() {
        let image = json!({"type":"image_url","image_url":{"url":format!("data:image/png;base64,{}", "x".repeat(5000))}});
        let body = json!({"messages":[{"role":"user","content":[image.clone()]},{"role":"assistant","content":"keep"},{"role":"user","content":[image]}]});
        for error in [
            "too many images: maximum allowed for model gemini-test is 1, got 2",
            "100milionseek: At most 1 images per request (MAX_IMAGES)",
            "Coarena: A request may carry at most 1 images.",
        ] {
            let repaired = repair_refused_request("openai:chat", &body, 400, error, false).unwrap();
            assert_eq!(
                repaired.rule,
                RequestRepair::TrimHistoryImages { max_images: 1 }
            );
            assert_eq!(repaired.body["messages"][2], body["messages"][2]);
            assert_eq!(
                apply_request_repair("openai:chat", &body, repaired.rule),
                Some(repaired.body)
            );
        }
        let error = "Request body is too large: exceeds the 8 KB limit for one request";
        let repaired = repair_refused_request("openai:chat", &body, 413, error, false).unwrap();
        assert_eq!(repaired.body["messages"][2], body["messages"][2]);
        assert!(repaired.body.to_string().len() <= 6144);
        for (status, error) in [
            (413, "too large"),
            (400, "context window token limit exceeded 8 KB"),
            (401, error),
            (429, error),
        ] {
            assert!(repair_refused_request("openai:chat", &body, status, error, false).is_none());
        }
        assert!(repair_refused_request("openai:chat", &body, 413, error, true).is_none());
    }

    #[test]
    fn token_repair_preserves_cap_and_requires_named_alternative() {
        let body = json!({"max_tokens":123,"messages":[]});
        let error = r#"{"error":{"message":"Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."}}"#;
        let repaired = repair_refused_request("openai:chat", &body, 400, error, true).unwrap();
        assert_eq!(
            repaired.body,
            json!({"max_completion_tokens":123,"messages":[]})
        );
        assert!(
            apply_request_repair("openai:chat", &repaired.body, repaired.rule.clone()).is_none()
        );
        assert_eq!(
            RequestRepair::UseMaxTokens.budget_key(),
            repaired.rule.budget_key()
        );
        for status in [200, 401, 403, 429, 500] {
            assert!(repair_refused_request("openai:chat", &body, status, error, false).is_none());
        }
        assert!(repair_refused_request(
            "openai:chat",
            &body,
            400,
            "max_tokens is out of range",
            false
        )
        .is_none());
        assert!(apply_request_repair(
            "openai:chat",
            &json!({"max_tokens":1,"max_completion_tokens":2}),
            repaired.rule
        )
        .is_none());
    }

    #[test]
    fn strict_repair_is_limited_to_function_tools_and_exact_refusal() {
        let body = json!({"tools":[
            {"type":"namespace","name":"n","tools":[{"type":"function","name":"f","strict":false,"parameters":{"properties":{"strict":{"const":true}}}}]},
            {"type":"custom","name":"c","strict":true}
        ]});
        let error = r#"{"detail":[{"loc":["body","tools",0,"strict"],"type":"extra_forbidden","msg":"Extra inputs are not permitted"}]}"#;
        let repaired =
            repair_refused_request("openai:responses", &body, 422, error, false).unwrap();
        assert!(repaired.body.pointer("/tools/0/tools/0/strict").is_none());
        assert_eq!(
            repaired
                .body
                .pointer("/tools/0/tools/0/parameters/properties/strict/const"),
            Some(&json!(true))
        );
        assert_eq!(repaired.body.pointer("/tools/1/strict"), Some(&json!(true)));
        assert!(repair_refused_request("openai:responses", &body, 422, error, true).is_none());
        for error in [
            "tools[0].strict must be boolean",
            "Unsupported field: metadata.strict",
            "Invalid schema for tools[0]: strict requires additionalProperties=false",
        ] {
            assert!(repair_refused_request("openai:responses", &body, 400, error, false).is_none());
        }
    }

    #[test]
    fn gemini_json_value_refusal_keeps_any_value_and_does_not_duplicate_instruction() {
        let body = json!({"contents":[{"role":"user","parts":[{"text":"Return [1,2]"}]}],
            "systemInstruction":{"parts":[{"text":"Keep this instruction"}]},
            "generationConfig":{"responseMimeType":"application/json"}});
        let repaired = repair_refused_request(
            "gemini:generate_content",
            &body,
            400,
            "responseMimeType is not supported",
            false,
        )
        .unwrap();
        assert_eq!(repaired.rule, RequestRepair::FormatAsInstruction);
        let serialized = format!("{}", repaired.body);
        assert_eq!(serialized.matches("Return only a JSON value").count(), 1);
        assert!(!serialized.contains("that is an object"), "{serialized}");
        assert_eq!(
            repaired.body["systemInstruction"]["parts"][0],
            body["systemInstruction"]["parts"][0]
        );
        assert!(repaired.body["generationConfig"]
            .get("responseMimeType")
            .is_none());
        assert!(repair_refused_request(
            "gemini:generate_content",
            &body,
            400,
            "responseMimeType is not supported",
            true
        )
        .is_none());
    }

    #[test]
    fn structured_output_falls_back_in_two_steps_without_duplicating_schema() {
        let body = json!({"input":"hello","instructions":"keep this","text":{"verbosity":"low","format":{"type":"json_schema","name":"result","strict":true,"schema":{"type":"object","properties":{"x":{"type":"string"}}}}}});
        let first = repair_refused_request(
            "openai:responses",
            &body,
            400,
            "text.format json_schema not supported",
            false,
        )
        .unwrap();
        assert_eq!(first.rule, RequestRepair::SchemaAsJsonObject);
        assert_eq!(first.body["text"]["format"]["type"], "json_object");
        assert_eq!(first.body["text"]["verbosity"], "low");
        let second = repair_refused_request(
            "openai:responses",
            &first.body,
            400,
            "Unsupported text.format",
            false,
        )
        .unwrap();
        assert_eq!(second.rule, RequestRepair::FormatAsInstruction);
        assert!(second.body.pointer("/text/format").is_none());
        assert_eq!(second.body["instructions"], first.body["instructions"]);
        assert!(second.body["instructions"]
            .as_str()
            .unwrap()
            .contains(r#""x":{"type":"string"}"#));
        assert!(repair_refused_request(
            "openai:responses",
            &second.body,
            400,
            "Unsupported text.format",
            false
        )
        .is_none());
        assert!(repair_refused_request(
            "openai:responses",
            &body,
            400,
            "text.format json_schema not supported",
            true
        )
        .is_none());
        assert!(repair_refused_request(
            "openai:responses",
            &body,
            400,
            "Invalid json_schema: missing required property",
            false
        )
        .is_none());
    }

    #[test]
    fn claude_fallback_keeps_effort_and_existing_system_blocks() {
        let body = json!({"system":[{"type":"text","text":"keep","cache_control":{"type":"ephemeral"}}],"output_config":{"effort":"high","format":{"type":"json_schema","schema":{"type":"object"}}}});
        let repaired = repair_refused_request(
            "claude:messages",
            &body,
            400,
            "output_config.format is not supported",
            false,
        )
        .unwrap();
        assert_eq!(repaired.rule, RequestRepair::FormatAsInstruction);
        assert_eq!(repaired.body["output_config"], json!({"effort":"high"}));
        assert_eq!(repaired.body["system"][0], body["system"][0]);
        assert_eq!(repaired.body["system"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn a_previous_instruction_does_not_hide_a_different_schema() {
        let body = json!({
            "messages":[{"role":"system","content":"Return only a JSON value matching an older schema"}],
            "response_format":{"type":"json_schema","json_schema":{"schema":{"const":"new-result"}}}
        });
        let repaired = repair_refused_request(
            "openai:chat",
            &body,
            400,
            "json_schema is not supported",
            false,
        )
        .unwrap();
        assert!(repaired.body["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("new-result"));
        assert_eq!(repaired.body["messages"][1], body["messages"][0]);
    }

    #[test]
    fn stream_only_repair_is_explicit_and_idempotent() {
        let body = json!({"stream":false,"input":"hi"});
        let repaired = repair_refused_request(
            "openai:responses",
            &body,
            400,
            "Stream must be set to true",
            true,
        )
        .unwrap();
        assert_eq!(repaired.body["stream"], true);
        assert!(repair_refused_request(
            "openai:responses",
            &repaired.body,
            400,
            "Stream must be set to true",
            false
        )
        .is_none());
        assert!(
            repair_refused_request("openai:responses", &body, 400, "stream is invalid", false)
                .is_none()
        );
    }

    #[test]
    fn echoed_request_is_not_refusal_evidence() {
        let error = json!({"error":{"message":"Invalid request","input":{"response_format":"unsupported json_schema"}}}).to_string();
        let body = json!({"messages":[],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}});
        assert!(repair_refused_request("openai:chat", &body, 400, &error, false).is_none());
    }
}

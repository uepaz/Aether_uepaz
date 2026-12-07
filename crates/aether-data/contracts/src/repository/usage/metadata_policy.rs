use std::net::IpAddr;

use aether_ai_formats::api::{
    sanitize_request_path, sanitize_request_path_and_query, sanitize_request_query_string,
};
use serde_json::{Map, Value};

use crate::repository::candidates::sanitize_request_candidate_skip_reason;

use super::{
    billing_multiplier_snapshot, normalize_provider_response_model,
    BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY, CHAT_PII_REDACTION_METADATA_KEY,
    LIVE_SESSION_METADATA_KEY, PLAN_USAGE_RESERVATION_DEFERRED_METADATA_KEY,
    PROVIDER_ACTUAL_SERVICE_TIER_METADATA_KEY, PROVIDER_CACHE_TTL_MINUTES_METADATA_KEY,
    PROVIDER_REASONING_EFFORT_METADATA_KEY, PROVIDER_RESPONSE_MODEL_METADATA_KEY,
    PROVIDER_SERVICE_TIER_METADATA_KEY, REALTIME_SESSION_METADATA_KEY,
    REQUESTED_REASONING_EFFORT_METADATA_KEY, ROUTING_CANDIDATE_SKIP_REASON_METADATA_KEY,
    ROUTING_FAILURE_DIAGNOSTIC_METADATA_KEY, ROUTING_GROUP_BILLING_MULTIPLIER_METADATA_KEY,
    ROUTING_GROUP_ID_METADATA_KEY, ROUTING_GROUP_NAME_METADATA_KEY, USAGE_AVAILABLE_METADATA_KEY,
    USAGE_PRICING_AVAILABLE_METADATA_KEY, WEBSOCKET_MODE_METADATA_KEY,
    WEBSOCKET_TRANSPORT_METADATA_KEY,
};

const UPSTREAM_IS_STREAM_KEY: &str = "upstream_is_stream";
const PLAN_USAGE_RESERVATION_TOKEN_KEY: &str = "plan_usage_reservation_token";
const BODY_SIZE_BASIS: &str = "serialized gateway request bodies after normalization";

fn project_protocol_adaptation(value: &Value) -> Option<Value> {
    use aether_ai_formats::provider_compat::request_repair::RequestRepair;
    if value.get("schema_version").and_then(Value::as_u64) != Some(1) {
        return None;
    }
    let actions = value
        .get("repairs")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let mut projected = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for action in actions
        .iter()
        .take(aether_ai_formats::provider_compat::request_repair::MAX_REQUEST_REPAIR_ACTIONS)
    {
        let action = match action.as_object() {
            Some(action) => action,
            None => continue,
        };
        let rule: RequestRepair = match action
            .get("rule")
            .cloned()
            .and_then(|rule| serde_json::from_value(rule).ok())
        {
            Some(rule) => rule,
            None => continue,
        };
        if !rule.is_valid() {
            continue;
        }
        let source = match action.get("source").and_then(Value::as_str) {
            Some(source @ ("refusal" | "learned")) => source,
            _ => continue,
        };
        let mut item = Map::new();
        item.insert("rule".into(), serde_json::to_value(&rule).ok()?);
        item.insert("budget_key".into(), Value::String(rule.budget_key().into()));
        item.insert("lossy".into(), Value::Bool(rule.is_lossy()));
        item.insert("source".into(), Value::String(source.into()));
        insert_uuid(action, &mut item, "parent_attempt_id");
        insert_uuid(action, &mut item, "wire_attempt_id");
        if let Some(status @ (400 | 413 | 422 | 500 | 502)) =
            action.get("status_code").and_then(Value::as_u64)
        {
            item.insert("status_code".into(), Value::from(status));
        }
        let identity = (
            item.get("wire_attempt_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            rule,
        );
        if seen.insert(identity) {
            projected.push(Value::Object(item));
        }
    }
    let mut output = Map::new();
    if !projected.is_empty() {
        output.insert("repairs".into(), Value::Array(projected));
    }
    if let Some(request) = value
        .get("request")
        .and_then(project_request_conversion_report)
    {
        output.insert("request".into(), request);
    }
    if let Some(response) = value
        .get("response")
        .and_then(project_response_conversion_report)
    {
        output.insert("response".into(), response);
    }
    if output.is_empty() {
        return None;
    }
    output.insert("schema_version".into(), Value::from(1));
    Some(Value::Object(output))
}

fn project_request_conversion_report(value: &Value) -> Option<Value> {
    use aether_ai_formats::{FormatId, RequestConversionRule};
    fn format(value: &Value, key: &str) -> Option<&'static str> {
        FormatId::parse(value.get(key)?.as_str()?)
            .filter(|format| {
                matches!(
                    format,
                    FormatId::OpenAiChat
                        | FormatId::OpenAiResponses
                        | FormatId::OpenAiResponsesCompact
                        | FormatId::ClaudeMessages
                        | FormatId::GeminiGenerateContent
                )
            })
            .map(FormatId::as_str)
    }
    let source = format(value, "source_format")?;
    let target = format(value, "target_format")?;
    let mut seen = std::collections::HashSet::new();
    let actions = value
        .get("actions")?
        .as_array()?
        .iter()
        .take(aether_ai_formats::formats::request_report::MAX_REQUEST_CONVERSION_ACTIONS)
        .filter_map(|action| {
            let rule: RequestConversionRule =
                serde_json::from_value(action.get("rule")?.clone()).ok()?;
            let count = action
                .get("count")?
                .as_u64()
                .filter(|count| (1..=65_535).contains(count))?;
            if !seen.insert(rule) {
                return None;
            }
            let lossy = rule != RequestConversionRule::ToolSchemaRequiredFilled;
            Some(serde_json::json!({"rule":rule,"count":count,"lossy":lossy}))
        })
        .collect::<Vec<_>>();
    (!actions.is_empty()).then(
        || serde_json::json!({"source_format":source,"target_format":target,"actions":actions}),
    )
}

fn project_response_conversion_report(value: &Value) -> Option<Value> {
    if value.get("schema_version").and_then(Value::as_u64) != Some(1) {
        return None;
    }
    let mut counts = std::collections::BTreeMap::<&str, u64>::new();
    for action in value.get("actions")?.as_array()?.iter().take(16) {
        let Some(
            rule @ ("glm_flash_tool_args_cr"
            | "refusal_as_text"
            | "json_fence_removed"
            | "gemini_free_object_restored"
            | "chat_stream_shape"
            | "thinking_signature_shape"),
        ) = action.get("rule").and_then(Value::as_str)
        else {
            continue;
        };
        let Some(count) = action
            .get("count")
            .and_then(Value::as_u64)
            .filter(|count| (1..=65_535).contains(count))
        else {
            continue;
        };
        counts
            .entry(rule)
            .and_modify(|current| *current = (*current).max(count))
            .or_insert(count);
    }
    (!counts.is_empty()).then(|| {
        serde_json::json!({"schema_version":1, "actions":counts.into_iter().map(|(rule,count)| {
        serde_json::json!({"rule":rule,"count":count,"lossy":matches!(rule, "glm_flash_tool_args_cr" | "refusal_as_text")})
    }).collect::<Vec<_>>()})
    })
}

pub const CANCELLED_REQUEST_FEE_METADATA_KEY: &str = "cancelled_request_fee";

pub fn cancelled_request_fee_is_billable(metadata: Option<&Value>) -> bool {
    metadata
        .and_then(|metadata| metadata.get(CANCELLED_REQUEST_FEE_METADATA_KEY))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Projects request metadata onto the persistence contract. Unknown fields and malformed values
/// are discarded instead of being recursively copied into an audit row.
pub fn sanitize_usage_request_metadata(value: Option<Value>) -> Option<Value> {
    let Value::Object(object) = value? else {
        return None;
    };
    sanitize_usage_request_metadata_object(&object)
}

pub fn sanitize_usage_request_metadata_ref(value: Option<&Value>) -> Option<Value> {
    sanitize_usage_request_metadata_object(value?.as_object()?)
}

/// Keep the request's first captured billing snapshot and reservation owner across retries.
pub fn preserve_usage_routing_group_snapshot(
    incoming: Option<Value>,
    previous: Option<&Value>,
) -> Option<Value> {
    let Some(previous) = previous.and_then(Value::as_object) else {
        return incoming;
    };
    let mut snapshot = Map::from_iter(
        [
            BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY,
            ROUTING_GROUP_BILLING_MULTIPLIER_METADATA_KEY,
            ROUTING_GROUP_ID_METADATA_KEY,
            ROUTING_GROUP_NAME_METADATA_KEY,
            PLAN_USAGE_RESERVATION_TOKEN_KEY,
        ]
        .into_iter()
        .filter_map(|key| {
            previous
                .get(key)
                .map(|value| (key.to_string(), value.clone()))
        }),
    );
    if !snapshot.contains_key(BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY)
        && snapshot.contains_key(ROUTING_GROUP_BILLING_MULTIPLIER_METADATA_KEY)
    {
        let captured = billing_multiplier_snapshot(Some(&Value::Object(snapshot.clone())))
            .ok()
            .flatten()
            .and_then(|snapshot| serde_json::to_value(snapshot).ok())
            .unwrap_or(Value::Null);
        snapshot.insert(
            BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY.to_string(),
            captured,
        );
    }
    let snapshot = sanitize_usage_request_metadata_object(&snapshot)
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    if snapshot.is_empty()
        && previous
            .get("plan_wallet_fallback")
            .and_then(Value::as_bool)
            != Some(true)
    {
        return incoming;
    }
    let mut metadata = incoming
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    metadata.extend(snapshot);
    if previous
        .get("plan_wallet_fallback")
        .and_then(Value::as_bool)
        == Some(true)
    {
        metadata.insert("plan_wallet_fallback".to_string(), Value::Bool(true));
    }
    if metadata
        .get("plan_wallet_fallback")
        .and_then(Value::as_bool)
        == Some(true)
    {
        metadata.remove(PLAN_USAGE_RESERVATION_TOKEN_KEY);
        metadata.remove(PLAN_USAGE_RESERVATION_DEFERRED_METADATA_KEY);
    }
    Some(Value::Object(metadata))
}

pub fn sanitize_usage_request_metadata_object(source: &Map<String, Value>) -> Option<Value> {
    let mut target = Map::new();
    if let Some(adaptation) = source
        .get("protocol_adaptation")
        .and_then(project_protocol_adaptation)
    {
        target.insert("protocol_adaptation".into(), adaptation);
    }
    if let Some(usage) = source
        .get(super::REPORTED_USAGE_METADATA_KEY)
        .and_then(|value| serde_json::from_value::<super::ReportedUsage>(value.clone()).ok())
        .filter(super::ReportedUsage::is_valid)
    {
        target.insert(
            super::REPORTED_USAGE_METADATA_KEY.into(),
            serde_json::to_value(usage).expect("reported usage serializes"),
        );
    }
    if let Some(snapshot) = source.get(BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY) {
        let metadata = serde_json::json!({BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY: snapshot});
        let snapshot = match billing_multiplier_snapshot(Some(&metadata)) {
            Ok(Some(snapshot)) => serde_json::to_value(snapshot)
                .expect("validated billing multiplier snapshot must serialize"),
            // Preserve an invalid marker so malformed financial input cannot silently
            // fall back to legacy billing after metadata projection.
            _ => Value::Null,
        };
        target.insert(
            BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY.to_string(),
            snapshot,
        );
    }
    if let Some(source) = source
        .get("analytics_measurement")
        .and_then(|value| value.get("source"))
        .and_then(Value::as_str)
        .filter(|source| matches!(*source, "reported" | "estimated" | "mixed" | "unknown"))
    {
        target.insert(
            "analytics_measurement".into(),
            serde_json::json!({"source":source}),
        );
    }
    for (key, fields) in [
        (
            "analytics_attribution",
            &["record_kind", "parent_request_id"][..],
        ),
        ("analytics_failure", &["origin", "stage", "reason"][..]),
    ] {
        if let Some(object) = source.get(key).and_then(Value::as_object) {
            let mut projected = Map::new();
            for field in fields {
                insert_token(object, &mut projected, field, 128);
            }
            if key == "analytics_attribution" {
                if let Some(value) = object.get("is_standalone").and_then(Value::as_bool) {
                    projected.insert("is_standalone".into(), Value::Bool(value));
                }
            }
            insert_bounded_u64(object, &mut projected, "schema_version", 1);
            if !projected.is_empty() {
                target.insert(key.into(), Value::Object(projected));
            }
        }
    }

    insert_token(source, &mut target, "trace_id", 128);
    insert_token(source, &mut target, ROUTING_GROUP_ID_METADATA_KEY, 128);
    insert_bounded_text(source, &mut target, ROUTING_GROUP_NAME_METADATA_KEY, 256);
    insert_ip_address(source, &mut target, "client_ip");
    project_usage_client_family(source, &mut target);
    for key in [
        "client_requested_stream",
        UPSTREAM_IS_STREAM_KEY,
        "api_key_is_standalone",
        "plan_wallet_fallback",
        WEBSOCKET_MODE_METADATA_KEY,
        PLAN_USAGE_RESERVATION_DEFERRED_METADATA_KEY,
        "transport_error",
        "is_free_tier",
        CANCELLED_REQUEST_FEE_METADATA_KEY,
        USAGE_AVAILABLE_METADATA_KEY,
        CHAT_PII_REDACTION_METADATA_KEY,
        USAGE_PRICING_AVAILABLE_METADATA_KEY,
    ] {
        insert_bool(source, &mut target, key);
    }
    insert_known_string(
        source,
        &mut target,
        WEBSOCKET_TRANSPORT_METADATA_KEY,
        sanitize_websocket_transport,
    );
    if let Some(session) = source
        .get(LIVE_SESSION_METADATA_KEY)
        .and_then(project_live_session)
    {
        target.insert(LIVE_SESSION_METADATA_KEY.to_string(), session);
    }
    if let Some(session) = source
        .get(REALTIME_SESSION_METADATA_KEY)
        .and_then(project_realtime_session)
    {
        target.insert(REALTIME_SESSION_METADATA_KEY.to_string(), session);
    }
    insert_uuid(source, &mut target, PLAN_USAGE_RESERVATION_TOKEN_KEY);
    insert_request_paths(source, &mut target);
    for key in [
        REQUESTED_REASONING_EFFORT_METADATA_KEY,
        PROVIDER_REASONING_EFFORT_METADATA_KEY,
    ] {
        insert_known_string(source, &mut target, key, sanitize_reasoning_effort);
    }
    for key in [
        PROVIDER_SERVICE_TIER_METADATA_KEY,
        PROVIDER_ACTUAL_SERVICE_TIER_METADATA_KEY,
    ] {
        insert_known_string(source, &mut target, key, sanitize_service_tier);
    }
    insert_known_string(
        source,
        &mut target,
        PROVIDER_RESPONSE_MODEL_METADATA_KEY,
        normalize_provider_response_model,
    );
    insert_bounded_u64(
        source,
        &mut target,
        PROVIDER_CACHE_TTL_MINUTES_METADATA_KEY,
        10_080,
    );
    for key in [
        "provider_request_body_base64_bytes",
        "provider_response_body_base64_bytes",
        "client_response_body_base64_bytes",
        "end_to_end_time_ms",
        "end_to_end_first_byte_time_ms",
    ] {
        insert_u64(source, &mut target, key);
    }

    if let Some(timing) = source.get("stream_timing").and_then(project_stream_timing) {
        target.insert("stream_timing".into(), timing);
    }
    insert_bounded_u64(source, &mut target, "client_response_status_code", 599);
    if let Some(body_size) = source.get("body_size").and_then(project_body_size) {
        target.insert("body_size".to_string(), body_size);
    }
    insert_transport_error_type(source, &mut target);

    for key in ["model_id", "global_model_id", "global_model_name"] {
        insert_model_token(source, &mut target, key);
    }
    if let Some(dimensions) = source.get("dimensions").and_then(project_dimensions) {
        target.insert("dimensions".to_string(), dimensions);
    }
    if let Some(dimensions) = source
        .get("billing_dimensions")
        .and_then(project_dimensions)
    {
        target.insert("billing_dimensions".to_string(), dimensions);
    }
    insert_routing_skip_reason(source, &mut target);
    if let Some(diagnostic) = source
        .get(ROUTING_FAILURE_DIAGNOSTIC_METADATA_KEY)
        .and_then(project_routing_failure_diagnostic)
    {
        target.insert(
            ROUTING_FAILURE_DIAGNOSTIC_METADATA_KEY.to_string(),
            diagnostic,
        );
    }

    for key in [
        "rate_multiplier",
        ROUTING_GROUP_BILLING_MULTIPLIER_METADATA_KEY,
        "input_price_per_1m",
        "output_price_per_1m",
        "cache_creation_price_per_1m",
        "cache_read_price_per_1m",
        "price_per_request",
    ] {
        insert_nonnegative_number(source, &mut target, key);
    }
    // An invalid legacy routing factor must remain a financial tombstone. Dropping it
    // would make a subsequent reader silently fall back to the historical provider charge.
    if source
        .get(ROUTING_GROUP_BILLING_MULTIPLIER_METADATA_KEY)
        .is_some_and(|value| {
            !value
                .as_f64()
                .is_some_and(|value| value.is_finite() && value >= 0.0)
        })
    {
        target
            .entry(BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY.to_string())
            .or_insert(Value::Null);
    }

    let billing_snapshot = source
        .get("billing_snapshot")
        .and_then(project_billing_snapshot);
    insert_schema_version_with_fallback(
        source,
        &mut target,
        "billing_snapshot_schema_version",
        billing_snapshot.as_ref(),
    );
    insert_billing_status_with_fallback(
        source,
        &mut target,
        "billing_snapshot_status",
        billing_snapshot.as_ref(),
    );
    if let Some(snapshot) = billing_snapshot {
        target.insert("billing_snapshot".to_string(), snapshot);
    }

    let settlement_snapshot = source
        .get("settlement_snapshot")
        .and_then(project_settlement_snapshot);
    insert_schema_version_with_fallback(
        source,
        &mut target,
        "settlement_snapshot_schema_version",
        settlement_snapshot.as_ref(),
    );
    if let Some(snapshot) = settlement_snapshot {
        target.insert("settlement_snapshot".to_string(), snapshot);
    }

    (!target.is_empty()).then_some(Value::Object(target))
}

fn insert_request_paths(source: &Map<String, Value>, target: &mut Map<String, Value>) {
    let path = source
        .get("request_path")
        .and_then(Value::as_str)
        .and_then(sanitize_request_path);
    let query = source
        .get("request_query_string")
        .and_then(Value::as_str)
        .and_then(sanitize_request_query_string);
    let combined = path
        .as_deref()
        .and_then(|path| sanitize_request_path_and_query(path, query.as_deref()))
        .or_else(|| {
            source
                .get("request_path_and_query")
                .and_then(Value::as_str)
                .and_then(|value| sanitize_request_path_and_query(value, None))
        });

    insert_owned_string(target, "request_path", path);
    insert_owned_string(target, "request_query_string", query);
    insert_owned_string(target, "request_path_and_query", combined);
}

pub const USAGE_CLIENT_FAMILY_SOURCE_METADATA_KEY: &str = "client_family_source";

/// Project the inbound client label independently of scheduler session affinity.
pub fn project_usage_client_family(source: &Map<String, Value>, target: &mut Map<String, Value>) {
    if let Some(headers) = source.get("original_headers").and_then(Value::as_object) {
        let user_agent = source.get("user_agent").and_then(Value::as_str);
        insert_usage_client_family_from_captured_headers(headers, user_agent, target);
        return;
    }

    let top_level_family = source.get("client_family").and_then(Value::as_str);
    if source
        .get(USAGE_CLIENT_FAMILY_SOURCE_METADATA_KEY)
        .and_then(Value::as_str)
        == Some("declared")
    {
        if let Some(family) = top_level_family.and_then(normalize_declared_client_family) {
            insert_declared_client_family(target, family);
            return;
        }
    }

    let value = top_level_family
        .and_then(sanitize_client_family)
        .or_else(|| {
            source
                .get("client_session_affinity")
                .and_then(Value::as_object)
                .and_then(|affinity| affinity.get("client_family"))
                .and_then(Value::as_str)
                .and_then(sanitize_client_family)
        })
        .or_else(|| {
            source
                .get("user_agent")
                .and_then(Value::as_str)
                .and_then(infer_client_family_from_user_agent)
                .map(str::to_owned)
        });
    insert_owned_string(target, "client_family", value);
}

pub fn insert_usage_client_family_from_captured_headers(
    headers: &Map<String, Value>,
    user_agent: Option<&str>,
    target: &mut Map<String, Value>,
) {
    insert_usage_client_family_from_headers(
        target,
        |name| {
            headers
                .get(name)
                .or_else(|| {
                    headers
                        .iter()
                        .find(|(key, _)| key.eq_ignore_ascii_case(name))
                        .map(|(_, value)| value)
                })
                .and_then(Value::as_str)
                .or_else(|| {
                    if name == "user-agent" {
                        user_agent
                    } else {
                        None
                    }
                })
        },
        headers
            .keys()
            .any(|name| name.to_ascii_lowercase().starts_with("x-stainless-")),
    );
}

pub fn insert_usage_client_family_from_headers<'a>(
    target: &mut Map<String, Value>,
    header: impl Fn(&str) -> Option<&'a str>,
    has_stainless_headers: bool,
) {
    if let Some(family) = header("x-aether-client").and_then(normalize_declared_client_family) {
        insert_declared_client_family(target, family);
        return;
    }

    let header = |name| {
        header(name)
            .map(str::trim)
            .filter(|value| !value.is_empty())
    };
    let is_workbuddy = |value: &str| {
        ["workbuddy", "workbuddy-ai", "workbuddy ai"]
            .iter()
            .any(|name| value.eq_ignore_ascii_case(name))
    };
    let application = if ["x-ide-name", "x-ide-type", "x-client-name"]
        .into_iter()
        .any(|name| header(name).is_some_and(is_workbuddy))
    {
        Some("workbuddy")
    } else if header("x-claude-code-session-id").is_some() {
        Some("claude_code")
    } else if header("x-opencode-session-id").is_some() {
        Some("opencode")
    } else if header("x-kilo-directory").is_some() || header("x-kilo-workspace").is_some() {
        Some("kilocode")
    } else if header("x-dashscope-useragent").and_then(infer_client_family_from_user_agent)
        == Some("qwen_code")
    {
        Some("qwen_code")
    } else {
        header("originator").and_then(|value| {
            match value.split('/').next()?.to_ascii_lowercase().as_str() {
                "codex" | "codex-cli" | "codex_cli_rs" | "codex_exec" | "codex_work_desktop" => {
                    Some("codex")
                }
                "codex_vscode" => Some("codex_vscode"),
                "roo-code" | "roocode" => Some("roo_code"),
                _ => None,
            }
        })
    };

    let user_agent_family = header("user-agent").and_then(infer_client_family_from_user_agent);
    let family = match (application, user_agent_family) {
        (Some("codex"), Some("codex_vscode")) => Some("codex_vscode"),
        (application, user_agent_family) => application.or(user_agent_family),
    }
    .or(has_stainless_headers.then_some("sdk"));
    if let Some(family) = family {
        target.insert(
            "client_family".to_string(),
            Value::String(family.to_string()),
        );
    }
}

fn insert_declared_client_family(target: &mut Map<String, Value>, family: String) {
    target.insert("client_family".to_string(), Value::String(family));
    target.insert(
        USAGE_CLIENT_FAMILY_SOURCE_METADATA_KEY.to_string(),
        Value::String("declared".to_string()),
    );
}

fn normalize_declared_client_family(value: &str) -> Option<String> {
    let value = value.trim();
    (value.len() <= 64
        && value
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')))
    .then(|| value.to_ascii_lowercase())
}

// Persisted application ID and the exact product names seen in inbound User-Agent headers.
const CLIENT_APPLICATIONS: &[(&str, &[&str])] = &[
    ("codex_vscode", &["codex_vscode", "codex-vscode"]),
    (
        "codex",
        &[
            "codex",
            "codex-cli",
            "codex_cli_rs",
            "codex-tui",
            "codex_exec",
            "codex_work_desktop",
        ],
    ),
    ("claude_code", &["claude-code", "claude_code", "claude-cli"]),
    ("opencode", &["opencode"]),
    ("aider", &["aider"]),
    ("cherrystudio", &["cherrystudio", "cherry-studio"]),
    ("cline", &["cline"]),
    ("codebuddy", &["codebuddy"]),
    ("continue", &["continue"]),
    ("cursor", &["cursor"]),
    ("deepseek_harness", &["deepseek-harness"]),
    ("droid", &["factory-cli"]),
    ("gemini_cli", &["geminicli", "gemini-cli"]),
    (
        "grok_build",
        &["grok-shell", "grok-pager", "xai-grok-build"],
    ),
    ("hermes_agent", &["hermes-agent"]),
    ("kilocode", &["kilo-code", "kilocode"]),
    ("kimi_code", &["kimicli", "kimi-code-cli"]),
    ("kimi_code_desktop", &["kimi-code-desktop"]),
    ("langchain", &["langchain"]),
    ("llamaindex", &["llamaindex", "llama-index"]),
    ("minimax_code", &["minimaxcode", "minimax-code"]),
    ("mistral_vibe", &["mistral-vibe"]),
    ("oh_my_pi", &["omp", "oh-my-pi"]),
    ("openui", &["openui-agent-manager", "openui"]),
    ("qwen_code", &["qwencode", "qwen-code"]),
    ("reasonix_studio", &["reasonix"]),
    ("roo_code", &["roo-code", "roocode"]),
    ("windsurf", &["windsurf"]),
    ("workbuddy", &["workbuddy", "workbuddy-ai"]),
    ("zed", &["zed"]),
];

const GENERIC_CLIENT_FAMILIES: &[&str] = &[
    "anthropic_js_sdk",
    "anthropic_python_sdk",
    "openai_js_sdk",
    "openai_python_sdk",
    "sdk",
    "generic",
    "unknown",
];

fn sanitize_client_family(value: &str) -> Option<String> {
    let value = value.trim();
    CLIENT_APPLICATIONS
        .iter()
        .map(|(family, _)| *family)
        .chain(GENERIC_CLIENT_FAMILIES.iter().copied())
        .find(|family| family.eq_ignore_ascii_case(value))
        .map(str::to_owned)
}

pub(super) fn infer_client_family_from_user_agent(value: &str) -> Option<&'static str> {
    let normalized = value.trim().to_ascii_lowercase();
    if normalized.starts_with("claude code/") {
        return Some("claude_code");
    }
    if normalized.starts_with("cherry studio/") {
        return Some("cherrystudio");
    }

    let mut comment_depth = 0usize;
    let mut escaped_in_comment = false;
    let products = normalized.split(|character: char| {
        if escaped_in_comment {
            escaped_in_comment = false;
            return true;
        }
        match character {
            '(' => comment_depth += 1,
            ')' => comment_depth = comment_depth.saturating_sub(1),
            '\\' if comment_depth != 0 => escaped_in_comment = true,
            _ => return comment_depth != 0 || character.is_ascii_whitespace(),
        }
        true
    });
    let mut sdk = None;
    for product in products.filter(|product| !product.is_empty()) {
        let (name, version) = product.split_once('/').unwrap_or((product, ""));
        if let Some((family, _)) = CLIENT_APPLICATIONS
            .iter()
            .find(|(_, names)| names.contains(&name))
        {
            return Some(family);
        }

        let language = version.split('/').next().unwrap_or_default();
        sdk = match (name, language) {
            ("openai", "js") => Some("openai_js_sdk"),
            ("openai" | "asyncopenai", "python") => Some("openai_python_sdk"),
            ("anthropic", "js") | ("anthropic-sdk-typescript", _) => Some("anthropic_js_sdk"),
            ("anthropic" | "asyncanthropic", "python") | ("anthropic-sdk-python", _) => {
                Some("anthropic_python_sdk")
            }
            (_, "js" | "python") => sdk.or(Some("sdk")),
            _ => sdk,
        };
    }
    sdk
}

fn sanitize_websocket_transport(value: &str) -> Option<String> {
    known_lowercase(
        value,
        &[
            "codex_live_direct",
            "codex_live_sideband",
            "openai_realtime",
            "openai_responses",
            "responses",
        ],
    )
}

fn sanitize_reasoning_effort(value: &str) -> Option<String> {
    known_lowercase(
        value,
        &["none", "minimal", "low", "medium", "high", "xhigh", "max"],
    )
}

fn sanitize_service_tier(value: &str) -> Option<String> {
    known_lowercase(
        value,
        &[
            "auto",
            "batch",
            "default",
            "expedited",
            "fast",
            "flex",
            "free_tier",
            "priority",
            "standard",
        ],
    )
}

fn known_lowercase(value: &str, allowed: &[&str]) -> Option<String> {
    let value = value.trim();
    if value.len() > 128 {
        return None;
    }
    let normalized = value.to_ascii_lowercase();
    allowed.contains(&normalized.as_str()).then_some(normalized)
}

fn project_live_session(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    insert_schema_version(source, &mut target, "schema_version");
    insert_known_string(
        source,
        &mut target,
        "transport",
        sanitize_live_session_transport,
    );
    insert_known_string(source, &mut target, "mode", sanitize_live_session_mode);
    insert_known_string(source, &mut target, "state", sanitize_session_state);
    insert_known_string(
        source,
        &mut target,
        "termination",
        sanitize_session_termination,
    );
    for key in [
        "elapsed_ms",
        "client_frames",
        "client_bytes",
        "upstream_frames",
        "upstream_bytes",
        "first_upstream_frame_ms",
    ] {
        insert_u64(source, &mut target, key);
    }
    insert_known_string(
        source,
        &mut target,
        "usage_state",
        sanitize_live_usage_state,
    );
    (!target.is_empty()).then_some(Value::Object(target))
}

fn project_realtime_session(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    insert_schema_version(source, &mut target, "schema_version");
    insert_known_string(
        source,
        &mut target,
        "transport",
        sanitize_realtime_session_transport,
    );
    insert_known_string(source, &mut target, "state", sanitize_session_state);
    insert_known_string(
        source,
        &mut target,
        "termination",
        sanitize_session_termination,
    );
    for key in [
        "elapsed_ms",
        "client_frames",
        "client_bytes",
        "upstream_frames",
        "upstream_bytes",
        "first_upstream_frame_ms",
        "usage_response_count",
        "cached_input_tokens",
        "input_audio_tokens",
        "output_audio_tokens",
    ] {
        insert_u64(source, &mut target, key);
    }
    insert_known_string(
        source,
        &mut target,
        "usage_state",
        sanitize_realtime_usage_state,
    );
    insert_known_string(
        source,
        &mut target,
        "pricing_state",
        sanitize_realtime_pricing_state,
    );
    insert_known_string(source, &mut target, "usage_scope", sanitize_usage_scope);
    insert_bool(source, &mut target, "input_transcription_usage_included");
    (!target.is_empty()).then_some(Value::Object(target))
}

fn sanitize_live_session_transport(value: &str) -> Option<String> {
    known_lowercase(value, &["sideband", "webrtc", "websocket"])
}

fn sanitize_realtime_session_transport(value: &str) -> Option<String> {
    known_lowercase(value, &["websocket"])
}

fn sanitize_live_session_mode(value: &str) -> Option<String> {
    known_lowercase(value, &["call_create", "direct", "sideband"])
}

fn sanitize_session_state(value: &str) -> Option<String> {
    known_lowercase(value, &["cancelled", "closed", "failed"])
}

fn sanitize_live_usage_state(value: &str) -> Option<String> {
    known_lowercase(value, &["unavailable"])
}

fn sanitize_realtime_usage_state(value: &str) -> Option<String> {
    known_lowercase(value, &["authoritative", "unavailable"])
}

fn sanitize_realtime_pricing_state(value: &str) -> Option<String> {
    known_lowercase(
        value,
        &[
            "compatible_text_usage",
            "unsupported_audio_breakdown",
            "usage_unavailable",
        ],
    )
}

fn sanitize_usage_scope(value: &str) -> Option<String> {
    known_lowercase(value, &["response_done"])
}

fn sanitize_session_termination(value: &str) -> Option<String> {
    let value = value.trim();
    if value.len() > 96 {
        return Some("other".to_string());
    }
    let normalized = value.to_ascii_lowercase();
    let allowed = [
        "admission_failed",
        "admission_plan_unavailable",
        "admission_planning_timeout",
        "admission_timeout",
        "auth_context_missing",
        "authentication_required",
        "balance_capacity_check_failed",
        "balance_capacity_rejected",
        "balance_rejected",
        "binding_failed",
        "binding_changed",
        "call_created",
        "candidate_unavailable",
        "client_close_frame",
        "client_closed",
        "client_read_failed",
        "client_write_failed",
        "connection_admission_lost",
        "connection_duration_limit",
        "control_unavailable",
        "codex_live_architecture_invalid",
        "codex_live_boundary_invalid",
        "codex_live_body_too_large",
        "codex_live_call_id_invalid",
        "codex_live_call_location_invalid",
        "codex_live_expected_session_update",
        "codex_live_initial_client_read_failed",
        "codex_live_initial_event_invalid",
        "codex_live_initial_event_must_be_text",
        "codex_live_initial_session_update_timeout",
        "codex_live_intent_invalid",
        "codex_live_media_type_unsupported",
        "codex_live_model_invalid",
        "codex_live_model_query_invalid",
        "codex_live_multipart_invalid",
        "codex_live_multipart_part_duplicate",
        "codex_live_multipart_part_unexpected",
        "codex_live_oauth_direct_unsupported",
        "codex_live_oauth_upstream_unsupported",
        "codex_live_sdp_invalid",
        "codex_live_sdp_missing",
        "codex_live_sdp_too_large",
        "codex_live_session_invalid",
        "codex_live_session_missing",
        "codex_live_session_too_large",
        "codex_live_upstream_url_invalid",
        "codex_live_upstream_url_missing",
        "downstream_response_build_failed",
        "explicit_failure",
        "finite_balance_unsupported",
        "initial_upstream_write_failed",
        "last_admin_delete_denied",
        "last_admin_update_denied",
        "location_invalid",
        "location_missing",
        "model_invalid",
        "model_missing",
        "multipart_parse_failed",
        "planning_failed",
        "pool_key_lease_lost",
        "pool_lease_lost",
        "provider_body_build_failed",
        "provider_plan_build_failed",
        "provider_plan_unavailable",
        "relay_cancelled",
        "request_rejected",
        "request_body_missing",
        "request_body_too_large",
        "request_future_cancelled",
        "response_body_unavailable",
        "route_unavailable",
        "session_close_drain_timeout",
        "sideband_attachment_conflict",
        "sideband_attachment_lease_lost",
        "sideband_attachment_lease_renewal_failed",
        "sideband_attachment_timeout",
        "sideband_attachment_unavailable",
        "sideband_binding_changed",
        "sideband_binding_disabled",
        "sideband_binding_expired",
        "sideband_binding_lookup_timeout",
        "sideband_binding_missing",
        "sideband_binding_unavailable",
        "upstream_close_frame",
        "upstream_closed",
        "upstream_connect_failed",
        "upstream_error_body_unavailable",
        "upstream_execute_failed",
        "upstream_read_failed",
        "upstream_rejected",
        "upstream_url_invalid",
        "upstream_write_failed",
        "usage_settlement_unavailable",
    ];
    if allowed.contains(&normalized.as_str()) {
        Some(normalized)
    } else {
        Some("other".to_string())
    }
}

fn insert_transport_error_type(source: &Map<String, Value>, target: &mut Map<String, Value>) {
    let Some(value) = source
        .get("transport_error_type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return;
    };
    let normalized = value.to_ascii_lowercase();
    let value = match normalized.as_str() {
        "chatgpt_web_image_execution_unavailable"
        | "connect_timeout"
        | "execution_runtime_unavailable"
        | "first_byte_timeout"
        | "gateway_admission_timeout"
        | "grok_execution_unavailable"
        | "kiro_web_search_mcp_unavailable"
        | "local_stream_candidate_watchdog_timeout"
        | "protocol_error"
        | "proxy_error"
        | "read_timeout"
        | "tls_error"
        | "upstream_transport_error"
        | "windsurf_native_execution_unavailable" => normalized,
        _ => "other_transport_error".to_string(),
    };
    target.insert("transport_error_type".to_string(), Value::String(value));
}

fn insert_routing_skip_reason(source: &Map<String, Value>, target: &mut Map<String, Value>) {
    let value = source
        .get(ROUTING_CANDIDATE_SKIP_REASON_METADATA_KEY)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
    if let Some(value) = sanitize_request_candidate_skip_reason(value) {
        target.insert(
            ROUTING_CANDIDATE_SKIP_REASON_METADATA_KEY.to_string(),
            Value::String(value),
        );
    }
}

fn project_routing_failure_diagnostic(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let kind = source
        .get("kind")
        .and_then(Value::as_str)
        .and_then(|value| {
            known_lowercase(
                value,
                &[
                    "body_rules",
                    "envelope_build",
                    "header_rules",
                    "request_body_build",
                    "request_conversion",
                    "transport_auth",
                    "url_build",
                ],
            )
        })?;
    let mut target = Map::from_iter([("kind".to_string(), Value::String(kind))]);
    if let Some(path) = source
        .get("path")
        .and_then(Value::as_str)
        .and_then(sanitize_json_path)
    {
        target.insert("path".to_string(), Value::String(path));
    }
    Some(Value::Object(target))
}

fn sanitize_json_path(value: &str) -> Option<String> {
    let value = value.trim();
    if value.is_empty()
        || value.len() > 256
        || !value.starts_with('$')
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"$._[]:-".contains(&byte))
    {
        return None;
    }
    Some(value.to_string())
}

fn project_body_size(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    if source
        .get("basis")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|value| value == BODY_SIZE_BASIS)
    {
        target.insert(
            "basis".to_string(),
            Value::String(BODY_SIZE_BASIS.to_string()),
        );
    }
    for key in [
        "client_request_body",
        "provider_request_body",
        "provider_over_client",
    ] {
        let Some(value) = source
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| {
                !value.is_empty()
                    && value.len() <= 32
                    && value.bytes().all(|byte| {
                        byte.is_ascii_digit()
                            || byte == b'.'
                            || byte == b' '
                            || matches!(byte, b'B' | b'K' | b'M' | b'G' | b'x')
                    })
            })
        else {
            continue;
        };
        target.insert(key.to_string(), Value::String(value.to_string()));
    }
    (!target.is_empty()).then_some(Value::Object(target))
}

fn project_dimensions(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    for key in [
        "input_tokens",
        "effective_input_tokens",
        "output_tokens",
        "total_tokens",
        "reasoning_tokens",
        "cache_creation_tokens",
        "cache_creation_uncategorized_tokens",
        "cache_creation_ephemeral_5m_tokens",
        "cache_creation_ephemeral_1h_tokens",
        "cache_read_tokens",
        "request_count",
        "image_count",
        "image_count_unmetered",
        "total_input_context",
        "cache_ttl_minutes",
        "cache_creation_ephemeral_5m_ttl_minutes",
        "cache_creation_ephemeral_1h_ttl_minutes",
        "image_pixels",
        "windsurf_generator_entry_count",
    ] {
        insert_u64(source, &mut target, key);
    }
    for key in ["cache_storage_token_hours", "image_output_price_per_image"] {
        insert_nonnegative_number(source, &mut target, key);
    }
    for key in [
        "image_output_pricing_enabled",
        "image_output_matrix_enabled",
        "image_output_range_enabled",
    ] {
        insert_bool(source, &mut target, key);
    }
    insert_known_string(
        source,
        &mut target,
        "effective_task_type",
        sanitize_task_type,
    );
    for key in [
        "requested_processing_tier",
        "actual_processing_tier",
        "billing_processing_tier",
    ] {
        insert_nullable_known_string(source, &mut target, key, sanitize_service_tier);
    }
    insert_known_string(
        source,
        &mut target,
        "image_output_pricing_mode",
        sanitize_image_pricing_mode,
    );
    insert_known_string(source, &mut target, "image_quality", sanitize_image_quality);
    insert_known_string(
        source,
        &mut target,
        "image_output_format",
        sanitize_image_output_format,
    );
    for key in ["image_size", "image_price_key", "image_output_price_bucket"] {
        insert_dimension_token(source, &mut target, key);
    }
    (!target.is_empty()).then_some(Value::Object(target))
}

fn sanitize_task_type(value: &str) -> Option<String> {
    known_lowercase(
        value,
        &["chat", "embedding", "image", "rerank", "search", "video"],
    )
}

fn sanitize_image_pricing_mode(value: &str) -> Option<String> {
    known_lowercase(value, &["matrix", "none", "per_image", "pixel_tiers"])
}

fn sanitize_image_quality(value: &str) -> Option<String> {
    known_lowercase(value, &["auto", "low", "medium", "high", "standard", "hd"])
}

fn sanitize_image_output_format(value: &str) -> Option<String> {
    known_lowercase(value, &["jpeg", "jpg", "png", "webp"])
}

fn project_billing_snapshot(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    insert_schema_version(source, &mut target, "schema_version");
    insert_token(source, &mut target, "rule_id", 128);
    insert_billing_status(source, &mut target, "status");
    if let Some(value) = source
        .get("resolved_dimensions")
        .and_then(project_dimensions)
    {
        target.insert("resolved_dimensions".to_string(), value);
    }
    if let Some(value) = source
        .get("resolved_variables")
        .and_then(project_resolved_variables)
    {
        target.insert("resolved_variables".to_string(), value);
    }
    if let Some(value) = source
        .get("cost_breakdown")
        .and_then(project_cost_breakdown)
    {
        target.insert("cost_breakdown".to_string(), value);
    }
    insert_nonnegative_number(source, &mut target, "total_cost");
    (!target.is_empty()).then_some(Value::Object(target))
}

fn project_settlement_snapshot(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    insert_schema_version(source, &mut target, "schema_version");
    insert_billing_status(source, &mut target, "status");
    for key in ["total_cost", "actual_total_cost"] {
        insert_nonnegative_number(source, &mut target, key);
    }
    if let Some(value) = source
        .get("pricing_snapshot")
        .and_then(project_pricing_snapshot)
    {
        target.insert("pricing_snapshot".to_string(), value);
    }
    if let Some(value) = source
        .get("billing_plan_snapshot")
        .and_then(project_billing_plan_snapshot)
    {
        target.insert("billing_plan_snapshot".to_string(), value);
    }
    if let Some(value) = source
        .get("resolved_dimensions")
        .and_then(project_dimensions)
    {
        target.insert("resolved_dimensions".to_string(), value);
    }
    if let Some(value) = source
        .get("resolved_variables")
        .and_then(project_resolved_variables)
    {
        target.insert("resolved_variables".to_string(), value);
    }
    if let Some(value) = source
        .get("cost_breakdown")
        .and_then(project_cost_breakdown)
    {
        target.insert("cost_breakdown".to_string(), value);
    }
    (!target.is_empty()).then_some(Value::Object(target))
}

fn project_pricing_snapshot(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    for key in [
        "requested_processing_tier",
        "actual_processing_tier",
        "billing_processing_tier",
    ] {
        insert_nullable_known_string(source, &mut target, key, sanitize_service_tier);
    }
    for key in [
        "pricing_source",
        "tiered_pricing_source",
        "price_per_request_source",
    ] {
        insert_nullable_known_string(source, &mut target, key, sanitize_pricing_source);
    }
    for key in [
        "processing_tier_price_multiplier",
        "price_per_request",
        "rate_multiplier",
    ] {
        insert_nonnegative_number(source, &mut target, key);
    }
    insert_bool(source, &mut target, "is_free_tier");
    (!target.is_empty()).then_some(Value::Object(target))
}

fn sanitize_pricing_source(value: &str) -> Option<String> {
    known_lowercase(
        value,
        &["global_default", "mixed", "provider_override", "unpriced"],
    )
}

fn project_billing_plan_snapshot(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    insert_token(source, &mut target, "rule_id", 128);
    if let Some(value) = source.get("rule_version").and_then(safe_version_value) {
        target.insert("rule_version".to_string(), Value::String(value));
    }
    (!target.is_empty()).then_some(Value::Object(target))
}

fn project_resolved_variables(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    for key in [
        "input_price_per_1m",
        "output_price_per_1m",
        "cache_creation_price_per_1m",
        "cache_creation_ephemeral_5m_price_per_1m",
        "cache_creation_ephemeral_1h_price_per_1m",
        "cache_read_price_per_1m",
        "price_per_request",
        "image_output_price_per_image",
    ] {
        insert_nonnegative_number(source, &mut target, key);
    }
    (!target.is_empty()).then_some(Value::Object(target))
}

fn project_cost_breakdown(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    for key in [
        "input_cost",
        "output_cost",
        "cache_creation_uncategorized_cost",
        "cache_creation_ephemeral_5m_cost",
        "cache_creation_ephemeral_1h_cost",
        "cache_creation_cost",
        "cache_read_cost",
        "image_output_cost",
        "request_cost",
    ] {
        insert_nonnegative_number(source, &mut target, key);
    }
    (!target.is_empty()).then_some(Value::Object(target))
}

fn insert_schema_version_with_fallback(
    source: &Map<String, Value>,
    target: &mut Map<String, Value>,
    key: &str,
    snapshot: Option<&Value>,
) {
    let value = source
        .get(key)
        .and_then(Value::as_str)
        .and_then(sanitize_schema_version)
        .or_else(|| {
            snapshot
                .and_then(Value::as_object)
                .and_then(|snapshot| snapshot.get("schema_version"))
                .and_then(Value::as_str)
                .and_then(sanitize_schema_version)
        });
    insert_owned_string(target, key, value);
}

fn insert_billing_status_with_fallback(
    source: &Map<String, Value>,
    target: &mut Map<String, Value>,
    key: &str,
    snapshot: Option<&Value>,
) {
    let value = source
        .get(key)
        .and_then(Value::as_str)
        .and_then(sanitize_billing_status)
        .or_else(|| {
            snapshot
                .and_then(Value::as_object)
                .and_then(|snapshot| snapshot.get("status"))
                .and_then(Value::as_str)
                .and_then(sanitize_billing_status)
        });
    insert_owned_string(target, key, value);
}

fn insert_schema_version(source: &Map<String, Value>, target: &mut Map<String, Value>, key: &str) {
    insert_known_string(source, target, key, sanitize_schema_version);
}

fn sanitize_schema_version(value: &str) -> Option<String> {
    let value = value.trim();
    if value.len() > 32 {
        return None;
    }
    let value = value.to_ascii_lowercase();
    (!value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte)))
    .then_some(value)
}

fn insert_billing_status(source: &Map<String, Value>, target: &mut Map<String, Value>, key: &str) {
    insert_known_string(source, target, key, sanitize_billing_status);
}

fn sanitize_billing_status(value: &str) -> Option<String> {
    known_lowercase(
        value,
        &[
            "complete",
            "incomplete",
            "legacy",
            "no_rule",
            "pending",
            "resolved",
            "void",
        ],
    )
}

fn insert_ip_address(source: &Map<String, Value>, target: &mut Map<String, Value>, key: &str) {
    let Some(value) = source
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .and_then(|value| value.parse::<IpAddr>().ok())
    else {
        return;
    };
    target.insert(key.to_string(), Value::String(value.to_string()));
}

fn insert_uuid(source: &Map<String, Value>, target: &mut Map<String, Value>, key: &str) {
    let Some(value) = source
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| is_canonical_uuid(value))
    else {
        return;
    };
    target.insert(key.to_string(), Value::String(value.to_ascii_lowercase()));
}

fn is_canonical_uuid(value: &str) -> bool {
    value.len() == 36
        && value.bytes().enumerate().all(|(index, byte)| {
            if matches!(index, 8 | 13 | 18 | 23) {
                byte == b'-'
            } else {
                byte.is_ascii_hexdigit()
            }
        })
}

fn insert_model_token(source: &Map<String, Value>, target: &mut Map<String, Value>, key: &str) {
    let Some(value) = source
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| {
            !value.is_empty()
                && value.len() <= 256
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._:/@+-".contains(&byte))
        })
    else {
        return;
    };
    target.insert(key.to_string(), Value::String(value.to_string()));
}

fn insert_token(
    source: &Map<String, Value>,
    target: &mut Map<String, Value>,
    key: &str,
    max_len: usize,
) {
    let Some(value) = source
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| {
            !value.is_empty()
                && value.len() <= max_len
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._:-".contains(&byte))
        })
    else {
        return;
    };
    target.insert(key.to_string(), Value::String(value.to_string()));
}

fn insert_bounded_text(
    source: &Map<String, Value>,
    target: &mut Map<String, Value>,
    key: &str,
    max_len: usize,
) {
    let Some(value) = source
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| {
            !value.is_empty()
                && value.chars().count() <= max_len
                && !value.chars().any(char::is_control)
        })
    else {
        return;
    };
    target.insert(key.to_string(), Value::String(value.to_string()));
}

fn insert_dimension_token(source: &Map<String, Value>, target: &mut Map<String, Value>, key: &str) {
    let Some(value) = source
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| {
            !value.is_empty()
                && value.len() <= 64
                && value
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._:<>=".contains(&byte))
        })
    else {
        return;
    };
    target.insert(key.to_string(), Value::String(value.to_ascii_lowercase()));
}

fn insert_known_string(
    source: &Map<String, Value>,
    target: &mut Map<String, Value>,
    key: &str,
    sanitize: fn(&str) -> Option<String>,
) {
    let value = source.get(key).and_then(Value::as_str).and_then(sanitize);
    insert_owned_string(target, key, value);
}

fn insert_nullable_known_string(
    source: &Map<String, Value>,
    target: &mut Map<String, Value>,
    key: &str,
    sanitize: fn(&str) -> Option<String>,
) {
    match source.get(key) {
        Some(Value::Null) => {
            target.insert(key.to_string(), Value::Null);
        }
        Some(Value::String(value)) => {
            if let Some(value) = sanitize(value) {
                target.insert(key.to_string(), Value::String(value));
            }
        }
        _ => {}
    }
}

fn insert_owned_string(target: &mut Map<String, Value>, key: &str, value: Option<String>) {
    if let Some(value) = value {
        target.insert(key.to_string(), Value::String(value));
    }
}

pub(super) fn project_stream_timing(value: &Value) -> Option<Value> {
    let source = value.as_object()?;
    let mut target = Map::new();
    for key in [
        "started_at_unix_ms",
        "confirmed_elapsed_ms",
        "client_upload_ms",
        "forward_start_ms",
        "upload_ms",
        "first_output_wait_ms",
        "first_text_wait_ms",
        "total_ms",
    ] {
        insert_u64(source, &mut target, key);
    }
    insert_bool(source, &mut target, "first_output_observed");
    insert_bool(source, &mut target, "upload_tracking");
    if let Some(performance) = source.get("output_performance").and_then(Value::as_object) {
        let mut facts = Map::new();
        for key in [
            "output_tokens",
            "reasoning_tokens",
            "duration_ms",
            "ttft_ms",
            "first_text_ms",
            "first_reasoning_ms",
            "flow_ms",
        ] {
            insert_u64(performance, &mut facts, key);
        }
        insert_bool(performance, &mut facts, "reasoning_hidden");
        target.insert("output_performance".into(), Value::Object(facts));
    }
    Some(Value::Object(target))
}

fn insert_bool(source: &Map<String, Value>, target: &mut Map<String, Value>, key: &str) {
    if let Some(value) = source.get(key).and_then(Value::as_bool) {
        target.insert(key.to_string(), Value::Bool(value));
    }
}

fn insert_u64(source: &Map<String, Value>, target: &mut Map<String, Value>, key: &str) {
    if let Some(value) = source.get(key).and_then(Value::as_u64) {
        target.insert(key.to_string(), Value::Number(value.into()));
    }
}

fn insert_bounded_u64(
    source: &Map<String, Value>,
    target: &mut Map<String, Value>,
    key: &str,
    max: u64,
) {
    if let Some(value) = source
        .get(key)
        .and_then(Value::as_u64)
        .filter(|value| *value <= max)
    {
        target.insert(key.to_string(), Value::Number(value.into()));
    }
}

fn insert_nonnegative_number(
    source: &Map<String, Value>,
    target: &mut Map<String, Value>,
    key: &str,
) {
    let Some(value) = source.get(key).filter(|value| {
        value
            .as_f64()
            .is_some_and(|value| value.is_finite() && value >= 0.0)
    }) else {
        return;
    };
    target.insert(key.to_string(), value.clone());
}

fn safe_version_value(value: &Value) -> Option<String> {
    match value {
        Value::String(value) => sanitize_schema_version(value),
        Value::Number(value) => sanitize_schema_version(&value.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        billing_multiplier_snapshot, preserve_usage_routing_group_snapshot,
        sanitize_usage_request_metadata, sanitize_usage_request_metadata_ref,
    };

    #[test]
    fn projects_delivery_measurements_without_legacy_speed_fields() {
        let timing = json!({
            "output_performance": {"output_tokens": 1616, "duration_ms": 24000,
                "ttft_ms": 1615, "reasoning_hidden": true, "private": "omit"}, "private": "omit"
        });
        assert_eq!(
            super::project_stream_timing(&timing),
            Some(
                json!({"output_performance": {"output_tokens": 1616, "duration_ms": 24000,
                "ttft_ms": 1615, "reasoning_hidden": true}})
            )
        );
        assert_eq!(
            super::project_stream_timing(&json!({"unknown_field": 3.75})),
            Some(json!({}))
        );
    }

    #[test]
    fn wallet_fallback_survives_sparse_video_completion_and_removes_plan_reservation() {
        let token = "550e8400-e29b-41d4-a716-446655440000";
        let previous = json!({"plan_wallet_fallback": true, "plan_usage_reservation_token": token});
        let preserved = preserve_usage_routing_group_snapshot(None, Some(&previous)).unwrap();
        assert_eq!(preserved["plan_wallet_fallback"], true);
        assert!(preserved.get("plan_usage_reservation_token").is_none());
        let incoming = json!({"plan_wallet_fallback": true});
        let previous =
            json!({"plan_wallet_fallback": false, "plan_usage_reservation_token": token});
        let preserved =
            preserve_usage_routing_group_snapshot(Some(incoming), Some(&previous)).unwrap();
        assert_eq!(preserved["plan_wallet_fallback"], true);
        assert!(preserved.get("plan_usage_reservation_token").is_none());
        assert!(
            sanitize_usage_request_metadata(Some(json!({"plan_wallet_fallback": "true"})))
                .is_none()
        );
    }

    #[test]
    fn billing_multiplier_snapshot_projection_preserves_invalid_marker_and_immutable_factors() {
        for snapshot in [
            serde_json::Value::Null,
            json!({"version": 1, "factors": {"routing_group": 2.0}, "multiplier": 1.0}),
            json!({"version": 99, "factors": {}, "multiplier": 1.0}),
        ] {
            let projected = sanitize_usage_request_metadata(Some(json!({
                "billing_multiplier_snapshot": snapshot,
                "routing_group_billing_multiplier": 0.5,
            })))
            .unwrap();
            assert_eq!(
                projected.get("billing_multiplier_snapshot"),
                Some(&serde_json::Value::Null)
            );
            assert!(billing_multiplier_snapshot(Some(&projected)).is_err());
            let preserved = preserve_usage_routing_group_snapshot(
                Some(json!({"billing_multiplier_snapshot": {"version": 1, "factors": {}, "multiplier": 1.0}})),
                Some(&projected),
            ).unwrap();
            assert!(billing_multiplier_snapshot(Some(&preserved)).is_err());
        }
        let legacy =
            json!({"routing_group_billing_multiplier": 0.25, "routing_group_name": "历史分组"});
        let preserved = preserve_usage_routing_group_snapshot(
            Some(json!({"billing_multiplier_snapshot": {"version": 1, "factors": {"routing_group": 99.0}, "multiplier": 99.0}})),
            Some(&legacy),
        ).unwrap();
        assert_eq!(
            billing_multiplier_snapshot(Some(&preserved))
                .unwrap()
                .unwrap()
                .multiplier(),
            0.25
        );
        assert_eq!(preserved["routing_group_name"], "历史分组");
    }

    #[test]
    fn billing_multiplier_snapshot_projection_rejects_malformed_legacy_factors() {
        for factor in [serde_json::Value::Null, json!(-1), json!("2"), json!({})] {
            let projected = sanitize_usage_request_metadata(Some(json!({
                "routing_group_billing_multiplier": factor,
            })))
            .expect("invalid financial input must retain a tombstone");
            assert_eq!(
                projected["billing_multiplier_snapshot"],
                serde_json::Value::Null
            );
            assert!(billing_multiplier_snapshot(Some(&projected)).is_err());
            assert_eq!(
                sanitize_usage_request_metadata(Some(projected.clone())),
                Some(projected)
            );
        }
        let generic = sanitize_usage_request_metadata(Some(json!({
            "routing_group_billing_multiplier": -1,
            "billing_multiplier_snapshot": {"version": 1, "factors": {"routing_group": 2}, "multiplier": 2},
        })))
        .unwrap();
        assert_eq!(
            billing_multiplier_snapshot(Some(&generic))
                .unwrap()
                .unwrap()
                .multiplier(),
            2.0
        );
    }

    #[test]
    fn billing_multiplier_snapshot_preserves_the_original_reservation_owner() {
        let token_a = "550e8400-e29b-41d4-a716-446655440001";
        let token_b = "550e8400-e29b-41d4-a716-446655440002";
        let incoming = json!({
            "plan_usage_reservation_token": token_b,
            "billing_multiplier_snapshot": {"version": 1, "factors": {"routing_group": 3}, "multiplier": 3},
        });
        let previous = json!({
            "plan_usage_reservation_token": token_a,
            "billing_multiplier_snapshot": {"version": 1, "factors": {"routing_group": 0.5}, "multiplier": 0.5},
        });
        let preserved =
            preserve_usage_routing_group_snapshot(Some(incoming.clone()), Some(&previous)).unwrap();
        assert_eq!(preserved["plan_usage_reservation_token"], token_a);
        assert_eq!(
            billing_multiplier_snapshot(Some(&preserved))
                .unwrap()
                .unwrap()
                .multiplier(),
            0.5
        );

        for empty in [json!({}), json!({"plan_usage_reservation_token": " "})] {
            let preserved =
                preserve_usage_routing_group_snapshot(Some(incoming.clone()), Some(&empty))
                    .unwrap();
            assert_eq!(preserved["plan_usage_reservation_token"], token_b);
        }
    }

    #[test]
    fn account_attribution_preserves_key_flag_without_custom_identity_or_purpose() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "analytics_attribution": {
                "is_standalone": false,
                "record_kind": "request",
                "actor_user_id": "another-member",
                "credential_kind": "personal",
                "source": "trusted_identity"
            }
        })))
        .unwrap();
        assert_eq!(
            metadata["analytics_attribution"],
            json!({
                "is_standalone": false,
                "record_kind": "request"
            })
        );
    }

    #[test]
    fn persistence_projection_drops_credentials_and_free_diagnostics() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "trace_id": "trace-1",
            "client_ip": "203.0.113.8",
            "user_agent": "Bearer browser-secret",
            "client_session_affinity": {
                "client_family": "codex",
                "session_key": "tenant/session-secret"
            },
            "proxy": {"url": "https://user:pass@proxy.example"},
            "tls_fingerprint": {"ja3": "fingerprint"},
            "stage_timings_ms": {"secret_operation": 12},
            "db_timings_ms": {"query": "SELECT credential"},
            "scheduling_audit": {"key_id": "secret-key"},
            "billing_rule_snapshot": {"expression": "tenant_secret * input_tokens"},
            "routing_candidate_skip_reason": "Authorization: Bearer secret",
            "routing_failure_diagnostic": {
                "kind": "request_body_build",
                "path": "$.reasoning.summary",
                "message": "Bearer secret",
                "source": "https://user:pass@example.com",
                "client_api_format": "secret",
                "provider_api_format": "secret"
            },
            "unknown": {"authorization": "Bearer secret"}
        })))
        .expect("safe metadata should remain");

        assert_eq!(metadata["trace_id"], "trace-1");
        assert_eq!(metadata["client_ip"], "203.0.113.8");
        assert_eq!(metadata["client_family"], "codex");
        assert_eq!(
            metadata["routing_candidate_skip_reason"],
            "unclassified_skip"
        );
        assert_eq!(
            metadata["routing_failure_diagnostic"],
            json!({"kind": "request_body_build", "path": "$.reasoning.summary"})
        );
        for key in [
            "user_agent",
            "client_session_affinity",
            "proxy",
            "tls_fingerprint",
            "stage_timings_ms",
            "db_timings_ms",
            "scheduling_audit",
            "billing_rule_snapshot",
            "unknown",
        ] {
            assert!(metadata.get(key).is_none(), "{key} must not be persisted");
        }
    }

    #[test]
    fn persistence_projection_keeps_bounded_response_model_only_as_a_string() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "provider_response_model": "  GPT-5.1  "
        })))
        .expect("response model should remain");
        assert_eq!(metadata["provider_response_model"], "GPT-5.1");
        assert!(sanitize_usage_request_metadata(Some(json!({
            "provider_response_model": 42
        })))
        .is_none());
        assert!(sanitize_usage_request_metadata(Some(json!({
            "provider_response_model": "x".repeat(257)
        })))
        .is_none());
    }

    #[test]
    fn persistence_projection_keeps_only_bounded_settlement_facts() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "plan_usage_reservation_token": "550e8400-e29b-41d4-a716-446655440000",
            "billing_snapshot": {
                "schema_version": "2.0",
                "rule_id": "__default__",
                "rule_name": "tenant secret pricing",
                "scope": "secret scope",
                "expression": "secret_variable * input_tokens",
                "resolved_dimensions": {
                    "input_tokens": 100,
                    "image_quality": "high",
                    "tenant_id": "tenant-secret"
                },
                "resolved_variables": {
                    "input_price_per_1m": 3.0,
                    "api_key": "secret"
                },
                "cost_breakdown": {
                    "input_cost": 0.0003,
                    "tenant_secret_cost": 99
                },
                "total_cost": 0.0003,
                "status": "complete",
                "tier_info": {"catalog": "secret"}
            },
            "settlement_snapshot": {
                "schema_version": "3.0",
                "pricing_snapshot": {
                    "provider_api_key_id": "key-secret",
                    "tiered_pricing": {"tenant": "secret"},
                    "billing_processing_tier": "priority",
                    "pricing_source": "provider_override",
                    "price_per_request": 0.02,
                    "rate_multiplier": 1.25,
                    "is_free_tier": false
                },
                "billing_plan_snapshot": {
                    "rule_id": "rule-1",
                    "rule_version": "7",
                    "rule_name": "secret rule",
                    "expression": "secret"
                },
                "resolved_dimensions": {"input_tokens": 100, "secret": "value"},
                "resolved_variables": {"input_price_per_1m": 3.0, "secret": 4},
                "cost_breakdown": {"input_cost": 0.0003, "secret_cost": 4},
                "total_cost": 0.0003,
                "actual_total_cost": 0.000375,
                "status": "complete",
                "calculated_at": "secret timestamp"
            },
            "billing_dimensions": {
                "input_tokens": 100,
                "image_size": "1024x1024",
                "secret_dimension": "secret"
            }
        })))
        .expect("settlement facts should remain");

        assert_eq!(
            metadata["plan_usage_reservation_token"],
            "550e8400-e29b-41d4-a716-446655440000"
        );
        assert_eq!(metadata["billing_snapshot_schema_version"], "2.0");
        assert_eq!(metadata["billing_snapshot_status"], "complete");
        assert_eq!(metadata["settlement_snapshot_schema_version"], "3.0");
        assert_eq!(
            metadata.pointer("/billing_snapshot/resolved_variables/input_price_per_1m"),
            Some(&json!(3.0))
        );
        assert_eq!(
            metadata.pointer("/settlement_snapshot/billing_plan_snapshot/rule_version"),
            Some(&json!("7"))
        );
        assert_eq!(
            metadata.pointer("/settlement_snapshot/pricing_snapshot/pricing_source"),
            Some(&json!("provider_override"))
        );
        assert!(metadata.pointer("/billing_snapshot/expression").is_none());
        assert!(metadata
            .pointer("/settlement_snapshot/pricing_snapshot/provider_api_key_id")
            .is_none());
        assert!(metadata
            .pointer("/settlement_snapshot/pricing_snapshot/tiered_pricing")
            .is_none());
        assert!(metadata
            .pointer("/billing_dimensions/secret_dimension")
            .is_none());
    }

    #[test]
    fn persistence_projection_rejects_malformed_identifiers_and_paths() {
        assert!(sanitize_usage_request_metadata(Some(json!({
            "client_ip": "127.0.0.1, 10.0.0.1",
            "trace_id": "Bearer secret",
            "plan_usage_reservation_token": "server-token",
            "request_path": "/install/sensitive-code",
            "request_query_string": "key=secret&alt=sse",
            "routing_failure_diagnostic": {
                "kind": "request_body_build",
                "path": "$['api_key=secret']"
            }
        })))
        .is_some_and(|metadata| {
            metadata.get("client_ip").is_none()
                && metadata.get("trace_id").is_none()
                && metadata.get("plan_usage_reservation_token").is_none()
                && metadata["request_path"] == "/install/[redacted]"
                && metadata["request_query_string"] == "alt=sse"
                && metadata
                    .pointer("/routing_failure_diagnostic/path")
                    .is_none()
        }));
    }

    #[test]
    fn persistence_projection_keeps_only_known_body_size_basis() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "body_size": {
                "basis": " serialized gateway request bodies after normalization ",
                "client_request_body": "1 KB",
                "provider_request_body": "4 KB",
                "untrusted": "drop-me"
            }
        })))
        .expect("body size metadata should remain");

        assert_eq!(
            metadata,
            json!({
                "body_size": {
                    "basis": "serialized gateway request bodies after normalization",
                    "client_request_body": "1 KB",
                    "provider_request_body": "4 KB"
                }
            })
        );
        assert!(sanitize_usage_request_metadata(Some(json!({
            "body_size": {"basis": "untrusted basis"}
        })))
        .is_none());
    }

    #[test]
    fn borrowed_and_owned_projection_match() {
        let value = json!({
            "trace_id": "trace-1",
            "client_ip": "2001:db8::1",
            "billing_dimensions": {"input_tokens": 5}
        });
        assert_eq!(
            sanitize_usage_request_metadata_ref(Some(&value)),
            sanitize_usage_request_metadata(Some(value))
        );
    }

    #[test]
    fn user_agent_is_reduced_to_a_controlled_client_family() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "user_agent": "codex_vscode/0.131.0-alpha.9 (Windows; x86_64; tenant=secret)"
        })))
        .expect("recognized client family should remain");
        assert_eq!(metadata, json!({"client_family": "codex_vscode"}));

        assert!(sanitize_usage_request_metadata(Some(json!({
            "user_agent": "private-client/1.0 account-secret"
        })))
        .is_none());
    }

    #[test]
    fn original_client_headers_identify_the_application_without_a_session() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "original_headers": {
                "user-agent": "deepseek-harness/0.2.0 (+https://github.com/deepseek-ai/deepseek-harness) dsh-profile/desktop",
                "x-stainless-lang": "js"
            }
        })));

        assert_eq!(metadata, Some(json!({"client_family": "deepseek_harness"})));
    }

    #[test]
    fn named_client_products_survive_usage_persistence() {
        for (agent, expected) in [
            ("Factory-CLI/1.4", "droid"),
            ("mistral-vibe/2", "mistral_vibe"),
            ("grok-shell/1", "grok_build"),
            ("grok-pager/2", "grok_build"),
            ("xai-grok-build/3", "grok_build"),
            ("KimiCLI/1", "kimi_code"),
            ("kimi-code-cli/2", "kimi_code"),
            ("kimi-code-desktop/1", "kimi_code_desktop"),
            ("MiniMaxCode", "minimax_code"),
            ("minimax-code/1", "minimax_code"),
            ("CodeBuddy/1", "codebuddy"),
            ("Zed/1", "zed"),
            ("reasonix/1", "reasonix_studio"),
            ("omp/18.1.6", "oh_my_pi"),
            ("oh-my-pi/1", "oh_my_pi"),
        ] {
            let metadata = sanitize_usage_request_metadata(Some(json!({
                "original_headers": {"User-Agent": format!("OpenAI/Python 2.0 {agent}")}
            })));
            assert_eq!(
                metadata,
                Some(json!({"client_family": expected})),
                "{agent}"
            );
            assert_eq!(
                sanitize_usage_request_metadata(metadata.clone()),
                metadata,
                "{agent}"
            );
        }
    }

    #[test]
    fn protects_the_label_from_generic_and_unrelated_signals() {
        for (headers, expected) in [
            (
                json!({"X-IDE-Name": "WorkBuddy", "user-agent": "OpenAI/JS 6.0.0"}),
                Some("workbuddy"),
            ),
            (
                json!({"originator": "codex_cli_rs", "user-agent": "codex_vscode/0.144.1"}),
                Some("codex_vscode"),
            ),
            (
                json!({"user-agent": "OpenAI/Python 2.0", "chatgpt-account-id": "test-account"}),
                Some("openai_python_sdk"),
            ),
            (
                json!({"user-agent": "AsyncOpenAI/Python 2.0"}),
                Some("openai_python_sdk"),
            ),
            (
                json!({"user-agent": "Hermes-Agent/1.0", "x-stainless-lang": "python"}),
                Some("hermes_agent"),
            ),
            (json!({"x-stainless-lang": "js"}), Some("sdk")),
            (
                json!({"user-agent": "Mozilla/5.0 (Windows; comment WorkBuddy/1.0) Chrome/140.0"}),
                None,
            ),
            (json!({"user-agent": "not-workbuddy/1.0"}), None),
            (json!({"user-agent": "factory-cli-wrapper/1 (Zed/2)"}), None),
            (json!({"user-agent": "Bun/1.3.0"}), None),
            (json!({"chatgpt-account-id": "test-account"}), None),
        ] {
            let metadata = sanitize_usage_request_metadata(Some(json!({
                "original_headers": headers,
                "client_session_affinity": {"client_family": "sdk"}
            })));
            assert_eq!(
                metadata,
                expected.map(|family| json!({"client_family": family}))
            );
        }
    }

    #[test]
    fn accepts_a_bounded_client_declaration_without_registration() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "original_headers": {
                "X-Aether-Client": " My-Agent_2 ",
                "user-agent": "OpenAI/Python 2.0",
                "authorization": "Bearer token"
            }
        })));
        assert_eq!(
            metadata,
            Some(json!({"client_family": "my-agent_2", "client_family_source": "declared"}))
        );
        assert_eq!(sanitize_usage_request_metadata(metadata.clone()), metadata);
        assert!(sanitize_usage_request_metadata(Some(json!({
            "client_family": "my-agent_2"
        })))
        .is_none());

        for invalid in [
            "my agent".to_string(),
            "app/token".to_string(),
            "a".repeat(65),
        ] {
            let metadata = sanitize_usage_request_metadata(Some(json!({
                "original_headers": {
                    "x-aether-client": invalid,
                    "user-agent": "OpenAI/Python 2.0"
                }
            })));
            assert_eq!(
                metadata,
                Some(json!({"client_family": "openai_python_sdk"}))
            );
        }
    }

    #[test]
    fn persistence_projection_keeps_bounded_websocket_session_facts() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "websocket_mode": true,
            "websocket_transport": "CODEX_LIVE_DIRECT",
            "usage_available": false,
            "usage_pricing_available": false,
            "live_session": {
                "schema_version": "1",
                "transport": "websocket",
                "mode": "direct",
                "state": "cancelled",
                "termination": "client_close_frame",
                "elapsed_ms": 1200,
                "client_frames": 4,
                "client_bytes": 128,
                "upstream_frames": 3,
                "upstream_bytes": 96,
                "first_upstream_frame_ms": 42,
                "usage_state": "unavailable",
                "authorization": "Bearer secret",
                "nested": {"secret": "drop-me"}
            },
            "realtime_session": {
                "schema_version": "1",
                "transport": "websocket",
                "state": "failed",
                "termination": "Bearer secret",
                "elapsed_ms": 900,
                "client_frames": 2,
                "client_bytes": 64,
                "upstream_frames": 1,
                "upstream_bytes": 32,
                "usage_state": "authoritative",
                "pricing_state": "unsupported_audio_breakdown",
                "usage_scope": "response_done",
                "input_transcription_usage_included": false,
                "usage_response_count": 1,
                "cached_input_tokens": 5,
                "input_audio_tokens": 6,
                "output_audio_tokens": 7,
                "authorization": "Bearer secret",
                "nested": {"secret": "drop-me"}
            }
        })))
        .expect("bounded session metadata should remain");

        assert_eq!(metadata["websocket_mode"], true);
        assert_eq!(metadata["websocket_transport"], "codex_live_direct");
        assert_eq!(metadata["usage_available"], false);
        assert_eq!(metadata["usage_pricing_available"], false);
        assert_eq!(
            metadata["live_session"],
            json!({
                "schema_version": "1",
                "transport": "websocket",
                "mode": "direct",
                "state": "cancelled",
                "termination": "client_close_frame",
                "elapsed_ms": 1200,
                "client_frames": 4,
                "client_bytes": 128,
                "upstream_frames": 3,
                "upstream_bytes": 96,
                "first_upstream_frame_ms": 42,
                "usage_state": "unavailable"
            })
        );
        assert_eq!(
            metadata["realtime_session"],
            json!({
                "schema_version": "1",
                "transport": "websocket",
                "state": "failed",
                "termination": "other",
                "elapsed_ms": 900,
                "client_frames": 2,
                "client_bytes": 64,
                "upstream_frames": 1,
                "upstream_bytes": 32,
                "usage_state": "authoritative",
                "pricing_state": "unsupported_audio_breakdown",
                "usage_scope": "response_done",
                "input_transcription_usage_included": false,
                "usage_response_count": 1,
                "cached_input_tokens": 5,
                "input_audio_tokens": 6,
                "output_audio_tokens": 7
            })
        );
        assert!(metadata.pointer("/live_session/authorization").is_none());
        assert!(metadata.pointer("/live_session/nested").is_none());
        assert!(metadata
            .pointer("/realtime_session/authorization")
            .is_none());
        assert!(metadata.pointer("/realtime_session/nested").is_none());
    }

    #[test]
    fn usage_metadata_keeps_chat_pii_redaction_bool_only() {
        let metadata = sanitize_usage_request_metadata(Some(json!({
            "chat_pii_redaction": true,
            "trace_id": "trace-pii",
        })))
        .expect("pii redaction marker should remain");
        assert_eq!(metadata["chat_pii_redaction"], true);
        assert_eq!(metadata["trace_id"], "trace-pii");

        // 只接受布尔值：字符串/数字形态不能把“是否脱敏”变成含糊事实。
        for invalid in [json!("true"), json!(1)] {
            let projected = sanitize_usage_request_metadata(Some(json!({
                "chat_pii_redaction": invalid,
                "trace_id": "trace-pii",
            })))
            .expect("trace_id alone should keep the object");
            assert!(projected.get("chat_pii_redaction").is_none());
        }
    }
}

#[cfg(test)]
mod protocol_adaptation_tests {
    #[test]
    fn custom_function_wrapper_action_is_persisted_as_lossy_without_tool_content() {
        let input = serde_json::json!({"protocol_adaptation":{"schema_version":1,"request":{
            "source_format":"openai:responses","target_format":"claude:messages",
            "actions":[{"rule":"custom_tools_as_functions","count":2,"lossy":false,"grammar":"private"}]
        }}});
        let output = super::sanitize_usage_request_metadata(Some(input)).unwrap();
        assert_eq!(
            output["protocol_adaptation"]["request"]["actions"],
            serde_json::json!([
                {"rule":"custom_tools_as_functions","count":2,"lossy":true}
            ])
        );
    }

    #[test]
    fn json_value_instruction_action_is_audited_as_lossy_without_prompt_content() {
        let persisted = super::sanitize_usage_request_metadata(Some(serde_json::json!({
            "protocol_adaptation":{"schema_version":1,"request":{
                "source_format":"gemini:generate_content","target_format":"claude:messages",
                "actions":[{"rule":"json_value_as_instruction","count":1,"lossy":false,"prompt":"private text"}]
            }}
        }))).unwrap();
        assert_eq!(
            persisted["protocol_adaptation"]["request"]["actions"],
            serde_json::json!([
                {"rule":"json_value_as_instruction","count":1,"lossy":true}
            ])
        );
    }

    #[test]
    fn semantic_completion_actions_remain_nonlossy_and_private_scope_is_not_persisted() {
        let value = serde_json::json!({
            "reasoning_carry_scope":"private-owner-digest",
            "protocol_adaptation":{"schema_version":1,
                "request":{"source_format":"openai:chat","target_format":"openai:chat","actions":[
                    {"rule":"tool_schema_required_filled","count":1,"lossy":false}
                ]},
                "response":{"schema_version":1,"actions":[
                    {"rule":"thinking_signature_shape","count":1,"lossy":false}
                ]}
            }
        });
        let persisted = super::sanitize_usage_request_metadata(Some(value)).unwrap();
        assert!(persisted.get("reasoning_carry_scope").is_none());
        assert_eq!(
            persisted["protocol_adaptation"]["request"]["actions"][0]["lossy"],
            false
        );
        assert_eq!(
            persisted["protocol_adaptation"]["response"]["actions"][0]["rule"],
            "thinking_signature_shape"
        );
        assert_eq!(
            persisted["protocol_adaptation"]["response"]["actions"][0]["lossy"],
            false
        );
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn native_chat_shape_actions_survive_without_private_repair_proof() {
        let raw = json!({
            "protocol_repair_converted_root_fields":{"source_format":"openai:chat","target_format":"claude:messages","fields":["private_field"]},
            "protocol_adaptation":{"schema_version":1,"response":{"schema_version":1,"actions":[
                {"rule":"chat_stream_shape","count":2,"lossy":true,"body":"private content"}
            ]}}
        });
        let output = sanitize_usage_request_metadata(Some(raw)).unwrap();
        assert!(output
            .get("protocol_repair_converted_root_fields")
            .is_none());
        assert_eq!(
            output["protocol_adaptation"]["response"]["actions"],
            json!([{"rule":"chat_stream_shape","count":2,"lossy":false}])
        );
        assert!(!format!("{output}").contains("private content"));
    }

    #[test]
    fn response_actions_are_idempotent_bounded_and_content_free() {
        let raw = json!({"protocol_adaptation":{"schema_version":1,"response":{"schema_version":1,"actions":[
            {"rule":"glm_flash_tool_args_cr","count":2,"lossy":false,"input":"secret"},
            {"rule":"glm_flash_tool_args_cr","count":2},
            {"rule":"json_fence_removed","count":1,"lossy":true},
            {"rule":"invented","count":1}, {"rule":"gemini_free_object_restored","count":999999}
        ]}}});
        let output = sanitize_usage_request_metadata(Some(raw)).unwrap();
        let actions = output["protocol_adaptation"]["response"]["actions"]
            .as_array()
            .unwrap();
        assert_eq!(actions.len(), 2);
        assert_eq!(
            actions[0],
            json!({"rule":"glm_flash_tool_args_cr","count":2,"lossy":true})
        );
        assert_eq!(actions[1]["lossy"], false);
        assert!(!output.to_string().contains("secret"));
        assert_eq!(
            sanitize_usage_request_metadata(Some(output.clone())),
            Some(output)
        );
    }

    #[test]
    fn round13_refusal_request_and_response_actions_remain_lossy_and_content_free() {
        let raw = json!({"protocol_adaptation":{"schema_version":1,
            "request":{"source_format":"openai:chat","target_format":"claude:messages","actions":[
                {"rule":"refusal_as_text","count":1,"lossy":false,"text":"private refusal"}
            ]},"response":{"schema_version":1,"actions":[
                {"rule":"refusal_as_text","count":2,"lossy":false,"text":"private refusal"},
                {"rule":"refusal_as_text","count":1},
                {"rule":"refusal_as_text","count":999999},
                {"rule":"invented","count":1}
            ]}
        }});
        let output = sanitize_usage_request_metadata(Some(raw)).unwrap();
        assert_eq!(
            output["protocol_adaptation"]["response"]["actions"],
            json!([{"rule":"refusal_as_text","count":2,"lossy":true}])
        );
        assert_eq!(
            output["protocol_adaptation"]["request"]["actions"],
            json!([{"rule":"refusal_as_text","count":1,"lossy":true}])
        );
        assert!(!output.to_string().contains("private refusal"));
        assert_eq!(
            sanitize_usage_request_metadata(Some(output.clone())),
            Some(output)
        );
    }

    #[test]
    fn precommit_inferred_error_status_survives_without_private_refusal_text() {
        for status in [500, 502] {
            let raw = json!({"protocol_adaptation":{"schema_version":1,"repairs":[{
                "rule":{"use_minimum_reasoning_effort":{"effort":"low"}},
                "source":"refusal", "status_code":status,
                "error":"private refusal evidence", "body":{"reasoning":{"effort":"none"}}
            }]}});
            let output = sanitize_usage_request_metadata(Some(raw)).unwrap();
            let action = &output["protocol_adaptation"]["repairs"][0];
            assert_eq!(action["status_code"], status);
            assert_eq!(action["budget_key"], "minimum_reasoning_effort");
            assert_eq!(action["lossy"], true);
            assert!(action.get("error").is_none());
            assert!(action.get("body").is_none());
        }
    }

    #[test]
    fn protocol_repairs_survive_projection_without_request_or_error_contents() {
        let action = json!({
            "rule":"omit_tool_strict","source":"refusal","lossy":false,
            "wire_attempt_id":"019b9c04-6d00-7000-8000-000000000001",
            "status_code":400, "error":"private upstream message",
            "body":{"secret":"must not persist"}, "affected_paths":["tools.customer_private_name"]
        });
        let raw =
            json!({"protocol_adaptation":{"schema_version":1,"repairs":[action.clone(),action]}});
        let output = sanitize_usage_request_metadata(Some(raw)).unwrap();
        let actions = output["protocol_adaptation"]["repairs"].as_array().unwrap();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0]["lossy"], true);
        assert_eq!(actions[0]["status_code"], 400);
        assert!(actions[0].get("body").is_none());
        assert!(actions[0].get("error").is_none());
        assert!(actions[0].get("affected_paths").is_none());
        assert_eq!(
            sanitize_usage_request_metadata(Some(output.clone())),
            Some(output)
        );
        assert!(sanitize_usage_request_metadata(Some(json!({
            "protocol_adaptation":{"schema_version":9,"repairs":[]}
        })))
        .is_none());
    }
    #[test]
    fn request_conversion_projection_is_bounded_content_free_and_survives_without_repairs() {
        let action =
            serde_json::json!({"rule":"single_answer","count":1,"lossy":false,"body":"secret"});
        let raw = serde_json::json!({"protocol_adaptation":{"schema_version":1,"request":{
            "source_format":"openai:chat","target_format":"claude:messages",
            "fields":[{"field":"secret field"}],"actions":[action.clone(),action,
                {"rule":"invented","count":1},{"rule":"sampling_omitted","count":0}]
        }}});
        let output = super::sanitize_usage_request_metadata(Some(raw)).unwrap();
        let request = &output["protocol_adaptation"]["request"];
        assert_eq!(request["actions"].as_array().unwrap().len(), 1);
        assert_eq!(request["actions"][0]["lossy"], true);
        assert!(!output.to_string().contains("secret"));
        assert_eq!(
            super::sanitize_usage_request_metadata(Some(output.clone())),
            Some(output)
        );
    }
}

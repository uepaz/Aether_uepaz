use std::collections::BTreeMap;

use aether_ai_serving::{
    build_ai_execution_report_context,
    insert_provider_stream_event_api_format as insert_ai_provider_stream_event_api_format,
    provider_stream_event_api_format_for_provider_type as ai_provider_stream_event_api_format_for_provider_type,
    AiExecutionReportContextParts, AiRequestOrigin, STICKY_KEY_ATTEMPTS_REPORT_FIELD,
};
use aether_data_contracts::repository::usage::{
    BillingMultiplierSnapshot, BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY,
    CHAT_PII_REDACTION_METADATA_KEY, ROUTING_GROUP_BILLING_MULTIPLIER_METADATA_KEY,
    ROUTING_GROUP_ID_METADATA_KEY, ROUTING_GROUP_NAME_METADATA_KEY,
};
use aether_routing_core::ResolvedRoutingPolicy;
use aether_runtime_state::RuntimeLockLease;
use aether_scheduler_core::{ClientSessionAffinity, SchedulerRankingOutcome};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::ai_serving::{
    client_trace_id_from_headers, request_origin_from_headers, request_path_implies_stream_request,
    sanitize_request_path, sanitize_request_path_and_query, sanitize_request_query_string,
    ExecutionRuntimeAuthContext, RequestOrigin,
};
use crate::client_session_affinity::{
    client_session_affinity_report_context_value, CLIENT_SESSION_AFFINITY_REPORT_CONTEXT_FIELD,
};
use crate::orchestration::{
    insert_pool_key_lease_report_context_fields, ExecutionAttemptIdentity,
    ROUTING_EXECUTION_POLICY_REPORT_FIELD, ROUTING_POOL_POLICY_OVERRIDE_REPORT_FIELD,
    SCHEDULER_AFFINITY_EPOCH_REPORT_FIELD,
};
use crate::scheduler::affinity::insert_scheduler_affinity_policy_report_context_field;

pub(crate) struct LocalExecutionReportContextParts<'a> {
    pub(crate) auth_context: &'a ExecutionRuntimeAuthContext,
    pub(crate) request_id: &'a str,
    pub(crate) candidate_id: &'a str,
    pub(crate) attempt_identity: ExecutionAttemptIdentity,
    pub(crate) model: &'a str,
    pub(crate) provider_name: &'a str,
    pub(crate) provider_id: &'a str,
    pub(crate) endpoint_id: &'a str,
    pub(crate) key_id: &'a str,
    pub(crate) key_name: Option<&'a str>,
    pub(crate) model_id: Option<&'a str>,
    pub(crate) global_model_id: Option<&'a str>,
    pub(crate) global_model_name: Option<&'a str>,
    pub(crate) provider_api_format: &'a str,
    pub(crate) client_api_format: &'a str,
    pub(crate) mapped_model: Option<&'a str>,
    pub(crate) candidate_group_id: Option<&'a str>,
    pub(crate) pool_key_lease: Option<&'a RuntimeLockLease>,
    pub(crate) ranking: Option<&'a SchedulerRankingOutcome>,
    pub(crate) upstream_url: Option<&'a str>,
    pub(crate) header_rules: Option<&'a Value>,
    pub(crate) body_rules: Option<&'a Value>,
    pub(crate) provider_request_method: Option<Value>,
    pub(crate) provider_request_headers: Option<&'a BTreeMap<String, String>>,
    pub(crate) original_headers: &'a http::HeaderMap,
    pub(crate) request_path: Option<&'a str>,
    pub(crate) request_query_string: Option<&'a str>,
    pub(crate) request_origin: Option<RequestOrigin>,
    pub(crate) original_request_body_json: Option<&'a Value>,
    pub(crate) original_request_body_base64: Option<&'a str>,
    pub(crate) client_session_affinity: Option<&'a ClientSessionAffinity>,
    pub(crate) routing_policy: Option<&'a ResolvedRoutingPolicy>,
    pub(crate) scheduler_affinity_epoch: Option<u64>,
    /// Routing policy sticky-key attempt budget; read back by the attempt
    /// loop to derive same-key retries lazily.
    pub(crate) sticky_key_attempts: Option<u32>,
    pub(crate) client_requested_stream: bool,
    pub(crate) upstream_is_stream: bool,
    pub(crate) has_envelope: bool,
    pub(crate) needs_conversion: bool,
    pub(crate) extra_fields: Map<String, Value>,
}

/// Private identity for carrying an upstream's sealed reasoning through a
/// different client protocol. No credentials or opaque reasoning enter usage
/// metadata; only the in-process report context carries this digest.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_reasoning_carry_scope(
    client_format: &str,
    provider_format: &str,
    _strict: bool,
    user_api_key_id: &str,
    transport: &crate::ai_serving::GatewayProviderTransportSnapshot,
    upstream_url: &str,
    headers: &BTreeMap<String, String>,
    model: &str,
) -> Option<String> {
    let client = aether_ai_formats::normalize_api_format_alias(client_format);
    let provider = aether_ai_formats::normalize_api_format_alias(provider_format);
    if user_api_key_id.is_empty()
        || !matches!(
            provider.as_str(),
            "openai:responses"
                | "openai:responses:compact"
                | "openai:chat"
                | "gemini:generate_content"
        )
        || !matches!(
            client.as_str(),
            "openai:chat"
                | "openai:responses"
                | "openai:responses:compact"
                | "claude:messages"
                | "gemini:generate_content"
        )
    {
        return None;
    }
    let identity = serde_json::json!([
        user_api_key_id,
        transport.provider.id,
        transport.endpoint.id,
        transport.key.id,
        upstream_url,
        model,
        transport.endpoint.body_rules,
        transport.endpoint.header_rules,
    ]);
    Some(reasoning_carry_scope_digest(&identity, headers))
}

fn reasoning_carry_scope_digest(identity: &Value, headers: &BTreeMap<String, String>) -> String {
    // Stable authentication/configuration isolate state across upstream accounts
    // and credential rotations; per-request trace and derived body headers do not.
    let headers: BTreeMap<_, _> = headers
        .iter()
        .filter(|(name, _)| {
            !matches!(
                name.to_ascii_lowercase().as_str(),
                "content-type"
                    | "content-encoding"
                    | "content-length"
                    | "accept"
                    | "transfer-encoding"
                    | "x-request-id"
                    | "x-trace-id"
                    | "x-correlation-id"
                    | "traceparent"
                    | "tracestate"
                    | "baggage"
            )
        })
        .map(|(name, value)| (name.to_ascii_lowercase(), value))
        .collect();
    let encoded = serde_json::json!(["reasoning-carry-v1", identity, headers]);
    format!("{:x}", Sha256::digest(encoded.to_string().as_bytes()))
}

/// 把“本请求确实命中过敏感信息脱敏”写进 report context，最终投影为使用记录的
/// `chat_pii_redaction` 元数据。
///
/// HTTP 路径由 planner 的脱敏结果直接给出命中事实（`request_redacted`）；
/// Responses WebSocket 路径在规划前就完成了脱敏，planner 看到的事件已是占位符态，
/// 命中事实由 [`crate::privacy::ChatPiiRedactionTurnMarker`] 扩展带进来。
/// 只在真正发生替换时写入，避免把“功能开着”误标成“这次脱敏了”。
pub(crate) fn mark_chat_pii_redaction(
    extra_fields: &mut Map<String, Value>,
    parts: &http::request::Parts,
    request_redacted: bool,
) {
    if request_redacted
        || parts
            .extensions
            .get::<crate::privacy::ChatPiiRedactionTurnMarker>()
            .is_some()
    {
        extra_fields.insert(
            CHAT_PII_REDACTION_METADATA_KEY.to_string(),
            Value::Bool(true),
        );
    }
}

pub(crate) fn build_local_execution_report_context(
    parts: LocalExecutionReportContextParts<'_>,
) -> Value {
    let RequestOrigin {
        client_ip,
        user_agent,
        forwarded_headers_trusted,
    } = parts
        .request_origin
        .unwrap_or_else(|| request_origin_from_headers(parts.original_headers));
    let original_headers =
        collect_report_context_original_headers(parts.original_headers, forwarded_headers_trusted);
    let original_request_body = crate::ai_serving::build_report_context_original_request_echo(
        parts.original_request_body_json,
        parts.original_request_body_base64,
    );
    let mut extra_fields = parts.extra_fields;
    // The execution request ID is gateway-owned. Keep the client correlation ID
    // separately so repeated x-trace-id values never become billing identities.
    extra_fields.remove("trace_id");
    if let Some(trace_id) = client_trace_id_from_headers(parts.original_headers) {
        extra_fields.insert("trace_id".to_string(), Value::String(trace_id));
    }
    // Always overwrite caller-supplied extras with the planner's immutable policy snapshot.
    let billing_multiplier = parts
        .routing_policy
        .map(|policy| policy.billing_multiplier)
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(1.0);
    extra_fields.insert(
        ROUTING_GROUP_BILLING_MULTIPLIER_METADATA_KEY.to_string(),
        Value::from(billing_multiplier),
    );
    extra_fields.insert(
        BILLING_MULTIPLIER_SNAPSHOT_METADATA_KEY.to_string(),
        serde_json::to_value(
            BillingMultiplierSnapshot::from_factors(BTreeMap::from([(
                "routing_group".to_string(),
                billing_multiplier,
            )]))
            .expect("validated routing multiplier must produce a billing snapshot"),
        )
        .expect("validated billing snapshot must serialize"),
    );
    for (field, value) in [
        (
            ROUTING_GROUP_ID_METADATA_KEY,
            parts
                .routing_policy
                .and_then(|policy| policy.group_id.as_deref()),
        ),
        (
            ROUTING_GROUP_NAME_METADATA_KEY,
            parts
                .routing_policy
                .and_then(|policy| policy.group_name.as_deref()),
        ),
    ] {
        extra_fields.remove(field);
        if let Some(value) = value {
            extra_fields.insert(field.to_string(), Value::String(value.to_string()));
        }
    }
    if let Some(value) = parts
        .client_session_affinity
        .and_then(client_session_affinity_report_context_value)
    {
        if let Some(client_family) = value
            .as_object()
            .and_then(|object| object.get("client_family"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|client_family| !client_family.is_empty())
        {
            extra_fields.insert(
                "client_family".to_string(),
                Value::String(client_family.to_ascii_lowercase()),
            );
        }
        extra_fields.insert(
            CLIENT_SESSION_AFFINITY_REPORT_CONTEXT_FIELD.to_string(),
            value,
        );
    }
    if forwarded_headers_trusted {
        if let Some(incoming_tls) =
            crate::ai_serving::tls_fingerprint_from_headers(parts.original_headers)
        {
            merge_incoming_tls_fingerprint(&mut extra_fields, incoming_tls);
        }
    }
    insert_pool_key_lease_report_context_fields(&mut extra_fields, parts.pool_key_lease);
    insert_scheduler_affinity_policy_report_context_field(&mut extra_fields, parts.routing_policy);
    if let Some(policy) = parts.routing_policy {
        if let Ok(value) = serde_json::to_value(&policy.execution_policy) {
            extra_fields.insert(ROUTING_EXECUTION_POLICY_REPORT_FIELD.to_string(), value);
        }
    }
    if let Some(override_policy) = parts
        .routing_policy
        .and_then(|policy| policy.pool_policy_overrides.get(parts.provider_id))
        .filter(|override_policy| !override_policy.scheduling_presets.is_empty())
    {
        if let Ok(value) = serde_json::to_value(override_policy) {
            extra_fields.insert(ROUTING_POOL_POLICY_OVERRIDE_REPORT_FIELD.to_string(), value);
        }
    }
    if let Some(epoch) = parts.scheduler_affinity_epoch {
        extra_fields.insert(
            SCHEDULER_AFFINITY_EPOCH_REPORT_FIELD.to_string(),
            Value::Number(epoch.into()),
        );
    }
    if let Some(sticky_key_attempts) = parts.sticky_key_attempts {
        extra_fields.insert(
            STICKY_KEY_ATTEMPTS_REPORT_FIELD.to_string(),
            Value::Number(sticky_key_attempts.into()),
        );
    }
    insert_request_path_fields(
        &mut extra_fields,
        parts.request_path,
        parts.request_query_string,
    );
    let client_requested_stream = parts.client_requested_stream
        || parts
            .request_path
            .is_some_and(request_path_implies_stream_request);

    build_ai_execution_report_context(AiExecutionReportContextParts {
        auth_context: parts.auth_context,
        request_id: parts.request_id,
        candidate_id: parts.candidate_id,
        candidate_index: parts.attempt_identity.candidate_index,
        retry_index: parts.attempt_identity.retry_index,
        pool_key_index: parts.attempt_identity.pool_key_index,
        model: parts.model,
        provider_name: parts.provider_name,
        provider_id: parts.provider_id,
        endpoint_id: parts.endpoint_id,
        key_id: parts.key_id,
        key_name: parts.key_name,
        model_id: parts.model_id,
        global_model_id: parts.global_model_id,
        global_model_name: parts.global_model_name,
        provider_api_format: parts.provider_api_format,
        client_api_format: parts.client_api_format,
        mapped_model: parts.mapped_model,
        candidate_group_id: parts.candidate_group_id,
        ranking: parts.ranking,
        upstream_url: parts.upstream_url,
        header_rules: parts.header_rules,
        body_rules: parts.body_rules,
        provider_request_method: parts.provider_request_method,
        provider_request_headers: parts.provider_request_headers,
        original_headers: &original_headers,
        original_request_body,
        request_origin: AiRequestOrigin {
            client_ip,
            user_agent,
        },
        client_requested_stream,
        upstream_is_stream: parts.upstream_is_stream,
        has_envelope: parts.has_envelope,
        needs_conversion: parts.needs_conversion,
        extra_fields,
    })
}

/// Resolve compatibility payload shapes accepted on the Chat endpoint.
pub(crate) fn request_body_source_format<'a>(format: &'a str, body: &Value) -> &'a str {
    if aether_ai_formats::normalize_api_format_alias(format) == "openai:chat" {
        if body.get("messages").is_none() && body.get("input").is_some() {
            return "openai:responses";
        }
        if aether_ai_formats::api::is_claude_messages_shaped_body_on_openai_chat_endpoint(body) {
            return "claude:messages";
        }
    }
    format
}

/// Observe the finalized body, including provider normalization and configured
/// body edits. Keep this separate from refusal/learned repair provenance.
pub(crate) fn insert_request_conversion_report(
    extra_fields: &mut Map<String, Value>,
    source_format: &str,
    target_format: &str,
    original: &Value,
    emitted: &Value,
) {
    use aether_ai_formats::provider_compat::prompt_cache::{
        automatic_cache_control_paths, cache_policy_is_managed, AUTOMATIC_CACHE_CONTEXT_KEY,
    };
    use aether_ai_formats::provider_compat::request_repair::{
        converted_root_field_provenance, REQUEST_REPAIR_ROOT_PROVENANCE,
    };
    extra_fields.remove(REQUEST_REPAIR_ROOT_PROVENANCE);
    if let Some(provenance) = converted_root_field_provenance(
        request_body_source_format(source_format, original),
        target_format,
        original,
        emitted,
    ) {
        extra_fields.insert(REQUEST_REPAIR_ROOT_PROVENANCE.into(), provenance);
    }
    // This private proof is produced from the final wire body, never accepted
    // from client JSON. Refresh it together with the public observation so a
    // routing/body edit cannot leave stale permission to change cache TTLs.
    extra_fields.remove(AUTOMATIC_CACHE_CONTEXT_KEY);
    let managed_cache = cache_policy_is_managed(extra_fields);
    if !managed_cache
        && aether_ai_formats::normalize_api_format_alias(target_format) == "claude:messages"
    {
        let paths = automatic_cache_control_paths(source_format, original, emitted);
        if !paths.is_empty() {
            extra_fields.insert(
                AUTOMATIC_CACHE_CONTEXT_KEY.into(),
                serde_json::json!({"paths": paths}),
            );
        }
    }
    // Refresh after provider-request routing patches: replace the observation,
    // including clearing stale actions, while retaining repairs/response actions.
    if let Some(adaptation) = extra_fields
        .get_mut("protocol_adaptation")
        .and_then(Value::as_object_mut)
    {
        adaptation.remove("request");
    }
    let Some(report) = aether_ai_formats::request_conversion_report_for_emitted_body(
        source_format,
        target_format,
        original,
        emitted,
    )
    .map(|mut report| {
        if managed_cache {
            report.actions.retain(|action| {
                action.rule != aether_ai_formats::RequestConversionRule::ClaudeCacheBreakpoints
            });
        }
        report
    })
    .filter(|report| !report.actions.is_empty()) else {
        if extra_fields
            .get("protocol_adaptation")
            .and_then(Value::as_object)
            .is_some_and(|adaptation| {
                adaptation.len() == 1 && adaptation.contains_key("schema_version")
            })
        {
            extra_fields.remove("protocol_adaptation");
        }
        return;
    };
    let adaptation = extra_fields
        .entry("protocol_adaptation")
        .or_insert_with(|| serde_json::json!({"schema_version":1}));
    if let Some(adaptation) = adaptation.as_object_mut() {
        adaptation.insert(
            "request".to_string(),
            serde_json::to_value(report).expect("conversion report serializes"),
        );
    }
}

fn collect_report_context_original_headers(
    headers: &http::HeaderMap,
    forwarded_headers_trusted: bool,
) -> BTreeMap<String, String> {
    let mut collected = crate::ai_serving::collect_control_headers(headers);
    if !forwarded_headers_trusted {
        collected.retain(|name, _| !name.starts_with("x-aether-tls-"));
    }
    collected
}

fn insert_request_path_fields(
    extra_fields: &mut Map<String, Value>,
    request_path: Option<&str>,
    request_query_string: Option<&str>,
) {
    let Some(path) = request_path.and_then(sanitize_request_path) else {
        return;
    };
    let query = request_query_string.and_then(sanitize_request_query_string);
    let path_and_query = sanitize_request_path_and_query(path.as_str(), query.as_deref())
        .unwrap_or_else(|| path.clone());
    extra_fields
        .entry("request_path".to_string())
        .or_insert_with(|| Value::String(path.clone()));
    if let Some(query) = query.clone() {
        extra_fields
            .entry("request_query_string".to_string())
            .or_insert_with(|| Value::String(query.to_string()));
    }
    extra_fields
        .entry("request_path_and_query".to_string())
        .or_insert_with(|| Value::String(path_and_query));
}

pub(crate) fn provider_stream_event_api_format_for_provider_type(
    provider_type: &str,
) -> Option<&'static str> {
    ai_provider_stream_event_api_format_for_provider_type(provider_type)
}

pub(crate) fn insert_provider_stream_event_api_format(
    extra_fields: &mut Map<String, Value>,
    provider_type: &str,
) {
    insert_ai_provider_stream_event_api_format(extra_fields, provider_type);
}

pub(crate) fn insert_native_client_envelope_name(
    extra_fields: &mut Map<String, Value>,
    envelope_name: &str,
    request_path: &str,
) {
    if envelope_name.eq_ignore_ascii_case("antigravity:v1internal")
        && request_path == "/v1internal:streamGenerateContent"
    {
        extra_fields.insert(
            "client_envelope_name".to_string(),
            Value::String(envelope_name.to_string()),
        );
    }
}

fn merge_incoming_tls_fingerprint(extra_fields: &mut Map<String, Value>, incoming_tls: Value) {
    let entry = extra_fields
        .entry("tls_fingerprint".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if let Value::Object(object) = entry {
        object.insert("incoming".to_string(), incoming_tls);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use aether_scheduler_core::ClientSessionAffinity;
    use serde_json::{json, Map, Value};

    use super::{
        build_local_execution_report_context, collect_report_context_original_headers,
        provider_stream_event_api_format_for_provider_type, LocalExecutionReportContextParts,
    };
    use crate::ai_serving::ExecutionRuntimeAuthContext;
    use crate::ai_serving::RequestOrigin;
    use crate::orchestration::ExecutionAttemptIdentity;

    #[test]
    fn reasoning_carry_scope_isolates_accounts_configuration_and_credentials() {
        let identity = json!([
            "user-key",
            "provider",
            "endpoint",
            "provider-key",
            "https://example.test/v1/responses",
            "model",
            null,
            null
        ]);
        let headers = BTreeMap::from([
            ("Authorization".into(), "Bearer secret-one".into()),
            ("x-trace-id".into(), "one".into()),
        ]);
        let scope = super::reasoning_carry_scope_digest(&identity, &headers);
        assert_eq!(scope.len(), 64);
        assert!(!scope.contains("secret"));
        let mut traced = headers.clone();
        traced.insert("x-trace-id".into(), "two".into());
        traced.insert("content-length".into(), "999".into());
        let authorization = traced.remove("Authorization").unwrap();
        traced.insert("authorization".into(), authorization);
        assert_eq!(
            scope,
            super::reasoning_carry_scope_digest(&identity, &traced)
        );
        for index in 0..8 {
            let mut other = identity.clone();
            other[index] = json!(format!("changed-{index}"));
            assert_ne!(scope, super::reasoning_carry_scope_digest(&other, &headers));
        }
        traced.insert("authorization".into(), "Bearer rotated".into());
        assert_ne!(
            scope,
            super::reasoning_carry_scope_digest(&identity, &traced)
        );
    }

    #[test]
    fn codex_provider_uses_openai_responses_stream_event_format() {
        assert_eq!(
            provider_stream_event_api_format_for_provider_type("codex"),
            Some("openai:responses")
        );
        assert_eq!(
            provider_stream_event_api_format_for_provider_type("CODEX"),
            Some("openai:responses")
        );
    }

    #[test]
    fn request_report_actions_survive_usage_projection_without_copying_prompts() {
        let body = json!({"model":"gpt","n":3,"reasoning_effort":"high","max_tokens":1000,
            "messages":[{"role":"user","content":"private prompt"}]});
        let emitted = aether_ai_formats::convert_request(
            "openai:chat",
            "claude:messages",
            &body,
            &aether_ai_formats::FormatContext::default().with_mapped_model("claude-sonnet-4"),
        )
        .unwrap();
        let mut extra = Map::new();
        super::insert_request_conversion_report(
            &mut extra,
            "openai:chat",
            "claude:messages",
            &body,
            &emitted,
        );
        let raw = Value::Object(extra);
        let sanitized =
            aether_data_contracts::repository::usage::sanitize_usage_request_metadata(Some(raw))
                .unwrap();
        let actions = sanitized["protocol_adaptation"]["request"]["actions"]
            .as_array()
            .unwrap();
        assert!(actions
            .iter()
            .any(|action| action["rule"] == "single_answer"));
        assert!(actions
            .iter()
            .any(|action| action["rule"] == "thinking_disabled"));
        assert!(!sanitized.to_string().contains("private prompt"));
    }

    #[test]
    fn request_report_observes_native_schema_profile_and_respects_gateway_strict() {
        let original = json!({"model":"claude-sonnet-4","max_tokens":128,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"pick","input_schema":{"oneOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","properties":{"b":{"type":"string"}}}]}}]});
        let mut emitted = original.clone();
        assert!(
            aether_ai_formats::provider_compat::tool_schema::finalize_tool_schema_profile(
                "claude:messages",
                "anthropic",
                &mut emitted,
                true,
                None
            )
            .is_err()
        );
        assert_eq!(emitted, original);
        assert!(
            aether_ai_formats::provider_compat::tool_schema::finalize_tool_schema_profile(
                "claude:messages",
                "anthropic",
                &mut emitted,
                false,
                None
            )
            .unwrap()
        );
        let mut extra = Map::new();
        super::insert_request_conversion_report(
            &mut extra,
            "claude:messages",
            "claude:messages",
            &original,
            &emitted,
        );
        let actions = extra["protocol_adaptation"]["request"]["actions"]
            .as_array()
            .unwrap();
        assert!(actions
            .iter()
            .any(|action| action["rule"] == "tool_schema_root_folded"));
    }

    #[test]
    fn request_report_refresh_clears_stale_actions_and_retains_repair_provenance() {
        let body = json!({"model":"gpt","messages":[{"role":"user","content":"hi"}]});
        let mut extra = json!({"protocol_adaptation":{"schema_version":1,
            "request":{"actions":[{"rule":"single_answer","count":1,"lossy":true}]},
            "repairs":[{"rule":"use_max_tokens","source":"refusal"}]}})
        .as_object()
        .unwrap()
        .clone();
        super::insert_request_conversion_report(
            &mut extra,
            "openai:chat",
            "openai:chat",
            &body,
            &body,
        );
        assert!(extra["protocol_adaptation"].get("request").is_none());
        assert_eq!(
            extra["protocol_adaptation"]["repairs"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        extra["protocol_adaptation"]
            .as_object_mut()
            .unwrap()
            .remove("repairs");
        super::insert_request_conversion_report(
            &mut extra,
            "openai:chat",
            "openai:chat",
            &body,
            &body,
        );
        assert!(extra.get("protocol_adaptation").is_none());
    }

    #[test]
    fn ordinary_providers_do_not_override_stream_event_format() {
        assert_eq!(
            provider_stream_event_api_format_for_provider_type("openai"),
            None
        );
        assert_eq!(
            provider_stream_event_api_format_for_provider_type("anthropic"),
            None
        );
    }

    #[test]
    fn untrusted_tls_forwarding_headers_are_excluded_from_report_context() {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-aether-tls-ja3", "spoofed-ja3".parse().unwrap());
        headers.insert(http::header::USER_AGENT, "test-client".parse().unwrap());

        let untrusted = collect_report_context_original_headers(&headers, false);
        assert!(!untrusted.contains_key("x-aether-tls-ja3"));
        assert_eq!(
            untrusted.get("user-agent").map(String::as_str),
            Some("test-client")
        );

        let trusted = collect_report_context_original_headers(&headers, true);
        assert_eq!(
            trusted.get("x-aether-tls-ja3").map(String::as_str),
            Some("spoofed-ja3")
        );
    }

    #[test]
    fn local_execution_report_context_records_request_origin_and_session_affinity() {
        let auth_context = ExecutionRuntimeAuthContext {
            user_id: "user-1".to_string(),
            api_key_id: "api-key-1".to_string(),
            username: None,
            api_key_name: None,
            balance_remaining: None,
            access_allowed: true,
            api_key_is_standalone: false,
        };
        let mut original_headers = http::HeaderMap::new();
        original_headers.insert(
            crate::constants::TRACE_ID_HEADER,
            "client-correlation-id".parse().unwrap(),
        );
        let provider_request_headers = BTreeMap::new();
        let client_session_affinity = ClientSessionAffinity::new(
            Some("codex".to_string()),
            Some("account=account-1;session=session-1".to_string()),
        );
        let mut routing_policy = aether_routing_core::resolve_routing_policy(
            &aether_routing_core::RoutingGroupConfig {
                billing_multiplier: 0.25,
                default_policy: aether_routing_core::RoutingDefaultPolicy {
                    execution_policy: aether_routing_core::RoutingExecutionPolicy {
                        strict_format_conversion: true,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                ..Default::default()
            },
            aether_routing_core::RoutingPolicyInput {
                group_id: Some("group-1"),
                group_version: Some(7),
                selection_source: "system_default",
                requested_model: "gpt-5",
                resolved_model: "gpt-5",
                api_format: "openai:chat",
                user_id: None,
                api_key_id: None,
                headers: &json!({}),
                body: &json!({}),
                phase: aether_routing_core::RoutingRulePhase::ClientRequest,
            },
        )
        .expect("routing policy should resolve");
        routing_policy.group_name = Some("请求时的分组".to_string());

        let report_context =
            build_local_execution_report_context(LocalExecutionReportContextParts {
                auth_context: &auth_context,
                request_id: "server-request-1",
                candidate_id: "candidate-1",
                attempt_identity: ExecutionAttemptIdentity::new(0, 0),
                model: "gpt-5",
                provider_name: "OpenAI",
                provider_id: "provider-1",
                endpoint_id: "endpoint-1",
                key_id: "key-1",
                key_name: None,
                model_id: None,
                global_model_id: None,
                global_model_name: None,
                provider_api_format: "openai:chat",
                client_api_format: "openai:chat",
                mapped_model: None,
                candidate_group_id: None,
                pool_key_lease: None,
                ranking: None,
                upstream_url: None,
                header_rules: None,
                body_rules: None,
                provider_request_method: None,
                provider_request_headers: Some(&provider_request_headers),
                original_headers: &original_headers,
                request_path: Some("/v1/chat/completions"),
                request_query_string: Some("debug=true&limit=10"),
                request_origin: Some(RequestOrigin {
                    client_ip: Some("203.0.113.8".to_string()),
                    user_agent: Some("Claude-Code/1.0".to_string()),
                    forwarded_headers_trusted: false,
                }),
                original_request_body_json: Some(&json!({"model": "gpt-5"})),
                original_request_body_base64: None,
                client_session_affinity: Some(&client_session_affinity),
                routing_policy: Some(&routing_policy),
                scheduler_affinity_epoch: None,
                sticky_key_attempts: None,
                client_requested_stream: false,
                upstream_is_stream: false,
                has_envelope: false,
                needs_conversion: false,
                extra_fields: Map::from_iter([
                    (
                        "billing_multiplier_snapshot".to_string(),
                        json!({
                            "version": 1, "factors": {"routing_group": 99.0}, "multiplier": 99.0
                        }),
                    ),
                    ("routing_group_billing_multiplier".to_string(), json!(99)),
                    ("routing_group_id".to_string(), json!("forged-group")),
                    ("routing_group_name".to_string(), json!("forged-name")),
                    ("trace_id".to_string(), json!("incorrect-execution-id")),
                ]),
            });

        assert_eq!(report_context["request_id"], "server-request-1");
        assert_eq!(report_context["trace_id"], "client-correlation-id");
        assert_eq!(report_context["routing_group_billing_multiplier"], 0.25);
        assert_eq!(
            report_context["routing_execution_policy"]["strict_format_conversion"],
            true
        );
        assert_eq!(
            report_context["billing_multiplier_snapshot"],
            json!({
                "version": 1, "factors": {"routing_group": 0.25}, "multiplier": 0.25
            })
        );
        assert_eq!(report_context["routing_group_id"], "group-1");
        assert_eq!(report_context["routing_group_name"], "请求时的分组");
        assert_eq!(
            report_context["client_ip"],
            Value::String("203.0.113.8".to_string())
        );
        assert_eq!(
            report_context["user_agent"],
            Value::String("Claude-Code/1.0".to_string())
        );
        assert_eq!(
            report_context["client_session_affinity"],
            json!({
                "client_family": "codex",
                "session_key": "account=account-1;session=session-1"
            })
        );
        assert_eq!(report_context["request_path"], "/v1/chat/completions");
        assert_eq!(report_context["request_query_string"], "limit=10");
        assert_eq!(
            report_context["request_path_and_query"],
            "/v1/chat/completions?limit=10"
        );
    }

    #[test]
    fn local_execution_report_context_treats_stream_generate_content_path_as_client_stream() {
        let auth_context = ExecutionRuntimeAuthContext {
            user_id: "user-1".to_string(),
            api_key_id: "api-key-1".to_string(),
            username: None,
            api_key_name: None,
            balance_remaining: None,
            access_allowed: true,
            api_key_is_standalone: false,
        };
        let original_headers = http::HeaderMap::new();
        let provider_request_headers = BTreeMap::new();

        let report_context =
            build_local_execution_report_context(LocalExecutionReportContextParts {
                auth_context: &auth_context,
                request_id: "trace-1",
                candidate_id: "candidate-1",
                attempt_identity: ExecutionAttemptIdentity::new(0, 0),
                model: "gemini-3.1-flash-image-preview",
                provider_name: "Gemini",
                provider_id: "provider-1",
                endpoint_id: "endpoint-1",
                key_id: "key-1",
                key_name: None,
                model_id: None,
                global_model_id: None,
                global_model_name: None,
                provider_api_format: "gemini:generate_content",
                client_api_format: "gemini:generate_content",
                mapped_model: None,
                candidate_group_id: None,
                pool_key_lease: None,
                ranking: None,
                upstream_url: None,
                header_rules: None,
                body_rules: None,
                provider_request_method: None,
                provider_request_headers: Some(&provider_request_headers),
                original_headers: &original_headers,
                request_path: Some(
                    "/v1beta/models/gemini-3.1-flash-image-preview:streamGenerateContent",
                ),
                request_query_string: Some("key=secret&alt=sse"),
                request_origin: None,
                original_request_body_json: Some(&json!({
                    "contents": [{"role": "user", "parts": [{"text": "hi"}]}]
                })),
                original_request_body_base64: None,
                client_session_affinity: None,
                routing_policy: None,
                scheduler_affinity_epoch: None,
                sticky_key_attempts: None,
                client_requested_stream: false,
                upstream_is_stream: true,
                has_envelope: false,
                needs_conversion: false,
                extra_fields: Map::new(),
            });

        assert_eq!(report_context["client_requested_stream"], true);
        assert_eq!(report_context["request_query_string"], "alt=sse");
        assert_eq!(
            report_context["request_path_and_query"],
            "/v1beta/models/gemini-3.1-flash-image-preview:streamGenerateContent?alt=sse"
        );
    }

    #[test]
    fn local_execution_report_context_records_forwarded_tls_fingerprint() {
        let auth_context = ExecutionRuntimeAuthContext {
            user_id: "user-1".to_string(),
            api_key_id: "api-key-1".to_string(),
            username: None,
            api_key_name: None,
            balance_remaining: None,
            access_allowed: true,
            api_key_is_standalone: false,
        };
        let mut original_headers = http::HeaderMap::new();
        original_headers.insert("x-aether-tls-ja3", "ja3-value".parse().unwrap());
        original_headers.insert("x-aether-tls-ja4", "ja4-value".parse().unwrap());
        original_headers.insert("x-aether-tls-protocol", "TLSv1.3".parse().unwrap());
        let provider_request_headers = BTreeMap::new();

        let report_context =
            build_local_execution_report_context(LocalExecutionReportContextParts {
                auth_context: &auth_context,
                request_id: "trace-1",
                candidate_id: "candidate-1",
                attempt_identity: ExecutionAttemptIdentity::new(0, 0),
                model: "gpt-5",
                provider_name: "OpenAI",
                provider_id: "provider-1",
                endpoint_id: "endpoint-1",
                key_id: "key-1",
                key_name: None,
                model_id: None,
                global_model_id: None,
                global_model_name: None,
                provider_api_format: "openai:chat",
                client_api_format: "openai:chat",
                mapped_model: None,
                candidate_group_id: None,
                pool_key_lease: None,
                ranking: None,
                upstream_url: None,
                header_rules: None,
                body_rules: None,
                provider_request_method: None,
                provider_request_headers: Some(&provider_request_headers),
                original_headers: &original_headers,
                request_path: None,
                request_query_string: None,
                request_origin: Some(RequestOrigin {
                    client_ip: None,
                    user_agent: None,
                    forwarded_headers_trusted: true,
                }),
                original_request_body_json: Some(&json!({"model": "gpt-5"})),
                original_request_body_base64: None,
                client_session_affinity: None,
                routing_policy: None,
                scheduler_affinity_epoch: None,
                sticky_key_attempts: None,
                client_requested_stream: false,
                upstream_is_stream: false,
                has_envelope: false,
                needs_conversion: false,
                extra_fields: Map::new(),
            });

        assert_eq!(
            report_context["tls_fingerprint"]["incoming"],
            json!({
                "source": "forwarded_header",
                "ja3": "ja3-value",
                "ja4": "ja4-value",
                "protocol": "TLSv1.3"
            })
        );
    }

    #[test]
    fn marks_chat_pii_redaction_only_when_content_was_replaced() {
        let (parts, _) = http::Request::new(()).into_parts();
        let mut extra_fields = Map::new();
        super::mark_chat_pii_redaction(&mut extra_fields, &parts, false);
        assert!(extra_fields.is_empty(), "未命中不得写入脱敏标记");

        let mut extra_fields = Map::new();
        super::mark_chat_pii_redaction(&mut extra_fields, &parts, true);
        assert_eq!(
            extra_fields.get(super::CHAT_PII_REDACTION_METADATA_KEY),
            Some(&Value::Bool(true))
        );

        // Responses WebSocket 在规划前完成脱敏，事实只能靠扩展带进 planner。
        let (mut ws_parts, _) = http::Request::new(()).into_parts();
        ws_parts
            .extensions
            .insert(crate::privacy::ChatPiiRedactionTurnMarker);
        let mut extra_fields = Map::new();
        super::mark_chat_pii_redaction(&mut extra_fields, &ws_parts, false);
        assert_eq!(
            extra_fields.get(super::CHAT_PII_REDACTION_METADATA_KEY),
            Some(&Value::Bool(true))
        );
    }
}

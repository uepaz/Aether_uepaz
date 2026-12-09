use std::collections::BTreeMap;

use axum::body::Body;
use axum::http::{Response, StatusCode};
use serde_json::Value;

pub(crate) use crate::ai_serving::api::{
    normalize_provider_private_response_value as unwrap_local_finalize_response_value,
    provider_private_response_allows_sync_finalize as local_finalize_allows_envelope,
};
use crate::ai_serving::{
    build_generated_tool_call_id,
    build_local_success_background_report as build_local_success_background_report_impl,
    build_local_success_conversion_background_report as build_local_success_conversion_background_report_impl,
    canonicalize_tool_arguments,
    prepare_local_success_response_parts as prepare_local_success_response_parts_impl,
    GatewayControlDecision, LocalSyncReportParts,
};
use crate::api::response::build_client_response_from_parts;
use crate::{usage::GatewaySyncReportRequest, GatewayError};

pub(crate) struct LocalCoreSyncFinalizeOutcome {
    pub(crate) response: Response<Body>,
    pub(crate) background_report: Option<GatewaySyncReportRequest>,
}

/// Repeated terminal reports retain the greatest observed count, not its sum.
pub(crate) fn merge_response_adaptation_report(context: &mut Option<Value>, report: Option<Value>) {
    let Some(report) = report.filter(|report| report["schema_version"].as_u64() == Some(1)) else {
        return;
    };
    let mut counts = BTreeMap::<String, u64>::new();
    for source in [
        context
            .as_ref()
            .and_then(|context| context.pointer("/protocol_adaptation/response")),
        Some(&report),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(actions) = source.get("actions").and_then(Value::as_array) {
            for action in actions.iter().take(16) {
                let Some(
                    rule @ ("glm_flash_tool_args_cr"
                    | "refusal_as_text"
                    | "json_fence_removed"
                    | "gemini_free_object_restored"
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
                    .entry(rule.to_string())
                    .and_modify(|current| *current = (*current).max(count))
                    .or_insert(count);
            }
        }
    }
    if counts.is_empty() {
        return;
    }
    let Some(context) = context
        .get_or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
    else {
        return;
    };
    let Some(adaptation) = context
        .entry("protocol_adaptation")
        .or_insert_with(|| serde_json::json!({"schema_version":1}))
        .as_object_mut()
    else {
        return;
    };
    adaptation.insert(
        "response".into(),
        serde_json::json!({"schema_version":1, "actions":counts.into_iter().map(|(rule,count)| {
        serde_json::json!({"lossy":matches!(rule.as_str(), "glm_flash_tool_args_cr" | "refusal_as_text"), "rule":rule, "count":count})
    }).collect::<Vec<_>>()}),
    );
}

pub(crate) fn build_local_conversion_failure_outcome(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
    provider_body_json: Option<Value>,
) -> Result<LocalCoreSyncFinalizeOutcome, GatewayError> {
    use crate::ai_serving::api::{
        build_core_error_body_for_client_format, core_error_background_report_kind,
        core_error_default_client_api_format, LocalCoreSyncErrorKind,
    };
    let context = payload.report_context.as_ref();
    let client_format = context
        .and_then(|ctx| ctx["client_api_format"].as_str())
        .or_else(|| core_error_default_client_api_format(&payload.report_kind))
        .unwrap_or_default();
    let provider_format = context
        .and_then(|ctx| ctx["provider_api_format"].as_str())
        .unwrap_or(client_format);
    let status = StatusCode::BAD_GATEWAY.as_u16();
    let message = format!(
        "Provider returned HTTP {} but its {provider_format} response could not be converted to {client_format}.",
        payload.status_code
    );
    let mut client_body = build_core_error_body_for_client_format(
        client_format,
        &message,
        Some("response_conversion_failed"),
        LocalCoreSyncErrorKind::ServerError,
    )
    .unwrap_or_else(|| {
        serde_json::json!({
            "error": { "type": "server_error", "code": "response_conversion_failed", "message": message }
        })
    });
    if crate::ai_serving::normalize_api_format_alias(client_format) == "gemini:generate_content" {
        client_body["error"]["code"] = status.into();
    }
    let (body, headers) = prepare_local_success_response_parts_impl(&payload.headers, &client_body)
        .map_err(|err| GatewayError::Internal(err.to_string()))?;
    let report = core_error_background_report_kind(&payload.report_kind).map(|kind| {
        let mut report_context = crate::usage::reporting::failure::with_analytics_failure(
            context,
            "gateway",
            "finalize",
            "response_conversion_failed",
        );
        if let Some(object) = report_context.as_mut().and_then(Value::as_object_mut) {
            let upstream = object
                .entry("upstream_response")
                .or_insert_with(|| serde_json::json!({}));
            if let Some(upstream) = upstream.as_object_mut() {
                upstream.insert("status_code".to_string(), payload.status_code.into());
            }
            object.insert("client_response_status_code".to_string(), status.into());
            object.insert(
                "client_response_headers".to_string(),
                serde_json::json!(headers),
            );
        }
        let (body_json, body_base64) = match provider_body_json {
            Some(body) => (Some(body), None),
            None => (payload.body_json.clone(), payload.body_base64.clone()),
        };
        GatewaySyncReportRequest {
            trace_id: payload.trace_id.clone(),
            report_kind: kind.to_string(),
            report_context,
            status_code: status,
            headers: payload.headers.clone(),
            body_json,
            client_body_json: Some(client_body),
            body_base64,
            telemetry: payload.telemetry.clone(),
        }
    });
    tracing::warn!(
        event_name = "local_core_finalize_cross_format_success_unconverted",
        log_type = "event",
        trace_id = %trace_id,
        report_kind = %payload.report_kind,
        status_code = payload.status_code,
        client_api_format = %client_format,
        provider_api_format = %provider_format,
        "gateway could not convert a successful provider response to the client format"
    );
    build_local_finalize_outcome_with_report(trace_id, decision, status, body, headers, report)
}

fn surface_report_parts_from_gateway(payload: &GatewaySyncReportRequest) -> LocalSyncReportParts {
    LocalSyncReportParts {
        trace_id: payload.trace_id.clone(),
        report_kind: payload.report_kind.clone(),
        report_context: payload.report_context.clone(),
        status_code: payload.status_code,
        headers: payload.headers.clone(),
        body_json: payload.body_json.clone(),
        client_body_json: payload.client_body_json.clone(),
        body_base64: payload.body_base64.clone(),
    }
}

fn gateway_report_from_surface(
    source: &GatewaySyncReportRequest,
    mut report: LocalSyncReportParts,
) -> GatewaySyncReportRequest {
    if (200..300).contains(&report.status_code) {
        if let (Some(context), Some(provider), Some(client)) = (
            report.report_context.as_ref(),
            report.body_json.as_ref(),
            report.client_body_json.as_ref(),
        ) {
            let observed = context.get("provider_api_format").and_then(Value::as_str)
                .zip(context.get("client_api_format").and_then(Value::as_str))
                .and_then(|(source, target)| {
                    if crate::ai_serving::normalize_api_format_alias(source) == "claude:messages"
                        && crate::ai_serving::normalize_api_format_alias(target)
                            == "claude:messages"
                    {
                        return crate::ai_serving::provider_compat::thinking_signature::response_adaptation_report(provider, client);
                    }
                    crate::ai_serving::response_adaptation_report_for_converted_body(
                        source,
                        target,
                        provider,
                        client,
                        &crate::ai_serving::FormatContext::default()
                            .with_report_context(context.clone()),
                    )
                });
            merge_response_adaptation_report(&mut report.report_context, observed);
        }
    }
    GatewaySyncReportRequest {
        trace_id: report.trace_id,
        report_kind: report.report_kind,
        report_context: report.report_context,
        status_code: report.status_code,
        headers: report.headers,
        body_json: report.body_json,
        client_body_json: report.client_body_json,
        body_base64: report.body_base64,
        telemetry: source.telemetry.clone(),
    }
}

#[cfg(test)]
mod native_adaptation_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn round13_refusal_projection_report_survives_merge_and_metadata_sanitization() {
        let mut context = Some(
            json!({"protocol_adaptation":{"schema_version":1,"response":{"schema_version":1,"actions":[
                {"rule":"refusal_as_text","count":1,"lossy":false,"text":"private refusal"}
            ]}}}),
        );
        let report = json!({"schema_version":1,"actions":[
            {"rule":"refusal_as_text","count":2,"lossy":false,"text":"private refusal"},
            {"rule":"refusal_as_text","count":1},
            {"rule":"refusal_as_text","count":999999},
            {"rule":"invented","count":1}
        ]});
        for _ in 0..2 {
            merge_response_adaptation_report(&mut context, Some(report.clone()));
        }
        let expected = json!([{"rule":"refusal_as_text","count":2,"lossy":true}]);
        assert_eq!(
            context.as_ref().unwrap()["protocol_adaptation"]["response"]["actions"],
            expected
        );
        let sanitized =
            aether_data_contracts::repository::usage::sanitize_usage_request_metadata(context)
                .unwrap();
        assert_eq!(
            sanitized["protocol_adaptation"]["response"]["actions"],
            expected
        );
        assert!(!sanitized.to_string().contains("private refusal"));
    }

    #[test]
    fn native_thinking_shape_report_is_nonlossy_and_only_records_exact_repairs() {
        let original = json!({"type":"message","content":[{"type":"thinking","thinking":"synthetic"}],"usage":{"input_tokens":7,"output_tokens":3}});
        let mut patched = original.clone();
        patched["content"][0]["signature"] = json!("");
        let source: GatewaySyncReportRequest = serde_json::from_value(json!({
            "trace_id":"native-report","report_kind":"local_claude_sync",
            "status_code":200,"headers":{},
            "report_context":{"provider_api_format":"claude:messages","client_api_format":"claude:messages","reasoning_carry_scope":"private"},
            "body_json":original,"client_body_json":patched
        })).unwrap();
        let reported =
            gateway_report_from_surface(&source, surface_report_parts_from_gateway(&source));
        let metadata = aether_data_contracts::repository::usage::sanitize_usage_request_metadata(
            reported.report_context,
        )
        .unwrap();
        assert_eq!(
            metadata["protocol_adaptation"]["response"]["actions"],
            json!([{"rule":"thinking_signature_shape","count":1,"lossy":false}])
        );
        assert!(metadata.get("reasoning_carry_scope").is_none());
        for status in [200, 500] {
            let mut unmatched = source.clone();
            unmatched.status_code = status;
            if status == 200 {
                unmatched.client_body_json.as_mut().unwrap()["content"][0]["thinking"] =
                    json!("different");
            }
            let reported = gateway_report_from_surface(
                &unmatched,
                surface_report_parts_from_gateway(&unmatched),
            );
            assert!(reported
                .report_context
                .unwrap()
                .get("protocol_adaptation")
                .is_none());
        }
    }
}

pub(crate) fn build_local_success_outcome(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
    body_json: Value,
) -> Result<LocalCoreSyncFinalizeOutcome, GatewayError> {
    let report_headers = payload.headers.clone();
    let (body_bytes, response_headers) =
        prepare_local_success_response_parts_impl(&payload.headers, &body_json)
            .map_err(|err| GatewayError::Internal(err.to_string()))?;
    let surface_payload = surface_report_parts_from_gateway(payload);
    let background_report =
        build_local_success_background_report_impl(&surface_payload, body_json, report_headers)
            .map(|report| gateway_report_from_surface(payload, report));
    build_local_finalize_outcome_with_report(
        trace_id,
        decision,
        payload.status_code,
        body_bytes,
        response_headers,
        background_report,
    )
}

fn build_local_finalize_outcome_with_report(
    trace_id: &str,
    decision: &GatewayControlDecision,
    status_code: u16,
    body_bytes: Vec<u8>,
    headers: BTreeMap<String, String>,
    background_report: Option<GatewaySyncReportRequest>,
) -> Result<LocalCoreSyncFinalizeOutcome, GatewayError> {
    let response = build_client_response_from_parts(
        status_code,
        &headers,
        Body::from(body_bytes),
        trace_id,
        Some(decision),
    )?;
    Ok(LocalCoreSyncFinalizeOutcome {
        response,
        background_report,
    })
}

pub(crate) fn build_local_success_outcome_with_conversion_report(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
    client_body_json: Value,
    provider_body_json: Value,
) -> Result<LocalCoreSyncFinalizeOutcome, GatewayError> {
    let (body_bytes, response_headers) =
        prepare_local_success_response_parts_impl(&payload.headers, &client_body_json)
            .map_err(|err| GatewayError::Internal(err.to_string()))?;
    let surface_payload = surface_report_parts_from_gateway(payload);
    let report_payload = build_local_success_conversion_background_report_impl(
        &surface_payload,
        client_body_json,
        provider_body_json,
    )
    .map(|report| gateway_report_from_surface(payload, report));

    build_local_finalize_outcome_with_report(
        trace_id,
        decision,
        payload.status_code,
        body_bytes,
        response_headers,
        report_payload,
    )
}

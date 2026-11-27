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
    report: LocalSyncReportParts,
) -> GatewaySyncReportRequest {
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

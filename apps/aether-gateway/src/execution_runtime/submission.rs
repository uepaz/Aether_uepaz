use crate::ai_serving::api::build_core_error_body_for_client_format_with_status;
use crate::ai_serving::api::{
    build_core_error_body_for_client_format, build_local_conversion_failure_outcome,
    core_error_background_report_kind, core_error_default_client_api_format,
    core_success_background_report_kind, is_core_error_finalize_kind,
    maybe_build_sync_finalize_outcome,
    normalize_provider_private_response_value as unwrap_local_finalize_response_value,
    LocalCoreSyncErrorKind,
};
use crate::api::response::build_client_response_from_parts;
use crate::control::GatewayControlDecision;
use crate::usage::spawn_sync_report;
use crate::{usage::GatewaySyncReportRequest, AppState, GatewayError};
use aether_usage_runtime::decode_internal_report_body_base64;
use axum::body::Body;
use axum::http::{Response, StatusCode};
use tracing::warn;

#[derive(Clone, Debug)]
struct LocalSyncErrorDetails {
    message: String,
    code: Option<String>,
    kind: LocalCoreSyncErrorKind,
    status_code: u16,
}

pub(super) fn maybe_build_local_core_error_response(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
) -> Result<Option<Response<Body>>, GatewayError> {
    if !is_core_error_finalize_kind(payload.report_kind.as_str()) {
        return Ok(None);
    }

    let Some(response_body_json) = resolve_local_core_error_response_body_json(payload)? else {
        return Ok(None);
    };
    let status_source_json = resolve_local_sync_source_body_json(payload)?;
    if payload.status_code < 400
        && !has_nested_error(&response_body_json)
        && !status_source_json.as_ref().is_some_and(has_nested_error)
    {
        return Ok(None);
    }

    let mut response_headers = payload.headers.clone();
    response_headers.remove("content-encoding");
    response_headers.remove("content-length");
    response_headers.insert("content-type".to_string(), "application/json".to_string());

    let body_bytes = serde_json::to_vec(&response_body_json)
        .map_err(|err| GatewayError::Internal(err.to_string()))?;
    response_headers.insert("content-length".to_string(), body_bytes.len().to_string());

    Ok(Some(build_client_response_from_parts(
        status_source_json
            .as_ref()
            .map_or(payload.status_code, |body_json| {
                resolve_local_sync_error_status_code(payload.status_code, body_json)
            }),
        &response_headers,
        Body::from(body_bytes),
        trace_id,
        Some(decision),
    )?))
}

/// A retry-budget fallback must be client-shaped without submitting the attempt again.
pub(super) fn build_protocol_repair_fallback_response(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
    raw_body: &[u8],
    request_id: &str,
    candidate_id: Option<&str>,
) -> Result<Response<Body>, GatewayError> {
    let response = match maybe_build_local_core_error_response(trace_id, decision, payload)? {
        Some(response) => response,
        None => build_client_response_from_parts(
            payload.status_code,
            &payload.headers,
            Body::from(raw_body.to_vec()),
            trace_id,
            Some(decision),
        )?,
    };
    crate::api::response::attach_control_metadata_headers(response, Some(request_id), candidate_id)
}

fn maybe_resolve_local_sync_response_body_json(
    payload: &GatewaySyncReportRequest,
) -> Result<Option<serde_json::Value>, GatewayError> {
    if let Some(client_body_json) = payload.client_body_json.clone() {
        return Ok(Some(client_body_json));
    }

    if is_core_error_finalize_kind(payload.report_kind.as_str()) {
        if let Some(converted) = resolve_local_core_error_response_body_json(payload)? {
            return Ok(Some(converted));
        }
    }

    resolve_local_sync_source_body_json(payload)
}

fn build_local_sync_response_from_json(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
    body_json: serde_json::Value,
) -> Result<Response<Body>, GatewayError> {
    let body_has_error = has_nested_error(&body_json);
    let status_code = if body_has_error
        || (payload.status_code >= 400 && is_core_error_finalize_kind(payload.report_kind.as_str()))
    {
        resolve_local_sync_error_status_code(payload.status_code, &body_json)
    } else {
        payload.status_code
    };

    let mut response_headers = payload.headers.clone();
    response_headers.remove("content-encoding");
    response_headers.remove("content-length");
    response_headers.insert("content-type".to_string(), "application/json".to_string());

    let body_bytes =
        serde_json::to_vec(&body_json).map_err(|err| GatewayError::Internal(err.to_string()))?;
    response_headers.insert("content-length".to_string(), body_bytes.len().to_string());

    build_client_response_from_parts(
        status_code,
        &response_headers,
        Body::from(body_bytes),
        trace_id,
        Some(decision),
    )
}

fn build_local_sync_response_from_bytes(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
    body_bytes: Vec<u8>,
) -> Result<Response<Body>, GatewayError> {
    let mut response_headers = payload.headers.clone();
    response_headers.remove("content-length");
    if body_bytes.is_empty() {
        response_headers.remove("content-encoding");
    }
    response_headers.insert("content-length".to_string(), body_bytes.len().to_string());

    build_client_response_from_parts(
        payload.status_code,
        &response_headers,
        Body::from(body_bytes),
        trace_id,
        Some(decision),
    )
}

fn build_local_core_sync_finalize_fallback_response(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
) -> Result<Response<Body>, GatewayError> {
    if let Some(body_json) = maybe_resolve_local_sync_response_body_json(payload)? {
        return build_local_sync_response_from_json(trace_id, decision, payload, body_json);
    }

    if let Some(body_base64) = payload.body_base64.as_ref() {
        let body_bytes =
            decode_internal_report_body_base64(body_base64).map_err(GatewayError::Internal)?;
        return build_local_sync_response_from_bytes(trace_id, decision, payload, body_bytes);
    }

    build_local_sync_response_from_bytes(trace_id, decision, payload, Vec::new())
}

fn maybe_build_invalid_provider_success_finalize_response(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
) -> Result<Option<Response<Body>>, GatewayError> {
    if !local_core_sync_finalize_has_invalid_provider_success(payload)? {
        return Ok(None);
    }

    let client_api_format = resolve_local_sync_client_api_format(payload);
    let message = "Provider returned HTTP 200 but the Gemini response did not contain visible model output; refusing to finalize it as a successful response.";
    let body_json = build_core_error_body_for_client_format(
        &client_api_format,
        message,
        Some("invalid_provider_success_response"),
        LocalCoreSyncErrorKind::ServerError,
    )
    .unwrap_or_else(|| {
        serde_json::json!({
            "error": {
                "message": message,
                "type": "server_error",
                "code": "invalid_provider_success_response"
            }
        })
    });

    let mut response_headers = payload.headers.clone();
    response_headers.remove("content-encoding");
    response_headers.remove("content-length");
    response_headers.insert("content-type".to_string(), "application/json".to_string());
    let body_bytes =
        serde_json::to_vec(&body_json).map_err(|err| GatewayError::Internal(err.to_string()))?;
    response_headers.insert("content-length".to_string(), body_bytes.len().to_string());

    Ok(Some(build_client_response_from_parts(
        StatusCode::BAD_GATEWAY.as_u16(),
        &response_headers,
        Body::from(body_bytes),
        trace_id,
        Some(decision),
    )?))
}

fn local_sync_needs_conversion(payload: &GatewaySyncReportRequest) -> bool {
    payload
        .report_context
        .as_ref()
        .and_then(|value| value.get("needs_conversion"))
        .and_then(|value| value.as_bool())
        .unwrap_or(false)
}

fn local_core_sync_finalize_has_invalid_provider_success(
    payload: &GatewaySyncReportRequest,
) -> Result<bool, GatewayError> {
    if payload.status_code >= 400 || !is_core_error_finalize_kind(payload.report_kind.as_str()) {
        return Ok(false);
    }
    let provider_api_format = resolve_local_sync_provider_api_format(payload);
    if crate::ai_serving::normalize_api_format_alias(&provider_api_format)
        != "gemini:generate_content"
    {
        return Ok(false);
    }
    let Some(body_json) = resolve_local_sync_source_body_json(payload)? else {
        return Ok(false);
    };
    if has_nested_error(&body_json) {
        return Ok(false);
    }
    Ok(!crate::ai_serving::gemini_generate_content_response_has_visible_output(&body_json))
}

pub(crate) fn build_best_effort_local_core_error_body(
    payload: &GatewaySyncReportRequest,
    body_json: &serde_json::Value,
) -> Result<Option<serde_json::Value>, GatewayError> {
    let default_api_format = core_error_default_client_api_format(payload.report_kind.as_str())
        .unwrap_or_default()
        .to_string();
    let client_api_format = payload
        .report_context
        .as_ref()
        .and_then(|value| value.get("client_api_format"))
        .and_then(|value| value.as_str())
        .unwrap_or(default_api_format.as_str())
        .trim()
        .to_ascii_lowercase();
    let provider_api_format = payload
        .report_context
        .as_ref()
        .and_then(|value| value.get("provider_api_format"))
        .and_then(|value| value.as_str())
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_else(|| client_api_format.clone());

    if client_api_format.is_empty() {
        return Ok(None);
    }
    if client_api_format == provider_api_format {
        return Ok(Some(body_json.clone()));
    }

    let details = extract_local_sync_error_details(payload.status_code, body_json);
    Ok(build_core_error_body_for_client_format_with_status(
        &client_api_format,
        &details.message,
        details.code.as_deref(),
        details.kind,
        Some(details.status_code),
    ))
}

pub(crate) fn resolve_local_core_error_response_body_json(
    payload: &GatewaySyncReportRequest,
) -> Result<Option<serde_json::Value>, GatewayError> {
    if !is_core_error_finalize_kind(payload.report_kind.as_str()) {
        return Ok(None);
    }

    if let Some(client_body_json) = payload.client_body_json.clone() {
        return Ok(Some(client_body_json));
    }

    if let Some(body_json) = resolve_local_sync_source_body_json(payload)? {
        if let Some(converted) = build_best_effort_local_core_error_body(payload, &body_json)? {
            return Ok(Some(converted));
        }
        return Ok(Some(body_json));
    }

    // A 2xx cross-format body that is not JSON (e.g. an aggregated SSE capture)
    // carries no upstream error; wrapping it as one would ship raw provider
    // bytes to the client under the success status.
    if payload.status_code < 400 && local_sync_needs_conversion(payload) {
        return Ok(None);
    }
    let Some(body_text) = decode_local_sync_body_text(payload)? else {
        return Ok(None);
    };
    let client_api_format = resolve_local_sync_client_api_format(payload);
    if client_api_format.is_empty() {
        return Ok(None);
    }

    let kind =
        classify_local_sync_error_kind(payload.status_code, None, None, None, body_text.as_str());
    Ok(build_core_error_body_for_client_format_with_status(
        &client_api_format,
        body_text.as_str(),
        None,
        kind,
        Some(payload.status_code),
    ))
}

fn resolve_local_sync_source_body_json(
    payload: &GatewaySyncReportRequest,
) -> Result<Option<serde_json::Value>, GatewayError> {
    let body_json = if let Some(body_json) = payload.body_json.clone() {
        body_json
    } else if let Some(body_base64) = payload.body_base64.as_deref() {
        let body_bytes =
            decode_internal_report_body_base64(body_base64).map_err(GatewayError::Internal)?;
        let stripped = strip_utf8_bom_and_ws(&body_bytes);
        let Ok(body_json) = serde_json::from_slice::<serde_json::Value>(stripped) else {
            return Ok(None);
        };
        body_json
    } else {
        return Ok(None);
    };

    if let Some(report_context) = payload.report_context.as_ref() {
        if let Some(unwrapped) =
            unwrap_local_finalize_response_value(body_json.clone(), report_context)
        {
            return Ok(Some(unwrapped));
        }
    }

    Ok(Some(body_json))
}

fn decode_local_sync_body_text(
    payload: &GatewaySyncReportRequest,
) -> Result<Option<String>, GatewayError> {
    let Some(body_base64) = payload.body_base64.as_deref() else {
        return Ok(None);
    };
    let body_bytes =
        decode_internal_report_body_base64(body_base64).map_err(GatewayError::Internal)?;
    let stripped = strip_utf8_bom_and_ws(&body_bytes);
    let body_text = String::from_utf8_lossy(stripped).trim().to_string();
    if body_text.is_empty() {
        return Ok(None);
    }
    Ok(Some(body_text))
}

fn resolve_local_sync_client_api_format(payload: &GatewaySyncReportRequest) -> String {
    let default_api_format = core_error_default_client_api_format(payload.report_kind.as_str())
        .unwrap_or_default()
        .to_string();
    payload
        .report_context
        .as_ref()
        .and_then(|value| value.get("client_api_format"))
        .and_then(|value| value.as_str())
        .unwrap_or(default_api_format.as_str())
        .trim()
        .to_ascii_lowercase()
}

fn resolve_local_sync_provider_api_format(payload: &GatewaySyncReportRequest) -> String {
    payload
        .report_context
        .as_ref()
        .and_then(|value| value.get("provider_api_format"))
        .and_then(|value| value.as_str())
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_else(|| resolve_local_sync_client_api_format(payload))
}

pub(crate) fn resolve_core_error_background_report_kind(report_kind: &str) -> Option<String> {
    core_error_background_report_kind(report_kind).map(ToOwned::to_owned)
}

#[cfg(test)]
pub(crate) fn resolve_core_success_background_report_kind(report_kind: &str) -> Option<String> {
    core_success_background_report_kind(report_kind).map(ToOwned::to_owned)
}

pub(crate) fn resolve_local_sync_error_status_code(
    status_code: u16,
    body_json: &serde_json::Value,
) -> u16 {
    if (400..600).contains(&status_code) {
        return status_code;
    }

    let body_object = body_json.as_object();
    let error_object = body_object
        .and_then(|object| object.get("error"))
        .and_then(|value| value.as_object());

    let raw_code = first_non_empty_error_text(error_object, body_object, &["code"]);
    let raw_status = first_non_empty_error_text(error_object, body_object, &["status"]);
    for numeric_hint in [raw_code.as_deref(), raw_status.as_deref()]
        .into_iter()
        .flatten()
    {
        if let Ok(number) = numeric_hint.parse::<u16>() {
            if (400..600).contains(&number) {
                return number;
            }
        }
    }

    let raw_type = first_non_empty_error_text(error_object, body_object, &["type", "__type"]);
    let message = first_non_empty_error_text(
        error_object,
        body_object,
        &["message", "detail", "reason", "status", "type", "__type"],
    )
    .unwrap_or_else(|| "HTTP 400".to_string());
    let kind = classify_local_sync_error_kind(
        status_code,
        raw_type.as_deref(),
        raw_status.as_deref(),
        raw_code.as_deref(),
        message.as_str(),
    );
    default_status_code_for_local_sync_error_kind(kind)
}

fn extract_local_sync_error_details(
    status_code: u16,
    body_json: &serde_json::Value,
) -> LocalSyncErrorDetails {
    let resolved_status_code = resolve_local_sync_error_status_code(status_code, body_json);
    let body_object = body_json.as_object();
    let error_object = body_object
        .and_then(|object| object.get("error"))
        .and_then(|value| value.as_object());

    let message = first_non_empty_error_text(
        error_object,
        body_object,
        &["message", "detail", "reason", "status", "type", "__type"],
    )
    .unwrap_or_else(|| format!("HTTP {resolved_status_code}"));
    let code = first_non_empty_error_text(error_object, body_object, &["code", "status"]);
    let raw_type = first_non_empty_error_text(error_object, body_object, &["type", "__type"]);
    let raw_status = first_non_empty_error_text(error_object, body_object, &["status"]);
    let kind = classify_local_sync_error_kind(
        resolved_status_code,
        raw_type.as_deref(),
        raw_status.as_deref(),
        code.as_deref(),
        message.as_str(),
    );

    LocalSyncErrorDetails {
        status_code: resolved_status_code,
        message,
        code,
        kind,
    }
}

fn first_non_empty_error_text(
    error_object: Option<&serde_json::Map<String, serde_json::Value>>,
    body_object: Option<&serde_json::Map<String, serde_json::Value>>,
    keys: &[&str],
) -> Option<String> {
    for object in [error_object, body_object].into_iter().flatten() {
        for key in keys {
            let Some(value) = object.get(*key) else {
                continue;
            };
            match value {
                serde_json::Value::String(text) if !text.trim().is_empty() => {
                    return Some(text.trim().to_string());
                }
                serde_json::Value::Number(number) => return Some(number.to_string()),
                _ => {}
            }
        }
    }
    None
}

fn classify_local_sync_error_kind(
    status_code: u16,
    raw_type: Option<&str>,
    raw_status: Option<&str>,
    raw_code: Option<&str>,
    message: &str,
) -> LocalCoreSyncErrorKind {
    // Explicit protocol names and transport statuses outrank message wording.
    if status_code < 400 {
        if let Some(kind) = [raw_status, raw_type, raw_code]
            .into_iter()
            .flatten()
            .find_map(LocalCoreSyncErrorKind::from_error_name)
        {
            return kind;
        }
    }
    if matches!(status_code, 408 | 409 | 499 | 501 | 502 | 504 | 529) {
        return LocalCoreSyncErrorKind::from_http_status(status_code);
    }
    let mut fingerprint = String::new();
    for segment in [raw_type, raw_status, raw_code, Some(message)] {
        if let Some(segment) = segment.map(str::trim).filter(|value| !value.is_empty()) {
            if !fingerprint.is_empty() {
                fingerprint.push(' ');
            }
            fingerprint.push_str(&segment.to_ascii_lowercase());
        }
    }

    if status_code == 429
        || fingerprint.contains("rate_limit")
        || fingerprint.contains("rate limited")
        || fingerprint.contains("resource_exhausted")
        || fingerprint.contains("throttl")
    {
        return LocalCoreSyncErrorKind::RateLimit;
    }
    if status_code == 413
        || fingerprint.contains("request_too_large")
        || fingerprint.contains("request too large")
        || fingerprint.contains("payload_too_large")
        || fingerprint.contains("payload too large")
        || fingerprint.contains("request entity too large")
    {
        return LocalCoreSyncErrorKind::RequestTooLarge;
    }
    if fingerprint.contains("contextlength")
        || fingerprint.contains("contentlengthexceeded")
        || fingerprint.contains("context window")
        || fingerprint.contains("context length")
        || fingerprint.contains("max_tokens")
        || (fingerprint.contains("context") && fingerprint.contains("token"))
    {
        return LocalCoreSyncErrorKind::ContextLengthExceeded;
    }
    if status_code == 401
        || fingerprint.contains("unauth")
        || fingerprint.contains("authentication")
    {
        return LocalCoreSyncErrorKind::Authentication;
    }
    if status_code == 403 || fingerprint.contains("permission") || fingerprint.contains("forbidden")
    {
        return LocalCoreSyncErrorKind::PermissionDenied;
    }
    if status_code == 404 || fingerprint.contains("not_found") || fingerprint.contains("not found")
    {
        return LocalCoreSyncErrorKind::NotFound;
    }
    if status_code == 503 || fingerprint.contains("overload") || fingerprint.contains("unavailable")
    {
        return LocalCoreSyncErrorKind::Overloaded;
    }
    if (500..600).contains(&status_code)
        || raw_type.is_some_and(|value| {
            ["server_error", "internal_error", "api_error"]
                .iter()
                .any(|kind| value.trim().eq_ignore_ascii_case(kind))
        })
    {
        return LocalCoreSyncErrorKind::ServerError;
    }
    LocalCoreSyncErrorKind::InvalidRequest
}

fn default_status_code_for_local_sync_error_kind(kind: LocalCoreSyncErrorKind) -> u16 {
    kind.default_http_status()
}

pub(crate) fn strip_utf8_bom_and_ws(mut body: &[u8]) -> &[u8] {
    loop {
        while let Some(first) = body.first() {
            if first.is_ascii_whitespace() {
                body = &body[1..];
            } else {
                break;
            }
        }
        if body.starts_with(&[0xEF, 0xBB, 0xBF]) {
            body = &body[3..];
        } else {
            break;
        }
    }
    body
}

pub(crate) fn has_nested_error(value: &serde_json::Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };

    if object.get("error").is_some_and(|error| !error.is_null()) {
        return true;
    }
    if object
        .get("type")
        .and_then(|value| value.as_str())
        .is_some_and(|value| value == "error")
    {
        return true;
    }

    object
        .get("chunks")
        .and_then(|value| value.as_array())
        .is_some_and(|chunks| {
            chunks.iter().any(|chunk| {
                chunk.as_object().is_some_and(|chunk_object| {
                    chunk_object
                        .get("error")
                        .is_some_and(|error| !error.is_null())
                        || chunk_object
                            .get("type")
                            .and_then(|value| value.as_str())
                            .is_some_and(|value| value == "error")
                })
            })
        })
}

pub(crate) async fn submit_local_core_error_or_sync_finalize(
    state: &AppState,
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: GatewaySyncReportRequest,
) -> Result<Response<Body>, GatewayError> {
    let outcome = build_local_core_error_or_sync_finalize_outcome(trace_id, decision, &payload)?;
    if let Some(report) = outcome.background_report {
        spawn_sync_report(state.clone(), report);
    }
    Ok(outcome.response)
}

/// Prepare the response and its final usage/report status together, before any
/// terminal accounting or background effects are submitted.
pub(super) fn build_local_core_error_or_sync_finalize_outcome(
    trace_id: &str,
    decision: &GatewayControlDecision,
    payload: &GatewaySyncReportRequest,
) -> Result<crate::ai_serving::api::LocalCoreSyncFinalizeOutcome, GatewayError> {
    if let Some(outcome) = maybe_build_sync_finalize_outcome(trace_id, decision, payload)? {
        return Ok(outcome);
    }
    let response = if let Some(response) =
        maybe_build_invalid_provider_success_finalize_response(trace_id, decision, payload)?
    {
        response
    } else if let Some(response) =
        maybe_build_local_core_error_response(trace_id, decision, payload)?
    {
        response
    } else if payload.status_code < 400
        && local_sync_needs_conversion(payload)
        && is_core_error_finalize_kind(&payload.report_kind)
    {
        return build_local_conversion_failure_outcome(trace_id, decision, payload, None);
    } else {
        warn!(
            event_name = "local_core_finalize_fallback_raw_response_body",
            log_type = "event",
            trace_id = %trace_id,
            report_kind = %payload.report_kind,
            status_code = payload.status_code,
            client_api_format = payload.report_context.as_ref().and_then(|value| value.get("client_api_format")).and_then(|value| value.as_str()).unwrap_or(""),
            provider_api_format = payload.report_context.as_ref().and_then(|value| value.get("provider_api_format")).and_then(|value| value.as_str()).unwrap_or(""),
            envelope_name = payload.report_context.as_ref().and_then(|value| value.get("envelope_name")).and_then(|value| value.as_str()).unwrap_or(""),
            needs_conversion = payload.report_context.as_ref().and_then(|value| value.get("needs_conversion")).and_then(|value| value.as_bool()).unwrap_or(false),
            "gateway local core finalize fell back to raw response body"
        );
        build_local_core_sync_finalize_fallback_response(trace_id, decision, payload)?
    };

    let response_status = response.status();
    let mut background_report = if response_status.is_success() {
        if let Some(success_report_kind) =
            core_success_background_report_kind(payload.report_kind.as_str())
        {
            let mut report_payload = payload.clone();
            report_payload.report_kind = success_report_kind.to_string();
            report_payload.status_code = response_status.as_u16();
            Some(report_payload)
        } else {
            warn!(
                event_name = "local_core_finalize_missing_success_report_mapping",
                log_type = "event",
                trace_id = %trace_id,
                report_kind = %payload.report_kind,
                "gateway built local core finalize success response without background success report mapping"
            );
            None
        }
    } else if let Some(error_report_kind) =
        resolve_core_error_background_report_kind(payload.report_kind.as_str())
    {
        let mut report_payload = payload.clone();
        report_payload.report_kind = error_report_kind;
        report_payload.status_code = response_status.as_u16();
        Some(report_payload)
    } else {
        warn!(
            event_name = "local_core_finalize_missing_error_report_mapping",
            log_type = "event",
            trace_id = %trace_id,
            report_kind = %payload.report_kind,
            "gateway built local core finalize response without background error report mapping"
        );
        None
    };

    if let Some(report) = background_report.as_mut() {
        let context = report
            .report_context
            .get_or_insert_with(|| serde_json::json!({}));
        if !context.is_object() {
            *context = serde_json::json!({});
        }
        if let Some(context) = context.as_object_mut() {
            // Stream failures can already carry a client-facing payload status.
            // Keep their original upstream evidence, and do not invent a response
            // status when the transport failed before receiving one.
            if context
                .get("transport_error")
                .and_then(serde_json::Value::as_bool)
                != Some(true)
            {
                let upstream = context
                    .entry("upstream_response")
                    .or_insert_with(|| serde_json::json!({}));
                if let Some(upstream) = upstream.as_object_mut() {
                    upstream
                        .entry("status_code")
                        .or_insert_with(|| payload.status_code.into());
                }
            }
            context.insert(
                "client_response_status_code".into(),
                response_status.as_u16().into(),
            );
        }
    }
    Ok(crate::ai_serving::api::LocalCoreSyncFinalizeOutcome {
        response,
        background_report,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn success_http_status_does_not_misclassify_explicit_server_errors_as_bad_requests() {
        for error_type in ["server_error", "internal_error", "api_error"] {
            let body = serde_json::json!({ "error": { "type": error_type, "message": "failed" } });
            assert_eq!(super::resolve_local_sync_error_status_code(200, &body), 500);
        }
    }
    use axum::body::to_bytes;
    use serde_json::json;

    use super::{
        build_protocol_repair_fallback_response, maybe_build_local_core_error_response,
        submit_local_core_error_or_sync_finalize,
    };
    use crate::control::GatewayControlDecision;
    use crate::usage::GatewaySyncReportRequest;
    use crate::AppState;

    fn test_decision() -> GatewayControlDecision {
        GatewayControlDecision::synthetic(
            "/v1/chat/completions",
            Some("ai_public".to_string()),
            Some("openai".to_string()),
            Some("chat".to_string()),
            Some("openai:chat".to_string()),
        )
        .with_execution_runtime_candidate(true)
    }

    fn core_finalize_payload(
        report_kind: &str,
        client_api_format: &str,
        provider_api_format: &str,
        status_code: u16,
        body_json: serde_json::Value,
    ) -> GatewaySyncReportRequest {
        GatewaySyncReportRequest {
            trace_id: "trace-core-error-status-123".to_string(),
            report_kind: report_kind.to_string(),
            report_context: Some(json!({
                "client_api_format": client_api_format,
                "provider_api_format": provider_api_format,
            })),
            status_code,
            headers: Default::default(),
            body_json: Some(body_json),
            client_body_json: None,
            body_base64: None,
            telemetry: None,
        }
    }

    #[tokio::test]
    async fn finalized_semantic_error_report_seeds_client_status_and_preserves_upstream_evidence() {
        for provider in ["openai:chat", "claude:messages"] {
            for (status, name) in [
                (504, "DEADLINE_EXCEEDED"),
                (409, "ABORTED"),
                (499, "CANCELLED"),
                (501, "UNIMPLEMENTED"),
            ] {
                for numeric_code in [false, true] {
                    let mut body = json!({"error":{"type":"server_error","status":name,"message":"synthetic failure"}});
                    if numeric_code {
                        body["error"]["code"] = json!(status);
                    }
                    let mut payload = core_finalize_payload(
                        "gemini_chat_sync_finalize",
                        "gemini:generate_content",
                        provider,
                        200,
                        body,
                    );
                    payload
                        .headers
                        .insert("content-type".into(), "application/json".into());
                    payload
                        .headers
                        .insert("x-provider-probe".into(), "kept".into());
                    // The captured bytes and parsed JSON describe the same real response.
                    payload.report_context.as_mut().unwrap()["needs_conversion"] = json!(true);
                    payload.body_base64 = Some(base64::Engine::encode(
                        &base64::engine::general_purpose::STANDARD,
                        serde_json::to_vec(payload.body_json.as_ref().unwrap()).unwrap(),
                    ));
                    payload.telemetry = Some(aether_contracts::ExecutionTelemetry {
                        ttfb_ms: Some(7),
                        elapsed_ms: Some(19),
                        upstream_bytes: Some(123),
                    });
                    payload.report_context.as_mut().unwrap()["upstream_response"] = json!({
                        "headers":{"x-provider-probe":"kept"}, "body":{"preserved":"evidence"},
                    });
                    let outcome = super::build_local_core_error_or_sync_finalize_outcome(
                        "trace-semantic-error",
                        &test_decision(),
                        &payload,
                    )
                    .unwrap();
                    assert_eq!(outcome.response.status().as_u16(), status);
                    let report = outcome
                        .background_report
                        .expect("final report must be prepared before terminal usage");
                    assert_eq!(report.report_kind, "gemini_chat_sync_error");
                    assert_eq!(report.status_code, status);
                    assert_eq!(report.body_json, payload.body_json);
                    assert_eq!(report.body_base64, payload.body_base64);
                    assert_eq!(report.headers, payload.headers);
                    assert_eq!(report.telemetry, payload.telemetry);
                    let context = report.report_context.as_ref().unwrap();
                    assert_eq!(context["upstream_response"]["status_code"], 200);
                    assert_eq!(context["client_response_status_code"], status);
                    assert_eq!(
                        context["upstream_response"]["headers"]["x-provider-probe"],
                        "kept"
                    );
                    assert_eq!(
                        context["upstream_response"]["body"],
                        json!({"preserved":"evidence"})
                    );
                    // This is the same public seed builder used by the production
                    // record_sync_terminal_usage path before it queues the event.
                    let seed =
                        aether_usage_runtime::build_sync_terminal_usage_payload_seed(&report);
                    assert_eq!(seed.status_code, status);
                    assert_eq!(seed.provider_response_full, payload.body_json);
                    assert_eq!(seed.response_time_ms, Some(19));
                    assert_eq!(seed.first_byte_time_ms, Some(7));
                    assert_eq!(
                        payload.status_code, 200,
                        "the provider payload must remain unchanged"
                    );
                    let client: serde_json::Value = serde_json::from_slice(
                        &to_bytes(outcome.response.into_body(), usize::MAX)
                            .await
                            .unwrap(),
                    )
                    .unwrap();
                    assert_eq!(
                        client,
                        json!({"error":{"code":status,"status":name,"message":"synthetic failure"}})
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn finalized_report_keeps_native_error_and_success_contracts() {
        for (status, body) in [
            (
                504,
                json!({"error":{"type":"server_error","message":"native failure","code":"native_code","vendor_field":true}}),
            ),
            (
                200,
                json!({"id":"chat_native","object":"chat.completion","model":"native-model","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}]}),
            ),
        ] {
            let payload = core_finalize_payload(
                "openai_chat_sync_finalize",
                "openai:chat",
                "openai:chat",
                status,
                body.clone(),
            );
            let outcome = super::build_local_core_error_or_sync_finalize_outcome(
                "trace-native-contract",
                &test_decision(),
                &payload,
            )
            .unwrap();
            assert_eq!(outcome.response.status().as_u16(), status);
            let report = outcome
                .background_report
                .expect("native report should exist");
            assert_eq!(report.status_code, status);
            assert_eq!(
                aether_usage_runtime::build_sync_terminal_usage_payload_seed(&report).status_code,
                status
            );
            let client: serde_json::Value = serde_json::from_slice(
                &to_bytes(outcome.response.into_body(), usize::MAX)
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(client, body);
        }
    }

    #[test]
    fn finalized_report_preserves_existing_upstream_status() {
        for transport_error in [false, true] {
            let mut payload = core_finalize_payload(
                "gemini_chat_sync_finalize",
                "gemini:generate_content",
                "openai:chat",
                502,
                json!({"error":{"type":"server_error","code":502,"message":"stream failure"}}),
            );
            let context = payload.report_context.as_mut().unwrap();
            context["transport_error"] = json!(transport_error);
            context["upstream_response"] =
                json!({"status_code":200,"headers":{"x-provider-probe":"kept"}});
            let outcome = super::build_local_core_error_or_sync_finalize_outcome(
                "trace-stream-failure",
                &test_decision(),
                &payload,
            )
            .unwrap();
            assert_eq!(outcome.response.status().as_u16(), 502);
            let report = outcome.background_report.unwrap();
            assert_eq!(report.status_code, 502);
            let context = report.report_context.as_ref().unwrap();
            assert_eq!(
                context["upstream_response"],
                json!({"status_code":200,"headers":{"x-provider-probe":"kept"}})
            );
            assert_eq!(context["client_response_status_code"], 502);
        }
    }

    #[test]
    fn finalized_transport_error_report_does_not_invent_upstream_status() {
        for upstream in [
            None,
            Some(serde_json::Value::Null),
            Some(json!({})),
            Some(json!({"status_code":null})),
        ] {
            let mut payload = core_finalize_payload(
                "gemini_chat_sync_finalize",
                "gemini:generate_content",
                "openai:chat",
                504,
                json!({"error":{"type":"server_error","code":504,"message":"transport failure"}}),
            );
            let context = payload.report_context.as_mut().unwrap();
            context["transport_error"] = json!(true);
            if let Some(upstream) = upstream.as_ref() {
                context["upstream_response"] = upstream.clone();
            }
            let outcome = super::build_local_core_error_or_sync_finalize_outcome(
                "trace-transport-failure",
                &test_decision(),
                &payload,
            )
            .unwrap();
            let report = outcome.background_report.unwrap();
            assert_eq!(report.status_code, 504);
            let context = report.report_context.as_ref().unwrap();
            assert_eq!(context.get("upstream_response"), upstream.as_ref());
            assert_eq!(context["client_response_status_code"], 504);
        }
    }

    #[tokio::test]
    async fn protocol_repair_fallback_converts_client_error_and_preserves_headers_and_ids() {
        let provider_body = json!({"error":{"message":"Unknown parameter: max_tokens","type":"invalid_request_error"}});
        let mut payload = core_finalize_payload(
            "claude_chat_sync_finalize",
            "claude:messages",
            "openai:chat",
            400,
            provider_body.clone(),
        );
        payload
            .headers
            .insert("x-operator-policy".into(), "applied".into());
        payload
            .headers
            .insert("content-type".into(), "text/event-stream".into());
        payload
            .headers
            .insert("content-length".into(), "9999".into());
        payload
            .headers
            .insert("content-encoding".into(), "gzip".into());
        let response = build_protocol_repair_fallback_response(
            "trace-repair-fallback",
            &test_decision(),
            &payload,
            &serde_json::to_vec(&provider_body).unwrap(),
            "request-repair",
            Some("candidate-repair"),
        )
        .unwrap();
        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
        assert_eq!(response.headers()["x-operator-policy"], "applied");
        assert_eq!(response.headers()["content-type"], "application/json");
        assert!(response.headers().get("content-encoding").is_none());
        assert_eq!(
            response.headers()[crate::constants::CONTROL_REQUEST_ID_HEADER],
            "request-repair"
        );
        assert_eq!(
            response.headers()[crate::constants::CONTROL_CANDIDATE_ID_HEADER],
            "candidate-repair"
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["message"], "Unknown parameter: max_tokens");
    }

    #[tokio::test]
    async fn maybe_build_local_core_error_response_infers_status_from_semantic_error_type() {
        let payload = core_finalize_payload(
            "openai_chat_sync_finalize",
            "openai:chat",
            "claude:messages",
            200,
            json!({
                "type": "error",
                "error": {
                    "type": "rate_limit_error",
                    "message": "slow down"
                }
            }),
        );

        let response = maybe_build_local_core_error_response(
            "trace-sync-status-type",
            &test_decision(),
            &payload,
        )
        .expect("response build should not error")
        .expect("response should exist");

        assert_eq!(response.status(), http::StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(
                &to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("body should read"),
            )
            .expect("body should decode"),
            json!({
                "error": {
                    "message": "slow down",
                    "type": "rate_limit_error"
                }
            })
        );
    }

    #[tokio::test]
    async fn local_core_error_preserves_specific_gemini_http_status() {
        for (status, name) in [
            (408, "DEADLINE_EXCEEDED"),
            (409, "ABORTED"),
            (422, "INVALID_ARGUMENT"),
            (499, "CANCELLED"),
            (501, "UNIMPLEMENTED"),
            (504, "DEADLINE_EXCEEDED"),
            (502, "UNAVAILABLE"),
            (418, "UNKNOWN"),
        ] {
            let payload = core_finalize_payload(
                "gemini_chat_sync_finalize",
                "gemini:generate_content",
                "openai:chat",
                status,
                json!({"error":{"type":"server_error","message":"specific failure"}}),
            );
            let response = maybe_build_local_core_error_response(
                "trace-specific-error",
                &test_decision(),
                &payload,
            )
            .unwrap()
            .unwrap();
            assert_eq!(response.status().as_u16(), status);
            let body: serde_json::Value =
                serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                    .unwrap();
            assert_eq!(body["error"]["code"], status);
            assert_eq!(body["error"]["status"], name);
        }
    }

    #[test]
    fn local_core_error_infers_specific_gemini_semantic_status() {
        for (name, status) in [
            ("DEADLINE_EXCEEDED", 504),
            ("ABORTED", 409),
            ("CANCELLED", 499),
            ("UNIMPLEMENTED", 501),
        ] {
            let body = json!({"error":{"message":"specific failure","status":name}});
            assert_eq!(
                super::resolve_local_sync_error_status_code(200, &body),
                status
            );
        }
    }

    #[tokio::test]
    async fn maybe_build_local_core_error_response_infers_status_from_gemini_status_text() {
        let payload = core_finalize_payload(
            "gemini_chat_sync_finalize",
            "gemini:generate_content",
            "gemini:generate_content",
            200,
            json!({
                "error": {
                    "message": "quota reached",
                    "status": "RESOURCE_EXHAUSTED"
                }
            }),
        );

        let response = maybe_build_local_core_error_response(
            "trace-sync-status-gemini",
            &test_decision(),
            &payload,
        )
        .expect("response build should not error")
        .expect("response should exist");

        assert_eq!(response.status(), http::StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(
                &to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("body should read"),
            )
            .expect("body should decode"),
            json!({
                "error": {
                    "message": "quota reached",
                    "status": "RESOURCE_EXHAUSTED"
                }
            })
        );
    }

    #[tokio::test]
    async fn local_core_error_maps_request_too_large_without_changing_openai_shape() {
        let claude_payload = core_finalize_payload(
            "claude_chat_sync_finalize",
            "claude:messages",
            "openai:chat",
            413,
            json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": "request body is too large"
                }
            }),
        );
        let claude_response = maybe_build_local_core_error_response(
            "trace-sync-claude-too-large",
            &test_decision(),
            &claude_payload,
        )
        .expect("response build should not error")
        .expect("response should exist");
        assert_eq!(
            claude_response.status(),
            http::StatusCode::PAYLOAD_TOO_LARGE
        );
        let claude_body: serde_json::Value = serde_json::from_slice(
            &to_bytes(claude_response.into_body(), usize::MAX)
                .await
                .expect("body should read"),
        )
        .expect("body should decode");
        assert_eq!(claude_body["type"], "error");
        assert_eq!(claude_body["error"]["type"], "request_too_large");

        let openai_payload = core_finalize_payload(
            "openai_chat_sync_finalize",
            "openai:chat",
            "claude:messages",
            200,
            json!({
                "type": "error",
                "error": {
                    "type": "request_too_large",
                    "message": "request body is too large"
                }
            }),
        );
        let openai_response = maybe_build_local_core_error_response(
            "trace-sync-openai-too-large",
            &test_decision(),
            &openai_payload,
        )
        .expect("response build should not error")
        .expect("response should exist");
        assert_eq!(
            openai_response.status(),
            http::StatusCode::PAYLOAD_TOO_LARGE
        );
        let openai_body: serde_json::Value = serde_json::from_slice(
            &to_bytes(openai_response.into_body(), usize::MAX)
                .await
                .expect("body should read"),
        )
        .expect("body should decode");
        assert_eq!(
            openai_body["error"]["type"], "context_length_exceeded",
            "OpenAI compatibility shape should remain unchanged"
        );
    }

    #[tokio::test]
    async fn local_core_sync_finalize_rejects_gemini_http_200_without_visible_output() {
        let mut payload = core_finalize_payload(
            "openai_chat_sync_finalize",
            "openai:chat",
            "gemini:generate_content",
            200,
            json!({
                "candidates": [{
                    "content": {"role": "model"},
                    "finishReason": "MAX_TOKENS"
                }],
                "usageMetadata": {
                    "promptTokenCount": 8,
                    "candidatesTokenCount": 1,
                    "thoughtsTokenCount": 25,
                    "totalTokenCount": 34
                },
                "modelVersion": "gemini-3-flash-preview",
                "responseId": "resp-empty"
            }),
        );
        payload.report_context = Some(json!({
            "client_api_format": "openai:chat",
            "provider_api_format": "gemini:generate_content",
            "needs_conversion": true,
            "has_envelope": false
        }));

        let state = AppState::new().expect("state should build");
        let response = submit_local_core_error_or_sync_finalize(
            &state,
            "trace-invalid-gemini-200",
            &test_decision(),
            payload,
        )
        .await
        .expect("response should build");

        assert_eq!(response.status(), http::StatusCode::BAD_GATEWAY);
        let body: serde_json::Value = serde_json::from_slice(
            &to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("body should read"),
        )
        .expect("body should decode");
        let message = body["error"]["message"]
            .as_str()
            .expect("error message should exist");
        assert!(
            message.contains("visible model output"),
            "unexpected message: {message}"
        );
    }

    #[tokio::test]
    async fn local_core_sync_finalize_converts_forced_responses_stream_for_gemini_client() {
        use base64::Engine as _;

        // Forced-stream xAI shape: the terminal response echoes request
        // metadata and encrypted reasoning next to the real answer.
        let raw_sse = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_xai_123\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"grok-4.7-build\",\"output\":[],\"parallel_tool_calls\":true,\"tools\":[]}}\n\n",
            "event: response.output_item.done\n",
            "data: {\"type\":\"response.output_item.done\",\"sequence_number\":1,\"output_index\":0,\"item\":{\"id\":\"rs_xai_123\",\"type\":\"reasoning\",\"status\":\"completed\",\"summary\":[],\"encrypted_content\":\"opaque-xai-reasoning\"}}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"sequence_number\":2,\"item_id\":\"msg_xai_123\",\"output_index\":1,\"content_index\":0,\"delta\":\"Hi there, friend\"}\n\n",
            "event: response.output_item.done\n",
            "data: {\"type\":\"response.output_item.done\",\"sequence_number\":3,\"output_index\":1,\"item\":{\"id\":\"msg_xai_123\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hi there, friend\",\"annotations\":[]}]}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"sequence_number\":4,\"response\":{\"id\":\"resp_xai_123\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"grok-4.7-build\",\"output\":[],\"parallel_tool_calls\":true,\"tool_choice\":\"auto\",\"tools\":[],\"text\":{\"format\":{\"type\":\"text\"}},\"temperature\":0.7,\"store\":false,\"usage\":{\"input_tokens\":1249,\"output_tokens\":12,\"total_tokens\":1261}}}\n\n",
        );
        let mut payload = core_finalize_payload(
            "gemini_chat_sync_finalize",
            "gemini:generate_content",
            "openai:responses",
            200,
            json!(null),
        );
        payload.body_json = None;
        payload.body_base64 = Some(base64::engine::general_purpose::STANDARD.encode(raw_sse));
        payload.report_context = Some(json!({
            "client_api_format": "gemini:generate_content",
            "provider_api_format": "openai:responses",
            "provider_stream_event_api_format": "openai:responses",
            "model": "grok-4.7",
            "mapped_model": "grok-4.7",
            "needs_conversion": true,
        }));

        let state = AppState::new().expect("state should build");
        let response = submit_local_core_error_or_sync_finalize(
            &state,
            "trace-forced-responses-gemini",
            &test_decision(),
            payload,
        )
        .await
        .expect("finalize should build a response");

        assert_eq!(response.status(), http::StatusCode::OK);
        let body_bytes = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body should read");
        let body =
            serde_json::from_slice::<serde_json::Value>(&body_bytes).expect("body should decode");
        assert!(body.get("error").is_none(), "unexpected error body: {body}");
        let parts = body["candidates"][0]["content"]["parts"]
            .as_array()
            .expect("gemini parts");
        assert!(parts.iter().any(|part| part["text"] == "Hi there, friend"));
        let text = String::from_utf8_lossy(&body_bytes);
        assert!(!text.contains("opaque-xai-reasoning") && !text.contains("response.created"));
    }

    #[tokio::test]
    async fn local_core_sync_finalize_never_wraps_unconvertible_success_sse_as_client_error() {
        use base64::Engine as _;

        // A complete stream whose output the Gemini client cannot represent.
        let raw_sse = concat!(
            "event: response.output_item.done\n",
            "data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"future_item_123\",\"type\":\"future_output\",\"payload\":\"must-not-drop\"}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_raw_123\",\"object\":\"response\",\"status\":\"completed\",\"model\":\"grok-4.7\",\"output\":[]}}\n\n",
        );
        let mut payload = core_finalize_payload(
            "gemini_chat_sync_finalize",
            "gemini:generate_content",
            "openai:responses",
            200,
            json!(null),
        );
        payload.body_json = None;
        payload.body_base64 = Some(base64::engine::general_purpose::STANDARD.encode(raw_sse));
        payload.report_context = Some(json!({
            "client_api_format": "gemini:generate_content",
            "provider_api_format": "openai:responses",
            "provider_stream_event_api_format": "openai:responses",
            "needs_conversion": true,
        }));

        assert!(maybe_build_local_core_error_response(
            "trace-raw-success-sse",
            &test_decision(),
            &payload,
        )
        .expect("response build should not error")
        .is_none());

        let state = AppState::new().expect("state should build");
        let response = submit_local_core_error_or_sync_finalize(
            &state,
            "trace-raw-success-sse",
            &test_decision(),
            payload,
        )
        .await
        .expect("finalize should build a response");

        assert_eq!(response.status(), http::StatusCode::BAD_GATEWAY);
        let body = serde_json::from_slice::<serde_json::Value>(
            &to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("body should read"),
        )
        .expect("body should decode");
        let message = body["error"]["message"]
            .as_str()
            .expect("error message should exist");
        assert!(
            message.contains("could not be converted") && !message.contains("must-not-drop"),
            "unexpected message: {message}"
        );
    }

    #[tokio::test]
    async fn submit_local_core_finalize_keeps_http_200_for_success_image_body() {
        let payload = core_finalize_payload(
            "openai_image_sync_finalize",
            "openai:image",
            "openai:image",
            200,
            json!({
                "created": 1779273523,
                "data": [{
                    "b64_json": "aGVsbG8="
                }]
            }),
        );

        let state = AppState::new().expect("state should build");
        let response = submit_local_core_error_or_sync_finalize(
            &state,
            "trace-image-success-200",
            &test_decision(),
            payload,
        )
        .await
        .expect("response should build");

        assert_eq!(response.status(), http::StatusCode::OK);
        let body: serde_json::Value = serde_json::from_slice(
            &to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("body should read"),
        )
        .expect("body should decode");
        assert_eq!(body["data"][0]["b64_json"], "aGVsbG8=");
    }
}

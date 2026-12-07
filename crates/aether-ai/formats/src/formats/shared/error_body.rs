use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LocalCoreSyncErrorKind {
    InvalidRequest,
    Authentication,
    PermissionDenied,
    NotFound,
    RateLimit,
    ContextLengthExceeded,
    RequestTooLarge,
    Overloaded,
    DeadlineExceeded,
    Cancelled,
    Conflict,
    NotImplemented,
    ServerError,
}

impl LocalCoreSyncErrorKind {
    pub fn from_error_name(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "deadline_exceeded" | "timeout_error" | "request_timeout" => Self::DeadlineExceeded,
            "cancelled" | "canceled" => Self::Cancelled,
            "aborted" | "already_exists" | "conflict_error" => Self::Conflict,
            "unimplemented" | "not_implemented" => Self::NotImplemented,
            _ => return None,
        })
    }

    pub fn from_http_status(status: u16) -> Self {
        match status {
            400 | 405 | 422 => Self::InvalidRequest,
            401 => Self::Authentication,
            403 => Self::PermissionDenied,
            404 => Self::NotFound,
            408 | 504 => Self::DeadlineExceeded,
            409 => Self::Conflict,
            413 => Self::RequestTooLarge,
            429 => Self::RateLimit,
            499 => Self::Cancelled,
            501 => Self::NotImplemented,
            502 | 503 | 529 => Self::Overloaded,
            _ => Self::ServerError,
        }
    }

    pub fn default_http_status(self) -> u16 {
        match self {
            Self::RequestTooLarge => 413,
            _ => map_local_sync_error_kind_to_gemini_code(self),
        }
    }
}

pub fn is_core_error_finalize_kind(report_kind: &str) -> bool {
    core_error_default_client_api_format(report_kind).is_some()
}

pub fn core_error_default_client_api_format(report_kind: &str) -> Option<&'static str> {
    crate::contracts::core_error_default_client_api_format(report_kind)
}

pub fn core_error_background_report_kind(report_kind: &str) -> Option<&'static str> {
    crate::contracts::core_error_background_report_kind(report_kind)
}

pub fn core_success_background_report_kind(report_kind: &str) -> Option<&'static str> {
    crate::contracts::core_success_background_report_kind(report_kind)
}

pub fn build_core_error_body_for_client_format(
    client_api_format: &str,
    message: &str,
    code: Option<&str>,
    kind: LocalCoreSyncErrorKind,
) -> Option<Value> {
    build_core_error_body_for_client_format_with_status(
        client_api_format,
        message,
        code,
        kind,
        None,
    )
}

/// Keep a known transport/event status when rebuilding a protocol error. The
/// symbolic provider code is separate: it is not necessarily an HTTP status.
pub fn build_core_error_body_for_client_format_with_status(
    client_api_format: &str,
    message: &str,
    code: Option<&str>,
    kind: LocalCoreSyncErrorKind,
    status_code: Option<u16>,
) -> Option<Value> {
    let status_code = status_code.filter(|status| (400..600).contains(status));
    let mut error_object = Map::new();
    error_object.insert("message".to_string(), Value::String(message.to_string()));

    match aether_ai_formats::normalize_api_format_alias(client_api_format).as_str() {
        "openai:chat"
        | "openai:responses"
        | "openai:responses:compact"
        | "openai:search"
        | "openai:embedding" => {
            error_object.insert(
                "type".to_string(),
                Value::String(map_local_sync_error_kind_to_openai_type(kind).to_string()),
            );
            if let Some(code) = code.filter(|value| !value.is_empty()) {
                error_object.insert("code".to_string(), Value::String(code.to_string()));
            }
            Some(Value::Object(Map::from_iter([(
                "error".to_string(),
                Value::Object(error_object),
            )])))
        }
        "claude:messages" => {
            error_object.insert(
                "type".to_string(),
                Value::String(map_local_sync_error_kind_to_claude_type(kind).to_string()),
            );
            if let Some(code) = code.filter(|value| !value.is_empty()) {
                error_object.insert("code".to_string(), Value::String(code.to_string()));
            }
            Some(Value::Object(Map::from_iter([
                ("type".to_string(), Value::String("error".to_string())),
                ("error".to_string(), Value::Object(error_object)),
            ])))
        }
        "gemini:generate_content" => Some(Value::Object(Map::from_iter([(
            "error".to_string(),
            Value::Object(Map::from_iter([
                (
                    "code".to_string(),
                    Value::from(
                        status_code
                            .unwrap_or_else(|| map_local_sync_error_kind_to_gemini_code(kind)),
                    ),
                ),
                ("message".to_string(), Value::String(message.to_string())),
                (
                    "status".to_string(),
                    Value::String(
                        status_code
                            .map(gemini_status_for_http_status)
                            .unwrap_or_else(|| map_local_sync_error_kind_to_gemini_status(kind))
                            .to_string(),
                    ),
                ),
            ])),
        )]))),
        _ => None,
    }
}

fn map_local_sync_error_kind_to_openai_type(kind: LocalCoreSyncErrorKind) -> &'static str {
    match kind {
        LocalCoreSyncErrorKind::InvalidRequest
        | LocalCoreSyncErrorKind::Cancelled
        | LocalCoreSyncErrorKind::Conflict => "invalid_request_error",
        LocalCoreSyncErrorKind::Authentication => "authentication_error",
        LocalCoreSyncErrorKind::PermissionDenied => "permission_error",
        LocalCoreSyncErrorKind::NotFound => "not_found_error",
        LocalCoreSyncErrorKind::RateLimit => "rate_limit_error",
        LocalCoreSyncErrorKind::ContextLengthExceeded | LocalCoreSyncErrorKind::RequestTooLarge => {
            "context_length_exceeded"
        }
        LocalCoreSyncErrorKind::Overloaded
        | LocalCoreSyncErrorKind::ServerError
        | LocalCoreSyncErrorKind::DeadlineExceeded
        | LocalCoreSyncErrorKind::NotImplemented => "server_error",
    }
}

fn map_local_sync_error_kind_to_claude_type(kind: LocalCoreSyncErrorKind) -> &'static str {
    match kind {
        LocalCoreSyncErrorKind::InvalidRequest
        | LocalCoreSyncErrorKind::ContextLengthExceeded
        | LocalCoreSyncErrorKind::Cancelled
        | LocalCoreSyncErrorKind::Conflict => "invalid_request_error",
        LocalCoreSyncErrorKind::RequestTooLarge => "request_too_large",
        LocalCoreSyncErrorKind::Authentication => "authentication_error",
        LocalCoreSyncErrorKind::PermissionDenied => "permission_error",
        LocalCoreSyncErrorKind::NotFound => "not_found_error",
        LocalCoreSyncErrorKind::RateLimit => "rate_limit_error",
        LocalCoreSyncErrorKind::Overloaded => "overloaded_error",
        LocalCoreSyncErrorKind::ServerError
        | LocalCoreSyncErrorKind::DeadlineExceeded
        | LocalCoreSyncErrorKind::NotImplemented => "api_error",
    }
}

fn map_local_sync_error_kind_to_gemini_code(kind: LocalCoreSyncErrorKind) -> u16 {
    match kind {
        LocalCoreSyncErrorKind::InvalidRequest
        | LocalCoreSyncErrorKind::ContextLengthExceeded
        | LocalCoreSyncErrorKind::RequestTooLarge => 400,
        LocalCoreSyncErrorKind::Authentication => 401,
        LocalCoreSyncErrorKind::PermissionDenied => 403,
        LocalCoreSyncErrorKind::NotFound => 404,
        LocalCoreSyncErrorKind::RateLimit => 429,
        LocalCoreSyncErrorKind::Overloaded => 503,
        LocalCoreSyncErrorKind::DeadlineExceeded => 504,
        LocalCoreSyncErrorKind::Cancelled => 499,
        LocalCoreSyncErrorKind::Conflict => 409,
        LocalCoreSyncErrorKind::NotImplemented => 501,
        LocalCoreSyncErrorKind::ServerError => 500,
    }
}

fn map_local_sync_error_kind_to_gemini_status(kind: LocalCoreSyncErrorKind) -> &'static str {
    match kind {
        LocalCoreSyncErrorKind::InvalidRequest
        | LocalCoreSyncErrorKind::ContextLengthExceeded
        | LocalCoreSyncErrorKind::RequestTooLarge => "INVALID_ARGUMENT",
        LocalCoreSyncErrorKind::Authentication => "UNAUTHENTICATED",
        LocalCoreSyncErrorKind::PermissionDenied => "PERMISSION_DENIED",
        LocalCoreSyncErrorKind::NotFound => "NOT_FOUND",
        LocalCoreSyncErrorKind::RateLimit => "RESOURCE_EXHAUSTED",
        LocalCoreSyncErrorKind::Overloaded => "UNAVAILABLE",
        LocalCoreSyncErrorKind::DeadlineExceeded => "DEADLINE_EXCEEDED",
        LocalCoreSyncErrorKind::Cancelled => "CANCELLED",
        LocalCoreSyncErrorKind::Conflict => "ABORTED",
        LocalCoreSyncErrorKind::NotImplemented => "UNIMPLEMENTED",
        LocalCoreSyncErrorKind::ServerError => "INTERNAL",
    }
}

fn gemini_status_for_http_status(status: u16) -> &'static str {
    match status {
        400 | 405 | 413 | 422 => "INVALID_ARGUMENT",
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        408 | 504 => "DEADLINE_EXCEEDED",
        409 => "ABORTED",
        429 => "RESOURCE_EXHAUSTED",
        499 => "CANCELLED",
        500 => "INTERNAL",
        501 => "UNIMPLEMENTED",
        502 | 503 | 529 => "UNAVAILABLE",
        _ => "UNKNOWN",
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn gemini_error_body_preserves_http_status_independent_of_symbolic_code() {
        for (status, expected) in [
            (408, "DEADLINE_EXCEEDED"),
            (409, "ABORTED"),
            (422, "INVALID_ARGUMENT"),
            (499, "CANCELLED"),
            (501, "UNIMPLEMENTED"),
            (504, "DEADLINE_EXCEEDED"),
            (502, "UNAVAILABLE"),
            (529, "UNAVAILABLE"),
            (418, "UNKNOWN"),
        ] {
            let body = super::build_core_error_body_for_client_format_with_status(
                "gemini:generate_content",
                "specific failure",
                Some("provider_code"),
                LocalCoreSyncErrorKind::ServerError,
                Some(status),
            )
            .unwrap();
            assert_eq!(body["error"]["code"], status);
            assert_eq!(body["error"]["status"], expected);
        }
        let body = super::build_core_error_body_for_client_format_with_status(
            "gemini:generate_content",
            "invalid status hint",
            Some("408"),
            LocalCoreSyncErrorKind::RateLimit,
            Some(200),
        )
        .unwrap();
        assert_eq!(body["error"]["code"], 429);
    }

    use super::{
        build_core_error_body_for_client_format, core_success_background_report_kind,
        is_core_error_finalize_kind, LocalCoreSyncErrorKind,
    };

    #[test]
    fn builds_openai_core_error_body() {
        let body = build_core_error_body_for_client_format(
            "openai:chat",
            "bad request",
            Some("invalid_request"),
            LocalCoreSyncErrorKind::InvalidRequest,
        )
        .expect("body should build");

        assert_eq!(body["error"]["message"], "bad request");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "invalid_request");
    }

    #[test]
    fn builds_openai_search_core_error_body() {
        let body = build_core_error_body_for_client_format(
            "openai:search",
            "search unavailable",
            Some("upstream_unavailable"),
            LocalCoreSyncErrorKind::ServerError,
        )
        .expect("body should build");

        assert_eq!(body["error"]["message"], "search unavailable");
        assert_eq!(body["error"]["type"], "server_error");
        assert_eq!(body["error"]["code"], "upstream_unavailable");
    }

    #[test]
    fn builds_claude_overloaded_error_body() {
        let body = build_core_error_body_for_client_format(
            "claude:messages",
            "busy",
            None,
            LocalCoreSyncErrorKind::Overloaded,
        )
        .expect("body should build");

        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "overloaded_error");
    }

    #[test]
    fn maps_request_too_large_for_each_client_format() {
        let claude = build_core_error_body_for_client_format(
            "claude:messages",
            "too large",
            None,
            LocalCoreSyncErrorKind::RequestTooLarge,
        )
        .expect("Claude body should build");
        assert_eq!(claude["error"]["type"], "request_too_large");

        let openai = build_core_error_body_for_client_format(
            "openai:chat",
            "too large",
            None,
            LocalCoreSyncErrorKind::RequestTooLarge,
        )
        .expect("OpenAI body should build");
        assert_eq!(openai["error"]["type"], "context_length_exceeded");

        let gemini = build_core_error_body_for_client_format(
            "gemini:generate_content",
            "too large",
            None,
            LocalCoreSyncErrorKind::RequestTooLarge,
        )
        .expect("Gemini body should build");
        assert_eq!(gemini["error"]["code"], 400);
        assert_eq!(gemini["error"]["status"], "INVALID_ARGUMENT");
    }

    #[test]
    fn recognizes_finalize_kind_and_success_mapping() {
        assert!(is_core_error_finalize_kind("openai_chat_sync_finalize"));
        assert_eq!(
            core_success_background_report_kind("openai_chat_sync_finalize"),
            Some("openai_chat_sync_success")
        );
    }
}

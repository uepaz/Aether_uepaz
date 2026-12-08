use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use aether_contracts::ExecutionPlan;
use serde_json::{json, Map, Value};
use tracing::warn;

use crate::headers::{filter_upstream_client_response_headers, is_passable_client_response_header};
use crate::{AppState, GatewayError};

const RESPONSE_HEADER_RULES_KEY: &str = "response_header_rules";
const RESPONSE_HEADER_RULES_CAMEL_KEY: &str = "responseHeaderRules";
const REPLY_HEADERS_KEY: &str = "reply_headers";
const REPLY_HEADERS_CAMEL_KEY: &str = "replyHeaders";
const ALLOWED_RESPONSE_HEADERS_KEY: &str = "allowed_response_headers";
const ALLOWED_RESPONSE_HEADERS_CAMEL_KEY: &str = "allowedResponseHeaders";
const PROVIDER_RESPONSE_HEADERS_CONTEXT_KEY: &str = "provider_response_headers";
const PROVIDER_REQUEST_STARTED_AT_UNIX_MS_CONTEXT_KEY: &str = "provider_request_started_at_unix_ms";
const PROVIDER_REQUEST_ORDER_ID_CONTEXT_KEY: &str = "provider_request_order_id";
const PROVIDER_RESPONSE_HEADERS_OBSERVED_AT_UNIX_MS_CONTEXT_KEY: &str =
    "provider_response_headers_observed_at_unix_ms";
const RESPONSE_HEADER_RULE_PROTECTED_KEYS: &[&str] = &["content-length"];
const RESPONSE_HEADER_RULES_CACHE_TTL: Duration = Duration::from_secs(5);

#[derive(Debug, Default)]
struct EndpointResponseHeaderPolicy {
    rules: Option<Value>,
    reply_headers: BTreeSet<String>,
}

fn endpoint_response_header_policy_value_from_config(config: Option<&Value>) -> Option<Value> {
    let config = config?.as_object()?;
    let rules = config
        .get(RESPONSE_HEADER_RULES_KEY)
        .or_else(|| config.get(RESPONSE_HEADER_RULES_CAMEL_KEY))
        .filter(|value| !value.is_null())
        .cloned();
    let reply_headers = config
        .get(REPLY_HEADERS_KEY)
        .or_else(|| config.get(REPLY_HEADERS_CAMEL_KEY))
        .or_else(|| config.get(ALLOWED_RESPONSE_HEADERS_KEY))
        .or_else(|| config.get(ALLOWED_RESPONSE_HEADERS_CAMEL_KEY))
        .filter(|value| !value.is_null())
        .cloned();

    if rules.is_none() && reply_headers.is_none() {
        return None;
    }

    Some(json!({
        "rules": rules,
        "reply_headers": reply_headers,
    }))
}

fn parse_reply_headers_allowlist(value: Option<&Value>) -> BTreeSet<String> {
    let Some(items) = value.and_then(Value::as_array) else {
        return BTreeSet::new();
    };
    items
        .iter()
        .filter_map(Value::as_str)
        .map(|name| name.trim().to_ascii_lowercase())
        .filter(|name| is_passable_client_response_header(name))
        .collect()
}

fn parse_endpoint_response_header_policy(
    cached: Option<Value>,
    endpoint_id: &str,
) -> EndpointResponseHeaderPolicy {
    let Some(cached) = cached else {
        return EndpointResponseHeaderPolicy::default();
    };
    // Backwards-compatible fallback in case a bare array was ever cached.
    if cached.is_array() {
        return EndpointResponseHeaderPolicy {
            rules: Some(cached),
            reply_headers: BTreeSet::new(),
        };
    }
    let Some(object) = cached.as_object() else {
        return EndpointResponseHeaderPolicy::default();
    };
    let rules = match object.get("rules").filter(|value| !value.is_null()) {
        Some(rules) if rules.is_array() => Some(rules.clone()),
        Some(_) => {
            warn!(
                event_name = "response_header_rules_invalid_shape",
                log_type = "ops",
                endpoint_id = %endpoint_id,
                "gateway skipped endpoint response header rules because response_header_rules is not an array"
            );
            None
        }
        None => None,
    };
    let reply_headers =
        parse_reply_headers_allowlist(object.get("reply_headers").filter(|v| !v.is_null()));
    EndpointResponseHeaderPolicy {
        rules,
        reply_headers,
    }
}

async fn read_endpoint_response_header_policy(
    state: &AppState,
    endpoint_id: &str,
) -> EndpointResponseHeaderPolicy {
    let endpoint_id = endpoint_id.trim();
    if endpoint_id.is_empty() {
        return EndpointResponseHeaderPolicy::default();
    }
    let endpoint_id = endpoint_id.to_string();

    let endpoint_id_for_load = endpoint_id.clone();
    let cached = match state
        .endpoint_response_header_rules_cache
        .get_or_load(endpoint_id, RESPONSE_HEADER_RULES_CACHE_TTL, || async {
            state
                .read_provider_catalog_endpoints_by_ids(std::slice::from_ref(&endpoint_id_for_load))
                .await
                .map(|endpoints| {
                    endpoints.into_iter().next().and_then(|endpoint| {
                        endpoint_response_header_policy_value_from_config(endpoint.config.as_ref())
                    })
                })
        })
        .await
    {
        Ok(policy) => policy,
        Err(err) => {
            warn!(
                event_name = "response_header_rules_endpoint_read_failed",
                log_type = "ops",
                endpoint_id = %endpoint_id_for_load,
                error = ?err,
                "gateway failed to read endpoint response header rules; applying default client header allowlist"
            );
            None
        }
    };
    parse_endpoint_response_header_policy(cached, &endpoint_id_for_load)
}

fn header_rule_value_to_string(value: &Value) -> String {
    value
        .as_str()
        .map(str::to_string)
        .unwrap_or_else(|| value.to_string())
}

fn apply_response_header_policy(
    policy: &EndpointResponseHeaderPolicy,
    headers: &mut BTreeMap<String, String>,
    response_body: Option<&Value>,
) -> Result<(), GatewayError> {
    let mut extra_allowed = policy.reply_headers.clone();

    if let Some(rules) = policy.rules.as_ref() {
        let before = headers.clone();
        let empty_body = Value::Null;
        let body = response_body.unwrap_or(&empty_body);
        if !crate::provider_transport::apply_local_header_rules(
            headers,
            Some(rules),
            RESPONSE_HEADER_RULE_PROTECTED_KEYS,
            body,
            response_body,
        ) {
            return Err(GatewayError::Internal(
                "response_header_rules 应用失败".to_string(),
            ));
        }

        if let Some(rule_items) = rules.as_array() {
            for rule in rule_items {
                let Some(rule) = rule.as_object() else {
                    continue;
                };
                if rule.get("enabled").and_then(Value::as_bool) == Some(false) {
                    continue;
                }
                let has_condition = rule.get("condition").is_some_and(|value| !value.is_null());
                let action = rule
                    .get("action")
                    .and_then(Value::as_str)
                    .map(|value| value.trim().to_ascii_lowercase());
                match action.as_deref() {
                    Some("allow" | "pass") => {
                        if let Some(key) = rule.get("key").and_then(Value::as_str) {
                            let key = key.trim().to_ascii_lowercase();
                            if is_passable_client_response_header(&key) {
                                extra_allowed.insert(key);
                            }
                        }
                    }
                    Some("set") => {
                        if let Some(key) = rule.get("key").and_then(Value::as_str) {
                            let key = key.trim().to_ascii_lowercase();
                            if !is_passable_client_response_header(&key) {
                                continue;
                            }
                            let expected = rule
                                .get("value")
                                .map(header_rule_value_to_string)
                                .unwrap_or_default();
                            let applied = !has_condition
                                || before.get(&key) != headers.get(&key)
                                || headers.get(&key) == Some(&expected);
                            if applied && headers.contains_key(&key) {
                                extra_allowed.insert(key);
                            }
                        }
                    }
                    Some("rename") => {
                        let Some(from) = rule.get("from").and_then(Value::as_str) else {
                            continue;
                        };
                        let Some(to) = rule.get("to").and_then(Value::as_str) else {
                            continue;
                        };
                        let from = from.trim().to_ascii_lowercase();
                        let to = to.trim().to_ascii_lowercase();
                        if !is_passable_client_response_header(&to) {
                            continue;
                        }
                        if before.contains_key(&from)
                            && !headers.contains_key(&from)
                            && headers.contains_key(&to)
                        {
                            extra_allowed.insert(to);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    filter_upstream_client_response_headers(headers, &extra_allowed);
    Ok(())
}

pub(crate) async fn apply_endpoint_response_header_rules(
    state: &AppState,
    plan: &ExecutionPlan,
    headers: &mut BTreeMap<String, String>,
    response_body: Option<&Value>,
) -> Result<(), GatewayError> {
    let policy = read_endpoint_response_header_policy(state, plan.endpoint_id.as_str()).await;
    apply_response_header_policy(&policy, headers, response_body)
}

pub(crate) fn attach_provider_response_headers_to_report_context(
    report_context: Option<Value>,
    provider_headers: &BTreeMap<String, String>,
    provider_request_started_at_unix_ms: u64,
    provider_response_headers_observed_at_unix_ms: u64,
    provider_request_order_id: &str,
) -> Option<Value> {
    let provider_headers = serde_json::to_value(provider_headers).ok()?;
    let mut object = match report_context {
        Some(Value::Object(object)) => object,
        Some(other) => Map::from_iter([("seed".to_string(), other)]),
        None => Map::new(),
    };
    let observation_is_absent = !object.contains_key(PROVIDER_RESPONSE_HEADERS_CONTEXT_KEY)
        && !object.contains_key(PROVIDER_REQUEST_STARTED_AT_UNIX_MS_CONTEXT_KEY)
        && !object.contains_key(PROVIDER_RESPONSE_HEADERS_OBSERVED_AT_UNIX_MS_CONTEXT_KEY)
        && !object.contains_key(PROVIDER_REQUEST_ORDER_ID_CONTEXT_KEY);
    if observation_is_absent {
        object.insert(
            PROVIDER_RESPONSE_HEADERS_CONTEXT_KEY.to_string(),
            provider_headers,
        );
        object.insert(
            PROVIDER_REQUEST_STARTED_AT_UNIX_MS_CONTEXT_KEY.to_string(),
            Value::from(provider_request_started_at_unix_ms),
        );
        object.insert(
            PROVIDER_RESPONSE_HEADERS_OBSERVED_AT_UNIX_MS_CONTEXT_KEY.to_string(),
            Value::from(provider_response_headers_observed_at_unix_ms),
        );
        object.insert(
            PROVIDER_REQUEST_ORDER_ID_CONTEXT_KEY.to_string(),
            Value::from(provider_request_order_id),
        );
    }
    Some(Value::Object(object))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn provider_response_observation_is_first_write_wins() {
        let first_headers =
            BTreeMap::from([("x-codex-primary-used-percent".to_string(), "10".to_string())]);
        let second_headers =
            BTreeMap::from([("x-codex-primary-used-percent".to_string(), "20".to_string())]);

        let report_context = attach_provider_response_headers_to_report_context(
            Some(json!("seed-value")),
            &first_headers,
            100,
            200,
            "observation-1",
        );
        let report_context = attach_provider_response_headers_to_report_context(
            report_context,
            &second_headers,
            300,
            400,
            "observation-2",
        )
        .expect("report context should exist");

        assert_eq!(report_context["seed"], json!("seed-value"));
        assert_eq!(
            report_context["provider_response_headers"]["x-codex-primary-used-percent"],
            json!("10")
        );
        assert_eq!(
            report_context["provider_request_started_at_unix_ms"],
            json!(100)
        );
        assert_eq!(
            report_context["provider_response_headers_observed_at_unix_ms"],
            json!(200)
        );
        assert_eq!(
            report_context["provider_request_order_id"],
            json!("observation-1")
        );
    }

    #[test]
    fn provider_response_observation_does_not_complete_a_partial_triplet() {
        let report_context = attach_provider_response_headers_to_report_context(
            Some(json!({"provider_response_headers": {"x-existing": "1"}})),
            &BTreeMap::from([("x-new".to_string(), "2".to_string())]),
            300,
            400,
            "observation-2",
        )
        .expect("report context should exist");

        assert_eq!(
            report_context["provider_response_headers"]["x-existing"],
            json!("1")
        );
        assert!(report_context
            .get("provider_request_started_at_unix_ms")
            .is_none());
        assert!(report_context
            .get("provider_response_headers_observed_at_unix_ms")
            .is_none());
        assert!(report_context.get("provider_request_order_id").is_none());
    }

    #[test]
    fn default_policy_strips_vendor_headers_and_preserves_safe_protocol_headers() {
        let mut headers = BTreeMap::from([
            ("content-type".to_string(), "application/json".to_string()),
            ("retry-after".to_string(), "15".to_string()),
            ("x-codex-turn-state".to_string(), "turn-abc".to_string()),
            ("server".to_string(), "cloudflare".to_string()),
            ("cf-ray".to_string(), "1234-SJC".to_string()),
            ("openai-organization".to_string(), "org-123".to_string()),
            (
                "anthropic-organization-id".to_string(),
                "ant-456".to_string(),
            ),
            ("x-codex-primary-used-percent".to_string(), "85".to_string()),
            ("x-ds-trace-id".to_string(), "ds-789".to_string()),
            ("x-oneapi-request-id".to_string(), "oneapi-999".to_string()),
            ("request-id".to_string(), "req_upstream".to_string()),
        ]);

        let policy = EndpointResponseHeaderPolicy::default();
        apply_response_header_policy(&policy, &mut headers, None)
            .expect("default policy should apply cleanly");

        assert_eq!(
            headers,
            BTreeMap::from([
                ("content-type".to_string(), "application/json".to_string()),
                ("retry-after".to_string(), "15".to_string()),
                ("x-codex-turn-state".to_string(), "turn-abc".to_string()),
            ])
        );
    }

    #[test]
    fn operator_reply_headers_and_rules_opt_in_while_enforcing_hard_never() {
        let config = json!({
            "reply_headers": ["X-Request-Id", "Server", "Set-Cookie", "X-Aether-Fake"],
            "response_header_rules": [
                {"action": "set", "key": "x-operator-policy", "value": "applied"},
                {"action": "set", "key": "set-cookie", "value": "evil=1"},
                {"action": "set", "key": "location", "value": "https://evil.example"},
                {"action": "rename", "from": "x-vendor-trace", "to": "x-public-trace"},
                {"action": "drop", "key": "x-codex-turn-state"},
                {"action": "allow", "key": "x-custom-allowed"},
                {"action": "allow", "key": "www-authenticate"}
            ]
        });
        let cached = endpoint_response_header_policy_value_from_config(Some(&config));
        let policy = parse_endpoint_response_header_policy(cached, "ep-1");

        let mut headers = BTreeMap::from([
            ("content-type".to_string(), "application/json".to_string()),
            ("x-codex-turn-state".to_string(), "turn-abc".to_string()),
            ("x-request-id".to_string(), "req-42".to_string()),
            ("x-vendor-trace".to_string(), "vt-99".to_string()),
            ("x-custom-allowed".to_string(), "yes".to_string()),
            ("x-unlisted-vendor".to_string(), "secret".to_string()),
            ("server".to_string(), "nginx".to_string()),
            (
                "www-authenticate".to_string(),
                "Bearer realm=\"vendor\"".to_string(),
            ),
        ]);

        apply_response_header_policy(&policy, &mut headers, None)
            .expect("policy with rules should apply cleanly");

        assert_eq!(
            headers,
            BTreeMap::from([
                ("content-type".to_string(), "application/json".to_string()),
                ("x-custom-allowed".to_string(), "yes".to_string()),
                ("x-operator-policy".to_string(), "applied".to_string()),
                ("x-public-trace".to_string(), "vt-99".to_string()),
                ("x-request-id".to_string(), "req-42".to_string()),
            ])
        );
    }
}

//! Codex backend fields have meaning on OpenAI's own Responses backend.
//! Foreign Responses implementations receive only the portable wire fields.
use serde_json::{Map, Value};

const LOSSY_REASON: &str =
    "Codex backend-only request fields require an adaptation forbidden by strict_format_conversion";

pub fn prepare_cross_format_responses(body: &Value, strict: bool) -> Result<Value, &'static str> {
    let mut prepared = body.clone();
    let changed = clean_backend_fields(&mut prepared, None)?;
    if strict && changed > 0 {
        return Err(LOSSY_REASON);
    }
    Ok(prepared)
}

pub fn finalize_codex_backend_profile(
    format: &str,
    provider_type: &str,
    upstream_url: &str,
    body: &mut Value,
    strict: bool,
    body_rules: Option<&Value>,
) -> Result<bool, &'static str> {
    if !matches!(
        crate::normalize_api_format_alias(format).as_str(),
        "openai:responses" | "openai:responses:compact"
    ) || provider_type.trim().eq_ignore_ascii_case("codex")
        || is_official_openai_api(upstream_url)
    {
        return Ok(false);
    }
    let mut prepared = body.clone();
    let changed = clean_backend_fields(&mut prepared, body_rules)?;
    if strict && changed > 0 {
        return Err(LOSSY_REASON);
    }
    if changed > 0 {
        *body = prepared;
    }
    Ok(changed > 0)
}

fn is_official_openai_api(upstream_url: &str) -> bool {
    url::Url::parse(upstream_url)
        .ok()
        .is_some_and(|url| url.scheme() == "https" && url.host_str() == Some("api.openai.com"))
}

/// Count only protocol-owned backend fields for content-free action reporting.
pub(crate) fn backend_field_count(body: &Value) -> usize {
    let mut count = usize::from(body.get("access_programs").is_some())
        + usize::from(
            body.pointer("/stream_options/reasoning_summary_delivery")
                .is_some(),
        )
        + body
            .get("include")
            .and_then(Value::as_array)
            .map_or(0, |include| {
                include
                    .iter()
                    .filter(|item| item.as_str() == Some("output.encrypted_content"))
                    .count()
            });
    let count_item = |item: &Value| {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or_default();
        if matches!(kind, "other" | "configuration_update") {
            return 1;
        }
        usize::from(
            item.get("internal_chat_message_metadata_passthrough")
                .is_some(),
        ) + usize::from(item.get("encrypted_function_args").is_some())
            + usize::from(
                !matches!(
                    kind,
                    "reasoning" | "compaction" | "compaction_summary" | "context_compaction"
                ) && item.get("encrypted_content").is_some(),
            )
    };
    if let Some(input) = body.get("input") {
        if let Some(items) = input.as_array() {
            for item in items {
                count = count.saturating_add(count_item(item));
            }
        } else if input.is_object() {
            count = count.saturating_add(count_item(input));
        }
    }
    count
}

fn clean_backend_fields(body: &mut Value, rules: Option<&Value>) -> Result<usize, &'static str> {
    let owns = |path| super::proxy::rules::body_rules_handle_subtree(rules, path);
    let Some(object) = body.as_object_mut() else {
        return Ok(0);
    };
    let mut changed = 0;
    if !owns("access_programs") {
        changed += usize::from(object.remove("access_programs").is_some());
    }
    if !owns("stream_options.reasoning_summary_delivery") {
        if let Some(options) = object
            .get_mut("stream_options")
            .and_then(Value::as_object_mut)
        {
            let removed = options.remove("reasoning_summary_delivery").is_some();
            changed += usize::from(removed);
            if options.is_empty() && removed {
                object.remove("stream_options");
            }
        }
    }
    if !owns("include") {
        if let Some(include) = object.get_mut("include").and_then(Value::as_array_mut) {
            let before = include.len();
            include.retain(|item| item.as_str() != Some("output.encrypted_content"));
            changed += before - include.len();
            if include.is_empty() && before > 0 {
                object.remove("include");
            }
        }
    }
    if !owns("input") {
        let mut updated_effort = None;
        let owns_reasoning = owns("reasoning");
        if let Some(input) = object.get_mut("input") {
            let mut visit = |item: &mut Value| {
                let Some(item) = item.as_object_mut() else {
                    return true;
                };
                let kind = item.get("type").and_then(Value::as_str).unwrap_or_default();
                if kind == "configuration_update" {
                    // An administrator owns the resulting effort as well as the
                    // input list. Do not erase an update we cannot fold safely.
                    if owns_reasoning {
                        return true;
                    }
                    if let Some(effort) = update_effort(item) {
                        updated_effort = Some(effort);
                    }
                    changed += 1;
                    return false;
                }
                if kind == "other" {
                    changed += 1;
                    return false;
                }
                let keeps_seal = matches!(
                    kind,
                    "reasoning" | "compaction" | "compaction_summary" | "context_compaction"
                );
                changed += usize::from(
                    item.remove("internal_chat_message_metadata_passthrough")
                        .is_some(),
                );
                changed += usize::from(item.remove("encrypted_function_args").is_some());
                if !keeps_seal {
                    changed += usize::from(item.remove("encrypted_content").is_some());
                }
                true
            };
            if let Some(items) = input.as_array_mut() {
                items.retain_mut(&mut visit);
            } else if input.is_object() && !visit(input) {
                *input = Value::Array(Vec::new());
            }
        }
        if let Some(effort) = updated_effort {
            if object
                .get("reasoning")
                .is_some_and(|value| !value.is_null() && !value.is_object())
            {
                return Err(
                    "configuration_update cannot be folded into a non-object reasoning field",
                );
            }
            let reasoning = object
                .entry("reasoning")
                .or_insert_with(|| Value::Object(Map::new()));
            if reasoning.is_null() {
                *reasoning = Value::Object(Map::new());
            }
            let reasoning = reasoning.as_object_mut().unwrap();
            if reasoning.get("effort").and_then(Value::as_str) != Some(effort.as_str()) {
                reasoning.insert("effort".into(), Value::String(effort));
                changed += 1;
            }
        }
    }
    Ok(changed)
}

fn update_effort(item: &Map<String, Value>) -> Option<String> {
    item.get("reasoning")?
        .get("effort")?
        .as_str()
        .filter(|effort| !effort.trim().is_empty())
        .map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body() -> Value {
        json!({"model":"m","reasoning":{"effort":"low","summary":"auto"},
        "access_programs":["program"],"include":["output.encrypted_content","reasoning.encrypted_content"],
        "stream_options":{"reasoning_summary_delivery":"always","include_usage":true},
        "input":[
            {"type":"other","payload":{"keep":"native"}},
            {"type":"configuration_update","reasoning":{"effort":"medium"}},
            {"type":"message","role":"user","content":"hi","encrypted_content":"message-seal","internal_chat_message_metadata_passthrough":{"x":1}},
            {"type":"function_call","call_id":"c","name":"echo","arguments":"{\"encrypted_content\":\"business\"}","encrypted_function_args":"sealed-args"},
            {"type":"function_call_output","call_id":"c","output":{"type":"other","encrypted_content":"business"}},
            {"type":"reasoning","encrypted_content":"reasoning-seal","summary":[]},
            {"type":"compaction","encrypted_content":"compaction-seal"},
            {"type":"configuration_update","reasoning":{"effort":"high"}}
        ]})
    }

    #[test]
    fn foreign_backend_cleanup_keeps_reasoning_seals_and_business_data() {
        let source = body();
        let prepared = prepare_cross_format_responses(&source, false).unwrap();
        assert_eq!(
            prepared["reasoning"],
            json!({"effort":"high","summary":"auto"})
        );
        assert_eq!(prepared["input"].as_array().unwrap().len(), 5);
        assert_eq!(prepared["input"][0]["role"], "user");
        assert!(prepared["input"][0].get("encrypted_content").is_none());
        assert!(prepared["input"][1]
            .get("encrypted_function_args")
            .is_none());
        assert_eq!(
            prepared["input"][1]["arguments"],
            source["input"][3]["arguments"]
        );
        assert_eq!(prepared["input"][2]["output"], source["input"][4]["output"]);
        assert_eq!(prepared["input"][3]["encrypted_content"], "reasoning-seal");
        assert_eq!(prepared["input"][4]["encrypted_content"], "compaction-seal");
        assert_eq!(prepared["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(prepared["stream_options"], json!({"include_usage":true}));
        assert!(prepared.get("access_programs").is_none());
        assert_eq!(
            prepare_cross_format_responses(&prepared, false).unwrap(),
            prepared
        );
        assert!(prepare_cross_format_responses(&source, true).is_err());
    }

    #[test]
    fn backend_profile_preserves_official_codex_and_operator_owned_fields() {
        let source = body();
        for (provider, url) in [
            ("openai", "https://api.openai.com/v1/responses"),
            ("codex", "https://relay.test/responses"),
        ] {
            let mut prepared = source.clone();
            assert!(!finalize_codex_backend_profile(
                "openai:responses",
                provider,
                url,
                &mut prepared,
                false,
                None
            )
            .unwrap());
            assert_eq!(prepared, source);
        }
        let rules = json!([{"action":"set","path":"input","value":source["input"]},{"action":"set","path":"access_programs","value":["program"]}]);
        let mut prepared = source.clone();
        assert!(finalize_codex_backend_profile(
            "openai:responses",
            "openai",
            "https://api.openai.com.relay.test/v1/responses",
            &mut prepared,
            false,
            Some(&rules)
        )
        .unwrap());
        assert_eq!(prepared["input"], source["input"]);
        assert_eq!(prepared["access_programs"], source["access_programs"]);
        let mut strict = source.clone();
        assert!(finalize_codex_backend_profile(
            "openai:responses",
            "custom",
            "https://relay.test/v1/responses",
            &mut strict,
            true,
            None
        )
        .is_err());
        assert_eq!(strict, source);
    }

    #[test]
    fn cross_format_backend_items_do_not_create_empty_chat_turns() {
        let source = json!({"model":"m","access_programs":["program"],"input":[
            {"type":"other"},
            {"type":"configuration_update","reasoning":{"effort":"high"}},
            {"role":"user","content":"hi"}
        ]});
        let converted = crate::convert_request(
            "openai:responses",
            "openai:chat",
            &source,
            &crate::FormatContext::default(),
        )
        .unwrap();
        assert_eq!(
            converted["messages"],
            json!([{"role":"user","content":"hi"}])
        );
        assert_eq!(converted["reasoning_effort"], "high");
        assert!(converted.get("access_programs").is_none());
        let report = crate::request_conversion_report_for_emitted_body(
            "openai:responses",
            "openai:chat",
            &source,
            &converted,
        )
        .unwrap();
        assert!(report.actions.iter().any(|action| action.rule
            == crate::RequestConversionRule::CodexBackendFieldsOmitted
            && action.count == 3));
    }
}

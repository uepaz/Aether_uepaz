//! Historical Chat reasoning is provider-specific. Native Chat replay remains
//! transparent; only synthesized cross-format fields receive this profile.
use serde_json::Value;

#[allow(clippy::too_many_arguments)]
pub fn finalize_chat_reasoning_profile(
    format: &str,
    source_format: Option<&str>,
    provider_type: &str,
    upstream_url: &str,
    body: &mut Value,
    strict: bool,
    body_rules: Option<&Value>,
) -> Result<bool, &'static str> {
    if crate::normalize_api_format_alias(format) != "openai:chat"
        || source_format
            .is_none_or(|source| crate::normalize_api_format_alias(source) == "openai:chat")
    {
        return Ok(false);
    }
    let replay = replays_readable_reasoning(
        provider_type,
        upstream_url,
        body.get("model")
            .and_then(Value::as_str)
            .unwrap_or_default(),
    );
    let mut prepared = body.clone();
    let mut changed = false;
    if let Some(messages) = prepared.get_mut("messages").and_then(Value::as_array_mut) {
        for (index, message) in messages.iter_mut().enumerate() {
            if message.get("role").and_then(Value::as_str) != Some("assistant") {
                continue;
            }
            let Some(message) = message.as_object_mut() else {
                continue;
            };
            for field in ["reasoning_parts", "reasoning_content"] {
                if field == "reasoning_content" && replay {
                    continue;
                }
                if !super::proxy::rules::body_rules_handle_subtree(
                    body_rules,
                    &format!("messages[{index}].{field}"),
                ) {
                    changed |= message.remove(field).is_some();
                }
            }
        }
    }
    if changed && strict {
        return Err("cross-format Chat history reasoning requires an adaptation forbidden by strict_format_conversion");
    }
    if changed {
        *body = prepared;
    }
    Ok(changed)
}

fn replays_readable_reasoning(provider_type: &str, upstream_url: &str, model: &str) -> bool {
    let provider = provider_type.trim().to_ascii_lowercase();
    let model = model.trim().to_ascii_lowercase();
    let model_leaf = model.rsplit('/').next().unwrap_or_default();
    // The actual mapped name is needed for DeepSeek models behind relays.
    model.contains("deepseek")
        || model_leaf.starts_with("kimi-")
        || matches!(
            provider.as_str(),
            "deepseek"
                | "kimi"
                | "moonshot"
                | "command-code"
                | "commandcode"
                | "qoder"
                | "qoder-cn"
                | "devin"
        )
        || url::Url::parse(upstream_url).ok().is_some_and(|url| {
            url.host_str().is_some_and(|host| {
                host == "deepseek.com"
                    || host.ends_with(".deepseek.com")
                    || matches!(host, "api.moonshot.ai" | "api.moonshot.cn")
            })
        })
}

/// Remove only a field which an upstream explicitly rejected at this message.
/// Structured signatures and opaque state are not readable reasoning and cannot
/// be repaired by deleting a whole generic reasoning container.
pub fn remove_refused_message_reasoning(
    body: &Value,
    message_index: u32,
    field: &str,
) -> Option<Value> {
    if !matches!(
        field,
        "reasoning" | "reasoning_content" | "reasoning_details"
    ) {
        return None;
    }
    let message = body
        .get("messages")?
        .as_array()?
        .get(message_index as usize)?;
    if message.get("role")?.as_str()? != "assistant" || !readable_reasoning(message.get(field)?) {
        return None;
    }
    let mut repaired = body.clone();
    repaired
        .get_mut("messages")?
        .as_array_mut()?
        .get_mut(message_index as usize)?
        .as_object_mut()?
        .remove(field)?;
    Some(repaired)
}

pub fn remove_refused_reasoning_detail_index(
    body: &Value,
    message_index: u32,
    entry_index: u32,
) -> Option<Value> {
    let message = body
        .get("messages")?
        .as_array()?
        .get(message_index as usize)?;
    if message.get("role")?.as_str()? != "assistant" {
        return None;
    }
    let entry = message
        .get("reasoning_details")?
        .as_array()?
        .get(entry_index as usize)?;
    entry.get("index")?;
    if !readable_reasoning(&Value::Array(vec![entry.clone()])) {
        return None;
    }
    let mut repaired = body.clone();
    repaired
        .get_mut("messages")?
        .as_array_mut()?
        .get_mut(message_index as usize)?
        .get_mut("reasoning_details")?
        .as_array_mut()?
        .get_mut(entry_index as usize)?
        .as_object_mut()?
        .remove("index")?;
    Some(repaired)
}

fn readable_reasoning(value: &Value) -> bool {
    if let Some(text) = value.as_str() {
        return text.len() <= 1_048_576;
    }
    let Some(parts) = value.as_array().filter(|parts| parts.len() <= 128) else {
        return false;
    };
    let mut bytes = 0usize;
    parts.iter().all(|part| {
        let Some(part) = part.as_object() else {
            return false;
        };
        if !part.keys().all(|key| {
            matches!(
                key.as_str(),
                "type" | "text" | "summary" | "index" | "format"
            )
        }) || !matches!(
            part.get("type").and_then(Value::as_str),
            Some("text" | "summary" | "reasoning.text" | "reasoning.summary")
        ) {
            return false;
        }
        if ["text", "summary", "format"].iter().any(|field| {
            part.get(*field)
                .is_some_and(|value| !value.is_null() && !value.is_string())
        }) || part
            .get("index")
            .is_some_and(|value| !value.is_null() && !value.is_number())
        {
            return false;
        }
        let Some(text) = part
            .get("text")
            .or_else(|| part.get("summary"))
            .and_then(Value::as_str)
        else {
            return false;
        };
        bytes = bytes.saturating_add(text.len());
        bytes <= 1_048_576
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn foreign_chat_reasoning_is_scoped_but_native_replay_stays_intact() {
        let original = json!({"model":"generic","messages":[{"role":"assistant","content":null,
            "reasoning_content":"readable","reasoning_parts":[{"type":"redacted_thinking","data":"sealed"}],
            "tool_calls":[{"id":"c","type":"function","function":{"name":"echo","arguments":"{}"}}]}]});
        for source in [None, Some("openai:chat")] {
            let mut body = original.clone();
            assert!(!finalize_chat_reasoning_profile(
                "openai:chat",
                source,
                "custom",
                "https://relay.test/v1/chat/completions",
                &mut body,
                false,
                None
            )
            .unwrap());
            assert_eq!(body, original);
        }
        for model in ["generic", "relay/deepseek-v4", "relay/kimi-k2-thinking"] {
            let mut body = original.clone();
            body["model"] = model.into();
            assert!(finalize_chat_reasoning_profile(
                "openai:chat",
                Some("claude:messages"),
                "custom",
                "https://relay.test/v1/chat/completions",
                &mut body,
                false,
                None
            )
            .unwrap());
            assert!(body["messages"][0].get("reasoning_parts").is_none());
            assert_eq!(
                body["messages"][0].get("reasoning_content").is_some(),
                model != "generic"
            );
            assert_eq!(
                body["messages"][0]["tool_calls"],
                original["messages"][0]["tool_calls"]
            );
        }
        let mut strict = original.clone();
        assert!(finalize_chat_reasoning_profile(
            "openai:chat",
            Some("claude:messages"),
            "custom",
            "https://relay.test/v1/chat/completions",
            &mut strict,
            true,
            None
        )
        .is_err());
        assert_eq!(strict, original);
        let rules = json!([{"action":"set","path":"messages[0]","value":original["messages"][0]}]);
        assert!(!finalize_chat_reasoning_profile(
            "openai:chat",
            Some("claude:messages"),
            "custom",
            "https://relay.test/v1/chat/completions",
            &mut strict,
            false,
            Some(&rules)
        )
        .unwrap());
        assert_eq!(strict, original);
    }

    #[test]
    fn refused_reasoning_is_exactly_local_and_never_removes_opaque_state() {
        let original = json!({"messages":[
            {"role":"assistant","reasoning_content":"keep"},
            {"role":"assistant","reasoning_details":[{"type":"reasoning.text","text":"remove"}],"tool_calls":[{"function":{"arguments":"{\"reasoning_details\":\"business\"}"}}]},
            {"role":"assistant","reasoning_details":[{"type":"reasoning.encrypted","data":"sealed"}]}
        ]});
        let repaired = remove_refused_message_reasoning(&original, 1, "reasoning_details").unwrap();
        assert!(repaired["messages"][1].get("reasoning_details").is_none());
        assert_eq!(repaired["messages"][0], original["messages"][0]);
        assert_eq!(
            repaired["messages"][1]["tool_calls"],
            original["messages"][1]["tool_calls"]
        );
        assert_eq!(repaired["messages"][2], original["messages"][2]);
        assert!(remove_refused_message_reasoning(&original, 2, "reasoning_details").is_none());
        assert!(remove_refused_message_reasoning(&original, 1, "reasoning_parts").is_none());
    }

    #[test]
    fn refused_stream_index_removes_only_the_located_readable_entry_index() {
        let original = json!({"messages":[{"role":"assistant","reasoning_details":[
            {"type":"reasoning.text","text":"keep","index":0},
            {"type":"reasoning.summary","summary":"keep too","index":2},
            {"type":"reasoning.encrypted","data":"sealed","index":3}
        ]}]});
        let repaired = remove_refused_reasoning_detail_index(&original, 0, 1).unwrap();
        assert_eq!(
            repaired["messages"][0]["reasoning_details"][0],
            original["messages"][0]["reasoning_details"][0]
        );
        assert_eq!(
            repaired["messages"][0]["reasoning_details"][1],
            json!({"type":"reasoning.summary","summary":"keep too"})
        );
        assert_eq!(
            repaired["messages"][0]["reasoning_details"][2],
            original["messages"][0]["reasoning_details"][2]
        );
        assert!(remove_refused_reasoning_detail_index(&original, 0, 2).is_none());
    }

    #[test]
    fn final_profile_observes_cross_format_reasoning_and_guards_signed_bodies() {
        let source = json!({"model":"generic","input":[
            {"type":"reasoning","id":"rs","encrypted_content":"sealed","summary":[{"type":"summary_text","text":"plan"}]},
            {"type":"function_call","call_id":"c","name":"echo","arguments":"{}"}
        ]});
        let converted = crate::convert_request(
            "openai:responses",
            "openai:chat",
            &source,
            &crate::FormatContext::default(),
        )
        .unwrap();
        for signed in [false, true] {
            let headers = if signed {
                std::collections::BTreeMap::from([("content-digest".into(), "signed".into())])
            } else {
                std::collections::BTreeMap::new()
            };
            let mut body = converted.clone();
            let result = crate::provider_compat::request_profile::finalize_request_profile(
                crate::provider_compat::request_profile::RequestProfileContext {
                    format: "openai:chat",
                    source_format: Some("openai:responses"),
                    provider_type: "custom",
                    upstream_url: "https://relay.test/v1/chat/completions",
                    strict: false,
                    body_rules: None,
                    headers: &headers,
                    header_rules: None,
                    reasoning_carry_scope: None,
                },
                &mut body,
            );
            if signed {
                assert!(result.is_err());
                assert_eq!(body, converted);
            } else {
                assert!(result.unwrap());
                let report = crate::request_conversion_report_for_emitted_body(
                    "openai:responses",
                    "openai:chat",
                    &source,
                    &body,
                )
                .unwrap();
                assert!(report.actions.iter().any(|action| action.rule
                    == crate::RequestConversionRule::ChatHistoryReasoningScoped
                    && action.count == 2));
                assert_eq!(body["messages"][0]["tool_calls"][0]["id"], "c");
            }
        }
    }
}

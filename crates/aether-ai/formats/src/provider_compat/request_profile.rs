//! Final body compatibility shared by native and converted planner paths.
//! Rules run once, after operator edits; body-bound authentication is never reused
//! after a mutation. xAI rules are scoped to the official destination host.
use std::collections::BTreeMap;

use serde_json::Value;

pub struct RequestProfileContext<'a> {
    pub format: &'a str,
    /// Actual source protocol, including compatibility-shaped endpoint input.
    /// Missing provenance preserves native Chat history rather than guessing.
    pub source_format: Option<&'a str>,
    pub provider_type: &'a str,
    pub upstream_url: &'a str,
    pub strict: bool,
    pub body_rules: Option<&'a Value>,
    pub headers: &'a BTreeMap<String, String>,
    pub header_rules: Option<&'a Value>,
    /// Private scope computed by the gateway, never taken from client JSON.
    pub reasoning_carry_scope: Option<&'a str>,
}

pub fn finalize_request_profile(
    context: RequestProfileContext<'_>,
    body: &mut Value,
) -> Result<bool, &'static str> {
    let mut prepared = body.clone();
    super::tool_schema::finalize_tool_schema_profile(
        context.format,
        context.provider_type,
        &mut prepared,
        context.strict,
        context.body_rules,
    )?;
    if !context.strict
        && crate::normalize_api_format_alias(context.format) == "openai:responses"
        && !super::proxy::rules::body_rules_handle_subtree(context.body_rules, "input")
    {
        if let Some(owner) = context.reasoning_carry_scope {
            super::reasoning_carry::restore_carried_reasoning_in_responses_request(
                &mut prepared,
                owner,
            );
        }
    }
    if url::Url::parse(context.upstream_url)
        .ok()
        .is_some_and(|url| url.scheme() == "https" && url.host_str() == Some("api.x.ai"))
    {
        prepare_xai_body(
            context.format,
            &mut prepared,
            context.strict,
            context.body_rules,
        )?;
    }
    super::codex_backend::finalize_codex_backend_profile(
        context.format,
        context.provider_type,
        context.upstream_url,
        &mut prepared,
        context.strict,
        context.body_rules,
    )?;
    super::chat_reasoning::finalize_chat_reasoning_profile(
        context.format,
        context.source_format,
        context.provider_type,
        context.upstream_url,
        &mut prepared,
        context.strict,
        context.body_rules,
    )?;
    super::custom_tools::finalize_custom_tools_profile(
        context.format,
        context.source_format,
        context.provider_type,
        context.upstream_url,
        &mut prepared,
        context.strict,
        context.body_rules,
    )?;
    prepare_billing_line(&context, &mut prepared)?;
    let model = prepared
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    super::gemini_signature::finalize_request(
        context.format,
        context.source_format,
        &model,
        context.provider_type,
        context.upstream_url,
        context.reasoning_carry_scope,
        &mut prepared,
        context.strict,
        context.body_rules,
    )?;
    super::gemini_signature::prepare_unsigned_official_chat_history(
        context.format,
        &model,
        context.upstream_url,
        &mut prepared,
        context.strict,
        context.body_rules,
    )?;
    if prepared == *body {
        return Ok(false);
    }
    if context.headers.iter().any(|(name, value)| {
        matches!(
            name.to_ascii_lowercase().as_str(),
            "content-md5"
                | "digest"
                | "content-digest"
                | "signature"
                | "signature-input"
                | "x-amz-content-sha256"
        ) || (name.eq_ignore_ascii_case("authorization") && value.starts_with("AWS4-"))
    }) || context
        .header_rules
        .and_then(Value::as_array)
        .is_some_and(|rules| {
            rules.iter().any(|rule| {
                rule.get("enabled").and_then(Value::as_bool) != Some(false)
                    && ["name", "key", "from", "to"].iter().any(|field| {
                        rule.get(field).and_then(Value::as_str).is_some_and(|name| {
                            matches!(
                                name.to_ascii_lowercase().as_str(),
                                "content-length"
                                    | "content-encoding"
                                    | "content-type"
                                    | "transfer-encoding"
                            )
                        })
                    })
            })
        })
    {
        return Err("request body compatibility requires provider authentication or fixed headers to be prepared again");
    }
    *body = prepared;
    Ok(true)
}

/// Claude Code's changing billing preamble is meaningful only to Claude.
/// Match a complete metadata line, never similar words in a user instruction.
fn prepare_billing_line(
    context: &RequestProfileContext<'_>,
    body: &mut Value,
) -> Result<(), &'static str> {
    if crate::normalize_api_format_alias(context.format) != "claude:messages"
        || context.provider_type.eq_ignore_ascii_case("claude_code")
        || super::proxy::rules::body_rules_handle_subtree(context.body_rules, "system")
    {
        return Ok(());
    }
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if model.is_empty() || super::prompt_cache::is_claude_model(model) {
        return Ok(());
    }
    fn cut(text: &str) -> Option<&str> {
        static LINE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let pattern = LINE.get_or_init(|| {
            regex::Regex::new(r"^x-anthropic-billing-header:(\s*[A-Za-z_]+=[^;\s]*;)*\s*$")
                .expect("constant billing pattern")
        });
        let (line, rest) = text.split_once('\n').unwrap_or((text, ""));
        pattern.is_match(line).then_some(rest)
    }
    let Some(system) = body.get_mut("system") else {
        return Ok(());
    };
    let before = system.clone();
    if let Some(text) = system.as_str() {
        if let Some(rest) = cut(text) {
            *system = Value::String(rest.to_owned());
        }
    } else if let Some(blocks) = system.as_array_mut() {
        let mut index = 0;
        blocks.retain_mut(|block| {
            let first = index == 0;
            index += 1;
            if block.get("type").and_then(Value::as_str) != Some("text") {
                return true;
            }
            let Some(text) = block.get("text").and_then(Value::as_str) else {
                return true;
            };
            let Some(rest) = cut(text) else {
                return true;
            };
            if !first && !rest.is_empty() {
                return true;
            }
            if rest.is_empty() {
                // An explicit breakpoint has no safe replacement position.
                // Preserve it rather than silently changing the user's cache.
                return block.get("cache_control").is_some();
            }
            block["text"] = Value::String(rest.to_owned());
            true
        });
    }
    if *system != before && context.strict {
        return Err("removing a Claude billing preamble requires permissive conversion");
    }
    if *system != before
        && (system.as_str() == Some("") || system.as_array().is_some_and(Vec::is_empty))
    {
        body.as_object_mut()
            .expect("request object")
            .remove("system");
    }
    Ok(())
}

// Behavior verified against magpie 0d310af/internal/gateway/xai_body.go.
// Follow schema positions only: examples, enum values and defaults are user data.
pub(crate) fn fill_required(schema: &mut Value) -> bool {
    fn visit(value: &mut Value, depth: usize, remaining: &mut usize) -> bool {
        if depth > 64 || *remaining == 0 {
            return false;
        }
        *remaining -= 1;
        let Some(object) = value.as_object_mut() else {
            return false;
        };
        let is_object = object.get("type").is_some_and(|value| {
            value.as_str() == Some("object")
                || value
                    .as_array()
                    .is_some_and(|types| types.iter().any(|ty| ty.as_str() == Some("object")))
        });
        let mut changed = false;
        if object.get("required").is_none_or(Value::is_null) {
            if is_object {
                object.insert("required".into(), Value::Array(Vec::new()));
                changed = true;
            } else if object.remove("required").is_some() {
                changed = true;
            }
        }
        for key in [
            "properties",
            "patternProperties",
            "$defs",
            "definitions",
            "dependentSchemas",
        ] {
            if let Some(children) = object.get_mut(key).and_then(Value::as_object_mut) {
                for child in children.values_mut() {
                    changed |= visit(child, depth + 1, remaining);
                }
            }
        }
        for key in [
            "items",
            "prefixItems",
            "additionalItems",
            "additionalProperties",
            "unevaluatedItems",
            "unevaluatedProperties",
            "contains",
            "propertyNames",
            "not",
            "if",
            "then",
            "else",
            "anyOf",
            "oneOf",
            "allOf",
            "contentSchema",
        ] {
            if let Some(child) = object.get_mut(key) {
                if let Some(children) = child.as_array_mut() {
                    for child in children {
                        changed |= visit(child, depth + 1, remaining);
                    }
                } else {
                    changed |= visit(child, depth + 1, remaining);
                }
            }
        }
        changed
    }
    visit(schema, 0, &mut 8192)
}

fn prepare_xai_body(
    format: &str,
    body: &mut Value,
    strict: bool,
    rules: Option<&Value>,
) -> Result<(), &'static str> {
    let format = crate::normalize_api_format_alias(format);
    if !matches!(
        format.as_str(),
        "openai:chat" | "openai:responses" | "openai:responses:compact" | "claude:messages"
    ) {
        return Ok(());
    }
    let owns = |path| super::proxy::rules::body_rules_handle_subtree(rules, path);
    super::tool_schema::visit_tools_with_rules(&format, body, rules, &mut |tool, key| {
        tool.get_mut(key).is_some_and(fill_required)
    });
    let stop = match format.as_str() {
        "openai:chat" => Some("stop"),
        "claude:messages" => Some("stop_sequences"),
        _ => None,
    };
    if let Some(key) = stop.filter(|key| !owns(key)) {
        if body.get(key).is_some_and(|value| {
            !value.is_null()
                && !value.as_str().is_some_and(str::is_empty)
                && !value.as_array().is_some_and(Vec::is_empty)
        }) {
            if strict {
                return Err("xAI stop sequences require a lossy adaptation forbidden by strict_format_conversion");
            }
            if let Some(object) = body.as_object_mut() {
                object.remove(key);
            }
        }
    }
    if format.starts_with("openai:responses") && !owns("input") {
        if let Some(items) = body.get_mut("input").and_then(Value::as_array_mut) {
            for item in items {
                if item.get("type").and_then(Value::as_str) == Some("reasoning")
                    && item.get("content").is_some_and(Value::is_null)
                {
                    item.as_object_mut().unwrap().remove("content");
                }
            }
        }
    }
    if format == "claude:messages" && !owns("system") && !owns("messages") {
        let has_system = body
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|messages| {
                messages
                    .iter()
                    .any(|message| message.get("role").and_then(Value::as_str) == Some("system"))
            });
        if has_system {
            if strict {
                return Err("xAI system turns require a lossy adaptation forbidden by strict_format_conversion");
            }
            fn blocks(content: Option<Value>) -> Vec<Value> {
                match content {
                    Some(Value::Array(blocks)) => blocks,
                    Some(Value::String(text)) if !text.is_empty() => {
                        vec![serde_json::json!({"type":"text","text":text})]
                    }
                    _ => Vec::new(),
                }
            }
            let object = body.as_object_mut().unwrap();
            let mut system = blocks(object.remove("system"));
            let messages = object
                .get_mut("messages")
                .and_then(Value::as_array_mut)
                .unwrap();
            messages.retain(|message| {
                if message.get("role").and_then(Value::as_str) != Some("system") {
                    return true;
                }
                system.extend(blocks(message.get("content").cloned()));
                false
            });
            if !system.is_empty() {
                object.insert("system".into(), Value::Array(system));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reasoning_carry_final_profile_restores_state_and_respects_guards() {
        let owner = "final-profile-reasoning-owner";
        let provider = json!({"id":"r","model":"m","status":"completed","output":[
            {"type":"reasoning","id":"rs","summary":[],"encrypted_content":"sealed"},
            {"type":"function_call","call_id":"original","name":"echo","arguments":"{}"}
        ]});
        let context = crate::FormatContext::default().with_report_context(json!({
            "client_api_format":"openai:chat","provider_api_format":"openai:responses",
            "reasoning_carry_scope":owner
        }));
        let client =
            crate::convert_response("openai:responses", "openai:chat", &provider, &context)
                .unwrap();
        let id = client
            .pointer("/choices/0/message/tool_calls/0/id")
            .unwrap();
        assert!(id.as_str().unwrap().starts_with("call_aer1_"));
        let input = json!({"model":"m","input":[
            {"type":"function_call","call_id":id,"name":"echo","arguments":"{}"},
            {"type":"function_call_output","call_id":id,"output":"ok"}
        ]});
        let rules = json!([{"action":"set","path":"input","value":input["input"]}]);
        let fixed = json!([{"action":"set","name":"content-length","value":"99"}]);
        for (strict, owned, signed, fixed_headers, scope) in [
            (false, false, false, false, Some(owner)),
            (true, false, false, false, Some(owner)),
            (false, true, false, false, Some(owner)),
            (false, false, true, false, Some(owner)),
            (false, false, false, true, Some(owner)),
            (false, false, false, false, Some("other-account")),
            (false, false, false, false, None),
        ] {
            let headers = if signed {
                BTreeMap::from([("content-digest".into(), "signed".into())])
            } else {
                BTreeMap::new()
            };
            let mut body = input.clone();
            let result = finalize_request_profile(
                RequestProfileContext {
                    format: "openai:responses",
                    source_format: Some("openai:responses"),
                    provider_type: "openai",
                    upstream_url: "https://example.test/v1/responses",
                    strict,
                    body_rules: owned.then_some(&rules),
                    headers: &headers,
                    header_rules: fixed_headers.then_some(&fixed),
                    reasoning_carry_scope: scope,
                },
                &mut body,
            );
            if signed || fixed_headers {
                assert!(result.is_err());
                assert_eq!(body, input);
            } else if strict || owned || scope != Some(owner) {
                assert!(!result.unwrap());
                assert_eq!(body, input);
            } else {
                assert!(result.unwrap());
                assert_eq!(body["input"][0], provider["output"][0]);
                assert_eq!(body["input"][1]["call_id"], "original");
                assert_eq!(body["input"][2]["call_id"], "original");
            }
        }
    }

    fn prepare(
        format: &str,
        url: &str,
        body: &mut Value,
        strict: bool,
        rules: Option<&Value>,
        headers: &BTreeMap<String, String>,
        header_rules: Option<&Value>,
    ) -> Result<bool, &'static str> {
        finalize_request_profile(
            RequestProfileContext {
                format,
                source_format: Some(format),
                provider_type: "openai",
                upstream_url: url,
                strict,
                body_rules: rules,
                headers,
                header_rules,
                reasoning_carry_scope: None,
            },
            body,
        )
    }

    #[test]
    fn billing_metadata_is_removed_only_for_non_claude_messages_and_respects_ownership() {
        let line = "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=abcd;";
        let source = json!({"model":"deepseek-v4","system":[
            {"type":"text","text":format!("{line}\nKeep all whitespace.  \n"),"cache_control":{"type":"ephemeral"}},
            {"type":"text","text":line},
            {"type":"text","text":"User text: x-anthropic-billing-header: not metadata"}
        ]});
        let headers = BTreeMap::new();
        let mut body = source.clone();
        assert!(prepare(
            "claude:messages",
            "https://relay.test/v1/messages",
            &mut body,
            false,
            None,
            &headers,
            None
        )
        .unwrap());
        assert_eq!(body["system"].as_array().unwrap().len(), 2);
        assert_eq!(body["system"][0]["text"], "Keep all whitespace.  \n");
        assert_eq!(
            body["system"][0]["cache_control"],
            source["system"][0]["cache_control"]
        );
        assert_eq!(body["system"][1], source["system"][2]);
        let rules = json!([{"action":"set","path":"system","value":source["system"]}]);
        let signed = BTreeMap::from([("content-digest".into(), "bound".into())]);
        for (strict, managed, digest) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            let mut guarded = source.clone();
            let result = prepare(
                "claude:messages",
                "https://relay.test/v1/messages",
                &mut guarded,
                strict,
                managed.then_some(&rules),
                if digest { &signed } else { &headers },
                None,
            );
            if managed {
                assert!(!result.unwrap());
            } else {
                assert!(result.is_err());
            }
            assert_eq!(guarded, source);
        }
        for model in ["claude-sonnet-4-5", "anthropic.claude-sonnet-4-5", ""] {
            let mut native = source.clone();
            native["model"] = model.into();
            let before = native.clone();
            assert!(!prepare(
                "claude:messages",
                "https://relay.test/v1/messages",
                &mut native,
                false,
                None,
                &headers,
                None
            )
            .unwrap());
            assert_eq!(native, before);
        }
        let mut transport = source.clone();
        assert!(!finalize_request_profile(
            RequestProfileContext {
                format: "claude:messages",
                source_format: Some("claude:messages"),
                provider_type: "claude_code",
                upstream_url: "https://relay.test/v1/messages",
                strict: false,
                body_rules: None,
                headers: &headers,
                header_rules: None,
                reasoning_carry_scope: None,
            },
            &mut transport
        )
        .unwrap());
        assert_eq!(transport, source);
    }

    #[test]
    fn official_xai_schema_and_stop_are_prepared_at_the_final_boundary() {
        let mut body = json!({"model":"grok-test","messages":[{"role":"user","content":"hi"}],
        "stop":["END"],"tools":[{"type":"function","function":{"name":"echo","parameters":{
            "type":"object","properties":{"value":{"type":"object","required":null}}
        }}}]});
        assert!(finalize_request_profile(
            RequestProfileContext {
                format: "openai:chat",
                source_format: Some("openai:chat"),
                provider_type: "openai",
                upstream_url: "https://api.x.ai/v1/chat/completions",
                strict: false,
                body_rules: None,
                headers: &BTreeMap::new(),
                header_rules: None,
                reasoning_carry_scope: None,
            },
            &mut body
        )
        .unwrap());
        assert!(body.get("stop").is_none());
        assert_eq!(
            body.pointer("/tools/0/function/parameters/required"),
            Some(&json!([]))
        );
        assert_eq!(
            body.pointer("/tools/0/function/parameters/properties/value/required"),
            Some(&json!([]))
        );
    }

    #[test]
    fn xai_rules_are_host_scoped_idempotent_and_strict_is_atomic() {
        let original = json!({"messages":[],"stop":"END","tools":[{"function":{"parameters":{"type":"object"}}}]});
        for url in [
            "https://relay.test/v1",
            "https://api.x.ai.example/v1",
            "https://api.x.ai@relay.test/v1",
            "http://api.x.ai/v1",
        ] {
            let mut body = original.clone();
            assert!(!prepare(
                "openai:chat",
                url,
                &mut body,
                false,
                None,
                &BTreeMap::new(),
                None
            )
            .unwrap());
            assert_eq!(body, original);
        }
        let mut body = original.clone();
        assert!(prepare(
            "openai:chat",
            "https://api.x.ai/v1",
            &mut body,
            true,
            None,
            &BTreeMap::new(),
            None
        )
        .is_err());
        assert_eq!(body, original);
        assert!(prepare(
            "openai:chat",
            "https://api.x.ai/v1",
            &mut body,
            false,
            None,
            &BTreeMap::new(),
            None
        )
        .unwrap());
        assert!(!prepare(
            "openai:chat",
            "https://api.x.ai/v1",
            &mut body,
            false,
            None,
            &BTreeMap::new(),
            None
        )
        .unwrap());
        for empty in [Value::Null, json!(""), json!([])] {
            let mut body = json!({"messages":[],"stop":empty});
            assert!(!prepare(
                "openai:chat",
                "https://api.x.ai/v1",
                &mut body,
                true,
                None,
                &BTreeMap::new(),
                None
            )
            .unwrap());
            assert_eq!(body["stop"], empty);
        }
    }

    #[test]
    fn required_visits_schema_positions_and_preserves_data_and_valid_required() {
        let data = json!({"type":"object","required":null,"properties":{"x":{"type":"object"}}});
        let mut schema = json!({"type":["object","null"],"required":["x"],
            "properties":{"x":{"type":"array","required":null,"items":[{"type":"object"}]}},
            "$defs":{"empty":{"type":"object"}},"allOf":[{"type":"object"}],
            "default":data,"examples":[data],"enum":[data]});
        assert!(fill_required(&mut schema));
        assert_eq!(schema["required"], json!(["x"]));
        assert!(schema["properties"]["x"].get("required").is_none());
        assert_eq!(
            schema.pointer("/properties/x/items/0/required"),
            Some(&json!([]))
        );
        assert_eq!(schema.pointer("/$defs/empty/required"), Some(&json!([])));
        assert_eq!(schema.pointer("/allOf/0/required"), Some(&json!([])));
        assert_eq!(schema["default"], data);
        assert_eq!(schema["examples"], json!([data]));
        assert_eq!(schema["enum"], json!([data]));
        assert!(!fill_required(&mut schema));
    }

    #[test]
    fn xai_messages_count_tokens_and_responses_receive_the_same_profile() {
        for url in [
            "https://api.x.ai/v1/messages",
            "https://api.x.ai/v1/messages/count_tokens",
        ] {
            let mut body = json!({"system":"first","messages":[{"role":"user","content":"hi"},{"role":"system","content":[{"type":"text","text":"later"}]}],
                "stop_sequences":["END"],"tools":[{"name":"echo","input_schema":{"type":"object"}}]});
            assert!(prepare(
                "claude:messages",
                url,
                &mut body,
                false,
                None,
                &BTreeMap::new(),
                None
            )
            .unwrap());
            assert_eq!(
                body["system"],
                json!([{"type":"text","text":"first"},{"type":"text","text":"later"}])
            );
            assert_eq!(body["messages"].as_array().unwrap().len(), 1);
            assert!(body.get("stop_sequences").is_none());
            assert_eq!(
                body.pointer("/tools/0/input_schema/required"),
                Some(&json!([]))
            );
        }
        let mut body = json!({"input":[{"type":"reasoning","content":null,"encrypted_content":"opaque"},{"type":"message","content":null}],
            "tools":[{"type":"function","name":"echo","parameters":{"type":"object"}}]});
        assert!(prepare(
            "openai:responses",
            "https://api.x.ai/v1/responses",
            &mut body,
            true,
            None,
            &BTreeMap::new(),
            None
        )
        .unwrap());
        assert!(body["input"][0].get("content").is_none());
        assert_eq!(body["input"][0]["encrypted_content"], "opaque");
        assert_eq!(body["input"][1]["content"], Value::Null);
        assert_eq!(
            body.pointer("/tools/0/parameters/required"),
            Some(&json!([]))
        );
    }

    #[test]
    fn xai_profile_fills_loaded_and_namespace_tools_with_independent_rule_ownership() {
        let function = json!({"type":"function","name":"lookup","parameters":{"type":"object","required":null}});
        let namespace = json!({"type":"namespace","name":"catalog","description":"Catalog tools","tools":[function]});
        let original = json!({"tools":[namespace],"input":[
            {"type":"additional_tools","role":"developer","tools":[namespace]},
            {"type":"tool_search_output","call_id":"search","tools":[function]},
            {"type":"unknown","tools":[function]}
        ]});
        for owned in [None, Some("tools"), Some("input")] {
            let rules =
                owned.map(|path| json!([{"action":"set","path":path,"value":original[path]}]));
            let mut body = original.clone();
            assert!(prepare(
                "openai:responses",
                "https://api.x.ai/v1/responses",
                &mut body,
                true,
                rules.as_ref(),
                &BTreeMap::new(),
                None
            )
            .unwrap());
            let top = body
                .pointer("/tools/0/tools/0/parameters/required")
                .unwrap();
            assert_eq!(
                *top,
                if owned == Some("tools") {
                    Value::Null
                } else {
                    json!([])
                }
            );
            for path in [
                "/input/0/tools/0/tools/0/parameters/required",
                "/input/1/tools/0/parameters/required",
            ] {
                assert_eq!(
                    *body.pointer(path).unwrap(),
                    if owned == Some("input") {
                        Value::Null
                    } else {
                        json!([])
                    }
                );
            }
            assert_eq!(body["input"][2], original["input"][2]);
        }
    }

    #[test]
    fn operator_subtrees_and_body_bound_authentication_are_protected() {
        let original = json!({"messages":[],"stop":"END","tools":[{"function":{"parameters":{"type":"object"}}}]});
        let rules = json!([{"action":"set","path":"tools[0].function.parameters.required","value":null},{"action":"set","path":"stop","value":"END"}]);
        let mut body = original.clone();
        assert!(!prepare(
            "openai:chat",
            "https://api.x.ai/v1",
            &mut body,
            false,
            Some(&rules),
            &BTreeMap::new(),
            None
        )
        .unwrap());
        assert_eq!(body, original);
        for name in [
            "content-md5",
            "Content-Digest",
            "signature",
            "x-amz-content-sha256",
        ] {
            let headers = BTreeMap::from([(name.into(), "signed".into())]);
            assert!(prepare(
                "openai:chat",
                "https://api.x.ai/v1",
                &mut body,
                false,
                None,
                &headers,
                None
            )
            .is_err());
            assert_eq!(body, original);
        }
        let rules = json!([{"action":"set","name":"content-length","value":"100"}]);
        assert!(prepare(
            "openai:chat",
            "https://api.x.ai/v1",
            &mut body,
            false,
            None,
            &BTreeMap::new(),
            Some(&rules)
        )
        .is_err());
        assert_eq!(body, original);
    }
}

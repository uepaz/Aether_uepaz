use super::*;
use crate::RequestConversionRule;
use serde_json::json;

fn convert(source: &str, target: &str, body: &Value) -> Value {
    convert_request(source, target, body, &FormatContext::default()).expect("compatible request")
}

#[test]
fn claude_structured_output_maps_both_ways_and_merges_effort() {
    let schema = json!({"type":"object","properties":{"mode":{"const":"ok"}},"required":["mode"],"additionalProperties":false});
    let claude = json!({"model":"claude-sonnet","max_tokens":8192,"messages":[{"role":"user","content":"answer"}],
        "output_config":{"format":{"type":"json_schema","schema":schema}}});
    let chat = convert("claude:messages", "openai:chat", &claude);
    assert_eq!(chat["response_format"]["json_schema"]["schema"], schema);
    assert!(
        chat.get("reasoning_effort").is_none(),
        "a format alone does not enable thinking"
    );
    let responses = convert("claude:messages", "openai:responses", &claude);
    assert_eq!(responses["text"]["format"]["schema"], schema);
    let gemini = convert("claude:messages", "gemini:generate_content", &claude);
    assert_eq!(gemini["generationConfig"]["responseJsonSchema"], schema);
    let mut chat = chat;
    chat["reasoning_effort"] = json!("high");
    let back = convert("openai:chat", "claude:messages", &chat);
    assert_eq!(back["output_config"]["format"]["schema"], schema);
    assert!(back["output_config"]["effort"].is_string());
    assert_eq!(back["thinking"]["type"], "enabled");
}

#[test]
fn late_instructions_stay_after_the_answer_in_direct_and_production_three_hop_paths() {
    let chat = json!({"model":"m","messages":[{"role":"system","content":"prefix"},
        {"role":"user","content":"first"},{"role":"assistant","content":"answer"},
        {"role":"developer","content":"late reminder"},{"role":"user","content":"next"}]});
    let responses = convert("openai:chat", "openai:responses", &chat);
    assert!(!responses["instructions"]
        .to_string()
        .contains("late reminder"));
    assert!(responses["input"].to_string().contains("late reminder"));
    for target in ["claude:messages", "gemini:generate_content"] {
        let direct = convert("openai:chat", target, &chat);
        let direct_responses = convert("openai:responses", target, &responses);
        let production = crate::formats::shared::standard_normalize::build_cross_format_openai_responses_request_body(
            &responses, "m", "openai:responses", target, false,
        ).expect("production Responses builder");
        for body in [direct, direct_responses, production] {
            let system = if target == "claude:messages" {
                &body["system"]
            } else {
                &body["systemInstruction"]
            };
            assert!(!system.to_string().contains("late reminder"));
            let turns = if target == "claude:messages" {
                &body["messages"]
            } else {
                &body["contents"]
            };
            let turns = turns.as_array().unwrap();
            let answer = turns
                .iter()
                .position(|turn| turn.to_string().contains("answer"))
                .unwrap();
            let late = turns
                .iter()
                .position(|turn| turn.to_string().contains("late reminder"))
                .unwrap();
            assert!(late > answer, "{target}: {body}");
            assert!(turns[late].to_string().contains("system-reminder"));
        }
    }
}

#[test]
fn claude_thinking_off_small_cap_and_sampling_are_coordinated() {
    for source in ["openai:chat", "openai:responses"] {
        for (effort, cap) in [("none", 10000), ("high", 1000), ("high", 5000)] {
            let body = if source == "openai:chat" {
                json!({"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":effort,"max_tokens":cap,"temperature":0.5,"top_p":0.8})
            } else {
                json!({"model":"m","input":"hi","reasoning":{"effort":effort},"max_output_tokens":cap,"temperature":0.5,"top_p":0.8})
            };
            let out = convert(source, "claude:messages", &body);
            assert_eq!(out["max_tokens"], cap);
            if effort == "none" || cap == 1000 {
                assert_eq!(out["thinking"]["type"], "disabled", "{out}");
                assert!(out["thinking"].get("budget_tokens").is_none());
                assert_eq!(out["temperature"], 0.5);
                assert!(out.get("top_p").is_none());
                if effort == "none" {
                    assert!(out["output_config"].get("effort").is_none());
                }
            } else {
                assert_eq!(out["thinking"]["type"], "enabled");
                assert!(out["thinking"]["budget_tokens"].as_u64().unwrap() <= (cap - 1024) as u64);
                assert!(out.get("temperature").is_none());
                assert!(out.get("top_p").is_none());
            }
        }
    }
}

#[test]
fn ordinary_gemini_preserves_schema_and_private_boundary_receives_original_schema() {
    let schema = json!({"type":"object","properties":{"mode":{"const":"fast"},"x":{"type":"integer","enum":[1,2]}},"additionalProperties":false});
    let body = json!({"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":schema,"strict":true}}]});
    let normal = convert("openai:chat", "gemini:generate_content", &body);
    assert_eq!(
        normal["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"],
        schema
    );
    assert!(normal["tools"][0]["functionDeclarations"][0]
        .get("parameters")
        .is_none());
    let ctx = FormatContext {
        preserve_gemini_tool_schemas: true,
        ..Default::default()
    };
    let private = convert_request("openai:chat", "gemini:generate_content", &body, &ctx).unwrap();
    assert_eq!(
        private["tools"][0]["functionDeclarations"][0]["parameters"],
        schema
    );
    let mut structured = body;
    structured["response_format"] =
        json!({"type":"json_schema","json_schema":{"name":"answer","schema":schema}});
    let private =
        convert_request("openai:chat", "gemini:generate_content", &structured, &ctx).unwrap();
    assert!(private["generationConfig"].get("responseSchema").is_some());
    assert!(private["generationConfig"]
        .get("responseJsonSchema")
        .is_none());
}

#[test]
fn inbound_reasoning_aliases_are_consumed_once_in_priority_order() {
    for (fields, expected) in [
        (json!({"reasoning":"first"}), "first"),
        (
            json!({"reasoning_details":[{"text":"first"},{"summary":"second"}]}),
            "firstsecond",
        ),
        (
            json!({"reasoning_content":"preferred","reasoning":"duplicate","reasoning_details":[{"text":"duplicate"}]}),
            "preferred",
        ),
    ] {
        let mut message = json!({"role":"assistant","content":"answer"});
        message
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let body = json!({"model":"m","messages":[message]});
        let parsed = parse_request("openai:chat", &body, &FormatContext::default()).unwrap();
        let thoughts = parsed.messages[0]
            .content
            .iter()
            .filter_map(|block| match block {
                CanonicalContentBlock::Thinking { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(thoughts, vec![expected]);
        let gemini = convert("openai:chat", "gemini:generate_content", &body);
        assert_eq!(gemini["contents"][0]["parts"][0]["text"], expected);
        assert_eq!(gemini["contents"][0]["parts"][0]["thought"], true);
    }
}

#[test]
fn current_video_maps_to_gemini_and_fails_explicitly_when_unrepresentable() {
    let video = json!({"type":"video_url","video_url":{"url":"https://example.test/movie.mp4"}});
    let body = json!({"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"describe"},video]}]});
    let gemini = convert("openai:chat", "gemini:generate_content", &body);
    assert_eq!(
        gemini["contents"][0]["parts"][1]["fileData"]["mimeType"],
        "video/mp4"
    );
    assert_eq!(
        gemini["contents"][0]["parts"][1]["fileData"]["fileUri"],
        "https://example.test/movie.mp4"
    );
    for target in ["claude:messages", "openai:responses"] {
        assert!(
            matches!(convert_request("openai:chat", target, &body, &FormatContext::default()), Err(FormatError::UnsupportedField { field, .. }) if field.contains("video_url"))
        );
    }
    let native = convert("openai:chat", "openai:chat", &body);
    assert_eq!(native["messages"][0]["content"][1], video);
}

#[test]
fn claude_history_repairs_missing_results_stubs_with_none_and_roundtrips_escaped_ids() {
    let body = json!({"model":"m","messages":[{"role":"user","content":"run tools"},{"role":"assistant","tool_calls":[
        {"id":"Bash:0#abc","type":"function","function":{"name":"bash","arguments":"{}"}},
        {"id":"already_legal","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"Bash:0#abc","content":"first result"},
        {"role":"user","content":"continue"}]});
    let claude = convert("openai:chat", "claude:messages", &body);
    assert_eq!(claude["tools"].as_array().unwrap().len(), 2);
    assert_eq!(claude["tool_choice"]["type"], "none");
    let calls = claude["messages"][1]["content"].as_array().unwrap();
    let id = calls[0]["id"].as_str().unwrap();
    assert!(id
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-'));
    assert_eq!(calls[1]["id"], "already_legal");
    let results = claude["messages"][2]["content"].as_array().unwrap();
    assert_eq!(results[0]["tool_use_id"], id);
    assert_eq!(results[1]["tool_use_id"], "already_legal");
    assert_eq!(results[1]["is_error"], true);
    assert!(results[1]["content"]
        .as_str()
        .unwrap()
        .contains("interrupted"));
    let back = convert("claude:messages", "openai:chat", &claude);
    assert_eq!(back["messages"][1]["tool_calls"][0]["id"], "Bash:0#abc");
    assert!(back["messages"]
        .as_array()
        .unwrap()
        .iter()
        .any(|message| message["tool_call_id"] == "Bash:0#abc"));
}

#[test]
fn single_answer_request_policy_is_cross_format_only() {
    let body = json!({"model":"m","n":2,"messages":[{"role":"user","content":"hi"}]});
    assert_eq!(convert("openai:chat", "openai:chat", &body)["n"], 2);
    assert_eq!(
        convert("openai:chat", "gemini:generate_content", &body)["generationConfig"]
            ["candidateCount"],
        1
    );
    assert!(convert_request(
        "openai:chat",
        "claude:messages",
        &body,
        &FormatContext::default()
    )
    .is_ok());
    assert!(convert_request(
        "openai:chat",
        "claude:messages",
        &body,
        &FormatContext::default().with_strict_format_conversion(true)
    )
    .is_err());
    assert!(convert_request_pure("openai:chat", "claude:messages", &body).is_err());
}

#[test]
fn claude_history_keeps_first_result_orphan_media_and_does_not_expand_live_tools() {
    let body = json!({"model":"claude-sonnet","max_tokens":8192,
    "tools":[{"name":"current","input_schema":{"type":"object","properties":{}}}],
    "messages":[{"role":"user","content":"start"},
    {"role":"assistant","content":[{"type":"tool_use","id":"toolu_legacy","name":"old","input":{}}]},
    {"role":"user","content":[
        {"type":"text","text":"next"},
        {"type":"tool_result","tool_use_id":"toolu_legacy","content":"first"},
        {"type":"tool_result","tool_use_id":"toolu_legacy","content":"second"},
        {"type":"tool_result","tool_use_id":"orphan","content":[{"type":"text","text":"orphan text"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aA=="}}]}
    ]}]});
    let out = convert("claude:messages", "claude:messages", &body);
    assert_eq!(out["tools"].as_array().unwrap().len(), 1);
    assert_eq!(out["tools"][0]["name"], "current");
    assert!(out.get("tool_choice").is_none());
    assert_eq!(out["messages"][1]["content"][0]["id"], "toolu_legacy");
    let blocks = out["messages"][2]["content"].as_array().unwrap();
    assert_eq!(blocks[0]["type"], "tool_result");
    assert_eq!(blocks[0]["content"], "first");
    assert!(!out["messages"].to_string().contains("second"));
    assert!(blocks.iter().any(|block| block["type"] == "image"));
    assert!(blocks.iter().any(|block| block["text"] == "orphan text"));
    let again = convert("claude:messages", "claude:messages", &out);
    assert_eq!(again["messages"], out["messages"], "repair is idempotent");
    assert!(convert_request(
        "claude:messages",
        "claude:messages",
        &body,
        &FormatContext::default().with_strict_format_conversion(true)
    )
    .is_err());
}

#[test]
fn claude_id_encoding_preserves_legacy_and_roundtrips_reserved_or_unicode_ids() {
    use crate::protocol::canonical::{claude_compatible_tool_use_id, claude_original_tool_use_id};
    for id in [
        "toolu_legacy",
        "call_legacy",
        "already-legal",
        "Bash:0#abc",
        "工具调用",
        "toolu_aether_reserved",
    ] {
        let encoded = claude_compatible_tool_use_id(id);
        assert_eq!(claude_original_tool_use_id(&encoded), id);
        assert!(encoded
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'));
        if !id.starts_with("toolu_aether_") && id.is_ascii() && !id.contains([':', '#']) {
            assert_eq!(encoded, id);
        }
    }
}

#[test]
fn malformed_video_is_rejected_and_inline_video_keeps_its_mime_type() {
    let mut body = json!({"model":"m","messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":""}}]}]});
    assert!(convert_request(
        "openai:chat",
        "gemini:generate_content",
        &body,
        &FormatContext::default()
    )
    .is_err());
    body["messages"][0]["content"][0]["video_url"]["url"] = json!("data:video/webm;base64,aA==");
    let out = convert("openai:chat", "gemini:generate_content", &body);
    assert_eq!(
        out["contents"][0]["parts"][0]["inlineData"],
        json!({"mimeType":"video/webm","data":"aA=="})
    );
    let parsed = parse_request("openai:chat", &body, &FormatContext::default()).unwrap();
    assert!(emit_request("claude:messages", &parsed, &FormatContext::default()).is_err());
    body["messages"][0]["content"][0]["video_url"]["url"] = json!("data:audio/mpeg;base64,aA==");
    assert!(convert_request(
        "openai:chat",
        "gemini:generate_content",
        &body,
        &FormatContext::default()
    )
    .is_err());
}

#[test]
fn gemini_tool_names_match_declarations_choice_history_and_json_reply() {
    use crate::formats::openai::namespace::gemini_tool_name;
    let first = "9.search/中文".to_string();
    let names = [
        first.clone(),
        "very-long-tool-".repeat(8),
        gemini_tool_name(&first),
        "valid_name".to_string(),
    ];
    let tools = names.iter().map(|name| json!({"type":"function","function":{"name":name,"parameters":{"type":"object"}}})).collect::<Vec<_>>();
    let calls = names.iter().enumerate().map(|(index,name)| json!({"id":format!("call_{index}"),"type":"function","function":{"name":name,"arguments":"{}"}})).collect::<Vec<_>>();
    let mut messages = vec![
        json!({"role":"user","content":"start"}),
        json!({"role":"assistant","tool_calls":calls}),
    ];
    messages.extend(names.iter().enumerate().map(
        |(index, _)| json!({"role":"tool","tool_call_id":format!("call_{index}"),"content":"ok"}),
    ));
    let body = json!({"model":"m","messages":messages,"tools":tools,"tool_choice":{"type":"function","function":{"name":first}}});
    let gemini = convert("openai:chat", "gemini:generate_content", &body);
    let declarations = gemini["tools"][0]["functionDeclarations"]
        .as_array()
        .unwrap();
    let aliases = declarations
        .iter()
        .map(|declaration| declaration["name"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        aliases
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        names.len()
    );
    for (index, alias) in aliases.iter().enumerate() {
        assert!(alias.len() <= 64);
        assert!(alias.as_bytes()[0].is_ascii_alphabetic() || alias.starts_with('_'));
        assert_eq!(
            gemini["contents"][1]["parts"][index]["functionCall"]["name"],
            *alias
        );
        assert_eq!(
            gemini["contents"][2]["parts"][index]["functionResponse"]["name"],
            *alias
        );
    }
    assert_eq!(
        gemini["toolConfig"]["functionCallingConfig"]["allowedFunctionNames"][0],
        aliases[0]
    );
    assert_eq!(aliases[3], "valid_name");
    let response = json!({"responseId":"reply","modelVersion":"gemini-test","candidates":[{"content":{"role":"model","parts":aliases.iter().enumerate().map(|(index,name)| json!({"functionCall":{"id":format!("result_{index}"),"name":name,"args":{}}})).collect::<Vec<_>>()},"finishReason":"STOP"}]});
    let ctx = FormatContext::default().with_report_context(json!({"original_request_body":body}));
    for target in ["openai:chat", "openai:responses"] {
        let result = convert_response("gemini:generate_content", target, &response, &ctx).unwrap();
        if target == "openai:chat" {
            for (index, name) in names.iter().enumerate() {
                assert_eq!(
                    result["choices"][0]["message"]["tool_calls"][index]["function"]["name"],
                    *name
                );
            }
        } else {
            let restored = result["output"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|item| item["type"] == "function_call")
                .map(|item| item["name"].as_str().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(
                restored,
                names.iter().map(String::as_str).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn responses_include_omission_is_reported_as_dropped() {
    let body = json!({"model":"m","input":"hi","include":["reasoning.encrypted_content"]});
    let converted = convert_request_pure("openai:responses", "openai:chat", &body).unwrap();
    assert!(converted.value.get("include").is_none());
    assert!(converted
        .report
        .fields
        .iter()
        .any(|field| field.field == "include" && field.status == ConversionFieldStatus::Dropped));
    assert!(!converted
        .report
        .fields
        .iter()
        .any(|field| field.field == "include"
            && field.status == ConversionFieldStatus::ExtensionPreserved));
}

#[test]
fn invalid_source_messages_and_roles_fail_before_emitting_a_request() {
    for source in ["openai:chat", "claude:messages", "gemini:generate_content"] {
        let key = if source == "gemini:generate_content" {
            "contents"
        } else {
            "messages"
        };
        for invalid in [json!({}), json!("not an array"), Value::Null, json!(3)] {
            let body = json!({"model":"m",key:invalid});
            assert!(
                parse_request(source, &body, &FormatContext::default()).is_err(),
                "{source}: {body}"
            );
            assert!(
                convert_request(source, "openai:responses", &body, &FormatContext::default())
                    .is_err()
            );
        }
        for role in [json!("unknown-role"), json!(7)] {
            let item = if source == "gemini:generate_content" {
                json!({"role":role,"parts":[{"text":"hello"}]})
            } else {
                json!({"role":role,"content":"hello"})
            };
            let body = json!({"model":"m",key:[item]});
            assert!(
                parse_request(source, &body, &FormatContext::default()).is_err(),
                "{source}: {body}"
            );
            assert!(convert_request_pure(source, "openai:responses", &body).is_err());
        }
    }
    for role in [json!("unknown-role"), json!(7)] {
        let body = json!({"model":"m","input":[{"type":"message","role":role,"content":"hi"}]});
        assert!(convert_request(
            "openai:responses",
            "openai:chat",
            &body,
            &FormatContext::default()
        )
        .is_err());
    }
    // The existing legacy function role and Gemini's omitted user role remain valid.
    assert!(parse_request(
        "openai:chat",
        &json!({"messages":[{"role":"function","name":"f","content":"ok"}]}),
        &FormatContext::default()
    )
    .is_ok());
    assert!(parse_request(
        "gemini:generate_content",
        &json!({"contents":[{"parts":[{"text":"hi"}]}]}),
        &FormatContext::default()
    )
    .is_ok());
}

#[test]
fn claude_target_model_controls_adaptive_thinking_and_strict_blocks_budget_reduction() {
    let body = json!({"model":"claude-opus-4-6","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","max_tokens":1000});
    let canonical = parse_request("openai:chat", &body, &FormatContext::default()).unwrap();
    let downgraded =
        crate::formats::claude::messages::request::to_raw(&canonical, "claude-sonnet-4-5", false)
            .unwrap();
    assert_eq!(downgraded["thinking"]["type"], "disabled");
    assert!(downgraded["output_config"].get("effort").is_none());
    let adaptive =
        crate::formats::claude::messages::request::to_raw(&canonical, "claude-opus-4-6", false)
            .unwrap();
    assert_eq!(adaptive["thinking"]["type"], "adaptive");
    let ctx = FormatContext::default()
        .with_mapped_model("claude-sonnet-4-5")
        .with_strict_format_conversion(true);
    assert!(
        matches!(convert_request("openai:chat", "claude:messages", &body, &ctx), Err(FormatError::LossyConversionBlocked { field, .. }) if field == "thinking.budget_tokens")
    );
    assert!(convert_request(
        "openai:chat",
        "claude:messages",
        &body,
        &FormatContext::default().with_mapped_model("claude-sonnet-4-5")
    )
    .is_ok());

    let fable_enabled =
        crate::formats::claude::messages::request::to_raw(&canonical, "claude-fable-5-2", false)
            .unwrap();
    assert_eq!(fable_enabled["thinking"], json!({"type": "adaptive"}));
    assert_eq!(fable_enabled["output_config"]["effort"], "high");

    let disabled_body = json!({"model":"claude-fable-5-2","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none","max_tokens":1000,"temperature":0.5});
    let fable_disabled = convert_request(
        "openai:chat",
        "claude:messages",
        &disabled_body,
        &FormatContext::default().with_mapped_model("claude-fable-5-2"),
    )
    .unwrap();
    assert!(fable_disabled.get("thinking").is_none(), "{fable_disabled}");
    assert_eq!(fable_disabled["temperature"], 0.5);
}

#[test]
fn gemini_zero_budget_remains_disabled_across_protocols() {
    let body = json!({"model":"gemini-2.5-flash",
        "contents":[{"role":"user","parts":[{"text":"hello"}]}],
        "generationConfig":{"thinkingConfig":{"thinkingBudget":0,"includeThoughts":true}}});
    let chat = convert("gemini:generate_content", "openai:chat", &body);
    assert_eq!(chat["reasoning_effort"], "none");
    let responses = convert("gemini:generate_content", "openai:responses", &body);
    assert_eq!(responses["reasoning"]["effort"], "none");
    let claude = convert("gemini:generate_content", "claude:messages", &body);
    assert_eq!(claude["thinking"]["type"], "disabled");
}

#[test]
fn gemini_hidden_summaries_do_not_disable_reasoning() {
    let body = json!({"model":"gemini-2.5-flash",
        "contents":[{"role":"user","parts":[{"text":"hello"}]}],
        "generationConfig":{"thinkingConfig":{"thinkingBudget":2048,"includeThoughts":false}}});
    let parsed =
        parse_request("gemini:generate_content", &body, &FormatContext::default()).unwrap();
    assert!(parsed.thinking.as_ref().unwrap().enabled);
    let chat = convert("gemini:generate_content", "openai:chat", &body);
    assert_eq!(chat["reasoning_effort"], "medium");
    let native = convert("gemini:generate_content", "gemini:generate_content", &body);
    assert_eq!(
        native["generationConfig"]["thinkingConfig"],
        body["generationConfig"]["thinkingConfig"]
    );
}

#[test]
fn explicit_reasoning_off_uses_gemini_supported_minimum_without_raising_output_cap() {
    let body = json!({"model":"client-model", "reasoning_effort":"none", "max_tokens":64,
        "messages":[{"role":"user","content":"hello"}]});
    for (model, expected) in [
        (
            "gemini-2.5-flash",
            json!({"includeThoughts":false,"thinkingBudget":0}),
        ),
        (
            "gemini-2.5-pro",
            json!({"includeThoughts":false,"thinkingBudget":128}),
        ),
        (
            "gemini-3-flash-preview",
            json!({"includeThoughts":false,"thinkingLevel":"minimal"}),
        ),
        (
            "gemini-3.1-pro-preview",
            json!({"includeThoughts":false,"thinkingLevel":"low"}),
        ),
        (
            "gemini-3.8-flash",
            json!({"includeThoughts":false,"thinkingLevel":"low"}),
        ),
        (
            "gemini-4-hydrogen",
            json!({"includeThoughts":false,"thinkingLevel":"low"}),
        ),
    ] {
        let ctx = FormatContext::default().with_mapped_model(model);
        let converted =
            convert_request_with_report("openai:chat", "gemini:generate_content", &body, &ctx)
                .unwrap();
        assert_eq!(
            converted.value["generationConfig"]["thinkingConfig"], expected,
            "{model}"
        );
        assert_eq!(converted.value["generationConfig"]["maxOutputTokens"], 64);
        let minimum = converted.report.actions.iter().any(|action| {
            action.rule == RequestConversionRule::GeminiThinkingMinimum && action.lossy
        });
        assert_eq!(minimum, model != "gemini-2.5-flash", "{model}");
        let strict = convert_request(
            "openai:chat",
            "gemini:generate_content",
            &body,
            &ctx.with_strict_format_conversion(true),
        );
        if model != "gemini-2.5-flash" {
            assert!(
                matches!(strict, Err(FormatError::LossyConversionBlocked { field, .. }) if field == "thinking"),
                "{model}"
            );
        }
    }
}

#[test]
fn gemini_small_output_limit_does_not_change_unspecified_or_native_thinking() {
    let body = json!({"model":"client-model","max_tokens":64,
        "messages":[{"role":"user","content":"hello"}]});
    let converted = convert_request(
        "openai:chat",
        "gemini:generate_content",
        &body,
        &FormatContext::default().with_mapped_model("gemini-3.1-pro-preview"),
    )
    .unwrap();
    assert_eq!(converted["generationConfig"]["maxOutputTokens"], 64);
    assert!(converted["generationConfig"]
        .get("thinkingConfig")
        .is_none());
    let native = json!({"model":"gemini-2.5-pro",
        "contents":[{"role":"user","parts":[{"text":"hello"}]}],
        "generationConfig":{"maxOutputTokens":64,"thinkingConfig":{"thinkingBudget":0}}});
    let converted = convert(
        "gemini:generate_content",
        "gemini:generate_content",
        &native,
    );
    assert_eq!(converted["generationConfig"], native["generationConfig"]);
}

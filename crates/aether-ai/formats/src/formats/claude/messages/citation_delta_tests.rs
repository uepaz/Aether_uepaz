use base64::Engine as _;
use serde_json::{json, Value};

fn citation() -> Value {
    json!({"type":"char_location","cited_text":"原文","document_index":0,
        "document_title":"资料","file_id":null,"start_char_index":0,"end_char_index":2})
}

fn wire() -> Vec<u8> {
    [
        json!({"type":"message_start","message":{"id":"msg_citations","type":"message",
            "role":"assistant","model":"claude-test","content":[],"stop_reason":null,
            "stop_sequence":null,"usage":{"input_tokens":2,"output_tokens":0}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":"","citations":[]}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"回答。"}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"citations_delta","citation":citation()}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":3}}),
        json!({"type":"message_stop"}),
    ].iter().map(|event|format!("event: {}\ndata: {event}\n\n",event["type"].as_str().unwrap())).collect::<String>().into_bytes()
}

fn context(strict: bool) -> Value {
    json!({"provider_api_format":"claude:messages","client_api_format":"claude:messages",
        "needs_conversion":false,"routing_execution_policy":{"strict_format_conversion":strict}})
}

fn check_native_aggregation(strict: bool) {
    let report = context(strict);
    let encoded = base64::engine::general_purpose::STANDARD.encode(wire());
    let result = crate::formats::shared::sync_products::maybe_build_standard_same_format_sync_body_from_normalized_payload(
        "claude_chat_sync_finalize",200,Some(&report),None,Some(&encoded),
    ).expect("a formal citations_delta is a valid Claude event").expect("Claude stream aggregates");
    assert_eq!(
        result["content"],
        json!([{"type":"text","text":"回答。","citations":[citation()]}])
    );
    assert_eq!(result["stop_reason"], "end_turn");
    assert_eq!(result["usage"], json!({"input_tokens":2,"output_tokens":3}));
}

#[test]
fn round16_claude_citation_delta_native_sync_keeps_raw_citation() {
    check_native_aggregation(false);
}

#[test]
fn round16_claude_citation_delta_is_valid_in_strict_native_sync() {
    check_native_aggregation(true);
}

#[test]
fn round16_claude_citation_delta_native_sse_preserves_original_bytes() {
    let report = context(true);
    let original = wire();
    let mut rewriter =
        crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
            &report,
        ))
        .unwrap();
    let mut output = Vec::new();
    for chunk in original.chunks(7) {
        output.extend(rewriter.push_chunk(chunk).unwrap());
    }
    output.extend(rewriter.finish().unwrap());
    assert_eq!(output, original);
}

fn encode(events: &[Value]) -> Vec<u8> {
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap()
            )
        })
        .collect::<String>()
        .into_bytes()
}

fn event_values() -> Vec<Value> {
    crate::formats::shared::sse_framing::parse_sse_events(&wire())
        .unwrap()
        .into_iter()
        .map(|record| serde_json::from_str(&record.data).unwrap())
        .collect()
}

fn aggregate(
    events: &[Value],
    strict: bool,
) -> Result<Option<Value>, crate::formats::shared::AiSurfaceFinalizeError> {
    let report = context(strict);
    let encoded = base64::engine::general_purpose::STANDARD.encode(encode(events));
    crate::formats::shared::sync_products::maybe_build_standard_same_format_sync_body_from_normalized_payload(
        "claude_chat_sync_finalize",200,Some(&report),None,Some(&encoded))
}

#[test]
fn round16_claude_citations_preserve_five_native_variants_and_exact_block() {
    let variants = [
        citation(),
        json!({"type":"page_location","cited_text":"原文","document_index":2,"document_title":null,"start_page_number":1,"end_page_number":2,"file_id":"file_native"}),
        json!({"type":"content_block_location","cited_text":"原文","document_index":0,"document_title":"Doc","start_block_index":0,"end_block_index":1}),
        json!({"type":"search_result_location","cited_text":"原文","search_result_index":3,"title":null,"source":"https://example.com/search","start_block_index":1,"end_block_index":2}),
        json!({"type":"web_search_result_location","cited_text":"原文","encrypted_index":"sealed-source-index","title":"Web","url":"https://example.com/web","provider_metadata":{"preserved":true}}),
    ];
    for citation in variants {
        let mut events = event_values();
        for event in &mut events {
            if event.get("index").is_some() {
                event["index"] = json!(2);
            }
        }
        events[3]["delta"]["citation"] = citation.clone();
        let initial = json!({"type":"web_search_result_location","cited_text":"先前","encrypted_index":"initial-seal","title":null,"url":"https://example.com/initial"});
        events[1]["content_block"]["citations"] = json!([initial.clone()]);
        events.splice(1..1,[
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"plan","signature":"native-thought"}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":"前段"}}),
            json!({"type":"content_block_stop","index":1}),
        ]);
        for strict in [false, true] {
            let body = aggregate(&events, strict).unwrap().unwrap();
            assert_eq!(body["content"][2]["text"], "回答。");
            assert_eq!(body["content"][2]["citations"], json!([initial, citation]));
            assert!(body["content"][1].get("citations").is_none());
            assert_eq!(body["content"][0]["signature"], "native-thought");
        }
    }
}

#[test]
fn round16_claude_citation_delta_rejects_bad_association_and_unknown_variants() {
    let original = event_values();
    let mut cases = Vec::new();
    let mut events = original.clone();
    events[3]["index"] = json!(9);
    cases.push(events);
    let mut events = original.clone();
    events[3].as_object_mut().unwrap().remove("index");
    cases.push(events);
    let mut events = original.clone();
    events[1]["content_block"] = json!({"type":"thinking","thinking":"","signature":""});
    cases.push(events);
    let mut events = original.clone();
    events.swap(3, 4);
    cases.push(events);
    let mut events = original.clone();
    events[3]["delta"]["citation"]["type"] = json!("future_location");
    cases.push(events);
    let mut events = original.clone();
    events[3]["delta"]["citation"] = Value::Null;
    cases.push(events);
    let mut events = original.clone();
    events[3]["delta"]["citation"]["start_char_index"] = json!(-1);
    cases.push(events);
    for events in cases {
        for strict in [false, true] {
            assert!(
                !matches!(aggregate(&events, strict), Ok(Some(_))),
                "invalid native citation cannot be a successful aggregate"
            );
        }
    }
}

#[test]
fn round16_claude_citation_words_inside_tool_json_are_business_data() {
    let mut events = event_values();
    let payload = json!({"type":"citations_delta","citation":{"type":"future_location","encrypted_index":"business"}});
    events[1]["content_block"] = json!({"type":"tool_use","id":"call_1","name":"save","input":{}});
    events[2]["delta"] = json!({"type":"input_json_delta","partial_json":payload.to_string()});
    events.remove(3);
    for strict in [false, true] {
        let body = aggregate(&events, strict).unwrap().unwrap();
        assert_eq!(body["content"][0]["input"], payload);
        assert!(body["content"][0].get("citations").is_none());
    }
}

#[test]
fn round16_claude_citation_rejects_index_reopened_as_non_text() {
    for block in [
        json!({"type":"thinking","thinking":"","signature":""}),
        json!({"type":"tool_use","id":"call_reused","name":"lookup","input":{}}),
    ] {
        let mut events = event_values();
        events.insert(
            3,
            json!({"type":"content_block_start","index":0,"content_block":block}),
        );
        for strict in [false, true] {
            let report = context(strict);
            let mut observer =
                crate::formats::shared::stream_core::StreamingStandardTerminalObserver::default();
            for event in &events[..4] {
                observer
                    .push_sse_event(&report, event["type"].as_str(), &event.to_string())
                    .unwrap();
            }
            let citation_event = &events[4];
            assert!(observer
                .push_sse_event(
                    &report,
                    citation_event["type"].as_str(),
                    &citation_event.to_string()
                )
                .is_err());
            assert!(aggregate(&events, strict).is_err());
        }
    }
}

#[test]
fn round16_claude_native_json_stream_roundtrip_keeps_start_citations() {
    let body = json!({"id":"msg_native_cite","type":"message","role":"assistant","model":"claude-test",
        "content":[{"type":"text","text":"first","citations":[citation()]},
            {"type":"text","text":"second","citations":[{"type":"web_search_result_location","cited_text":"source","encrypted_index":"native-seal","title":null,"url":"https://example.com/source"}]}],
        "stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":2,"output_tokens":3}});
    for strict in [false, true] {
        let report = context(strict);
        let bridged =
            crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream(
                &body,
                "claude:messages",
                "claude:messages",
                Some(&report),
            )
            .unwrap()
            .unwrap();
        let encoded = base64::engine::general_purpose::STANDARD.encode(bridged.sse_body);
        let restored = crate::formats::shared::sync_products::maybe_build_standard_same_format_sync_body_from_normalized_payload(
            "claude_chat_sync_finalize",200,Some(&report),None,Some(&encoded),
        ).unwrap().unwrap();
        assert_eq!(restored["content"], body["content"]);
        assert_eq!(restored["usage"], body["usage"]);
        assert_eq!(restored["stop_reason"], body["stop_reason"]);
    }
}

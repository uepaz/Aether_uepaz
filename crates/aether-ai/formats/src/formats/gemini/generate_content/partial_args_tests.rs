use serde_json::{Value, json};

fn sse(events: impl IntoIterator<Item = Value>) -> Vec<u8> {
    events
        .into_iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect::<String>()
        .into_bytes()
}

fn call(function_call: Value) -> Value {
    json!({"candidates":[{"index":0,"content":{"role":"model","parts":[{"functionCall":function_call}]}}]})
}

fn official_call() -> Vec<Value> {
    vec![
        call(
            json!({"name":"controlLight","partialArgs":[{"jsonPath":"$.brightness","numberValue":50}],"willContinue":true}),
        ),
        call(
            json!({"partialArgs":[{"jsonPath":"$.colorTemperature","stringValue":"warm","willContinue":true}],"willContinue":true}),
        ),
        call(json!({"partialArgs":[{"jsonPath":"$.colorTemperature"}],"willContinue":true})),
        call(json!({})),
        json!({"candidates":[{"index":0,"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":3,"totalTokenCount":5}}),
    ]
}

#[test]
fn round15_gemini_partial_arguments_aggregate_as_one_complete_call() {
    let body = crate::formats::shared::sync_products::aggregate_gemini_stream_sync_response(&sse(
        official_call(),
    ))
    .expect("explicitly closed streamed arguments form a valid response");
    let parts = body["candidates"][0]["content"]["parts"]
        .as_array()
        .unwrap();
    assert_eq!(
        parts.len(),
        1,
        "fragments belong to one explicit call: {body}"
    );
    assert_eq!(parts[0]["functionCall"]["name"], "controlLight");
    assert_eq!(
        parts[0]["functionCall"]["args"],
        json!({"brightness":50,"colorTemperature":"warm"})
    );
    assert_eq!(body["usageMetadata"]["totalTokenCount"], 5);
}

const GEMINI: &str = "gemini:generate_content";

fn context(client: &str) -> Value {
    json!({"provider_api_format":GEMINI,"client_api_format":client,"needs_conversion":client!=GEMINI,
        "upstream_url":"https://aiplatform.googleapis.com/v1/projects/p/locations/us-central1/publishers/google/models/gemini-3-pro:streamGenerateContent",
        "routing_execution_policy":{"strict_format_conversion":false}})
}

fn aggregate(client: &str, wire: &[u8]) -> Value {
    use crate::formats::shared::sync_products::*;
    match client {
        "openai:chat" => aggregate_openai_chat_stream_sync_response(wire),
        "openai:responses" => aggregate_openai_responses_stream_sync_response(wire),
        "claude:messages" => aggregate_claude_stream_sync_response(wire),
        GEMINI => aggregate_gemini_stream_sync_response(wire),
        _ => unreachable!(),
    }
    .unwrap_or_else(|| panic!("{client}: {}", String::from_utf8_lossy(wire)))
}

fn calls(client: &str, body: &Value) -> Vec<(String, String, Value)> {
    let response =
        crate::formats::registry::parse_response(client, body, &crate::FormatContext::default())
            .unwrap();
    response
        .content
        .into_iter()
        .filter_map(|block| {
            if let crate::protocol::canonical::CanonicalContentBlock::ToolUse {
                id,
                name,
                input,
                ..
            } = block
            {
                Some((id, name, input))
            } else {
                None
            }
        })
        .collect()
}

fn rewrite(
    client: &str,
    wire: &[u8],
) -> Result<Vec<u8>, crate::formats::shared::AiSurfaceFinalizeError> {
    let report_context = context(client);
    let Some(mut rewriter) =
        crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
            &report_context,
        ))
    else {
        return Ok(wire.to_vec());
    };
    let mut output = Vec::new();
    // Splits JSONPath, Unicode and SSE framing at byte rather than char boundaries.
    for chunk in wire.chunks(if wire.len() > 16_384 { 8_192 } else { 7 }) {
        output.extend(rewriter.push_chunk(chunk)?);
    }
    output.extend(rewriter.finish()?);
    Ok(output)
}

#[test]
fn round15_gemini_partial_arguments_cross_all_bridges_and_native_observer() {
    let wire = sse(official_call());
    let body = aggregate(GEMINI, &wire);
    let expected = json!({"brightness":50,"colorTemperature":"warm"});
    for client in ["openai:chat", "openai:responses", "claude:messages", GEMINI] {
        let stream = rewrite(client, &wire).unwrap();
        if client == GEMINI {
            assert_eq!(stream, wire);
        }
        for output in [
            aggregate(client, &stream),
            crate::convert_response(GEMINI, client, &body, &crate::FormatContext::default())
                .unwrap(),
        ] {
            let tool_calls = calls(client, &output);
            assert_eq!(tool_calls.len(), 1, "{client}: {output}");
            assert_eq!(tool_calls[0].1, "controlLight");
            assert_eq!(tool_calls[0].2, expected);
        }
        let outcome =
            crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream(
                &body,
                GEMINI,
                client,
                Some(&context(client)),
            )
            .unwrap()
            .unwrap();
        let projected = aggregate(client, &outcome.sse_body);
        assert_eq!(
            calls(client, &projected)[0].2,
            expected,
            "{client}: {projected}"
        );
    }
    let mut observer =
        crate::formats::shared::stream_core::StreamingStandardTerminalObserver::default();
    for event in official_call() {
        observer
            .push_sse_event(&context(GEMINI), None, &event.to_string())
            .unwrap();
    }
    let summary = observer.finish(&context(GEMINI)).unwrap().unwrap();
    assert!(summary.observed_finish);
    assert!(summary.parser_error.is_none());
    assert_eq!(summary.finish_reason.as_deref(), Some("tool_calls"));
}

#[test]
fn round15_gemini_partial_arguments_unicode_paths_values_identity_and_signature() {
    let mut first = call(
        json!({"id":"call_explicit","name":"controlLight","willContinue":true,
        "partialArgs":[{"jsonPath":"$.nested.items[0].value","stringValue":"α\"\\\n","willContinue":true},
        {"jsonPath":"$['a.b']","boolValue":true},{"jsonPath":"$.nothing","nullValue":null}]}),
    );
    first["candidates"][0]["content"]["parts"][0]["thoughtSignature"] = json!("native_signature");
    let events = vec![
        first,
        call(
            json!({"willContinue":true,"partialArgs":[{"jsonPath":"$.nested.items[0].value","stringValue":"終🙂"}]}),
        ),
        call(json!({})),
        call(
            json!({"id":"call_explicit_2","name":"controlLight","partial_args":[{"json_path":"$[\"é\\u0027\"]","number_value":2.5}],"will_continue":false}),
        ),
        json!({"candidates":[{"finishReason":"STOP"}]}),
    ];
    let wire = sse(events);
    let body = aggregate(GEMINI, &wire);
    let expected = json!({"nested":{"items":[{"value":"α\"\\\n終🙂"}]},"a.b":true,"nothing":null});
    let tool_calls = calls(GEMINI, &body);
    assert_eq!(tool_calls.len(), 2);
    assert_eq!(
        tool_calls[0],
        (
            "call_explicit".into(),
            "controlLight".into(),
            expected.clone()
        )
    );
    assert_eq!(
        tool_calls[1],
        (
            "call_explicit_2".into(),
            "controlLight".into(),
            json!({"é'":2.5})
        )
    );
    assert_eq!(
        body["candidates"][0]["content"]["parts"][0]["thoughtSignature"],
        "native_signature"
    );
    for client in ["openai:chat", "openai:responses", "claude:messages"] {
        let output = aggregate(client, &rewrite(client, &wire).unwrap());
        let projected = calls(client, &output);
        assert_eq!(projected.len(), 2, "{client}: {output}");
        assert_eq!(projected[0].2, expected);
        assert_eq!(projected[1].2, json!({"é'":2.5}));
    }
}

#[test]
fn round15_gemini_partial_arguments_do_not_merge_ordinary_snapshots_or_business_fields() {
    let business =
        json!({"partialArgs":[{"jsonPath":"$.business","numberValue":3}],"willContinue":true});
    let mut first = call(json!({"id":"repeated","name":"f","args":business,"willContinue":false}));
    first["candidates"][0]["content"]["parts"][0]["thought"] = json!(true);
    let events = vec![
        first,
        call(json!({"id":"repeated","name":"f","args":{"value":2}})),
        call(json!({"name":"f","args":{"value":3}})),
        json!({"candidates":[{"finishReason":"STOP"}]}),
    ];
    let wire = sse(events);
    let body = aggregate(GEMINI, &wire);
    let tool_calls = calls(GEMINI, &body);
    assert_eq!(tool_calls.len(), 3);
    assert_eq!(tool_calls[0].2, business);
    assert_eq!(tool_calls[1].2, json!({"value":2}));
    assert_eq!(tool_calls[2].2, json!({"value":3}));
    assert_eq!(rewrite(GEMINI, &wire).unwrap(), wire);
}

#[test]
fn round15_gemini_partial_arguments_reject_unclosed_ambiguous_and_bounded_inputs() {
    let begin = call(
        json!({"name":"f","partialArgs":[{"jsonPath":"$.text","stringValue":"part","willContinue":true}],"willContinue":true}),
    );
    let stop = json!({"candidates":[{"finishReason":"STOP"}]});
    for events in [
        vec![begin.clone()],
        vec![begin.clone(), stop.clone()],
        vec![begin.clone(), call(json!({}))],
        vec![
            begin.clone(),
            call(json!({"name":"different","willContinue":true})),
        ],
        vec![
            begin.clone(),
            json!({"candidates":[{"content":{"parts":[{"text":"cannot reorder me"}]}}]}),
        ],
        vec![call(json!({"name":"f","willContinue":"true","args":{}}))],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$.missing"}]}),
        )],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$.x","numberValue":1,"stringValue":"1"}]}),
        )],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$.x","boolValue":true,"willContinue":true}]}),
        )],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$.x[1]","numberValue":1}]}),
        )],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$.x[*]","numberValue":1}]}),
        )],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$.x[4096]","numberValue":1}]}),
        )],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$['\\é']","stringValue":"x"}]}),
        )],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$.x","nullValue":null},{"jsonPath":"$.x.a","numberValue":1}]}),
        )],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$.x","stringValue":"a"},{"jsonPath":"$.x","stringValue":"a"}]}),
        )],
        vec![call(
            json!({"name":"f","partialArgs":[{"jsonPath":"$.x","stringValue":"x".repeat(8*1024*1024)}]}),
        )],
    ] {
        let wire = sse(events.clone());
        assert!(
            crate::formats::shared::sync_products::aggregate_gemini_stream_sync_response(&wire)
                .is_none(),
            "invalid args must not become executable calls"
        );
        match rewrite("openai:responses", &wire) {
            Err(error) => assert!(
                error
                    .to_string()
                    .contains("Gemini streamed function arguments"),
                "{error}"
            ),
            Ok(wire) => {
                assert_eq!(
                    events,
                    vec![begin.clone()],
                    "only missing the required terminal is rendered as a protocol error"
                );
                let events = crate::formats::shared::sse_framing::parse_sse_events(&wire)
                    .unwrap()
                    .into_iter()
                    .map(|event| serde_json::from_str::<Value>(&event.data).unwrap())
                    .collect::<Vec<_>>();
                assert!(events.iter().any(|event| event["type"] == "response.failed"
                    && event["error"]["code"] == "stream_missing_terminal_event"));
                assert!(
                    !events
                        .iter()
                        .any(|event| event["type"] == "response.completed"
                            || event["type"] == "response.output_item.added"
                            || event["type"] == "response.function_call_arguments.delta")
                );
            }
        }
        let mut observer =
            crate::formats::shared::stream_core::StreamingStandardTerminalObserver::default();
        let mut observer_failed = false;
        for event in events {
            if observer
                .push_sse_event(&context(GEMINI), None, &event.to_string())
                .is_err()
            {
                observer_failed = true;
                break;
            }
        }
        if !observer_failed {
            observer_failed = match observer.finish(&context(GEMINI)) {
                Err(_) => true,
                Ok(Some(summary)) => summary.parser_error.is_some() && !summary.observed_finish,
                _ => false,
            };
        }
        assert!(
            observer_failed,
            "native observation must not mark unfinished arguments successful"
        );
    }
}

#[test]
fn round15_gemini_partial_arguments_json_snapshot_and_config_boundaries() {
    let events = official_call();
    let parts = events[..4]
        .iter()
        .map(|event| event["candidates"][0]["content"]["parts"][0].clone())
        .collect::<Vec<_>>();
    let whole =
        json!({"candidates":[{"content":{"role":"model","parts":parts},"finishReason":"STOP"}]});
    let converted = crate::convert_response(
        GEMINI,
        "openai:chat",
        &whole,
        &crate::FormatContext::default(),
    )
    .unwrap();
    let tools = calls("openai:chat", &converted);
    assert_eq!(tools.len(), 1);
    assert_eq!(
        tools[0].2,
        json!({"brightness":50,"colorTemperature":"warm"})
    );
    let incomplete = json!({"candidates":[{"content":{"parts":[events[0]["candidates"][0]["content"]["parts"][0].clone()]},"finishReason":"STOP"}]});
    assert!(crate::from_gemini_to_canonical_response(&incomplete).is_none());
    let malformed = json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","args":{},"willContinue":"true"}}]},"finishReason":"STOP"}]});
    assert!(crate::from_gemini_to_canonical_response(&malformed).is_none());
    for flag in [None, Some(false), Some(true)] {
        let mut request = json!({"contents":[{"role":"user","parts":[{"text":"light"}]}]});
        if let Some(flag) = flag {
            request["toolConfig"] =
                json!({"functionCallingConfig":{"mode":"AUTO","streamFunctionCallArguments":flag}});
        }
        let canonical = super::super::request::from_raw(
            &request,
            "/v1/models/gemini-3-pro:streamGenerateContent",
        )
        .unwrap();
        let roundtrip = super::super::request::to_raw(&canonical, "gemini-3-pro", true).unwrap();
        assert_eq!(roundtrip.get("toolConfig"), request.get("toolConfig"));
    }
}

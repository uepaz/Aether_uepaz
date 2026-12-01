use base64::Engine as _;
use serde_json::{json, Value};

fn wire() -> Vec<u8> {
    let events = [
        json!({"id":"round15_audio","model":"audio-model","choices":[{"index":0,"delta":{"role":"assistant","content":"prefix ","audio":{"id":"audio_1","data":"AQI=","transcript":"hi "}},"finish_reason":null}]}),
        json!({"choices":[{"index":0,"delta":{"audio":{"data":"AwQ=","transcript":"there"}},"finish_reason":null}]}),
        json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
        // The documented final audio update has no finish_reason key.
        json!({"choices":[{"index":0,"delta":{"audio":{"expires_at":1900000000}}}]}),
        json!({"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}),
    ];
    (events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect::<String>()
        + "data: [DONE]\n\n")
        .into_bytes()
}

fn context(target: &str) -> Value {
    json!({"provider_api_format":"openai:chat","client_api_format":target,"needs_conversion":target!="openai:chat"})
}

fn complete() -> Value {
    json!({"id":"round15_audio","model":"audio-model","choices":[{"index":0,"message":{"role":"assistant","content":"prefix ","audio":{"id":"audio_1","data":"AQIDBA==","transcript":"hi there","expires_at":1900000000}},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}})
}

fn rewrite(
    source: &[u8],
    target: &str,
    format: Option<&str>,
) -> Result<Vec<u8>, crate::formats::shared::AiSurfaceFinalizeError> {
    let mut report = context(target);
    if let Some(format) = format {
        report["original_request_body"] = json!({"audio":{"format":format}});
    }
    let mut rewriter =
        crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
            &report,
        ))
        .unwrap();
    let mut out = rewriter.push_chunk(source)?;
    out.extend(rewriter.finish()?);
    Ok(out)
}

fn events(source: &[u8]) -> Vec<Value> {
    crate::formats::shared::sse_framing::parse_sse_events(source)
        .unwrap()
        .into_iter()
        .filter_map(|event| serde_json::from_str::<Value>(&event.data).ok())
        .collect()
}

#[test]
fn round15_native_chat_audio_aggregation_decodes_each_fragment_and_keeps_tail_metadata() {
    let encoded = base64::engine::general_purpose::STANDARD.encode(wire());
    let result = crate::formats::shared::sync_products::maybe_build_standard_same_format_sync_body_from_normalized_payload(
        "openai_chat_sync_finalize",200,Some(&context("openai:chat")),None,Some(&encoded)
    ).unwrap().unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], "prefix ");
    assert_eq!(
        result["choices"][0]["message"]["audio"],
        json!({"id":"audio_1","data":"AQIDBA==","transcript":"hi there","expires_at":1900000000})
    );
    assert_eq!(result["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        result["usage"],
        json!({"prompt_tokens":7,"completion_tokens":3,"total_tokens":10})
    );
}

#[test]
fn round15_native_chat_audio_stream_preserves_all_original_bytes() {
    let source = wire();
    let report_context = context("openai:chat");
    let mut rewriter =
        crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
            &report_context,
        ))
        .unwrap();
    let mut output = rewriter.push_chunk(&source[..23]).unwrap();
    output.extend(rewriter.push_chunk(&source[23..]).unwrap());
    output.extend(rewriter.finish().unwrap());
    assert_eq!(output, source);
}

#[test]
fn round15_chat_audio_missing_format_cannot_become_a_wav_or_document() {
    let body = json!({"id":"r","model":"audio-model","choices":[{"index":0,"message":{"role":"assistant","content":"prefix ","audio":{"id":"audio_1","data":"AQIDBA==","transcript":"hi there","expires_at":1900000000}},"finish_reason":"stop"}]});
    for target in ["claude:messages", "gemini:generate_content"] {
        assert!(
            crate::convert_response(
                "openai:chat",
                target,
                &body,
                &crate::FormatContext::default()
            )
            .is_err(),
            "{target} must not invent an audio format or silently project only text"
        );
    }
}

#[test]
fn round15_chat_audio_responses_stream_uses_official_audio_events_but_json_rejects() {
    assert!(
        crate::convert_response(
            "openai:chat",
            "openai:responses",
            &complete(),
            &crate::FormatContext::default()
        )
        .is_err(),
        "Responses message content has no native output_audio JSON member"
    );
    for from_json in [false, true] {
        let source = if from_json {
            crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream(&complete(),"openai:chat","openai:chat",Some(&json!({"provider_api_format":"openai:chat","client_api_format":"openai:chat","_aether_provider_frames_only":true}))).unwrap().unwrap().sse_body
        } else {
            wire()
        };
        let converted = rewrite(&source, "openai:responses", None).unwrap();
        let events = events(&converted);
        let mut audio = Vec::new();
        let mut transcript = String::new();
        for event in &events {
            if event["type"] == "response.audio.delta" {
                audio.extend(
                    base64::engine::general_purpose::STANDARD
                        .decode(event["delta"].as_str().unwrap())
                        .unwrap(),
                );
            }
            if event["type"] == "response.audio.transcript.delta" {
                transcript.push_str(event["delta"].as_str().unwrap());
            }
        }
        assert_eq!(audio, vec![1, 2, 3, 4]);
        assert_eq!(transcript, "hi there");
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "response.audio.done")
                .count(),
            1
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "response.audio.transcript.done")
                .count(),
            1
        );
        assert!(events
            .iter()
            .any(|event| event["type"] == "response.completed"));
        assert!(!String::from_utf8(converted).unwrap().contains("[Audio"));
    }
}

#[test]
fn round15_chat_audio_gemini_uses_explicit_format_and_transcript_on_both_transports() {
    let report = json!({"original_request_body":{"audio":{"format":"wav"}}});
    let converted = crate::convert_response(
        "openai:chat",
        "gemini:generate_content",
        &complete(),
        &crate::FormatContext::default().with_report_context(report),
    )
    .unwrap();
    let parts = converted["candidates"][0]["content"]["parts"]
        .as_array()
        .unwrap();
    assert!(parts
        .iter()
        .any(|part| part["inlineData"]["mimeType"] == "audio/wav"
            && part["inlineData"]["data"] == "AQIDBA=="));
    assert!(parts.iter().any(|part| part["text"] == "hi there"));
    let converted = rewrite(&wire(), "gemini:generate_content", Some("wav")).unwrap();
    let events = events(&converted);
    let parts = events
        .iter()
        .filter_map(|event| event["candidates"][0]["content"]["parts"].as_array())
        .flatten()
        .collect::<Vec<_>>();
    assert!(parts
        .iter()
        .any(|part| part["inlineData"]["mimeType"] == "audio/wav"
            && part["inlineData"]["data"] == "AQIDBA=="));
    assert!(parts.iter().any(|part| part["text"] == "hi there"));
}

#[test]
fn round15_chat_audio_stream_rejects_unrepresentable_targets_and_unknown_metadata() {
    assert!(rewrite(&wire(), "claude:messages", Some("wav")).is_err());
    assert!(rewrite(&wire(), "gemini:generate_content", None).is_err());
    let unknown = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices":[{"index":0,"delta":{"content":"must not hide audio","audio":{"data":"AQI=","extra":true}},"finish_reason":"stop"}]})
    );
    assert!(rewrite(unknown.as_bytes(), "openai:responses", Some("wav")).is_err());
}

#[test]
fn round15_native_audio_multiple_choices_keep_separate_payloads_and_cross_selects_first() {
    let source = format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({"id":"r","model":"m","choices":[{"index":7,"delta":{"audio":{"id":"a7","data":"AQI=","transcript":"seven"}}},{"index":1,"delta":{"audio":{"id":"a1","data":"BQY=","transcript":"one"}}}]}),
        json!({"choices":[{"index":7,"delta":{"audio":{"expires_at":7}},"finish_reason":"stop"},{"index":1,"delta":{"audio":{"expires_at":1}},"finish_reason":"stop"}]})
    );
    let result = crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
        source.as_bytes(),
    )
    .unwrap();
    for (index, data, transcript) in [(7, "AQI=", "seven"), (1, "BQY=", "one")] {
        let choice = result["choices"]
            .as_array()
            .unwrap()
            .iter()
            .find(|choice| choice["index"] == index)
            .unwrap();
        assert_eq!(choice["message"]["audio"]["data"], data);
        assert_eq!(choice["message"]["audio"]["transcript"], transcript);
        assert_eq!(choice["message"]["audio"]["expires_at"], index);
    }
    let converted = rewrite(source.as_bytes(), "openai:responses", None).unwrap();
    let audio = events(&converted)
        .into_iter()
        .filter(|event| event["type"] == "response.audio.delta")
        .collect::<Vec<_>>();
    assert_eq!(audio.len(), 1);
    assert_eq!(audio[0]["delta"], "AQI=");
}

#[test]
fn round15_native_audio_observation_does_not_validate_or_mutate_passthrough_metadata() {
    let context = json!({"provider_api_format":"openai:chat","client_api_format":"openai:chat","routing_execution_policy":{"strict_format_conversion":true}});
    let mut observer =
        crate::formats::shared::stream_core::StreamingStandardTerminalObserver::default();
    for event in [
        json!({"choices":[{"index":0,"delta":{"audio":{"data":"unknown-upstream-encoding","extra":{"kept":true}}},"finish_reason":"stop"}]}),
        json!({"choices":[{"index":0,"delta":{"audio":{"expires_at":1900000000}}}]}),
        json!({"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}),
    ] {
        observer
            .push_sse_event(&context, None, &event.to_string())
            .unwrap();
    }
    let summary = observer.finish(&context).unwrap().unwrap();
    assert!(summary.observed_finish);
    assert!(summary.parser_error.is_none());
    assert_eq!(summary.standardized_usage.unwrap().output_tokens, 3);
}

#[test]
fn round15_audio_malformed_fragments_and_choice_budget_fail_explicitly() {
    for audio in [
        json!({"data":"AQI=AwQ="}),
        json!({"data":3}),
        json!({"transcript":[]}),
        json!({"expires_at":-1}),
    ] {
        let source = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({"choices":[{"index":0,"delta":{"audio":audio},"finish_reason":"stop"}]})
        );
        assert!(
            crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
                source.as_bytes()
            )
            .is_none()
        );
        assert!(rewrite(source.as_bytes(), "openai:responses", None).is_err());
    }
    let choices = (0..129)
        .map(
            |index| json!({"index":index,"delta":{"audio":{"data":"AQI="}},"finish_reason":"stop"}),
        )
        .collect::<Vec<_>>();
    let source = format!("data: {}\n\ndata: [DONE]\n\n", json!({"choices":choices}));
    assert!(
        crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
            source.as_bytes()
        )
        .is_none()
    );
}

#[test]
fn round15_business_audio_fields_and_null_delta_audio_do_not_create_audio() {
    let text = r#"{"audio":{"data":"business","expires_at":3}}"#;
    let source = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices":[{"index":0,"delta":{"content":text,"audio":null},"finish_reason":"stop"}]})
    );
    let body = crate::formats::shared::sync_products::aggregate_openai_chat_stream_sync_response(
        source.as_bytes(),
    )
    .unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], text);
    assert!(body["choices"][0]["message"].get("audio").is_none());
    let out = rewrite(source.as_bytes(), "openai:responses", None).unwrap();
    assert!(!events(&out)
        .iter()
        .any(|event| event["type"] == "response.audio.delta"));
}

#[test]
fn round15_strict_audio_metadata_projection_matches_json_and_sse() {
    let mut report = context("gemini:generate_content");
    report["original_request_body"] = json!({"audio":{"format":"wav"}});
    let ctx = crate::FormatContext::default()
        .with_report_context(report.clone())
        .with_strict_format_conversion(true);
    assert!(
        crate::convert_response("openai:chat", "gemini:generate_content", &complete(), &ctx)
            .is_err(),
        "strict JSON conversion cannot silently discard audio id and expiry"
    );
    report["routing_execution_policy"] = json!({"strict_format_conversion":true});
    let mut stream =
        crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
            &report,
        ))
        .unwrap();
    assert!(stream
        .push_chunk(&wire())
        .and_then(|_| stream.finish())
        .is_err());
}

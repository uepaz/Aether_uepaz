use serde_json::{Value, json};

fn multi_part_response() -> Value {
    json!({"responseId":"grounding-16","modelVersion":"gemini-model",
        "candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"甲乙"},{"text":"答案"}]},
            "finishReason":"STOP","groundingMetadata":{
                "groundingChunks":[{"web":{"uri":"https://example.com/","title":"来源"}}],
                "groundingSupports":[{"segment":{"partIndex":1,"startIndex":0,"endIndex":6,"text":"答案"},"groundingChunkIndices":[0]}]}}],
        "usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":3,"totalTokenCount":5}})
}

#[test]
fn round16_gemini_grounding_uses_original_part_and_local_utf8_span() {
    let converted = crate::convert_response(
        "gemini:generate_content",
        "openai:responses",
        &multi_part_response(),
        &crate::FormatContext::default(),
    )
    .unwrap();
    let parts = converted["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|part| part["type"] == "output_text")
        .collect::<Vec<_>>();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0]["text"], "甲乙");
    assert!(
        parts[0]
            .get("annotations")
            .and_then(Value::as_array)
            .is_none_or(Vec::is_empty),
        "the first source Part is not cited"
    );
    assert_eq!(parts[1]["text"], "答案");
    assert_eq!(
        parts[1]["annotations"],
        json!([{"type":"url_citation","url":"https://example.com/","title":"来源","start_index":0,"end_index":2}])
    );
}

#[test]
fn round16_gemini_grounding_preserves_source_title_whitespace() {
    for title in ["  来源\n", ""] {
        let mut body = multi_part_response();
        body["candidates"][0]["groundingMetadata"]["groundingChunks"][0]["web"]["title"] =
            json!(title);
        let converted = crate::convert_response(
            "gemini:generate_content",
            "openai:responses",
            &body,
            &crate::FormatContext::default(),
        )
        .unwrap();
        assert_eq!(
            response_text_parts(&converted)[1]["annotations"][0]["title"],
            title
        );
    }
}

fn response_text_parts(body: &Value) -> Vec<&Value> {
    body["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|part| part["type"] == "output_text")
        .collect()
}

#[test]
fn round16_gemini_stream_grounding_maps_source_part_to_rendered_text() {
    let body = multi_part_response();
    let wire = format!("data: {body}\n\n").into_bytes();
    let context = json!({"provider_api_format":"gemini:generate_content","client_api_format":"openai:responses",
        "needs_conversion":true,"routing_execution_policy":{"strict_format_conversion":false}});
    let mut rewriter =
        crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
            &context,
        ))
        .unwrap();
    let mut converted = Vec::new();
    for chunk in wire.chunks(7) {
        converted.extend(rewriter.push_chunk(chunk).unwrap());
    }
    converted.extend(rewriter.finish().unwrap());
    let response =
        crate::formats::shared::sync_products::aggregate_openai_responses_stream_sync_response(
            &converted,
        )
        .unwrap();
    let parts = response_text_parts(&response);
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0]["text"], "甲乙答案");
    assert_eq!(
        parts[0]["annotations"],
        json!([{"type":"url_citation","url":"https://example.com/","title":"来源","start_index":2,"end_index":4}])
    );
}

#[test]
fn round16_gemini_native_aggregation_remaps_grounding_after_text_coalescing() {
    let body = multi_part_response();
    let wire = format!("data: {body}\n\n").into_bytes();
    let aggregated =
        crate::formats::shared::sync_products::aggregate_gemini_stream_sync_response(&wire)
            .unwrap();
    let converted = crate::convert_response(
        "gemini:generate_content",
        "openai:responses",
        &aggregated,
        &crate::FormatContext::default(),
    )
    .unwrap();
    let parts = response_text_parts(&converted);
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0]["text"], "甲乙答案");
    assert_eq!(
        parts[0]["annotations"],
        json!([{"type":"url_citation","url":"https://example.com/","title":"来源","start_index":2,"end_index":4}])
    );
}

#[test]
fn round16_gemini_grounding_rejects_unreliable_spans_without_clamping() {
    for segment in [
        json!({"partIndex":9,"startIndex":0,"endIndex":6}),
        json!({"partIndex":null,"startIndex":0,"endIndex":6}),
        json!({"partIndex":"1","startIndex":0,"endIndex":6}),
        json!({"partIndex":1,"startIndex":1,"endIndex":6}),
        json!({"partIndex":1,"startIndex":0,"endIndex":7}),
        json!({"partIndex":1,"startIndex":6,"endIndex":0}),
        json!({"partIndex":1,"startIndex":0,"endIndex":0}),
        json!({"partIndex":1,"startIndex":0}),
        json!({"partIndex":1,"startIndex":0,"endIndex":6,"text":"other"}),
        json!({"partIndex":"bad","part_index":1,"startIndex":0,"endIndex":6}),
    ] {
        let mut body = multi_part_response();
        body["candidates"][0]["groundingMetadata"]["groundingSupports"][0]["segment"] =
            segment.clone();
        for strict in [false, true] {
            let context = crate::FormatContext {
                strict_format_conversion: strict,
                ..Default::default()
            };
            for target in ["openai:chat", "openai:responses"] {
                assert!(
                    crate::convert_response("gemini:generate_content", target, &body, &context)
                        .is_err(),
                    "{target} strict={strict}: {segment}"
                );
            }
        }
        let loose = crate::convert_response(
            "gemini:generate_content",
            "claude:messages",
            &body,
            &crate::FormatContext::default(),
        )
        .unwrap();
        let citation = &loose["content"][0]["citations"][0];
        assert_eq!(citation["url"], "https://example.com/");
        assert_eq!(citation["encrypted_index"], "");
        assert_eq!(citation["cited_text"], "");
    }
}

#[test]
fn round16_gemini_grounding_snake_aliases_defaults_and_chat_offsets() {
    let mut body = multi_part_response();
    let candidate = body["candidates"][0].as_object_mut().unwrap();
    candidate.remove("groundingMetadata");
    candidate.insert("grounding_metadata".into(), json!({"grounding_chunks":[{"retrieved_context":{"uri":"https://example.com/"}}],
        "grounding_supports":[{"segment":{"part_index":1,"start_index":0,"end_index":6,"text":"答案"},"grounding_chunk_indices":[0]}]}));
    let chat = crate::convert_response(
        "gemini:generate_content",
        "openai:chat",
        &body,
        &crate::FormatContext::default(),
    )
    .unwrap();
    assert_eq!(chat["choices"][0]["message"]["content"], "甲乙答案");
    assert_eq!(
        chat["choices"][0]["message"]["annotations"],
        json!([{"type":"url_citation","url_citation":{"url":"https://example.com/","title":"","start_index":2,"end_index":4}}])
    );
    let segment =
        &mut body["candidates"][0]["grounding_metadata"]["grounding_supports"][0]["segment"];
    *segment = json!({"endIndex":6,"text":"甲乙"});
    let converted = crate::convert_response(
        "gemini:generate_content",
        "openai:responses",
        &body,
        &crate::FormatContext::default(),
    )
    .unwrap();
    assert_eq!(
        response_text_parts(&converted)[0]["annotations"][0]["start_index"],
        0
    );
    assert_eq!(
        response_text_parts(&converted)[0]["annotations"][0]["end_index"],
        2
    );
}

#[test]
fn round16_gemini_grounding_keeps_original_index_after_thinking_and_partial_tools() {
    let mut body = multi_part_response();
    body["candidates"][0]["content"]["parts"] = json!([
        {"text":"private","thought":true},
        {"functionCall":{"name":"lookup","partialArgs":[{"jsonPath":"$.n","numberValue":1}],"willContinue":true}},
        {"functionCall":{}},
        {"text":"答案"}
    ]);
    body["candidates"][0]["groundingMetadata"]["groundingSupports"][0]["segment"]["partIndex"] =
        json!(3);
    let converted = crate::convert_response(
        "gemini:generate_content",
        "openai:responses",
        &body,
        &crate::FormatContext::default(),
    )
    .unwrap();
    let parts = response_text_parts(&converted);
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0]["text"], "答案");
    assert_eq!(parts[0]["annotations"][0]["start_index"], 0);
    assert_eq!(parts[0]["annotations"][0]["end_index"], 2);
}

fn stream_bytes(events: &[Value]) -> Vec<u8> {
    events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect::<String>()
        .into_bytes()
}

fn rewrite(
    client: &str,
    wire: &[u8],
) -> Result<Vec<u8>, crate::formats::shared::AiSurfaceFinalizeError> {
    let context = json!({"provider_api_format":"gemini:generate_content","client_api_format":client,
        "needs_conversion":client!="gemini:generate_content","routing_execution_policy":{"strict_format_conversion":false}});
    let Some(mut rewriter) =
        crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
            &context,
        ))
    else {
        return Ok(wire.to_vec());
    };
    let mut converted = Vec::new();
    for chunk in wire.chunks(7) {
        converted.extend(rewriter.push_chunk(chunk)?);
    }
    converted.extend(rewriter.finish()?);
    Ok(converted)
}

#[test]
fn round16_gemini_grounding_accumulates_same_stream_slot_and_preserves_native_bytes() {
    let mut final_event = multi_part_response();
    final_event["candidates"][0]["content"]["parts"] = json!([]);
    final_event["candidates"][0]["groundingMetadata"]["groundingSupports"][0]["segment"] =
        json!({"startIndex":0,"endIndex":6,"text":"答案"});
    let events = [
        json!({"candidates":[{"index":0,"content":{"parts":[{"text":"答"}]}}]}),
        json!({"candidates":[{"index":0,"content":{"parts":[{"text":"案"}]}}]}),
        final_event,
    ];
    let wire = stream_bytes(&events);
    assert_eq!(rewrite("gemini:generate_content", &wire).unwrap(), wire);
    let converted = rewrite("openai:responses", &wire).unwrap();
    let response =
        crate::formats::shared::sync_products::aggregate_openai_responses_stream_sync_response(
            &converted,
        )
        .unwrap();
    let parts = response_text_parts(&response);
    assert_eq!(parts[0]["text"], "答案");
    assert_eq!(parts[0]["annotations"][0]["start_index"], 0);
    assert_eq!(parts[0]["annotations"][0]["end_index"], 2);
    assert_eq!(response["usage"]["total_tokens"], 5);
}

#[test]
fn round16_gemini_grounding_does_not_span_interleaved_or_reused_stream_slots() {
    for first in [
        json!({"parts":[{"text":"甲"},{"text":"插入"}]}),
        json!({"parts":[{"text":"private","thought":true}]}),
    ] {
        let mut final_event = multi_part_response();
        final_event["candidates"][0]["content"]["parts"] = json!([]);
        final_event["candidates"][0]["groundingMetadata"]["groundingSupports"][0]["segment"] =
            json!({"partIndex":0,"startIndex":0,"endIndex":6});
        let wire = stream_bytes(&[
            json!({"candidates":[{"index":0,"content":first}]}),
            json!({"candidates":[{"index":0,"content":{"parts":[{"text":"乙"}]}}]}),
            final_event,
        ]);
        assert!(rewrite("openai:responses", &wire).is_err());
        let native =
            crate::formats::shared::sync_products::aggregate_gemini_stream_sync_response(&wire)
                .unwrap();
        assert!(
            native["candidates"][0]["groundingMetadata"]["groundingSupports"][0]
                .get("segment")
                .is_none()
        );
        assert!(
            crate::convert_response(
                "gemini:generate_content",
                "openai:responses",
                &native,
                &crate::FormatContext::default()
            )
            .is_err()
        );
    }
}

#[test]
fn round16_gemini_aggregation_uses_grounding_of_the_selected_candidate() {
    let mut body = multi_part_response();
    let mut other = body["candidates"][0].clone();
    other["index"] = json!(1);
    other["content"]["parts"] = json!([{"text":"other"}]);
    other["groundingMetadata"]["groundingChunks"][0]["web"]["uri"] =
        json!("https://wrong.example/");
    body["candidates"].as_array_mut().unwrap().push(other);
    let aggregated = crate::formats::shared::sync_products::aggregate_gemini_stream_sync_response(
        &stream_bytes(&[body]),
    )
    .unwrap();
    assert_eq!(aggregated["candidates"][0]["index"], 0);
    let converted = crate::convert_response(
        "gemini:generate_content",
        "openai:responses",
        &aggregated,
        &crate::FormatContext::default(),
    )
    .unwrap();
    assert_eq!(
        response_text_parts(&converted)[0]["annotations"][0]["url"],
        "https://example.com/"
    );
}

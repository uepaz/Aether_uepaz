use base64::Engine as _;
use serde_json::{Value, json};

const GEMINI: &str = "gemini:generate_content";

#[test]
fn round14_public_prompt_block_query_matches_parser_and_rejects_business_values() {
    use crate::formats::gemini::generate_content::response::gemini_prompt_block_reason_from_response;
    for reason in [
        "SAFETY",
        "OTHER",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "IMAGE_SAFETY",
    ] {
        for shape in ["plain", "snake", "empty_candidates", "no_usage", "envelope"] {
            let body = blocked(reason, shape);
            assert_eq!(
                gemini_prompt_block_reason_from_response(&body),
                Some(reason)
            );
            assert!(crate::from_gemini_to_canonical_response(&body).is_some());
        }
    }
    let mut camel = blocked("SAFETY", "plain");
    camel["promptFeedback"]["block_reason"] = json!("FUTURE_REASON");
    camel["prompt_feedback"] = json!({"block_reason":"OTHER"});
    assert_eq!(
        gemini_prompt_block_reason_from_response(&camel),
        Some("SAFETY")
    );
    for body in [
        Value::Null,
        json!([]),
        json!({"promptFeedback":{"blockReason":""},"prompt_feedback":{"block_reason":"SAFETY"}}),
        json!({"promptFeedback":{"blockReason":"BLOCK_REASON_UNSPECIFIED"}}),
        json!({"promptFeedback":{"blockReason":"FUTURE_REASON"}}),
        json!({"promptFeedback":{"safetyRatings":[{"probability":"HIGH"}]}}),
        json!({"promptFeedback":{"blockReason":"SAFETY"},"candidates":null}),
        json!({"promptFeedback":{"blockReason":"SAFETY"},"candidates":{}}),
        json!({"promptFeedback":{"blockReason":"SAFETY"},"candidates":[{}]}),
        json!({"promptFeedback":{"blockReason":"SAFETY"},"error":{"message":"upstream failure"}}),
        json!({"error":null,"response":{"promptFeedback":{"blockReason":"SAFETY"}}}),
        json!({"response":{"promptFeedback":{"blockReason":"SAFETY"},"error":{"message":"upstream failure"}}}),
        json!({"metadata":{"response":{"promptFeedback":{"blockReason":"SAFETY"}}}}),
        json!({"response":{"metadata":{"promptFeedback":{"blockReason":"SAFETY"}}}}),
        json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"lookup",
            "args":{"promptFeedback":{"blockReason":"SAFETY"}}}}]}}]}),
    ] {
        assert_eq!(
            gemini_prompt_block_reason_from_response(&body),
            None,
            "{body}"
        );
    }
}

fn blocked(reason: &str, shape: &str) -> Value {
    let mut body = if shape == "snake" {
        json!({"response_id":"blocked-1","model_version":"gemini-model",
            "prompt_feedback":{"block_reason":reason},
            "usage_metadata":{"prompt_token_count":2,"candidates_token_count":0,"total_token_count":2}})
    } else {
        json!({"responseId":"blocked-1","modelVersion":"gemini-model",
            "promptFeedback":{"blockReason":reason},
            "usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":0,"totalTokenCount":2}})
    };
    if shape == "empty_candidates" {
        body["candidates"] = json!([]);
    }
    if matches!(shape, "no_usage" | "envelope") {
        body.as_object_mut().unwrap().remove("usageMetadata");
    }
    if shape == "envelope" {
        json!({"response":body})
    } else {
        body
    }
}

fn context(client: &str, strict: bool) -> Value {
    json!({"provider_api_format":GEMINI,"client_api_format":client,"needs_conversion":client != GEMINI,
        "upstream_url":"https://generativelanguage.googleapis.com/v1beta/models/m:streamGenerateContent",
        "routing_execution_policy":{"strict_format_conversion":strict}})
}

fn assert_rejection(body: &Value, client: &str) {
    match client {
        "openai:chat" => {
            assert_eq!(body["choices"][0]["finish_reason"], "content_filter");
            assert!(
                body["choices"][0]["message"]["content"]
                    .as_str()
                    .is_none_or(str::is_empty)
            );
        }
        "openai:responses" => {
            assert_eq!(body["status"], "incomplete");
            assert_eq!(body["incomplete_details"]["reason"], "content_filter");
            assert!(body["output"].as_array().unwrap().is_empty());
        }
        "claude:messages" => {
            assert_eq!(body["stop_reason"], "refusal");
            assert!(
                body["content"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|part| part["text"].as_str().is_none_or(str::is_empty))
            );
        }
        _ => unreachable!(),
    }
}

#[test]
fn round14_prompt_feedback_json_aliases_envelopes_and_known_reasons() {
    for reason in [
        "SAFETY",
        "OTHER",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "IMAGE_SAFETY",
    ] {
        for shape in ["plain", "snake", "empty_candidates", "no_usage", "envelope"] {
            let body = blocked(reason, shape);
            for client in ["openai:chat", "openai:responses", "claude:messages"] {
                for strict in [false, true] {
                    let converted = crate::convert_response(
                        GEMINI,
                        client,
                        &body,
                        &crate::FormatContext::default().with_strict_format_conversion(strict),
                    )
                    .unwrap_or_else(|error| {
                        panic!("{reason}/{shape}/{client}/strict={strict}: {error}")
                    });
                    assert_rejection(&converted, client);
                }
            }
        }
    }
}

#[test]
fn round14_prompt_feedback_nonterminal_values_and_camel_priority() {
    for reason in [
        Value::Null,
        json!(""),
        json!("BLOCK_REASON_UNSPECIFIED"),
        json!("FUTURE_REASON"),
    ] {
        let body = json!({"promptFeedback":{"blockReason":reason,"block_reason":"SAFETY"},
            "prompt_feedback":{"block_reason":"SAFETY"}});
        assert!(
            crate::from_gemini_to_canonical_response(&body).is_none(),
            "{body}"
        );
    }
    let body = json!({"promptFeedback":{"safetyRatings":[{"probability":"LOW"}]},
        "prompt_feedback":{"block_reason":"SAFETY"}});
    assert!(crate::from_gemini_to_canonical_response(&body).is_none());
    let mut body = blocked("SAFETY", "plain");
    body["promptFeedback"]["block_reason"] = json!("FUTURE_REASON");
    body["prompt_feedback"] = json!({"block_reason":"FUTURE_REASON"});
    let converted = crate::convert_response(
        GEMINI,
        "openai:chat",
        &body,
        &crate::FormatContext::default(),
    )
    .unwrap();
    assert_rejection(&converted, "openai:chat");
}

#[test]
fn round14_prompt_feedback_aggregation_preserves_raw_block_and_usage() {
    use crate::formats::shared::sync_products::{
        StandardSyncFinalizeNormalizedProduct, aggregate_gemini_stream_sync_response,
        maybe_build_standard_sync_finalize_product_from_normalized_payload,
    };
    for shape in ["plain", "snake", "empty_candidates", "no_usage", "envelope"] {
        let body = blocked("BLOCKLIST", shape);
        let wire = format!("data: {body}\n\n");
        let aggregated =
            aggregate_gemini_stream_sync_response(wire.as_bytes()).unwrap_or_else(|| {
                panic!("{shape}: blocked streams must aggregate without candidates")
            });
        assert_eq!(
            aggregated["promptFeedback"]
                .get("blockReason")
                .or_else(|| aggregated["promptFeedback"].get("block_reason")),
            Some(&json!("BLOCKLIST"))
        );
        assert!(
            aggregated
                .get("candidates")
                .is_none_or(|value| value.as_array().is_some_and(Vec::is_empty)),
            "do not invent a candidate for a prompt-level block"
        );
        assert_eq!(aggregated["responseId"], "blocked-1");
        assert_eq!(aggregated["modelVersion"], "gemini-model");
        assert_eq!(
            aggregated.get("usageMetadata").is_some(),
            !matches!(shape, "no_usage" | "envelope")
        );
        let encoded = base64::engine::general_purpose::STANDARD.encode(wire.as_bytes());
        for (client, kind) in [
            ("openai:chat", "openai_chat_sync_finalize"),
            ("openai:responses", "openai_responses_sync_finalize"),
            ("claude:messages", "claude_chat_sync_finalize"),
        ] {
            let product = maybe_build_standard_sync_finalize_product_from_normalized_payload(
                kind,
                200,
                Some(&context(client, true)),
                None,
                Some(&encoded),
            )
            .unwrap()
            .unwrap();
            let StandardSyncFinalizeNormalizedProduct::CrossFormat(product) = product else {
                panic!("{shape}/{client}: expected a converted refusal, not a provider error");
            };
            assert_rejection(&product.client_body_json, client);
            assert_eq!(
                product.provider_body_json["promptFeedback"],
                aggregated["promptFeedback"]
            );
            assert_eq!(
                product.provider_body_json["usageMetadata"],
                aggregated["usageMetadata"]
            );
        }
    }
}

#[test]
fn round14_prompt_feedback_json_stream_bridge_reaches_native_and_foreign_clients() {
    for shape in ["plain", "snake", "empty_candidates", "no_usage", "envelope"] {
        let body = blocked("PROHIBITED_CONTENT", shape);
        for client in [GEMINI, "openai:chat", "openai:responses", "claude:messages"] {
            let outcome =
                crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream(
                    &body,
                    GEMINI,
                    client,
                    Some(&context(client, true)),
                )
                .unwrap()
                .unwrap_or_else(|| panic!("{shape}/{client}: prompt block must bridge"));
            let summary = outcome.terminal_summary.expect("prompt block is terminal");
            assert!(summary.observed_finish);
            assert!(summary.parser_error.is_none());
            assert_eq!(summary.finish_reason.as_deref(), Some("content_filter"));
            let events = crate::formats::shared::sse_framing::parse_sse_events(&outcome.sse_body)
                .unwrap()
                .into_iter()
                .filter_map(|event| serde_json::from_str::<Value>(&event.data).ok())
                .collect::<Vec<_>>();
            match client {
                GEMINI => assert_eq!(events, vec![body.clone()]),
                "openai:chat" => assert!(
                    events
                        .iter()
                        .any(|event| event["choices"][0]["finish_reason"] == "content_filter")
                ),
                "openai:responses" => assert!(
                    events
                        .iter()
                        .any(|event| event["response"]["status"] == "incomplete"
                            && event["response"]["incomplete_details"]["reason"]
                                == "content_filter")
                ),
                _ => assert!(events.iter().any(|event| event["type"] == "message_delta"
                    && event["delta"]["stop_reason"] == "refusal")),
            }
        }
    }
}

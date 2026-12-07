use std::collections::BTreeMap;

use aether_ai_formats::formats::openai::usage::OpenAiUsageFormat;

use crate::StandardizedUsage;

pub struct UsageMapper;

impl UsageMapper {
    pub fn map(
        raw_usage: &serde_json::Value,
        api_format: &str,
        extra_mapping: Option<&BTreeMap<String, String>>,
    ) -> StandardizedUsage {
        if !raw_usage.is_object() {
            return StandardizedUsage::new();
        }

        let mut usage = StandardizedUsage::new();
        apply_openai_usage_fields(raw_usage, api_format, &mut usage);
        let mut mapping = base_mapping(api_format, raw_usage);
        if let Some(extra_mapping) = extra_mapping {
            // A custom rule can redirect a native source away from its default
            // field. Remove that default before applying custom rules last.
            for source in extra_mapping.keys() {
                mapping.remove(source);
            }
        }

        let mut output_source = None;
        for (source_path, target_field) in mapping
            .iter()
            .chain(extra_mapping.into_iter().flat_map(|custom| custom.iter()))
        {
            if let Some(value) = get_nested_value(raw_usage, source_path) {
                usage.set(target_field, value.clone());
                if target_field == "output_tokens" {
                    output_source = Some(source_path.clone());
                }
            }
        }

        include_gemini_thought_tokens(
            raw_usage,
            api_format,
            output_source.as_deref(),
            extra_mapping,
            &mut usage,
        );
        derive_missing_input_tokens(raw_usage, api_format, &mut usage);
        copy_explicit_total_tokens(raw_usage, api_format, &mut usage);
        usage.normalize_cache_creation_breakdown()
    }

    pub fn map_from_response(response: &serde_json::Value, api_format: &str) -> StandardizedUsage {
        let family = api_family(api_format);
        let mut usage = if let Some(usage_value) = resolve_usage_value(response, family.as_str()) {
            Self::map(usage_value, api_format, None)
        } else {
            StandardizedUsage::new()
        };
        if is_openai_image_api(api_format) {
            apply_openai_image_response_dimensions(response, &mut usage);
        }
        usage
    }
}

fn openai_usage_format(api_format: &str) -> OpenAiUsageFormat {
    match api_kind(api_format).as_str() {
        "" | "chat" | "embedding" => OpenAiUsageFormat::Chat,
        _ => OpenAiUsageFormat::Responses,
    }
}

fn apply_openai_usage_fields(
    raw_usage: &serde_json::Value,
    api_format: &str,
    usage: &mut StandardizedUsage,
) {
    if api_family(api_format).as_str() != "openai" {
        return;
    }
    let Some(raw) = raw_usage.as_object() else {
        return;
    };
    let format = openai_usage_format(api_format);
    for (field, value) in [
        ("input_tokens", format.input_tokens(raw)),
        ("output_tokens", format.output_tokens(raw)),
        ("cache_read_tokens", format.cache_read_tokens(raw)),
        ("cache_creation_tokens", format.cache_write_tokens(raw)),
        ("reasoning_tokens", format.reasoning_tokens(raw)),
    ] {
        if let Some(value) = value {
            usage.set(field, value.clone());
        }
    }
}

fn include_gemini_thought_tokens(
    raw_usage: &serde_json::Value,
    api_format: &str,
    output_source: Option<&str>,
    extra_mapping: Option<&BTreeMap<String, String>>,
    usage: &mut StandardizedUsage,
) {
    if api_family(api_format) != "gemini" {
        return;
    }
    // Only the native candidates counter excludes thoughts. An explicitly
    // mapped output counter is authoritative and may already include them.
    let envelope = gemini_usage_envelope_key(raw_usage);
    let candidates = gemini_usage_field_path(
        raw_usage,
        None,
        "candidatesTokenCount",
        "candidates_token_count",
    );
    let nested_candidates = envelope.and_then(|key| {
        gemini_usage_field_path(
            raw_usage,
            Some(key),
            "candidatesTokenCount",
            "candidates_token_count",
        )
    });
    let thoughts = gemini_usage_field_path(
        raw_usage,
        None,
        "thoughtsTokenCount",
        "thoughts_token_count",
    );
    let nested_thoughts = envelope.and_then(|key| {
        gemini_usage_field_path(
            raw_usage,
            Some(key),
            "thoughtsTokenCount",
            "thoughts_token_count",
        )
    });
    let thoughts_path = match output_source {
        Some(source) if extra_mapping.is_some_and(|mapping| mapping.contains_key(source)) => return,
        Some(source) if Some(source) == candidates.as_deref() => thoughts,
        Some(source) if Some(source) == nested_candidates.as_deref() => nested_thoughts,
        Some(_) => return,
        None => {
            // An explicitly remapped candidates counter is not missing. Only
            // thought-only native usage can supply output without candidates.
            if candidates.is_some() || nested_candidates.is_some() {
                return;
            }
            nested_thoughts.or(thoughts)
        }
    };
    let Some(thoughts_path) = thoughts_path else {
        return;
    };

    if let Some(thoughts) =
        numeric_i64(get_nested_value(raw_usage, &thoughts_path)).filter(|thoughts| *thoughts >= 0)
    {
        usage.output_tokens = usage.output_tokens.saturating_add(thoughts);
    }
}

pub fn map_usage(raw_usage: &serde_json::Value, api_format: &str) -> StandardizedUsage {
    UsageMapper::map(raw_usage, api_format, None)
}

pub fn map_usage_from_response(
    response: &serde_json::Value,
    api_format: &str,
) -> StandardizedUsage {
    UsageMapper::map_from_response(response, api_format)
}

fn api_family(api_format: &str) -> String {
    api_format
        .split(':')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

fn api_kind(api_format: &str) -> String {
    api_format
        .split(':')
        .nth(1)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

fn is_openai_image_api(api_format: &str) -> bool {
    api_family(api_format).as_str() == "openai" && api_kind(api_format).as_str() == "image"
}

fn apply_openai_image_response_dimensions(
    response: &serde_json::Value,
    usage: &mut StandardizedUsage,
) {
    let image_count = openai_image_response_image_count(response);
    if image_count <= 0 {
        return;
    }

    usage.request_count = image_count;
    usage
        .dimensions
        .insert("image_count".to_string(), serde_json::json!(image_count));
}

fn openai_image_response_image_count(response: &serde_json::Value) -> i64 {
    response
        .get("data")
        .and_then(serde_json::Value::as_array)
        .map(|items| items.len() as i64)
        .filter(|value| *value > 0)
        .or_else(|| image_result_count(response.get("result")))
        .unwrap_or(0)
}

fn image_result_count(value: Option<&serde_json::Value>) -> Option<i64> {
    match value? {
        serde_json::Value::Array(items) => Some(items.len() as i64).filter(|count| *count > 0),
        serde_json::Value::Object(object) if !object.is_empty() => Some(1),
        serde_json::Value::String(text) if !text.trim().is_empty() => Some(1),
        _ => None,
    }
}

/// Only these schema positions are native Gemini usage. Custom mappings keep
/// their literal source paths and continue to run after the native defaults.
fn gemini_usage_envelope_key(raw: &serde_json::Value) -> Option<&'static str> {
    if raw.get("usageMetadata").is_some() {
        Some("usageMetadata")
    } else if raw.get("usage_metadata").is_some() {
        Some("usage_metadata")
    } else {
        None
    }
}

fn gemini_usage_field_path(
    raw: &serde_json::Value,
    envelope: Option<&str>,
    camel: &str,
    snake: &str,
) -> Option<String> {
    let object = match envelope {
        Some(key) => raw.get(key)?,
        None => raw,
    };
    let field = if object.get(camel).is_some() {
        camel
    } else if object.get(snake).is_some() {
        snake
    } else {
        return None;
    };
    Some(match envelope {
        Some(key) => format!("{key}.{field}"),
        None => field.to_owned(),
    })
}

fn base_mapping(api_format: &str, raw_usage: &serde_json::Value) -> BTreeMap<String, String> {
    let mut mapping = BTreeMap::new();
    match api_family(api_format).as_str() {
        "openai" => {
            // 有别名的字段由协议适配器解析，不能依赖 BTreeMap 的字典顺序覆盖。
            mapping.insert(
                "cache_creation.ephemeral_5m_input_tokens".to_string(),
                "cache_creation_ephemeral_5m_tokens".to_string(),
            );
            mapping.insert(
                "cache_creation.ephemeral_1h_input_tokens".to_string(),
                "cache_creation_ephemeral_1h_tokens".to_string(),
            );
        }
        "gemini" => {
            // Select aliases before constructing the ordered map. Adding both
            // spellings would let lexicographic order override a present camel
            // field (including an authoritative null or zero).
            for scope in std::iter::once(None).chain(gemini_usage_envelope_key(raw_usage).map(Some))
            {
                for (camel, snake, target) in [
                    ("promptTokenCount", "prompt_token_count", "input_tokens"),
                    (
                        "candidatesTokenCount",
                        "candidates_token_count",
                        "output_tokens",
                    ),
                    (
                        "thoughtsTokenCount",
                        "thoughts_token_count",
                        "reasoning_tokens",
                    ),
                    (
                        "cachedContentTokenCount",
                        "cached_content_token_count",
                        "cache_read_tokens",
                    ),
                ] {
                    if let Some(path) = gemini_usage_field_path(raw_usage, scope, camel, snake) {
                        mapping.insert(path, target.to_owned());
                    }
                }
            }
        }
        "claude" | "anthropic" => {
            mapping.insert("input_tokens".to_string(), "input_tokens".to_string());
            mapping.insert("output_tokens".to_string(), "output_tokens".to_string());
            mapping.insert(
                "cache_creation_input_tokens".to_string(),
                "cache_creation_tokens".to_string(),
            );
            mapping.insert(
                "cache_creation.ephemeral_5m_input_tokens".to_string(),
                "cache_creation_ephemeral_5m_tokens".to_string(),
            );
            mapping.insert(
                "cache_creation.ephemeral_1h_input_tokens".to_string(),
                "cache_creation_ephemeral_1h_tokens".to_string(),
            );
            mapping.insert(
                "cache_read_input_tokens".to_string(),
                "cache_read_tokens".to_string(),
            );
        }
        _ => {
            mapping.insert("input_tokens".to_string(), "input_tokens".to_string());
            mapping.insert("output_tokens".to_string(), "output_tokens".to_string());
            mapping.insert(
                "cache_creation_input_tokens".to_string(),
                "cache_creation_tokens".to_string(),
            );
            mapping.insert(
                "cache_read_input_tokens".to_string(),
                "cache_read_tokens".to_string(),
            );
        }
    }
    mapping
}

fn derive_missing_input_tokens(
    raw_usage: &serde_json::Value,
    api_format: &str,
    usage: &mut StandardizedUsage,
) {
    if usage.input_tokens > 0 || api_family(api_format).as_str() != "openai" {
        return;
    }
    if raw_usage
        .as_object()
        .and_then(|raw| openai_usage_format(api_format).input_tokens(raw))
        .is_some()
    {
        return;
    }

    let Some(total_tokens) = numeric_i64(raw_usage.get("total_tokens")) else {
        return;
    };
    let inferred_input_tokens = total_tokens.saturating_sub(usage.output_tokens);
    if inferred_input_tokens > 0 {
        usage.input_tokens = inferred_input_tokens;
    }
}

fn copy_explicit_total_tokens(
    raw_usage: &serde_json::Value,
    api_format: &str,
    usage: &mut StandardizedUsage,
) {
    let total_tokens = match api_family(api_format).as_str() {
        "gemini" => {
            gemini_usage_field_path(raw_usage, None, "totalTokenCount", "total_token_count")
                .and_then(|path| numeric_i64(get_nested_value(raw_usage, &path)))
                .or_else(|| {
                    gemini_usage_envelope_key(raw_usage)
                        .and_then(|key| {
                            gemini_usage_field_path(
                                raw_usage,
                                Some(key),
                                "totalTokenCount",
                                "total_token_count",
                            )
                        })
                        .and_then(|path| numeric_i64(get_nested_value(raw_usage, &path)))
                })
        }
        _ => numeric_i64(raw_usage.get("total_tokens")),
    };
    if let Some(total_tokens) = total_tokens.filter(|value| *value > 0) {
        usage
            .dimensions
            .insert("total_tokens".to_string(), serde_json::json!(total_tokens));
    }
}

fn numeric_i64(value: Option<&serde_json::Value>) -> Option<i64> {
    value.and_then(|value| {
        value
            .as_i64()
            .or_else(|| value.as_u64().and_then(|number| i64::try_from(number).ok()))
    })
}

fn get_nested_value<'a>(value: &'a serde_json::Value, path: &str) -> Option<&'a serde_json::Value> {
    let mut current = value;
    for segment in path.split('.') {
        current = current.get(segment)?;
    }
    Some(current)
}

fn resolve_usage_value<'a>(
    response: &'a serde_json::Value,
    family: &str,
) -> Option<&'a serde_json::Value> {
    match family {
        "gemini" => {
            if let Some(usage) = response
                .get("usageMetadata")
                .or_else(|| response.get("usage_metadata"))
            {
                return Some(usage);
            }
            if let Some(usage) = response
                .get("candidates")
                .and_then(|value| value.get(0))
                .and_then(|value| {
                    value
                        .get("usageMetadata")
                        .or_else(|| value.get("usage_metadata"))
                })
            {
                return Some(usage);
            }
        }
        _ => {
            if let Some(usage) = response.get("usage") {
                return Some(usage);
            }
        }
    }

    for nested_key in ["response", "message", "item"] {
        if let Some(nested) = response.get(nested_key) {
            if let Some(usage) = resolve_usage_value(nested, family) {
                return Some(usage);
            }
        }
    }

    if let Some(chunks) = response.get("chunks").and_then(serde_json::Value::as_array) {
        for chunk in chunks.iter().rev() {
            if let Some(usage) = resolve_usage_value(chunk, family) {
                return Some(usage);
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::{map_usage, map_usage_from_response};

    #[test]
    fn openai_usage_prefers_protocol_fields_over_compatibility_fields() {
        for format in [
            "openai:chat",
            "openai:responses",
            "openai:responses:compact",
        ] {
            let chat = format == "openai:chat";
            for (input, output, cached, reasoning) in [(3197, 1034, 2000, 100), (0, 0, 0, 0)] {
                let mut raw = serde_json::json!({
                    "prompt_tokens": 71, "completion_tokens": 29,
                    "input_tokens": 71, "output_tokens": 29,
                    "prompt_tokens_details": {"cached_tokens": 17, "cache_write_tokens": 19},
                    "input_tokens_details": {"cached_tokens": 17, "cache_write_tokens": 19},
                    "completion_tokens_details": {"reasoning_tokens": 13},
                    "output_tokens_details": {"reasoning_tokens": 13},
                    "total_tokens": input + output,
                });
                raw[if chat {
                    "prompt_tokens"
                } else {
                    "input_tokens"
                }] = input.into();
                raw[if chat {
                    "completion_tokens"
                } else {
                    "output_tokens"
                }] = output.into();
                raw[if chat {
                    "prompt_tokens_details"
                } else {
                    "input_tokens_details"
                }] = serde_json::json!({"cached_tokens": cached, "cache_write_tokens": 0});
                raw[if chat {
                    "completion_tokens_details"
                } else {
                    "output_tokens_details"
                }] = serde_json::json!({"reasoning_tokens": reasoning});
                let usage = map_usage(&raw, format);
                assert_eq!(
                    (
                        usage.input_tokens,
                        usage.output_tokens,
                        usage.cache_read_tokens,
                        usage.cache_creation_tokens,
                        usage.reasoning_tokens
                    ),
                    (input, output, cached, 0, reasoning),
                    "{format}: {raw}",
                );
            }
        }
    }

    #[test]
    fn openai_usage_preserves_explicit_zero_input_instead_of_deriving_it() {
        for format in ["openai:chat", "openai:responses"] {
            let raw = if format == "openai:chat" {
                serde_json::json!({"prompt_tokens": 0, "completion_tokens": 5, "total_tokens": 100})
            } else {
                serde_json::json!({"input_tokens": 0, "output_tokens": 5, "total_tokens": 100})
            };
            assert_eq!(map_usage(&raw, format).input_tokens, 0, "{format}");
        }
    }

    #[test]
    fn chat_usage_with_zero_compatibility_aliases_keeps_reported_counts() {
        let usage = map_usage_from_response(
            &serde_json::json!({"usage": {
                "prompt_tokens": 3197, "completion_tokens": 1034, "total_tokens": 4231,
                "input_tokens": 0, "output_tokens": 0,
            }}),
            "openai:chat",
        );
        assert_eq!((usage.input_tokens, usage.output_tokens), (3197, 1034));
        assert_eq!(usage.dimensions["total_tokens"], 4231);
    }

    #[test]
    fn openai_usage_keeps_compatibility_fallback_for_missing_native_fields() {
        for format in ["openai:chat", "openai:responses"] {
            let aliases = if format == "openai:chat" {
                serde_json::json!({"input_tokens": 3197, "output_tokens": 1034,
                    "input_tokens_details": {"cached_tokens": 42},
                    "output_tokens_details": {"reasoning_tokens": 8}})
            } else {
                serde_json::json!({"prompt_tokens": 3197, "completion_tokens": 1034,
                    "prompt_tokens_details": {"cached_tokens": 42},
                    "completion_tokens_details": {"reasoning_tokens": 8}})
            };
            let usage = map_usage(&aliases, format);
            assert_eq!(
                (
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.cache_read_tokens,
                    usage.reasoning_tokens
                ),
                (3197, 1034, 42, 8)
            );
        }
    }

    #[test]
    fn openai_usage_derives_missing_input_from_selected_protocol_output() {
        for format in ["openai:chat", "openai:responses"] {
            let raw = if format == "openai:chat" {
                serde_json::json!({"completion_tokens": 0, "output_tokens": 1034, "total_tokens": 4231})
            } else {
                serde_json::json!({"output_tokens": 0, "completion_tokens": 1034, "total_tokens": 4231})
            };
            let usage = map_usage(&raw, format);
            assert_eq!((usage.input_tokens, usage.output_tokens), (4231, 0));
        }
    }

    #[test]
    fn maps_openai_usage() {
        let usage = map_usage(
            &serde_json::json!({
                "prompt_tokens": 12,
                "completion_tokens": 8,
                "prompt_tokens_details": {
                    "cached_tokens": 2,
                    "cached_creation_tokens": 1
                },
                "completion_tokens_details": { "reasoning_tokens": 3 }
            }),
            "openai:chat",
        );

        assert_eq!(usage.input_tokens, 12);
        assert_eq!(usage.output_tokens, 8);
        assert_eq!(usage.cache_creation_tokens, 1);
        assert_eq!(usage.cache_read_tokens, 2);
        assert_eq!(usage.reasoning_tokens, 3);
    }

    #[test]
    fn maps_openai_responses_usage_from_response() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "usage": {
                    "input_tokens": 14,
                    "output_tokens": 6,
                    "total_tokens": 20,
                    "input_tokens_details": {
                        "cached_tokens": 3,
                        "cached_creation_tokens": 2
                    },
                    "output_tokens_details": {
                        "reasoning_tokens": 1
                    }
                }
            }),
            "openai:responses",
        );

        assert_eq!(usage.input_tokens, 14);
        assert_eq!(usage.output_tokens, 6);
        assert_eq!(usage.cache_creation_tokens, 2);
        assert_eq!(usage.cache_read_tokens, 3);
        assert_eq!(usage.reasoning_tokens, 1);
    }

    #[test]
    fn maps_openai_responses_cache_write_tokens() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "usage": {
                    "input_tokens": 32_963,
                    "input_tokens_details": {
                        "cache_write_tokens": 512,
                        "cached_creation_tokens": 1,
                        "cached_tokens": 30_336
                    },
                    "output_tokens": 129,
                    "output_tokens_details": {
                        "reasoning_tokens": 8
                    },
                    "total_tokens": 33_092
                }
            }),
            "openai:responses",
        );

        assert_eq!(usage.input_tokens, 32_963);
        assert_eq!(usage.output_tokens, 129);
        assert_eq!(usage.cache_creation_tokens, 512);
        assert_eq!(usage.cache_read_tokens, 30_336);
        assert_eq!(usage.reasoning_tokens, 8);
    }

    #[test]
    fn maps_openai_responses_usage_with_missing_input_from_total() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "usage": {
                    "output_tokens": 899,
                    "total_tokens": 53_499,
                    "input_tokens_details": {
                        "cached_tokens": 52_600
                    }
                }
            }),
            "openai:responses",
        );

        assert_eq!(usage.input_tokens, 52_600);
        assert_eq!(usage.output_tokens, 899);
        assert_eq!(usage.cache_read_tokens, 52_600);
    }

    #[test]
    fn keeps_missing_input_derivation_scoped_to_openai() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "usage": {
                    "output_tokens": 7,
                    "total_tokens": 17,
                    "cache_read_input_tokens": 10
                }
            }),
            "claude:messages",
        );

        assert_eq!(usage.input_tokens, 0);
        assert_eq!(usage.output_tokens, 7);
        assert_eq!(usage.cache_read_tokens, 10);
    }

    #[test]
    fn maps_openai_responses_with_top_level_cache_fields() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "usage": {
                    "input_tokens": 6,
                    "output_tokens": 20,
                    "cache_creation_input_tokens": 42_262,
                    "cache_read_input_tokens": 0
                }
            }),
            "openai:chat",
        );

        assert_eq!(usage.input_tokens, 6);
        assert_eq!(usage.output_tokens, 20);
        assert_eq!(usage.cache_creation_tokens, 42_262);
        assert_eq!(usage.cache_read_tokens, 0);
    }

    #[test]
    fn maps_openai_responses_usage_from_stream_chunks() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "chunks": [
                    {
                        "type": "response.created",
                        "response": {
                            "id": "resp_123",
                            "object": "response"
                        }
                    },
                    {
                        "type": "response.completed",
                        "response": {
                            "id": "resp_123",
                            "object": "response",
                            "usage": {
                                "input_tokens": 9,
                                "output_tokens": 4,
                                "total_tokens": 13,
                                "input_tokens_details": {
                                    "cached_tokens": 5,
                                    "cached_creation_tokens": 2
                                },
                                "output_tokens_details": {
                                    "reasoning_tokens": 1
                                }
                            }
                        }
                    }
                ]
            }),
            "openai:responses",
        );

        assert_eq!(usage.input_tokens, 9);
        assert_eq!(usage.output_tokens, 4);
        assert_eq!(usage.cache_creation_tokens, 2);
        assert_eq!(usage.cache_read_tokens, 5);
        assert_eq!(usage.reasoning_tokens, 1);
    }

    #[test]
    fn maps_claude_usage() {
        let usage = map_usage(
            &serde_json::json!({
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_creation_input_tokens": 4,
                "cache_read_input_tokens": 1
            }),
            "claude:messages",
        );

        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.output_tokens, 5);
        assert_eq!(usage.cache_creation_tokens, 4);
        assert_eq!(usage.cache_read_tokens, 1);
    }

    #[test]
    fn maps_claude_usage_from_stream_chunks() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "chunks": [
                    {
                        "type": "message_start",
                        "message": {
                            "usage": {
                                "input_tokens": 5,
                                "cache_creation_input_tokens": 59_573,
                                "cache_read_input_tokens": 0,
                                "output_tokens": 0
                            }
                        }
                    },
                    {
                        "type": "message_delta",
                        "usage": {
                            "input_tokens": 5,
                            "cache_creation_input_tokens": 59_573,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 162
                        }
                    }
                ]
            }),
            "claude:messages",
        );

        assert_eq!(usage.input_tokens, 5);
        assert_eq!(usage.output_tokens, 162);
        assert_eq!(usage.cache_creation_tokens, 59_573);
        assert_eq!(usage.cache_read_tokens, 0);
    }

    #[test]
    fn maps_claude_usage_from_message_start_chunk() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "chunks": [
                    {
                        "type": "message_start",
                        "message": {
                            "usage": {
                                "input_tokens": 5,
                                "cache_creation_input_tokens": 59_573,
                                "cache_read_input_tokens": 0,
                                "output_tokens": 0
                            }
                        }
                    }
                ]
            }),
            "claude:messages",
        );

        assert_eq!(usage.input_tokens, 5);
        assert_eq!(usage.output_tokens, 0);
        assert_eq!(usage.cache_creation_tokens, 59_573);
        assert_eq!(usage.cache_read_tokens, 0);
    }

    #[test]
    fn maps_claude_usage_with_large_cache_read_tokens_without_subtracting_input() {
        let usage = map_usage(
            &serde_json::json!({
                "input_tokens": 4941,
                "cache_creation_input_tokens": 687,
                "cache_read_input_tokens": 52873,
                "output_tokens": 973
            }),
            "claude:messages",
        );

        assert_eq!(usage.input_tokens, 4941);
        assert_eq!(usage.cache_creation_tokens, 687);
        assert_eq!(usage.cache_read_tokens, 52873);
        assert_eq!(usage.output_tokens, 973);
    }

    #[test]
    fn maps_claude_usage_with_cache_creation_total_and_zero_ttl_breakdown() {
        let usage = map_usage(
            &serde_json::json!({
                "cache_creation": {
                    "ephemeral_1h_input_tokens": 0,
                    "ephemeral_5m_input_tokens": 0
                },
                "cache_creation_input_tokens": 2051,
                "cache_read_input_tokens": 2051,
                "inference_geo": "inference_geo",
                "input_tokens": 2095,
                "output_tokens": 503,
                "server_tool_use": {
                    "web_fetch_requests": 2,
                    "web_search_requests": 0
                },
                "service_tier": "standard"
            }),
            "claude:messages",
        );

        assert_eq!(usage.input_tokens, 2095);
        assert_eq!(usage.cache_creation_tokens, 2051);
        assert_eq!(usage.cache_creation_ephemeral_5m_tokens, 0);
        assert_eq!(usage.cache_creation_ephemeral_1h_tokens, 0);
        assert_eq!(usage.cache_read_tokens, 2051);
        assert_eq!(usage.output_tokens, 503);
    }

    #[test]
    fn maps_claude_usage_with_ephemeral_cache_breakdown() {
        let usage = map_usage(
            &serde_json::json!({
                "input_tokens": 1,
                "output_tokens": 8,
                "cache_creation": {
                    "ephemeral_1h_input_tokens": 0,
                    "ephemeral_5m_input_tokens": 5191
                },
                "cache_creation_input_tokens": 5191,
                "cache_read_input_tokens": 97634
            }),
            "claude:messages",
        );

        assert_eq!(usage.input_tokens, 1);
        assert_eq!(usage.output_tokens, 8);
        assert_eq!(usage.cache_creation_tokens, 5191);
        assert_eq!(usage.cache_creation_ephemeral_5m_tokens, 5191);
        assert_eq!(usage.cache_creation_ephemeral_1h_tokens, 0);
        assert_eq!(usage.cache_read_tokens, 97634);
    }

    #[test]
    fn maps_gemini_usage_from_response() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "usageMetadata": {
                    "promptTokenCount": 14,
                    "candidatesTokenCount": 6,
                    "cachedContentTokenCount": 2
                }
            }),
            "gemini:generate_content",
        );

        assert_eq!(usage.input_tokens, 14);
        assert_eq!(usage.output_tokens, 6);
        assert_eq!(usage.cache_read_tokens, 2);
    }

    #[test]
    fn round16_gemini_reported_usage_accepts_protocol_case_aliases() {
        use serde_json::json;
        for outer in ["usageMetadata", "usage_metadata"] {
            for native in [
                json!({"promptTokenCount":7,"candidatesTokenCount":3,"thoughtsTokenCount":2,"cachedContentTokenCount":4,"totalTokenCount":12}),
                json!({"prompt_token_count":7,"candidates_token_count":3,"thoughts_token_count":2,"cached_content_token_count":4,"total_token_count":12}),
            ] {
                let mut response = json!({});
                response[outer] = native;
                for wrapped in [
                    response.clone(),
                    json!({"response":response}),
                    json!({"chunks":[response]}),
                    json!({"candidates":[response]}),
                ] {
                    let usage = map_usage_from_response(&wrapped, "gemini:generate_content");
                    assert_eq!(
                        (
                            usage.input_tokens,
                            usage.output_tokens,
                            usage.reasoning_tokens,
                            usage.cache_read_tokens
                        ),
                        (7, 5, 2, 4),
                        "{wrapped}"
                    );
                    assert_eq!(
                        usage.dimensions.get("total_tokens"),
                        Some(&json!(12)),
                        "{wrapped}"
                    );
                }
            }
        }
    }

    #[test]
    fn round16_gemini_reported_usage_camel_fields_win_even_when_zero_or_null() {
        use serde_json::json;
        let snake = json!({"prompt_token_count":99,"candidates_token_count":99,"thoughts_token_count":99,"cached_content_token_count":99,"total_token_count":999});
        let camel = json!({"promptTokenCount":7,"prompt_token_count":99,
            "candidatesTokenCount":3,"candidates_token_count":99,"thoughtsTokenCount":2,"thoughts_token_count":99,
            "cachedContentTokenCount":4,"cached_content_token_count":99,"totalTokenCount":12,"total_token_count":999});
        let usage = map_usage_from_response(
            &json!({"usageMetadata":camel,"usage_metadata":snake}),
            "gemini:generate_content",
        );
        assert_eq!(
            (
                usage.input_tokens,
                usage.output_tokens,
                usage.reasoning_tokens,
                usage.cache_read_tokens
            ),
            (7, 5, 2, 4)
        );
        assert_eq!(usage.dimensions.get("total_tokens"), Some(&json!(12)));
        for authoritative in [
            json!(null),
            json!({}),
            json!({"promptTokenCount":0,"candidatesTokenCount":0,"thoughtsTokenCount":0,"cachedContentTokenCount":0,
            "prompt_token_count":99,"candidates_token_count":99,"thoughts_token_count":99,"cached_content_token_count":99}),
        ] {
            let usage = map_usage_from_response(
                &json!({"usageMetadata":authoritative,"usage_metadata":snake}),
                "gemini:generate_content",
            );
            assert!(
                !usage.has_token_signal(),
                "an explicit camel value must not fall through: {authoritative}"
            );
        }
    }

    #[test]
    fn round16_gemini_reported_usage_does_not_scan_business_json() {
        use serde_json::json;
        let evidence = json!({"usage_metadata":{"prompt_token_count":99,"candidates_token_count":99,"total_token_count":198}});
        for response in [
            json!({"metadata":evidence}),
            json!({"schema":evidence}),
            json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"lookup","args":evidence}}]}}]}),
        ] {
            assert!(
                !map_usage_from_response(&response, "gemini:generate_content").has_token_signal(),
                "{response}"
            );
        }
    }

    #[test]
    fn round16_gemini_snake_usage_keeps_custom_mapping_authoritative() {
        use serde_json::json;
        use std::collections::BTreeMap;
        let native =
            json!({"candidates_token_count":3,"thoughts_token_count":2,"total_token_count":5});
        for (raw, source) in [
            (native.clone(), "candidates_token_count"),
            (
                json!({"usage_metadata":native}),
                "usage_metadata.candidates_token_count",
            ),
            (
                json!({"usageMetadata":native}),
                "usageMetadata.candidates_token_count",
            ),
        ] {
            let regular = map_usage(&raw, "gemini:generate_content");
            assert_eq!((regular.output_tokens, regular.reasoning_tokens), (5, 2));
            assert_eq!(regular.dimensions["total_tokens"], 5);
            for (target, expected) in [("output_tokens", 3), ("native_candidates", 0)] {
                let mapping = BTreeMap::from([(source.to_owned(), target.to_owned())]);
                let custom =
                    super::UsageMapper::map(&raw, "gemini:generate_content", Some(&mapping));
                assert_eq!(
                    (custom.output_tokens, custom.reasoning_tokens),
                    (expected, 2),
                    "{raw}; {target}"
                );
            }
        }
        let thought_only = map_usage(
            &json!({"usage_metadata":{"thoughts_token_count":2}}),
            "gemini:generate_content",
        );
        assert_eq!(
            (thought_only.output_tokens, thought_only.reasoning_tokens),
            (2, 2)
        );
    }

    #[test]
    fn gemini_native_thoughts_are_inclusive_output_in_json_and_sse() {
        use aether_ai_formats::formats::shared::sse_framing::SseEventFramer;
        use aether_ai_formats::formats::shared::stream_core::StreamingStandardTerminalObserver;
        use serde_json::json;
        let response = json!({
            "candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"answer"}]},"finishReason":"STOP"}],
            "usageMetadata":{"promptTokenCount":7,"candidatesTokenCount":3,"thoughtsTokenCount":2,
                             "cachedContentTokenCount":4,"totalTokenCount":12}
        });
        let usage = map_usage_from_response(&response, "gemini:generate_content");
        assert_eq!(
            (
                usage.input_tokens,
                usage.output_tokens,
                usage.reasoning_tokens
            ),
            (7, 5, 2)
        );
        assert_eq!(usage.cache_read_tokens, 4);
        assert_eq!(usage.dimensions["total_tokens"], 12);

        let context = json!({"provider_api_format":"gemini:generate_content","client_api_format":"gemini:generate_content"});
        let mut observer = StreamingStandardTerminalObserver::default();
        let mut framer = SseEventFramer::new(64 * 1024);
        let wire = format!("data: {response}\n\n");
        for chunk in wire.as_bytes().chunks(7) {
            framer
                .push_chunk(chunk, |event| {
                    observer.push_sse_event(&context, event.event.as_deref(), &event.data)
                })
                .unwrap();
        }
        framer
            .finish(|event| observer.push_sse_event(&context, event.event.as_deref(), &event.data))
            .unwrap();
        let streamed = observer
            .finish(&context)
            .unwrap()
            .unwrap()
            .standardized_usage
            .unwrap();
        assert_eq!(
            (
                streamed.input_tokens,
                streamed.output_tokens,
                streamed.reasoning_tokens
            ),
            (7, 5, 2)
        );

        for wrapped in [
            response.clone(),
            json!({"response":response}),
            json!({"chunks":[response]}),
        ] {
            let mapped = map_usage_from_response(&wrapped, "gemini:generate_content");
            assert_eq!(
                (
                    mapped.input_tokens,
                    mapped.output_tokens,
                    mapped.reasoning_tokens
                ),
                (7, 5, 2)
            );
        }
    }

    #[test]
    fn gemini_direct_and_nested_aliases_do_not_add_thoughts_twice() {
        use serde_json::json;
        let raw = json!({"promptTokenCount":7,"candidatesTokenCount":3,"thoughtsTokenCount":2,"totalTokenCount":12});
        for value in [
            raw.clone(),
            json!({"usageMetadata":raw}),
            json!({"candidatesTokenCount":3,"thoughtsTokenCount":2,"usageMetadata":raw}),
        ] {
            let usage = map_usage(&value, "gemini:generate_content");
            assert_eq!((usage.output_tokens, usage.reasoning_tokens), (5, 2));
            assert_eq!(usage.dimensions["total_tokens"], 12);
        }
    }

    #[test]
    fn gemini_thought_only_zero_missing_and_overflow_counts() {
        use serde_json::json;
        for (raw, expected) in [
            (json!({"candidatesTokenCount":3}), 3),
            (json!({"candidatesTokenCount":3,"thoughtsTokenCount":0}), 3),
            (json!({"candidatesTokenCount":0,"thoughtsTokenCount":2}), 2),
            (json!({"thoughtsTokenCount":2}), 2),
            (json!({"usageMetadata":{"thoughtsTokenCount":2}}), 2),
            (
                json!({"candidatesTokenCount":i64::MAX,"thoughtsTokenCount":2}),
                i64::MAX,
            ),
        ] {
            assert_eq!(
                map_usage(&raw, "gemini:generate_content").output_tokens,
                expected
            );
        }
    }

    #[test]
    fn gemini_explicit_output_mapping_is_authoritative_and_reasoning_override_is_separate() {
        use serde_json::json;
        use std::collections::BTreeMap;
        let raw = json!({"candidatesTokenCount":3,"thoughtsTokenCount":2,"provider_total":9,"reasoning_override":99});
        for (source, expected_output) in [("provider_total", 9), ("candidatesTokenCount", 3)] {
            let mapping = BTreeMap::from([(source.to_owned(), "output_tokens".to_owned())]);
            let usage = super::UsageMapper::map(&raw, "gemini:generate_content", Some(&mapping));
            assert_eq!(usage.output_tokens, expected_output);
            assert_eq!(usage.reasoning_tokens, 2);
        }
        let remap = BTreeMap::from([(
            "candidatesTokenCount".to_owned(),
            "native_candidates".to_owned(),
        )]);
        let usage = super::UsageMapper::map(&raw, "gemini:generate_content", Some(&remap));
        assert_eq!(usage.output_tokens, 0);
        assert_eq!(usage.dimensions["native_candidates"], 3);

        let reasoning = BTreeMap::from([
            (
                "thoughtsTokenCount".to_owned(),
                "native_thoughts".to_owned(),
            ),
            (
                "reasoning_override".to_owned(),
                "reasoning_tokens".to_owned(),
            ),
        ]);
        let usage = super::UsageMapper::map(&raw, "gemini:generate_content", Some(&reasoning));
        assert_eq!((usage.output_tokens, usage.reasoning_tokens), (5, 99));
    }

    #[test]
    fn gemini_nested_native_usage_cannot_overwrite_custom_output_by_source_sort_order() {
        use serde_json::json;
        use std::collections::BTreeMap;
        let native = json!({"promptTokenCount":7,"candidatesTokenCount":3,"thoughtsTokenCount":2});
        for nested in [false, true] {
            for custom_source in ["a_total", "provider_total", "z_total"] {
                let mut raw = if nested {
                    json!({"usageMetadata":native})
                } else {
                    native.clone()
                };
                raw[custom_source] = json!(9);
                let mapping =
                    BTreeMap::from([(custom_source.to_owned(), "output_tokens".to_owned())]);
                let usage =
                    super::UsageMapper::map(&raw, "gemini:generate_content", Some(&mapping));
                assert_eq!(
                    (usage.output_tokens, usage.reasoning_tokens),
                    (9, 2),
                    "{custom_source}; nested={nested}"
                );
            }
        }
        let mapping = BTreeMap::from([(
            "usageMetadata.candidatesTokenCount".to_owned(),
            "native_candidates".to_owned(),
        )]);
        let usage = super::UsageMapper::map(
            &json!({"usageMetadata":native}),
            "gemini:generate_content",
            Some(&mapping),
        );
        assert_eq!(usage.output_tokens, 0);
        assert_eq!(usage.dimensions["native_candidates"], 3);
    }

    #[test]
    fn maps_gemini_usage_from_stream_chunks() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "chunks": [
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [{ "text": "hello" }]
                                }
                            }
                        ]
                    },
                    {
                        "usageMetadata": {
                            "promptTokenCount": 14,
                            "candidatesTokenCount": 6,
                            "cachedContentTokenCount": 2
                        }
                    }
                ]
            }),
            "gemini:generate_content",
        );

        assert_eq!(usage.input_tokens, 14);
        assert_eq!(usage.output_tokens, 6);
        assert_eq!(usage.cache_read_tokens, 2);
    }

    #[test]
    fn maps_openai_image_response_dimensions_without_usage() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "created": 1_700_000_000,
                "data": [
                    { "b64_json": "abc" },
                    { "url": "https://example.test/image.png" }
                ]
            }),
            "openai:image",
        );

        assert_eq!(usage.request_count, 2);
        assert_eq!(
            usage.dimensions.get("image_count"),
            Some(&serde_json::json!(2))
        );
    }

    #[test]
    fn maps_openai_image_response_dimensions_with_native_usage() {
        let usage = map_usage_from_response(
            &serde_json::json!({
                "usage": {
                    "input_tokens": 11,
                    "output_tokens": 22,
                    "total_tokens": 33
                },
                "data": [{ "b64_json": "abc" }]
            }),
            "openai:image",
        );

        assert_eq!(usage.input_tokens, 11);
        assert_eq!(usage.output_tokens, 22);
        assert_eq!(usage.request_count, 1);
        assert_eq!(
            usage.dimensions.get("image_count"),
            Some(&serde_json::json!(1))
        );
    }
}

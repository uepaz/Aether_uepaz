use serde_json::{Map, Value};

/// 由实际响应协议选择字段，避免兼容别名覆盖原生用量（包括明确的零值）。
#[derive(Clone, Copy)]
pub enum OpenAiUsageFormat {
    Chat,
    Responses,
}

/// Merge cumulative Chat usage snapshots by field, never by adding snapshots.
/// Empty/non-numeric counters do not erase known counts. Unknown extensions
/// belong to the latest valid snapshot, so arbitrary keys cannot accumulate
/// across the stream. Only the known counter positions are normalized.
pub(crate) fn merge_chat_stream_usage(current: &mut Option<Value>, update: Option<&Value>) -> bool {
    let Some(update) = update.and_then(Value::as_object) else {
        return false;
    };
    const COUNTERS: &[(&str, &str)] = &[
        ("prompt_tokens", "input_tokens"),
        ("completion_tokens", "output_tokens"),
        ("total_tokens", "total_tokens"),
        ("cache_read_input_tokens", "cache_read_input_tokens"),
        ("cache_creation_input_tokens", "cache_creation_input_tokens"),
        ("reasoning_tokens", "reasoning_tokens"),
    ];
    const DETAILS: &[(&str, &str, &[&str])] = &[
        (
            "prompt_tokens_details",
            "input_tokens_details",
            &[
                "cached_tokens",
                "cache_write_tokens",
                "cached_creation_tokens",
                "cache_creation_tokens",
                "audio_tokens",
            ],
        ),
        (
            "completion_tokens_details",
            "output_tokens_details",
            &[
                "reasoning_tokens",
                "audio_tokens",
                "accepted_prediction_tokens",
                "rejected_prediction_tokens",
            ],
        ),
    ];
    let previous = current.as_ref().and_then(Value::as_object);
    let mut merged = update.clone();
    let mut has_counts = false;
    let mut input_output_updated = false;
    let mut explicit_total = false;
    for &(primary, alias) in COUNTERS {
        let fresh = update
            .get(primary)
            .or_else(|| update.get(alias))
            .and_then(Value::as_u64);
        has_counts |= fresh.is_some();
        if matches!(primary, "prompt_tokens" | "completion_tokens") {
            input_output_updated |= fresh.is_some();
        }
        if primary == "total_tokens" {
            explicit_total = fresh.is_some();
        }
        let count = fresh.or_else(|| previous?.get(primary)?.as_u64());
        merged.remove(primary);
        merged.remove(alias);
        if let Some(count) = count {
            merged.insert(primary.to_owned(), Value::from(count));
        }
    }
    for &(primary, alias, counters) in DETAILS {
        let mut details = update
            .get(primary)
            .and_then(Value::as_object)
            .or_else(|| update.get(alias).and_then(Value::as_object))
            .cloned()
            .unwrap_or_default();
        for &counter in counters {
            let fresh = update
                .get(primary)
                .and_then(|value| value.get(counter))
                .or_else(|| update.get(alias).and_then(|value| value.get(counter)))
                .and_then(Value::as_u64);
            has_counts |= fresh.is_some();
            let count = fresh.or_else(|| previous?.get(primary)?.get(counter)?.as_u64());
            details.remove(counter);
            if let Some(count) = count {
                details.insert(counter.to_owned(), Value::from(count));
            }
        }
        merged.remove(primary);
        merged.remove(alias);
        if !details.is_empty() {
            merged.insert(primary.to_owned(), Value::Object(details));
        }
    }
    if !has_counts {
        return false;
    }
    if input_output_updated && !explicit_total {
        // A previous partial total is no longer authoritative after either
        // aggregate counter changes. Reasoning is already included in output.
        let input = merged
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let output = merged
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        merged.insert(
            "total_tokens".to_owned(),
            Value::from(input.saturating_add(output)),
        );
    }
    let merged = Value::Object(merged);
    if current.as_ref() == Some(&merged) {
        return false;
    }
    *current = Some(merged);
    true
}

#[cfg(test)]
mod stream_merge_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn round11_chat_usage_merge_keeps_zero_alias_priority_and_extension_snapshot() {
        let mut usage = None;
        assert!(merge_chat_stream_usage(
            &mut usage,
            Some(&json!({"prompt_tokens":2,"total_tokens":2,"vendor":{"trace":"first"}}))
        ));
        assert!(merge_chat_stream_usage(
            &mut usage,
            Some(
                &json!({"output_tokens":3,"output_tokens_details":{"reasoning_tokens":2},"vendor":{"trace":"last"}})
            )
        ));
        assert_eq!(
            usage.as_ref().unwrap(),
            &json!({"prompt_tokens":2,"completion_tokens":3,"total_tokens":5,"completion_tokens_details":{"reasoning_tokens":2},"vendor":{"trace":"last"}})
        );
        assert!(merge_chat_stream_usage(
            &mut usage,
            Some(
                &json!({"prompt_tokens":0,"input_tokens":99,"completion_tokens":0,"total_tokens":17})
            )
        ));
        let usage = usage.unwrap();
        assert_eq!(usage["prompt_tokens"], 0);
        assert_eq!(usage["completion_tokens"], 0);
        assert_eq!(usage["total_tokens"], 17);
        assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 2);
    }

    #[test]
    fn round11_chat_usage_merge_ignores_empty_and_invalid_snapshots() {
        let mut usage = Some(json!({"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}));
        let expected = usage.clone();
        for invalid in [
            Value::Null,
            json!({}),
            json!({"prompt_tokens":null}),
            json!({"completion_tokens":"3"}),
            json!({"prompt_tokens":-1}),
            json!({"vendor":{"prompt_tokens":7}}),
        ] {
            assert!(!merge_chat_stream_usage(&mut usage, Some(&invalid)));
            assert_eq!(usage, expected);
        }
    }
}

impl OpenAiUsageFormat {
    pub fn input_tokens(self, usage: &Map<String, Value>) -> Option<&Value> {
        self.field(usage, "prompt_tokens", "input_tokens")
    }

    pub fn output_tokens(self, usage: &Map<String, Value>) -> Option<&Value> {
        self.field(usage, "completion_tokens", "output_tokens")
    }

    pub fn cache_read_tokens(self, usage: &Map<String, Value>) -> Option<&Value> {
        self.input_detail(usage, "cached_tokens")
            .or_else(|| usage.get("cache_read_input_tokens"))
    }

    pub fn cache_write_tokens(self, usage: &Map<String, Value>) -> Option<&Value> {
        self.input_detail(usage, "cache_write_tokens")
            .or_else(|| self.input_detail(usage, "cached_creation_tokens"))
            .or_else(|| self.input_detail(usage, "cache_creation_tokens"))
            .or_else(|| usage.get("cache_creation_input_tokens"))
    }

    pub fn reasoning_tokens(self, usage: &Map<String, Value>) -> Option<&Value> {
        self.detail(
            usage,
            "completion_tokens_details",
            "output_tokens_details",
            "reasoning_tokens",
        )
        .or_else(|| usage.get("reasoning_tokens"))
    }

    fn field<'a>(
        self,
        usage: &'a Map<String, Value>,
        chat: &str,
        responses: &str,
    ) -> Option<&'a Value> {
        let (primary, alias) = self.keys(chat, responses);
        usage.get(primary).or_else(|| usage.get(alias))
    }

    fn input_detail<'a>(self, usage: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
        self.detail(usage, "prompt_tokens_details", "input_tokens_details", key)
    }

    fn detail<'a>(
        self,
        usage: &'a Map<String, Value>,
        chat: &str,
        responses: &str,
        key: &str,
    ) -> Option<&'a Value> {
        let (primary, alias) = self.keys(chat, responses);
        usage
            .get(primary)
            .and_then(|details| details.get(key))
            .or_else(|| usage.get(alias).and_then(|details| details.get(key)))
    }

    fn keys<'a>(self, chat: &'a str, responses: &'a str) -> (&'a str, &'a str) {
        match self {
            Self::Chat => (chat, responses),
            Self::Responses => (responses, chat),
        }
    }
}

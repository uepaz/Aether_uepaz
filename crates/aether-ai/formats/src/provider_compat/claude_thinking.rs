//! Claude adaptive thinking and thinking-off compatibility rules.
//!
//! Newer Claude generations (4.6+, 5.x, Fable, Mythos) use adaptive thinking
//! (`{"type": "adaptive"}` + `output_config.effort`) and reject manual budgets
//! (`{"type": "enabled", "budget_tokens": ...}`). Some 5.x lines also reject
//! `{"type": "disabled"}` or require `between_tools` / omitted `thinking`.

use serde_json::{json, Value};

/// Extra output token headroom granted when turning thinking off is refused and
/// thinking must stay enabled on short classifier/side queries.
pub const CLASSIFIER_ROOM: u64 = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaudeFamily {
    Opus,
    Sonnet,
    Haiku,
    Fable,
    Mythos,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaudeThinkingOffPolicy {
    /// Model is not a known Claude line: leave `thinking` untouched.
    OffUnknown,
    /// Accepts `thinking.type = "disabled"` at any effort.
    OffTaken,
    /// Accepts `thinking.type = "disabled"` at effort `high` or below.
    OffUpToHigh,
    /// Rejects `disabled` and requires `thinking.type = "between_tools"` at effort `high` or below.
    OffBetweenTools,
    /// Rejects `disabled` at every effort: omit `thinking` (defaults to adaptive at `low` effort).
    OffNever,
}

fn parse_claude_family(token: &str) -> Option<ClaudeFamily> {
    match token {
        "opus" => Some(ClaudeFamily::Opus),
        "sonnet" => Some(ClaudeFamily::Sonnet),
        "haiku" => Some(ClaudeFamily::Haiku),
        "fable" => Some(ClaudeFamily::Fable),
        "mythos" => Some(ClaudeFamily::Mythos),
        _ => None,
    }
}

fn parse_version_component(segment: &str) -> Option<u64> {
    if segment.is_empty() || segment.len() > 2 || !segment.chars().all(|ch| ch.is_ascii_digit()) {
        return None;
    }
    segment.parse().ok()
}

fn split_model_tokens(model: &str) -> Vec<String> {
    model
        .trim()
        .to_ascii_lowercase()
        .split(['-', '.', '_', '/', ':', '@', '[', ']'])
        .filter(|segment| !segment.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn claude_family_and_version(tokens: &[String]) -> Option<(ClaudeFamily, Option<(u64, u64)>)> {
    // Standard order: `[claude-]opus-4-7`, `fable-5-2`, `anthropic.claude-sonnet-5-5-v1:0`
    for (index, token) in tokens.iter().enumerate() {
        let Some(family) = parse_claude_family(token) else {
            continue;
        };
        let version = tokens
            .get(index + 1)
            .and_then(|segment| parse_version_component(segment))
            .map(|major| {
                let minor = tokens
                    .get(index + 2)
                    .and_then(|segment| parse_version_component(segment))
                    .unwrap_or(0);
                (major, minor)
            });
        if version.is_some() {
            return Some((family, version));
        }
    }

    // Legacy version-first order: `claude-3-7-sonnet`, `claude-4-6-opus`
    for (index, token) in tokens.iter().enumerate() {
        if token != "claude" {
            continue;
        }
        let Some(major) = tokens
            .get(index + 1)
            .and_then(|segment| parse_version_component(segment))
        else {
            continue;
        };
        let (minor, family_idx) = match tokens
            .get(index + 2)
            .and_then(|segment| parse_version_component(segment))
        {
            Some(minor) => (minor, index + 3),
            None => (0, index + 2),
        };
        if let Some(family) = tokens
            .get(family_idx)
            .and_then(|segment| parse_claude_family(segment))
        {
            return Some((family, Some((major, minor))));
        }
    }

    // Unversioned family token (e.g. `claude-mythos-preview`, `claude-fable`)
    tokens
        .iter()
        .find_map(|token| parse_claude_family(token))
        .map(|family| (family, None))
}

fn claude_unqualified_version(tokens: &[String]) -> Option<(u64, u64)> {
    for (index, token) in tokens.iter().enumerate() {
        if token != "claude" {
            continue;
        }
        let Some(major) = tokens
            .get(index + 1)
            .and_then(|segment| parse_version_component(segment))
        else {
            continue;
        };
        let minor = tokens
            .get(index + 2)
            .and_then(|segment| parse_version_component(segment))
            .unwrap_or(0);
        return Some((major, minor));
    }
    None
}

/// Returns true for Claude models from 4.6 onward (including 5.x, Fable, and
/// Mythos), which use adaptive thinking (`thinking.type = "adaptive"`) instead
/// of manual `budget_tokens`.
pub fn claude_model_uses_adaptive_effort(model: &str) -> bool {
    let tokens = split_model_tokens(model);
    if let Some((family, version)) = claude_family_and_version(&tokens) {
        if matches!(family, ClaudeFamily::Fable | ClaudeFamily::Mythos) {
            return true;
        }
        if let Some((major, minor)) = version {
            return major > 4 || (major == 4 && minor >= 6);
        }
    }
    claude_unqualified_version(&tokens)
        .is_some_and(|(major, minor)| major > 4 || (major == 4 && minor >= 6))
}

/// Returns how a Claude model handles requests that turn thinking off
/// (`thinking.type = "disabled"` or `"between_tools"`).
pub fn claude_thinking_off_policy(model: &str) -> ClaudeThinkingOffPolicy {
    let tokens = split_model_tokens(model);
    let Some((family, version)) = claude_family_and_version(&tokens) else {
        return ClaudeThinkingOffPolicy::OffUnknown;
    };
    match (family, version) {
        (ClaudeFamily::Fable | ClaudeFamily::Mythos, None | Some((5, _))) => {
            ClaudeThinkingOffPolicy::OffNever
        }
        (_, Some((major, _))) if major < 5 => ClaudeThinkingOffPolicy::OffTaken,
        (ClaudeFamily::Opus, Some((5, 0))) => ClaudeThinkingOffPolicy::OffUpToHigh,
        (ClaudeFamily::Sonnet | ClaudeFamily::Haiku, Some((5, 0))) => {
            ClaudeThinkingOffPolicy::OffTaken
        }
        (ClaudeFamily::Sonnet, Some((5, 5))) => ClaudeThinkingOffPolicy::OffBetweenTools,
        (ClaudeFamily::Opus, Some((5, 5))) => ClaudeThinkingOffPolicy::OffNever,
        (ClaudeFamily::Haiku, Some((5, 5))) => ClaudeThinkingOffPolicy::OffUpToHigh,
        _ => ClaudeThinkingOffPolicy::OffUnknown,
    }
}

/// Maps a manual Anthropic `thinking.budget_tokens` value to the nearest
/// adaptive `output_config.effort` level (`xhigh` collapses to `max` because
/// budgets cannot distinguish them and Claude 4.6 does not accept `xhigh`).
pub fn claude_effort_of_budget(budget_tokens: u64) -> Option<&'static str> {
    match budget_tokens {
        0 => None,
        1..=4096 => Some("low"),
        4097..=12000 => Some("medium"),
        12001..=24000 => Some("high"),
        _ => Some("max"),
    }
}

fn current_output_config_effort(root: &serde_json::Map<String, Value>) -> Option<&str> {
    root.get("output_config")
        .and_then(|config| config.get("effort"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|effort| !effort.is_empty())
}

fn set_output_config_effort(root: &mut serde_json::Map<String, Value>, effort: &str) {
    let output_config = root
        .entry("output_config".to_string())
        .or_insert_with(|| json!({}));
    if !output_config.is_object() {
        *output_config = json!({});
    }
    if let Some(config) = output_config.as_object_mut() {
        config.insert("effort".to_string(), Value::String(effort.to_string()));
    }
}

/// Rewrites `thinking.type = "enabled"` (or `"adaptive"` with stray
/// `budget_tokens`) to `{"type": "adaptive"}`, preserving any caller-supplied
/// `display` field and mapping `budget_tokens` into `output_config.effort` when
/// no effort is already set.
pub fn rewrite_claude_thinking_to_adaptive(body: &mut Value) -> bool {
    let Some(root) = body.as_object_mut() else {
        return false;
    };
    let Some(thinking) = root.get("thinking").and_then(Value::as_object) else {
        return false;
    };
    let thinking_type = thinking.get("type").and_then(Value::as_str);
    let has_budget_tokens = thinking.contains_key("budget_tokens");
    if thinking_type != Some("enabled") && !(thinking_type == Some("adaptive") && has_budget_tokens)
    {
        return false;
    }

    let budget_tokens = thinking
        .get("budget_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    if let Some(thinking_mut) = root.get_mut("thinking").and_then(Value::as_object_mut) {
        thinking_mut.insert("type".to_string(), Value::String("adaptive".to_string()));
        thinking_mut.remove("budget_tokens");
    }

    if current_output_config_effort(root).is_none() {
        if let Some(effort) = claude_effort_of_budget(budget_tokens) {
            set_output_config_effort(root, effort);
        }
    }

    true
}

/// Adapts a Claude Messages request that turns thinking off (`disabled` or
/// `between_tools`) to the exact form accepted by the target Claude model.
pub fn apply_claude_thinking_off_compat(body: &mut Value, model_hint: Option<&str>) -> bool {
    let Some(root) = body.as_object_mut() else {
        return false;
    };
    let thinking_type = root
        .get("thinking")
        .and_then(|thinking| thinking.get("type"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let Some(thinking_type) = thinking_type.as_deref() else {
        return false;
    };
    if !matches!(thinking_type, "disabled" | "between_tools") {
        return false;
    }

    let model = root
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or_else(|| model_hint.map(str::trim).filter(|value| !value.is_empty()))
        .unwrap_or_default();
    let policy = claude_thinking_off_policy(model);
    let effort = current_output_config_effort(root).map(ToOwned::to_owned);
    let above_high = matches!(effort.as_deref(), Some("xhigh" | "max"));

    let (next_thinking, next_effort) = match policy {
        ClaudeThinkingOffPolicy::OffTaken => {
            if thinking_type == "disabled" {
                return false;
            }
            (Some(json!({"type": "disabled"})), None)
        }
        ClaudeThinkingOffPolicy::OffUpToHigh => {
            if thinking_type == "disabled" && !above_high {
                return false;
            }
            (
                Some(json!({"type": "disabled"})),
                above_high.then_some("high"),
            )
        }
        ClaudeThinkingOffPolicy::OffBetweenTools => {
            let thinking_len = root
                .get("thinking")
                .and_then(Value::as_object)
                .map_or(0, serde_json::Map::len);
            if thinking_type == "between_tools" && thinking_len == 1 && !above_high {
                return false;
            }
            (
                Some(json!({"type": "between_tools"})),
                above_high.then_some("high"),
            )
        }
        ClaudeThinkingOffPolicy::OffNever => (None, effort.is_none().then_some("low")),
        ClaudeThinkingOffPolicy::OffUnknown => return false,
    };

    if let Some(thinking) = next_thinking {
        root.insert("thinking".to_string(), thinking);
    } else {
        root.remove("thinking");
        if let Some(max_tokens) = root.get("max_tokens").and_then(Value::as_u64) {
            if max_tokens > 0 && max_tokens < CLASSIFIER_ROOM {
                root.insert(
                    "max_tokens".to_string(),
                    Value::from(max_tokens + CLASSIFIER_ROOM),
                );
            }
        }
    }
    if let Some(effort_to) = next_effort {
        set_output_config_effort(root, effort_to);
    }
    true
}

/// Normalizes a Claude Messages request body for models that require adaptive
/// thinking or specific thinking-off shapes.
pub fn apply_claude_adaptive_thinking_compat(body: &mut Value, model_hint: Option<&str>) -> bool {
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or_else(|| model_hint.map(str::trim).filter(|value| !value.is_empty()))
        .unwrap_or_default()
        .to_string();
    let mut changed = false;
    if claude_model_uses_adaptive_effort(&model) {
        changed |= rewrite_claude_thinking_to_adaptive(body);
    }
    changed |= apply_claude_thinking_off_compat(body, Some(&model));
    changed
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        apply_claude_adaptive_thinking_compat, claude_effort_of_budget,
        claude_model_uses_adaptive_effort, claude_thinking_off_policy,
        rewrite_claude_thinking_to_adaptive, ClaudeThinkingOffPolicy, CLASSIFIER_ROOM,
    };

    #[test]
    fn adaptive_model_detection_matches_fable_mythos_and_4_6_plus() {
        for model in [
            "claude-fable-5-2",
            "claude-fable-5.2",
            "claude-fable-5-1[1m]",
            "global.anthropic.claude-fable-5-2",
            "anthropic.claude-fable-5-1",
            "claude-mythos-preview",
            "claude-mythos-5",
            "claude-mythos-5-1",
            "claude-opus-4-6",
            "claude-opus-4-7",
            "claude-opus-4-8",
            "claude-sonnet-4-6",
            "claude-opus-5",
            "claude-opus-5-5[1m]",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "us.anthropic.claude-opus-4-7-v1:0",
            "opus-5.5",
            "claude-4-6-opus",
            "claude-5",
        ] {
            assert!(
                claude_model_uses_adaptive_effort(model),
                "expected adaptive effort for {model}"
            );
        }

        for model in [
            "claude-sonnet-4-5",
            "claude-opus-4-5-20251101",
            "claude-haiku-4-5-20251001",
            "claude-opus-4-1",
            "claude-opus-4-20250514",
            "claude-3-7-sonnet-20250219",
            "gpt-5.6",
            "gemini-2.5-pro",
        ] {
            assert!(
                !claude_model_uses_adaptive_effort(model),
                "did not expect adaptive effort for {model}"
            );
        }
    }

    #[test]
    fn thinking_off_policy_matches_claude_lines() {
        assert_eq!(
            claude_thinking_off_policy("claude-fable-5-2"),
            ClaudeThinkingOffPolicy::OffNever
        );
        assert_eq!(
            claude_thinking_off_policy("claude-fable-5-1"),
            ClaudeThinkingOffPolicy::OffNever
        );
        assert_eq!(
            claude_thinking_off_policy("claude-mythos-5"),
            ClaudeThinkingOffPolicy::OffNever
        );
        assert_eq!(
            claude_thinking_off_policy("claude-opus-5-5"),
            ClaudeThinkingOffPolicy::OffNever
        );
        assert_eq!(
            claude_thinking_off_policy("claude-sonnet-5-5"),
            ClaudeThinkingOffPolicy::OffBetweenTools
        );
        assert_eq!(
            claude_thinking_off_policy("claude-opus-5"),
            ClaudeThinkingOffPolicy::OffUpToHigh
        );
        assert_eq!(
            claude_thinking_off_policy("claude-haiku-5-5"),
            ClaudeThinkingOffPolicy::OffUpToHigh
        );
        assert_eq!(
            claude_thinking_off_policy("claude-sonnet-5"),
            ClaudeThinkingOffPolicy::OffTaken
        );
        assert_eq!(
            claude_thinking_off_policy("claude-opus-4-7"),
            ClaudeThinkingOffPolicy::OffTaken
        );
        assert_eq!(
            claude_thinking_off_policy("gpt-5.6"),
            ClaudeThinkingOffPolicy::OffUnknown
        );
    }

    #[test]
    fn enabled_budget_rewrites_to_adaptive_and_maps_effort() {
        assert_eq!(claude_effort_of_budget(0), None);
        assert_eq!(claude_effort_of_budget(4000), Some("low"));
        assert_eq!(claude_effort_of_budget(10000), Some("medium"));
        assert_eq!(claude_effort_of_budget(16000), Some("high"));
        assert_eq!(claude_effort_of_budget(31999), Some("max"));

        let mut fable = json!({
            "model": "claude-fable-5-2",
            "max_tokens": 32000,
            "thinking": {"type": "enabled", "budget_tokens": 10000},
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(apply_claude_adaptive_thinking_compat(&mut fable, None));
        assert_eq!(fable["thinking"], json!({"type": "adaptive"}));
        assert_eq!(fable["output_config"]["effort"], "medium");
        assert!(!apply_claude_adaptive_thinking_compat(&mut fable, None));

        // Caller's explicit effort and display are preserved.
        let mut with_effort = json!({
            "model": "claude-fable-5-2",
            "thinking": {"type": "enabled", "budget_tokens": 31999, "display": "omitted"},
            "output_config": {"effort": "high", "format": {"type": "json_schema"}}
        });
        assert!(rewrite_claude_thinking_to_adaptive(&mut with_effort));
        assert_eq!(
            with_effort["thinking"],
            json!({"type": "adaptive", "display": "omitted"})
        );
        assert_eq!(with_effort["output_config"]["effort"], "high");
        assert!(with_effort["output_config"].get("format").is_some());

        // Older Claude models keep their explicit budget untouched.
        let mut sonnet_4_5 = json!({
            "model": "claude-sonnet-4-5",
            "thinking": {"type": "enabled", "budget_tokens": 10000}
        });
        assert!(!apply_claude_adaptive_thinking_compat(
            &mut sonnet_4_5,
            None
        ));
        assert_eq!(
            sonnet_4_5["thinking"],
            json!({"type": "enabled", "budget_tokens": 10000})
        );
    }

    #[test]
    fn disabled_thinking_follows_model_off_policy() {
        // Fable 5.2 omits thinking, defaults effort to low, and adds classifier headroom.
        let mut fable_short = json!({
            "model": "claude-fable-5-2",
            "max_tokens": 64,
            "thinking": {"type": "disabled"}
        });
        assert!(apply_claude_adaptive_thinking_compat(
            &mut fable_short,
            None
        ));
        assert!(fable_short.get("thinking").is_none());
        assert_eq!(fable_short["output_config"]["effort"], "low");
        assert_eq!(fable_short["max_tokens"], 64 + CLASSIFIER_ROOM);

        // Sonnet 5.5 converts disabled -> between_tools and clamps max -> high.
        let mut sonnet_5_5 = json!({
            "model": "claude-sonnet-5-5",
            "max_tokens": 4096,
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "max"}
        });
        assert!(apply_claude_adaptive_thinking_compat(&mut sonnet_5_5, None));
        assert_eq!(sonnet_5_5["thinking"], json!({"type": "between_tools"}));
        assert_eq!(sonnet_5_5["output_config"]["effort"], "high");

        // Opus 5.0 keeps disabled but clamps xhigh -> high.
        let mut opus_5 = json!({
            "model": "claude-opus-5",
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "xhigh"}
        });
        assert!(apply_claude_adaptive_thinking_compat(&mut opus_5, None));
        assert_eq!(opus_5["thinking"], json!({"type": "disabled"}));
        assert_eq!(opus_5["output_config"]["effort"], "high");
    }
}

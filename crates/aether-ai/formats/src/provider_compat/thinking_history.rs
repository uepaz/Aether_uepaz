//! Exact historical-thinking repairs, selected only after explicit upstream refusal.
use std::collections::BTreeSet;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub const MAX_REJECTED_THINKING_KEYS: usize = 128;

fn thinking_key(block: &Value) -> Option<String> {
    let kind = block.get("type")?.as_str()?;
    let material = match kind {
        "thinking" => block.get("signature")?.as_str()?,
        "redacted_thinking" => block.get("data")?.as_str()?,
        _ => return None,
    };
    if material.is_empty() {
        return None;
    }
    let mut digest = Sha256::new();
    digest.update(kind.as_bytes());
    digest.update([0]);
    digest.update(material.as_bytes());
    Some(format!("{:x}", digest.finalize()))
}

/// Fingerprint only the explicitly rejected block. Later dependent thinking may
/// be removed from this attempt, but that is not evidence its signature is invalid.
/// Neither the signature nor private reasoning text is retained in the cache.
pub fn rejected_thinking_keys(body: &Value, message_index: u32, block_index: u32) -> Vec<String> {
    let block = body
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|messages| messages.get(message_index as usize))
        .filter(|message| message.get("role").and_then(Value::as_str) == Some("assistant"))
        .and_then(|message| message.get("content"))
        .and_then(Value::as_array)
        .and_then(|blocks| blocks.get(block_index as usize));
    block.and_then(thinking_key).into_iter().collect()
}

/// Locate a previously rejected value in the current history. Stored positions
/// are never replayed: inserting a new user/assistant turn cannot change which
/// signature the learned policy applies to.
pub fn first_rejected_thinking(body: &Value, rejected: &BTreeSet<String>) -> Option<(u32, u32)> {
    for (mi, message) in body
        .get("messages")?
        .as_array()?
        .iter()
        .enumerate()
        .take(65_536)
    {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(blocks) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for (bi, block) in blocks.iter().enumerate().take(65_536) {
            if thinking_key(block).is_some_and(|key| rejected.contains(&key)) {
                return Some((mi as u32, bi as u32));
            }
        }
    }
    None
}

fn is_thinking(block: &Value) -> bool {
    matches!(
        block.get("type").and_then(Value::as_str),
        Some("thinking" | "redacted_thinking")
    )
}

/// Remove the explicitly rejected block and later dependent thinking, never tool
/// calls, tool results, text, or earlier thinking. A bad or ambiguous path does
/// not authorize a broader deletion.
pub(super) fn remove_rejected_thinking_from(
    body: &Value,
    message_index: u32,
    block_index: u32,
) -> Option<Value> {
    let messages = body.get("messages")?.as_array()?;
    let message = messages.get(message_index as usize)?;
    if message.get("role").and_then(Value::as_str) != Some("assistant")
        || !is_thinking(
            message
                .get("content")?
                .as_array()?
                .get(block_index as usize)?,
        )
    {
        return None;
    }
    let mut output = body.clone();
    let messages = output.get_mut("messages")?.as_array_mut()?;
    let mut position = 0usize;
    messages.retain_mut(|message| {
        let current = position;
        position += 1;
        if current < message_index as usize
            || message.get("role").and_then(Value::as_str) != Some("assistant")
        {
            return true;
        }
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            return true;
        };
        let before = blocks.len();
        let mut index = 0usize;
        blocks.retain(|block| {
            let keep = (current == message_index as usize && index < block_index as usize)
                || !is_thinking(block);
            index += 1;
            keep
        });
        !blocks.is_empty() || blocks.len() == before
    });
    Some(output)
}

/// Fill only tool-related assistant turns. Reuse readable client-provided reasoning
/// where available; an otherwise empty placeholder does not invent reasoning or a
/// signature. Native opaque reasoning and signed/redacted blocks remain untouched.
pub(super) fn fill_tool_turn_thinking(protocol: &str, body: &Value) -> Option<Value> {
    if !matches!(protocol, "openai:chat" | "claude:messages") {
        return None;
    }
    let mut output = body.clone();
    let messages = output.get_mut("messages")?.as_array_mut()?;
    let mut changed = false;
    let mut after_tool = false;
    for message in messages {
        let Some(message) = message.as_object_mut() else {
            after_tool = false;
            continue;
        };
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if protocol == "openai:chat" {
            match role.as_str() {
                "tool" => after_tool = true,
                "user" => after_tool = false,
                "assistant" => {
                    let follows_tool = after_tool;
                    after_tool = false;
                    let calls = message
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .is_some_and(|calls| !calls.is_empty());
                    if (!calls && !follows_tool)
                        || message
                            .get("reasoning_content")
                            .is_some_and(|value| !value.is_null())
                    {
                        continue;
                    }
                    let text = match message.get("reasoning") {
                        Some(Value::String(text)) if !text.is_empty() => text.clone(),
                        Some(Value::String(_) | Value::Null) | None => " ".to_string(),
                        Some(_) => continue,
                    };
                    message.insert("reasoning_content".into(), Value::String(text));
                    // A text alias must not become two wire fields for one value.
                    // Typed reasoning_details may carry opaque data and are retained.
                    message.remove("reasoning");
                    changed = true;
                }
                _ => after_tool = false,
            }
            continue;
        }
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            after_tool = false;
            continue;
        };
        if role != "assistant" {
            after_tool = role == "user"
                && !blocks.is_empty()
                && blocks.iter().all(|block| block["type"] == "tool_result");
            continue;
        }
        let follows_tool = after_tool;
        after_tool = false;
        if blocks.iter().any(is_thinking)
            || (!follows_tool && !blocks.iter().any(|block| block["type"] == "tool_use"))
        {
            continue;
        }
        blocks.insert(
            0,
            json!({"type":"thinking", "thinking":" ", "signature":""}),
        );
        changed = true;
    }
    changed.then_some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_back_preserves_opaque_history_and_only_fills_adjacent_tool_turns() {
        let opaque = json!({"messages":[{"role":"assistant","content":[
            {"type":"redacted_thinking","data":"opaque"},
            {"type":"tool_use","id":"c1","name":"lookup","input":{}}
        ]}]});
        assert_eq!(fill_tool_turn_thinking("claude:messages", &opaque), None);
        let body = json!({"messages":[
            {"role":"tool","tool_call_id":"c1","content":"result"},
            {"role":"assistant","content":"after result"},
            {"role":"assistant","content":"unrelated later assistant"}
        ]});
        let repaired = fill_tool_turn_thinking("openai:chat", &body).unwrap();
        assert_eq!(repaired["messages"][1]["reasoning_content"], " ");
        assert_eq!(repaired["messages"][2], body["messages"][2]);
    }

    #[test]
    fn rejected_thinking_learning_does_not_mark_dependent_blocks_as_rejected() {
        let body = json!({"messages":[{"role":"assistant","content":[
            {"type":"thinking","thinking":"first","signature":"explicitly-rejected-A"},
            {"type":"thinking","thinking":"later","signature":"unrejected-B"},
            {"type":"text","text":"keep"}
        ]}]});
        let repaired = remove_rejected_thinking_from(&body, 0, 0).unwrap();
        assert_eq!(
            repaired["messages"][0]["content"],
            json!([{"type":"text","text":"keep"}])
        );
        let keys = rejected_thinking_keys(&body, 0, 0).into_iter().collect();
        let other_history = json!({"messages":[{"role":"assistant","content":[
            {"type":"thinking","thinking":"later","signature":"unrejected-B"}
        ]}]});
        assert_eq!(first_rejected_thinking(&other_history, &keys), None);
        assert_eq!(first_rejected_thinking(&body, &keys), Some((0, 0)));
        assert!(rejected_thinking_keys(&body, 0, 2).is_empty());
        assert!(rejected_thinking_keys(&body, 9, 0).is_empty());
    }
}

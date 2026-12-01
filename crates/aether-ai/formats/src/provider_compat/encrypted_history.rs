//! Account-scoped recovery of provider-native encrypted Responses history.
//! Only digests are retained; rejected seals are learned after a successful retry.
use std::collections::{BTreeSet, HashMap};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::reasoning_carry::REASONING_CARRY_SCOPE_KEY;

pub const REJECTED_ENCRYPTED_KEYS: &str = "protocol_repair_rejected_encrypted_keys";
const TTL: Duration = Duration::from_secs(3600);
const MAX_ENTRIES: usize = 65_536;
pub const MAX_REQUEST_SEALS: usize = 256;

#[derive(Default)]
struct SealCache {
    owners: HashMap<String, (String, Instant)>,
    rejected: HashMap<(String, String), Instant>,
}
static CACHE: LazyLock<Mutex<SealCache>> = LazyLock::new(|| Mutex::new(SealCache::default()));

fn scope(context: &Value) -> Option<&str> {
    context
        .get(REASONING_CARRY_SCOPE_KEY)?
        .as_str()
        .filter(|value| value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

fn seal_key(item: &Value) -> Option<String> {
    // Compaction may be the only surviving history. Removing it needs a separate
    // context-recovery strategy, and a refusal here does not authorize that loss.
    if matches!(
        item.get("type").and_then(Value::as_str),
        Some("compaction" | "compaction_summary" | "context_compaction")
    ) {
        return None;
    }
    seal_digest(item.get("encrypted_content")?.as_str()?)
}

fn seal_digest(value: &str) -> Option<String> {
    if value.is_empty() || value.len() > 1024 * 1024 {
        return None;
    }
    if crate::formats::openai::responses::decode_gemini_tool_signature_carrier(value).is_some() {
        return None;
    }
    Some(format!("{:x}", Sha256::digest(value.as_bytes())))
}

fn agent_message_parts(item: &Value) -> Option<&[Value]> {
    if item.get("type").and_then(Value::as_str) != Some("agent_message") {
        return None;
    }
    let parts = item.get("content")?.as_array()?;
    if !parts.iter().all(Value::is_object) {
        return None;
    }
    let texts = || {
        parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("input_text"))
            .filter_map(|part| part.get("text").and_then(Value::as_str))
    };
    // MESSAGE is a notification of another agent's work; its separately sent
    // final result is still readable. NEW_TASK may be the only task description,
    // and neither an unlabeled nor contradictory item authorizes its removal.
    (texts().any(|text| text.starts_with("Message Type: MESSAGE\n"))
        && !texts().any(|text| text.starts_with("Message Type: NEW_TASK\n")))
    .then_some(parts.as_slice())
}

fn item_seal_keys(item: &Value) -> impl Iterator<Item = String> + '_ {
    seal_key(item).into_iter().chain(
        agent_message_parts(item)
            .into_iter()
            .flatten()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("encrypted_content"))
            .filter_map(|part| {
                part.get("encrypted_content")
                    .and_then(Value::as_str)
                    .and_then(seal_digest)
            }),
    )
}

fn replace_agent_message_seals(item: &mut Value, keys: &BTreeSet<String>) -> bool {
    if agent_message_parts(item).is_none() {
        return false;
    }
    // Fixed explanatory text avoids copying a client-controlled author or any
    // opaque bytes into the new instruction. No agent operation is performed.
    const NOTE: &str = "[This message from another agent was sealed by the server that answered that agent, and could not be opened by this server, so its sealed content was left out here. The agent's final result still reaches the agent that spawned it as text.]";
    let Some(parts) = item.get_mut("content").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    for part in parts {
        if part.get("type").and_then(Value::as_str) != Some("encrypted_content") {
            continue;
        }
        if part
            .get("encrypted_content")
            .and_then(Value::as_str)
            .and_then(seal_digest)
            .is_some_and(|key| keys.contains(&key))
        {
            *part = serde_json::json!({"type":"input_text","text":NOTE});
            changed = true;
        }
    }
    changed
}

fn native_context(context: &Value) -> bool {
    matches!(
        context.get("provider_api_format").and_then(Value::as_str),
        Some("openai:responses" | "openai:responses:compact")
    )
}

fn note_items<'a>(items: impl Iterator<Item = &'a Value>, context: &Value) {
    if !native_context(context) {
        return;
    }
    let Some(owner) = scope(context) else { return };
    let Ok(mut cache) = CACHE.lock() else { return };
    let now = Instant::now();
    if cache.owners.len() >= MAX_ENTRIES {
        cache
            .owners
            .retain(|_, (_, at)| now.saturating_duration_since(*at) < TTL);
    }
    for key in items.flat_map(item_seal_keys).take(MAX_REQUEST_SEALS) {
        if let Some((_, at)) = cache.owners.get_mut(&key) {
            // A known seal cannot acquire another issuer merely by being echoed.
            *at = now;
        } else {
            if cache.owners.len() >= MAX_ENTRIES {
                if let Some(oldest) = cache
                    .owners
                    .iter()
                    .min_by_key(|entry| entry.1 .1)
                    .map(|(key, _)| key.clone())
                {
                    cache.owners.remove(&oldest);
                }
            }
            cache.owners.insert(key, (owner.into(), now));
        }
    }
}

pub fn observe_response(body: &Value, context: &Value) {
    note_items(
        body.get("output")
            .and_then(Value::as_array)
            .into_iter()
            .flatten(),
        context,
    );
}

pub fn observe_event(event: &Value, context: &Value) {
    match event.get("type").and_then(Value::as_str) {
        Some("response.output_item.done") => note_items(event.get("item").into_iter(), context),
        Some("response.completed" | "response.incomplete") => {
            if let Some(response) = event.get("response") {
                observe_response(response, context);
            }
        }
        _ => {}
    }
}

fn without_keys(body: &Value, keys: &BTreeSet<String>) -> Option<Value> {
    if keys.is_empty() {
        return None;
    }
    let mut output = body.clone();
    let items = output.get_mut("input")?.as_array_mut()?;
    let mut changed = false;
    items.retain_mut(|item| {
        changed |= replace_agent_message_seals(item, keys);
        if !seal_key(item).is_some_and(|key| keys.contains(&key)) {
            return true;
        }
        let Some(object) = item.as_object_mut() else {
            return true;
        };
        changed = true;
        // A reasoning item's ID and summaries are not a replacement for its
        // rejected native state: store:false backends may try to look up the
        // now-bare ID. Remove that reasoning item, as magpie's withoutSeals does;
        // ordinary messages and calls keep every field other than the seal.
        if object.get("type").and_then(Value::as_str) == Some("reasoning") {
            return false;
        }
        object.remove("encrypted_content");
        true
    });
    changed.then_some(output)
}

pub fn remove_refused(body: &Value, context: Option<&Value>, foreign_only: bool) -> Option<Value> {
    let owner = scope(context?)?;
    let items = body.get("input")?.as_array()?;
    let keys: BTreeSet<_> = items
        .iter()
        .flat_map(item_seal_keys)
        .take(MAX_REQUEST_SEALS + 1)
        .collect();
    if keys.len() > MAX_REQUEST_SEALS {
        return None;
    }
    let keys = if foreign_only {
        let cache = CACHE.lock().ok()?;
        let now = Instant::now();
        keys.into_iter()
            .filter(|key| {
                !cache.owners.get(key).is_some_and(|(issuer, at)| {
                    issuer == owner && now.saturating_duration_since(*at) < TTL
                })
            })
            .collect()
    } else {
        keys
    };
    without_keys(body, &keys)
}

pub fn removed_keys(original: &Value, emitted: &Value) -> BTreeSet<String> {
    let kept: BTreeSet<_> = emitted
        .get("input")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(item_seal_keys)
        .collect();
    original
        .get("input")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .flat_map(item_seal_keys)
        .filter(|key| !kept.contains(key))
        .take(MAX_REQUEST_SEALS)
        .collect()
}

pub fn remember_success(context: &Value) {
    let Some(owner) = scope(context) else { return };
    let Some(keys) = context
        .get(REJECTED_ENCRYPTED_KEYS)
        .and_then(Value::as_array)
    else {
        return;
    };
    let Ok(mut cache) = CACHE.lock() else { return };
    let now = Instant::now();
    if cache.rejected.len() >= MAX_ENTRIES {
        cache
            .rejected
            .retain(|_, at| now.saturating_duration_since(*at) < TTL);
    }
    for key in keys
        .iter()
        .take(MAX_REQUEST_SEALS)
        .filter_map(Value::as_str)
        .filter(|key| key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()))
    {
        if cache.rejected.len() >= MAX_ENTRIES {
            if let Some(oldest) = cache
                .rejected
                .iter()
                .min_by_key(|entry| *entry.1)
                .map(|(key, _)| key.clone())
            {
                cache.rejected.remove(&oldest);
            }
        }
        cache.rejected.insert((owner.into(), key.into()), now);
    }
}

pub fn remove_known_rejected(body: &Value, context: &Value) -> Option<Value> {
    let owner = scope(context)?;
    let cache = CACHE.lock().ok()?;
    let now = Instant::now();
    let keys: BTreeSet<_> = body
        .get("input")?
        .as_array()?
        .iter()
        .flat_map(item_seal_keys)
        .filter(|key| {
            cache
                .rejected
                .get(&(owner.into(), key.clone()))
                .is_some_and(|at| now.saturating_duration_since(*at) < TTL)
        })
        .take(MAX_REQUEST_SEALS)
        .collect();
    without_keys(body, &keys)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn agent_message_repair_replaces_only_foreign_sealed_notification_parts() {
        let own = json!({"provider_api_format":"openai:responses","reasoning_carry_scope":"2".repeat(64)});
        let other = json!({"provider_api_format":"openai:responses","reasoning_carry_scope":"3".repeat(64)});
        let own_item = json!({"type":"agent_message","author":"worker","content":[{"type":"input_text","text":"Message Type: MESSAGE\nSender: worker\n"},{"type":"encrypted_content","encrypted_content":"agent-own-regression"}]});
        let other_item = json!({"type":"agent_message","content":[{"type":"input_text","text":"Message Type: MESSAGE\n"},{"type":"encrypted_content","encrypted_content":"agent-foreign-regression"}]});
        observe_response(&json!({"output":[own_item]}), &own);
        observe_event(
            &json!({"type":"response.output_item.done","item":other_item}),
            &other,
        );
        let mut mixed = own_item.clone();
        mixed["content"].as_array_mut().unwrap().push(json!({"type":"encrypted_content","encrypted_content":"agent-foreign-regression","provider_extension":"must not retain the refused sealed block"}));
        let new_task = json!({"type":"agent_message","content":[{"type":"input_text","text":"Message Type: NEW_TASK\n"},{"type":"encrypted_content","encrypted_content":"agent-foreign-regression"}]});
        let unlabeled = json!({"type":"agent_message","content":[{"type":"encrypted_content","encrypted_content":"agent-foreign-regression"}]});
        let ordinary = json!({"type":"function_call_output","call_id":"c","output":{"type":"agent_message","content":[{"type":"input_text","text":"Message Type: MESSAGE\n"},{"type":"encrypted_content","encrypted_content":"agent-foreign-regression"}]}});
        let body = json!({"input":[mixed,new_task,unlabeled,ordinary]});
        let repaired = remove_refused(&body, Some(&own), true).unwrap();
        assert_eq!(
            repaired["input"][0]["content"][0],
            body["input"][0]["content"][0]
        );
        assert_eq!(
            repaired["input"][0]["content"][1],
            body["input"][0]["content"][1]
        );
        assert_eq!(repaired["input"][0]["content"][2]["type"], "input_text");
        assert!(repaired["input"][0]["content"][2]["text"]
            .as_str()
            .unwrap()
            .contains("sealed content was left out"));
        for index in 1..4 {
            assert_eq!(repaired["input"][index], body["input"][index]);
        }
        let keys = removed_keys(&body, &repaired);
        assert_eq!(keys.len(), 1);
        assert!(remove_known_rejected(&body, &own).is_none());
        let mut verified = own.clone();
        verified[REJECTED_ENCRYPTED_KEYS] = json!(keys);
        remember_success(&verified);
        assert_eq!(remove_known_rejected(&body, &own).unwrap(), repaired);
        assert!(remove_known_rejected(&body, &other).is_none());
    }

    #[test]
    fn task_labels_and_lookalike_agent_payloads_never_authorize_replacement() {
        let context = json!({"reasoning_carry_scope":"4".repeat(64)});
        for content in [
            json!([{"type":"input_text","text":"prefix Message Type: MESSAGE\n"},{"type":"encrypted_content","encrypted_content":"protected-agent-regression"}]),
            json!([{"type":"input_text","text":"Message Type: MESSAGE\n"},{"type":"input_text","text":"Message Type: NEW_TASK\n"},{"type":"encrypted_content","encrypted_content":"protected-agent-regression"}]),
            json!([{"type":"input_text","text":"Message Type: MESSAGE\n"},"malformed",{"type":"encrypted_content","encrypted_content":"protected-agent-regression"}]),
        ] {
            let body = json!({"input":[{"type":"agent_message","content":content}]});
            assert!(remove_refused(&body, Some(&context), false).is_none());
        }
    }

    #[test]
    fn foreign_first_preserves_issuer_and_removes_rejected_reasoning_items() {
        let owner = json!({"provider_api_format":"openai:responses", "reasoning_carry_scope":"a".repeat(64)});
        observe_response(
            &json!({"output":[{"type":"reasoning","encrypted_content":"owned-foreign-first"}]}),
            &owner,
        );
        let body = json!({"input":[{"type":"reasoning","encrypted_content":"owned-foreign-first"},{"type":"reasoning","encrypted_content":"foreign-first","summary":[{"type":"summary_text","text":"visible"}]},{"type":"compaction","encrypted_content":"compact"},{"type":"function_call","arguments":"{\"encrypted_content\":\"data\"}"}]});
        let first = remove_refused(&body, Some(&owner), true).unwrap();
        assert_eq!(first["input"][0], body["input"][0]);
        assert_eq!(first["input"][1], body["input"][2]);
        assert_eq!(first["input"][2], body["input"][3]);
        let second = remove_refused(&first, Some(&owner), false).unwrap();
        assert_eq!(second["input"].as_array().unwrap().len(), 2);
        assert!(remove_refused(&body, None, false).is_none());
    }
}

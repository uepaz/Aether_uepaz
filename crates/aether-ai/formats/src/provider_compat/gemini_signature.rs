//! Provider-scoped Gemini signatures carried through clients of other protocols.
//! Only protocol positions are inspected; tool argument JSON is never traversed.
use std::collections::BTreeMap;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::formats::openai::responses::history::{get_reasoning_carry, keep_reasoning_carry};
use crate::protocol::canonical::{
    canonical_extension_object_mut, CanonicalContentBlock, CanonicalResponse,
};
use crate::protocol::stream::{CanonicalStreamEvent, CanonicalStreamFrame};

const PREFIX: &str = "call_ags1_";
const TEXT_PREFIX: &str = "ags_text_";
const MAX_SIGNATURE: usize = 256 * 1024;
const MAX_CALLS: usize = 128;

/// Google's documented migration escape hatch, only on its own Chat endpoint.
/// A model name on an arbitrary relay is not evidence that it accepts this field.
pub(crate) fn prepare_unsigned_official_chat_history(
    format: &str,
    model: &str,
    upstream_url: &str,
    body: &mut Value,
    strict: bool,
    rules: Option<&Value>,
) -> Result<(), &'static str> {
    if strict
        || crate::normalize_api_format_alias(format) != "openai:chat"
        || !model
            .rsplit('/')
            .next()
            .unwrap_or(model)
            .to_ascii_lowercase()
            .starts_with("gemini-")
        || super::proxy::rules::body_rules_handle_subtree(rules, "messages")
    {
        return Ok(());
    }
    let Ok(url) = url::Url::parse(upstream_url) else {
        return Ok(());
    };
    let host = url.host_str().unwrap_or_default();
    let google = host == "generativelanguage.googleapis.com" && url.path().contains("/openai/");
    let vertex = (host == "aiplatform.googleapis.com"
        || host.ends_with("-aiplatform.googleapis.com"))
        && url.path().contains("/endpoints/openapi/");
    if url.scheme() != "https" || !(google || vertex) {
        return Ok(());
    }
    for message in body
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) else {
            continue;
        };
        if calls.iter().any(|call| tool_signature(call).is_some()) {
            continue;
        }
        for call in calls
            .iter_mut()
            .filter(|call| call.get("type").and_then(Value::as_str) == Some("function"))
        {
            let extra = call
                .as_object_mut()
                .ok_or("invalid Gemini tool call")?
                .entry("extra_content")
                .or_insert_with(|| json!({}));
            if extra.is_null() {
                *extra = json!({});
            }
            let google = extra
                .as_object_mut()
                .ok_or("Gemini signature cannot replace non-object extra_content")?
                .entry("google")
                .or_insert_with(|| json!({}));
            if google.is_null() {
                *google = json!({});
            }
            google
                .as_object_mut()
                .ok_or("Gemini signature cannot replace non-object google extension")?
                .insert(
                    "thought_signature".into(),
                    json!("skip_thought_signature_validator"),
                );
        }
    }
    Ok(())
}

fn owner(context: &Value) -> Option<&str> {
    context
        .get(super::reasoning_carry::REASONING_CARRY_SCOPE_KEY)?
        .as_str()
        .filter(|s| !s.is_empty())
}

pub(crate) fn is_gemini_route(format: &str, model: &str, provider: &str, url: &str) -> bool {
    crate::normalize_api_format_alias(format) == "gemini:generate_content"
        || (crate::normalize_api_format_alias(format) == "openai:chat"
            && (model
                .rsplit('/')
                .next()
                .unwrap_or(model)
                .to_ascii_lowercase()
                .starts_with("gemini-")
                || matches!(
                    provider.to_ascii_lowercase().as_str(),
                    "gemini" | "vertex" | "vertex_ai" | "antigravity"
                )
                || url::Url::parse(url)
                    .ok()
                    .and_then(|u| u.host_str().map(str::to_owned))
                    .is_some_and(|host| host == "generativelanguage.googleapis.com")))
}

fn gemini_context(context: &Value) -> bool {
    is_gemini_route(
        context["provider_api_format"].as_str().unwrap_or_default(),
        context["mapped_model"].as_str().unwrap_or_default(),
        context["provider_type"].as_str().unwrap_or_default(),
        context["upstream_url"].as_str().unwrap_or_default(),
    )
}

fn digest(signature: &str) -> String {
    format!("{:x}", Sha256::digest(signature.as_bytes()))
}

fn note(signature: &str, owner: &str) {
    if signature.is_empty()
        || signature.len() > MAX_SIGNATURE
        || signature == "skip_thought_signature_validator"
    {
        return;
    }
    let key = format!("gemini-owner:{}", digest(signature));
    let known = get_reasoning_carry(&key, "gemini-owners");
    if known
        .as_ref()
        .is_some_and(|value| value.get("overflow").and_then(Value::as_bool) == Some(true))
    {
        return;
    }
    let mut owners = known
        .and_then(|v| v.as_array().cloned())
        .unwrap_or_default();
    if !owners.iter().any(|value| value.as_str() == Some(owner)) {
        if owners.len() >= 8 {
            keep_reasoning_carry(&key, "gemini-owners", json!({"overflow":true}));
            return;
        }
        owners.push(json!(owner));
    }
    keep_reasoning_carry(&key, "gemini-owners", json!(owners));
}

fn foreign(signature: &str, owner: &str) -> bool {
    if signature == "skip_thought_signature_validator" {
        return false;
    }
    get_reasoning_carry(
        &format!("gemini-owner:{}", digest(signature)),
        "gemini-owners",
    )
    .and_then(|value| value.as_array().cloned())
    .is_some_and(|owners| !owners.iter().any(|value| value.as_str() == Some(owner)))
}

fn new_reference(prefix: &str) -> String {
    format!("{prefix}{}", uuid::Uuid::new_v4().simple())
}
fn reference(value: &str, prefix: &str) -> bool {
    value
        .strip_prefix(prefix)
        .is_some_and(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

pub(crate) fn tool_signature(call: &Value) -> Option<&str> {
    call.pointer("/extra_content/google/thought_signature")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

pub(crate) fn extension_signature(extensions: &BTreeMap<String, Value>) -> Option<&str> {
    extensions
        .get("gemini")
        .and_then(|v| {
            v.get("thoughtSignature")
                .or_else(|| v.get("thought_signature"))
        })
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

pub(crate) fn text_reference_detail(reference: &str, index: usize) -> Option<Value> {
    self::reference(reference, TEXT_PREFIX).then(|| json!({"type":"reasoning.encrypted", "format":"google-gemini-v1", "data":reference, "index":index}))
}

pub(crate) fn read_text_reference(message: &serde_json::Map<String, Value>) -> Option<&str> {
    message
        .get("reasoning_details")?
        .as_array()?
        .iter()
        .rev()
        .find_map(|item| {
            if item["type"] != "reasoning.encrypted" || item["format"] != "google-gemini-v1" {
                return None;
            }
            item["data"]
                .as_str()
                .filter(|value| reference(value, TEXT_PREFIX))
        })
}

fn keep_text(signature: &str, owner: &str) -> Option<String> {
    if signature.is_empty() || signature.len() > MAX_SIGNATURE {
        return None;
    }
    note(signature, owner);
    let reference = new_reference(TEXT_PREFIX);
    keep_reasoning_carry(&reference, owner, json!({"signature": signature})).then_some(reference)
}

/// Observation must never change native bytes or turn a malformed frame into an error.
pub fn observe_response(body: &Value, context: &Value) {
    let Some(owner) = owner(context).filter(|_| gemini_context(context)) else {
        return;
    };
    for candidate in body
        .get("candidates")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        for part in candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(sig) = part
                .get("thoughtSignature")
                .or_else(|| part.get("thought_signature"))
                .and_then(Value::as_str)
            {
                note(sig, owner);
            }
        }
    }
    for choice in body
        .get("choices")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        for key in ["message", "delta"] {
            for call in choice
                .get(key)
                .and_then(|v| v.get("tool_calls"))
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(sig) = tool_signature(call) {
                    note(sig, owner);
                }
            }
        }
    }
}

pub(crate) fn carry_response(
    source: &str,
    target: &str,
    response: &mut CanonicalResponse,
    context: &Value,
) {
    let Some(owner) = owner(context) else {
        return;
    };
    if source == target || !gemini_context(context) || target == "gemini:generate_content" {
        return;
    }
    let mut references = BTreeMap::<String, String>::new();
    for block in response.content.iter_mut().chain(
        response
            .outputs
            .iter_mut()
            .flat_map(|output| output.content.iter_mut()),
    ) {
        match block {
            CanonicalContentBlock::ToolUse { id, extensions, .. } => {
                // Responses rendering can revisit an already-adapted canonical
                // response. Do not create a reference whose payload is another
                // reference: the request path deliberately restores one layer.
                if reference(id, PREFIX) && get_reasoning_carry(id, owner).is_some() {
                    continue;
                }
                if let Some(signature) =
                    extension_signature(extensions).filter(|s| s.len() <= MAX_SIGNATURE)
                {
                    let reference = references
                        .entry(format!("{}:{}", id, digest(signature)))
                        .or_insert_with(|| new_reference(PREFIX))
                        .clone();
                    note(signature, owner);
                    if keep_reasoning_carry(
                        &reference,
                        owner,
                        json!({"id": id, "signature":signature}),
                    ) {
                        *id = reference;
                    }
                }
            }
            CanonicalContentBlock::Text { extensions, .. } if target == "openai:chat" => {
                if let Some(reference) =
                    extension_signature(extensions).and_then(|sig| keep_text(sig, owner))
                {
                    canonical_extension_object_mut(extensions, "gemini")
                        .insert("text_signature_reference".into(), json!(reference));
                }
            }
            _ => {}
        }
    }
}

#[derive(Default)]
pub(crate) struct SignatureCarryStream {
    calls: BTreeMap<usize, (String, String)>,
    pending: BTreeMap<usize, String>,
}

impl SignatureCarryStream {
    pub(crate) fn map_frames(&mut self, frames: &mut Vec<CanonicalStreamFrame>, context: &Value) {
        if crate::formats::context::strict_format_conversion(context) == Some(true) {
            return;
        }
        let Some(owner) = owner(context).filter(|_| gemini_context(context)) else {
            return;
        };
        let target = context["client_api_format"].as_str().unwrap_or_default();
        if target == "gemini:generate_content"
            || Some(target) == context["provider_api_format"].as_str()
        {
            return;
        }
        for frame in frames.iter() {
            if let CanonicalStreamEvent::ToolCallSignature { index, signature } = &frame.event {
                if self.pending.len() < MAX_CALLS && signature.len() <= MAX_SIGNATURE {
                    self.pending.insert(*index, signature.clone());
                }
            }
        }
        frames.retain_mut(|frame| {
            match &mut frame.event {
                CanonicalStreamEvent::ToolCallStart { index, call_id, .. }
                    if self.calls.len() < MAX_CALLS =>
                {
                    let (original, public) = self
                        .calls
                        .entry(*index)
                        .or_insert_with(|| (call_id.clone(), new_reference(PREFIX)));
                    // Store the ID before its optional, possibly late signature arrives.
                    let mut payload = json!({"id":original});
                    if let Some(signature) = self.pending.get(index) {
                        payload["signature"] = json!(signature);
                    }
                    if keep_reasoning_carry(public, owner, payload) {
                        *call_id = public.clone();
                    } else {
                        self.calls.remove(index);
                    }
                }
                CanonicalStreamEvent::ToolCallSignature { index, signature } => {
                    note(signature, owner);
                    if signature.len() <= MAX_SIGNATURE {
                        if let Some((original, public)) = self.calls.get(index) {
                            keep_reasoning_carry(
                                public,
                                owner,
                                json!({"id":original, "signature": signature}),
                            );
                        }
                    }
                }
                CanonicalStreamEvent::TextSignature(signature) if target == "openai:chat" => {
                    let Some(reference) = keep_text(signature, owner) else {
                        return false;
                    };
                    *signature = reference;
                }
                _ => {}
            }
            true
        });
    }
}

/// Restore opaque references only at the exact account/endpoint/model that issued them.
/// Unknown raw native signatures keep their old behavior; known foreign ones do not.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_request(
    format: &str,
    source_format: Option<&str>,
    model: &str,
    provider: &str,
    url: &str,
    owner: Option<&str>,
    body: &mut Value,
    strict: bool,
    rules: Option<&Value>,
) -> Result<(), &'static str> {
    let normalized_format = crate::normalize_api_format_alias(format);
    let format = normalized_format.as_str();
    let Some(owner) = owner else {
        return Ok(());
    };
    let gemini = is_gemini_route(format, model, provider, url);
    let original = body.clone();
    if format == "openai:chat" && !super::proxy::rules::body_rules_handle_subtree(rules, "messages")
    {
        for message in body
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if let Some(details) = message
                .get_mut("reasoning_details")
                .and_then(Value::as_array_mut)
            {
                // Google's Chat endpoint defines no text-signature history position.
                details.retain(|item| {
                    !item["data"]
                        .as_str()
                        .is_some_and(|s| reference(s, TEXT_PREFIX))
                });
            }
            if message
                .get("reasoning_details")
                .and_then(Value::as_array)
                .is_some_and(Vec::is_empty)
            {
                message.as_object_mut().unwrap().remove("reasoning_details");
            }
            for call in message
                .get_mut("tool_calls")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                let carried = call["id"]
                    .as_str()
                    .filter(|s| reference(s, PREFIX))
                    .and_then(|id| get_reasoning_carry(id, owner));
                if let Some(carried) = carried {
                    if let Some(id) = carried.get("id") {
                        call["id"] = id.clone();
                    }
                    if gemini {
                        if let Some(signature) = carried.get("signature") {
                            let extra = call
                                .as_object_mut()
                                .ok_or("invalid Gemini tool call")?
                                .entry("extra_content")
                                .or_insert_with(|| json!({}));
                            if extra.is_null() {
                                *extra = json!({});
                            }
                            let google = extra
                                .as_object_mut()
                                .ok_or("Gemini signature cannot replace non-object extra_content")?
                                .entry("google")
                                .or_insert_with(|| json!({}));
                            if google.is_null() {
                                *google = json!({});
                            }
                            google
                                .as_object_mut()
                                .ok_or(
                                    "Gemini signature cannot replace non-object google extension",
                                )?
                                .insert("thought_signature".into(), signature.clone());
                        }
                    }
                }
                let native_chat = source_format.is_none_or(|source| {
                    crate::normalize_api_format_alias(source) == "openai:chat"
                });
                if tool_signature(call)
                    .is_some_and(|sig| (!gemini && !native_chat) || foreign(sig, owner))
                {
                    if let Some(google) = call
                        .pointer_mut("/extra_content/google")
                        .and_then(Value::as_object_mut)
                    {
                        google.remove("thought_signature");
                    }
                    if call
                        .pointer("/extra_content/google")
                        .and_then(Value::as_object)
                        .is_some_and(serde_json::Map::is_empty)
                    {
                        call["extra_content"]
                            .as_object_mut()
                            .unwrap()
                            .remove("google");
                    }
                    if call
                        .get("extra_content")
                        .and_then(Value::as_object)
                        .is_some_and(serde_json::Map::is_empty)
                    {
                        call.as_object_mut().unwrap().remove("extra_content");
                    }
                }
            }
            restore_id(message.get_mut("tool_call_id"), owner);
        }
    } else if format == "gemini:generate_content"
        && !super::proxy::rules::body_rules_handle_subtree(rules, "contents")
    {
        for content in body
            .get_mut("contents")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            for part in content
                .get_mut("parts")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                let carried = part
                    .pointer("/functionCall/id")
                    .and_then(Value::as_str)
                    .filter(|s| reference(s, PREFIX))
                    .and_then(|id| get_reasoning_carry(id, owner));
                if let Some(carried) = carried {
                    if let Some(id) = carried.get("id") {
                        part["functionCall"]["id"] = id.clone();
                    }
                    if let Some(sig) = carried.get("signature") {
                        part["thoughtSignature"] = sig.clone();
                    }
                }
                restore_id(part.pointer_mut("/functionResponse/id"), owner);
                for key in ["thoughtSignature", "thought_signature"] {
                    if let Some(signature) =
                        part.get(key).and_then(Value::as_str).map(str::to_owned)
                    {
                        if reference(&signature, TEXT_PREFIX) {
                            if let Some(sig) = get_reasoning_carry(&signature, owner)
                                .and_then(|v| v.get("signature").cloned())
                            {
                                part[key] = sig;
                            } else {
                                part.as_object_mut().unwrap().remove(key);
                            }
                        } else if foreign(&signature, owner) {
                            part.as_object_mut().unwrap().remove(key);
                        }
                    }
                }
            }
        }
    }
    if strict && *body != original {
        *body = original;
        return Err("Gemini signature history requires runtime adaptation forbidden by strict_format_conversion");
    }
    Ok(())
}

fn restore_id(value: Option<&mut Value>, owner: &str) {
    let Some(value) = value else {
        return;
    };
    if let Some(id) = value
        .as_str()
        .filter(|s| reference(s, PREFIX))
        .and_then(|id| get_reasoning_carry(id, owner))
        .and_then(|v| v.get("id").cloned())
    {
        *value = id;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::{context::FormatContext, registry};

    #[test]
    fn unsigned_chat_history_uses_only_official_google_routes_and_preserves_signed_steps() {
        let input = json!({"messages":[{"role":"assistant","tool_calls":[
            {"id":"a","type":"function","function":{"name":"f","arguments":"{}"}},
            {"id":"b","type":"function","function":{"name":"g","arguments":"{}"}}
        ]}]});
        let url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";
        let mut body = input.clone();
        prepare_unsigned_official_chat_history(
            "openai:chat",
            "gemini-3-pro",
            url,
            &mut body,
            false,
            None,
        )
        .unwrap();
        for call in body["messages"][0]["tool_calls"].as_array().unwrap() {
            assert_eq!(
                tool_signature(call),
                Some("skip_thought_signature_validator")
            );
        }
        for target in [
            "https://relay.test/v1/chat/completions",
            "https://generativelanguage.googleapis.com.evil.test/v1beta/openai/chat/completions",
            "http://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ] {
            let mut body = input.clone();
            prepare_unsigned_official_chat_history(
                "openai:chat",
                "gemini-3-pro",
                target,
                &mut body,
                false,
                None,
            )
            .unwrap();
            assert_eq!(body, input);
        }
        let rules = json!([{"action":"set","path":"messages","value":input["messages"]}]);
        for (strict, rules) in [(true, None), (false, Some(&rules))] {
            let mut body = input.clone();
            prepare_unsigned_official_chat_history(
                "openai:chat",
                "gemini-3-pro",
                url,
                &mut body,
                strict,
                rules,
            )
            .unwrap();
            assert_eq!(body, input);
        }
        let mut signed = input.clone();
        signed["messages"][0]["tool_calls"][0]["extra_content"] =
            json!({"google":{"thought_signature":"original"}});
        let before = signed.clone();
        prepare_unsigned_official_chat_history(
            "openai:chat",
            "gemini-3-pro",
            url,
            &mut signed,
            false,
            None,
        )
        .unwrap();
        assert_eq!(signed, before);
    }

    fn context(provider: &str, client: &str, scope: &str) -> Value {
        json!({"provider_api_format":provider,"client_api_format":client,"mapped_model":"gemini-3-pro-preview","reasoning_carry_scope":scope})
    }

    #[test]
    fn canonical_signature_carry_is_idempotent_across_response_rendering() {
        let ctx = context(
            "gemini:generate_content",
            "openai:responses",
            "round6-double-carry",
        );
        let body = json!({"candidates":[{"content":{"role":"model","parts":[
            {"functionCall":{"id":"native-call","name":"lookup","args":{}},"thoughtSignature":"native-signature"}
        ]},"finishReason":"STOP"}]});
        let mut response =
            crate::protocol::canonical::from_gemini_to_canonical_response(&body).unwrap();
        carry_response(
            "gemini:generate_content",
            "openai:responses",
            &mut response,
            &ctx,
        );
        let first = response.clone();
        carry_response(
            "gemini:generate_content",
            "openai:responses",
            &mut response,
            &ctx,
        );
        assert_eq!(response, first);
        for block in response.content.iter().chain(
            response
                .outputs
                .iter()
                .flat_map(|output| output.content.iter()),
        ) {
            if let CanonicalContentBlock::ToolUse { id, .. } = block {
                assert_eq!(
                    get_reasoning_carry(id, "round6-double-carry").unwrap()["id"],
                    "native-call"
                );
            }
        }
    }

    #[test]
    fn google_chat_tool_signature_survives_canonical_and_account_scoped_return() {
        let ctx = context("openai:chat", "claude:messages", "sig-tool-account");
        let reply = json!({"id":"reply","model":"gemini-3-pro-preview","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call-original","type":"function","function":{"name":"lookup","arguments":"{}"},"extra_content":{"google":{"thought_signature":"opaque-tool-one"}}}]},"finish_reason":"tool_calls"}]});
        let converted = registry::convert_response(
            "openai:chat",
            "claude:messages",
            &reply,
            &FormatContext::default().with_report_context(ctx),
        )
        .unwrap();
        let id = converted["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["type"] == "tool_use")
            .unwrap()["id"]
            .clone();
        assert!(id.as_str().unwrap().starts_with(PREFIX));
        let body = json!({"messages":[{"role":"assistant","tool_calls":[{"id":id,"type":"function","function":{"name":"lookup","arguments":"{}"}}]},{"role":"tool","tool_call_id":id,"content":"ok"}]});
        let mut own = body.clone();
        finalize_request(
            "openai:chat",
            Some("claude:messages"),
            "gemini-3-pro-preview",
            "gemini",
            "",
            Some("sig-tool-account"),
            &mut own,
            false,
            None,
        )
        .unwrap();
        assert_eq!(own["messages"][0]["tool_calls"][0]["id"], "call-original");
        assert_eq!(own["messages"][1]["tool_call_id"], "call-original");
        assert_eq!(
            tool_signature(&own["messages"][0]["tool_calls"][0]),
            Some("opaque-tool-one")
        );
        let mut foreign = body;
        finalize_request(
            "openai:chat",
            Some("claude:messages"),
            "gemini-3-pro-preview",
            "gemini",
            "",
            Some("other-account"),
            &mut foreign,
            false,
            None,
        )
        .unwrap();
        assert!(tool_signature(&foreign["messages"][0]["tool_calls"][0]).is_none());
    }

    #[test]
    fn text_signature_is_a_reference_and_returns_only_to_its_gemini_path() {
        let ctx = context("gemini:generate_content", "openai:chat", "sig-text-account");
        let reply = json!({"modelVersion":"gemini-3-pro-preview","candidates":[{"content":{"role":"model","parts":[{"text":"answer","thoughtSignature":"opaque-text-two"}]},"finishReason":"STOP"}]});
        let converted = registry::convert_response(
            "gemini:generate_content",
            "openai:chat",
            &reply,
            &FormatContext::default().with_report_context(ctx),
        )
        .unwrap();
        let details = &converted["choices"][0]["message"]["reasoning_details"];
        assert!(details[0]["data"]
            .as_str()
            .unwrap()
            .starts_with(TEXT_PREFIX));
        assert!(!format!("{details}").contains("opaque-text-two"));
        let request = json!({"model":"gemini-3-pro-preview","messages":[{"role":"assistant","content":"answer","reasoning_details":details},{"role":"user","content":"next"}]});
        let mut converted = registry::convert_request(
            "openai:chat",
            "gemini:generate_content",
            &request,
            &FormatContext::default(),
        )
        .unwrap();
        finalize_request(
            "gemini:generate_content",
            Some("openai:chat"),
            "gemini-3-pro-preview",
            "gemini",
            "",
            Some("sig-text-account"),
            &mut converted,
            false,
            None,
        )
        .unwrap();
        assert_eq!(
            converted["contents"][0]["parts"][0]["thoughtSignature"],
            "opaque-text-two"
        );
    }

    #[test]
    fn late_stream_signature_uses_the_already_emitted_call_reference() {
        let ctx = context("openai:chat", "claude:messages", "sig-late-account");
        let mut state = SignatureCarryStream::default();
        let mut frames = vec![CanonicalStreamFrame {
            id: "r".into(),
            model: "gemini-3".into(),
            event: CanonicalStreamEvent::ToolCallStart {
                index: 3,
                call_id: "native".into(),
                name: "lookup".into(),
            },
        }];
        state.map_frames(&mut frames, &ctx);
        let CanonicalStreamEvent::ToolCallStart { call_id, .. } = &frames[0].event else {
            panic!("call");
        };
        let id = call_id.clone();
        let mut frames = vec![CanonicalStreamFrame {
            id: "r".into(),
            model: "gemini-3".into(),
            event: CanonicalStreamEvent::ToolCallSignature {
                index: 3,
                signature: "late-opaque-three".into(),
            },
        }];
        state.map_frames(&mut frames, &ctx);
        assert_eq!(
            get_reasoning_carry(&id, "sig-late-account").unwrap()["signature"],
            "late-opaque-three"
        );
    }

    #[test]
    fn native_aliases_and_operator_owned_signatures_are_not_guessed_away() {
        let body = json!({"messages":[{"role":"assistant","tool_calls":[{"id":"a","function":{"name":"f","arguments":"{}"},"extra_content":{"google":{"thought_signature":"unseen-native-four"}}}]}]});
        let mut prepared = body.clone();
        finalize_request(
            "openai:chat",
            Some("openai:chat"),
            "alias",
            "custom",
            "",
            Some("unknown-alias"),
            &mut prepared,
            false,
            None,
        )
        .unwrap();
        assert_eq!(prepared, body);
        let mut prepared = body.clone();
        assert!(finalize_request(
            "openai:chat",
            Some("gemini:generate_content"),
            "gpt",
            "custom",
            "",
            Some("unknown-alias"),
            &mut prepared,
            true,
            None
        )
        .is_err());
        assert_eq!(prepared, body);
    }

    #[test]
    fn strict_text_signature_conversion_refuses_opaque_reference_substitution() {
        let response = json!({"modelVersion":"gemini-3-pro-preview", "candidates":[{"content":{"role":"model","parts":[{"text":"answer","thoughtSignature":"strict-text-five"}]},"finishReason":"STOP"}]});
        let context = FormatContext::default().with_strict_format_conversion(true);
        assert!(registry::convert_response(
            "gemini:generate_content",
            "openai:chat",
            &response,
            &context
        )
        .is_err());
        assert!(registry::convert_response(
            "gemini:generate_content",
            "gemini:generate_content",
            &response,
            &context
        )
        .is_ok());
    }
}

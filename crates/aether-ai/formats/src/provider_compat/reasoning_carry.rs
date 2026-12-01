//! Scoped carry of provider-native Responses reasoning across standard tool IDs.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

use crate::formats::openai::responses::{
    decode_gemini_tool_signature_carrier,
    history::{get_reasoning_carry, keep_reasoning_carry},
};
use crate::protocol::{
    canonical::{CanonicalContentBlock, CanonicalResponse},
    stream::{CanonicalStreamEvent, CanonicalStreamFrame},
};

pub const REASONING_CARRY_SCOPE_KEY: &str = "reasoning_carry_scope";
const REFERENCE_PREFIX: &str = "call_aer1_";
const MAX_CARRY_BYTES: usize = 256 * 1024;
const MAX_CARRY_ITEMS: usize = 64;
const MAX_CARRY_CALLS: usize = 128;

fn scope(context: &Value) -> Option<&str> {
    context
        .get(REASONING_CARRY_SCOPE_KEY)?
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

pub(crate) fn enabled(source: &str, target: &str, context: &Value) -> bool {
    scope(context).is_some()
        && context
            .pointer("/routing_execution_policy/strict_format_conversion")
            .and_then(Value::as_bool)
            != Some(true)
        && matches!(source, "openai:responses" | "openai:responses:compact")
        && matches!(
            target,
            "openai:chat" | "claude:messages" | "gemini:generate_content"
        )
}

fn native_sealed_item(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str) == Some("reasoning")
        && item
            .get("encrypted_content")
            .and_then(Value::as_str)
            .is_some_and(|value| {
                !value.is_empty() && decode_gemini_tool_signature_carrier(value).is_none()
            })
}

fn sealed_item(item: &Value) -> bool {
    native_sealed_item(item)
        && item["encrypted_content"]
            .as_str()
            .is_some_and(|value| value.len() <= MAX_CARRY_BYTES)
}

fn native_tool_call(item: &Value) -> bool {
    matches!(
        item.get("type").and_then(Value::as_str),
        Some("function_call" | "custom_tool_call")
    )
}

fn native_tool_call_or_result(item: &Value) -> bool {
    native_tool_call(item)
        || matches!(
            item.get("type").and_then(Value::as_str),
            Some("function_call_output" | "custom_tool_call_output")
        )
}

fn reference(value: &str) -> bool {
    value
        .strip_prefix(REFERENCE_PREFIX)
        .is_some_and(|tail| tail.len() == 32 && tail.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

/// A narrowly scoped bridge for the sealed items actually returned before a
/// tool call. It never asks a model to generate reasoning or changes capability.
#[derive(Default)]
pub(crate) struct ReasoningCarryState {
    pending: Vec<Value>,
    pending_bytes: usize,
    pending_overflow: bool,
    seen: BTreeSet<[u8; 32]>,
    calls: BTreeMap<String, String>,
    started: BTreeSet<String>,
}

impl ReasoningCarryState {
    fn observe_item(&mut self, item: &Value, owner: &str) {
        if native_sealed_item(item) {
            if item["encrypted_content"]
                .as_str()
                .is_some_and(|value| value.len() > MAX_CARRY_BYTES)
            {
                self.pending.clear();
                self.pending_bytes = 0;
                self.pending_overflow = true;
                return;
            }
            let Ok(bytes) = serde_json::to_vec(item) else {
                return;
            };
            if bytes.len() > MAX_CARRY_BYTES || self.seen.len() >= MAX_CARRY_CALLS {
                self.pending.clear();
                self.pending_bytes = 0;
                self.pending_overflow = true;
                return;
            }
            let key = Sha256::digest(&bytes).into();
            if !self.seen.insert(key) {
                return;
            }
            if self.pending.len() >= MAX_CARRY_ITEMS
                || self.pending_bytes.saturating_add(bytes.len()) > MAX_CARRY_BYTES
            {
                self.pending.clear();
                self.pending_bytes = 0;
                self.pending_overflow = true;
                return;
            }
            self.pending_bytes += bytes.len();
            self.pending.push(item.clone());
        } else if native_tool_call(item) {
            let Some(id) = item
                .get("call_id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
            else {
                return;
            };
            if std::mem::take(&mut self.pending_overflow) {
                self.pending.clear();
                self.pending_bytes = 0;
                return;
            }
            if self.pending.is_empty() {
                return;
            }
            let pending = std::mem::take(&mut self.pending);
            self.pending_bytes = 0;
            // Never change an ID after its start has already reached the client.
            if reference(id)
                || self.started.contains(id)
                || self.calls.contains_key(id)
                || self.calls.len() >= MAX_CARRY_CALLS
                || id.len() > 4096
            {
                return;
            }
            let reference = format!("{REFERENCE_PREFIX}{}", uuid::Uuid::new_v4().simple());
            if keep_reasoning_carry(&reference, owner, json!({"call_id":id,"reasoning":pending})) {
                self.calls.insert(id.to_string(), reference);
            }
        }
    }

    pub(crate) fn observe_event(&mut self, event: &Value, context: &Value) {
        let source = context
            .get("provider_api_format")
            .and_then(Value::as_str)
            .unwrap_or("");
        let target = context
            .get("client_api_format")
            .and_then(Value::as_str)
            .unwrap_or("");
        if !enabled(source, target, context) {
            return;
        }
        let owner = scope(context).expect("enabled scope");
        match event.get("type").and_then(Value::as_str) {
            Some("response.output_item.done") => {
                if let Some(item) = event.get("item") {
                    self.observe_item(item, owner);
                }
            }
            Some("response.output_item.added") => {
                if let Some(item) = event.get("item").filter(|item| native_tool_call(item)) {
                    self.observe_item(item, owner);
                }
            }
            Some("response.completed" | "response.incomplete") => {
                for item in event
                    .pointer("/response/output")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    self.observe_item(item, owner);
                }
            }
            _ => {}
        }
    }

    pub(crate) fn map_frames(&mut self, frames: &mut [CanonicalStreamFrame]) {
        for frame in frames {
            if let CanonicalStreamEvent::ToolCallStart { call_id, .. } = &mut frame.event {
                if self.started.len() < MAX_CARRY_CALLS && call_id.len() <= 4096 {
                    self.started.insert(call_id.clone());
                }
                if let Some(carried) = self.calls.get(call_id) {
                    *call_id = carried.clone();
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
) -> usize {
    if !enabled(source, target, context) {
        return 0;
    }
    let Some(items) = response
        .extensions
        .get("aether")
        .and_then(|extension| extension.get("openai_responses_raw_output"))
        .and_then(Value::as_array)
    else {
        return 0;
    };
    let mut state = ReasoningCarryState::default();
    for item in items {
        state.observe_item(item, scope(context).expect("enabled scope"));
    }
    if state.calls.is_empty() {
        return 0;
    }
    for block in response.content.iter_mut().chain(
        response
            .outputs
            .iter_mut()
            .flat_map(|output| output.content.iter_mut()),
    ) {
        if let CanonicalContentBlock::ToolUse { id, .. } = block {
            if let Some(carried) = state.calls.get(id) {
                *id = carried.clone();
            }
        }
    }
    if let Some(items) = response
        .extensions
        .get_mut("aether")
        .and_then(|extension| extension.get_mut("openai_responses_raw_output"))
        .and_then(Value::as_array_mut)
    {
        for item in items {
            if let Some(carried) = item
                .get("call_id")
                .and_then(Value::as_str)
                .and_then(|id| state.calls.get(id))
            {
                item["call_id"] = json!(carried);
            }
        }
    }
    state.calls.len()
}

/// Restore only within the gateway's authenticated user/provider/account scope.
/// The caller applies this to the final Responses request before signing, and
/// must honor strict conversion and administrator input rules. A missing/foreign
/// reference is unchanged, preserving call/result pairing without exposing state.
pub fn restore_carried_reasoning_in_responses_request(body: &mut Value, owner: &str) -> bool {
    if owner.trim().is_empty() {
        return false;
    }
    let Some(items) = body.get("input").and_then(Value::as_array) else {
        return false;
    };
    let mut resolved = BTreeMap::new();
    for item in items {
        if !native_tool_call_or_result(item) {
            continue;
        }
        let Some(id) = item
            .get("call_id")
            .and_then(Value::as_str)
            .filter(|id| reference(id))
        else {
            continue;
        };
        if resolved.len() >= MAX_CARRY_CALLS {
            break;
        }
        if let Some(payload) = get_reasoning_carry(id, owner) {
            resolved.insert(id.to_string(), payload);
        }
    }
    // An explicit copy later in the history may belong to a different turn.
    // Do not move it or merely restore the ID while leaving its state behind
    // the call. Decline this reference atomically, including its tool result.
    resolved.retain(|reference, payload| {
        let Some(call_position) = items
            .iter()
            .position(|item| native_tool_call(item) && item["call_id"].as_str() == Some(reference))
        else {
            return true;
        };
        !payload
            .get("reasoning")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .any(|reasoning| {
                items
                    .iter()
                    .position(|item| item == reasoning)
                    .is_some_and(|position| position > call_position)
            })
    });
    if resolved.is_empty() {
        return false;
    }
    let original = items.clone();
    let mut restored = Vec::with_capacity(items.len());
    let mut inserted = BTreeSet::new();
    for mut item in original.iter().cloned() {
        if native_tool_call_or_result(&item) {
            if let Some((id, payload)) = item
                .get("call_id")
                .and_then(Value::as_str)
                .and_then(|id| resolved.get_key_value(id))
            {
                if native_tool_call(&item) && inserted.insert(id.clone()) {
                    for reasoning in payload
                        .get("reasoning")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                    {
                        if sealed_item(reasoning) && !original.contains(reasoning) {
                            restored.push(reasoning.clone());
                        }
                    }
                }
                if let Some(own_id) = payload.get("call_id").and_then(Value::as_str) {
                    item["call_id"] = json!(own_id);
                }
            }
        }
        restored.push(item);
    }
    body["input"] = Value::Array(restored);
    true
}

#[cfg(test)]
mod tests {
    use crate::formats::registry::{convert_request, convert_response, FormatContext};
    use crate::formats::shared::sse_framing::parse_sse_events;
    use crate::formats::shared::stream_core::format_matrix::StreamingStandardFormatMatrix;
    use serde_json::{json, Value};

    #[test]
    fn sealed_reasoning_carry_does_not_retain_oversized_tool_identifiers() {
        let mut state = super::ReasoningCarryState::default();
        let id = "x".repeat(4097);
        let mut frames = vec![super::CanonicalStreamFrame {
            id: "response".into(),
            model: "native".into(),
            event: super::CanonicalStreamEvent::ToolCallStart {
                index: 0,
                call_id: id.clone(),
                name: "lookup".into(),
            },
        }];
        state.map_frames(&mut frames);
        assert!(state.started.is_empty());
        assert!(
            matches!(&frames[0].event, super::CanonicalStreamEvent::ToolCallStart { call_id, .. } if call_id == &id)
        );
    }

    fn context(client: &str, label: &str) -> Value {
        json!({"client_api_format":client,"provider_api_format":"openai:responses",
            "needs_conversion":true,"reasoning_carry_scope":format!("test-owner-{label}-{client}"),
            "mapped_model":"grok-test"})
    }

    fn response() -> Value {
        json!({"id":"response-carry","model":"grok-test","status":"completed","output":[
            {"type":"reasoning","id":"reason-native","summary":[],"encrypted_content":"opaque-provider-state"},
            {"type":"function_call","id":"fc-native","call_id":"call-native","name":"lookup","arguments":"{}"}
        ]})
    }

    fn round7_custom_response() -> Value {
        json!({"id":"response-custom-carry","model":"gpt-native","status":"completed","output":[
            {"type":"reasoning","id":"reason-custom-native","summary":[],"encrypted_content":"sealed-custom-state"},
            {"type":"custom_tool_call","id":"ctc-native","call_id":"call-custom-native","name":"exec","input":"printf 184467440737095516160\n"}
        ]})
    }

    fn round7_custom_context(label: &str) -> Value {
        let mut ctx = context("openai:chat", label);
        ctx["original_request_body"] = json!({"model":"gpt-native","tools":[
            {"type":"custom","custom":{"name":"exec","format":{"type":"text"}}}
        ]});
        ctx
    }

    fn round7_custom_sdk_request(call: &Value, ctx: &Value) -> Value {
        // Model an SDK that keeps only documented Chat fields. No encrypted
        // reasoning, provider extensions or gateway metadata survives here.
        assert_eq!(call["type"], "custom");
        let sdk = json!({"model":"gpt-native","tools":ctx["original_request_body"]["tools"],"messages":[
            {"role":"assistant","tool_calls":[{"id":call["id"],"type":"custom",
                "custom":{"name":call["custom"]["name"],"input":call["custom"]["input"]}}]},
            {"role":"tool","tool_call_id":call["id"],"content":"executed"}
        ]});
        convert_request(
            "openai:chat",
            "openai:responses",
            &sdk,
            &FormatContext::default().with_report_context(ctx.clone()),
        )
        .unwrap()
    }

    fn round7_custom_sdk_followup(call: &Value, ctx: &Value) -> Value {
        let mut converted = round7_custom_sdk_request(call, ctx);
        let headers = std::collections::BTreeMap::new();
        crate::provider_compat::request_profile::finalize_request_profile(
            crate::provider_compat::request_profile::RequestProfileContext {
                format: "openai:responses",
                source_format: Some("openai:chat"),
                provider_type: "openai",
                upstream_url: "https://api.openai.com/v1/responses",
                strict: false,
                body_rules: None,
                headers: &headers,
                header_rules: None,
                reasoning_carry_scope: ctx[super::REASONING_CARRY_SCOPE_KEY].as_str(),
            },
            &mut converted,
        )
        .unwrap();
        converted
    }

    fn round7_assert_custom_replayed(replayed: &Value, provider: &Value) {
        let items = replayed["input"].as_array().unwrap();
        let reasoning = items
            .iter()
            .position(|item| item == &provider["output"][0])
            .expect("SDK standard custom fields must recover the preceding encrypted reasoning");
        let call = items
            .iter()
            .position(|item| item["type"] == "custom_tool_call")
            .expect("the native custom call remains custom");
        assert!(reasoning < call);
        assert_eq!(items[call]["call_id"], "call-custom-native");
        assert_eq!(items[call]["input"], provider["output"][1]["input"]);
        assert_eq!(
            items
                .iter()
                .filter(|item| item["type"] == "reasoning")
                .count(),
            1
        );
        assert!(items.iter().any(|item| {
            item["type"] == "custom_tool_call_output"
                && item["call_id"] == "call-custom-native"
                && item["output"] == "executed"
        }));
    }

    #[test]
    fn round7_native_custom_json_sdk_roundtrip_restores_encrypted_reasoning() {
        let ctx = round7_custom_context("round7-json");
        let provider = round7_custom_response();
        let client = convert_response(
            "openai:responses",
            "openai:chat",
            &provider,
            &FormatContext::default().with_report_context(ctx.clone()),
        )
        .unwrap();
        let replayed =
            round7_custom_sdk_followup(&client["choices"][0]["message"]["tool_calls"][0], &ctx);
        round7_assert_custom_replayed(&replayed, &provider);
    }

    fn round7_custom_sse_call(ctx: &Value, provider: &Value, late_reasoning: bool) -> Value {
        use crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter;
        let mut rewriter = maybe_build_ai_surface_stream_rewriter(Some(ctx)).unwrap();
        let reasoning = json!({"type":"response.output_item.done","output_index":0,"item":provider["output"][0]});
        let mut initial_call = provider["output"][1].clone();
        initial_call["input"] = json!("");
        let mut events = vec![
            json!({"type":"response.created","response":{"id":"response-custom-carry","model":"gpt-native","status":"in_progress","output":[]}}),
        ];
        if !late_reasoning {
            events.push(reasoning.clone());
            events.push(reasoning.clone());
        }
        events.push(
            json!({"type":"response.output_item.added","output_index":1,"item":initial_call}),
        );
        events.push(json!({"type":"response.custom_tool_call_input.delta","output_index":1,"item_id":"ctc-native","delta":provider["output"][1]["input"]}));
        if late_reasoning {
            events.push(reasoning);
        }
        events.push(json!({"type":"response.custom_tool_call_input.done","output_index":1,"item_id":"ctc-native","input":provider["output"][1]["input"]}));
        events.push(json!({"type":"response.output_item.done","output_index":1,"item":provider["output"][1]}));
        events.push(json!({"type":"response.completed","response":provider}));
        events.push(json!({"type":"response.completed","response":provider}));
        let mut wire = Vec::new();
        for event in events {
            let encoded = format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap()
            );
            // Fragment inside JSON strings and SSE records, as on the transport.
            for chunk in encoded.as_bytes().chunks(7) {
                wire.extend(rewriter.push_chunk(chunk).unwrap());
            }
        }
        wire.extend(rewriter.finish().unwrap());
        assert!(rewriter.finish().unwrap().is_empty());
        let mut id = None;
        let mut name = String::new();
        let mut input = String::new();
        let mut terminals = 0;
        for record in parse_sse_events(&wire).unwrap() {
            if record.data == "[DONE]" {
                terminals += 1;
                continue;
            }
            let chunk: Value = serde_json::from_str(&record.data).unwrap();
            for tool in chunk
                .pointer("/choices/0/delta/tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(next) = tool.get("id").and_then(Value::as_str) {
                    if let Some(first) = &id {
                        assert_eq!(
                            first, next,
                            "late reasoning must not change a visible call ID"
                        );
                    }
                    id = Some(next.to_owned());
                }
                if let Some(kind) = tool.get("type") {
                    assert_eq!(kind, "custom");
                }
                assert!(
                    tool.get("function").is_none(),
                    "SDK receives a custom call, not a wrapper"
                );
                name.push_str(
                    tool.pointer("/custom/name")
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                );
                input.push_str(
                    tool.pointer("/custom/input")
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                );
            }
        }
        assert_eq!(
            terminals, 1,
            "duplicate terminal snapshots are not forwarded twice"
        );
        assert_eq!(name, "exec");
        assert_eq!(input, provider["output"][1]["input"]);
        json!({"id":id.expect("custom call emitted"),"type":"custom","custom":{"name":name,"input":input}})
    }

    #[test]
    fn round7_native_custom_sse_sdk_roundtrip_restores_state_once() {
        let ctx = round7_custom_context("round7-sse");
        let provider = round7_custom_response();
        let call = round7_custom_sse_call(&ctx, &provider, false);
        assert!(super::reference(call["id"].as_str().unwrap()));
        assert!(!serde_json::to_string(&call)
            .unwrap()
            .contains("sealed-custom-state"));
        round7_assert_custom_replayed(&round7_custom_sdk_followup(&call, &ctx), &provider);
    }

    #[test]
    fn round7_custom_free_text_and_large_integer_lexemes_survive_json_sdk_carry() {
        for (index, input) in [
            "  {\"integer\":184467440737095516160,\"decimal\":8.000}\n",
            "echo \"hello\"; 执行 184467440737095516160\r\n",
            "\"a JSON-looking root string\"",
            "[184467440737095516160, 8.000]",
        ]
        .into_iter()
        .enumerate()
        {
            let ctx = round7_custom_context(&format!("round7-raw-{index}"));
            let mut provider = round7_custom_response();
            provider["output"][1]["input"] = json!(input);
            let client = convert_response(
                "openai:responses",
                "openai:chat",
                &provider,
                &FormatContext::default().with_report_context(ctx.clone()),
            )
            .unwrap();
            round7_assert_custom_replayed(
                &round7_custom_sdk_followup(
                    &client["choices"][0]["message"]["tool_calls"][0],
                    &ctx,
                ),
                &provider,
            );
        }
    }

    #[test]
    fn round7_custom_carry_profile_respects_scope_strict_and_operator_ownership() {
        use crate::provider_compat::request_profile::{
            finalize_request_profile, RequestProfileContext,
        };
        let ctx = round7_custom_context("round7-guards");
        let provider = round7_custom_response();
        let client = convert_response(
            "openai:responses",
            "openai:chat",
            &provider,
            &FormatContext::default().with_report_context(ctx.clone()),
        )
        .unwrap();
        let original =
            round7_custom_sdk_request(&client["choices"][0]["message"]["tool_calls"][0], &ctx);
        let owner = ctx[super::REASONING_CARRY_SCOPE_KEY].as_str().unwrap();
        let rules = json!([{"action":"set","path":"input","value":original["input"]}]);
        let headers = std::collections::BTreeMap::new();
        for (strict, owned, scope) in [
            (true, false, Some(owner)),
            (false, true, Some(owner)),
            (false, false, None),
            (false, false, Some("different-account")),
            (false, false, Some("different-provider")),
            (false, false, Some("different-user")),
        ] {
            let mut body = original.clone();
            assert!(!finalize_request_profile(
                RequestProfileContext {
                    format: "openai:responses",
                    source_format: Some("openai:chat"),
                    provider_type: "openai",
                    upstream_url: "https://api.openai.com/v1/responses",
                    strict,
                    body_rules: owned.then_some(&rules),
                    headers: &headers,
                    header_rules: None,
                    reasoning_carry_scope: scope,
                },
                &mut body
            )
            .unwrap());
            assert_eq!(body, original);
        }
        let mut canonical = crate::formats::registry::parse_response(
            "openai:responses",
            &provider,
            &FormatContext::default(),
        )
        .unwrap();
        let unchanged = canonical.clone();
        let mut strict_context = ctx.clone();
        strict_context["routing_execution_policy"] = json!({"strict_format_conversion":true});
        assert_eq!(
            super::carry_response(
                "openai:responses",
                "openai:chat",
                &mut canonical,
                &strict_context
            ),
            0
        );
        assert_eq!(canonical, unchanged);
    }

    #[test]
    fn round7_custom_explicit_reasoning_is_not_duplicated_or_reordered() {
        let ctx = round7_custom_context("round7-explicit");
        let provider = round7_custom_response();
        let client = convert_response(
            "openai:responses",
            "openai:chat",
            &provider,
            &FormatContext::default().with_report_context(ctx.clone()),
        )
        .unwrap();
        let original =
            round7_custom_sdk_request(&client["choices"][0]["message"]["tool_calls"][0], &ctx);
        let owner = ctx[super::REASONING_CARRY_SCOPE_KEY].as_str().unwrap();
        let mut earlier = original.clone();
        earlier["input"]
            .as_array_mut()
            .unwrap()
            .insert(0, provider["output"][0].clone());
        assert!(super::restore_carried_reasoning_in_responses_request(
            &mut earlier,
            owner
        ));
        round7_assert_custom_replayed(&earlier, &provider);
        let once = earlier.clone();
        assert!(!super::restore_carried_reasoning_in_responses_request(
            &mut earlier,
            owner
        ));
        assert_eq!(earlier, once);
        let mut later = original;
        later["input"]
            .as_array_mut()
            .unwrap()
            .push(provider["output"][0].clone());
        let unchanged = later.clone();
        assert!(!super::restore_carried_reasoning_in_responses_request(
            &mut later, owner
        ));
        assert_eq!(
            later, unchanged,
            "an explicit later reasoning turn must not be rebound"
        );
    }

    #[test]
    fn round7_custom_reasoning_arriving_after_visible_call_does_not_rebind_id() {
        let ctx = round7_custom_context("round7-late-reasoning");
        let provider = round7_custom_response();
        let call = round7_custom_sse_call(&ctx, &provider, true);
        assert_eq!(call["id"], "call-custom-native");
        let replayed = round7_custom_sdk_followup(&call, &ctx);
        assert!(!replayed["input"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item["type"] == "reasoning"));
    }

    #[test]
    fn round7_namespaced_custom_carry_preserves_native_items_and_separate_steps() {
        let ctx = round7_custom_context("round7-namespace-steps");
        let owner = ctx[super::REASONING_CARRY_SCOPE_KEY].as_str().unwrap();
        let mut provider = round7_custom_response();
        provider["output"][1]["namespace"] = json!("editing");
        let mut second_reasoning = provider["output"][0].clone();
        second_reasoning["id"] = json!("second-reasoning");
        second_reasoning["encrypted_content"] = json!("second-sealed-state");
        let mut second_call = provider["output"][1].clone();
        second_call["call_id"] = json!("second-custom-call");
        second_call["namespace"] = json!("deployment");
        second_call["input"] = json!("\"184467440737095516160\"\n");
        provider["output"]
            .as_array_mut()
            .unwrap()
            .extend([second_reasoning.clone(), second_call.clone()]);
        let mut canonical = crate::formats::registry::parse_response(
            "openai:responses",
            &provider,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(
            super::carry_response("openai:responses", "openai:chat", &mut canonical, &ctx),
            2
        );
        let carried = &canonical.extensions["aether"]["openai_responses_raw_output"];
        let mut first = provider["output"][1].clone();
        first["call_id"] = carried[1]["call_id"].clone();
        second_call["call_id"] = carried[3]["call_id"].clone();
        let mut request = json!({"input":[first,
            {"type":"custom_tool_call_output","call_id":carried[1]["call_id"],"output":"executed"},
            second_call,{"type":"custom_tool_call_output","call_id":carried[3]["call_id"],"output":"second"}
        ]});
        assert!(super::restore_carried_reasoning_in_responses_request(
            &mut request,
            owner
        ));
        assert_eq!(request["input"][0], provider["output"][0]);
        assert_eq!(request["input"][1], provider["output"][1]);
        assert_eq!(request["input"][2]["call_id"], "call-custom-native");
        assert_eq!(request["input"][3], second_reasoning);
        assert_eq!(request["input"][4], provider["output"][3]);
        assert_eq!(request["input"][5]["call_id"], "second-custom-call");
    }

    fn sdk_followup(client: &str, id: &str) -> Value {
        match client {
            "openai:chat" => json!({"model":"grok-test","messages":[
                {"role":"assistant","tool_calls":[{"id":id,"type":"function","function":{"name":"lookup","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":id,"content":"ok"}
            ]}),
            "claude:messages" => json!({"model":"grok-test","max_tokens":128,"messages":[
                {"role":"assistant","content":[{"type":"tool_use","id":id,"name":"lookup","input":{}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":id,"content":"ok"}]}
            ]}),
            _ => json!({"model":"grok-test","contents":[
                {"role":"model","parts":[{"functionCall":{"id":id,"name":"lookup","args":{}}}]},
                {"role":"user","parts":[{"functionResponse":{"id":id,"name":"lookup","response":{"result":"ok"}}}]}
            ]}),
        }
    }

    fn id_from_json(client: &str, value: &Value) -> String {
        match client {
            "openai:chat" => value.pointer("/choices/0/message/tool_calls/0/id"),
            "claude:messages" => value["content"]
                .as_array()
                .unwrap()
                .iter()
                .find(|block| block["type"] == "tool_use")
                .and_then(|block| block.get("id")),
            _ => value["candidates"][0]["content"]["parts"]
                .as_array()
                .unwrap()
                .iter()
                .find_map(|part| part.pointer("/functionCall/id")),
        }
        .and_then(Value::as_str)
        .unwrap()
        .to_string()
    }

    fn assert_replayed(client: &str, id: &str, ctx: &Value) {
        let mut converted = convert_request(
            client,
            "openai:responses",
            &sdk_followup(client, id),
            &FormatContext::default().with_report_context(ctx.clone()),
        )
        .unwrap();
        super::restore_carried_reasoning_in_responses_request(
            &mut converted,
            ctx[super::REASONING_CARRY_SCOPE_KEY].as_str().unwrap(),
        );
        let items = converted["input"].as_array().unwrap();
        let reasoning = items
            .iter()
            .position(|item| item["type"] == "reasoning")
            .expect("SDK-only tool IDs must recover the provider's preceding sealed reasoning");
        let call = items
            .iter()
            .position(|item| item["type"] == "function_call")
            .unwrap();
        assert!(reasoning < call);
        assert_eq!(items[reasoning], response()["output"][0]);
        assert_eq!(items[call]["call_id"], "call-native");
        assert!(
            items
                .iter()
                .any(|item| item["type"] == "function_call_output"
                    && item["call_id"] == "call-native")
        );
        assert_eq!(
            items
                .iter()
                .filter(|item| item["type"] == "reasoning")
                .count(),
            1
        );
        assert_eq!(
            items
                .iter()
                .filter(|item| item["type"] == "function_call")
                .count(),
            1
        );
        assert_eq!(items[call]["arguments"], "{}");
    }

    fn json_roundtrip(client: &str) {
        let ctx = context(client, "json");
        let converted = convert_response(
            "openai:responses",
            client,
            &response(),
            &FormatContext::default().with_report_context(ctx.clone()),
        )
        .unwrap();
        let id = id_from_json(client, &converted);
        assert!(super::reference(&id));
        assert!(id.len() <= 64);
        assert!(!id.contains("opaque-provider-state"));
        assert_replayed(client, &id, &ctx);
    }

    fn sse_roundtrip(client: &str) {
        let ctx = context(client, "sse");
        let mut matrix = StreamingStandardFormatMatrix::default();
        let mut bytes = Vec::new();
        for event in [
            json!({"type":"response.created","response":{"id":"response-carry","model":"grok-test","status":"in_progress","output":[]}}),
            json!({"type":"response.output_item.done","output_index":0,"item":response()["output"][0]}),
            json!({"type":"response.output_item.added","output_index":1,"item":response()["output"][1]}),
            json!({"type":"response.output_item.done","output_index":1,"item":response()["output"][1]}),
            json!({"type":"response.completed","response":response()}),
        ] {
            bytes.extend(
                matrix
                    .transform_event(&ctx, None, &event.to_string())
                    .unwrap(),
            );
        }
        bytes.extend(matrix.finish(&ctx).unwrap());
        let mut id = None;
        for record in parse_sse_events(&bytes).unwrap() {
            let Ok(value) = serde_json::from_str::<Value>(&record.data) else {
                continue;
            };
            let found = match client {
                "openai:chat" => value.pointer("/choices/0/delta/tool_calls/0/id"),
                "claude:messages" => value.pointer("/content_block/id"),
                _ => value.pointer("/candidates/0/content/parts/0/functionCall/id"),
            };
            if let Some(found) = found.and_then(Value::as_str) {
                id = Some(found.to_string());
            }
        }
        assert_replayed(client, &id.expect("tool call emitted"), &ctx);
    }

    #[test]
    fn sealed_reasoning_survives_sdk_only_tool_ids_chat_json() {
        json_roundtrip("openai:chat");
    }
    #[test]
    fn sealed_reasoning_survives_sdk_only_tool_ids_claude_json() {
        json_roundtrip("claude:messages");
    }
    #[test]
    fn sealed_reasoning_survives_sdk_only_tool_ids_gemini_json() {
        json_roundtrip("gemini:generate_content");
    }
    #[test]
    fn sealed_reasoning_survives_sdk_only_tool_ids_chat_sse() {
        sse_roundtrip("openai:chat");
    }
    #[test]
    fn sealed_reasoning_survives_sdk_only_tool_ids_claude_sse() {
        sse_roundtrip("claude:messages");
    }
    #[test]
    fn sealed_reasoning_survives_sdk_only_tool_ids_gemini_sse() {
        sse_roundtrip("gemini:generate_content");
    }

    #[test]
    fn sealed_reasoning_carry_scopes_cache_misses_and_explicit_history_are_safe() {
        let ctx = context("openai:chat", "isolation");
        let converted = convert_response(
            "openai:responses",
            "openai:chat",
            &response(),
            &FormatContext::default().with_report_context(ctx.clone()),
        )
        .unwrap();
        let id = id_from_json("openai:chat", &converted);
        let body = convert_request(
            "openai:chat",
            "openai:responses",
            &sdk_followup("openai:chat", &id),
            &FormatContext::default(),
        )
        .unwrap();
        for owner in [
            "",
            "different-user",
            "different-provider",
            "different-account",
        ] {
            let mut attempt = body.clone();
            assert!(!super::restore_carried_reasoning_in_responses_request(
                &mut attempt,
                owner
            ));
            assert_eq!(attempt, body);
        }
        let owner = ctx[super::REASONING_CARRY_SCOPE_KEY].as_str().unwrap();
        let mut explicit = body.clone();
        explicit["input"]
            .as_array_mut()
            .unwrap()
            .insert(0, response()["output"][0].clone());
        assert!(super::restore_carried_reasoning_in_responses_request(
            &mut explicit,
            owner
        ));
        assert_eq!(
            explicit["input"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|item| item["type"] == "reasoning")
                .count(),
            1
        );
        let once = explicit.clone();
        assert!(!super::restore_carried_reasoning_in_responses_request(
            &mut explicit,
            owner
        ));
        assert_eq!(explicit, once);
        for missing in [
            "call_aer1_00000000000000000000000000000000",
            "call_aer1_truncated",
        ] {
            let mut attempt = convert_request(
                "openai:chat",
                "openai:responses",
                &sdk_followup("openai:chat", missing),
                &FormatContext::default(),
            )
            .unwrap();
            let original = attempt.clone();
            assert!(!super::restore_carried_reasoning_in_responses_request(
                &mut attempt,
                owner
            ));
            assert_eq!(attempt, original);
        }
    }

    #[test]
    fn sealed_reasoning_carry_does_not_rebind_explicit_later_history_to_an_earlier_call() {
        let ctx = context("openai:chat", "late-explicit-history");
        let converted = convert_response(
            "openai:responses",
            "openai:chat",
            &response(),
            &FormatContext::default().with_report_context(ctx.clone()),
        )
        .unwrap();
        let id = id_from_json("openai:chat", &converted);
        let mut body = convert_request(
            "openai:chat",
            "openai:responses",
            &sdk_followup("openai:chat", &id),
            &FormatContext::default(),
        )
        .unwrap();
        body["input"]
            .as_array_mut()
            .unwrap()
            .push(response()["output"][0].clone());
        let original = body.clone();
        assert!(!super::restore_carried_reasoning_in_responses_request(
            &mut body,
            ctx[super::REASONING_CARRY_SCOPE_KEY].as_str().unwrap()
        ));
        assert_eq!(
            body, original,
            "explicit later reasoning must not be moved to another tool turn"
        );
    }

    #[test]
    fn sealed_reasoning_carry_is_opt_in_bounded_and_excludes_signature_carriers() {
        let mut response = response();
        let ctx = context("openai:chat", "gates");
        let mut canonical = crate::formats::registry::parse_response(
            "openai:responses",
            &response,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(
            super::carry_response("openai:responses", "openai:responses", &mut canonical, &ctx),
            0
        );
        assert_eq!(
            super::carry_response(
                "openai:responses",
                "openai:chat",
                &mut canonical,
                &json!({})
            ),
            0
        );
        let mut strict = ctx.clone();
        strict["routing_execution_policy"] = json!({"strict_format_conversion":true});
        assert_eq!(
            super::carry_response("openai:responses", "openai:chat", &mut canonical, &strict),
            0
        );
        for opaque in [
            String::new(),
            "x".repeat(super::MAX_CARRY_BYTES + 1),
            crate::formats::openai::responses::encode_gemini_tool_signature_carrier(
                "native-gemini-signature",
            )
            .unwrap(),
        ] {
            response["output"][0]["encrypted_content"] = json!(opaque);
            let mut canonical = crate::formats::registry::parse_response(
                "openai:responses",
                &response,
                &FormatContext::default(),
            )
            .unwrap();
            assert_eq!(
                super::carry_response("openai:responses", "openai:chat", &mut canonical, &ctx),
                0
            );
        }
    }

    #[test]
    fn sealed_reasoning_carry_does_not_duplicate_added_done_or_completed_snapshots() {
        let ctx = context("openai:chat", "snapshots");
        let mut state = super::ReasoningCarryState::default();
        let mut initial = response()["output"][0].clone();
        initial["status"] = json!("in_progress");
        state.observe_event(
            &json!({"type":"response.output_item.added","item":initial}),
            &ctx,
        );
        state.observe_event(
            &json!({"type":"response.output_item.done","item":response()["output"][0]}),
            &ctx,
        );
        state.observe_event(
            &json!({"type":"response.output_item.added","item":response()["output"][1]}),
            &ctx,
        );
        state.observe_event(
            &json!({"type":"response.completed","response":response()}),
            &ctx,
        );
        let id = state.calls.get("call-native").unwrap();
        assert_replayed("openai:chat", id, &ctx);
    }

    #[test]
    fn sealed_reasoning_carry_keeps_multiple_tool_steps_separate_and_never_carries_a_partial_step()
    {
        let ctx = context("openai:chat", "two-steps");
        let owner = ctx[super::REASONING_CARRY_SCOPE_KEY].as_str().unwrap();
        let mut state = super::ReasoningCarryState::default();
        let mut reasoning = response()["output"][0].clone();
        let mut call = response()["output"][1].clone();
        state.observe_item(&reasoning, owner);
        state.observe_item(&call, owner);
        reasoning["id"] = json!("reason-second");
        reasoning["encrypted_content"] = json!("opaque-second-step");
        call["call_id"] = json!("call-second");
        state.observe_item(&reasoning, owner);
        state.observe_item(&call, owner);
        let mut body = json!({"input":[
            {"type":"function_call","call_id":state.calls["call-native"],"name":"lookup","arguments":"{}"},
            {"type":"function_call_output","call_id":state.calls["call-native"],"output":"one"},
            {"type":"function_call","call_id":state.calls["call-second"],"name":"lookup","arguments":"{}"},
            {"type":"function_call_output","call_id":state.calls["call-second"],"output":"two"}
        ]});
        assert!(super::restore_carried_reasoning_in_responses_request(
            &mut body, owner
        ));
        assert_eq!(
            body["input"][0]["encrypted_content"],
            "opaque-provider-state"
        );
        assert_eq!(body["input"][3]["encrypted_content"], "opaque-second-step");
        let mut bounded = super::ReasoningCarryState::default();
        bounded.observe_item(&response()["output"][0], owner);
        reasoning["encrypted_content"] = json!("x".repeat(super::MAX_CARRY_BYTES + 1));
        bounded.observe_item(&reasoning, owner);
        bounded.observe_item(&call, owner);
        assert!(
            bounded.calls.is_empty(),
            "an oversized reasoning chain must not be partially carried"
        );
        assert!(bounded.pending.is_empty());
    }

    #[test]
    fn sealed_reasoning_survives_json_to_sse_bridge_for_all_standard_clients() {
        for client in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            let ctx = context(client, "json-sse");
            let result =
                crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream(
                    &response(),
                    "openai:responses",
                    client,
                    Some(&ctx),
                )
                .unwrap()
                .unwrap();
            assert!(
                result.response_history_record.is_none(),
                "carry entries must never be persisted"
            );
            let id = parse_sse_events(&result.sse_body)
                .unwrap()
                .into_iter()
                .filter_map(|record| serde_json::from_str::<Value>(&record.data).ok())
                .find_map(|value| {
                    match client {
                        "openai:chat" => value.pointer("/choices/0/delta/tool_calls/0/id"),
                        "claude:messages" => value.pointer("/content_block/id"),
                        _ => value.pointer("/candidates/0/content/parts/0/functionCall/id"),
                    }
                    .and_then(Value::as_str)
                    .map(str::to_string)
                })
                .unwrap();
            assert_replayed(client, &id, &ctx);
        }
    }
}

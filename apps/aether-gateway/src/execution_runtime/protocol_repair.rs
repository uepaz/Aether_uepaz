//! Prepare a new exact request after an explicit, pre-commit protocol refusal.
//! Authentication, routing and user rules are not re-run here.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use crate::ai_serving::api::provider_compat::request_repair::{
    apply_request_repair, apply_request_repair_with_context, repair_refused_request_with_context,
    repair_refused_stream_request_with_context, RepairedRequest, RequestRepair,
    MAX_REQUEST_REPAIR_ACTIONS,
};
use crate::ai_serving::api::provider_compat::thinking_history::{
    first_rejected_thinking, rejected_thinking_keys, MAX_REJECTED_THINKING_KEYS,
};
use aether_ai_serving::AiPreparedRequestRepair;
use aether_contracts::{ExecutionPlan, RequestBody};
use axum::body::Body;
use base64::{engine::general_purpose::STANDARD, Engine};
use http::Response;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const MAX_REPAIR_BODY_BYTES: usize = 64 * 1024 * 1024;

const REACQUIRE_LEASE: &str = "protocol_repair_reacquire_pool_lease";
// Internal pending evidence; usage metadata projection intentionally omits it.
const REJECTED_THINKING_KEYS: &str = "protocol_repair_rejected_thinking_keys";

pub(crate) fn needs_repair_lease(context: Option<&Value>) -> bool {
    context
        .and_then(|c| c.get(REACQUIRE_LEASE))
        .and_then(Value::as_bool)
        == Some(true)
}

pub(crate) struct RepairLeaseGuard {
    runtime: std::sync::Arc<aether_runtime_state::RuntimeState>,
    lease: Option<aether_runtime_state::RuntimeLockLease>,
}

impl RepairLeaseGuard {
    /// The streaming finalizer now owns the lease through its report context.
    pub(crate) fn handoff(&mut self) {
        self.lease = None;
    }
}

impl Drop for RepairLeaseGuard {
    fn drop(&mut self) {
        let Some(lease) = self.lease.take() else {
            return;
        };
        let runtime = self.runtime.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                if let Err(error) = runtime.lock_release(&lease).await {
                    tracing::warn!(%error, "failed to release protocol repair pool lease");
                }
            });
        }
    }
}

/// Acquire only when the next repaired attempt actually starts. A pending,
/// skipped or cancelled retry therefore owns no abandoned pool-key lease.
pub(crate) async fn acquire_repair_lease(
    state: &crate::state::AppState,
    context: &mut Option<Value>,
) -> Result<Option<RepairLeaseGuard>, crate::error::GatewayError> {
    let metadata = crate::orchestration::local_execution_candidate_metadata_from_report_context(
        context.as_ref(),
    );
    let Some(previous) = metadata.pool_key_lease else {
        return Ok(None);
    };
    let lease = state
        .runtime_state
        .lock_try_acquire(
            &previous.key,
            &previous.owner,
            Duration::from_millis(previous.ttl_ms),
        )
        .await
        .map_err(|error| crate::error::GatewayError::Internal(error.to_string()))?;
    let Some(lease) = lease else {
        return Ok(None);
    };
    let guard = RepairLeaseGuard {
        runtime: state.runtime_state.clone(),
        lease: Some(lease.clone()),
    };
    let Some(report) = context.as_mut().and_then(Value::as_object_mut) else {
        return Ok(None);
    };
    crate::orchestration::insert_pool_key_lease_report_context_fields(report, Some(&lease));
    report.remove(REACQUIRE_LEASE);
    Ok(Some(guard))
}

const CAPABILITY_TTL: Duration = Duration::from_secs(3600);
const MAX_CAPABILITIES: usize = 4096;
#[derive(Clone)]
struct VerifiedRepairs {
    rules: Vec<RequestRepair>,
    verified_at: Instant,
}
#[derive(Default)]
struct RepairCache {
    entries: HashMap<[u8; 32], VerifiedRepairs>,
}
impl RepairCache {
    fn get(&mut self, key: &[u8; 32], now: Instant) -> Option<Vec<RequestRepair>> {
        let value = self.entries.get(key)?;
        if now.saturating_duration_since(value.verified_at) >= CAPABILITY_TTL {
            self.entries.remove(key);
            return None;
        }
        Some(value.rules.clone())
    }
    fn insert(&mut self, key: [u8; 32], rules: Vec<RequestRepair>, now: Instant) {
        self.entries
            .retain(|_, value| now.saturating_duration_since(value.verified_at) < CAPABILITY_TTL);
        let mut combined = self
            .entries
            .get(&key)
            .map(|entry| entry.rules.clone())
            .unwrap_or_default();
        for rule in rules {
            combined.retain(|old| old.budget_identity() != rule.budget_identity());
            combined.push(rule);
        }
        if combined.len() > MAX_REQUEST_REPAIR_ACTIONS {
            let excess = combined.len() - MAX_REQUEST_REPAIR_ACTIONS;
            combined.drain(..excess);
        }
        if self.entries.len() >= MAX_CAPABILITIES && !self.entries.contains_key(&key) {
            if let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, value)| value.verified_at)
                .map(|(key, _)| *key)
            {
                self.entries.remove(&oldest);
            }
        }
        self.entries.insert(
            key,
            VerifiedRepairs {
                rules: combined,
                verified_at: now,
            },
        );
    }
}
static VERIFIED_REPAIRS: LazyLock<Mutex<RepairCache>> =
    LazyLock::new(|| Mutex::new(RepairCache::default()));

const MAX_THINKING_OWNERS: usize = 256;
#[derive(Clone)]
struct VerifiedThinkingRejections {
    keys: BTreeSet<String>,
    verified_at: Instant,
}
#[derive(Default)]
struct ThinkingRejectionCache {
    entries: HashMap<[u8; 32], VerifiedThinkingRejections>,
}
impl ThinkingRejectionCache {
    fn get(&mut self, owner: &[u8; 32], now: Instant) -> Option<BTreeSet<String>> {
        let entry = self.entries.get(owner)?;
        if now.saturating_duration_since(entry.verified_at) >= CAPABILITY_TTL {
            self.entries.remove(owner);
            return None;
        }
        Some(entry.keys.clone())
    }

    fn insert(&mut self, owner: [u8; 32], keys: BTreeSet<String>, now: Instant) {
        if keys.is_empty() {
            return;
        }
        self.entries
            .retain(|_, entry| now.saturating_duration_since(entry.verified_at) < CAPABILITY_TTL);
        let mut combined: BTreeSet<_> = keys.into_iter().take(MAX_REJECTED_THINKING_KEYS).collect();
        if let Some(previous) = self.entries.get(&owner) {
            for key in &previous.keys {
                if combined.len() >= MAX_REJECTED_THINKING_KEYS {
                    break;
                }
                combined.insert(key.clone());
            }
        }
        if self.entries.len() >= MAX_THINKING_OWNERS && !self.entries.contains_key(&owner) {
            if let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.verified_at)
                .map(|(key, _)| *key)
            {
                self.entries.remove(&oldest);
            }
        }
        self.entries.insert(
            owner,
            VerifiedThinkingRejections {
                keys: combined,
                verified_at: now,
            },
        );
    }
}
static VERIFIED_THINKING_REJECTIONS: LazyLock<Mutex<ThinkingRejectionCache>> =
    LazyLock::new(|| Mutex::new(ThinkingRejectionCache::default()));

fn capability_key(plan: &ExecutionPlan, context: Option<&Value>) -> [u8; 32] {
    capability_key_with_model(plan, context, plan.model_name.as_deref())
}

fn thinking_owner_key(plan: &ExecutionPlan, context: Option<&Value>) -> [u8; 32] {
    // A rejected signature belongs to the provider/account, not its model alias.
    // Credentials, endpoint and administrator configuration remain isolated.
    capability_key_with_model(plan, context, None)
}

fn capability_key_with_model(
    plan: &ExecutionPlan,
    context: Option<&Value>,
    model: Option<&str>,
) -> [u8; 32] {
    // Include credentials and configuration only as a digest; do not retain
    // prompts, signatures, tool arguments or raw credentials in this cache.
    let headers: BTreeMap<_, _> = plan
        .headers
        .iter()
        .filter(|(key, _)| {
            !matches!(
                key.to_ascii_lowercase().as_str(),
                "content-type"
                    | "content-encoding"
                    | "content-length"
                    | "accept"
                    | "transfer-encoding"
                    | "x-request-id"
                    | "x-trace-id"
                    | "x-correlation-id"
                    | "traceparent"
                    | "tracestate"
                    | "baggage"
            )
        })
        .collect();
    let identity = json!([
        plan.provider_id,
        plan.endpoint_id,
        plan.key_id,
        plan.url,
        plan.provider_api_format,
        model,
        headers,
        context.and_then(|c| c.get("body_rules")),
        context.and_then(|c| c.get("header_rules"))
    ]);
    Sha256::digest(identity.to_string().as_bytes()).into()
}

pub(crate) fn remember_successful_repairs(plan: &ExecutionPlan, context: Option<&Value>) {
    let Some(actions) = context
        .and_then(|c| c.pointer("/protocol_adaptation/repairs"))
        .and_then(Value::as_array)
    else {
        return;
    };
    let mut rules = Vec::new();
    let mut has_thinking_rejection = false;
    for action in actions.iter().take(MAX_REQUEST_REPAIR_ACTIONS) {
        if let Some(rule) = action
            .get("rule")
            .and_then(|r| serde_json::from_value::<RequestRepair>(r.clone()).ok())
        {
            if matches!(rule, RequestRepair::DropRejectedThinking { .. }) {
                has_thinking_rejection = true;
            } else if matches!(
                rule,
                RequestRepair::DropRejectedMessageReasoning { .. }
                    | RequestRepair::RemoveReasoningDetailStreamIndex { .. }
                    | RequestRepair::DropForeignEncryptedContent
                    | RequestRepair::DropEncryptedContent
            ) {
                // An index identifies this refused history only, not a field
                // capability of every assistant message in later requests.
                continue;
            } else if rule.is_valid() && !rules.contains(&rule) {
                rules.push(rule);
            }
        }
    }
    if let Some(context) = context {
        crate::ai_serving::api::provider_compat::encrypted_history::remember_success(context);
    }
    if has_thinking_rejection && plan.provider_api_format == "claude:messages" {
        let keys = context
            .and_then(|context| context.get(REJECTED_THINKING_KEYS))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|key| key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .take(MAX_REJECTED_THINKING_KEYS)
            .map(ToOwned::to_owned)
            .collect();
        if let Ok(mut cache) = VERIFIED_THINKING_REJECTIONS.lock() {
            cache.insert(thinking_owner_key(plan, context), keys, Instant::now());
        }
    }
    if rules.is_empty() {
        return;
    }
    if let Ok(mut cache) = VERIFIED_REPAIRS.lock() {
        cache.insert(capability_key(plan, context), rules, Instant::now());
    }
}

pub(crate) fn remember_successful_sync_repairs(
    plan: &ExecutionPlan,
    payload: &aether_usage_runtime::GatewaySyncReportRequest,
) {
    if !(200..300).contains(&payload.status_code) {
        return;
    }
    let (format, body) = if let Some(body) = payload.client_body_json.as_ref() {
        (plan.client_api_format.as_str(), body)
    } else if let Some(body) = payload.body_json.as_ref() {
        (plan.provider_api_format.as_str(), body)
    } else {
        // Raw or unobserved HTTP 200 is not evidence of a working repair.
        return;
    };
    if crate::ai_serving::api::parse_ai_format_response(
        format,
        body,
        &crate::ai_serving::api::FormatContext::default(),
    )
    .is_ok()
    {
        remember_successful_repairs(plan, payload.report_context.as_ref());
    }
}

pub(crate) fn remember_successful_stream_repairs(
    plan: &ExecutionPlan,
    payload: &aether_usage_runtime::GatewayStreamReportRequest,
) {
    if (200..300).contains(&payload.status_code)
        && payload.terminal_summary.as_ref().is_some_and(|summary| {
            summary.observed_finish
                && !summary.observation_failed()
                && !summary.has_execution_error()
        })
    {
        remember_successful_repairs(plan, payload.report_context.as_ref());
    }
}

/// Apply only previously successful repairs, before the attempt is admitted.
/// The same final-body rebuilding and administrator-rule checks still apply.
pub(crate) fn apply_verified_repairs(plan: &mut ExecutionPlan, context: &mut Option<Value>) {
    // An exact retry already reflects fresher evidence than the learned cache.
    // Reapplying an older token-field preference here would undo the repair.
    if context
        .as_ref()
        .and_then(|c| c.pointer("/protocol_adaptation/repairs"))
        .and_then(Value::as_array)
        .is_some_and(|actions| {
            actions
                .iter()
                .any(|action| action.get("source").and_then(Value::as_str) == Some("refusal"))
        })
    {
        return;
    }
    let key = capability_key(plan, context.as_ref());
    let rules = VERIFIED_REPAIRS
        .lock()
        .ok()
        .and_then(|mut cache| cache.get(&key, Instant::now()))
        .unwrap_or_default();
    let strict = context
        .as_ref()
        .and_then(|c| c.pointer("/routing_execution_policy/strict_format_conversion"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !strict && plan.provider_api_format == "openai:responses" {
        if let (Some(original), Some(report)) = (prepared_json(plan), context.as_ref()) {
            if let Some(body) =
                crate::ai_serving::api::provider_compat::encrypted_history::remove_known_rejected(
                    &original, report,
                )
            {
                if let Some(prepared) = finish_preparation(
                    plan,
                    context.as_ref(),
                    &original,
                    RepairedRequest {
                        rule: RequestRepair::DropForeignEncryptedContent,
                        body,
                    },
                    None,
                    false,
                ) {
                    *plan = *prepared.plan;
                    *context = prepared.report_context;
                }
            }
        }
    }
    for rule in rules {
        if matches!(
            rule,
            RequestRepair::DropRejectedThinking { .. }
                | RequestRepair::DropRejectedMessageReasoning { .. }
                | RequestRepair::RemoveReasoningDetailStreamIndex { .. }
                | RequestRepair::DropForeignEncryptedContent
                | RequestRepair::DropEncryptedContent
        ) || (strict && rule.is_lossy())
        {
            continue;
        }
        let Some(original) = prepared_json(plan) else {
            return;
        };
        let Some(body) = apply_request_repair_with_context(
            &plan.provider_api_format,
            &original,
            rule.clone(),
            context.as_ref(),
        ) else {
            continue;
        };
        let Some(prepared) = finish_preparation(
            plan,
            context.as_ref(),
            &original,
            RepairedRequest { rule, body },
            None,
            false,
        ) else {
            continue;
        };
        *plan = *prepared.plan;
        *context = prepared.report_context;
    }
    if strict || plan.provider_api_format != "claude:messages" {
        return;
    }
    let owner = thinking_owner_key(plan, context.as_ref());
    let Some(keys) = VERIFIED_THINKING_REJECTIONS
        .lock()
        .ok()
        .and_then(|mut cache| cache.get(&owner, Instant::now()))
    else {
        return;
    };
    let Some(original) = prepared_json(plan) else {
        return;
    };
    let Some((message_index, block_index)) = first_rejected_thinking(&original, &keys) else {
        return;
    };
    let rule = RequestRepair::DropRejectedThinking {
        message_index,
        block_index,
    };
    let Some(body) = apply_request_repair(&plan.provider_api_format, &original, rule.clone())
    else {
        return;
    };
    if let Some(prepared) = finish_preparation(
        plan,
        context.as_ref(),
        &original,
        RepairedRequest { rule, body },
        None,
        false,
    ) {
        *plan = *prepared.plan;
        *context = prepared.report_context;
    }
}

pub(crate) fn repair_outcome(
    response: Option<Response<Body>>,
    scope: aether_ai_serving::AiAttemptRetryScope,
    fallback_response: Option<Response<Body>>,
) -> aether_ai_serving::AiAttemptExecutionOutcome<Response<Body>> {
    use aether_ai_serving::AiAttemptExecutionOutcome;
    match response {
        Some(mut response) => match response
            .extensions_mut()
            .remove::<AiPreparedRequestRepair>()
        {
            Some(prepared) => AiAttemptExecutionOutcome::Repair {
                prepared,
                fallback_response: Some(response),
            },
            None => AiAttemptExecutionOutcome::Responded(response),
        },
        None => AiAttemptExecutionOutcome::Retry {
            scope,
            fallback_response,
        },
    }
}

pub(crate) fn prepare_refused_plan(
    plan: &ExecutionPlan,
    context: Option<&Value>,
    status: u16,
    error: Option<&str>,
) -> Option<AiPreparedRequestRepair> {
    prepare_refused_plan_inner(plan, context, status, error, false)
}

pub(crate) fn prepare_refused_stream_plan(
    plan: &ExecutionPlan,
    context: Option<&Value>,
    status: u16,
    error: Option<&str>,
) -> Option<AiPreparedRequestRepair> {
    prepare_refused_plan_inner(plan, context, status, error, true)
}

fn prepare_refused_plan_inner(
    plan: &ExecutionPlan,
    context: Option<&Value>,
    status: u16,
    error: Option<&str>,
    stream_error: bool,
) -> Option<AiPreparedRequestRepair> {
    if plan
        .url
        .split('?')
        .next()
        .is_some_and(|url| url.ends_with("/count_tokens"))
    {
        return None;
    }
    let strict = context
        .and_then(|c| c.pointer("/routing_execution_policy/strict_format_conversion"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let original = prepared_json(plan)?;
    // Proprietary envelopes are not ordinary protocol bodies. Rebuilding those
    // needs the provider's projector, not a best-effort edit of an arbitrary object.
    let request = match plan.provider_api_format.as_str() {
        "openai:chat" | "claude:messages" if original.get("messages").is_some() => &original,
        "openai:responses" if original.get("input").is_some() => &original,
        "gemini:generate_content" if original.get("contents").is_some() => &original,
        _ => return None,
    };
    let repair = if stream_error {
        repair_refused_stream_request_with_context
    } else {
        repair_refused_request_with_context
    };
    let repaired = repair(
        &plan.provider_api_format,
        request,
        status,
        error?,
        strict,
        context,
    )?;
    finish_preparation(plan, context, request, repaired, Some(status), true)
}

fn finish_preparation(
    plan: &ExecutionPlan,
    context: Option<&Value>,
    original: &Value,
    repaired: RepairedRequest,
    status: Option<u16>,
    new_attempt: bool,
) -> Option<AiPreparedRequestRepair> {
    // Body-bound authentication needs its provider signer to prepare a new
    // request. A generic JSON repair must not reuse a signature of old bytes.
    if plan.headers.iter().any(|(name, value)| {
        matches!(
            name.to_ascii_lowercase().as_str(),
            "content-md5"
                | "digest"
                | "content-digest"
                | "signature"
                | "signature-input"
                | "x-amz-content-sha256"
        ) || (name.eq_ignore_ascii_case("authorization") && value.starts_with("AWS4-"))
    }) {
        return None;
    }
    let mut paths = Vec::new();
    changed_paths(original, &repaired.body, "", &mut paths);
    let body_rules = context.and_then(|c| c.get("body_rules"));
    let managed_roots: &[&str] = match repaired.rule {
        RequestRepair::CustomToolsAsFunctions => &["tools", "input", "messages", "tool_choice"],
        RequestRepair::ClaudeDeferredToolsAsDirect => &["tools", "messages"],
        RequestRepair::OmitGoogleThoughtSignatures => &["messages"],
        RequestRepair::DropForeignEncryptedContent | RequestRepair::DropEncryptedContent => {
            &["input"]
        }
        RequestRepair::UseMinimumReasoningEffort { .. } => {
            match plan.provider_api_format.as_str() {
                "openai:chat" => &["reasoning_effort"],
                "openai:responses" => &["reasoning"],
                "claude:messages" => &["output_config"],
                "gemini:generate_content" => &["generationConfig.thinkingConfig"],
                _ => &[],
            }
        }
        _ => &[],
    };
    if managed_roots.iter().any(|path| {
        crate::ai_serving::api::provider_compat::proxy::rules::body_rules_handle_subtree(
            body_rules, path,
        )
    }) {
        return None;
    }
    let owned_path = match &repaired.rule {
        RequestRepair::DropRefusedRootField { field } => Some(field.clone()),
        RequestRepair::DropRejectedMessageReasoning {
            message_index,
            field,
        } => Some(format!("messages[{message_index}].{field}")),
        RequestRepair::RemoveReasoningDetailStreamIndex {
            message_index,
            entry_index,
        } => Some(format!(
            "messages[{message_index}].reasoning_details[{entry_index}].index"
        )),
        RequestRepair::ContinueAfterAssistant => Some(
            match plan.provider_api_format.as_str() {
                "openai:responses" => "input",
                "gemini:generate_content" => "contents",
                _ => "messages",
            }
            .into(),
        ),
        _ => None,
    };
    if owned_path.as_ref().is_some_and(|path| {
        crate::ai_serving::api::provider_compat::proxy::rules::body_rules_handle_subtree(
            body_rules, path,
        )
    }) {
        return None;
    }
    let mut pointer_changes = Vec::new();
    changed_json_pointers(original, &repaired.body, "", &mut pointer_changes);
    if repaired.rule == RequestRepair::ContinueAfterAssistant {
        // The operator may have supplied the tail without changing its value.
        pointer_changes.push(format!("/{}", owned_path.as_deref()?));
    }
    if routing_patch_blocks_repair(
        context,
        &pointer_changes,
        repaired.rule == RequestRepair::RequireStream,
    ) {
        return None;
    }
    // Administrator edits can replace a mark with an identical value. A wire
    // shape alone cannot prove ownership after such an edit, so cache policy
    // stays with the administrator for every affected protocol subtree.
    if repaired.rule == RequestRepair::ClaudeCacheTtlAsDefault
        && context.and_then(Value::as_object).is_some_and(
            crate::ai_serving::api::provider_compat::prompt_cache::cache_policy_is_managed,
        )
    {
        return None;
    }
    if matches!(
        repaired.rule,
        RequestRepair::ReplayToolThinking | RequestRepair::DropRejectedThinking { .. }
    ) && crate::ai_serving::api::provider_compat::proxy::rules::body_rules_handle_subtree(
        body_rules, "messages",
    ) {
        return None;
    }
    if paths
        .iter()
        .any(|path| aether_provider_transport::body_rules_handle_path(body_rules, path))
    {
        return None;
    }
    // A fixed encoded-body/header rule cannot silently be bypassed.
    if context
        .and_then(|c| c.get("header_rules"))
        .and_then(Value::as_array)
        .is_some_and(|rules| {
            rules.iter().any(|r| {
                r.get("enabled").and_then(Value::as_bool) != Some(false)
                    && ["name", "key", "from", "to"]
                        .iter()
                        .filter_map(|field| r.get(*field).and_then(Value::as_str).map(str::trim))
                        .any(|key| {
                            matches!(
                                key.to_ascii_lowercase().as_str(),
                                "content-length"
                                    | "content-encoding"
                                    | "content-type"
                                    | "transfer-encoding"
                            ) || (repaired.rule == RequestRepair::RequireStream
                                && key.eq_ignore_ascii_case("accept"))
                        })
            })
        })
    {
        return None;
    }

    let mut next = plan.clone();
    if new_attempt {
        next.candidate_id = Some(uuid::Uuid::now_v7().to_string());
    }
    let removed_encrypted_keys = if matches!(
        repaired.rule,
        RequestRepair::DropForeignEncryptedContent | RequestRepair::DropEncryptedContent
    ) {
        crate::ai_serving::api::provider_compat::encrypted_history::removed_keys(
            original,
            &repaired.body,
        )
    } else {
        BTreeSet::new()
    };
    next.body = RequestBody::from_json(repaired.body);
    // The HTTP sender serializes the new JSON and derives its length. Never
    // leave an old raw body/ref or compressed-body headers ahead of the repair.
    next.content_encoding = None;
    next.content_type = Some("application/json".into());
    next.headers.retain(|name, _| {
        !matches!(
            name.to_ascii_lowercase().as_str(),
            "content-length" | "content-encoding" | "content-type" | "transfer-encoding"
        )
    });
    next.headers
        .insert("content-type".into(), "application/json".into());
    if repaired.rule == RequestRepair::RequireStream {
        next.stream = true;
        next.headers
            .retain(|name, _| !name.eq_ignore_ascii_case("accept"));
        next.headers
            .insert("accept".into(), "text/event-stream".into());
    }
    let mut report = context.cloned().unwrap_or_else(|| json!({}));
    let report = report.as_object_mut()?;
    if !removed_encrypted_keys.is_empty() {
        use crate::ai_serving::api::provider_compat::encrypted_history::{
            MAX_REQUEST_SEALS, REJECTED_ENCRYPTED_KEYS,
        };
        let mut keys = removed_encrypted_keys;
        if let Some(previous) = report
            .get(REJECTED_ENCRYPTED_KEYS)
            .and_then(Value::as_array)
        {
            for key in previous.iter().filter_map(Value::as_str) {
                if keys.len() >= MAX_REQUEST_SEALS {
                    break;
                }
                if key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    keys.insert(key.into());
                }
            }
        }
        report.insert(REJECTED_ENCRYPTED_KEYS.into(), json!(keys));
    }
    if let RequestRepair::DropRejectedThinking {
        message_index,
        block_index,
    } = &repaired.rule
    {
        let mut keys: BTreeSet<_> = rejected_thinking_keys(original, *message_index, *block_index)
            .into_iter()
            .collect();
        if let Some(previous) = report.get(REJECTED_THINKING_KEYS).and_then(Value::as_array) {
            for key in previous.iter().filter_map(Value::as_str) {
                if keys.len() >= MAX_REJECTED_THINKING_KEYS {
                    break;
                }
                if key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                    keys.insert(key.to_string());
                }
            }
        }
        if !keys.is_empty() {
            report.insert(REJECTED_THINKING_KEYS.into(), json!(keys));
        }
    }
    if new_attempt
        && crate::orchestration::local_execution_candidate_metadata_from_report_context(context)
            .pool_key_lease
            .is_some()
    {
        report.insert(REACQUIRE_LEASE.into(), Value::Bool(true));
    }
    report.insert("candidate_id".into(), json!(next.candidate_id));
    report.insert(
        crate::ai_serving::api::UPSTREAM_IS_STREAM_KEY.into(),
        json!(next.stream),
    );
    let adaptation = report
        .entry("protocol_adaptation")
        .or_insert_with(|| json!({"schema_version":1}));
    let adaptation = adaptation.as_object_mut()?;
    let actions = adaptation
        .entry("repairs")
        .or_insert_with(|| json!([]))
        .as_array_mut()?;
    // Defensive bound for externally supplied/legacy contexts; the coordinator
    // additionally limits each repair category across all candidates.
    if actions.len() >= MAX_REQUEST_REPAIR_ACTIONS {
        return None;
    }
    actions.push(json!({
        "rule": repaired.rule,
        "budget_key": repaired.rule.budget_key(),
        "lossy": repaired.rule.is_lossy(),
        "status_code": status,
        "source": if new_attempt { "refusal" } else { "learned" },
        "parent_attempt_id": plan.candidate_id,
        "wire_attempt_id": next.candidate_id
    }));
    Some(AiPreparedRequestRepair {
        rule: repaired.rule,
        continue_failover: false,
        fallback_retry_scope: aether_ai_serving::AiAttemptRetryScope::Candidate,
        plan: Box::new(next),
        report_context: Some(Value::Object(report.clone())),
    })
}

fn routing_patch_blocks_repair(
    context: Option<&Value>,
    changes: &[String],
    changes_accept: bool,
) -> bool {
    let Some(context) = context else { return false };
    [
        context.get("routing_provider_request_patch_summary"),
        context.pointer("/routing_trace/provider_request_patch_summary"),
    ]
    .into_iter()
    .flatten()
    .any(|summary| {
        let body_managed = summary.get("body_paths").is_some_and(|paths| {
            let Some(paths) = paths.as_array() else {
                return true;
            };
            paths.iter().any(|path| {
                let Some(path) = path.as_str() else {
                    return true;
                };
                if !path.is_empty() && !path.starts_with('/') {
                    return true;
                }
                changes
                    .iter()
                    .any(|change| pointer_paths_overlap(path, change))
            })
        });
        let headers_managed = summary.get("header_names").is_some_and(|names| {
            let Some(names) = names.as_array() else {
                return true;
            };
            names.iter().any(|name| {
                let Some(name) = name.as_str() else {
                    return true;
                };
                matches!(
                    name.trim().to_ascii_lowercase().as_str(),
                    "content-length"
                        | "content-encoding"
                        | "content-type"
                        | "transfer-encoding"
                        | "content-md5"
                        | "digest"
                        | "content-digest"
                        | "signature"
                        | "signature-input"
                        | "x-amz-content-sha256"
                ) || (changes_accept && name.eq_ignore_ascii_case("accept"))
            })
        });
        body_managed || headers_managed
    })
}

fn pointer_paths_overlap(left: &str, right: &str) -> bool {
    left.is_empty()
        || right.is_empty()
        || left == right
        || left
            .strip_prefix(right)
            .is_some_and(|tail| tail.starts_with('/'))
        || right
            .strip_prefix(left)
            .is_some_and(|tail| tail.starts_with('/'))
}

fn changed_json_pointers(old: &Value, new: &Value, path: &str, paths: &mut Vec<String>) {
    if old == new {
        return;
    }
    match (old, new) {
        (Value::Object(old), Value::Object(new)) => {
            for key in old
                .keys()
                .chain(new.keys().filter(|key| !old.contains_key(*key)))
            {
                let child = format!("{path}/{}", key.replace('~', "~0").replace('/', "~1"));
                match (old.get(key), new.get(key)) {
                    (Some(old), Some(new)) => changed_json_pointers(old, new, &child, paths),
                    _ => paths.push(child),
                }
            }
        }
        (Value::Array(old), Value::Array(new)) if old.len() == new.len() => {
            for (index, (old, new)) in old.iter().zip(new).enumerate() {
                changed_json_pointers(old, new, &format!("{path}/{index}"), paths);
            }
        }
        _ => paths.push(path.into()),
    }
}

fn prepared_json(plan: &ExecutionPlan) -> Option<Value> {
    if plan.body.body_ref.is_some()
        || (plan.body.json_body.is_some() && plan.body.body_bytes_b64.is_some())
    {
        return None;
    }
    if let Some(body) = &plan.body.json_body {
        return Some(body.clone());
    }
    let encoded = plan.body.body_bytes_b64.as_deref()?;
    if encoded.len() > MAX_REPAIR_BODY_BYTES * 4 / 3 + 4 {
        return None;
    }
    let bytes = STANDARD.decode(encoded).ok()?;
    let encoding = plan
        .content_encoding
        .as_deref()
        .or_else(|| {
            plan.headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case("content-encoding"))
                .map(|(_, value)| value.as_str())
        })
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let decoded = match encoding.as_str() {
        "" | "identity" => bytes,
        "gzip" | "deflate" | "br" => {
            let headers = BTreeMap::from([("content-encoding".into(), encoding)]);
            super::transport::decode_response_body_bytes_with_limit(
                &headers,
                &bytes,
                MAX_REPAIR_BODY_BYTES,
            )
            .ok()?
            .into_owned()
        }
        "zstd" => {
            let mut decoder = zstd::stream::read::Decoder::new(bytes.as_slice())
                .ok()?
                .take(MAX_REPAIR_BODY_BYTES as u64 + 1);
            let mut output = Vec::new();
            decoder.read_to_end(&mut output).ok()?;
            output
        }
        _ => return None,
    };
    if decoded.len() > MAX_REPAIR_BODY_BYTES {
        return None;
    }
    serde_json::from_slice(&decoded).ok()
}

fn changed_paths(old: &Value, new: &Value, path: &str, paths: &mut Vec<String>) {
    if old == new {
        return;
    }
    if !path.is_empty() {
        paths.push(path.to_string());
    }
    match (old, new) {
        (Value::Object(old), Value::Object(new)) => {
            for key in old
                .keys()
                .chain(new.keys().filter(|key| !old.contains_key(*key)))
            {
                let child = if path.is_empty() {
                    key.clone()
                } else {
                    format!("{path}.{key}")
                };
                changed_paths(
                    old.get(key).unwrap_or(&Value::Null),
                    new.get(key).unwrap_or(&Value::Null),
                    &child,
                    paths,
                );
            }
        }
        (Value::Array(old), Value::Array(new)) => {
            for index in 0..old.len().max(new.len()) {
                changed_paths(
                    old.get(index).unwrap_or(&Value::Null),
                    new.get(index).unwrap_or(&Value::Null),
                    &format!("{path}[{index}]"),
                    paths,
                );
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_message_seal_repair_is_refusal_scoped_strict_and_operator_guarded() {
        let body = json!({"input":[{"type":"agent_message","content":[{"type":"input_text","text":"Message Type: MESSAGE\n"},{"type":"encrypted_content","encrypted_content":"gateway-agent-message-regression"}]}]});
        let mut original = plan(body.clone());
        original.provider_api_format = "openai:responses".into();
        original.endpoint_id = "agent-message-seal-regression".into();
        let context = json!({"reasoning_carry_scope":"5".repeat(64),"provider_api_format":"openai:responses"});
        assert!(
            prepare_refused_plan(&original, Some(&context), 400, Some("invalid request")).is_none()
        );
        let prepared = prepare_refused_plan(
            &original,
            Some(&context),
            400,
            Some("invalid_encrypted_content"),
        )
        .unwrap();
        assert_eq!(
            prepared.plan.body.json_body.as_ref().unwrap()["input"][0]["content"][1]["type"],
            "input_text"
        );
        let mut strict = context.clone();
        strict["routing_execution_policy"] = json!({"strict_format_conversion":true});
        assert!(prepare_refused_plan(
            &original,
            Some(&strict),
            400,
            Some("invalid_encrypted_content")
        )
        .is_none());
        for patch in [
            json!({"body_rules":[{"action":"set","path":"input[0].content[1].encrypted_content","value":"gateway-agent-message-regression"}]}),
            json!({"routing_provider_request_patch_summary":{"body_paths":["/input/0/content/1/encrypted_content"]}}),
        ] {
            let mut managed = context.clone();
            managed
                .as_object_mut()
                .unwrap()
                .extend(patch.as_object().unwrap().clone());
            assert!(prepare_refused_plan(
                &original,
                Some(&managed),
                400,
                Some("invalid_encrypted_content")
            )
            .is_none());
        }
        let mut before = original.clone();
        apply_verified_repairs(&mut before, &mut Some(context.clone()));
        assert_eq!(before.body.json_body, Some(body));
        remember_successful_sync_repairs(
            &prepared.plan,
            &successful_chat_report(prepared.report_context.clone()),
        );
        let mut after = original.clone();
        apply_verified_repairs(&mut after, &mut Some(context));
        assert_eq!(after.body.json_body, prepared.plan.body.json_body);
    }

    #[test]
    fn encrypted_refusal_and_learning_preserve_every_compaction_variant() {
        let protected = json!([
            {"type":"compaction","encrypted_content":"compaction-seal-regression"},
            {"type":"compaction_summary","encrypted_content":"compaction-summary-seal-regression"},
            {"type":"context_compaction","encrypted_content":"context-compaction-seal-regression"}
        ]);
        let context = json!({"reasoning_carry_scope":"1".repeat(64),"provider_api_format":"openai:responses"});
        let mut original = plan(json!({"input":protected,"store":false}));
        original.provider_api_format = "openai:responses".into();
        original.endpoint_id = "encrypted-compaction-variants-regression".into();
        assert!(prepare_refused_plan(
            &original,
            Some(&context),
            400,
            Some("invalid_encrypted_content")
        )
        .is_none());
        original.body.json_body.as_mut().unwrap()["input"].as_array_mut().unwrap().push(json!({
            "type":"reasoning", "id":"rs_not_stored", "encrypted_content":"context-compaction-unrelated-refused-reasoning",
            "summary":[{"type":"summary_text","text":"A summary cannot restore this native reasoning ID"}]
        }));
        let prepared = prepare_refused_plan(
            &original,
            Some(&context),
            400,
            Some("invalid_encrypted_content"),
        )
        .unwrap();
        assert_eq!(
            prepared.plan.body.json_body.as_ref().unwrap()["input"],
            protected
        );
        let keys = prepared.report_context.as_ref().unwrap()
            [crate::ai_serving::api::provider_compat::encrypted_history::REJECTED_ENCRYPTED_KEYS]
            .as_array()
            .unwrap();
        assert_eq!(keys.len(), 1);
        remember_successful_sync_repairs(
            &prepared.plan,
            &successful_chat_report(prepared.report_context.clone()),
        );
        let mut learned = original.clone();
        apply_verified_repairs(&mut learned, &mut Some(context));
        assert_eq!(learned.body.json_body.as_ref().unwrap()["input"], protected);
    }

    #[test]
    fn encrypted_rejections_learn_only_removed_digests_after_success() {
        let mut original = plan(
            json!({"input":[{"type":"reasoning","encrypted_content":"gateway-foreign-key"},{"type":"message","role":"user","content":"hello"}]}),
        );
        original.provider_api_format = "openai:responses".into();
        original.endpoint_id = "encrypted-learning-regression".into();
        let context = json!({"reasoning_carry_scope":"c".repeat(64),"provider_api_format":"openai:responses"});
        let prepared = prepare_refused_plan(
            &original,
            Some(&context),
            400,
            Some("invalid_encrypted_content"),
        )
        .unwrap();
        let mut before = original.clone();
        apply_verified_repairs(&mut before, &mut Some(context.clone()));
        assert_eq!(before.body.json_body, original.body.json_body);
        remember_successful_sync_repairs(
            &prepared.plan,
            &successful_chat_report(prepared.report_context.clone()),
        );
        let mut after = original.clone();
        apply_verified_repairs(&mut after, &mut Some(context.clone()));
        assert_eq!(
            after.body.json_body.as_ref().unwrap()["input"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let mut other = original.clone();
        apply_verified_repairs(
            &mut other,
            &mut Some(json!({"reasoning_carry_scope":"d".repeat(64)})),
        );
        assert_eq!(other.body.json_body, original.body.json_body);
        let mut new_seal = original.clone();
        new_seal.body.json_body.as_mut().unwrap()["input"][0]["encrypted_content"] =
            json!("different-unrefused-seal");
        let expected = new_seal.body.json_body.clone();
        apply_verified_repairs(&mut new_seal, &mut Some(context.clone()));
        assert_eq!(new_seal.body.json_body, expected);
        let managed = json!({"reasoning_carry_scope":"c".repeat(64),"body_rules":[{"action":"set","path":"input[0].encrypted_content","value":"gateway-foreign-key"}]});
        assert!(prepare_refused_plan(
            &original,
            Some(&managed),
            400,
            Some("invalid_encrypted_content")
        )
        .is_none());
    }

    #[test]
    fn minimum_token_and_reasoning_repairs_respect_operator_fields() {
        let original = plan(json!({"messages":[],"max_tokens":1,"reasoning_effort":"none"}));
        for (error, path) in [
            (
                "max_tokens must be greater than or equal to 16",
                "/max_tokens",
            ),
            (
                "Invalid reasoning_effort 'none'. Supported values: 'low', 'medium', 'high'.",
                "/reasoning_effort",
            ),
        ] {
            assert!(prepare_refused_plan(&original, None, 400, Some(error)).is_some());
            let managed = json!({"routing_provider_request_patch_summary":{"body_paths":[path]}});
            assert!(prepare_refused_plan(&original, Some(&managed), 400, Some(error)).is_none());
        }
        let error = format!(
            "{}",
            json!({"error":{"type":"api_error","message":"Invalid reasoning_effort 'none'. Supported values: 'low', 'medium', 'high'."}})
        );
        assert!(prepare_refused_stream_plan(&original, None, 502, Some(&error)).is_some());
        assert!(prepare_refused_plan(&original, None, 502, Some(&error)).is_none());
    }

    #[test]
    fn optional_repairs_keep_endpoint_and_routing_operator_ownership() {
        let original = plan(json!({"messages":[],"metadata":{"tag":"kept"}}));
        let refusal = "Unsupported parameter: metadata";
        assert!(prepare_refused_plan(&original, None, 400, Some(refusal)).is_some());
        for context in [
            json!({"body_rules":[{"action":"set","path":"metadata.tag","value":"kept"}]}),
            json!({"routing_provider_request_patch_summary":{"body_paths":["/metadata/tag"]}}),
            json!({"routing_trace":{"provider_request_patch_summary":{"body_paths":[""]}}}),
            json!({"routing_provider_request_patch_summary":{"header_names":["content-length"]}}),
            json!({"routing_execution_policy":{"strict_format_conversion":true}}),
        ] {
            assert!(prepare_refused_plan(&original, Some(&context), 400, Some(refusal)).is_none());
        }
        for unrelated in ["/metadata_other", "/temperature", "/messages/0/content"] {
            let context =
                json!({"routing_provider_request_patch_summary":{"body_paths":[unrelated]}});
            assert!(prepare_refused_plan(&original, Some(&context), 400, Some(refusal)).is_some());
        }
        let mut signed = original.clone();
        signed
            .headers
            .insert("content-digest".into(), "body-bound".into());
        assert!(prepare_refused_plan(&signed, None, 400, Some(refusal)).is_none());
    }

    #[test]
    fn verified_optional_fields_have_distinct_identities_and_a_bounded_rule_list() {
        let mut cache = RepairCache::default();
        let now = Instant::now();
        for field in ["metadata", "service_tier"] {
            cache.insert(
                [91; 32],
                vec![RequestRepair::DropRefusedRootField {
                    field: field.into(),
                }],
                now,
            );
        }
        let rules = cache.get(&[91; 32], now).unwrap();
        assert_eq!(rules.len(), 2);
        assert_ne!(rules[0].budget_identity(), rules[1].budget_identity());
        assert_eq!(rules[0].budget_key(), rules[1].budget_key());
        for index in 0..MAX_REQUEST_REPAIR_ACTIONS + 5 {
            cache.insert(
                [91; 32],
                vec![RequestRepair::DropRefusedRootField {
                    field: format!("extension_{index}"),
                }],
                now,
            );
        }
        assert_eq!(
            cache.get(&[91; 32], now).unwrap().len(),
            MAX_REQUEST_REPAIR_ACTIONS
        );
    }

    fn successful_chat_report(
        context: Option<Value>,
    ) -> aether_usage_runtime::GatewaySyncReportRequest {
        serde_json::from_value(json!({
            "trace_id":"refusal-regression", "report_kind":"openai_chat_sync_success", "status_code":200,
            "report_context":context,"headers":{},
            "client_body_json":{"id":"ok","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}
        })).unwrap()
    }

    #[test]
    fn located_reasoning_refusal_does_not_learn_a_message_index() {
        let body = json!({"messages":[
            {"role":"assistant","content":"earlier","reasoning_content":"keep"},
            {"role":"assistant","content":"last","reasoning_content":"refused here"}
        ]});
        let mut original = plan(body.clone());
        original.endpoint_id = "located-message-reasoning-no-learning".into();
        let refusal = r#"{"detail":[{"loc":["body","messages",1,"assistant","reasoning_content"],"type":"extra_forbidden"}]}"#;
        let prepared = prepare_refused_plan(&original, None, 422, Some(refusal)).unwrap();
        let payload = successful_chat_report(prepared.report_context.clone());
        remember_successful_sync_repairs(&prepared.plan, &payload);
        let mut fresh = original.clone();
        let mut context = None;
        apply_verified_repairs(&mut fresh, &mut context);
        assert_eq!(fresh.body.json_body, Some(body));
        for path in ["/messages", "/messages/1", "/messages/1/reasoning_content"] {
            let context = json!({"routing_provider_request_patch_summary":{"body_paths":[path]}});
            assert!(prepare_refused_plan(&original, Some(&context), 422, Some(refusal)).is_none());
        }
        let context = json!({"routing_provider_request_patch_summary":{"body_paths":["/messages/0/reasoning_content"]}});
        assert!(prepare_refused_plan(&original, Some(&context), 422, Some(refusal)).is_some());
    }

    #[test]
    fn learned_prefill_repair_revalidates_origin_tail_and_operator_policy() {
        let body = json!({"messages":[{"role":"assistant","content":"already said"}]});
        let mut original = plan(body.clone());
        original.provider_api_format = "claude:messages".into();
        original.endpoint_id = "prefill-learning-origin-regression".into();
        let context = json!({"client_api_format":"openai:chat","provider_api_format":"claude:messages","original_request_body":body});
        let prepared = prepare_refused_plan(
            &original,
            Some(&context),
            400,
            Some("This model does not support assistant message prefill"),
        )
        .unwrap();
        // Nothing is learned from preparation alone.
        let mut before = original.clone();
        apply_verified_repairs(&mut before, &mut Some(context.clone()));
        assert_eq!(before.body.json_body, original.body.json_body);
        remember_successful_sync_repairs(
            &prepared.plan,
            &successful_chat_report(prepared.report_context.clone()),
        );
        let mut after = original.clone();
        apply_verified_repairs(&mut after, &mut Some(context.clone()));
        assert_eq!(
            after.body.json_body.as_ref().unwrap()["messages"][1]["content"],
            "Continue."
        );
        for blocked in [
            json!({"client_api_format":"claude:messages","provider_api_format":"claude:messages","original_request_body":body}),
            json!({"client_api_format":"openai:chat","provider_api_format":"claude:messages","original_request_body":body,"routing_execution_policy":{"strict_format_conversion":true}}),
            json!({"client_api_format":"openai:chat","provider_api_format":"claude:messages","original_request_body":body,"routing_provider_request_patch_summary":{"body_paths":["/messages/0/content"]}}),
        ] {
            let mut fresh = original.clone();
            apply_verified_repairs(&mut fresh, &mut Some(blocked));
            assert_eq!(fresh.body.json_body, original.body.json_body);
        }
    }

    #[test]
    fn learned_unknown_root_repair_requires_each_requests_conversion_proof() {
        use crate::ai_serving::api::provider_compat::request_repair::{
            converted_root_field_provenance, REQUEST_REPAIR_ROOT_PROVENANCE,
        };
        let body = json!({"messages":[{"role":"user","content":"hello"}],"vendor_hint":true});
        let mut original = plan(body.clone());
        original.provider_api_format = "claude:messages".into();
        original.endpoint_id = "unknown-root-current-proof-regression".into();
        let mut context = json!({"client_api_format":"openai:chat","provider_api_format":"claude:messages","original_request_body":body});
        context[REQUEST_REPAIR_ROOT_PROVENANCE] =
            converted_root_field_provenance("openai:chat", "claude:messages", &body, &body)
                .unwrap();
        let prepared = prepare_refused_plan(
            &original,
            Some(&context),
            400,
            Some("Unknown parameter: 'vendor_hint'"),
        )
        .unwrap();
        remember_successful_sync_repairs(
            &prepared.plan,
            &successful_chat_report(prepared.report_context.clone()),
        );
        let mut valid = original.clone();
        apply_verified_repairs(&mut valid, &mut Some(context.clone()));
        assert!(valid.body.json_body.unwrap().get("vendor_hint").is_none());
        context
            .as_object_mut()
            .unwrap()
            .remove(REQUEST_REPAIR_ROOT_PROVENANCE);
        let mut missing = original.clone();
        apply_verified_repairs(&mut missing, &mut Some(context));
        assert_eq!(missing.body.json_body, original.body.json_body);
    }

    #[test]
    fn rejected_thinking_learning_tracks_values_not_positions_and_isolates_credentials() {
        let body = json!({"messages":[
            {"role":"assistant","content":[
                {"type":"thinking","thinking":"private history","signature":"rejected-signature"},
                {"type":"text","text":"keep"}
            ]},
            {"role":"user","content":"continue"}
        ]});
        let mut original = plan(body.clone());
        original.endpoint_id = "rejected-thinking-learning-test".into();
        original.provider_api_format = "claude:messages".into();
        original.client_api_format = "claude:messages".into();
        let repaired = prepare_refused_plan(
            &original,
            None,
            400,
            Some("messages.0.content.0: Invalid signature in thinking block"),
        )
        .unwrap();
        let mut before_success = original.clone();
        apply_verified_repairs(&mut before_success, &mut None);
        assert_eq!(before_success.body, original.body);
        let mut payload: aether_usage_runtime::GatewaySyncReportRequest = serde_json::from_value(json!({
            "trace_id":"thinking-test", "report_kind":"claude_messages_sync", "status_code":400,
            "headers":{}, "report_context":repaired.report_context,
            "body_json":{"type":"error","error":{"type":"invalid_request_error","message":"failed"}}
        })).unwrap();
        remember_successful_sync_repairs(&repaired.plan, &payload);
        apply_verified_repairs(&mut before_success, &mut None);
        assert_eq!(before_success.body, original.body);
        payload.status_code = 200;
        payload.body_json = Some(
            json!({"type":"message","role":"assistant", "content":[{"type":"text","text":"ok"}], "stop_reason":"end_turn"}),
        );
        remember_successful_sync_repairs(&repaired.plan, &payload);

        let mut shifted = original.clone();
        shifted.model_name = Some("another-model-on-the-same-account".into());
        let mut shifted_body = body.clone();
        shifted_body["messages"]
            .as_array_mut()
            .unwrap()
            .insert(0, json!({"role":"user","content":"new prefix"}));
        shifted.body = RequestBody::from_json(shifted_body);
        apply_verified_repairs(&mut shifted, &mut None);
        assert_eq!(
            shifted.body.json_body.as_ref().unwrap()["messages"][1]["content"],
            json!([{"type":"text","text":"keep"}])
        );

        let mut fresh = original.clone();
        let mut fresh_body = body.clone();
        fresh_body["messages"][0]["content"][0]["signature"] = json!("different-valid-signature");
        fresh.body = RequestBody::from_json(fresh_body.clone());
        apply_verified_repairs(&mut fresh, &mut None);
        assert_eq!(fresh.body.json_body.as_ref(), Some(&fresh_body));

        let mut other_account = original.clone();
        other_account.headers.insert(
            "authorization".into(),
            "Bearer unrelated-test-account".into(),
        );
        apply_verified_repairs(&mut other_account, &mut None);
        assert_eq!(other_account.body, original.body);

        let mut strict = original.clone();
        apply_verified_repairs(
            &mut strict,
            &mut Some(json!({"routing_execution_policy":{"strict_format_conversion":true}})),
        );
        assert_eq!(strict.body, original.body);

        let projected = aether_data_contracts::repository::usage::sanitize_usage_request_metadata(
            payload.report_context,
        )
        .unwrap();
        assert!(projected.get(REJECTED_THINKING_KEYS).is_none());
        assert_eq!(
            projected["protocol_adaptation"]["repairs"][0]["budget_key"],
            "rejected_thinking"
        );
        assert!(!projected.to_string().contains("rejected-signature"));
    }

    #[test]
    fn thinking_repairs_keep_admin_rules_body_signatures_and_one_shared_rejection_budget() {
        let mut original = plan(json!({"messages":[{"role":"assistant","content":[
            {"type":"thinking","thinking":"private","signature":"sig-one"},
            {"type":"thinking","thinking":"later","signature":"sig-two"},
            {"type":"text","text":"keep"}
        ]}]}));
        original.provider_api_format = "claude:messages".into();
        let error = "messages.0.content.0: Invalid signature in thinking block";
        let rules = json!({"body_rules":[{"action":"set","path":"messages[0].content[2].text","value":"operator"}]});
        assert!(prepare_refused_plan(&original, Some(&rules), 400, Some(error)).is_none());
        let mut signed = original.clone();
        signed
            .headers
            .insert("content-digest".into(), "bound-to-original-bytes".into());
        assert!(prepare_refused_plan(&signed, None, 400, Some(error)).is_none());
        let first = prepare_refused_plan(&original, None, 400, Some(error)).unwrap();
        let second = prepare_refused_plan(
            &original,
            None,
            400,
            Some("messages.0.content.1: Invalid signature in thinking block"),
        )
        .unwrap();
        let mut budget = aether_ai_serving::AiCompatibilityRetryBudget::default();
        assert!(budget.admit(&first));
        assert!(!budget.admit(&second));
    }

    #[test]
    fn rejected_thinking_cache_is_bounded_and_expires() {
        let mut cache = ThinkingRejectionCache::default();
        let now = Instant::now();
        let keys = (0..MAX_REJECTED_THINKING_KEYS + 4)
            .map(|index| format!("{index:064x}"))
            .collect();
        cache.insert([0; 32], keys, now);
        assert_eq!(
            cache.get(&[0; 32], now).unwrap().len(),
            MAX_REJECTED_THINKING_KEYS
        );
        assert!(cache.get(&[0; 32], now + CAPABILITY_TTL).is_none());
        for index in 0..MAX_THINKING_OWNERS + 2 {
            let owner = Sha256::digest(index.to_le_bytes()).into();
            cache.insert(owner, BTreeSet::from([format!("{index:064x}")]), now);
        }
        assert_eq!(cache.entries.len(), MAX_THINKING_OWNERS);
    }

    #[test]
    fn verified_repairs_ignore_gateway_trace_id_but_keep_credential_and_rule_scope() {
        let mut original = plan(json!({"messages":[], "max_tokens":66}));
        original.endpoint_id = "gateway-trace-cache-test".into();
        original
            .headers
            .insert("x-trace-id".into(), "first-request".into());
        let prepared = prepare_refused_plan(
            &original,
            None,
            400,
            Some("Unsupported max_tokens. Use max_completion_tokens instead"),
        )
        .unwrap();
        remember_successful_repairs(&prepared.plan, prepared.report_context.as_ref());

        let mut second = original.clone();
        second
            .headers
            .insert("x-trace-id".into(), "second-request".into());
        apply_verified_repairs(&mut second, &mut None);
        assert_eq!(
            second.body.json_body.as_ref().unwrap()["max_completion_tokens"],
            66
        );
        assert_eq!(second.headers["x-trace-id"], "second-request");

        let mut other_credential = original.clone();
        other_credential
            .headers
            .insert("authorization".into(), "Bearer other-key".into());
        apply_verified_repairs(&mut other_credential, &mut None);
        assert_eq!(other_credential.body, original.body);

        let mut changed_policy = original.clone();
        let mut context =
            Some(json!({"header_rules":[{"action":"set","key":"x-profile","value":"other"}]}));
        apply_verified_repairs(&mut changed_policy, &mut context);
        assert_eq!(changed_policy.body, original.body);
    }

    #[test]
    fn malformed_sync_success_does_not_verify_repairs() {
        let mut original = plan(json!({"messages":[], "max_tokens":66}));
        original.endpoint_id = "malformed-sync-cache-test".into();
        let prepared = prepare_refused_plan(
            &original,
            None,
            400,
            Some("Unsupported max_tokens. Use max_completion_tokens instead"),
        )
        .unwrap();
        let mut payload: aether_usage_runtime::GatewaySyncReportRequest =
            serde_json::from_value(json!({
                "trace_id":"trace", "report_kind":"openai_chat_sync", "status_code":200,
                "headers":{}, "report_context":prepared.report_context,
                "body_json":{"error":{"message":"failed"}}
            }))
            .unwrap();
        for body in [
            json!({"error":{"message":"failed"}}),
            json!({"choices":[]}),
            json!("invalid"),
        ] {
            payload.body_json = Some(body);
            remember_successful_sync_repairs(&prepared.plan, &payload);
            let mut next = original.clone();
            apply_verified_repairs(&mut next, &mut None);
            assert_eq!(next.body, original.body);
        }
        payload.body_json = Some(
            json!({"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}),
        );
        remember_successful_sync_repairs(&prepared.plan, &payload);
        let mut next = original;
        apply_verified_repairs(&mut next, &mut None);
        assert_eq!(
            next.body.json_body.as_ref().unwrap()["max_completion_tokens"],
            66
        );
    }

    #[test]
    fn observation_failure_is_not_a_verified_capability_success() {
        let mut original = plan(json!({"messages":[],"max_tokens":66}));
        original.endpoint_id = "observation-cache-test".into();
        let prepared = prepare_refused_plan(
            &original,
            None,
            400,
            Some("Unsupported max_tokens. Use max_completion_tokens instead"),
        )
        .unwrap();
        let mut payload: aether_usage_runtime::GatewayStreamReportRequest = serde_json::from_value(json!({
            "trace_id":"trace", "report_kind":"openai_chat_stream", "status_code":200, "headers":{},
            "report_context":prepared.report_context,
            "terminal_summary":{"observed_finish":true,"parser_error":"unreadable event","parser_error_kind":"observation_failure"}
        })).unwrap();
        remember_successful_stream_repairs(&prepared.plan, &payload);
        let mut next = original.clone();
        let mut context = None;
        apply_verified_repairs(&mut next, &mut context);
        assert_eq!(next.body, original.body);
        payload.terminal_summary = Some(aether_contracts::ExecutionStreamTerminalSummary {
            observed_finish: true,
            ..Default::default()
        });
        remember_successful_stream_repairs(&prepared.plan, &payload);
        apply_verified_repairs(&mut next, &mut context);
        assert_eq!(
            next.body.json_body.as_ref().unwrap()["max_completion_tokens"],
            66
        );
    }

    #[test]
    fn repair_does_not_bypass_signed_bodies_or_fixed_headers() {
        let original = plan(json!({"messages":[], "max_tokens":66}));
        let error = Some("Unsupported max_tokens. Use max_completion_tokens instead");
        for header in [
            "content-md5",
            "digest",
            "content-digest",
            "signature",
            "signature-input",
            "x-amz-content-sha256",
        ] {
            let mut signed = original.clone();
            signed
                .headers
                .insert(header.into(), "body-bound-value".into());
            assert!(prepare_refused_plan(&signed, None, 400, error).is_none());
        }
        let mut signed = original.clone();
        signed
            .headers
            .insert("authorization".into(), "AWS4-HMAC-SHA256 example".into());
        assert!(prepare_refused_plan(&signed, None, 400, error).is_none());
        let context =
            json!({"header_rules":[{"name":"Content-Encoding", "value":"gzip", "enabled":true}]});
        assert!(prepare_refused_plan(&original, Some(&context), 400, error).is_none());
        for rule in [
            json!({"action":"rename","from":"x-fixed-encoding","to":" Content-Encoding "}),
            json!({"action":"rename","from":"Content-Type","to":"x-type"}),
            json!({"action":"set","key":" content-length ","value":"999"}),
        ] {
            let context = json!({"header_rules":[rule]});
            assert!(prepare_refused_plan(&original, Some(&context), 400, error).is_none());
        }
        let context =
            json!({"header_rules":[{"action":"rename","from":"x-stream","to":" Accept "}]});
        assert!(
            prepare_refused_plan(&original, Some(&context), 400, Some("stream must be true"))
                .is_none()
        );
    }

    struct HttpRepairPort {
        state: crate::state::AppState,
        decision: crate::control::GatewayControlDecision,
    }
    #[async_trait::async_trait]
    impl aether_ai_serving::AiAttemptLoopPort<aether_ai_serving::dto::AiSyncAttempt>
        for HttpRepairPort
    {
        type Response = Response<Body>;
        type Exhaustion = ();
        type Error = crate::error::GatewayError;
        async fn execute_attempt(
            &self,
            attempt: &aether_ai_serving::dto::AiSyncAttempt,
        ) -> Result<aether_ai_serving::AiAttemptExecutionOutcome<Self::Response>, Self::Error>
        {
            crate::execution_runtime::sync::execute_execution_runtime_sync_with_retry_scope(
                &self.state,
                "/v1/chat/completions",
                attempt.plan.clone(),
                "repair-http-test",
                &self.decision,
                "openai_chat_sync",
                attempt.report_kind.clone(),
                attempt.report_context.clone(),
            )
            .await
        }
        async fn mark_unused_attempts(
            &self,
            _: Vec<aether_ai_serving::dto::AiSyncAttempt>,
        ) -> Result<(), Self::Error> {
            Ok(())
        }
        async fn build_exhaustion(
            &self,
            _: ExecutionPlan,
            _: Option<Value>,
        ) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    fn http_port() -> HttpRepairPort {
        HttpRepairPort {
            state: crate::state::AppState::new().unwrap(),
            decision: crate::control::GatewayControlDecision::synthetic(
                "/v1/chat/completions",
                Some("ai_public".into()),
                Some("openai".into()),
                Some("chat".into()),
                Some("openai:chat".into()),
            )
            .with_execution_runtime_candidate(true),
        }
    }

    fn http_attempt(url: String, body: Value) -> aether_ai_serving::dto::AiSyncAttempt {
        let mut plan = plan(body);
        plan.url = url;
        plan.endpoint_id = plan.url.clone();
        plan.model_name = Some("test-model".into());
        plan.request_id = uuid::Uuid::now_v7().to_string();
        plan.candidate_id = Some(uuid::Uuid::now_v7().to_string());
        plan.content_encoding = None;
        plan.content_type = Some("application/json".into());
        plan.headers
            .insert("content-type".into(), "application/json".into());
        plan.headers.remove("content-encoding");
        plan.headers.remove("content-length");
        let context = json!({
            "client_api_format":"openai:chat", "provider_api_format":"openai:chat",
            "client_requested_stream":false, "upstream_is_stream":false,
            "mapped_model":"test-model", "candidate_index":0, "retry_index":0
        });
        aether_ai_serving::dto::AiSyncAttempt {
            plan,
            report_kind: None,
            report_context: Some(context),
        }
    }

    #[tokio::test]
    async fn http_refusals_repair_same_candidate_then_learn_only_after_success() {
        use axum::{routing::post, Json, Router};
        use http::StatusCode;
        use std::sync::Arc;
        let calls = Arc::new(Mutex::new(Vec::<Value>::new()));
        let calls_for_server = calls.clone();
        let listener = crate::test_support::bind_loopback_listener().await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new().route("/chat", post(move |Json(body): Json<Value>| {
            let calls = calls_for_server.clone();
            async move {
                calls.lock().unwrap().push(body.clone());
                let refusal = if body.get("max_tokens").is_some() {
                    Some("Unsupported max_tokens. Use max_completion_tokens instead")
                } else if body.pointer("/tools/0/function/strict").is_some() {
                    Some("Unsupported tools[0].function.strict")
                } else if body.pointer("/response_format/type") == Some(&json!("json_schema")) {
                    Some("json_schema response_format is not supported")
                } else if body.get("response_format").is_some() {
                    Some("response_format is unsupported")
                } else { None };
                if let Some(message) = refusal {
                    (StatusCode::BAD_REQUEST, Json(json!({"error":{"message":message,"type":"invalid_request_error"}})))
                } else {
                    (StatusCode::OK, Json(json!({
                        "id":"result", "model":"test-model","object":"chat.completion",
                        "choices":[{"index":0,"message":{"role":"assistant","content":"{\"ok\":true}"},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}
                    })))
                }
            }
        }));
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let port = http_port();
        let mut attempt = http_attempt(
            format!("http://{address}/chat"),
            json!({
                "model":"test-model","messages":[{"role":"user","content":"hello"}],"max_tokens":77,
                "tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object"}}}],
                "response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}
            }),
        );
        let lease = port
            .state
            .runtime_state
            .lock_try_acquire("http-repair-lease", "request", Duration::from_secs(30))
            .await
            .unwrap()
            .unwrap();
        crate::orchestration::insert_pool_key_lease_report_context_fields(
            attempt
                .report_context
                .as_mut()
                .unwrap()
                .as_object_mut()
                .unwrap(),
            Some(&lease),
        );
        let first = aether_ai_serving::run_ai_attempt_loop(&port, vec![attempt.clone()])
            .await
            .unwrap();
        let aether_ai_serving::AiAttemptLoopOutcome::Responded(response) = first else {
            panic!(
                "repair chain must succeed: {first:?}; calls={:?}",
                calls.lock().unwrap()
            );
        };
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert!(serde_json::from_slice::<Value>(&bytes)
            .unwrap()
            .get("choices")
            .is_some());
        assert_eq!(calls.lock().unwrap().len(), 5);
        let mut second_attempt = attempt;
        second_attempt.plan.request_id = uuid::Uuid::now_v7().to_string();
        second_attempt.plan.candidate_id = Some(uuid::Uuid::now_v7().to_string());
        let second_lease = port
            .state
            .runtime_state
            .lock_try_acquire(&lease.key, "second-request", Duration::from_secs(30))
            .await
            .unwrap()
            .expect("repair chain must release its final lease");
        crate::orchestration::insert_pool_key_lease_report_context_fields(
            second_attempt
                .report_context
                .as_mut()
                .unwrap()
                .as_object_mut()
                .unwrap(),
            Some(&second_lease),
        );
        let second = aether_ai_serving::run_ai_attempt_loop(&port, vec![second_attempt])
            .await
            .unwrap();
        let aether_ai_serving::AiAttemptLoopOutcome::Responded(response) = second else {
            panic!("learned request must succeed");
        };
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(calls.lock().unwrap().len(), 6);
        let final_body = calls.lock().unwrap().last().unwrap().clone();
        assert_eq!(final_body["max_completion_tokens"], 77);
        assert!(final_body.get("response_format").is_none());
        server.abort();
    }

    #[tokio::test]
    async fn http_stream_only_refusal_replans_sync_reader() {
        use axum::{routing::post, Json, Router};
        use http::StatusCode;
        let listener = crate::test_support::bind_loopback_listener().await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new().route("/chat", post(|Json(body): Json<Value>| async move {
            if body.get("stream").and_then(Value::as_bool) != Some(true) {
                (StatusCode::BAD_REQUEST, [("content-type","application/json")],
                    r#"{"error":{"message":"Stream must be set to true"}}"#.to_string())
            } else {
                (StatusCode::OK, [("content-type","text/event-stream")],
                    concat!("data: {\"id\":\"r\",\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":null}]}\n\n",
                    "data: {\"id\":\"r\",\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n").to_string())
            }
        }));
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let port = http_port();
        let attempt = http_attempt(
            format!("http://{address}/chat"),
            json!({
                "model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":false
            }),
        );
        let outcome = aether_ai_serving::run_ai_attempt_loop(&port, vec![attempt])
            .await
            .unwrap();
        let aether_ai_serving::AiAttemptLoopOutcome::Responded(response) = outcome else {
            panic!("stream-only repair must succeed: {outcome:?}");
        };
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body: Value =
            serde_json::from_slice(&bytes).expect("sync client must receive JSON, not SSE");
        assert_eq!(body["choices"][0]["message"]["content"], "hello");
        server.abort();
    }

    #[test]
    fn learned_capabilities_are_bounded_scoped_and_expire() {
        let now = Instant::now();
        let mut cache = RepairCache::default();
        cache.insert([0; 32], vec![RequestRepair::UseMaxTokens], now);
        cache.insert([0; 32], vec![RequestRepair::OmitToolStrict], now);
        assert_eq!(cache.get(&[0; 32], now).unwrap().len(), 2);
        cache.insert([0; 32], vec![RequestRepair::UseMaxCompletionTokens], now);
        let rules = cache.get(&[0; 32], now).unwrap();
        assert!(!rules.contains(&RequestRepair::UseMaxTokens));
        assert!(rules.contains(&RequestRepair::UseMaxCompletionTokens));
        assert!(cache.get(&[0; 32], now + CAPABILITY_TTL).is_none());
        for index in 0..MAX_CAPABILITIES + 2 {
            let key: [u8; 32] = Sha256::digest(index.to_le_bytes()).into();
            cache.insert(key, vec![RequestRepair::RequireStream], now);
        }
        assert_eq!(cache.entries.len(), MAX_CAPABILITIES);
        let first = plan(json!({"messages":[]}));
        let mut other = first.clone();
        other.model_name = Some("another-model".into());
        assert_ne!(capability_key(&first, None), capability_key(&other, None));
        other = first.clone();
        other.key_id = "another-tenant-key".into();
        assert_ne!(capability_key(&first, None), capability_key(&other, None));
        other = first.clone();
        other
            .headers
            .insert("traceparent".into(), "00-new-trace".into());
        other
            .headers
            .insert("X-Request-Id".into(), "new-request".into());
        assert_eq!(capability_key(&first, None), capability_key(&other, None));
        other
            .headers
            .insert("authorization".into(), "Bearer changed-credential".into());
        assert_ne!(capability_key(&first, None), capability_key(&other, None));
        assert_ne!(
            capability_key(&first, None),
            capability_key(
                &first,
                Some(&json!({"body_rules":[{"action":"set","path":"max_tokens","value":9}]}))
            )
        );
    }

    #[test]
    fn only_successful_repairs_are_reused_without_changing_candidate_identity() {
        let mut original = plan(json!({"messages":[],"max_tokens":66}));
        original.endpoint_id = "verified-test-endpoint".into();
        let error = Some("Unsupported max_tokens. Use max_completion_tokens instead");
        let repaired = prepare_refused_plan(&original, None, 400, error).unwrap();
        let mut next = original.clone();
        let mut context = None;
        apply_verified_repairs(&mut next, &mut context);
        assert_eq!(next.body, original.body);
        remember_successful_repairs(&repaired.plan, repaired.report_context.as_ref());
        apply_verified_repairs(&mut next, &mut context);
        assert_eq!(
            next.body.json_body.as_ref().unwrap()["max_completion_tokens"],
            66
        );
        assert_eq!(next.candidate_id, original.candidate_id);
        assert_eq!(
            context.as_ref().unwrap()["protocol_adaptation"]["repairs"][0]["source"],
            "learned"
        );
    }

    #[test]
    fn fresh_refusal_overrides_stale_learned_token_preference() {
        let mut original = plan(json!({"messages":[],"max_tokens":66}));
        original.endpoint_id = "fresh-refusal-test".into();
        let learned = prepare_refused_plan(
            &original,
            None,
            400,
            Some("Unsupported max_tokens. Use max_completion_tokens instead"),
        )
        .unwrap();
        remember_successful_repairs(&learned.plan, learned.report_context.as_ref());
        let mut next = original;
        let mut context = None;
        apply_verified_repairs(&mut next, &mut context);
        let fresh = prepare_refused_plan(
            &next,
            context.as_ref(),
            400,
            Some("Unsupported max_completion_tokens. Use max_tokens instead"),
        )
        .unwrap();
        let mut next = *fresh.plan;
        let mut context = fresh.report_context;
        apply_verified_repairs(&mut next, &mut context);
        assert_eq!(next.body.json_body.as_ref().unwrap()["max_tokens"], 66);
        assert!(next
            .body
            .json_body
            .as_ref()
            .unwrap()
            .get("max_completion_tokens")
            .is_none());
    }

    #[tokio::test]
    async fn repaired_attempt_reacquires_fenced_lease_only_when_started() {
        let state = crate::state::AppState::new().unwrap();
        let old = state
            .runtime_state
            .lock_try_acquire("repair-lease-test", "request", Duration::from_secs(30))
            .await
            .unwrap()
            .unwrap();
        let mut context = json!({});
        crate::orchestration::insert_pool_key_lease_report_context_fields(
            context.as_object_mut().unwrap(),
            Some(&old),
        );
        let original = plan(json!({"messages":[],"max_tokens":42}));
        let prepared = prepare_refused_plan(
            &original,
            Some(&context),
            400,
            Some("Unsupported max_tokens. Use max_completion_tokens instead"),
        )
        .unwrap();
        let mut retry_context = prepared.report_context;
        assert!(needs_repair_lease(retry_context.as_ref()));
        // A waiting repair cannot bypass a lease still held by another attempt.
        assert!(acquire_repair_lease(&state, &mut retry_context)
            .await
            .unwrap()
            .is_none());
        crate::orchestration::release_pool_key_lease_from_report_context(&state, Some(&context))
            .await;
        let guard = acquire_repair_lease(&state, &mut retry_context)
            .await
            .unwrap()
            .unwrap();
        assert!(!needs_repair_lease(retry_context.as_ref()));
        let fresh = crate::orchestration::local_execution_candidate_metadata_from_report_context(
            retry_context.as_ref(),
        )
        .pool_key_lease
        .unwrap();
        assert_ne!(old.token, fresh.token);
        assert!(!state.runtime_state.lock_release(&old).await.unwrap());
        assert!(state
            .runtime_state
            .lock_try_acquire(&old.key, "other", Duration::from_secs(30))
            .await
            .unwrap()
            .is_none());
        // Cancellation or a failed retry drops the guard and releases its token.
        drop(guard);
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(lease) = state
                    .runtime_state
                    .lock_try_acquire(&old.key, "other", Duration::from_secs(30))
                    .await
                    .unwrap()
                {
                    state.runtime_state.lock_release(&lease).await.unwrap();
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn streaming_handoff_keeps_lease_until_finalizer_releases() {
        let state = crate::state::AppState::new().unwrap();
        let previous = state
            .runtime_state
            .lock_try_acquire("repair-handoff-test", "request", Duration::from_secs(30))
            .await
            .unwrap()
            .unwrap();
        let mut context = json!({});
        crate::orchestration::insert_pool_key_lease_report_context_fields(
            context.as_object_mut().unwrap(),
            Some(&previous),
        );
        state.runtime_state.lock_release(&previous).await.unwrap();
        let mut context = Some(context);
        let mut guard = acquire_repair_lease(&state, &mut context)
            .await
            .unwrap()
            .unwrap();
        guard.handoff();
        drop(guard);
        tokio::task::yield_now().await;
        assert!(state
            .runtime_state
            .lock_try_acquire(&previous.key, "other", Duration::from_secs(30))
            .await
            .unwrap()
            .is_none());
        crate::orchestration::release_pool_key_lease_from_report_context(&state, context.as_ref())
            .await;
        let lease = state
            .runtime_state
            .lock_try_acquire(&previous.key, "other", Duration::from_secs(30))
            .await
            .unwrap()
            .unwrap();
        state.runtime_state.lock_release(&lease).await.unwrap();
    }
    fn plan(body: Value) -> ExecutionPlan {
        serde_json::from_value(json!({
            "request_id":"request", "candidate_id":"old", "provider_id":"provider",
            "endpoint_id":"endpoint", "key_id":"key", "method":"POST",
            "url":"https://example.test/v1/chat/completions",
            "headers":{"authorization":"Bearer test","content-length":"999","content-encoding":"gzip"},
            "content_encoding":"gzip", "body":{"json_body":body},
            "client_api_format":"openai:chat", "provider_api_format":"openai:chat"
        })).unwrap()
    }

    #[test]
    fn repair_replaces_wire_body_and_preserves_current_auth() {
        let plan = plan(json!({"messages":[],"max_tokens":123}));
        let prepared = prepare_refused_plan(
            &plan,
            None,
            400,
            Some("Unsupported max_tokens. Use max_completion_tokens instead"),
        )
        .unwrap();
        assert_eq!(
            prepared.plan.body.json_body.as_ref().unwrap()["max_completion_tokens"],
            123
        );
        assert!(prepared.plan.body.body_bytes_b64.is_none());
        assert!(prepared.plan.body.body_ref.is_none());
        assert!(!prepared.plan.headers.contains_key("content-length"));
        assert!(!prepared.plan.headers.contains_key("content-encoding"));
        assert_eq!(prepared.plan.headers["authorization"], "Bearer test");
        assert_ne!(prepared.plan.candidate_id, plan.candidate_id);
        let bytes = super::super::transport::build_request_body(&prepared.plan).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["max_completion_tokens"],
            123
        );
    }

    #[test]
    fn repair_reads_the_actual_compressed_bytes_and_respects_fixed_fields() {
        use std::io::Write;
        let mut plan = plan(json!({"messages":[],"max_tokens":55}));
        let mut compressor =
            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        compressor
            .write_all(br#"{"messages":[],"max_tokens":44}"#)
            .unwrap();
        plan.body.json_body = None;
        plan.body.body_bytes_b64 = Some(STANDARD.encode(compressor.finish().unwrap()));
        let error = Some("Unsupported max_tokens. Use max_completion_tokens instead");
        let prepared = prepare_refused_plan(&plan, None, 400, error).unwrap();
        assert_eq!(
            prepared.plan.body.json_body.as_ref().unwrap()["max_completion_tokens"],
            44
        );
        let context = json!({"body_rules":[{"action":"set","path":"max_tokens","value":44}]});
        assert!(prepare_refused_plan(&plan, Some(&context), 400, error).is_none());
    }

    #[test]
    fn stream_only_changes_reader_contract_but_keeps_client_mode() {
        let mut plan = plan(json!({"messages":[],"stream":false}));
        plan.stream = false;
        let context = json!({"client_requested_stream":false});
        let repair = prepare_refused_plan(
            &plan,
            Some(&context),
            400,
            Some("Stream must be set to true"),
        )
        .unwrap();
        assert!(repair.plan.stream);
        assert_eq!(
            repair.report_context.as_ref().unwrap()[crate::ai_serving::api::UPSTREAM_IS_STREAM_KEY],
            true
        );
        assert_eq!(
            repair.report_context.as_ref().unwrap()["client_requested_stream"],
            false
        );
    }
}

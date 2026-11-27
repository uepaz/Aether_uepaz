use std::collections::BTreeMap;
use std::future::Future;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use aether_data::DatabasePoolSummary;
use serde_json::{Map, Value};

mod live_elapsed;
pub(crate) use live_elapsed::{
    needs_candidate_terminal_status, LiveRequestClock, LiveRequestClocks,
};

tokio::task_local! {
    static REQUEST_DIAGNOSTICS: Arc<RequestDiagnostics>;
}

#[derive(Debug, Default)]
pub(crate) struct RequestDiagnostics {
    inner: Mutex<RequestDiagnosticsInner>,
    delivery: Mutex<crate::execution_runtime::stream::DeliveryTiming>,
    client_body_received_at: OnceLock<Instant>,
    // Only a real HTTP response owner can complete this signal.
    downstream: Option<tokio::sync::watch::Sender<DeliveryEnd>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum DeliveryEnd {
    Pending,
    HandedOff(Instant),
    Disconnected,
}

#[derive(Debug, Default)]
struct RequestDiagnosticsInner {
    request_accepted_at: Option<Instant>,
    live_clock: Option<LiveRequestClock>,
    http_timing: Option<HttpTiming>,
    reported_attempt_usage: Option<(String, String, aether_contracts::StandardizedUsage)>,
    db_operations: BTreeMap<&'static str, DbOperationTiming>,
    db_pool: Option<DbPoolObservation>,
}

struct HttpTiming {
    active: Option<Arc<HttpUpload>>,
    publish: Box<dyn Fn(Value) + Send + Sync>,
}

impl std::fmt::Debug for HttpTiming {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpTiming")
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub(crate) struct HttpUpload {
    pub(crate) forward_started_at: Instant,
    tracks_write: bool,
    sent_at: OnceLock<Instant>,
    first_output: OnceLock<Instant>,
    first_text: OnceLock<Instant>,
    owner: Weak<RequestDiagnostics>,
}

impl HttpUpload {
    pub(crate) fn sent_at(&self) -> Option<Instant> {
        self.sent_at.get().copied()
    }

    pub(crate) fn wait_ms(&self, output: Instant) -> Option<u64> {
        // A server can reply before it has consumed the entire upload.
        let start = self
            .sent_at()
            .filter(|sent| *sent <= output)
            .unwrap_or(self.forward_started_at);
        output
            .checked_duration_since(start)?
            .as_millis()
            .try_into()
            .ok()
    }

    fn write_progress(&self, timing: &mut Value, accepted: Instant) {
        timing["forward_start_ms"] =
            (self.forward_started_at.duration_since(accepted).as_millis() as u64).into();
        if let Some(sent) = self.sent_at() {
            timing["upload_ms"] = (sent.duration_since(accepted).as_millis() as u64).into();
        } else if self.tracks_write {
            timing["upload_tracking"] = true.into();
        }
        if let Some(wait) = self.first_output.get().and_then(|at| self.wait_ms(*at)) {
            timing["first_output_observed"] = true.into();
            timing["first_output_wait_ms"] = wait.into();
        }
        if let Some(wait) = self.first_text.get().and_then(|at| self.wait_ms(*at)) {
            timing["first_text_wait_ms"] = wait.into();
        }
    }

    fn update(&self, change: impl FnOnce() -> bool) {
        let Some(owner) = self.owner.upgrade() else {
            return;
        };
        let inner = owner.inner.lock().expect("request diagnostics");
        let (Some(timing), Some(accepted)) = (&inner.http_timing, inner.request_accepted_at) else {
            return;
        };
        if timing
            .active
            .as_deref()
            .is_some_and(|active| std::ptr::eq(active, self))
            && change()
        {
            let mut progress = serde_json::json!({});
            self.write_progress(&mut progress, accepted);
            if inner.live_clock.is_some() {
                progress["confirmed_elapsed_ms"] = (accepted.elapsed().as_millis() as u64).into();
            }
            (timing.publish)(progress);
        }
    }

    pub(crate) fn flushed(&self) {
        let at = Instant::now();
        self.update(|| self.sent_at.set(at).is_ok());
    }

    pub(crate) fn observe_output(&self, at: Instant, has_text: bool) {
        self.update(|| {
            let first_output = self.first_output.set(at).is_ok();
            let first_text = has_text && self.first_text.set(at).is_ok();
            first_output || first_text
        });
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct DbOperationTiming {
    count: u64,
    sum_ms: u64,
    max_ms: u64,
}

#[derive(Debug, Clone, Copy)]
struct DbPoolObservation {
    max_checked_out: u64,
    max_pool_size: u64,
    min_idle: u64,
    max_connections: u64,
    max_usage_rate_x100: u64,
}

impl RequestDiagnostics {
    pub(crate) fn attach_client_upload_time(&self, timing: &mut Value) {
        let elapsed = self
            .client_body_received_at
            .get()
            .and_then(|received| received.checked_duration_since(self.request_accepted_at()?));
        if let Some(ms) = elapsed.and_then(|d| u64::try_from(d.as_millis()).ok()) {
            timing["client_upload_ms"] = ms.into();
        }
    }

    pub(crate) fn snapshot_http_terminal_progress(&self, metadata: &mut Option<Value>) {
        let Some(accepted) = self.request_accepted_at() else {
            return;
        };
        record_live_usage_start(metadata, accepted);
        let timing = &mut metadata.as_mut().expect("usage start")["stream_timing"];

        self.attach_client_upload_time(timing);
        if let Some(upload) = self.http_upload() {
            upload.write_progress(timing, accepted);
        }
        // A pending write receipt matters only while the request is active.
        if let Some(timing) = timing.as_object_mut() {
            timing.remove("upload_tracking");
        }
    }

    pub(crate) fn reset_http_upload(&self) {
        let mut inner = self.inner.lock().expect("request diagnostics");
        if let Some(previous) = inner.http_timing.take() {
            if previous.active.is_some() {
                let mut progress = serde_json::json!({});
                if let (Some(_), Some(start)) = (&inner.live_clock, inner.request_accepted_at) {
                    progress["confirmed_elapsed_ms"] = (start.elapsed().as_millis() as u64).into();
                }
                (previous.publish)(progress);
            }
        }
    }

    pub(crate) fn set_http_timing_publisher(
        &self,
        publish: impl Fn(Value) + Send + Sync + 'static,
    ) {
        self.inner.lock().expect("request diagnostics").http_timing = Some(HttpTiming {
            active: None,
            publish: Box::new(publish),
        });
    }

    pub(crate) fn start_http_forward(
        self: &Arc<Self>,
        at: Instant,
        tracks_write: bool,
    ) -> Option<Arc<HttpUpload>> {
        let mut inner = self.inner.lock().expect("request diagnostics");
        let accepted = inner.request_accepted_at?;
        let confirmed = inner.live_clock.is_some();
        let timing = inner.http_timing.as_mut()?;
        let upload = Arc::new(HttpUpload {
            forward_started_at: at,
            tracks_write,
            sent_at: OnceLock::new(),
            first_output: OnceLock::new(),
            first_text: OnceLock::new(),
            owner: Arc::downgrade(self),
        });
        timing.active = Some(Arc::clone(&upload));
        let mut progress = serde_json::json!({});
        upload.write_progress(&mut progress, accepted);
        if confirmed {
            progress["confirmed_elapsed_ms"] =
                (at.duration_since(accepted).as_millis() as u64).into();
        }
        (timing.publish)(progress);
        Some(upload)
    }

    pub(crate) fn http_upload(&self) -> Option<Arc<HttpUpload>> {
        self.inner.lock().ok()?.http_timing.as_ref()?.active.clone()
    }

    pub(crate) fn for_http() -> Self {
        Self {
            downstream: Some(tokio::sync::watch::channel(DeliveryEnd::Pending).0),
            ..Self::default()
        }
    }

    pub(crate) fn tracks_downstream(&self) -> bool {
        self.downstream.is_some()
    }

    pub(crate) fn observe_delivered_sse(&self, at: Instant, bytes: &[u8]) {
        if let Some(start) = self.request_accepted_at() {
            self.delivery
                .lock()
                .expect("delivery timing")
                .sse(start, at, bytes);
        }
    }

    pub(crate) fn delivery_facts(
        &self,
        end: Instant,
        counts: (u64, u64),
        source: &str,
        client: &str,
        upstream_reasoning: crate::execution_runtime::stream::UpstreamReasoning,
    ) -> Option<Value> {
        let start = self.request_accepted_at()?;
        Some(self.delivery.lock().expect("delivery timing").facts(
            start,
            end,
            counts,
            source,
            client,
            upstream_reasoning,
        ))
    }

    pub(crate) fn finish_downstream(&self, delivered: bool) {
        if let Some(tx) = &self.downstream {
            let mut inner = self.inner.lock().expect("request diagnostics");
            tx.send_if_modified(|current| {
                if *current != DeliveryEnd::Pending {
                    return false;
                }
                inner.live_clock.take();
                *current = if delivered {
                    DeliveryEnd::HandedOff(Instant::now())
                } else {
                    DeliveryEnd::Disconnected
                };
                true
            });
        }
    }

    pub(crate) async fn downstream_end(&self) -> Option<Instant> {
        let mut rx = self.downstream.as_ref()?.subscribe();
        let end = *rx
            .wait_for(|state| *state != DeliveryEnd::Pending)
            .await
            .ok()?;
        if let DeliveryEnd::HandedOff(at) = end {
            Some(at)
        } else {
            None
        }
    }

    fn record_request_accepted_at(&self, accepted_at: Instant) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        inner.request_accepted_at = Some(accepted_at);
    }

    pub(crate) fn request_accepted_at(&self) -> Option<Instant> {
        let Ok(inner) = self.inner.lock() else {
            return None;
        };
        inner.request_accepted_at
    }

    pub(crate) fn request_accepted_elapsed_ms(&self) -> Option<u64> {
        self.request_accepted_at()
            .map(|accepted_at| accepted_at.elapsed().as_millis().min(u128::from(u64::MAX)) as u64)
    }

    fn request_elapsed_ms_at(&self, observed_at: Instant) -> Option<u64> {
        self.request_accepted_at().map(|accepted_at| {
            observed_at
                .saturating_duration_since(accepted_at)
                .as_millis()
                .min(u128::from(u64::MAX)) as u64
        })
    }

    fn record_db_timing_ms(&self, operation: &'static str, elapsed_ms: u64) {
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        let timing = inner.db_operations.entry(operation).or_default();
        timing.count = timing.count.saturating_add(1);
        timing.sum_ms = timing.sum_ms.saturating_add(elapsed_ms);
        timing.max_ms = timing.max_ms.max(elapsed_ms);
    }

    fn record_db_pool_summary(&self, summary: DatabasePoolSummary) {
        let observation = DbPoolObservation {
            max_checked_out: summary.checked_out as u64,
            max_pool_size: summary.pool_size as u64,
            min_idle: summary.idle as u64,
            max_connections: u64::from(summary.max_connections),
            max_usage_rate_x100: (summary.usage_rate * 100.0).max(0.0).round() as u64,
        };
        let Ok(mut inner) = self.inner.lock() else {
            return;
        };
        inner.db_pool = Some(match inner.db_pool {
            Some(existing) => DbPoolObservation {
                max_checked_out: existing.max_checked_out.max(observation.max_checked_out),
                max_pool_size: existing.max_pool_size.max(observation.max_pool_size),
                min_idle: existing.min_idle.min(observation.min_idle),
                max_connections: existing.max_connections.max(observation.max_connections),
                max_usage_rate_x100: existing
                    .max_usage_rate_x100
                    .max(observation.max_usage_rate_x100),
            },
            None => observation,
        });
    }

    pub(crate) fn db_timings_metadata(&self) -> Option<Value> {
        let Ok(inner) = self.inner.lock() else {
            return None;
        };
        if inner.db_operations.is_empty() && inner.db_pool.is_none() {
            return None;
        }

        let mut total_count = 0_u64;
        let mut query_total_ms = 0_u64;
        let mut query_max_ms = 0_u64;
        let mut operations = Map::new();
        for (operation, timing) in &inner.db_operations {
            total_count = total_count.saturating_add(timing.count);
            query_total_ms = query_total_ms.saturating_add(timing.sum_ms);
            query_max_ms = query_max_ms.max(timing.max_ms);
            operations.insert(
                (*operation).to_string(),
                Value::Object(Map::from_iter([
                    ("count".to_string(), Value::from(timing.count)),
                    ("sum".to_string(), Value::from(timing.sum_ms)),
                    ("max".to_string(), Value::from(timing.max_ms)),
                ])),
            );
        }

        let mut metadata = Map::new();
        if !operations.is_empty() {
            metadata.insert("query_count".to_string(), Value::from(total_count));
            metadata.insert("query_total".to_string(), Value::from(query_total_ms));
            metadata.insert("query_max".to_string(), Value::from(query_max_ms));
            metadata.insert("operations".to_string(), Value::Object(operations));
        }
        if let Some(pool) = inner.db_pool {
            metadata.insert(
                "pool".to_string(),
                Value::Object(Map::from_iter([
                    (
                        "max_checked_out".to_string(),
                        Value::from(pool.max_checked_out),
                    ),
                    ("max_pool_size".to_string(), Value::from(pool.max_pool_size)),
                    ("min_idle".to_string(), Value::from(pool.min_idle)),
                    (
                        "max_connections".to_string(),
                        Value::from(pool.max_connections),
                    ),
                    (
                        "max_usage_rate".to_string(),
                        Value::from(pool.max_usage_rate_x100 as f64 / 100.0),
                    ),
                ])),
            );
        }

        Some(Value::Object(metadata))
    }
}

pub(crate) async fn scope_request_diagnostics<F>(future: F) -> F::Output
where
    F: Future,
{
    scope_request_diagnostics_with(Some(Arc::new(RequestDiagnostics::default())), future).await
}

pub(crate) async fn scope_request_diagnostics_with<F>(
    diagnostics: Option<Arc<RequestDiagnostics>>,
    future: F,
) -> F::Output
where
    F: Future,
{
    match diagnostics {
        Some(diagnostics) => REQUEST_DIAGNOSTICS.scope(diagnostics, future).await,
        None => future.await,
    }
}

/// Active rows need a wall-clock anchor for the browser. Final durations use monotonic instants.
pub(crate) fn record_live_usage_start(metadata: &mut Option<Value>, accepted: Instant) {
    let elapsed = u64::try_from(accepted.elapsed().as_millis()).unwrap_or(u64::MAX);
    let started = crate::clock::current_unix_ms().saturating_sub(elapsed);
    let map = metadata.get_or_insert_with(|| serde_json::json!({}));
    let timing = &mut map["stream_timing"];
    timing["started_at_unix_ms"] = started.into();
}

pub(crate) fn http_lifecycle_usage_seed(
    state: &crate::AppState,
    plan: &aether_contracts::ExecutionPlan,
    context: Option<&Value>,
) -> aether_usage_runtime::LifecycleUsageSeed {
    let mut seed = aether_usage_runtime::build_lifecycle_usage_seed(plan, context);
    if let Some(d) = current_request_diagnostics() {
        if let Some(accepted) = d.request_accepted_at() {
            record_live_usage_start(&mut seed.request_metadata, accepted);
            let timing = &mut seed.request_metadata.as_mut().expect("usage start")["stream_timing"];
            if let Some(tx) = &d.downstream {
                let mut inner = d.inner.lock().expect("request diagnostics");
                if *tx.borrow() == DeliveryEnd::Pending && state.usage_runtime.is_enabled() {
                    if inner.live_clock.is_none() {
                        inner.live_clock =
                            state.live_request_clocks.start(&plan.request_id, accepted);
                    }
                    timing["confirmed_elapsed_ms"] = (accepted.elapsed().as_millis() as u64).into();
                }
            }
            d.attach_client_upload_time(timing);
            if plan.stream {
                if let Some(upload) = d.http_upload() {
                    upload.write_progress(timing, accepted);
                } else if crate::execution_runtime::transport::can_measure_stream_upload(plan) {
                    // Keep the inbound-only fallback hidden while a write receipt is expected.
                    timing["upload_tracking"] = true.into();
                }
            }
        }
    }
    seed
}

pub(crate) fn current_request_diagnostics() -> Option<Arc<RequestDiagnostics>> {
    REQUEST_DIAGNOSTICS.try_with(Arc::clone).ok()
}

/// Keep wire evidence across a retry decision without finalizing a charge.
pub(crate) fn remember_provider_response_usage(
    plan: &aether_contracts::ExecutionPlan,
    body: &Value,
) {
    let usage = aether_usage_runtime::map_usage_from_response(body, &plan.provider_api_format);
    if usage.has_token_signal() {
        remember_provider_usage(plan, usage);
    }
}

pub(crate) fn remember_provider_usage(
    plan: &aether_contracts::ExecutionPlan,
    mut usage: aether_contracts::StandardizedUsage,
) {
    let (Some(d), Some(candidate)) = (current_request_diagnostics(), plan.candidate_id.as_ref())
    else {
        return;
    };
    usage.token_source = Some(aether_contracts::UsageTokenSource::Reported);
    d.inner
        .lock()
        .expect("request diagnostics")
        .reported_attempt_usage = Some((plan.request_id.clone(), candidate.clone(), usage));
}

pub(crate) fn reported_attempt_usage(
    request_id: &str,
    candidate_id: Option<&str>,
) -> Option<aether_contracts::StandardizedUsage> {
    let candidate_id = candidate_id?;
    let d = current_request_diagnostics()?;
    let inner = d.inner.lock().expect("request diagnostics");
    let (request, candidate, usage) = inner.reported_attempt_usage.as_ref()?;
    (request == request_id && candidate == candidate_id).then(|| usage.clone())
}

pub(crate) fn start_http_forward(tracks_write: bool) -> Option<Arc<HttpUpload>> {
    current_request_diagnostics()?.start_http_forward(Instant::now(), tracks_write)
}

pub(crate) fn record_client_body_received() {
    let at = Instant::now();
    let _ = REQUEST_DIAGNOSTICS.try_with(|d| d.client_body_received_at.set(at));
}

pub(crate) fn record_request_accepted_at(accepted_at: Instant) {
    if let Some(diagnostics) = current_request_diagnostics() {
        diagnostics.record_request_accepted_at(accepted_at);
    }
}

pub(crate) async fn observe_db_operation<F>(
    operation: &'static str,
    pool_summary: Option<DatabasePoolSummary>,
    future: F,
) -> F::Output
where
    F: Future,
{
    if let Some(summary) = pool_summary {
        record_db_pool_summary(summary);
    }
    let started_at = Instant::now();
    let output = future.await;
    record_db_timing_ms(operation, started_at.elapsed().as_millis() as u64);
    output
}

pub(crate) fn record_db_timing_ms(operation: &'static str, elapsed_ms: u64) {
    if let Some(diagnostics) = current_request_diagnostics() {
        diagnostics.record_db_timing_ms(operation, elapsed_ms);
    }
}

pub(crate) fn record_db_pool_summary(summary: DatabasePoolSummary) {
    if let Some(diagnostics) = current_request_diagnostics() {
        diagnostics.record_db_pool_summary(summary);
    }
}

pub(crate) fn attach_request_diagnostics_to_report_context(
    report_context: Option<Value>,
    diagnostics: Option<&Arc<RequestDiagnostics>>,
) -> Option<Value> {
    let db_timings_ms = diagnostics.and_then(|diagnostics| diagnostics.db_timings_metadata());
    let end_to_end_time_ms =
        diagnostics.and_then(|diagnostics| diagnostics.request_accepted_elapsed_ms());
    if db_timings_ms.is_none() && end_to_end_time_ms.is_none() {
        return report_context;
    }

    let mut object = match report_context {
        Some(Value::Object(object)) => object,
        Some(other) => Map::from_iter([("seed".to_string(), other)]),
        None => Map::new(),
    };
    if let Some(db_timings_ms) = db_timings_ms {
        object.insert("db_timings_ms".to_string(), db_timings_ms);
    }
    if let Some(end_to_end_time_ms) = end_to_end_time_ms {
        object.insert(
            "end_to_end_time_ms".to_string(),
            Value::from(end_to_end_time_ms),
        );
    }
    Some(Value::Object(object))
}

pub(crate) fn attach_request_diagnostics_and_candidate_timing_to_report_context(
    report_context: Option<Value>,
    diagnostics: Option<&Arc<RequestDiagnostics>>,
    candidate_elapsed_ms: Option<u64>,
    candidate_ttfb_ms: Option<u64>,
) -> Option<Value> {
    let end_to_end_time_ms =
        diagnostics.and_then(|diagnostics| diagnostics.request_accepted_elapsed_ms());
    let mut report_context =
        attach_request_diagnostics_to_report_context(report_context, diagnostics);
    let Some(end_to_end_first_byte_time_ms) =
        end_to_end_first_byte_time_ms(end_to_end_time_ms, candidate_elapsed_ms, candidate_ttfb_ms)
    else {
        return report_context;
    };

    let object = report_context
        .get_or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()?;
    object.insert(
        "end_to_end_first_byte_time_ms".to_string(),
        Value::from(end_to_end_first_byte_time_ms),
    );
    report_context
}

pub(crate) fn attach_request_diagnostics_and_candidate_start_timing_to_report_context(
    report_context: Option<Value>,
    diagnostics: Option<&Arc<RequestDiagnostics>>,
    candidate_started_at: Option<Instant>,
    candidate_ttfb_ms: Option<u64>,
) -> Option<Value> {
    let end_to_end_time_ms =
        diagnostics.and_then(|diagnostics| diagnostics.request_accepted_elapsed_ms());
    let candidate_started_elapsed_ms = diagnostics
        .zip(candidate_started_at)
        .and_then(|(diagnostics, started_at)| diagnostics.request_elapsed_ms_at(started_at));
    let mut report_context =
        attach_request_diagnostics_to_report_context(report_context, diagnostics);
    let Some(end_to_end_first_byte_time_ms) = end_to_end_first_byte_time_ms_from_candidate_start(
        end_to_end_time_ms,
        candidate_started_elapsed_ms,
        candidate_ttfb_ms,
    ) else {
        return report_context;
    };

    let object = report_context
        .get_or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()?;
    object.insert(
        "end_to_end_first_byte_time_ms".to_string(),
        Value::from(end_to_end_first_byte_time_ms),
    );
    report_context
}

pub(crate) fn attach_current_request_diagnostics_and_candidate_timing_to_report_context(
    report_context: Option<&Value>,
    candidate_elapsed_ms: Option<u64>,
    candidate_ttfb_ms: Option<u64>,
) -> Option<Value> {
    let diagnostics = current_request_diagnostics();
    attach_request_diagnostics_and_candidate_timing_to_report_context(
        report_context.cloned(),
        diagnostics.as_ref(),
        candidate_elapsed_ms,
        candidate_ttfb_ms,
    )
}

pub(crate) fn attach_current_request_diagnostics_and_candidate_start_timing_to_report_context(
    report_context: Option<&Value>,
    candidate_started_at: Instant,
    candidate_ttfb_ms: Option<u64>,
) -> Option<Value> {
    let diagnostics = current_request_diagnostics();
    attach_request_diagnostics_and_candidate_start_timing_to_report_context(
        report_context.cloned(),
        diagnostics.as_ref(),
        Some(candidate_started_at),
        candidate_ttfb_ms,
    )
}

fn end_to_end_first_byte_time_ms(
    end_to_end_time_ms: Option<u64>,
    candidate_elapsed_ms: Option<u64>,
    candidate_ttfb_ms: Option<u64>,
) -> Option<u64> {
    let end_to_end_time_ms = end_to_end_time_ms?;
    let candidate_elapsed_ms = candidate_elapsed_ms?;
    let candidate_ttfb_ms = candidate_ttfb_ms?;
    Some(
        end_to_end_time_ms
            .saturating_sub(candidate_elapsed_ms)
            .saturating_add(candidate_ttfb_ms)
            .min(end_to_end_time_ms),
    )
}

fn end_to_end_first_byte_time_ms_from_candidate_start(
    end_to_end_time_ms: Option<u64>,
    candidate_started_elapsed_ms: Option<u64>,
    candidate_ttfb_ms: Option<u64>,
) -> Option<u64> {
    let end_to_end_time_ms = end_to_end_time_ms?;
    let candidate_started_elapsed_ms = candidate_started_elapsed_ms?;
    let candidate_ttfb_ms = candidate_ttfb_ms?;
    Some(
        candidate_started_elapsed_ms
            .saturating_add(candidate_ttfb_ms)
            .min(end_to_end_time_ms),
    )
}

pub(crate) fn calibrate_candidate_first_byte_elapsed_ms(
    candidate_elapsed_at_result_ms: u64,
    execution_elapsed_ms: Option<u64>,
    execution_ttfb_ms: Option<u64>,
) -> Option<u64> {
    let execution_elapsed_ms = execution_elapsed_ms?;
    let execution_ttfb_ms = execution_ttfb_ms?;
    Some(
        candidate_elapsed_at_result_ms
            .saturating_sub(execution_elapsed_ms)
            .saturating_add(execution_ttfb_ms)
            .min(candidate_elapsed_at_result_ms),
    )
}

pub(crate) fn attach_current_request_diagnostics_to_report_context(
    report_context: Option<&Value>,
) -> Option<Value> {
    let diagnostics = current_request_diagnostics()?;
    attach_request_diagnostics_to_report_context(report_context.cloned(), Some(&diagnostics))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use serde_json::json;

    use super::{
        attach_request_diagnostics_and_candidate_start_timing_to_report_context,
        calibrate_candidate_first_byte_elapsed_ms,
        end_to_end_first_byte_time_ms_from_candidate_start, RequestDiagnostics,
    };

    #[test]
    fn late_upload_or_output_from_a_replaced_attempt_cannot_update_the_new_attempt() {
        let diagnostics = Arc::new(RequestDiagnostics::default());
        diagnostics.record_request_accepted_at(Instant::now());
        let (tx, rx) = std::sync::mpsc::channel();
        let first_tx = tx.clone();
        diagnostics.set_http_timing_publisher(move |v| first_tx.send(v).unwrap());
        let first = diagnostics
            .start_http_forward(Instant::now(), false)
            .unwrap();
        diagnostics.reset_http_upload();
        diagnostics.set_http_timing_publisher(move |v| tx.send(v).unwrap());
        let second = diagnostics
            .start_http_forward(Instant::now(), true)
            .unwrap();
        first.flushed();
        first.observe_output(Instant::now(), true);
        assert!(first.sent_at().is_none());
        second.flushed();
        let sent = second.sent_at().unwrap();
        second.observe_output(sent + Duration::from_secs(2), false);
        second.observe_output(sent + Duration::from_secs(5), true);
        second.observe_output(sent + Duration::from_secs(6), true);
        let events: Vec<_> = rx.try_iter().collect();
        assert_eq!(events.len(), 6);
        assert_eq!(events[1], json!({}));
        assert_eq!(events[2]["upload_tracking"], true);
        assert_eq!(events[4]["upload_ms"], events[3]["upload_ms"]);
        assert_eq!(events[4]["first_output_wait_ms"], 2000);
        assert!(events[4].get("first_text_wait_ms").is_none());
        assert_eq!(events[5]["first_output_wait_ms"], 2000);
        assert_eq!(events[5]["first_text_wait_ms"], 5000);
    }

    #[test]
    fn fallback_wait_starts_at_the_adopted_forward_and_survives_an_early_response() {
        let diagnostics = Arc::new(RequestDiagnostics::default());
        let accepted = Instant::now() - Duration::from_secs(10);
        let at = |ms| accepted + Duration::from_millis(ms);
        diagnostics.record_request_accepted_at(accepted);
        let (tx, rx) = std::sync::mpsc::channel();
        diagnostics.set_http_timing_publisher(move |event| tx.send(event).unwrap());
        let abandoned = diagnostics.start_http_forward(at(300), false).unwrap();
        let adopted = diagnostics.start_http_forward(at(1200), true).unwrap();
        abandoned.observe_output(at(1300), true);
        adopted.observe_output(at(4200), false);
        adopted.flushed();
        adopted.observe_output(at(6100), true);

        let events: Vec<_> = rx.try_iter().collect();
        assert_eq!(events.len(), 5);
        assert_eq!(events[1]["forward_start_ms"], 1200);
        assert_eq!(events[2]["first_output_wait_ms"], 3000);
        assert!(events[2].get("first_text_wait_ms").is_none());
        assert!(events[2].get("upload_ms").is_none());
        assert_eq!(events[3]["first_output_wait_ms"], 3000);
        assert_eq!(events[4]["first_output_wait_ms"], 3000);
        assert_eq!(events[4]["first_text_wait_ms"], 4900);
        assert!(events[3]["upload_ms"].as_u64().unwrap() >= 10_000);
        assert_eq!(adopted.wait_ms(at(4200)), Some(3000));
    }

    #[test]
    fn candidate_first_byte_calibration_includes_pre_transport_wait() {
        assert_eq!(
            calibrate_candidate_first_byte_elapsed_ms(826, Some(626), Some(120)),
            Some(320)
        );
    }

    #[test]
    fn end_to_end_first_byte_matches_candidate_ttfb_without_prior_retry() {
        assert_eq!(
            end_to_end_first_byte_time_ms_from_candidate_start(Some(626), Some(0), Some(120)),
            Some(120)
        );
    }

    #[test]
    fn end_to_end_first_byte_includes_time_spent_before_successful_retry() {
        assert_eq!(
            end_to_end_first_byte_time_ms_from_candidate_start(
                Some(10_626),
                Some(10_000),
                Some(120),
            ),
            Some(10_120)
        );
    }

    #[test]
    fn explicit_diagnostics_add_end_to_end_and_first_byte_timing() {
        let diagnostics = Arc::new(RequestDiagnostics::default());
        let accepted_at = Instant::now() - Duration::from_millis(1_000);
        let candidate_started_at = accepted_at + Duration::from_millis(800);
        diagnostics.record_request_accepted_at(accepted_at);

        let context = attach_request_diagnostics_and_candidate_start_timing_to_report_context(
            Some(json!({"candidate_index": 1})),
            Some(&diagnostics),
            Some(candidate_started_at),
            Some(50),
        )
        .expect("diagnostics context should build");

        let end_to_end = context["end_to_end_time_ms"]
            .as_u64()
            .expect("end-to-end timing should exist");
        let first_byte = context["end_to_end_first_byte_time_ms"]
            .as_u64()
            .expect("first-byte timing should exist");
        assert!(end_to_end >= 1_000);
        assert_eq!(first_byte, 850);
    }
}

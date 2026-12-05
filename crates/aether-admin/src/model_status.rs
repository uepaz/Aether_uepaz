use aether_data_contracts::repository::usage::StoredModelStatusSegmentRow;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const MODEL_STATUS_BAR_CONFIG_KEY: &str = "model_status_bar_config";
pub const MODEL_STATUS_RESET_TIMESTAMPS_KEY: &str = "model_status_reset_timestamps";
pub const MODEL_STATUS_RESET_KEY_PREFIX: &str = "model_status_reset_at:";

pub fn model_status_reset_config_key(global_model_id: &str) -> String {
    format!("{MODEL_STATUS_RESET_KEY_PREFIX}{global_model_id}")
}

pub const DEFAULT_MODEL_STATUS_LOOKBACK_HOURS: u32 = 6;
pub const DEFAULT_MODEL_STATUS_SEGMENTS: u32 = 12;
pub const MIN_MODEL_STATUS_LOOKBACK_HOURS: u32 = 1;
pub const MAX_MODEL_STATUS_LOOKBACK_HOURS: u32 = 168;
pub const MIN_MODEL_STATUS_SEGMENTS: u32 = 4;
pub const MAX_MODEL_STATUS_SEGMENTS: u32 = 48;

pub const MODEL_STATUS_RECENT_WINDOW_MS: u64 = 3_600_000;
pub const MODEL_STATUS_UNHEALTHY_CONSECUTIVE_FAILURES: u64 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatusBarConfig {
    pub lookback_hours: u32,
    pub segments: u32,
}

impl Default for ModelStatusBarConfig {
    fn default() -> Self {
        Self {
            lookback_hours: DEFAULT_MODEL_STATUS_LOOKBACK_HOURS,
            segments: DEFAULT_MODEL_STATUS_SEGMENTS,
        }
    }
}

pub fn validate_model_status_bar_config(
    lookback_hours: u32,
    segments: u32,
) -> Result<ModelStatusBarConfig, String> {
    if !(MIN_MODEL_STATUS_LOOKBACK_HOURS..=MAX_MODEL_STATUS_LOOKBACK_HOURS)
        .contains(&lookback_hours)
    {
        return Err(format!(
            "lookback_hours must be between {MIN_MODEL_STATUS_LOOKBACK_HOURS} and {MAX_MODEL_STATUS_LOOKBACK_HOURS}"
        ));
    }
    if !(MIN_MODEL_STATUS_SEGMENTS..=MAX_MODEL_STATUS_SEGMENTS).contains(&segments) {
        return Err(format!(
            "segments must be between {MIN_MODEL_STATUS_SEGMENTS} and {MAX_MODEL_STATUS_SEGMENTS}"
        ));
    }
    Ok(ModelStatusBarConfig {
        lookback_hours,
        segments,
    })
}

pub fn parse_model_status_bar_config(value: Option<&Value>) -> ModelStatusBarConfig {
    let Some(object) = value.and_then(Value::as_object) else {
        return ModelStatusBarConfig::default();
    };
    let lookback_hours = object
        .get("lookback_hours")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|v| {
            (MIN_MODEL_STATUS_LOOKBACK_HOURS..=MAX_MODEL_STATUS_LOOKBACK_HOURS).contains(v)
        })
        .unwrap_or(DEFAULT_MODEL_STATUS_LOOKBACK_HOURS);
    let segments = object
        .get("segments")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|v| (MIN_MODEL_STATUS_SEGMENTS..=MAX_MODEL_STATUS_SEGMENTS).contains(v))
        .unwrap_or(DEFAULT_MODEL_STATUS_SEGMENTS);
    ModelStatusBarConfig {
        lookback_hours,
        segments,
    }
}

pub fn parse_model_status_reset_timestamps(value: Option<&Value>) -> BTreeMap<String, u64> {
    let Some(object) = value.and_then(Value::as_object) else {
        return BTreeMap::new();
    };
    let mut map = BTreeMap::new();
    for (key, raw) in object {
        if let Some(ts) = raw.as_u64().filter(|ts| *ts > 0) {
            map.insert(key.clone(), ts);
        }
    }
    map
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelRuntimeStatus {
    Healthy,
    Degraded,
    Unhealthy,
    Unavailable,
    Disabled,
    Unknown,
}

impl ModelRuntimeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::Degraded => "degraded",
            Self::Unhealthy => "unhealthy",
            Self::Unavailable => "unavailable",
            Self::Disabled => "disabled",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelUnavailableReason {
    NoAvailableChannel,
    AllKeysCircuitOpen,
}

impl ModelUnavailableReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NoAvailableChannel => "no_available_channel",
            Self::AllKeysCircuitOpen => "all_keys_circuit_open",
        }
    }
}

pub struct ModelStatusEvaluationInput<'a> {
    pub is_active: bool,
    pub unavailable_reason: Option<ModelUnavailableReason>,
    pub aggregation_failed: bool,
    pub config: ModelStatusBarConfig,
    pub from_unix_ms: u64,
    pub to_unix_ms: u64,
    pub reset_at_unix_ms: Option<u64>,
    pub segment_rows: &'a [StoredModelStatusSegmentRow],
}

fn classify_segment(
    succeeded: u64,
    failed: u64,
    max_consecutive_failures: u64,
) -> ModelRuntimeStatus {
    let total = succeeded.saturating_add(failed);
    if total == 0 {
        // 无流量 / 待命直接显示绿色
        return ModelRuntimeStatus::Healthy;
    }
    if max_consecutive_failures >= MODEL_STATUS_UNHEALTHY_CONSECUTIVE_FAILURES {
        return ModelRuntimeStatus::Unhealthy;
    }
    let success_rate = succeeded as f64 / total as f64;
    if success_rate < 0.95 {
        ModelRuntimeStatus::Degraded
    } else {
        ModelRuntimeStatus::Healthy
    }
}

fn classify_latest_traffic_segment(
    by_segment: &BTreeMap<u32, &StoredModelStatusSegmentRow>,
    segments: u32,
) -> ModelRuntimeStatus {
    by_segment
        .iter()
        .rev()
        .find(|(&segment, row)| {
            segment < segments && row.succeeded_count.saturating_add(row.failed_count) > 0
        })
        .map(|(_, row)| {
            classify_segment(
                row.succeeded_count,
                row.failed_count,
                row.trailing_consecutive_failures,
            )
        })
        .unwrap_or(ModelRuntimeStatus::Healthy)
}

fn round_rate(succeeded: u64, total: u64) -> Option<f64> {
    if total == 0 {
        None
    } else {
        Some(((succeeded as f64 / total as f64) * 10_000.0).round() / 10_000.0)
    }
}

fn round_avg_latency(sum_ms: f64, samples: u64) -> Option<u64> {
    if samples == 0 || !sum_ms.is_finite() || sum_ms < 0.0 {
        None
    } else {
        Some((sum_ms / samples as f64).round() as u64)
    }
}

pub fn evaluate_model_status_payload(
    input: &ModelStatusEvaluationInput<'_>,
    include_admin_details: bool,
) -> Value {
    let segments = input
        .config
        .segments
        .clamp(MIN_MODEL_STATUS_SEGMENTS, MAX_MODEL_STATUS_SEGMENTS);
    let width_ms = input
        .to_unix_ms
        .saturating_sub(input.from_unix_ms)
        .div_ceil(u64::from(segments))
        .max(1);

    let forced_status = if !input.is_active {
        Some(ModelRuntimeStatus::Disabled)
    } else if input.unavailable_reason.is_some() {
        Some(ModelRuntimeStatus::Unavailable)
    } else if input.aggregation_failed {
        Some(ModelRuntimeStatus::Unknown)
    } else {
        None
    };

    let mut by_segment = BTreeMap::<u32, &StoredModelStatusSegmentRow>::new();
    let mut full_succeeded = 0u64;
    let mut full_failed = 0u64;
    let mut total_latency_sum = 0.0f64;
    let mut total_latency_samples = 0u64;

    if forced_status.is_none() {
        for row in input.segment_rows {
            by_segment.insert(row.segment, row);
            full_succeeded = full_succeeded.saturating_add(row.succeeded_count);
            full_failed = full_failed.saturating_add(row.failed_count);
            total_latency_sum += row.latency_sum_ms;
            total_latency_samples = total_latency_samples.saturating_add(row.latency_sample_count);
        }
    }

    let overall_status = forced_status
        .unwrap_or_else(|| classify_latest_traffic_segment(&by_segment, segments));
    let full_total = full_succeeded.saturating_add(full_failed);

    let mut buckets = Vec::with_capacity(segments as usize);
    for idx in 0..segments {
        let bucket_from = input.from_unix_ms.saturating_add(u64::from(idx) * width_ms);
        let bucket_to = bucket_from
            .saturating_add(width_ms)
            .min(input.to_unix_ms);
        let (bucket_status, req_count, fail_count, rate, avg_lat) =
            if let Some(status) = forced_status {
                (status, 0, 0, None, None)
            } else if let Some(row) = by_segment.get(&idx) {
                let total = row.succeeded_count.saturating_add(row.failed_count);
                (
                    classify_segment(
                        row.succeeded_count,
                        row.failed_count,
                        row.trailing_consecutive_failures,
                    ),
                    total,
                    row.failed_count,
                    round_rate(row.succeeded_count, total),
                    round_avg_latency(row.latency_sum_ms, row.latency_sample_count),
                )
            } else {
                (ModelRuntimeStatus::Healthy, 0, 0, None, None)
            };

        let mut bucket_obj = json!({
            "status": bucket_status.as_str(),
            "from_unix_ms": bucket_from,
            "to_unix_ms": bucket_to,
            "has_traffic": req_count > 0,
            "success_rate": rate,
            "avg_latency_ms": avg_lat,
        });
        if include_admin_details {
            if let Some(map) = bucket_obj.as_object_mut() {
                map.insert("request_count".to_string(), json!(req_count));
                map.insert("failed_count".to_string(), json!(fail_count));
            }
        }
        buckets.push(bucket_obj);
    }

    let mut payload = json!({
        "status": overall_status.as_str(),
        "lookback_hours": input.config.lookback_hours,
        "segments": segments,
        "has_traffic": full_total > 0,
        "success_rate": round_rate(full_succeeded, full_total),
        "avg_latency_ms": round_avg_latency(total_latency_sum, total_latency_samples),
        "buckets": buckets,
    });

    if include_admin_details {
        if let Some(map) = payload.as_object_mut() {
            map.insert("request_count".to_string(), json!(full_total));
            map.insert("failed_count".to_string(), json!(full_failed));
            map.insert(
                "unavailable_reason".to_string(),
                json!(input.unavailable_reason.map(ModelUnavailableReason::as_str)),
            );
            map.insert("reset_at_unix_ms".to_string(), json!(input.reset_at_unix_ms));
        }
    }

    payload
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        segment: u32,
        succeeded_count: u64,
        failed_count: u64,
        max_consecutive_failures: u64,
        trailing_consecutive_failures: u64,
    ) -> StoredModelStatusSegmentRow {
        StoredModelStatusSegmentRow {
            model_name: "gpt-4.1".into(),
            segment,
            succeeded_count,
            failed_count,
            max_consecutive_failures,
            trailing_consecutive_failures,
            recent_succeeded_count: 0,
            recent_failed_count: 0,
            latency_sum_ms: (succeeded_count + failed_count) as f64 * 500.0,
            latency_sample_count: succeeded_count + failed_count,
        }
    }

    #[test]
    fn idle_routable_model_is_all_green() {
        let payload = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: None,
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &[],
            },
            false,
        );

        assert_eq!(payload["status"], "healthy");
        assert_eq!(payload["has_traffic"], false);
        assert!(payload["success_rate"].is_null());
        let buckets = payload["buckets"].as_array().unwrap();
        assert_eq!(buckets.len(), 12);
        assert!(buckets.iter().all(|b| b["status"] == "healthy"));
        assert!(payload.get("unavailable_reason").is_none());
        assert!(payload.get("request_count").is_none());
    }

    #[test]
    fn fewer_than_ten_consecutive_failures_is_degraded_not_unhealthy() {
        let rows = [row(11, 0, 9, 9, 9)];
        let payload = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: None,
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &rows,
            },
            true,
        );

        assert_eq!(payload["status"], "degraded");
        assert_eq!(payload["buckets"][11]["status"], "degraded");
        assert_eq!(payload["buckets"][0]["status"], "healthy");
        assert_eq!(payload["request_count"], 9);
        assert_eq!(payload["failed_count"], 9);
    }

    #[test]
    fn ten_or_more_consecutive_failures_marks_unhealthy() {
        let rows = [row(11, 20, 10, 10, 10)];
        let payload = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: None,
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &rows,
            },
            true,
        );

        assert_eq!(payload["status"], "unhealthy");
        assert_eq!(payload["buckets"][11]["status"], "unhealthy");
    }

    #[test]
    fn same_segment_recovery_after_ten_consecutive_failures_clears_unhealthy() {
        // 同一分段先连败 10 次，随后连续成功 200 次：该分段块与总体标签均恢复正常
        let recovered_healthy = [row(11, 200, 10, 10, 0)];
        let payload_healthy = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: None,
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &recovered_healthy,
            },
            true,
        );
        assert_eq!(payload_healthy["buckets"][11]["status"], "healthy");
        assert_eq!(payload_healthy["status"], "healthy");

        // 同一分段先连败 10 次，随后成功 5 次（成功率 33.3% < 95%）：该分段块与总体标签均降为波动
        let recovered_degraded = [row(11, 5, 10, 10, 0)];
        let payload_degraded = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: None,
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &recovered_degraded,
            },
            true,
        );
        assert_eq!(payload_degraded["buckets"][11]["status"], "degraded");
        assert_eq!(payload_degraded["status"], "degraded");
    }

    #[test]
    fn overall_status_follows_latest_segment_with_traffic() {
        let recovered_rows = [
            row(2, 0, 10, 10, 10), // earlier red outage (10 consecutive failures)
            row(6, 5, 0, 0, 0),    // later segment with 100% success, trailing segments idle
        ];
        let recovered_payload = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: None,
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &recovered_rows,
            },
            true,
        );

        assert_eq!(recovered_payload["buckets"][2]["status"], "unhealthy");
        assert_eq!(recovered_payload["buckets"][6]["status"], "healthy");
        assert_eq!(recovered_payload["status"], "healthy");

        let still_failing_rows = [row(3, 2, 12, 10, 10)];
        let still_failing_payload = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: None,
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &still_failing_rows,
            },
            true,
        );

        assert_eq!(still_failing_payload["buckets"][3]["status"], "unhealthy");
        assert_eq!(still_failing_payload["status"], "unhealthy");
    }

    #[test]
    fn unavailable_and_disabled_override_traffic_and_hide_admin_fields_for_users() {
        let rows = [row(11, 10, 0, 0, 0)];
        let unavailable_admin = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: Some(ModelUnavailableReason::AllKeysCircuitOpen),
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &rows,
            },
            true,
        );
        assert_eq!(unavailable_admin["status"], "unavailable");
        assert_eq!(
            unavailable_admin["unavailable_reason"],
            "all_keys_circuit_open"
        );
        assert!(unavailable_admin["buckets"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b["status"] == "unavailable"));

        let unavailable_user = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: Some(ModelUnavailableReason::NoAvailableChannel),
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &rows,
            },
            false,
        );
        assert_eq!(unavailable_user["status"], "unavailable");
        assert!(unavailable_user.get("unavailable_reason").is_none());

        let disabled = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: false,
                unavailable_reason: None,
                aggregation_failed: false,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &rows,
            },
            true,
        );
        assert_eq!(disabled["status"], "disabled");
        assert!(disabled["buckets"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b["status"] == "disabled"));
    }

    #[test]
    fn config_parsing_and_validation_enforce_bounds() {
        assert_eq!(
            parse_model_status_bar_config(None),
            ModelStatusBarConfig {
                lookback_hours: 6,
                segments: 12,
            }
        );
        assert_eq!(
            parse_model_status_bar_config(Some(&json!({ "lookback_hours": 24, "segments": 18 }))),
            ModelStatusBarConfig {
                lookback_hours: 24,
                segments: 18,
            }
        );
        assert_eq!(
            parse_model_status_bar_config(Some(&json!({ "lookback_hours": 999, "segments": 2 }))),
            ModelStatusBarConfig::default()
        );
        assert!(validate_model_status_bar_config(0, 12).is_err());
        assert!(validate_model_status_bar_config(6, 3).is_err());
        assert!(validate_model_status_bar_config(12, 24).is_ok());
    }

    #[test]
    fn aggregation_failure_returns_unknown_status_instead_of_false_green() {
        let payload = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: true,
                unavailable_reason: None,
                aggregation_failed: true,
                config: ModelStatusBarConfig::default(),
                from_unix_ms: 0,
                to_unix_ms: 6 * 3_600_000,
                reset_at_unix_ms: None,
                segment_rows: &[],
            },
            false,
        );
        assert_eq!(payload["status"], "unknown");
        assert!(payload["buckets"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b["status"] == "unknown"));
    }
}

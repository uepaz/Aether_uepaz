use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatusQueryTarget {
    pub model_name: String,
    #[serde(default)]
    pub reset_after_unix_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatusTimelineQuery {
    pub from_unix_ms: u64,
    pub to_unix_ms: u64,
    pub recent_from_unix_ms: u64,
    pub segments: u32,
    pub models: Vec<ModelStatusQueryTarget>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StoredModelStatusSegmentRow {
    pub model_name: String,
    pub segment: u32,
    pub succeeded_count: u64,
    pub failed_count: u64,
    #[serde(default)]
    pub max_consecutive_failures: u64,
    #[serde(default)]
    pub trailing_consecutive_failures: u64,
    pub recent_succeeded_count: u64,
    pub recent_failed_count: u64,
    pub latency_sum_ms: f64,
    pub latency_sample_count: u64,
}

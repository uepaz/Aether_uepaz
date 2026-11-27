use std::sync::Arc;
use std::time::Instant;

use aether_data_contracts::repository::usage::StoredRequestUsageAudit;
use dashmap::{mapref::entry::Entry, DashMap};

/// A candidate can finish before the downstream response or before a retry.
/// Tracked rounds have their own terminal usage event.
pub(crate) fn needs_candidate_terminal_status(item: &StoredRequestUsageAudit) -> bool {
    matches!(item.status.as_str(), "pending" | "streaming")
        && item
            .request_metadata
            .as_ref()
            .and_then(|metadata| metadata.pointer("/stream_timing/confirmed_elapsed_ms"))
            .and_then(serde_json::Value::as_u64)
            .is_none()
}

/// Only the process delivering the response can confirm that it is still running.
#[derive(Debug, Clone, Default)]
pub(crate) struct LiveRequestClocks(Arc<DashMap<Arc<str>, Instant>>);

#[derive(Debug)]
pub(crate) struct LiveRequestClock {
    clocks: LiveRequestClocks,
    id: Arc<str>,
}

impl LiveRequestClocks {
    pub(crate) fn start(&self, id: &str, start: Instant) -> Option<LiveRequestClock> {
        let id: Arc<str> = Arc::from(id);
        let Entry::Vacant(entry) = self.0.entry(id.clone()) else {
            return None;
        };
        entry.insert(start);
        Some(LiveRequestClock {
            clocks: self.clone(),
            id,
        })
    }

    fn elapsed_ms(&self, id: &str) -> Option<u64> {
        // Sample under the map read guard. Dropping the delivery guard fences
        // all active samples before the downstream end timestamp is taken.
        self.0
            .get(id)
            .map(|start| start.elapsed().as_millis() as u64)
    }

    pub(crate) fn annotate(&self, items: &mut [StoredRequestUsageAudit]) {
        for item in items {
            if !matches!(item.status.as_str(), "pending" | "streaming") {
                continue;
            }
            if let Some(ms) = self.elapsed_ms(&item.request_id) {
                let metadata = item
                    .request_metadata
                    .get_or_insert_with(|| serde_json::json!({}));
                metadata["stream_timing"]["confirmed_elapsed_ms"] = ms.into();
            }
        }
    }
}

impl Drop for LiveRequestClock {
    fn drop(&mut self) {
        self.clocks.0.remove(&self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn active_samples_stop_at_handoff_and_retries_share_the_round_start() {
        let clocks = LiveRequestClocks::default();
        let start = Instant::now() - Duration::from_secs(3);
        let first = clocks.start("round", start).unwrap();
        assert!(clocks.start("round", Instant::now()).is_none());
        assert!(clocks.elapsed_ms("round").unwrap() >= 3000);
        drop(first);
        let retry = clocks.start("round", start).unwrap();
        let last_poll = clocks.elapsed_ms("round").unwrap();
        drop(retry);
        assert!(last_poll <= start.elapsed().as_millis() as u64);
        assert!(clocks.elapsed_ms("round").is_none());
    }
}

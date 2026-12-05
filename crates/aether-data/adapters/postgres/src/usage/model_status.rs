use super::SqlxUsageReadRepository;
use crate::error::SqlxResultExt;
use aether_data_contracts::repository::usage::{
    ModelStatusTimelineQuery, StoredModelStatusSegmentRow,
};
use aether_data_contracts::DataLayerError;
use chrono::{DateTime, Utc};
use sqlx::Row;

impl SqlxUsageReadRepository {
    pub async fn summarize_model_status_timeline(
        &self,
        query: &ModelStatusTimelineQuery,
    ) -> Result<Vec<StoredModelStatusSegmentRow>, DataLayerError> {
        if query.models.is_empty() {
            return Ok(Vec::new());
        }
        if query.from_unix_ms >= query.to_unix_ms
            || query.to_unix_ms - query.from_unix_ms > 31 * 86_400_000
            || query.segments == 0
            || query.segments > 48
            || query.to_unix_ms > 253_402_300_799_000
        {
            return Err(DataLayerError::InvalidInput(
                "invalid model status timeline window".into(),
            ));
        }

        let from_at = DateTime::<Utc>::from_timestamp_millis(query.from_unix_ms as i64)
            .ok_or_else(|| DataLayerError::InvalidInput("invalid from_unix_ms".into()))?;
        let to_at = DateTime::<Utc>::from_timestamp_millis(query.to_unix_ms as i64)
            .ok_or_else(|| DataLayerError::InvalidInput("invalid to_unix_ms".into()))?;
        let recent_from_ms = query
            .recent_from_unix_ms
            .clamp(query.from_unix_ms, query.to_unix_ms);
        let recent_from_at = DateTime::<Utc>::from_timestamp_millis(recent_from_ms as i64)
            .ok_or_else(|| DataLayerError::InvalidInput("invalid recent_from_unix_ms".into()))?;

        let mut model_names = Vec::with_capacity(query.models.len());
        let mut reset_after_unix_ms = Vec::with_capacity(query.models.len());
        for target in &query.models {
            model_names.push(target.model_name.clone());
            reset_after_unix_ms.push(target.reset_after_unix_ms.unwrap_or(0) as i64);
        }

        let width_ms = (query.to_unix_ms - query.from_unix_ms)
            .div_ceil(u64::from(query.segments))
            .max(1);

        let sql = r#"
WITH requested(model_name, reset_after_at) AS (
  SELECT m, TO_TIMESTAMP(r::double precision / 1000.0)
  FROM UNNEST($3::text[], $4::bigint[]) AS t(m, r)
), scoped AS (
  SELECT
    u.model::text AS model_name,
    u.request_id::text AS request_id,
    u.created_at,
    LEAST(
      $5 - 1,
      GREATEST(0, FLOOR(EXTRACT(EPOCH FROM (u.created_at - $1)) * 1000.0 / $6)::integer)
    ) AS segment,
    (u.status = 'completed') AS is_success,
    (u.status IN ('failed','cancelled') AND NOT ((
      (u.status = 'cancelled' AND u.failure_origin = 'client')
      OR u.failure_reason = 'candidate_list_empty'
      OR COALESCE(
        rs.local_execution_runtime_miss_reason,
        raw_u.request_metadata::jsonb->>'local_execution_runtime_miss_reason'
      ) = 'candidate_list_empty'
      OR (u.failure_origin = 'client' AND (
        u.failure_stage IN ('authentication','admission')
        OR u.failure_reason IN ('invalid_input','invalid_credentials','quota_exceeded','policy_rejection')
      ))
    ) IS TRUE)) AS is_failure,
    u.response_time_ms
  FROM usage_analytics_facts_v1 u
  JOIN requested req ON req.model_name = u.model
  LEFT JOIN public.usage_routing_snapshots rs ON rs.request_id = u.request_id
  LEFT JOIN public.usage raw_u ON raw_u.request_id = u.request_id AND rs.request_id IS NULL
  WHERE u.created_at >= $1
    AND u.created_at < $2
    AND u.created_at >= req.reset_after_at
    AND u.record_kind <> 'session'
), eligible AS (
  SELECT
    model_name,
    request_id,
    created_at,
    segment,
    is_success,
    is_failure,
    response_time_ms,
    SUM(CASE WHEN is_success THEN 1 ELSE 0 END) OVER (
      PARTITION BY model_name
      ORDER BY created_at ASC, request_id ASC
      ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS success_group
  FROM scoped
  WHERE is_success OR is_failure
), streaked AS (
  SELECT
    model_name,
    created_at,
    segment,
    is_success,
    is_failure,
    response_time_ms,
    ROW_NUMBER() OVER (
      PARTITION BY model_name, segment
      ORDER BY created_at DESC, request_id DESC
    ) AS seg_rev_rn,
    CASE
      WHEN is_failure THEN
        SUM(CASE WHEN is_failure THEN 1 ELSE 0 END) OVER (
          PARTITION BY model_name, success_group
          ORDER BY created_at ASC, request_id ASC
          ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        )
      ELSE 0
    END AS consecutive_failures
  FROM eligible
)
SELECT
  model_name,
  segment,
  count(*) FILTER (WHERE is_success)::bigint AS succeeded_count,
  count(*) FILTER (WHERE is_failure)::bigint AS failed_count,
  COALESCE(max(consecutive_failures), 0)::bigint AS max_consecutive_failures,
  COALESCE(max(consecutive_failures) FILTER (WHERE seg_rev_rn = 1), 0)::bigint AS trailing_consecutive_failures,
  count(*) FILTER (WHERE is_success AND created_at >= $7)::bigint AS recent_succeeded_count,
  count(*) FILTER (WHERE is_failure AND created_at >= $7)::bigint AS recent_failed_count,
  COALESCE(sum(response_time_ms), 0)::double precision AS latency_sum_ms,
  count(response_time_ms)::bigint AS latency_sample_count
FROM streaked
GROUP BY model_name, segment
"#;

        let rows = sqlx::query(sql)
            .bind(from_at)
            .bind(to_at)
            .bind(&model_names)
            .bind(&reset_after_unix_ms)
            .bind(query.segments as i32)
            .bind(width_ms as f64)
            .bind(recent_from_at)
            .fetch_all(&self.pool)
            .await
            .map_postgres_err()?;

        let mut results = Vec::with_capacity(rows.len());
        for row in rows {
            results.push(StoredModelStatusSegmentRow {
                model_name: row.try_get("model_name").map_postgres_err()?,
                segment: row
                    .try_get::<i32, _>("segment")
                    .map_postgres_err()?
                    .max(0) as u32,
                succeeded_count: row
                    .try_get::<i64, _>("succeeded_count")
                    .map_postgres_err()?
                    .max(0) as u64,
                failed_count: row
                    .try_get::<i64, _>("failed_count")
                    .map_postgres_err()?
                    .max(0) as u64,
                max_consecutive_failures: row
                    .try_get::<i64, _>("max_consecutive_failures")
                    .map_postgres_err()?
                    .max(0) as u64,
                trailing_consecutive_failures: row
                    .try_get::<i64, _>("trailing_consecutive_failures")
                    .map_postgres_err()?
                    .max(0) as u64,
                recent_succeeded_count: row
                    .try_get::<i64, _>("recent_succeeded_count")
                    .map_postgres_err()?
                    .max(0) as u64,
                recent_failed_count: row
                    .try_get::<i64, _>("recent_failed_count")
                    .map_postgres_err()?
                    .max(0) as u64,
                latency_sum_ms: row.try_get("latency_sum_ms").map_postgres_err()?,
                latency_sample_count: row
                    .try_get::<i64, _>("latency_sample_count")
                    .map_postgres_err()?
                    .max(0) as u64,
            });
        }
        Ok(results)
    }
}

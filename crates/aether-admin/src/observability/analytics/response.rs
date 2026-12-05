use super::OverviewRequest;
use aether_data_contracts::repository::usage::{
    StoredUsageAnalytics, UsageAnalyticsConsumption, UsageAnalyticsMetrics,
    UsageAnalyticsUserFinance, UsageAnalyticsUserPayments, UsageAnalyticsView,
    USAGE_ANALYTICS_VERSION,
};
use chrono::{DateTime, Utc};
use serde_json::{json, Value};

pub fn amount(value: &Option<String>, basis: &str, complete: bool) -> Value {
    json!({
        "value": value, "currency": "USD", "basis": basis,
        "status": if value.is_none() { "unknown" } else if complete { "known" } else { "known_subtotal" },
    })
}

pub fn metrics_value(metrics: &UsageAnalyticsMetrics) -> Value {
    let terminal = metrics
        .successful_request_count
        .saturating_add(metrics.failed_request_count)
        .saturating_add(metrics.cancelled_request_count);
    let priced = metrics.pricing_available_count == metrics.request_count;
    let allocated = metrics.allocation_available_count == metrics.request_count;
    let tokens_available = metrics.request_count == 0 || metrics.usage_available_count > 0;
    let usage_source =
        if metrics.request_count == 0 || metrics.unknown_usage_count == metrics.request_count {
            "unknown"
        } else if metrics.reported_usage_count == metrics.request_count {
            "reported"
        } else if metrics.estimated_usage_count == metrics.request_count {
            "estimated"
        } else {
            "mixed"
        };
    json!({
        "request_count": metrics.request_count,
        "successful_request_count": metrics.successful_request_count,
        "failed_request_count": metrics.failed_request_count,
        "cancelled_request_count": metrics.cancelled_request_count,
        "in_flight_request_count": metrics.in_flight_request_count,
        "slow_request_count": metrics.slow_request_count,
        "unclassified_failure_count": metrics.failed_request_count.saturating_sub(metrics.classified_failure_count),
        "input_tokens": tokens_available.then_some(metrics.input_tokens),
        "output_tokens": tokens_available.then_some(metrics.output_tokens),
        "total_tokens": tokens_available.then_some(metrics.total_tokens),
        "usage_source": usage_source,
        "usage_source_counts": {
            "reported": metrics.reported_usage_count,
            "estimated": metrics.estimated_usage_count,
            "mixed": metrics.mixed_usage_count,
            "unknown": metrics.unknown_usage_count,
        },
        "usage_active_users": metrics.usage_active_users,
        "enabled_users": metrics.enabled_users,
        "success_rate": {
            "value": (terminal > 0).then(|| metrics.successful_request_count as f64 / terminal as f64),
            "numerator": metrics.successful_request_count, "denominator": terminal,
        },
        "latency_ms": {
            "avg": (metrics.latency_sample_count > 0).then(|| metrics.latency_sum_ms / metrics.latency_sample_count as f64),
            "p50": metrics.latency_p50_ms, "p95": metrics.latency_p95_ms, "p99": metrics.latency_p99_ms,
            "sample_count": metrics.latency_sample_count,
        },
        "rated_amount": amount(&metrics.rated_amount, "rated", priced),
        "billable_amount": amount(&metrics.billable_amount, "billable", priced),
        "quota_covered_amount": amount(&metrics.quota_covered_amount, "quota_covered", allocated),
        "wallet_consumed_amount": amount(&metrics.wallet_consumed_amount, "wallet_consumed", allocated),
        "wallet_debit_amount": amount(&metrics.wallet_debit_amount, "wallet_debit", allocated),
        "wallet_recharge_debit_amount": amount(&metrics.wallet_recharge_debit_amount, "wallet_recharge_debit", allocated),
        "wallet_gift_debit_amount": amount(&metrics.wallet_gift_debit_amount, "wallet_gift_debit", allocated),
        "wallet_overdraft_amount": amount(&metrics.wallet_overdraft_amount, "wallet_overdraft", allocated),
    })
}

pub fn envelope(request: &OverviewRequest, snapshot: &StoredUsageAnalytics, data: Value) -> Value {
    let query = &request.query;
    let metrics = &snapshot.summary;
    let complete = snapshot.unrecoverable_bucket_count == 0
        && metrics.usage_available_count == metrics.request_count
        && metrics.pricing_available_count == metrics.request_count
        && metrics.settled_count == metrics.request_count
        && metrics.allocation_available_count == metrics.request_count;
    json!({
        "meta": {
            "schema_version": 1, "metric_version": USAGE_ANALYTICS_VERSION,
            "scope": if let Some(id) = &query.actor_user_id {
                json!({"kind": "employee", "user_id": id})
            } else if let Some(id) = &query.credential_owner_id {
                json!({"kind": "credential_owner", "user_id": id})
            } else { json!({"kind": "installation"}) },
            "range": {
                "from": rfc3339(query.from_unix_ms), "to": rfc3339(query.to_unix_ms),
                "timezone": query.timezone, "time_basis": "request_started_at",
            },
            "generated_at": snapshot.generated_at, "data_through": snapshot.data_through,
            "read_revision": snapshot.read_revision,
            "projection": snapshot.coverage,
            "amount_basis": request.amount_basis,
            "coverage": {
                "status": if complete { "complete" } else { "partial" },
                "request_count": metrics.request_count,
                "usage_available_count": metrics.usage_available_count,
                "pricing_available_count": metrics.pricing_available_count,
                "settled_count": metrics.settled_count,
                "allocation_available_count": metrics.allocation_available_count,
                "attribution_available_count": metrics.trusted_attribution_count,
                "classified_failure_count": metrics.classified_failure_count,
                "unrecoverable_bucket_count": snapshot.unrecoverable_bucket_count,
            },
        },
        "data": data,
    })
}

pub fn page_value(request: &OverviewRequest, snapshot: &StoredUsageAnalytics) -> Value {
    let items: Vec<Value> = match request.query.view {
        UsageAnalyticsView::Users => snapshot
            .users
            .iter()
            .map(|row| {
                let mut value = metrics_value(&row.metrics);
                value["user_id"] = json!(row.user_id);
                value["username"] = json!(row.username);
                value["email"] = json!(row.email);
                value["is_active"] = json!(row.is_active);
                value["last_used_at"] = json!(row.last_used_at);
                value["active_days"] = json!(row.active_days);
                value["finance"] = user_finance_value(row.finance.as_ref());
                value
            })
            .collect(),
        UsageAnalyticsView::Consumption => {
            snapshot.consumption.iter().map(consumption_value).collect()
        }
        _ => snapshot
            .rows
            .iter()
            .map(|row| {
                let mut value = metrics_value(&row.metrics);
                value["id"] = json!(row.id);
                value["label"] = json!(row.label);
                value["bucket_start"] = json!(row.bucket_start);
                value
            })
            .collect(),
    };
    let mut page = json!({ "items": items, "total": snapshot.total, "limit": request.query.limit, "offset": request.query.offset });
    if request.query.view == UsageAnalyticsView::Users {
        page["summary"] = snapshot
            .user_summary
            .as_ref()
            .map(|summary| {
                let mut value = metrics_value(&summary.metrics);
                value["user_count"] = json!(summary.user_count);
                value["active_user_count"] = json!(summary.active_user_count);
                value
            })
            .unwrap_or(Value::Null);
        page["finance_summary"] = user_finance_value(snapshot.user_finance_summary.as_ref());
    }
    page
}

pub fn user_finance_value(finance: Option<&UsageAnalyticsUserFinance>) -> Value {
    let Some(finance) = finance else {
        return Value::Null;
    };
    json!({
        "wallet_balance": amount(&finance.wallet_balance, "wallet_balance", true),
        "recharge_balance": amount(&finance.recharge_balance, "recharge_balance", true),
        "gift_balance": amount(&finance.gift_balance, "gift_balance", true),
        "recharge_amount": amount(&finance.recharge_amount, "credited_wallet_recharge", true),
        "recharge_count": finance.recharge_count,
        "plan_purchase_amount": amount(&finance.plan_purchase_amount, "credited_plan_purchase", true),
        "plan_purchase_count": finance.plan_purchase_count,
        "gift_credit_amount": amount(&finance.gift_credit_amount, "credited_gift_order", true),
        "gift_credit_count": finance.gift_credit_count,
        "balance_time_basis": "current",
        "payment_time_basis": "credited_at",
    })
}

pub fn user_payments_value(payments: Option<&UsageAnalyticsUserPayments>) -> Value {
    let Some(payments) = payments else {
        return Value::Null;
    };
    let items: Vec<Value> = payments
        .items
        .iter()
        .map(|payment| {
            json!({
                "id": payment.id, "order_no": payment.order_no, "kind": payment.kind,
                "amount": amount(&Some(payment.amount.clone()), "credited_order", true),
                "payment_method": payment.payment_method, "credited_at": payment.credited_at,
            })
        })
        .collect();
    json!({ "items": items, "total": payments.total, "limit": payments.limit, "offset": payments.offset })
}

pub fn consumption_value(row: &UsageAnalyticsConsumption) -> Value {
    json!({
        "id": row.id, "request_id": row.request_id, "started_at": row.started_at,
        "user_id": row.user_id, "credential_owner_id": row.credential_owner_id,
        "model": row.model, "provider": row.provider, "provider_id": row.provider_id,
        "api_key_id": row.api_key_id,
        "status": row.status, "settlement_status": row.settlement_status,
        "attribution_kind": row.attribution_kind, "attribution_source": row.attribution_source,
        "rated_amount": amount(&row.rated_amount, "rated", true),
        "billable_amount": amount(&row.billable_amount, "billable", true),
        "quota_covered_amount": amount(&row.quota_covered_amount, "quota_covered", true),
        "wallet_consumed_amount": amount(&row.wallet_consumed_amount, "wallet_consumed", true),
        "wallet_debit_amount": amount(&row.wallet_debit_amount, "wallet_debit", true),
    })
}

fn rfc3339(millis: u64) -> Option<String> {
    DateTime::<Utc>::from_timestamp_millis(millis as i64).map(|value| value.to_rfc3339())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_finance_preserves_unknown_sources_and_distinct_payment_bases() {
        assert!(user_finance_value(None).is_null());
        assert!(user_payments_value(None).is_null());
        let finance = UsageAnalyticsUserFinance {
            wallet_balance: Some("15.00000000".into()),
            recharge_amount: Some("100.00000000".into()),
            recharge_count: 2,
            plan_purchase_amount: Some("25.00000000".into()),
            plan_purchase_count: 1,
            gift_credit_amount: Some("7.00000000".into()),
            gift_credit_count: 1,
            ..Default::default()
        };
        let value = user_finance_value(Some(&finance));
        assert_eq!(value["wallet_balance"]["value"], "15.00000000");
        assert_eq!(value["recharge_amount"]["value"], "100.00000000");
        assert_eq!(
            value["plan_purchase_amount"]["basis"],
            "credited_plan_purchase"
        );
        assert_eq!(value["gift_credit_amount"]["basis"], "credited_gift_order");
        assert_eq!(value["gift_balance"]["status"], "unknown");
        assert_eq!(value["balance_time_basis"], "current");
        assert_eq!(value["payment_time_basis"], "credited_at");
    }

    #[test]
    fn unknown_money_and_zero_denominators_stay_unknown() {
        let metrics = UsageAnalyticsMetrics {
            request_count: 3,
            in_flight_request_count: 3,
            ..Default::default()
        };
        let value = metrics_value(&metrics);
        assert!(value["success_rate"]["value"].is_null());
        assert!(value["latency_ms"]["avg"].is_null());
        assert!(value["total_tokens"].is_null());
        assert!(value["billable_amount"]["value"].is_null());
        assert_eq!(value["billable_amount"]["status"], "unknown");
    }

    #[test]
    fn known_subtotal_and_cancelled_consumption_remain_visible() {
        let metrics = UsageAnalyticsMetrics {
            request_count: 4,
            successful_request_count: 2,
            cancelled_request_count: 1,
            in_flight_request_count: 1,
            pricing_available_count: 2,
            billable_amount: Some("1.25000000".into()),
            ..Default::default()
        };
        let value = metrics_value(&metrics);
        assert_eq!(value["success_rate"]["denominator"], 3);
        assert_eq!(value["billable_amount"]["status"], "known_subtotal");
        assert_eq!(value["billable_amount"]["value"], "1.25000000");
    }
}

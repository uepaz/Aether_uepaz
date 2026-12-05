use crate::handlers::shared::provider_catalog_key_supports_format;
use crate::AppState;
use aether_admin::model_status::{
    evaluate_model_status_payload, parse_model_status_bar_config,
    parse_model_status_reset_timestamps, ModelStatusBarConfig, ModelStatusEvaluationInput,
    ModelUnavailableReason, MODEL_STATUS_BAR_CONFIG_KEY, MODEL_STATUS_RECENT_WINDOW_MS,
    MODEL_STATUS_RESET_KEY_PREFIX, MODEL_STATUS_RESET_TIMESTAMPS_KEY,
};
use aether_data_contracts::repository::global_models::StoredAdminProviderModel;
use aether_data_contracts::repository::provider_catalog::{
    StoredProviderCatalogEndpoint, StoredProviderCatalogKey, StoredProviderCatalogProvider,
};
use aether_data_contracts::repository::usage::{
    ModelStatusQueryTarget, ModelStatusTimelineQuery, StoredModelStatusSegmentRow,
};
use aether_scheduler_core::{is_provider_key_circuit_open_at, matches_model_mapping};
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) struct ModelStatusTarget<'a> {
    pub id: &'a str,
    pub name: &'a str,
    pub is_active: bool,
    pub config: Option<&'a Value>,
}

pub(crate) fn current_model_status_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

fn json_string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

fn provider_model_mapping_names(raw_mappings: Option<&Value>) -> Vec<String> {
    raw_mappings
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    item.as_str()
                        .or_else(|| item.get("name").and_then(Value::as_str))
                })
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default()
}

fn push_unique_name(names: &mut Vec<String>, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return;
    }
    if names
        .iter()
        .any(|existing| existing.eq_ignore_ascii_case(trimmed))
    {
        return;
    }
    names.push(trimmed.to_string());
}

fn key_allowed_models_match(
    raw_allowed_models: Option<&Value>,
    model_names: &[String],
    global_model_mappings: &[String],
) -> bool {
    let allowed_models = json_string_list(raw_allowed_models);
    if raw_allowed_models.is_none() || allowed_models.is_empty() {
        return true;
    }
    for allowed in allowed_models.iter().map(String::as_str).map(str::trim) {
        if allowed.is_empty() {
            continue;
        }
        if model_names
            .iter()
            .any(|name| name.eq_ignore_ascii_case(allowed))
        {
            return true;
        }
        if global_model_mappings
            .iter()
            .any(|pattern| matches_model_mapping(pattern, allowed))
        {
            return true;
        }
    }
    false
}

fn global_model_mappings_from_config(config: Option<&Value>) -> Vec<String> {
    config
        .and_then(|value| value.get("model_mappings"))
        .map(|value| json_string_list(Some(value)))
        .unwrap_or_default()
}

pub(crate) async fn read_model_status_bar_config(app: &AppState) -> ModelStatusBarConfig {
    let raw = app
        .read_system_config_json_value(MODEL_STATUS_BAR_CONFIG_KEY)
        .await
        .ok()
        .flatten();
    parse_model_status_bar_config(raw.as_ref())
}

async fn read_model_status_reset_timestamps(app: &AppState) -> BTreeMap<String, u64> {
    let mut map = BTreeMap::new();
    if let Ok(entries) = app.list_system_config_entries().await {
        for entry in entries {
            if entry.key == MODEL_STATUS_RESET_TIMESTAMPS_KEY {
                for (model_id, ts) in parse_model_status_reset_timestamps(Some(&entry.value)) {
                    map.entry(model_id)
                        .and_modify(|existing: &mut u64| *existing = (*existing).max(ts))
                        .or_insert(ts);
                }
            } else if let Some(model_id) = entry.key.strip_prefix(MODEL_STATUS_RESET_KEY_PREFIX) {
                if !model_id.is_empty() {
                    if let Some(ts) = entry.value.as_u64().filter(|ts| *ts > 0) {
                        map.entry(model_id.to_string())
                            .and_modify(|existing: &mut u64| *existing = (*existing).max(ts))
                            .or_insert(ts);
                    }
                }
            }
        }
    }
    map
}

enum RoutabilityLoadOutcome {
    Unavailable,
    Failed,
    Loaded(RoutabilityContext),
}

struct RoutabilityContext {
    active_providers_by_id: BTreeMap<String, StoredProviderCatalogProvider>,
    active_endpoints_by_provider: BTreeMap<String, Vec<StoredProviderCatalogEndpoint>>,
    active_keys_by_provider: BTreeMap<String, Vec<StoredProviderCatalogKey>>,
    provider_models_by_global_id: BTreeMap<String, Vec<StoredAdminProviderModel>>,
}

impl RoutabilityContext {
    async fn load(app: &AppState, active_global_model_ids: &[String]) -> RoutabilityLoadOutcome {
        if active_global_model_ids.is_empty()
            || !app.has_provider_catalog_data_reader()
            || !app.has_global_model_data_reader()
        {
            return RoutabilityLoadOutcome::Unavailable;
        }
        let Ok(active_providers) = app.list_provider_catalog_providers(true).await else {
            return RoutabilityLoadOutcome::Failed;
        };
        let active_provider_ids = active_providers
            .iter()
            .map(|provider| provider.id.clone())
            .collect::<Vec<_>>();
        let active_providers_by_id = active_providers
            .into_iter()
            .map(|provider| (provider.id.clone(), provider))
            .collect::<BTreeMap<_, _>>();

        let (endpoints_res, keys_res, provider_models_res) = tokio::join!(
            app.list_provider_catalog_endpoints_by_provider_ids(&active_provider_ids),
            app.list_provider_catalog_keys_by_provider_ids(&active_provider_ids),
            app.list_admin_provider_models_by_global_model_ids(active_global_model_ids),
        );
        let (Ok(endpoints), Ok(keys), Ok(provider_models)) =
            (endpoints_res, keys_res, provider_models_res)
        else {
            return RoutabilityLoadOutcome::Failed;
        };

        let mut active_endpoints_by_provider =
            BTreeMap::<String, Vec<StoredProviderCatalogEndpoint>>::new();
        for endpoint in endpoints {
            if endpoint.is_active {
                active_endpoints_by_provider
                    .entry(endpoint.provider_id.clone())
                    .or_default()
                    .push(endpoint);
            }
        }

        let mut active_keys_by_provider = BTreeMap::<String, Vec<StoredProviderCatalogKey>>::new();
        for key in keys {
            if key.is_active {
                active_keys_by_provider
                    .entry(key.provider_id.clone())
                    .or_default()
                    .push(key);
            }
        }

        let mut provider_models_by_global_id =
            BTreeMap::<String, Vec<StoredAdminProviderModel>>::new();
        for model in provider_models {
            if model.is_active && model.is_available {
                provider_models_by_global_id
                    .entry(model.global_model_id.clone())
                    .or_default()
                    .push(model);
            }
        }

        RoutabilityLoadOutcome::Loaded(Self {
            active_providers_by_id,
            active_endpoints_by_provider,
            active_keys_by_provider,
            provider_models_by_global_id,
        })
    }

    fn evaluate_unavailable_reason(
        &self,
        target: &ModelStatusTarget<'_>,
        now_unix_secs: u64,
    ) -> Option<ModelUnavailableReason> {
        let Some(provider_models) = self.provider_models_by_global_id.get(target.id) else {
            return Some(ModelUnavailableReason::NoAvailableChannel);
        };
        let global_mappings = global_model_mappings_from_config(target.config);
        let mut has_configured_channel = false;

        for provider_model in provider_models {
            let Some(provider) = self.active_providers_by_id.get(&provider_model.provider_id)
            else {
                continue;
            };
            let Some(endpoints) = self.active_endpoints_by_provider.get(&provider.id) else {
                continue;
            };
            let Some(keys) = self.active_keys_by_provider.get(&provider.id) else {
                continue;
            };

            let mapping_names =
                provider_model_mapping_names(provider_model.provider_model_mappings.as_ref());
            let mut match_names = Vec::new();
            push_unique_name(&mut match_names, target.name);
            push_unique_name(&mut match_names, &provider_model.provider_model_name);
            for mapping_name in &mapping_names {
                push_unique_name(&mut match_names, mapping_name);
            }

            for endpoint in endpoints {
                for key in keys {
                    if !provider_catalog_key_supports_format(
                        key,
                        provider.provider_type.as_str(),
                        &endpoint.api_format,
                    ) {
                        continue;
                    }
                    if !key_allowed_models_match(
                        key.allowed_models.as_ref(),
                        &match_names,
                        &global_mappings,
                    ) {
                        continue;
                    }
                    has_configured_channel = true;
                    if !is_provider_key_circuit_open_at(key, &endpoint.api_format, now_unix_secs) {
                        return None;
                    }
                }
            }
        }

        if has_configured_channel {
            Some(ModelUnavailableReason::AllKeysCircuitOpen)
        } else {
            Some(ModelUnavailableReason::NoAvailableChannel)
        }
    }
}

pub(crate) async fn build_models_runtime_status_map(
    app: &AppState,
    targets: &[ModelStatusTarget<'_>],
    include_admin_details: bool,
) -> BTreeMap<String, Value> {
    if targets.is_empty() {
        return BTreeMap::new();
    }

    let now_unix_ms = current_model_status_unix_ms();
    let now_unix_secs = now_unix_ms / 1000;
    let (config, reset_timestamps) = tokio::join!(
        read_model_status_bar_config(app),
        read_model_status_reset_timestamps(app),
    );
    let window_ms = u64::from(config.lookback_hours) * 3_600_000;
    let from_unix_ms = now_unix_ms.saturating_sub(window_ms);
    let recent_from_unix_ms = now_unix_ms
        .saturating_sub(MODEL_STATUS_RECENT_WINDOW_MS)
        .max(from_unix_ms);

    let active_ids = targets
        .iter()
        .filter(|target| target.is_active)
        .map(|target| target.id.to_string())
        .collect::<Vec<_>>();
    let (routability, mut aggregation_failed) =
        match RoutabilityContext::load(app, &active_ids).await {
            RoutabilityLoadOutcome::Loaded(ctx) => (Some(ctx), false),
            RoutabilityLoadOutcome::Unavailable => (None, false),
            RoutabilityLoadOutcome::Failed => (None, true),
        };

    let mut unavailable_by_id = BTreeMap::<String, Option<ModelUnavailableReason>>::new();
    let mut query_targets = Vec::new();
    for target in targets {
        if !target.is_active {
            unavailable_by_id.insert(target.id.to_string(), None);
            continue;
        }
        let reason = routability
            .as_ref()
            .and_then(|ctx| ctx.evaluate_unavailable_reason(target, now_unix_secs));
        unavailable_by_id.insert(target.id.to_string(), reason);
        if reason.is_none() && !aggregation_failed {
            query_targets.push(ModelStatusQueryTarget {
                model_name: target.name.to_string(),
                reset_after_unix_ms: reset_timestamps.get(target.id).copied(),
            });
        }
    }

    let mut rows_by_model = BTreeMap::<String, Vec<StoredModelStatusSegmentRow>>::new();
    if !query_targets.is_empty() && app.has_usage_data_reader() {
        let query = ModelStatusTimelineQuery {
            from_unix_ms,
            to_unix_ms: now_unix_ms,
            recent_from_unix_ms,
            segments: config.segments,
            models: query_targets,
        };
        match app.summarize_model_status_timeline(&query).await {
            Ok(rows) => {
                for row in rows {
                    rows_by_model
                        .entry(row.model_name.clone())
                        .or_default()
                        .push(row);
                }
            }
            Err(_) => {
                aggregation_failed = true;
            }
        }
    }

    let mut result = BTreeMap::new();
    for target in targets {
        let segment_rows = rows_by_model
            .get(target.name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let unavailable_reason = unavailable_by_id.get(target.id).copied().flatten();
        let reset_at_unix_ms = reset_timestamps.get(target.id).copied();
        let payload = evaluate_model_status_payload(
            &ModelStatusEvaluationInput {
                is_active: target.is_active,
                unavailable_reason,
                aggregation_failed,
                config,
                from_unix_ms,
                to_unix_ms: now_unix_ms,
                reset_at_unix_ms,
                segment_rows,
            },
            include_admin_details,
        );
        result.insert(target.id.to_string(), payload);
    }
    result
}

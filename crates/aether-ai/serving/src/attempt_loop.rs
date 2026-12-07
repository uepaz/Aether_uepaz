use async_trait::async_trait;

pub trait AiExecutionAttempt {
    fn execution_plan(&self) -> &aether_contracts::ExecutionPlan;

    fn report_kind(&self) -> Option<String>;

    fn report_context(&self) -> Option<serde_json::Value>;

    /// Borrow the stored report context when the attempt owns one. This keeps
    /// watchdog/telemetry paths from cloning a potentially large JSON value.
    /// Implementations that synthesize a context may use the default.
    fn report_context_ref(&self) -> Option<&serde_json::Value> {
        None
    }

    /// Re-issue this attempt against the same key as a fresh attempt with the
    /// given retry index and candidate id. Attempt types that cannot be
    /// re-issued return `None`, which disables same-key retries for them.
    fn with_same_key_retry(&self, _retry_index: u32, _candidate_id: String) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }

    /// Reuse the current candidate with an already prepared, repaired request.
    fn with_compatibility_retry(&self, _repair: AiPreparedRequestRepair) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }
}

#[derive(Debug, Clone)]
pub struct AiPreparedRequestRepair {
    pub rule: aether_ai_formats::provider_compat::request_repair::RequestRepair,
    pub plan: Box<aether_contracts::ExecutionPlan>,
    pub report_context: Option<serde_json::Value>,
    /// The original failure policy still governs a repair that cannot run.
    pub continue_failover: bool,
    pub fallback_retry_scope: AiAttemptRetryScope,
}

/// One finite set of repair steps for the whole logical request, including
/// candidate changes. In particular, token spelling cannot oscillate.
#[derive(Debug, Default)]
pub struct AiCompatibilityRetryBudget {
    used: std::collections::HashSet<String>,
}

impl AiCompatibilityRetryBudget {
    pub fn admit(&mut self, repair: &AiPreparedRequestRepair) -> bool {
        if !repair.rule.is_valid()
            || self.used.len()
                >= aether_ai_formats::provider_compat::request_repair::MAX_REQUEST_REPAIR_ACTIONS
        {
            return false;
        }
        self.used.insert(repair.rule.budget_identity().into_owned())
    }
}

/// Report-context field carrying the routing policy's sticky-key attempt
/// budget for the request, so the attempt loop can derive same-key retries
/// lazily instead of pre-materializing them.
pub const STICKY_KEY_ATTEMPTS_REPORT_FIELD: &str = "sticky_key_attempts";

#[derive(Debug)]
pub enum AiAttemptLoopOutcome<Response, Exhaustion> {
    Responded(Response),
    Deferred(Response),
    Exhausted(Exhaustion),
    NoPath,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AiAttemptRetryScope {
    #[default]
    Candidate,
    Credential,
    Endpoint,
    Provider,
}

#[derive(Debug)]
pub enum AiAttemptExecutionOutcome<Response> {
    Responded(Response),
    Repair {
        prepared: AiPreparedRequestRepair,
        fallback_response: Option<Response>,
    },
    Retry {
        scope: AiAttemptRetryScope,
        fallback_response: Option<Response>,
    },
}

impl<Response> AiAttemptExecutionOutcome<Response> {
    pub fn retry(scope: AiAttemptRetryScope) -> Self {
        Self::Retry {
            scope,
            fallback_response: None,
        }
    }

    pub fn from_optional_response(response: Option<Response>) -> Self {
        match response {
            Some(response) => Self::Responded(response),
            None => Self::retry(AiAttemptRetryScope::Candidate),
        }
    }
}

#[async_trait]
pub trait AiAttemptLoopPort<Attempt>: Send + Sync
where
    Attempt: AiExecutionAttempt + Send + Sync + 'static,
{
    type Response: Send;
    type Exhaustion: Send;
    type Error: Send;

    async fn execute_attempt(
        &self,
        attempt: &Attempt,
    ) -> Result<AiAttemptExecutionOutcome<Self::Response>, Self::Error>;

    async fn should_skip_attempt(&self, _attempt: &Attempt) -> Result<bool, Self::Error> {
        Ok(false)
    }

    async fn record_attempt_started(&self, _attempt: &Attempt) -> Result<(), Self::Error> {
        Ok(())
    }

    async fn record_attempt_failed(&self, _attempt: &Attempt) -> Result<(), Self::Error> {
        Ok(())
    }

    /// After `attempt` failed with candidate scope, return the next attempt on
    /// the same key, or `None` once the sticky-key budget is used up. Retries
    /// are derived here on demand so no attempt is materialized before it is
    /// actually needed.
    async fn next_same_key_retry(
        &self,
        _attempt: &Attempt,
    ) -> Result<Option<Attempt>, Self::Error> {
        Ok(None)
    }

    async fn next_compatibility_retry(
        &self,
        attempt: &Attempt,
        repair: AiPreparedRequestRepair,
    ) -> Result<Option<Attempt>, Self::Error> {
        Ok(attempt.with_compatibility_retry(repair))
    }

    /// Finish deferred failure accounting when exhausted repairs must stop.
    async fn finalize_stopped_repair(
        &self,
        response: Self::Response,
    ) -> Result<Self::Response, Self::Error> {
        Ok(response)
    }

    async fn mark_unused_attempts(&self, attempts: Vec<Attempt>) -> Result<(), Self::Error>;

    async fn build_exhaustion(
        &self,
        last_plan: aether_contracts::ExecutionPlan,
        last_report_context: Option<serde_json::Value>,
    ) -> Result<Self::Exhaustion, Self::Error>;
}

pub async fn run_ai_attempt_loop<Port, Attempt>(
    port: &Port,
    attempts: Vec<Attempt>,
) -> Result<AiAttemptLoopOutcome<Port::Response, Port::Exhaustion>, Port::Error>
where
    Port: AiAttemptLoopPort<Attempt>,
    Attempt: AiExecutionAttempt + Send + Sync + 'static,
{
    let mut remaining = attempts.into_iter();
    let mut pending_same_key_retry: Option<Attempt> = None;
    let mut last_attempted = None;
    let mut retry_filters: Vec<AiAttemptRetryFilter> = Vec::new();
    let mut fallback_response = None;
    let mut compatibility_budget = AiCompatibilityRetryBudget::default();

    loop {
        let Some(attempt) = pending_same_key_retry.take().or_else(|| remaining.next()) else {
            break;
        };
        if retry_filters.iter().any(|filter| filter.matches(&attempt))
            || port.should_skip_attempt(&attempt).await?
        {
            port.mark_unused_attempts(vec![attempt]).await?;
            continue;
        }
        port.record_attempt_started(&attempt).await?;
        let execution = match port.execute_attempt(&attempt).await {
            Ok(execution) => execution,
            Err(err) => {
                port.mark_unused_attempts(remaining.collect()).await?;
                return Err(err);
            }
        };
        match execution {
            AiAttemptExecutionOutcome::Repair {
                prepared,
                fallback_response: attempt_fallback_response,
            } => {
                port.record_attempt_failed(&attempt).await?;
                if attempt_fallback_response.is_some() {
                    fallback_response = attempt_fallback_response;
                }
                let continue_failover = prepared.continue_failover;
                let fallback_retry_scope = prepared.fallback_retry_scope;
                if compatibility_budget.admit(&prepared) {
                    pending_same_key_retry =
                        port.next_compatibility_retry(&attempt, prepared).await?;
                }
                if pending_same_key_retry.is_none() {
                    if !continue_failover {
                        port.mark_unused_attempts(remaining.collect()).await?;
                        return match fallback_response {
                            Some(response) => Ok(AiAttemptLoopOutcome::Responded(
                                port.finalize_stopped_repair(response).await?,
                            )),
                            None => Ok(AiAttemptLoopOutcome::Exhausted(
                                port.build_exhaustion(
                                    attempt.execution_plan().clone(),
                                    attempt.report_context(),
                                )
                                .await?,
                            )),
                        };
                    }
                    if fallback_retry_scope != AiAttemptRetryScope::Candidate {
                        retry_filters
                            .push(AiAttemptRetryFilter::new(&attempt, fallback_retry_scope));
                    }
                }
                // A refused repair never repeats the original body via sticky-key retry.
            }
            AiAttemptExecutionOutcome::Responded(response) => {
                port.mark_unused_attempts(remaining.collect()).await?;
                return Ok(AiAttemptLoopOutcome::Responded(response));
            }
            AiAttemptExecutionOutcome::Retry {
                scope,
                fallback_response: attempt_fallback_response,
            } => {
                port.record_attempt_failed(&attempt).await?;
                if attempt_fallback_response.is_some() {
                    fallback_response = attempt_fallback_response;
                }
                if scope == AiAttemptRetryScope::Candidate {
                    pending_same_key_retry = port.next_same_key_retry(&attempt).await?;
                } else {
                    retry_filters.push(AiAttemptRetryFilter::new(&attempt, scope));
                }
            }
        }

        // Exhaustion diagnostics are only needed after an attempt fails. Keep
        // the common successful path free of a deep plan/report-context clone.
        last_attempted = Some((attempt.execution_plan().clone(), attempt.report_context()));
    }

    if let Some(response) = fallback_response {
        return Ok(AiAttemptLoopOutcome::Deferred(response));
    }

    let Some((last_plan, last_report_context)) = last_attempted else {
        return Ok(AiAttemptLoopOutcome::NoPath);
    };

    Ok(AiAttemptLoopOutcome::Exhausted(
        port.build_exhaustion(last_plan, last_report_context)
            .await?,
    ))
}

#[derive(Debug)]
struct AiAttemptRetryFilter {
    scope: AiAttemptRetryScope,
    provider_id: String,
    endpoint_id: String,
    key_id: String,
}

impl AiAttemptRetryFilter {
    fn new<Attempt: AiExecutionAttempt>(attempt: &Attempt, scope: AiAttemptRetryScope) -> Self {
        let plan = attempt.execution_plan();
        Self {
            scope,
            provider_id: plan.provider_id.clone(),
            endpoint_id: plan.endpoint_id.clone(),
            key_id: plan.key_id.clone(),
        }
    }

    fn matches<Attempt: AiExecutionAttempt>(&self, attempt: &Attempt) -> bool {
        let plan = attempt.execution_plan();
        match self.scope {
            AiAttemptRetryScope::Candidate => false,
            AiAttemptRetryScope::Credential => plan.key_id == self.key_id,
            AiAttemptRetryScope::Endpoint => plan.endpoint_id == self.endpoint_id,
            AiAttemptRetryScope::Provider => plan.provider_id == self.provider_id,
        }
    }
}

/// Clone `plan`/`report_context` for a same-key retry: only the candidate id
/// and retry index change, everything else (url, headers, body) is reused.
fn same_key_retry_parts(
    plan: &aether_contracts::ExecutionPlan,
    report_context: Option<&serde_json::Value>,
    retry_index: u32,
    candidate_id: String,
) -> (aether_contracts::ExecutionPlan, Option<serde_json::Value>) {
    let mut plan = plan.clone();
    plan.candidate_id = Some(candidate_id.clone());
    let report_context = report_context.cloned().map(|mut value| {
        if let Some(object) = value.as_object_mut() {
            object.insert(
                "candidate_id".to_string(),
                serde_json::Value::String(candidate_id),
            );
            object.insert(
                "retry_index".to_string(),
                serde_json::Value::Number(retry_index.into()),
            );
        }
        value
    });
    (plan, report_context)
}

impl AiExecutionAttempt for crate::dto::AiSyncAttempt {
    fn with_compatibility_retry(&self, repair: AiPreparedRequestRepair) -> Option<Self> {
        Some(Self {
            plan: *repair.plan,
            report_kind: self.report_kind.clone(),
            report_context: repair.report_context,
        })
    }

    fn execution_plan(&self) -> &aether_contracts::ExecutionPlan {
        &self.plan
    }

    fn report_kind(&self) -> Option<String> {
        self.report_kind.clone()
    }

    fn report_context(&self) -> Option<serde_json::Value> {
        self.report_context.clone()
    }

    fn report_context_ref(&self) -> Option<&serde_json::Value> {
        self.report_context.as_ref()
    }

    fn with_same_key_retry(&self, retry_index: u32, candidate_id: String) -> Option<Self> {
        let (plan, report_context) = same_key_retry_parts(
            &self.plan,
            self.report_context.as_ref(),
            retry_index,
            candidate_id,
        );
        Some(Self {
            plan,
            report_kind: self.report_kind.clone(),
            report_context,
        })
    }
}

impl AiExecutionAttempt for crate::dto::AiStreamAttempt {
    fn with_compatibility_retry(&self, repair: AiPreparedRequestRepair) -> Option<Self> {
        Some(Self {
            plan: *repair.plan,
            report_kind: self.report_kind.clone(),
            report_context: repair.report_context,
        })
    }

    fn execution_plan(&self) -> &aether_contracts::ExecutionPlan {
        &self.plan
    }

    fn report_kind(&self) -> Option<String> {
        self.report_kind.clone()
    }

    fn report_context(&self) -> Option<serde_json::Value> {
        self.report_context.clone()
    }

    fn report_context_ref(&self) -> Option<&serde_json::Value> {
        self.report_context.as_ref()
    }

    fn with_same_key_retry(&self, retry_index: u32, candidate_id: String) -> Option<Self> {
        let (plan, report_context) = same_key_retry_parts(
            &self.plan,
            self.report_context.as_ref(),
            retry_index,
            candidate_id,
        );
        Some(Self {
            plan,
            report_kind: self.report_kind.clone(),
            report_context,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    use async_trait::async_trait;

    use super::{
        run_ai_attempt_loop, AiAttemptExecutionOutcome, AiAttemptLoopPort, AiAttemptRetryScope,
        AiExecutionAttempt,
    };

    #[derive(Clone)]
    struct TestAttempt {
        id: &'static str,
        plan: aether_contracts::ExecutionPlan,
    }

    impl AiExecutionAttempt for TestAttempt {
        fn execution_plan(&self) -> &aether_contracts::ExecutionPlan {
            &self.plan
        }

        fn report_kind(&self) -> Option<String> {
            None
        }

        fn report_context(&self) -> Option<serde_json::Value> {
            None
        }
    }

    struct FailingPort {
        fail_on: &'static str,
        unused: Mutex<Vec<&'static str>>,
    }

    struct ScopedRetryPort {
        executed: Mutex<Vec<&'static str>>,
        unused: Mutex<Vec<&'static str>>,
    }

    #[derive(Default)]
    struct RepairPort {
        calls: Mutex<Vec<serde_json::Value>>,
        always_refuse: bool,
        sticky_calls: Mutex<usize>,
        continue_failover: bool,
        fallback_retry_scope: AiAttemptRetryScope,
        cannot_repair: bool,
        finalized: Mutex<usize>,
        unused: Mutex<usize>,
    }

    #[async_trait]
    impl AiAttemptLoopPort<crate::dto::AiSyncAttempt> for RepairPort {
        type Response = &'static str;
        type Exhaustion = ();
        type Error = &'static str;

        async fn execute_attempt(
            &self,
            attempt: &crate::dto::AiSyncAttempt,
        ) -> Result<AiAttemptExecutionOutcome<Self::Response>, Self::Error> {
            use aether_ai_formats::provider_compat::request_repair::{
                repair_refused_request, RequestRepair,
            };
            let body = attempt.plan.body.json_body.as_ref().unwrap();
            self.calls.lock().unwrap().push(body.clone());
            let refusal = if self.always_refuse || body.get("max_tokens").is_some() {
                "Unsupported max_tokens. Use max_completion_tokens instead"
            } else if body.pointer("/tools/0/function/strict").is_some() {
                "Unsupported Chat Completions API field: tools[0].function.strict"
            } else if body.pointer("/response_format/type")
                == Some(&serde_json::json!("json_schema"))
            {
                "response_format json_schema is not supported"
            } else if body.pointer("/response_format/type")
                == Some(&serde_json::json!("json_object"))
            {
                "Unsupported response_format json_object"
            } else {
                return Ok(AiAttemptExecutionOutcome::Responded("success"));
            };
            let repaired = repair_refused_request("openai:chat", body, 400, refusal, false);
            let mut plan = attempt.plan.clone();
            let rule = if let Some(repaired) = repaired {
                plan.body = aether_contracts::RequestBody::from_json(repaired.body);
                repaired.rule
            } else {
                // A buggy/inconsistent provider cannot make the coordinator loop.
                RequestRepair::UseMaxCompletionTokens
            };
            Ok(AiAttemptExecutionOutcome::Repair {
                prepared: super::AiPreparedRequestRepair {
                    rule,
                    plan: Box::new(plan),
                    report_context: attempt.report_context.clone(),
                    continue_failover: self.continue_failover,
                    fallback_retry_scope: self.fallback_retry_scope,
                },
                fallback_response: Some("original refusal"),
            })
        }

        async fn next_same_key_retry(
            &self,
            _attempt: &crate::dto::AiSyncAttempt,
        ) -> Result<Option<crate::dto::AiSyncAttempt>, Self::Error> {
            *self.sticky_calls.lock().unwrap() += 1;
            panic!("protocol repair must not retry the unmodified request");
        }

        async fn next_compatibility_retry(
            &self,
            attempt: &crate::dto::AiSyncAttempt,
            repair: super::AiPreparedRequestRepair,
        ) -> Result<Option<crate::dto::AiSyncAttempt>, Self::Error> {
            Ok((!self.cannot_repair)
                .then(|| attempt.with_compatibility_retry(repair))
                .flatten())
        }

        async fn finalize_stopped_repair(
            &self,
            response: Self::Response,
        ) -> Result<Self::Response, Self::Error> {
            *self.finalized.lock().unwrap() += 1;
            Ok(response)
        }

        async fn mark_unused_attempts(
            &self,
            attempts: Vec<crate::dto::AiSyncAttempt>,
        ) -> Result<(), Self::Error> {
            *self.unused.lock().unwrap() += attempts.len();
            Ok(())
        }
        async fn build_exhaustion(
            &self,
            _plan: aether_contracts::ExecutionPlan,
            _context: Option<serde_json::Value>,
        ) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    fn repair_attempt() -> crate::dto::AiSyncAttempt {
        let mut plan = attempt("repair").plan;
        plan.body = aether_contracts::RequestBody::from_json(serde_json::json!({
            "messages":[], "max_tokens":100,
            "tools":[{"type":"function","function":{"name":"f","strict":true}}],
            "response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}
        }));
        crate::dto::AiSyncAttempt {
            plan,
            report_kind: None,
            report_context: None,
        }
    }

    #[tokio::test]
    async fn protocol_repairs_compose_before_candidate_failover() {
        let port = RepairPort {
            calls: Mutex::new(Vec::new()),
            always_refuse: false,
            sticky_calls: Mutex::new(0),
            ..RepairPort::default()
        };
        let result = run_ai_attempt_loop(&port, vec![repair_attempt()])
            .await
            .unwrap();
        assert!(matches!(
            result,
            super::AiAttemptLoopOutcome::Responded("success")
        ));
        let calls = port.calls.lock().unwrap();
        // Original + token spelling + strict + schema-to-object + object-to-prompt.
        assert_eq!(calls.len(), 5);
        assert_eq!(calls[4]["max_completion_tokens"], 100);
        assert!(calls[4].get("response_format").is_none());
        assert_eq!(calls[4]["messages"].as_array().unwrap().len(), 1);
        assert_eq!(*port.sticky_calls.lock().unwrap(), 0);
    }

    #[tokio::test]
    async fn protocol_repair_budget_survives_candidate_changes_and_preserves_error() {
        let port = RepairPort {
            calls: Mutex::new(Vec::new()),
            always_refuse: true,
            sticky_calls: Mutex::new(0),
            continue_failover: true,
            ..RepairPort::default()
        };
        let result = run_ai_attempt_loop(&port, vec![repair_attempt(), repair_attempt()])
            .await
            .unwrap();
        assert!(matches!(
            result,
            super::AiAttemptLoopOutcome::Deferred("original refusal")
        ));
        assert_eq!(port.calls.lock().unwrap().len(), 3);
        assert_eq!(*port.sticky_calls.lock().unwrap(), 0);
    }

    #[tokio::test]
    async fn exhausted_or_unavailable_repairs_respect_stop_and_finalize_failure_once() {
        for cannot_repair in [false, true] {
            let port = RepairPort {
                always_refuse: true,
                cannot_repair,
                ..RepairPort::default()
            };
            let result = run_ai_attempt_loop(&port, vec![repair_attempt(), repair_attempt()])
                .await
                .unwrap();
            assert!(matches!(
                result,
                super::AiAttemptLoopOutcome::Responded("original refusal")
            ));
            assert_eq!(
                port.calls.lock().unwrap().len(),
                if cannot_repair { 1 } else { 2 }
            );
            assert_eq!(*port.finalized.lock().unwrap(), 1);
            assert_eq!(*port.unused.lock().unwrap(), 1);
            assert_eq!(*port.sticky_calls.lock().unwrap(), 0);
        }
    }

    #[tokio::test]
    async fn exhausted_repairs_keep_the_original_endpoint_failover_scope() {
        let port = RepairPort {
            always_refuse: true,
            continue_failover: true,
            fallback_retry_scope: AiAttemptRetryScope::Endpoint,
            ..RepairPort::default()
        };
        let first = repair_attempt();
        let second = first.clone();
        let mut third = first.clone();
        third.plan.endpoint_id = "another-endpoint".into();
        let result = run_ai_attempt_loop(&port, vec![first, second, third])
            .await
            .unwrap();
        assert!(matches!(
            result,
            super::AiAttemptLoopOutcome::Deferred("original refusal")
        ));
        assert_eq!(port.calls.lock().unwrap().len(), 3);
        assert_eq!(*port.unused.lock().unwrap(), 1);
        assert_eq!(*port.finalized.lock().unwrap(), 0);
        assert_eq!(*port.sticky_calls.lock().unwrap(), 0);
    }

    #[async_trait]
    impl AiAttemptLoopPort<TestAttempt> for ScopedRetryPort {
        type Response = &'static str;
        type Exhaustion = ();
        type Error = &'static str;

        async fn execute_attempt(
            &self,
            attempt: &TestAttempt,
        ) -> Result<AiAttemptExecutionOutcome<Self::Response>, Self::Error> {
            self.executed
                .lock()
                .expect("executed attempts should lock")
                .push(attempt.id);
            Ok(match attempt.id {
                "endpoint-failure" => {
                    AiAttemptExecutionOutcome::retry(AiAttemptRetryScope::Endpoint)
                }
                "credential-failure" => {
                    AiAttemptExecutionOutcome::retry(AiAttemptRetryScope::Credential)
                }
                "provider-failure" => AiAttemptExecutionOutcome::Retry {
                    scope: AiAttemptRetryScope::Provider,
                    fallback_response: Some("provider-error"),
                },
                _ => AiAttemptExecutionOutcome::Responded(attempt.id),
            })
        }

        async fn mark_unused_attempts(
            &self,
            attempts: Vec<TestAttempt>,
        ) -> Result<(), Self::Error> {
            self.unused
                .lock()
                .expect("unused attempts should lock")
                .extend(attempts.into_iter().map(|attempt| attempt.id));
            Ok(())
        }

        async fn build_exhaustion(
            &self,
            _last_plan: aether_contracts::ExecutionPlan,
            _last_report_context: Option<serde_json::Value>,
        ) -> Result<Self::Exhaustion, Self::Error> {
            Ok(())
        }
    }

    #[async_trait]
    impl AiAttemptLoopPort<TestAttempt> for FailingPort {
        type Response = ();
        type Exhaustion = ();
        type Error = &'static str;

        async fn execute_attempt(
            &self,
            attempt: &TestAttempt,
        ) -> Result<AiAttemptExecutionOutcome<Self::Response>, Self::Error> {
            if attempt.id == self.fail_on {
                Err("attempt failed")
            } else {
                Ok(AiAttemptExecutionOutcome::retry(
                    AiAttemptRetryScope::Candidate,
                ))
            }
        }

        async fn mark_unused_attempts(
            &self,
            attempts: Vec<TestAttempt>,
        ) -> Result<(), Self::Error> {
            self.unused
                .lock()
                .expect("unused attempts should lock")
                .extend(attempts.into_iter().map(|attempt| attempt.id));
            Ok(())
        }

        async fn build_exhaustion(
            &self,
            _last_plan: aether_contracts::ExecutionPlan,
            _last_report_context: Option<serde_json::Value>,
        ) -> Result<Self::Exhaustion, Self::Error> {
            Ok(())
        }
    }

    fn attempt(id: &'static str) -> TestAttempt {
        TestAttempt {
            id,
            plan: aether_contracts::ExecutionPlan {
                request_id: format!("request-{id}"),
                candidate_id: Some(id.to_string()),
                provider_name: Some("provider".to_string()),
                provider_id: "provider-1".to_string(),
                endpoint_id: "endpoint-1".to_string(),
                key_id: "key-1".to_string(),
                method: "POST".to_string(),
                url: "https://example.test/v1/responses".to_string(),
                headers: BTreeMap::new(),
                content_type: Some("application/json".to_string()),
                content_encoding: None,
                body: aether_contracts::RequestBody::from_json(serde_json::json!({})),
                stream: false,
                client_api_format: "openai:responses".to_string(),
                provider_api_format: "openai:responses".to_string(),
                model_name: Some("gpt-5.6-sol".to_string()),
                proxy: None,
                transport_profile: None,
                timeouts: None,
            },
        }
    }

    fn routed_attempt(
        id: &'static str,
        provider_id: &str,
        endpoint_id: &str,
        key_id: &str,
    ) -> TestAttempt {
        let mut attempt = attempt(id);
        attempt.plan.provider_id = provider_id.to_string();
        attempt.plan.endpoint_id = endpoint_id.to_string();
        attempt.plan.key_id = key_id.to_string();
        attempt
    }

    #[test]
    fn compatibility_budget_distinguishes_refused_fields_but_stays_finite() {
        use aether_ai_formats::provider_compat::request_repair::{
            RequestRepair, MAX_REQUEST_REPAIR_ACTIONS,
        };
        let prepared = |rule| super::AiPreparedRequestRepair {
            rule,
            plan: Box::new(attempt("repair").plan),
            report_context: None,
            continue_failover: false,
            fallback_retry_scope: super::AiAttemptRetryScope::Candidate,
        };
        let mut budget = super::AiCompatibilityRetryBudget::default();
        assert!(budget.admit(&prepared(RequestRepair::UseMaxTokens)));
        assert!(!budget.admit(&prepared(RequestRepair::UseMaxCompletionTokens)));
        assert!(budget.admit(&prepared(RequestRepair::DropRefusedRootField {
            field: "metadata".into()
        })));
        assert!(budget.admit(&prepared(RequestRepair::DropRefusedRootField {
            field: "service_tier".into()
        })));
        assert!(
            !budget.admit(&prepared(RequestRepair::DropRefusedRootField {
                field: "metadata".into()
            }))
        );
        for index in 3..MAX_REQUEST_REPAIR_ACTIONS {
            assert!(budget.admit(&prepared(RequestRepair::DropRefusedRootField {
                field: format!("extension_{index}")
            })));
        }
        assert!(!budget.admit(&prepared(RequestRepair::ContinueAfterAssistant)));
    }

    #[tokio::test]
    async fn marks_unattempted_candidates_unused_when_execution_returns_error() {
        let port = FailingPort {
            fail_on: "candidate-2",
            unused: Mutex::new(Vec::new()),
        };

        let error = run_ai_attempt_loop(
            &port,
            vec![
                attempt("candidate-1"),
                attempt("candidate-2"),
                attempt("candidate-3"),
            ],
        )
        .await
        .expect_err("second attempt should fail");

        assert_eq!(error, "attempt failed");
        assert_eq!(
            *port.unused.lock().expect("unused attempts should lock"),
            vec!["candidate-3"]
        );
    }

    #[tokio::test]
    async fn retry_scopes_skip_matching_static_candidates() {
        let port = ScopedRetryPort {
            executed: Mutex::new(Vec::new()),
            unused: Mutex::new(Vec::new()),
        };
        let attempts = vec![
            routed_attempt("endpoint-failure", "provider-a", "endpoint-a", "key-a"),
            routed_attempt("same-endpoint", "provider-a", "endpoint-a", "key-b"),
            routed_attempt("credential-failure", "provider-a", "endpoint-b", "key-c"),
            routed_attempt("same-credential", "provider-a", "endpoint-c", "key-c"),
            routed_attempt("provider-failure", "provider-b", "endpoint-d", "key-d"),
            routed_attempt("same-provider", "provider-b", "endpoint-e", "key-e"),
            routed_attempt("success", "provider-c", "endpoint-f", "key-f"),
        ];

        let outcome = run_ai_attempt_loop(&port, attempts)
            .await
            .expect("scoped retry loop should succeed");

        assert!(matches!(
            outcome,
            super::AiAttemptLoopOutcome::Responded("success")
        ));
        assert_eq!(
            *port.executed.lock().expect("executed attempts should lock"),
            vec![
                "endpoint-failure",
                "credential-failure",
                "provider-failure",
                "success"
            ]
        );
        assert_eq!(
            *port.unused.lock().expect("unused attempts should lock"),
            vec!["same-endpoint", "same-credential", "same-provider"]
        );
    }

    #[tokio::test]
    async fn returns_preserved_upstream_response_after_candidates_exhaust() {
        let port = ScopedRetryPort {
            executed: Mutex::new(Vec::new()),
            unused: Mutex::new(Vec::new()),
        };
        let outcome = run_ai_attempt_loop(
            &port,
            vec![
                routed_attempt("provider-failure", "provider-a", "endpoint-a", "key-a"),
                routed_attempt("same-provider", "provider-a", "endpoint-b", "key-b"),
            ],
        )
        .await
        .expect("fallback response loop should succeed");

        assert!(matches!(
            outcome,
            super::AiAttemptLoopOutcome::Deferred("provider-error")
        ));
        assert_eq!(
            *port.unused.lock().expect("unused attempts should lock"),
            vec!["same-provider"]
        );
    }
}

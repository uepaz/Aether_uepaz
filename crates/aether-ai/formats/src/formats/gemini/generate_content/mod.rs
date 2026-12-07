pub mod chat_spec;
pub mod cli_spec;
mod grounding;
mod partial_args;
pub mod request;
pub mod response;
pub mod spec;
pub mod stream;

#[cfg(test)]
mod grounding_tests;

use crate::formats::shared::family::LocalStandardSpec;

pub fn resolve_sync_spec(plan_kind: &str) -> Option<LocalStandardSpec> {
    chat_spec::resolve_sync_spec(plan_kind).or_else(|| cli_spec::resolve_sync_spec(plan_kind))
}

pub fn resolve_stream_spec(plan_kind: &str) -> Option<LocalStandardSpec> {
    chat_spec::resolve_stream_spec(plan_kind).or_else(|| cli_spec::resolve_stream_spec(plan_kind))
}

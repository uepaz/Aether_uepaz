//! Tool declarations loaded in Responses history. Native search calls/results
//! stay native; this module neither executes search nor invents a search function.
//! Targets without additional_tools receive representable loaded declarations.
use serde_json::Value;

/// Codex reads tool_search integer-valued parameters as integers even when the
/// model's schema says number. Only remove an all-zero decimal fraction; do not
/// reinterpret strings, non-integral values or ordinary tool input. This runs
/// after the existing JSON parser; original numeric spelling is unavailable.
pub fn normalize_tool_search_arguments(item: &mut Value) -> bool {
    if item.get("type").and_then(Value::as_str) != Some("tool_search_call") {
        return false;
    }
    fn normalize(value: &mut Value, depth: usize, remaining: &mut usize) -> bool {
        if depth > 64 || *remaining == 0 {
            return false;
        }
        *remaining -= 1;
        match value {
            Value::Number(number) => {
                let spelling = format!("{number}");
                let Some((integer, fraction)) = spelling.split_once('.') else {
                    return false;
                };
                if fraction.is_empty() || !fraction.bytes().all(|byte| byte == b'0') {
                    return false;
                }
                let Ok(replacement) = serde_json::from_str::<serde_json::Number>(integer) else {
                    return false;
                };
                if !replacement.is_i64() && !replacement.is_u64() {
                    return false;
                }
                *number = replacement;
                true
            }
            Value::Array(values) => values.iter_mut().fold(false, |changed, value| {
                normalize(value, depth + 1, remaining) || changed
            }),
            Value::Object(object) => object.values_mut().fold(false, |changed, value| {
                normalize(value, depth + 1, remaining) || changed
            }),
            _ => false,
        }
    }
    item.get_mut("arguments")
        .is_some_and(|arguments| normalize(arguments, 0, &mut 8192))
}

pub fn normalize_response_arguments(body: &mut Value) -> bool {
    body.get_mut("output")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .fold(false, |changed, item| {
            normalize_tool_search_arguments(item) || changed
        })
}

pub(crate) fn is_additional_tools_item(value: &Value) -> bool {
    let Some(object) = value.as_object() else {
        return false;
    };
    object
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind.eq_ignore_ascii_case("additional_tools"))
        && object.get("role").and_then(Value::as_str) == Some("developer")
        && object.get("tools").is_some_and(Value::is_array)
        && object
            .keys()
            .all(|key| matches!(key.as_str(), "type" | "role" | "tools"))
}

fn loaded_tools(item: &Value) -> Option<&Vec<Value>> {
    if is_additional_tools_item(item) {
        return item.get("tools")?.as_array();
    }
    // A completed native result declares the identities of discovered tools.
    // It can survive compaction without its call, so do not invent a missing
    // search call or change the result's call_id while reading those identities.
    let object = item.as_object()?;
    if object.get("type")?.as_str()? != "tool_search_output"
        || !object
            .get("call_id")
            .and_then(Value::as_str)
            .is_some_and(|id| !id.trim().is_empty())
        || object
            .get("status")
            .is_some_and(|status| status != "completed")
        || object
            .get("execution")
            .is_some_and(|execution| !matches!(execution.as_str(), Some("client" | "server")))
        || !object.keys().all(|key| {
            matches!(
                key.as_str(),
                "type" | "id" | "call_id" | "status" | "execution" | "tools"
            )
        })
    {
        return None;
    }
    object.get("tools")?.as_array()
}

pub(crate) fn native_search_item_type(item: &Value) -> Option<&'static str> {
    match item
        .get("type")?
        .as_str()?
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "tool_search_call" => Some("tool_search_call"),
        "tool_search_output" => Some("tool_search_output"),
        _ => None,
    }
}

pub(crate) fn completed_server_search(item: &Value) -> bool {
    native_search_item_type(item).is_some()
        && item.get("execution").and_then(Value::as_str) == Some("server")
        && item.get("status").and_then(Value::as_str) == Some("completed")
}

pub(crate) fn unsupported_response_item(item: &Value, final_item: bool) -> Option<&'static str> {
    let kind = native_search_item_type(item)?;
    if completed_server_search(item)
        || (!final_item && item.get("execution").and_then(Value::as_str) == Some("server"))
    {
        return None;
    }
    Some(kind)
}

/// These native operations have no equivalent search executor in the other
/// standard protocols. Reject them before a permissive emitter can erase their
/// history or turn a declaration into a function that the client never offered.
pub(crate) fn unsupported_cross_format_field(body: &Value) -> Option<(String, &'static str)> {
    const SEARCH_REASON: &str = "native Responses tool search requires a target that supports its calls and results; converting it to an executable function is not supported";
    for (index, tool) in body
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        if tool
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("tool_search"))
        {
            return Some((format!("tools[{index}]"), SEARCH_REASON));
        }
    }
    if body
        .get("tool_choice")
        .and_then(|choice| choice.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("tool_search"))
    {
        return Some(("tool_choice".to_string(), SEARCH_REASON));
    }
    for (index, item) in body
        .get("input")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        match item
            .get("type")
            .and_then(Value::as_str)
            .map(|kind| kind.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("tool_search_call" | "tool_search_output") if !completed_server_search(item) => {
                return Some((format!("input[{index}]"), SEARCH_REASON));
            }
            // Supported loads were already lifted by the runtime adapter. Any
            // remaining item owns identity or fields we cannot safely consume.
            Some("additional_tools") => {
                return Some((
                    format!("input[{index}]"),
                    "target format cannot preserve this unconsumed Responses additional_tools history item",
                ));
            }
            _ => {}
        }
    }
    None
}

fn tool_identity(tool: &Value) -> Option<(&str, &str)> {
    let object = tool.as_object()?;
    let kind = object
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("function");
    let name = object
        .get("name")
        .or_else(|| object.get("function")?.get("name"))
        .or_else(|| object.get("custom")?.get("name"))
        .and_then(Value::as_str)
        .unwrap_or(kind);
    Some((kind, name))
}

fn add_tool(tools: &mut Vec<Value>, tool: &Value) {
    let Some(identity) = tool_identity(tool) else {
        tools.push(tool.clone());
        return;
    };
    let existing = tools
        .iter()
        .position(|old| tool_identity(old) == Some(identity));
    let Some(index) = existing else {
        tools.push(tool.clone());
        return;
    };
    // Existing current declarations take precedence. Repeated namespace loads
    // add unseen children, rather than offering duplicate namespace containers.
    if identity.0 == "namespace" {
        if let (Some(old), Some(new)) = (
            tools[index].get_mut("tools").and_then(Value::as_array_mut),
            tool.get("tools").and_then(Value::as_array),
        ) {
            for child in new {
                add_tool(old, child);
            }
        }
    }
}

pub(crate) fn request_tools(body: &Value) -> Vec<Value> {
    let mut tools = Vec::new();
    for tool in body
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        add_tool(&mut tools, tool);
    }
    for item in body
        .get("input")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(loaded_tools)
    {
        for tool in item {
            add_tool(&mut tools, tool);
        }
    }
    // Preserve the established prefix projection order. Current declarations
    // still supply the definition when a loaded name is also declared above.
    let prefix = body
        .get("input")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .take_while(|item| is_additional_tools_item(item))
        .flat_map(|item| item["tools"].as_array().into_iter().flatten())
        .collect::<Vec<_>>();
    tools.sort_by_key(|tool| {
        tool_identity(tool)
            .and_then(|identity| {
                prefix
                    .iter()
                    .position(|loaded| tool_identity(loaded) == Some(identity))
            })
            .unwrap_or(prefix.len())
    });
    tools
}

/// Identity lookup may ignore a valid loading hint, while the request and native
/// history keep that hint byte-for-value. Only declaration nodes are visited:
/// a schema property named defer_loading is ordinary user data.
pub(crate) fn request_tools_for_aliases(body: &Value) -> Vec<Value> {
    fn strip_loading_hint(tool: &mut Value) {
        let Some(tool) = tool.as_object_mut() else {
            return;
        };
        if tool.get("defer_loading").is_some_and(Value::is_boolean) {
            tool.remove("defer_loading");
        }
        if tool.get("type").and_then(Value::as_str) == Some("namespace") {
            if let Some(children) = tool.get_mut("tools").and_then(Value::as_array_mut) {
                for child in children {
                    strip_loading_hint(child);
                }
            }
        }
    }
    let mut tools = request_tools(body);
    for tool in &mut tools {
        strip_loading_hint(tool);
    }
    tools
}

pub(crate) fn lift_additional_tools(body: &Value) -> Value {
    let Some(input) = body.get("input").and_then(Value::as_array) else {
        return body.clone();
    };
    if !input.iter().any(|item| {
        is_additional_tools_item(item)
            || (completed_server_search(item) && loaded_tools(item).is_some())
    }) || body.get("tools").is_some_and(|tools| !tools.is_array())
    {
        return body.clone();
    }
    let tools = request_tools_for_aliases(body);
    let mut normalized = body.clone();
    normalized["input"]
        .as_array_mut()
        .unwrap()
        .retain(|item| !is_additional_tools_item(item));
    normalized["tools"] = Value::Array(tools);
    normalized
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::registry::{FormatContext, convert_request, convert_response};
    use serde_json::json;

    #[test]
    fn round7_chat_custom_alias_declarations_keep_distinct_names_and_kinds() {
        let tools = json!([
            {"type":"custom","custom":{"name":"exec"}},
            {"type":"custom","custom":{"name":"exec_long"}},
            {"type":"function","function":{"name":"exec","parameters":{"type":"object"}}},
            {"type":"namespace","name":"shell","tools":[
                {"type":"custom","custom":{"name":"exec"}},
                {"type":"custom","custom":{"name":"exec_long"}}
            ]}
        ]);
        let body = json!({"tools":tools,"input":[{"type":"additional_tools","role":"developer","tools":[
            {"type":"custom","custom":{"name":"exec","description":"loaded duplicate"}},
            {"type":"custom","custom":{"name":"extra"}}
        ]}]});
        let actual = request_tools_for_aliases(&body);
        assert_eq!(actual.len(), 5);
        for declaration in tools.as_array().unwrap() {
            assert!(
                actual.contains(declaration),
                "current declarations retain their distinct identity"
            );
        }
        assert!(actual.contains(&json!({"type":"custom","custom":{"name":"extra"}})));
        assert_eq!(
            actual
                .iter()
                .filter(|tool| tool_identity(tool) == Some(("custom", "exec")))
                .count(),
            1
        );
        assert!(
            actual
                .iter()
                .any(|tool| tool_identity(tool) == Some(("function", "exec")))
        );
    }

    #[test]
    fn native_search_whole_numbers_do_not_change_strings_or_fractional_values() {
        let mut item = json!({"type":"tool_search_call","arguments":{"limit":8.0,"nested":[-3.0,2.5,"8.0"],"query":"query 8.0"}});
        assert!(normalize_tool_search_arguments(&mut item));
        assert_eq!(item["arguments"]["limit"].as_u64(), Some(8));
        assert_eq!(item["arguments"]["nested"][0].as_i64(), Some(-3));
        assert_eq!(item["arguments"]["nested"][1], json!(2.5));
        assert_eq!(item["arguments"]["nested"][2], "8.0");
        assert_eq!(item["arguments"]["query"], "query 8.0");
        let mut ordinary =
            json!({"type":"function_call","name":"tool_search","arguments":{"limit":8.0}});
        let before = ordinary.clone();
        assert!(!normalize_tool_search_arguments(&mut ordinary));
        assert_eq!(ordinary, before);
    }

    fn native_search_history() -> Value {
        json!({"model":"source","tools":[{"type":"tool_search","execution":"client"}],"input":[
            {"role":"user","content":"Find a library tool"},
            {"type":"tool_search_call","id":"ts_1","call_id":"search_1","execution":"client","arguments":{"query":"library"},"status":"completed"},
            {"type":"tool_search_output","call_id":"search_1","execution":"client","status":"completed","tools":[
                {"type":"namespace","name":"library","description":"Library tools","tools":[
                    {"type":"function","name":"lookup","description":"Look up a book","parameters":{"type":"object","properties":{"q":{"type":"string"}}},"defer_loading":true}
                ]}
            ]}
        ]})
    }

    #[test]
    fn native_tool_search_history_remains_native_in_responses() {
        let body = native_search_history();
        for strict in [false, true] {
            let emitted = convert_request(
                "openai:responses",
                "openai:responses",
                &body,
                &FormatContext::default().with_strict_format_conversion(strict),
            )
            .unwrap();
            assert_eq!(emitted["input"][1], body["input"][1]);
            assert_eq!(emitted["input"][2], body["input"][2]);
            assert_eq!(emitted["tools"], body["tools"]);
        }
        let response = json!({"id":"resp_search","model":"source","status":"completed","output":[
            {"type":"tool_search_call","id":"ts_2","call_id":"search_2","execution":"client","arguments":{"query":"new tool"},"status":"completed"}
        ]});
        let emitted = convert_response(
            "openai:responses",
            "openai:responses",
            &response,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(emitted["output"], response["output"]);
    }

    #[test]
    fn native_tool_search_cross_format_history_must_not_disappear() {
        let mut body = native_search_history();
        // A compacted history can retain old search items without offering a
        // current search tool. Their native semantics must still be checked.
        body.as_object_mut().unwrap().remove("tools");
        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            for strict in [false, true] {
                let result = convert_request(
                    "openai:responses",
                    target,
                    &body,
                    &FormatContext::default().with_strict_format_conversion(strict),
                );
                assert!(
                    result.is_err(),
                    "{target} strict={strict} silently erased native search history: {result:?}"
                );
            }
        }
    }

    #[test]
    fn native_tool_search_declarations_and_unconsumed_loads_need_explicit_target_support() {
        for (field, body) in [
            (
                "tools[0]",
                json!({"model":"source","input":"find a tool","tools":[{"type":"tool_search","execution":"client"}]}),
            ),
            (
                "input[1]",
                json!({"model":"source","input":[{"role":"user","content":"start"},{"type":"additional_tools","id":"client_owned","role":"developer","tools":[]}]}),
            ),
        ] {
            for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
                let error =
                    convert_request("openai:responses", target, &body, &FormatContext::default())
                        .expect_err(&format!(
                            "{target} cannot execute this native Responses item"
                        ));
                assert!(error.to_string().contains(field), "{error}");
            }
        }
    }

    #[test]
    fn native_tool_search_results_restore_discovered_namespace_response_calls() {
        let history = native_search_history();
        let context =
            FormatContext::default().with_report_context(json!({"original_request_body":history}));
        // This is an ordinary function invocation of a tool discovered earlier,
        // not a substitute search function or gateway search execution.
        let response = json!({"id":"chat_1","model":"source","choices":[{"index":0,"finish_reason":"tool_calls","message":{
            "role":"assistant","tool_calls":[{"type":"function","id":"call_book","function":{"name":"lookup","arguments":"{\"q\":\"book\"}"}}]
        }}]});
        let emitted =
            convert_response("openai:chat", "openai:responses", &response, &context).unwrap();
        assert_eq!(emitted["output"][0]["type"], "function_call");
        assert_eq!(emitted["output"][0]["call_id"], "call_book");
        assert_eq!(emitted["output"][0]["namespace"], "library");
        assert_eq!(emitted["output"][0]["name"], "lookup");
    }

    #[test]
    fn native_tool_search_alias_projection_keeps_loading_hints_out_of_schema_data() {
        let mut body = native_search_history();
        let original_tool = &mut body["input"][2]["tools"][0]["tools"][0];
        original_tool["parameters"]["properties"]["defer_loading"] = json!({"type":"boolean"});
        let original = body.clone();
        let tools = request_tools_for_aliases(&body);
        let discovered = tools.iter().find(|tool| tool["name"] == "library").unwrap();
        assert!(discovered["tools"][0].get("defer_loading").is_none());
        assert_eq!(
            discovered["tools"][0]["parameters"]["properties"]["defer_loading"],
            json!({"type":"boolean"})
        );
        assert_eq!(body, original);

        for invalid in [json!("in_progress"), json!("failed"), Value::Null] {
            let mut incomplete = body.clone();
            incomplete["input"][2]["status"] = invalid;
            assert_eq!(request_tools_for_aliases(&incomplete).len(), 1);
        }
        let mut malformed = body;
        malformed["input"][2]["call_id"] = json!("");
        assert_eq!(request_tools_for_aliases(&malformed).len(), 1);
    }

    #[test]
    fn native_tool_search_responses_outputs_preserve_calls_results_and_reject_foreign_targets() {
        let history = native_search_history();
        let response = json!({"id":"resp_search","model":"source","status":"completed","output":[
            history["input"][1], history["input"][2]
        ]});
        let emitted = convert_response(
            "openai:responses",
            "openai:responses",
            &response,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(emitted["output"], response["output"]);
        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            assert!(
                convert_response(
                    "openai:responses",
                    target,
                    &response,
                    &FormatContext::default()
                )
                .is_err()
            );
        }
    }

    #[test]
    fn native_tool_search_completed_server_traces_allow_final_text_and_normal_tools() {
        let mut history = native_search_history();
        history["input"][1]["execution"] = json!("server");
        history["input"][2]["execution"] = json!("server");
        for final_item in [
            json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":"Found the book"}]}),
            json!({"type":"function_call","call_id":"book_1","name":"lookup","arguments":"{\"q\":\"book\"}"}),
        ] {
            let response = json!({"id":"resp_search","model":"source","status":"completed","output":[
                history["input"][1], history["input"][2], final_item
            ]});
            for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
                let emitted = convert_response(
                    "openai:responses",
                    target,
                    &response,
                    &FormatContext::default(),
                )
                .unwrap();
                let serialized = emitted.to_string();
                assert!(
                    serialized.contains("Found the book") || serialized.contains("lookup"),
                    "{target}: {emitted}"
                );
                assert!(
                    !serialized.contains("tool_search"),
                    "server trace must not become a client function: {emitted}"
                );
                assert!(
                    convert_response(
                        "openai:responses",
                        target,
                        &response,
                        &FormatContext::default().with_strict_format_conversion(true)
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn native_tool_search_completed_server_history_loads_found_tools_without_search_functions() {
        let mut history = native_search_history();
        history.as_object_mut().unwrap().remove("tools");
        history["input"][1]["execution"] = json!("server");
        history["input"][2]["execution"] = json!("server");
        history["input"].as_array_mut().unwrap().extend([
            json!({"type":"function_call","namespace":"library","name":"lookup","call_id":"book_1","arguments":"{\"q\":\"book\"}"}),
            json!({"type":"function_call_output","call_id":"book_1","output":"found"}),
        ]);
        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            let emitted = convert_request(
                "openai:responses",
                target,
                &history,
                &FormatContext::default(),
            )
            .unwrap();
            let serialized = emitted.to_string();
            assert!(
                serialized.contains("lookup")
                    && serialized.contains("book_1")
                    && serialized.contains("found"),
                "{target}: {emitted}"
            );
            assert!(
                !serialized.contains("tool_search") && !serialized.contains("defer_loading"),
                "{target}: {emitted}"
            );
            assert!(
                convert_request(
                    "openai:responses",
                    target,
                    &history,
                    &FormatContext::default().with_strict_format_conversion(true)
                )
                .is_err()
            );
        }
    }

    #[test]
    fn native_tool_search_boundary_does_not_capture_an_ordinary_function_with_that_name() {
        let request = json!({"model":"source","input":"use the named client tool","tools":[
            {"type":"function","name":"tool_search","parameters":{"type":"object"}}
        ]});
        let emitted = convert_request(
            "openai:responses",
            "openai:chat",
            &request,
            &FormatContext::default(),
        )
        .unwrap();
        assert_eq!(emitted["tools"][0]["function"]["name"], "tool_search");
        assert_eq!(
            emitted["tools"][0]["function"]["parameters"],
            json!({"type":"object"})
        );
    }

    fn render_search_stream(target: &str, events: &[Value]) -> String {
        use crate::formats::shared::stream_core::StreamingStandardFormatMatrix;
        let context = json!({"provider_api_format":"openai:responses","client_api_format":target});
        let mut matrix = StreamingStandardFormatMatrix::default();
        let mut output = Vec::new();
        for event in events {
            output.extend(
                matrix
                    .transform_event(&context, None, &event.to_string())
                    .unwrap(),
            );
        }
        output.extend(matrix.finish(&context).unwrap());
        String::from_utf8(output).unwrap()
    }

    #[test]
    fn native_tool_search_sse_client_calls_require_target_support() {
        let item = native_search_history()["input"][1].clone();
        for completed_snapshot_only in [false, true] {
            let mut events = Vec::new();
            if !completed_snapshot_only {
                events
                    .push(json!({"type":"response.output_item.done","output_index":0,"item":item}));
            }
            events.push(json!({"type":"response.completed","response":{"id":"resp_search","model":"source","status":"completed","output":[item]}}));
            for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
                let output = render_search_stream(target, &events);
                assert!(
                    output.contains("error") && output.contains("tool_search_call"),
                    "{target}, snapshot_only={completed_snapshot_only}: {output}"
                );
            }
        }
    }

    #[test]
    fn native_tool_search_json_to_sse_bridge_rejects_client_search_and_keeps_native_items() {
        use crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream;
        let item = native_search_history()["input"][1].clone();
        let response = json!({"id":"resp_search", "object":"response", "model":"source",
            "status":"completed", "output":[item],
            "usage":{"input_tokens":7,"output_tokens":3,"total_tokens":10}});
        let native = maybe_bridge_standard_sync_json_to_stream(
            &response,
            "openai:responses",
            "openai:responses",
            Some(&json!({})),
        )
        .unwrap()
        .unwrap();
        assert!(
            String::from_utf8(native.sse_body)
                .unwrap()
                .contains("tool_search_call")
        );
        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            match maybe_bridge_standard_sync_json_to_stream(
                &response,
                "openai:responses",
                target,
                Some(&json!({})),
            ) {
                Err(error) => assert!(
                    format!("{error}").contains("cannot be converted"),
                    "{target}: {error}"
                ),
                Ok(Some(outcome)) => {
                    let body = String::from_utf8(outcome.sse_body).unwrap();
                    assert!(
                        body.contains("error") && body.contains("tool_search_call"),
                        "{target}: {body}"
                    );
                }
                Ok(None) => panic!("{target}: conversion refusal must not disappear"),
            }
        }
    }

    #[test]
    fn native_tool_search_sse_completed_snapshot_keeps_native_call_and_result() {
        let history = native_search_history();
        let events = [
            json!({"type":"response.completed","response":{"id":"resp_search","model":"source","status":"completed","output":[history["input"][1],history["input"][2]]}}),
        ];
        let output = render_search_stream("openai:responses", &events);
        assert!(
            output.contains("tool_search_call")
                && output.contains("tool_search_output")
                && output.contains("search_1"),
            "{output}"
        );
        assert!(!output.contains("function_call"), "{output}");
    }

    #[test]
    fn native_tool_search_sse_completed_server_trace_allows_normal_text() {
        let mut item = native_search_history()["input"][1].clone();
        item["execution"] = json!("server");
        item["status"] = json!("in_progress");
        let mut events =
            vec![json!({"type":"response.output_item.added","output_index":0,"item":item})];
        item["status"] = json!("completed");
        events.push(json!({"type":"response.output_item.done","output_index":0,"item":item}));
        events.push(json!({"type":"response.completed","response":{"id":"resp_search","model":"source","status":"completed","output":[item,
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Found the book"}]}]}}));
        for target in ["openai:chat", "claude:messages", "gemini:generate_content"] {
            let output = render_search_stream(target, &events);
            assert!(
                output.contains("Found the book")
                    && !output.contains("error")
                    && !output.contains("tool_search"),
                "{target}: {output}"
            );
        }
    }

    #[test]
    fn history_tool_loads_merge_namespace_children_and_keep_unknown_items() {
        let first =
            json!({"type":"function","name":"a","parameters":{"type":"object","title":"current"}});
        let body = json!({"tools":[first,{"type":"namespace","name":"n","tools":[{"type":"function","name":"x"}]}],"input":[
            {"role":"user","content":"start"},
            {"type":"additional_tools","role":"developer","tools":[{"type":"function","name":"a","parameters":{"title":"old"}},{"type":"namespace","name":"n","tools":[{"type":"function","name":"x"},{"type":"function","name":"y"}]}]},
            {"type":"additional_tools","id":"client_owned","role":"developer","tools":[]},
            {"type":"additional_tools","role":"developer","tools":[],"future":true}
        ]});
        let normalized = lift_additional_tools(&body);
        assert_eq!(normalized["tools"][0], first);
        assert_eq!(normalized["tools"][1]["tools"].as_array().unwrap().len(), 2);
        assert_eq!(normalized["input"].as_array().unwrap().len(), 3);
        assert_eq!(normalized["input"][1]["id"], "client_owned");
        assert_eq!(lift_additional_tools(&normalized), normalized);
    }
}

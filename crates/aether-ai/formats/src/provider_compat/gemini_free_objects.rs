//! Restricted Gemini Schema represents free-form nested objects as JSON text.
//! The original declaration supplies the inverse mapping; no session cache is needed.
use serde_json::{json, Value};

const HINT: &str = "A JSON object, written as JSON text.";
const MAX_NODES: usize = 4096;

fn opaque(schema: &Value) -> bool {
    [
        "$ref",
        "anyOf",
        "oneOf",
        "allOf",
        "patternProperties",
        "enum",
        "const",
        "not",
        "if",
    ]
    .iter()
    .any(|key| schema.get(*key).is_some())
}

fn free_object(schema: &Value) -> bool {
    schema
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| kind.eq_ignore_ascii_case("object"))
        && schema
            .get("properties")
            .is_none_or(|props| props.as_object().is_some_and(|props| props.is_empty()))
        && schema.get("additionalProperties") != Some(&Value::Bool(false))
        && !opaque(schema)
}

fn lower(schema: &mut Value, root: bool, depth: usize, nodes: &mut usize) -> bool {
    if depth > 32 || *nodes >= MAX_NODES || opaque(schema) {
        return false;
    }
    *nodes += 1;
    if !root && free_object(schema) {
        let description = schema
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let hint = description
            .map(|description| format!("{description} ({HINT})"))
            .unwrap_or_else(|| HINT.to_string());
        let title = schema
            .get("title")
            .and_then(Value::as_str)
            .map(str::to_owned);
        *schema = json!({"type":"string", "description":hint});
        if let Some(title) = title {
            schema["title"] = json!(title);
        }
        return true;
    }
    let mut changed = false;
    if let Some(properties) = schema.get_mut("properties").and_then(Value::as_object_mut) {
        for property in properties.values_mut() {
            changed |= lower(property, false, depth + 1, nodes);
        }
    }
    if let Some(items) = schema.get_mut("items").filter(|items| items.is_object()) {
        changed |= lower(items, false, depth + 1, nodes);
    }
    changed
}

pub fn lower_free_objects_in_tools(format: &str, body: &mut Value) -> bool {
    fn tools(format: &str, values: &mut [Value], depth: usize, nodes: &mut usize) -> bool {
        if depth > 16 {
            return false;
        }
        let mut changed = false;
        for tool in values {
            if format == "openai:responses"
                && tool.get("type").and_then(Value::as_str) == Some("namespace")
            {
                if let Some(nested) = tool.get_mut("tools").and_then(Value::as_array_mut) {
                    changed |= tools(format, nested, depth + 1, nodes);
                }
                continue;
            }
            if format == "gemini:generate_content" {
                for key in ["functionDeclarations", "function_declarations"] {
                    if let Some(declarations) = tool.get_mut(key).and_then(Value::as_array_mut) {
                        for declaration in declarations {
                            // JSON Schema-capable endpoints keep parametersJsonSchema intact.
                            if let Some(schema) = declaration.get_mut("parameters") {
                                changed |= lower(schema, true, 0, nodes);
                            }
                        }
                    }
                }
                continue;
            }
            let schema = match format {
                "openai:chat" => tool.pointer_mut("/function/parameters"),
                "openai:responses"
                    if tool.get("type").and_then(Value::as_str) == Some("function") =>
                {
                    tool.get_mut("parameters")
                }
                "claude:messages" => tool.get_mut("input_schema"),
                _ => None,
            };
            if let Some(schema) = schema {
                changed |= lower(schema, true, 0, nodes);
            }
        }
        changed
    }
    body.get_mut("tools")
        .and_then(Value::as_array_mut)
        .is_some_and(|values| tools(format, values, 0, &mut 0))
}

pub fn lower_free_objects_in_schema(schema: &mut Value) -> bool {
    lower(schema, true, 0, &mut 0)
}

/// Only call at a known restricted provider boundary, before operator body rules.
pub fn lower_free_objects_in_restricted_gemini_tools(body: &mut Value) -> bool {
    let body = if body.get("contents").is_none() && body.pointer("/request/contents").is_some() {
        &mut body["request"]
    } else {
        body
    };
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return false;
    };
    let mut changed = false;
    let mut nodes = 0;
    for tool in tools {
        for key in ["functionDeclarations", "function_declarations"] {
            if let Some(declarations) = tool.get_mut(key).and_then(Value::as_array_mut) {
                for declaration in declarations {
                    for parameter in [
                        "parameters",
                        "parametersJsonSchema",
                        "parameters_json_schema",
                    ] {
                        if let Some(schema) = declaration.get_mut(parameter) {
                            changed |= lower(schema, true, 0, &mut nodes);
                        }
                    }
                }
            }
        }
    }
    changed
}

/// Reports only an observed original-object -> JSON-text schema substitution.
pub fn has_lowered_free_objects(
    original_format: &str,
    original: &Value,
    emitted_format: &str,
    emitted: &Value,
) -> bool {
    if emitted_format != "gemini:generate_content" {
        return false;
    }
    let original = original
        .get("request")
        .filter(|request| request.get("tools").is_some())
        .unwrap_or(original);
    let context = json!({"original_request_body":original, "client_api_format":original_format});
    let aliases =
        crate::formats::openai::namespace::NamespaceToolAliases::from_report_context(&context);
    fn declarations<'a>(
        tools: &'a [Value],
        namespace: Option<&str>,
        aliases: &crate::formats::openai::namespace::NamespaceToolAliases,
        depth: usize,
        output: &mut Vec<(String, &'a Value)>,
    ) {
        if depth > 16 || output.len() >= MAX_NODES {
            return;
        }
        for tool in tools {
            if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                if let Some(nested) = tool.get("tools").and_then(Value::as_array) {
                    declarations(
                        nested,
                        tool.get("name").and_then(Value::as_str),
                        aliases,
                        depth + 1,
                        output,
                    );
                }
            }
            for key in ["functionDeclarations", "function_declarations"] {
                if let Some(nested) = tool.get(key).and_then(Value::as_array) {
                    declarations(nested, namespace, aliases, depth + 1, output);
                }
            }
            let declaration = tool.get("function").unwrap_or(tool);
            if let (Some(name), Some(schema)) = (
                declaration.get("name").and_then(Value::as_str),
                declaration
                    .get("parametersJsonSchema")
                    .or_else(|| declaration.get("parameters_json_schema"))
                    .or_else(|| declaration.get("parameters"))
                    .or_else(|| declaration.get("input_schema")),
            ) {
                let name = namespace
                    .and_then(|ns| aliases.chat_name(ns, name))
                    .unwrap_or(name);
                output.push((name.to_string(), schema));
            }
        }
    }
    fn changed(before: &Value, after: &Value, root: bool, depth: usize, nodes: &mut usize) -> bool {
        if depth > 32 || *nodes >= MAX_NODES || opaque(before) {
            return false;
        }
        *nodes += 1;
        if !root && free_object(before) {
            return after
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind.eq_ignore_ascii_case("string"))
                && after
                    .get("description")
                    .and_then(Value::as_str)
                    .is_some_and(|text| text.contains(HINT));
        }
        if let Some(properties) = before.get("properties").and_then(Value::as_object) {
            for (name, schema) in properties {
                if let Some(actual) = after.get("properties").and_then(|props| props.get(name)) {
                    if changed(schema, actual, false, depth + 1, nodes) {
                        return true;
                    }
                }
            }
        }
        before
            .get("items")
            .zip(after.get("items"))
            .is_some_and(|(before, after)| changed(before, after, false, depth + 1, nodes))
    }
    let emitted = emitted
        .get("request")
        .filter(|value| value.get("tools").is_some())
        .unwrap_or(emitted);
    let mut before = Vec::new();
    let mut after = Vec::new();
    if let Some(tools) = original.get("tools").and_then(Value::as_array) {
        declarations(tools, None, &aliases, 0, &mut before);
    }
    if let Some(tools) = emitted.get("tools").and_then(Value::as_array) {
        declarations(tools, None, &aliases, 0, &mut after);
    }
    let mut nodes = 0;
    after.iter().any(|(name, actual)| {
        let name = crate::formats::openai::namespace::gemini_original_tool_name(name, &context);
        let matches: Vec<_> = before
            .iter()
            .filter(|(original, _)| original == &name)
            .collect();
        matches.len() == 1 && changed(matches[0].1, actual, true, 0, &mut nodes)
    })
}

fn restore(schema: &Value, input: &mut Value, root: bool, depth: usize, nodes: &mut usize) -> bool {
    if depth > 32 || *nodes >= MAX_NODES || opaque(schema) {
        return false;
    }
    *nodes += 1;
    if !root && free_object(schema) {
        let Some(text) = input.as_str().filter(|text| text.len() <= 1024 * 1024) else {
            return false;
        };
        let Ok(object @ Value::Object(_)) = serde_json::from_str::<Value>(text) else {
            return false;
        };
        *input = object;
        return true;
    }
    let mut changed = false;
    if let (Some(properties), Some(object)) = (
        schema.get("properties").and_then(Value::as_object),
        input.as_object_mut(),
    ) {
        for (name, property) in properties {
            if let Some(value) = object.get_mut(name) {
                changed |= restore(property, value, false, depth + 1, nodes);
            }
        }
    }
    if let (Some(items), Some(values)) = (
        schema.get("items").filter(|items| items.is_object()),
        input.as_array_mut(),
    ) {
        for value in values {
            changed |= restore(items, value, false, depth + 1, nodes);
        }
    }
    changed
}

pub fn gemini_free_object_schema_enabled(report_context: &Value) -> bool {
    report_context
        .get("gemini_free_object_schema")
        .and_then(Value::as_bool)
        == Some(true)
        || report_context
            .pointer("/protocol_adaptation/request/actions")
            .and_then(Value::as_array)
            .is_some_and(|actions| {
                actions.iter().any(|action| {
                    action.get("rule").and_then(Value::as_str) == Some("gemini_free_object_string")
                })
            })
}

pub fn restore_gemini_tool_input(name: &str, input: &mut Value, report_context: &Value) -> bool {
    if !gemini_free_object_schema_enabled(report_context) {
        return false;
    }
    let Some(body) = report_context.get("original_request_body") else {
        return false;
    };
    let body = body
        .get("request")
        .filter(|request| request.get("tools").is_some())
        .unwrap_or(body);
    let aliases = crate::formats::openai::namespace::NamespaceToolAliases::from_report_context(
        report_context,
    );
    let qualified = aliases.responses_name(name);
    let mut schemas = Vec::new();
    fn find<'a>(
        values: &'a [Value],
        name: &str,
        qualified: Option<(&str, &str)>,
        namespace: Option<&str>,
        depth: usize,
        schemas: &mut Vec<&'a Value>,
    ) {
        if depth > 16 {
            return;
        }
        for tool in values {
            if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                if let Some(nested) = tool.get("tools").and_then(Value::as_array) {
                    find(
                        nested,
                        name,
                        qualified,
                        tool.get("name").and_then(Value::as_str),
                        depth + 1,
                        schemas,
                    );
                }
                continue;
            }
            for key in ["functionDeclarations", "function_declarations"] {
                if let Some(declarations) = tool.get(key).and_then(Value::as_array) {
                    find(declarations, name, qualified, namespace, depth + 1, schemas);
                }
            }
            let declaration = tool.get("function").unwrap_or(tool);
            let Some(tool_name) = declaration.get("name").and_then(Value::as_str) else {
                continue;
            };
            let matches = qualified
                .map(|(ns, child)| namespace == Some(ns) && tool_name == child)
                .unwrap_or(tool_name == name);
            if matches {
                if let Some(schema) = declaration
                    .get("parametersJsonSchema")
                    .or_else(|| declaration.get("parameters_json_schema"))
                    .or_else(|| declaration.get("parameters"))
                    .or_else(|| declaration.get("input_schema"))
                {
                    schemas.push(schema);
                }
            }
        }
    }
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        find(tools, name, qualified, None, 0, &mut schemas);
    }
    // Ambiguous declarations cannot justify changing a model's argument.
    schemas.len() == 1 && restore(schemas[0], input, true, 0, &mut 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_objects_and_array_items_round_trip_only_object_strings() {
        let schema = json!({"type":"object","properties":{
            "payload":{"type":"object","description":"data"},
            "list":{"type":"array","items":{"type":"object"}},
            "union":{"anyOf":[{"type":"object"},{"type":"string"}]},
            "closed":{"type":"object","additionalProperties":false},
            "literal":{"type":"string"}
        }});
        let original =
            json!({"tools":[{"type":"function","function":{"name":"f","parameters":schema}}]});
        let mut request = original.clone();
        assert!(lower_free_objects_in_tools("openai:chat", &mut request));
        assert_eq!(
            request.pointer("/tools/0/function/parameters/properties/payload/type"),
            Some(&json!("string"))
        );
        assert_eq!(
            request.pointer("/tools/0/function/parameters/properties/union"),
            original.pointer("/tools/0/function/parameters/properties/union")
        );
        assert!(!lower_free_objects_in_tools("openai:chat", &mut request));
        let context = json!({"original_request_body":original,"gemini_free_object_schema":true});
        let mut input = json!({"payload":"{\"nested\":{\"x\":1}}","list":["{\"a\":true}","[1]","broken"],"literal":"{\"keep\":1}","union":"{\"keep\":2}"});
        assert!(restore_gemini_tool_input("f", &mut input, &context));
        assert_eq!(input["payload"], json!({"nested":{"x":1}}));
        assert_eq!(input["list"], json!([{"a":true},"[1]","broken"]));
        assert!(input["literal"].is_string());
        assert!(input["union"].is_string());
        assert!(!restore_gemini_tool_input("f", &mut input, &context));
    }

    #[test]
    fn ordinary_gemini_json_schema_and_unmarked_replies_stay_intact() {
        let schema = json!({"type":"object","properties":{"data":{"type":"object"}}});
        let original = json!({"tools":[{"functionDeclarations":[{"name":"f","parametersJsonSchema":schema}]}]});
        let mut body = original.clone();
        assert!(!lower_free_objects_in_tools(
            "gemini:generate_content",
            &mut body
        ));
        assert_eq!(body, original);
        let mut input = json!({"data":"{\"x\":1}"});
        assert!(!restore_gemini_tool_input(
            "f",
            &mut input,
            &json!({"original_request_body":original})
        ));
        assert!(input["data"].is_string());
    }

    #[test]
    fn reports_only_the_observed_substitution_in_restricted_schema() {
        let original = json!({"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"data":{"type":"object"}}}}}]});
        let mut emitted = json!({"tools":[{"functionDeclarations":[{"name":"f","parameters":original["tools"][0]["function"]["parameters"].clone()}]}]});
        assert!(!has_lowered_free_objects(
            "openai:chat",
            &original,
            "gemini:generate_content",
            &emitted
        ));
        lower_free_objects_in_tools("gemini:generate_content", &mut emitted);
        assert!(has_lowered_free_objects(
            "openai:chat",
            &original,
            "gemini:generate_content",
            &json!({"request":emitted})
        ));
    }
}

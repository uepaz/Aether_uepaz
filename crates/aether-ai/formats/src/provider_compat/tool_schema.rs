//! Target-specific tool schema adaptations. Traversal follows schema positions,
//! never arbitrary JSON objects (a property named `oneOf` remains a property).
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

const MAX_DEPTH: usize = 32;
const MAX_NODES: usize = 4096;
const MAPS: &[&str] = &[
    "properties",
    "$defs",
    "definitions",
    "patternProperties",
    "dependentSchemas",
];
const SINGLE: &[&str] = &[
    "items",
    "additionalProperties",
    "not",
    "if",
    "then",
    "else",
    "contains",
    "propertyNames",
    "unevaluatedProperties",
    "unevaluatedItems",
    "contentSchema",
];
const LISTS: &[&str] = &["anyOf", "oneOf", "allOf", "prefixItems"];

/// Final planner boundary for native and converted bodies. Explicit operator
/// tool/input rules own their result and are not overwritten by a static profile.
pub fn finalize_tool_schema_profile(
    format: &str,
    provider_type: &str,
    body: &mut Value,
    strict: bool,
    body_rules: Option<&Value>,
) -> Result<bool, &'static str> {
    if super::proxy::rules::body_rules_handle_subtree(body_rules, "tools")
        || super::proxy::rules::body_rules_handle_subtree(body_rules, "input")
    {
        return Ok(false);
    }
    apply_tool_schema_profile(format, provider_type, body, strict)
}

pub fn fold_tool_schema_roots(format: &str, body: &mut Value) -> bool {
    visit_tools(format, body, &mut |tool, schema_key| {
        tool.get_mut(schema_key).is_some_and(fold_schema_root)
    })
}

pub fn tool_one_of_as_any_of(format: &str, body: &mut Value) -> bool {
    visit_tools(format, body, &mut |tool, schema_key| {
        tool.get_mut(schema_key).is_some_and(one_of_as_any_of)
    })
}

/// Apply only known endpoint contracts. `strict` refers to the gateway policy,
/// not a client's tool `strict` request. Caller applies operator rules afterwards.
pub fn apply_tool_schema_profile(
    format: &str,
    provider_type: &str,
    body: &mut Value,
    strict: bool,
) -> Result<bool, &'static str> {
    let provider = provider_type.trim().to_ascii_lowercase();
    let format = crate::normalize_api_format_alias(format);
    let folds = format == "claude:messages" || matches!(provider.as_str(), "xai" | "grok");
    let codex = provider == "codex" && format.starts_with("openai:responses");
    if !folds && !codex {
        return Ok(false);
    }
    let mut candidate = body.clone();
    let mut changed = folds && fold_tool_schema_roots(&format, &mut candidate);
    if codex {
        changed |= codex_tool_strict(&mut candidate);
    }
    if changed && strict {
        return Err(
            "target tool schema requires a lossy adaptation forbidden by strict_format_conversion",
        );
    }
    if changed {
        *body = candidate;
    }
    Ok(changed)
}

pub fn codex_tool_strict(body: &mut Value) -> bool {
    visit_tools("openai:responses", body, &mut |tool, schema_key| match tool
        .get("strict")
        .and_then(Value::as_bool)
    {
        Some(false) => false,
        None => {
            tool.insert("strict".into(), Value::Bool(false));
            true
        }
        Some(true) => {
            let Some(schema) = tool.get(schema_key) else {
                tool.insert("strict".into(), Value::Bool(false));
                return true;
            };
            let mut lowered = schema.clone();
            let changed = one_of_as_any_of(&mut lowered);
            let mut budget = MAX_NODES;
            if strict_schema(&lowered, true, 0, &mut budget) {
                if changed {
                    tool.insert(schema_key.into(), lowered);
                }
                changed
            } else {
                tool.insert("strict".into(), Value::Bool(false));
                true
            }
        }
    })
}

fn strict_schema(schema: &Value, root: bool, depth: usize, budget: &mut usize) -> bool {
    if depth > MAX_DEPTH || *budget == 0 {
        return false;
    }
    *budget -= 1;
    let Some(schema) = schema.as_object() else {
        return false;
    };
    const ALLOWED: &[&str] = &[
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "anyOf",
        "$ref",
        "$defs",
        "definitions",
        "enum",
        "const",
        "description",
        "title",
        "default",
        "pattern",
        "format",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minItems",
        "maxItems",
        "$schema",
        "$id",
        "$comment",
        "examples",
    ];
    if schema.keys().any(|key| !ALLOWED.contains(&key.as_str()))
        || root && schema.get("type").and_then(Value::as_str) != Some("object")
    {
        return false;
    }
    if schema
        .get("pattern")
        .and_then(Value::as_str)
        .is_some_and(|pattern| {
            ["(?=", "(?!", "(?<=", "(?<!"]
                .iter()
                .any(|prefix| pattern.contains(prefix))
        })
    {
        return false;
    }
    if !["type", "anyOf", "$ref", "enum"]
        .iter()
        .any(|key| schema.contains_key(*key))
    {
        return false;
    }
    let is_type = |kind: &str| {
        schema.get("type").is_some_and(|value| {
            value.as_str() == Some(kind)
                || value
                    .as_array()
                    .is_some_and(|values| values.iter().any(|value| value.as_str() == Some(kind)))
        })
    };
    if is_type("object") {
        let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
            return false;
        };
        if schema.get("additionalProperties").and_then(Value::as_bool) != Some(false) {
            return false;
        }
        let required = required_fields(schema.get("required"));
        if properties.iter().any(|(name, value)| {
            !required.contains(name) || !strict_schema(value, false, depth + 1, budget)
        }) {
            return false;
        }
    } else if schema.contains_key("additionalProperties") {
        return false;
    }
    if is_type("array")
        && schema
            .get("items")
            .is_none_or(|items| !strict_schema(items, false, depth + 1, budget))
    {
        return false;
    }
    if let Some(union) = schema.get("anyOf") {
        let Some(branches) = union.as_array().filter(|branches| !branches.is_empty()) else {
            return false;
        };
        if branches
            .iter()
            .any(|branch| !strict_schema(branch, false, depth + 1, budget))
        {
            return false;
        }
    }
    for key in ["$defs", "definitions"] {
        if let Some(definitions) = schema.get(key) {
            let Some(definitions) = definitions.as_object() else {
                return false;
            };
            if definitions
                .values()
                .any(|value| !strict_schema(value, false, depth + 1, budget))
            {
                return false;
            }
        }
    }
    true
}

pub(crate) fn fold_schema_root(schema: &mut Value) -> bool {
    if !schema.is_object() {
        return false;
    }
    let original = schema.clone();
    let mut budget = MAX_NODES;
    let Some(folded) = folded_root(&original, &original, 0, &mut budget) else {
        return false;
    };
    if folded == original {
        return false;
    }
    *schema = folded;
    true
}

fn folded_root(root: &Value, schema: &Value, depth: usize, budget: &mut usize) -> Option<Value> {
    if depth > 8 || *budget == 0 {
        return None;
    }
    *budget -= 1;
    let schema = if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        if !reference.starts_with("#/$defs/") && !reference.starts_with("#/definitions/") {
            return None;
        }
        root.pointer(&reference[1..])?
    } else {
        schema
    };
    let mut output = schema.as_object()?.clone();
    let union = ["allOf", "anyOf", "oneOf"]
        .iter()
        .any(|key| output.contains_key(*key));
    if ["allOf", "anyOf", "oneOf"].iter().any(|key| {
        output
            .get(*key)
            .is_some_and(|value| value.as_array().is_none_or(Vec::is_empty))
    }) {
        return None;
    }
    if output.get("type").and_then(Value::as_str) == Some("object") && !union {
        return Some(schema.clone());
    }
    let mut properties = output
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut required = required_fields(output.get("required"));
    if let Some(branches) = output
        .remove("allOf")
        .and_then(|value| value.as_array().cloned())
    {
        for branch in branches {
            let branch = folded_root(root, &branch, depth + 1, budget)?;
            if let Some(props) = branch.get("properties").and_then(Value::as_object) {
                for (name, value) in props {
                    properties
                        .entry(name.clone())
                        .or_insert_with(|| value.clone());
                }
            }
            required.extend(required_fields(branch.get("required")));
        }
    }
    let mut branches = Vec::new();
    for key in ["anyOf", "oneOf"] {
        if let Some(alternatives) = output
            .remove(key)
            .and_then(|value| value.as_array().cloned())
        {
            for branch in alternatives {
                let resolved = if branch.get("$ref").is_some()
                    || ["anyOf", "oneOf", "allOf"]
                        .iter()
                        .any(|key| branch.get(key).is_some())
                {
                    folded_root(root, &branch, depth + 1, budget)?
                } else {
                    branch
                };
                if resolved.get("type").and_then(Value::as_str) == Some("object")
                    || resolved.get("properties").is_some()
                {
                    branches.push(resolved);
                }
            }
        }
    }
    let mut alternatives = BTreeMap::<String, Vec<Value>>::new();
    let mut common: Option<BTreeSet<String>> = None;
    for branch in branches {
        let branch_required = required_fields(branch.get("required"));
        common = Some(match common {
            Some(previous) => previous.intersection(&branch_required).cloned().collect(),
            None => branch_required,
        });
        if let Some(props) = branch.get("properties").and_then(Value::as_object) {
            for (name, value) in props {
                if properties.contains_key(name) {
                    continue;
                }
                let choices = alternatives.entry(name.clone()).or_default();
                if !choices.contains(value) {
                    choices.push(value.clone());
                }
            }
        }
    }
    for (name, mut choices) in alternatives {
        properties.insert(
            name,
            if choices.len() == 1 {
                choices.pop().unwrap()
            } else {
                json!({"anyOf":choices})
            },
        );
    }
    required.extend(common.unwrap_or_default());
    output.insert("type".into(), json!("object"));
    output.insert("properties".into(), Value::Object(properties));
    if required.is_empty() {
        output.remove("required");
    } else {
        output.insert("required".into(), json!(required));
    }
    Some(Value::Object(output))
}

fn required_fields(value: Option<&Value>) -> BTreeSet<String> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

pub(crate) fn one_of_as_any_of(schema: &mut Value) -> bool {
    let mut copy = schema.clone();
    let mut budget = MAX_NODES;
    if !walk_schema(&mut copy, 0, &mut budget, &mut |object| {
        if !object.contains_key("anyOf") && object.get("oneOf").is_some_and(Value::is_array) {
            if let Some(one) = object.remove("oneOf") {
                object.insert("anyOf".into(), one);
            }
        }
    }) || copy == *schema
    {
        return false;
    }
    *schema = copy;
    true
}

fn walk_schema(
    value: &mut Value,
    depth: usize,
    budget: &mut usize,
    f: &mut impl FnMut(&mut Map<String, Value>),
) -> bool {
    if depth > MAX_DEPTH || *budget == 0 {
        return false;
    }
    *budget -= 1;
    let Some(object) = value.as_object_mut() else {
        return true;
    };
    for key in MAPS {
        if let Some(map) = object.get_mut(*key).and_then(Value::as_object_mut) {
            for sub in map.values_mut() {
                if !walk_schema(sub, depth + 1, budget, f) {
                    return false;
                }
            }
        }
    }
    for key in SINGLE {
        if let Some(sub) = object.get_mut(*key) {
            if !walk_schema(sub, depth + 1, budget, f) {
                return false;
            }
        }
    }
    for key in LISTS {
        if let Some(list) = object.get_mut(*key).and_then(Value::as_array_mut) {
            for sub in list {
                if !walk_schema(sub, depth + 1, budget, f) {
                    return false;
                }
            }
        }
    }
    f(object);
    true
}

fn visit_tools(
    format: &str,
    body: &mut Value,
    f: &mut impl FnMut(&mut Map<String, Value>, &str) -> bool,
) -> bool {
    visit_tools_with_rules(format, body, None, f)
}

/// Visit declarations only, including namespaces and known Responses history
/// loads. Operator rules own tools and input independently.
pub(crate) fn visit_tools_with_rules(
    format: &str,
    body: &mut Value,
    rules: Option<&Value>,
    f: &mut impl FnMut(&mut Map<String, Value>, &str) -> bool,
) -> bool {
    let format = crate::normalize_api_format_alias(format);
    if !matches!(
        format.as_str(),
        "openai:chat" | "openai:responses" | "openai:responses:compact" | "claude:messages"
    ) {
        return false;
    }
    fn tools(
        format: &str,
        list: &mut [Value],
        depth: usize,
        f: &mut impl FnMut(&mut Map<String, Value>, &str) -> bool,
    ) -> bool {
        if depth > MAX_DEPTH {
            return false;
        }
        let mut changed = false;
        for tool in list {
            let Some(tool) = tool.as_object_mut() else {
                continue;
            };
            if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                if let Some(nested) = tool.get_mut("tools").and_then(Value::as_array_mut) {
                    changed |= tools(format, nested, depth + 1, f);
                }
            } else if format == "claude:messages" {
                if tool.contains_key("input_schema") {
                    changed |= f(tool, "input_schema");
                }
            } else if format == "openai:chat" {
                if let Some(function) = tool.get_mut("function").and_then(Value::as_object_mut) {
                    changed |= f(function, "parameters");
                }
            } else if tool.get("type").and_then(Value::as_str) == Some("function") {
                changed |= f(tool, "parameters");
            }
        }
        changed
    }
    let mut changed = false;
    if !super::proxy::rules::body_rules_handle_subtree(rules, "tools") {
        if let Some(list) = body.get_mut("tools").and_then(Value::as_array_mut) {
            changed |= tools(&format, list, 0, f);
        }
    }
    if format.starts_with("openai:responses")
        && !super::proxy::rules::body_rules_handle_subtree(rules, "input")
    {
        if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
            for item in input {
                if matches!(
                    item.get("type").and_then(Value::as_str),
                    Some("additional_tools" | "tool_search_output")
                ) {
                    if let Some(list) = item.get_mut("tools").and_then(Value::as_array_mut) {
                        changed |= tools(&format, list, 0, f);
                    }
                }
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    fn union_tool() -> Value {
        json!({"type":"function","name":"pick","parameters":{"oneOf":[
            {"type":"object","properties":{"mode":{"const":"a"},"a":{"type":"string"}},"required":["mode","a"]},
            {"type":"object","properties":{"mode":{"const":"b"},"b":{"type":"number"}},"required":["mode","b"]}
        ]}})
    }

    #[test]
    fn folds_root_union_properties_and_common_required_idempotently() {
        let mut body = json!({"tools":[union_tool()]});
        assert!(fold_tool_schema_roots("openai:responses", &mut body));
        let schema = &body["tools"][0]["parameters"];
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["required"], json!(["mode"]));
        assert!(schema["properties"]["a"].is_object());
        assert!(schema["properties"]["b"].is_object());
        assert_eq!(
            schema["properties"]["mode"]["anyOf"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert!(!fold_tool_schema_roots("openai:responses", &mut body));
    }

    #[test]
    fn nested_local_ref_unions_and_allof_keep_properties() {
        let mut schema = json!({"$defs":{"variants":{"anyOf":[{"type":"object","properties":{"a":{"type":"string"}}},{"type":"object","properties":{"b":{"type":"string"}}}]}},
            "allOf":[{"type":"object","properties":{"base":{"type":"string"}},"required":["base"]}],
            "oneOf":[{"$ref":"#/$defs/variants"},{"type":"object","properties":{"c":{"type":"string"}}}]});
        assert!(fold_schema_root(&mut schema));
        for name in ["a", "b", "c", "base"] {
            assert!(schema["properties"].get(name).is_some());
        }
        assert_eq!(schema["required"], json!(["base"]));
    }

    #[test]
    fn keyword_lowering_does_not_rename_property_names_or_collapse_dual_constraints() {
        let mut body = json!({"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{
            "oneOf":{"oneOf":[{"type":"string"},{"type":"number"}]},
            "both":{"oneOf":[{"type":"string"}],"anyOf":[{"type":"string"}]}
        }}}]});
        assert!(tool_one_of_as_any_of("openai:responses", &mut body));
        let props = &body["tools"][0]["parameters"]["properties"];
        assert!(props.get("oneOf").is_some());
        assert!(props["oneOf"].get("anyOf").is_some());
        assert!(props["both"].get("oneOf").is_some());
        assert!(!tool_one_of_as_any_of("openai:responses", &mut body));
    }

    #[test]
    fn codex_defaults_false_and_retains_explicit_strict_only_for_compilable_schema() {
        let valid = json!({"type":"object","properties":{"oneOf":{"oneOf":[{"type":"string"},{"type":"number"}]}},"required":["oneOf"],"additionalProperties":false});
        let invalid = json!({"type":"object","properties":{"a":{"type":"string","pattern":"(?=x)"}},"required":["a"],"additionalProperties":false});
        let mut body = json!({"tools":[{"type":"namespace","name":"ns","tools":[
            {"type":"function","name":"default","parameters":valid},
            {"type":"function","name":"valid","parameters":valid,"strict":true},
            {"type":"function","name":"invalid","parameters":invalid,"strict":true}
        ]}],"input":[{"type":"additional_tools","tools":[{"type":"function","name":"added","parameters":{"type":"object"}}]}]});
        assert!(codex_tool_strict(&mut body));
        let tools = &body["tools"][0]["tools"];
        assert_eq!(tools[0]["strict"], false);
        assert_eq!(tools[1]["strict"], true);
        assert!(tools[1]["parameters"]["properties"]["oneOf"]
            .get("anyOf")
            .is_some());
        assert_eq!(tools[2]["strict"], false);
        assert_eq!(tools[2]["parameters"], invalid);
        assert_eq!(body["input"][0]["tools"][0]["strict"], false);
        assert!(!codex_tool_strict(&mut body));
    }

    #[test]
    fn target_profiles_strict_and_operator_rules_bound_schema_rewrites() {
        let original = json!({"tools":[union_tool()],"input":"hi"});
        let mut body = original.clone();
        assert!(
            !apply_tool_schema_profile("openai:responses", "custom", &mut body, false).unwrap()
        );
        assert_eq!(body, original);
        assert!(apply_tool_schema_profile("openai:responses", "xai", &mut body, true).is_err());
        assert_eq!(body, original);
        let rules = json!([{"action":"set","path":"tools","value":[]}]);
        assert!(!finalize_tool_schema_profile(
            "openai:responses",
            "xai",
            &mut body,
            false,
            Some(&rules)
        )
        .unwrap());
        assert_eq!(body, original);
        let nested_rules = json!([{"action":"set","path":"tools[0].parameters.oneOf","value":[]}]);
        assert!(!finalize_tool_schema_profile(
            "openai:responses",
            "xai",
            &mut body,
            false,
            Some(&nested_rules)
        )
        .unwrap());
        assert_eq!(body, original);
        assert!(apply_tool_schema_profile("openai:responses", "xai", &mut body, false).unwrap());
    }

    #[test]
    fn claude_runtime_folds_while_strict_rejects_root_union() {
        let body = json!({"model":"gpt","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":union_tool()}]});
        let converted = crate::convert_request_with_report(
            "openai:chat",
            "claude:messages",
            &body,
            &crate::FormatContext::default(),
        )
        .unwrap();
        assert_eq!(
            converted.value["tools"][0]["input_schema"]["type"],
            "object"
        );
        assert!(converted.value["tools"][0]["input_schema"]
            .get("oneOf")
            .is_none());
        assert!(converted
            .report
            .actions
            .iter()
            .any(|action| action.rule == crate::RequestConversionRule::ToolSchemaRootFolded));
        assert!(matches!(
            crate::convert_request(
                "openai:chat",
                "claude:messages",
                &body,
                &crate::FormatContext::default().with_strict_format_conversion(true)
            ),
            Err(crate::FormatError::LossyConversionBlocked { .. })
        ));
    }
}

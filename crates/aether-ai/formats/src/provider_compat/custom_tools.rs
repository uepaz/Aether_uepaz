//! Custom tools remain native when supported. A refused custom declaration can
//! use a string-valued function without changing which client executes it.
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value, json};

use crate::formats::shared::AiSurfaceFinalizeError;

const MAX_ARGUMENT_BYTES: usize = 16 * 1024 * 1024;
const MAX_TOOL_CALLS: usize = 1024;
const MAX_PENDING_CHAT_BYTES: usize = 1024 * 1024;
const MAX_TOOL_NAME_BYTES: usize = 1024;
const MAX_TOOL_ID_BYTES: usize = 4096;
const MAX_TOOL_NAME_CANDIDATES: usize = 1024;
static CUSTOM_REFUSAL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)unsupported custom tool|custom tools? (?:with a grammar format )?(?:is |are )?not (?:supported|allowed)|(?:unsupported|unknown|invalid) tool type[^\n{}]{0,20}?['"\x60]custom['"\x60]|tool type ['"\x60]custom['"\x60] (?:is )?(?:not supported|unsupported)|unknown variant[^\n{}]{0,20}?['"\x60]custom['"\x60]"#)
        .expect("constant custom tool refusal")
});

pub fn custom_tools_refused(error: &str) -> bool {
    error.len() <= 1024 * 1024 && CUSTOM_REFUSAL.is_match(error)
}

fn definition(tool: &Value) -> Option<&Map<String, Value>> {
    (tool.get("type")?.as_str()? == "custom")
        .then(|| tool.get("custom").unwrap_or(tool).as_object())?
}

fn function_definition(tool: &Value) -> Option<Value> {
    let custom = definition(tool)?;
    let name = custom.get("name")?.as_str()?;
    if name.is_empty() || name.len() > 1024 {
        return None;
    }
    let mut function = Map::new();
    function.insert("name".into(), name.into());
    let mut description = custom
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if let Some(format) = custom.get("format").filter(|value| !value.is_null()) {
        match format.get("type").and_then(Value::as_str) {
            Some("text") => {}
            Some("grammar") => {
                let syntax = format.get("syntax")?.as_str()?;
                let grammar = format.get("definition")?.as_str()?;
                if !description.is_empty() {
                    description.push('\n');
                }
                description.push_str(&format!(
                    "Input must follow this {syntax} grammar:\n{grammar}"
                ));
            }
            _ => return None,
        }
    }
    if !description.is_empty() {
        function.insert("description".into(), description.into());
    }
    function.insert("parameters".into(), json!({"type":"object","properties":{"input":{"type":"string"}},"required":["input"],"additionalProperties":false}));
    // Loading and cache markers belong to the declaration, not the schema.
    for key in ["defer_loading", "cache_control"] {
        if let Some(value) = custom.get(key) {
            function.insert(key.into(), value.clone());
        }
    }
    Some(Value::Object(function))
}

fn wrap_declarations(tools: &mut Value, chat: bool, depth: usize) -> Option<bool> {
    if depth > 16 {
        return None;
    }
    let mut changed = false;
    for tool in tools.as_array_mut()? {
        match tool.get("type").and_then(Value::as_str) {
            Some("namespace") => {
                changed |= wrap_declarations(tool.get_mut("tools")?, false, depth + 1)?
            }
            Some("custom") => {
                let function = function_definition(tool)?;
                *tool = if chat {
                    json!({"type":"function","function":function})
                } else {
                    let mut object = function.as_object()?.clone();
                    object.insert("type".into(), "function".into());
                    Value::Object(object)
                };
                changed = true;
            }
            _ => {}
        }
    }
    Some(changed)
}

fn wrap_choice(choice: &mut Value, chat: bool) -> Option<()> {
    if choice.get("type").and_then(Value::as_str) == Some("custom") {
        let original = choice.as_object()?.clone();
        let custom = choice.get("custom").unwrap_or(choice);
        let name = custom.get("name")?.as_str()?.to_owned();
        *choice = if chat {
            json!({"type":"function","function":{"name":name}})
        } else {
            let mut object = original;
            object.insert("type".into(), "function".into());
            object.insert("name".into(), name.into());
            object.remove("custom");
            Value::Object(object)
        };
    } else if choice.get("type").and_then(Value::as_str) == Some("allowed_tools") {
        let tools = if chat {
            choice.get_mut("allowed_tools")?.get_mut("tools")?
        } else {
            choice.get_mut("tools")?
        }
        .as_array_mut()?;
        for tool in tools {
            wrap_choice(tool, chat)?;
        }
    }
    Some(())
}

/// Atomic, content-position-only rewrite. The caller owns strict policy,
/// administrator fields, signatures, retry budget and success-only learning.
pub fn wrap_custom_tools(format: &str, body: &Value) -> Option<Value> {
    let format = crate::normalize_api_format_alias(format);
    let chat = format == "openai:chat";
    if !chat
        && !matches!(
            format.as_str(),
            "openai:responses" | "openai:responses:compact"
        )
    {
        return None;
    }
    let mut result = body.clone();
    let mut changed = false;
    if let Some(tools) = result.get_mut("tools") {
        changed |= wrap_declarations(tools, chat, 0)?;
    }
    if !chat {
        if let Some(input) = result.get_mut("input").and_then(Value::as_array_mut) {
            for item in input {
                match item.get("type").and_then(Value::as_str) {
                    Some("additional_tools" | "tool_search_output") => {
                        if let Some(tools) = item.get_mut("tools") {
                            changed |= wrap_declarations(tools, false, 0)?;
                        }
                    }
                    Some("custom_tool_call") => {
                        let input = item.get("input")?.as_str()?;
                        let arguments = serde_json::to_string(&json!({"input":input})).ok()?;
                        let item = item.as_object_mut()?;
                        item.insert("type".into(), "function_call".into());
                        item.insert("arguments".into(), arguments.into());
                        item.remove("input");
                        changed = true;
                    }
                    Some("custom_tool_call_output") => {
                        item["type"] = "function_call_output".into();
                        changed = true;
                    }
                    _ => {}
                }
            }
        }
    } else if let Some(messages) = result.get_mut("messages").and_then(Value::as_array_mut) {
        for message in messages {
            for call in message
                .get_mut("tool_calls")
                .and_then(Value::as_array_mut)
                .into_iter()
                .flatten()
            {
                if call.get("type").and_then(Value::as_str) == Some("custom") {
                    let custom = call.get("custom")?;
                    let name = custom.get("name")?.as_str()?.to_owned();
                    let input = custom.get("input")?.as_str()?;
                    let arguments = serde_json::to_string(&json!({"input":input})).ok()?;
                    let object = call.as_object_mut()?;
                    object.insert("type".into(), "function".into());
                    object.insert(
                        "function".into(),
                        json!({"name":name,"arguments":arguments}),
                    );
                    object.remove("custom");
                    changed = true;
                }
            }
        }
    }
    if let Some(choice) = result.get_mut("tool_choice") {
        wrap_choice(choice, chat)?;
    }
    (changed && result != *body).then_some(result)
}

pub fn prepare_cross_format_custom(
    source: &str,
    target: &str,
    body: &Value,
    strict: bool,
) -> Result<Value, &'static str> {
    let source = crate::normalize_api_format_alias(source);
    let target = crate::normalize_api_format_alias(target);
    if !matches!(
        source.as_str(),
        "openai:chat" | "openai:responses" | "openai:responses:compact"
    ) || !matches!(
        target.as_str(),
        "claude:messages" | "gemini:generate_content"
    ) {
        return Ok(body.clone());
    }
    let Some(wrapped) = wrap_custom_tools(&source, body) else {
        fn custom_in(tools: &Value, depth: usize) -> bool {
            depth < 16
                && tools.as_array().into_iter().flatten().any(|tool| {
                    tool.get("type").and_then(Value::as_str) == Some("custom")
                        || (tool.get("type").and_then(Value::as_str) == Some("namespace")
                            && tool
                                .get("tools")
                                .is_some_and(|tools| custom_in(tools, depth + 1)))
                })
        }
        let custom = body.get("tools").is_some_and(|tools| custom_in(tools, 0))
            || body
                .get("input")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .any(|item| {
                    matches!(
                        item.get("type").and_then(Value::as_str),
                        Some("custom_tool_call" | "custom_tool_call_output")
                    ) || item.get("tools").is_some_and(|tools| custom_in(tools, 0))
                })
            || body
                .get("messages")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .flat_map(|message| {
                    message
                        .get("tool_calls")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                })
                .any(|call| call.get("type").and_then(Value::as_str) == Some("custom"));
        if custom {
            return Err(
                "custom tool definition or history cannot be represented by a string-valued function",
            );
        }
        return Ok(body.clone());
    };
    if strict {
        return Err("custom tools require a function wrapper in the target protocol");
    }
    Ok(wrapped)
}

pub fn finalize_custom_tools_profile(
    format: &str,
    source_format: Option<&str>,
    provider_type: &str,
    upstream_url: &str,
    body: &mut Value,
    strict: bool,
    body_rules: Option<&Value>,
) -> Result<bool, &'static str> {
    if crate::normalize_api_format_alias(format) != "openai:chat"
        || source_format
            .is_none_or(|source| crate::normalize_api_format_alias(source) == "openai:chat")
        || provider_type.eq_ignore_ascii_case("codex")
        || url::Url::parse(upstream_url)
            .ok()
            .is_some_and(|url| url.scheme() == "https" && url.host_str() == Some("api.openai.com"))
    {
        return Ok(false);
    }
    let Some(prepared) = wrap_custom_tools(format, body) else {
        return Ok(false);
    };
    if strict {
        return Err("custom tools require a function wrapper on this Chat destination");
    }
    if ["tools", "messages", "tool_choice"]
        .iter()
        .any(|root| super::proxy::rules::body_rules_handle_subtree(body_rules, root))
    {
        return Err(
            "custom tool compatibility cannot rewrite operator-managed tool declarations or history",
        );
    }
    *body = prepared;
    Ok(true)
}

pub(crate) fn custom_input(arguments: &str) -> Option<String> {
    // Called only for an identity that the client declared as custom. Models
    // can add wrapper fields, emit a bare JSON string or write the custom input
    // directly; the client still receives the exact free-form string.
    Some(match serde_json::from_str::<Value>(arguments) {
        Ok(Value::String(value)) => value,
        Ok(value) => value
            .get("input")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| arguments.to_owned()),
        Err(_) => arguments.to_owned(),
    })
}

/// Declared identities, including namespace aliases, are the only calls that
/// can be restored. A normal function sharing an identity makes it ambiguous.
#[derive(Default)]
struct CustomIdentities(BTreeSet<(String, String)>, BTreeSet<(String, String)>);

impl CustomIdentities {
    fn from_context(context: &Value) -> Self {
        fn collect(
            tools: &[Value],
            namespace: &str,
            depth: usize,
            custom: &mut BTreeSet<(String, String)>,
            functions: &mut BTreeSet<(String, String)>,
        ) {
            if depth > 16 {
                return;
            }
            for tool in tools.iter().take(4096) {
                if tool.get("type").and_then(Value::as_str) == Some("namespace") {
                    if let (Some(name), Some(children)) = (
                        tool.get("name").and_then(Value::as_str),
                        tool.get("tools").and_then(Value::as_array),
                    ) {
                        if name.len() <= MAX_TOOL_NAME_BYTES {
                            collect(children, name, depth + 1, custom, functions);
                        }
                    }
                    continue;
                }
                let kind = tool
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("function");
                let value = tool.get(kind).unwrap_or(tool);
                let Some(name) = value
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty() && name.len() <= MAX_TOOL_NAME_BYTES)
                else {
                    continue;
                };
                let identity = (namespace.to_owned(), name.to_owned());
                if kind == "custom" {
                    custom.insert(identity);
                } else {
                    functions.insert(identity);
                }
            }
        }
        let mut custom = BTreeSet::new();
        let mut functions = BTreeSet::new();
        let tools =
            super::tool_search::request_tools_for_aliases(&context["original_request_body"]);
        collect(&tools, "", 0, &mut custom, &mut functions);
        let declared = custom.union(&functions).cloned().collect();
        custom.retain(|identity| !functions.contains(identity));
        Self(custom, declared)
    }

    fn contains(&self, item: &Value) -> bool {
        let Some(name) = item.get("name").and_then(Value::as_str) else {
            return false;
        };
        let namespace = item
            .get("namespace")
            .and_then(Value::as_str)
            .unwrap_or_default();
        self.0.contains(&(namespace.to_owned(), name.to_owned()))
    }

    fn resolve_chat_call(&self, state: &mut ChatCall, finished: bool, bytes: &mut usize) {
        if state.kind != ChatCallKind::Pending {
            return;
        }
        state.kind = match resolve_tool_name_candidates(
            &state.name_candidates,
            &state.namespace,
            &self.1,
            finished,
        ) {
            ToolNameResolution::Unique(name)
                if self.0.contains(&(state.namespace.clone(), name.clone())) =>
            {
                state.name = name;
                ChatCallKind::Custom
            }
            ToolNameResolution::Pending
                if state.name_candidates.iter().any(|candidate| {
                    has_declared_name_prefix(&self.0, &state.namespace, candidate)
                }) =>
            {
                ChatCallKind::Pending
            }
            _ => ChatCallKind::Ordinary,
        };
        if state.kind != ChatCallKind::Pending {
            state.clear_name_candidates(bytes);
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ToolNameResolution {
    Pending,
    Unknown,
    Ambiguous,
    Unique(String),
}

fn has_declared_name_prefix(
    declarations: &BTreeSet<(String, String)>,
    namespace: &str,
    prefix: &str,
) -> bool {
    declarations
        .range((namespace.to_owned(), prefix.to_owned())..)
        .next()
        .is_some_and(|(candidate_namespace, name)| {
            candidate_namespace == namespace && name.starts_with(prefix)
        })
}

/// Chat streams can contain deltas or repeated/cumulative headers. Keep both
/// interpretations only while they match a declared identity; equal fragments
/// are not evidence that the provider repeated a header.
pub(crate) fn extend_tool_name_candidates(
    previous: &BTreeSet<String>,
    fragment: &str,
    namespace: &str,
    declarations: &BTreeSet<(String, String)>,
) -> Result<BTreeSet<String>, AiSurfaceFinalizeError> {
    if fragment.len() > MAX_TOOL_NAME_BYTES {
        return Err(AiSurfaceFinalizeError::new(
            "custom tool name exceeds compatibility buffer limit",
        ));
    }
    if fragment.is_empty() {
        return Ok(previous.clone());
    }
    let mut next = BTreeSet::new();
    let mut insert = |candidate: String| -> Result<(), AiSurfaceFinalizeError> {
        if candidate.len() <= MAX_TOOL_NAME_BYTES
            && has_declared_name_prefix(declarations, namespace, &candidate)
        {
            next.insert(candidate);
            if next.len() > MAX_TOOL_NAME_CANDIDATES {
                return Err(AiSurfaceFinalizeError::new(
                    "custom tool name candidates exceed compatibility buffer limit",
                ));
            }
        }
        Ok(())
    };
    if previous.is_empty() {
        insert(fragment.to_owned())?;
    } else {
        for prefix in previous {
            if prefix.len().saturating_add(fragment.len()) <= MAX_TOOL_NAME_BYTES {
                insert(format!("{prefix}{fragment}"))?;
            }
            if fragment.starts_with(prefix.as_str()) {
                insert(fragment.to_owned())?;
            }
        }
    }
    Ok(next)
}

/// Before a call boundary, a single complete candidate is required. A partial
/// candidate can still receive more cumulative header fragments even if it
/// points at the same declaration. At a boundary, only complete candidates
/// count. Multiple complete identities remain ambiguous even if one is custom.
pub(crate) fn resolve_tool_name_candidates(
    candidates: &BTreeSet<String>,
    namespace: &str,
    declarations: &BTreeSet<(String, String)>,
    finished: bool,
) -> ToolNameResolution {
    let mut unique: Option<&str> = None;
    for candidate in candidates {
        for (_, name) in declarations
            .range((namespace.to_owned(), candidate.clone())..)
            .take_while(|(candidate_namespace, name)| {
                candidate_namespace == namespace && name.starts_with(candidate)
            })
        {
            if finished && name != candidate {
                continue;
            }
            if unique.is_some_and(|previous| previous != name) {
                return if finished {
                    ToolNameResolution::Ambiguous
                } else {
                    ToolNameResolution::Pending
                };
            }
            unique = Some(name);
        }
    }
    match unique {
        Some(name) if candidates.contains(name) && (finished || candidates.len() == 1) => {
            ToolNameResolution::Unique(name.to_owned())
        }
        Some(_) => ToolNameResolution::Pending,
        None => ToolNameResolution::Unknown,
    }
}

fn restore_item(
    item: &mut Value,
    names: &CustomIdentities,
    started: bool,
) -> Result<bool, &'static str> {
    if item.get("type").and_then(Value::as_str) != Some("function_call") || !names.contains(item) {
        return Ok(false);
    }
    let arguments = item
        .get("arguments")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let input = if started && arguments.is_empty() {
        String::new()
    } else {
        custom_input(arguments).ok_or("custom tool arguments require a string input")?
    };
    let item = item.as_object_mut().ok_or("invalid custom tool item")?;
    item.insert("type".into(), "custom_tool_call".into());
    item.insert("input".into(), input.into());
    item.remove("arguments");
    Ok(true)
}

pub fn restore_response(body: &mut Value, context: &Value) -> Result<bool, &'static str> {
    let names = CustomIdentities::from_context(context);
    let mut changed = super::tool_search::normalize_response_arguments(body);
    if let Some(output) = body.get_mut("output").and_then(Value::as_array_mut) {
        for item in output {
            changed |= restore_item(item, &names, false)?;
        }
    }
    for choice in body
        .get_mut("choices")
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        for call in choice
            .get_mut("message")
            .and_then(|message| message.get_mut("tool_calls"))
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if call
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind != "function")
            {
                continue;
            }
            let Some(function) = call
                .get("function")
                .filter(|function| names.contains(function))
            else {
                continue;
            };
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .ok_or("custom call has no name")?
                .to_owned();
            let input = custom_input(
                function
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            )
            .ok_or("custom tool arguments require a string input")?;
            let call = call.as_object_mut().ok_or("invalid custom call")?;
            call.remove("function");
            call.insert("type".into(), "custom".into());
            call.insert("custom".into(), json!({"name":name,"input":input}));
            changed = true;
        }
    }
    Ok(changed)
}

/// Incremental JSON string decoding; escaped Unicode split across fragments is
/// held until complete. The completed arguments still undergo full validation.
#[derive(Clone, Default)]
pub(crate) struct CustomInputStream {
    pending: Vec<u8>,
    root_started: bool,
    depth: usize,
    in_string: bool,
    escaped: bool,
    key: Vec<u8>,
    in_key: bool,
    want_key: bool,
    last_key: String,
    value: bool,
    input: bool,
    over: bool,
    bytes: usize,
    emitted_len: usize,
}

impl CustomInputStream {
    pub(crate) fn feed(&mut self, value: &str) -> Result<String, AiSurfaceFinalizeError> {
        self.bytes = self.bytes.saturating_add(value.len());
        if self.bytes > MAX_ARGUMENT_BYTES {
            return Err(AiSurfaceFinalizeError::new(
                "custom tool arguments exceed compatibility buffer limit",
            ));
        }
        if self.over {
            return Ok(String::new());
        }
        if self.input {
            self.pending.extend_from_slice(value.as_bytes());
            return self.take();
        }
        for (index, byte) in value.bytes().enumerate() {
            if !self.root_started {
                if byte.is_ascii_whitespace() {
                    continue;
                }
                self.root_started = true;
                // Only a root string or object can carry a streamed input.
                // Raw tool text may contain later quotes/braces: hold it for
                // the complete-input fallback instead of misreading a prefix.
                if !matches!(byte, b'"' | b'{') {
                    self.over = true;
                    return Ok(String::new());
                }
            }
            if self.in_string {
                if self.in_key {
                    self.key.push(byte);
                }
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                    if self.in_key {
                        self.in_key = false;
                        let mut key = vec![b'"'];
                        key.extend_from_slice(&self.key);
                        self.last_key = serde_json::from_slice(&key).unwrap_or_default();
                    }
                }
            } else if byte == b'"' && (self.depth == 0 || self.depth == 1 && self.value) {
                self.input = true;
                self.pending
                    .extend_from_slice(&value.as_bytes()[index + 1..]);
                return self.take();
            } else {
                match byte {
                    b'"' => {
                        self.in_string = true;
                        if self.depth == 1 && self.want_key {
                            self.in_key = true;
                            self.key.clear();
                            self.want_key = false;
                        }
                    }
                    b'{' | b'[' => {
                        self.depth += 1;
                        if self.depth == 1 && byte == b'{' {
                            self.want_key = true;
                        }
                    }
                    b'}' | b']' => {
                        self.depth = self.depth.saturating_sub(1);
                        if self.depth == 0 {
                            self.over = true;
                            return Ok(String::new());
                        }
                    }
                    b':' if self.depth == 1 => self.value = self.last_key == "input",
                    b',' if self.depth == 1 => {
                        self.want_key = true;
                        self.value = false;
                    }
                    b' ' | b'\t' | b'\n' | b'\r' => {}
                    _ if self.depth == 0 => {
                        self.over = true;
                        return Ok(String::new());
                    }
                    _ if self.depth == 1 => self.value = false,
                    _ => {}
                }
            }
        }
        Ok(String::new())
    }

    fn take(&mut self) -> Result<String, AiSurfaceFinalizeError> {
        let mut end = 0;
        let mut complete = false;
        while end < self.pending.len() {
            match self.pending[end] {
                b'"' => {
                    complete = true;
                    break;
                }
                b'\\' => {
                    if end + 2 > self.pending.len() {
                        break;
                    }
                    if self.pending[end + 1] != b'u' {
                        end += 2;
                        continue;
                    }
                    if end + 6 > self.pending.len() {
                        break;
                    }
                    let code = std::str::from_utf8(&self.pending[end + 2..end + 6])
                        .ok()
                        .and_then(|s| u16::from_str_radix(s, 16).ok());
                    if code.is_some_and(|code| (0xD800..0xDC00).contains(&code)) {
                        if end + 12 > self.pending.len() {
                            break;
                        }
                        end += 12;
                    } else {
                        end += 6;
                    }
                }
                _ => end += 1,
            }
        }
        while end > 0 && !complete && std::str::from_utf8(&self.pending[..end]).is_err() {
            end -= 1;
        }
        let mut quoted = vec![b'"'];
        quoted.extend_from_slice(&self.pending[..end]);
        quoted.push(b'"');
        let text = match serde_json::from_slice::<String>(&quoted) {
            Ok(text) => text,
            Err(_) if self.emitted_len == 0 => {
                // Nothing was exposed: defer to the completed raw-text fallback.
                self.over = true;
                self.pending.clear();
                return Ok(String::new());
            }
            Err(_) => {
                return Err(AiSurfaceFinalizeError::new(
                    "invalid custom tool input after emitted prefix",
                ));
            }
        };
        self.emitted_len = self.emitted_len.saturating_add(text.len());
        self.pending.drain(..end);
        if complete {
            self.over = true;
            self.pending.clear();
        }
        Ok(text)
    }
}

#[derive(Default)]
struct StreamCall {
    decoder: CustomInputStream,
    emitted: String,
    arguments: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChatCallKind {
    Pending,
    Ordinary,
    Custom,
}

struct ChatCall {
    choice: u64,
    index: u64,
    id: Option<String>,
    name: String,
    name_candidates: BTreeSet<String>,
    namespace: String,
    kind: ChatCallKind,
    header_emitted: bool,
    stream: StreamCall,
}

impl ChatCall {
    fn clear_name_candidates(&mut self, bytes: &mut usize) {
        *bytes -= self.name_candidates.iter().map(String::len).sum::<usize>();
        self.name_candidates.clear();
    }

    fn replace_name_candidates(
        &mut self,
        candidates: BTreeSet<String>,
        bytes: &mut usize,
    ) -> Result<(), AiSurfaceFinalizeError> {
        let next_bytes = (*bytes - self.name_candidates.iter().map(String::len).sum::<usize>())
            .saturating_add(candidates.iter().map(String::len).sum::<usize>());
        if next_bytes > MAX_PENDING_CHAT_BYTES {
            return Err(AiSurfaceFinalizeError::new(
                "pending custom tool name candidates exceed compatibility buffer limit",
            ));
        }
        self.name_candidates = candidates;
        *bytes = next_bytes;
        Ok(())
    }
}

struct PendingChatRecord {
    event: Value,
    original: Vec<u8>,
    bindings: Vec<(usize, usize, u64)>,
    close_before: Vec<u64>,
    close_after: Vec<u64>,
}

/// Post-process native Responses output. Cross-format emitters already restore
/// known wrappers; those custom events pass through this layer untouched.
pub struct CustomToolStream {
    names: CustomIdentities,
    calls: BTreeMap<String, StreamCall>,
    buffered: Vec<u8>,
    scan: usize,
    line_start: usize,
    argument_bytes: usize,
    sequence_offset: u64,
    chat_calls: BTreeMap<u64, ChatCall>,
    chat_active: BTreeMap<(u64, u64), u64>,
    next_chat_call: u64,
    chat_pending: VecDeque<PendingChatRecord>,
    chat_pending_bytes: usize,
    chat_name_bytes: usize,
    chat_template: Option<Value>,
}

impl CustomToolStream {
    pub fn new(context: &Value) -> Option<Self> {
        let names = CustomIdentities::from_context(context);
        if names.0.is_empty()
            && !context
                .get("client_api_format")
                .and_then(Value::as_str)
                .is_some_and(|format| {
                    matches!(
                        crate::normalize_api_format_alias(format).as_str(),
                        "openai:responses" | "openai:responses:compact"
                    )
                })
        {
            return None;
        }
        Some(Self {
            names,
            calls: BTreeMap::new(),
            buffered: Vec::new(),
            scan: 0,
            line_start: 0,
            argument_bytes: 0,
            sequence_offset: 0,
            chat_calls: BTreeMap::new(),
            chat_active: BTreeMap::new(),
            next_chat_call: 0,
            chat_pending: VecDeque::new(),
            chat_pending_bytes: 0,
            chat_name_bytes: 0,
            chat_template: None,
        })
    }

    pub fn push_chunk(&mut self, bytes: &[u8]) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = Vec::new();
        for part in bytes.chunks(8192) {
            self.buffered.extend_from_slice(part);
            self.drain(false, &mut out)?;
            if self.buffered.len() > MAX_ARGUMENT_BYTES {
                return Err(AiSurfaceFinalizeError::new(
                    "custom tool SSE record exceeds compatibility buffer limit",
                ));
            }
        }
        Ok(out)
    }

    pub fn finish(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut out = Vec::new();
        self.drain(true, &mut out)?;
        if !self.buffered.is_empty() {
            let record = std::mem::take(&mut self.buffered);
            out.extend(self.transform(record)?);
        }
        out.extend(self.finish_chat()?);
        Ok(out)
    }

    fn drain(&mut self, eof: bool, out: &mut Vec<u8>) -> Result<(), AiSurfaceFinalizeError> {
        while self.scan < self.buffered.len() {
            let end = match self.buffered[self.scan] {
                b'\r' if self.scan + 1 == self.buffered.len() && !eof => break,
                b'\r' if self.buffered.get(self.scan + 1) == Some(&b'\n') => self.scan + 2,
                b'\r' | b'\n' => self.scan + 1,
                _ => {
                    self.scan += 1;
                    continue;
                }
            };
            if self.scan == self.line_start {
                let record = self.buffered.drain(..end).collect();
                out.extend(self.transform(record)?);
                self.scan = 0;
                self.line_start = 0;
            } else {
                self.scan = end;
                self.line_start = end;
            }
        }
        Ok(())
    }

    fn transform(&mut self, record: Vec<u8>) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut data = Vec::new();
        for line in record.split(|byte| matches!(byte, b'\r' | b'\n')) {
            let line = line.strip_prefix(b"\xef\xbb\xbf").unwrap_or(line);
            if let Some(value) = line.strip_prefix(b"data:") {
                if !data.is_empty() {
                    data.push(b'\n');
                }
                data.extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
            }
        }
        let Ok(mut event) = serde_json::from_slice::<Value>(&data) else {
            if data == b"[DONE]" {
                let mut output = self.finish_chat()?;
                output.extend(record);
                return Ok(output);
            }
            if !self.chat_pending.is_empty() {
                self.queue_chat_record(PendingChatRecord {
                    event: Value::Null,
                    original: record,
                    bindings: Vec::new(),
                    close_before: Vec::new(),
                    close_after: Vec::new(),
                })?;
                return self.drain_chat();
            }
            return Ok(record);
        };
        let kind = event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if event.get("choices").is_some_and(Value::is_array) {
            return self.transform_chat(event, record);
        }
        if !self.chat_pending.is_empty() {
            self.queue_chat_record(PendingChatRecord {
                event: Value::Null,
                original: record,
                bindings: Vec::new(),
                close_before: Vec::new(),
                close_after: Vec::new(),
            })?;
            return self.drain_chat();
        }
        let mut changed = false;
        match kind.as_str() {
            "response.output_item.added" | "response.output_item.done" => {
                let started = kind.ends_with("added");
                if let Some(item) = event.get_mut("item") {
                    changed |= super::tool_search::normalize_tool_search_arguments(item);
                    if item.get("type").and_then(Value::as_str) == Some("function_call")
                        && self.names.contains(item)
                    {
                        if self.calls.len() >= MAX_TOOL_CALLS {
                            return Err(AiSurfaceFinalizeError::new("too many custom tool calls"));
                        }
                        if let Some(id) = item.get("id").and_then(Value::as_str) {
                            self.calls.entry(id.to_owned()).or_default();
                        }
                        changed |= restore_item(item, &self.names, started)
                            .map_err(AiSurfaceFinalizeError::new)?;
                    }
                }
            }
            "response.function_call_arguments.delta" | "response.function_call_arguments.done" => {
                let id = event
                    .get("item_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if let Some(call) = self.calls.get_mut(id) {
                    if kind.ends_with("delta") {
                        self.argument_bytes = self.argument_bytes.saturating_add(
                            event
                                .get("delta")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .len(),
                        );
                        if self.argument_bytes > 64 * 1024 * 1024 {
                            return Err(AiSurfaceFinalizeError::new(
                                "custom tool stream exceeds compatibility buffer limit",
                            ));
                        }
                        let text = call.decoder.feed(
                            event
                                .get("delta")
                                .and_then(Value::as_str)
                                .unwrap_or_default(),
                        )?;
                        if text.is_empty() {
                            return Ok(Vec::new());
                        }
                        call.emitted.push_str(&text);
                        event["type"] = "response.custom_tool_call_input.delta".into();
                        event["delta"] = text.into();
                    } else {
                        let input = custom_input(
                            event
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or_default(),
                        )
                        .ok_or_else(|| {
                            AiSurfaceFinalizeError::new(
                                "custom tool arguments require a string input",
                            )
                        })?;
                        if !input.starts_with(&call.emitted) {
                            return Err(AiSurfaceFinalizeError::new(
                                "custom tool input disagrees with streamed fragments",
                            ));
                        }
                        let remainder = input[call.emitted.len()..].to_owned();
                        event["type"] = "response.custom_tool_call_input.done".into();
                        event["input"] = input.into();
                        event
                            .as_object_mut()
                            .expect("event object")
                            .remove("arguments");
                        if !remainder.is_empty() {
                            let mut delta = event.clone();
                            delta["type"] = "response.custom_tool_call_input.delta".into();
                            delta["delta"] = remainder.into();
                            delta.as_object_mut().expect("event object").remove("input");
                            let mut output = self.encode_numbered_event(&mut delta)?;
                            self.sequence_offset =
                                self.sequence_offset.checked_add(1).ok_or_else(|| {
                                    AiSurfaceFinalizeError::new(
                                        "custom tool sequence number overflow",
                                    )
                                })?;
                            output.extend(self.encode_numbered_event(&mut event)?);
                            return Ok(output);
                        }
                    }
                    changed = true;
                }
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                if let Some(output) = event
                    .get_mut("response")
                    .and_then(|body| body.get_mut("output"))
                    .and_then(Value::as_array_mut)
                {
                    for item in output {
                        changed |= super::tool_search::normalize_tool_search_arguments(item);
                        changed |= restore_item(item, &self.names, false)
                            .map_err(AiSurfaceFinalizeError::new)?;
                    }
                }
            }
            _ => {}
        }
        if changed || self.sequence_offset > 0 && event.get("sequence_number").is_some() {
            self.encode_numbered_event(&mut event)
        } else {
            Ok(record)
        }
    }

    fn encode_numbered_event(&self, event: &mut Value) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        if self.sequence_offset > 0 {
            if let Some(sequence) = event.get_mut("sequence_number") {
                let shifted = sequence
                    .as_u64()
                    .and_then(|value| value.checked_add(self.sequence_offset))
                    .ok_or_else(|| {
                        AiSurfaceFinalizeError::new("custom tool sequence number overflow")
                    })?;
                *sequence = shifted.into();
            }
        }
        encode_event(event)
    }

    fn transform_chat(
        &mut self,
        event: Value,
        original: Vec<u8>,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut record = PendingChatRecord {
            event,
            original,
            bindings: Vec::new(),
            close_before: Vec::new(),
            close_after: Vec::new(),
        };
        let choices = record.event["choices"]
            .as_array()
            .expect("Chat choices array");
        for (choice_position, choice) in choices.iter().enumerate() {
            let choice_index = choice["index"].as_u64().unwrap_or(0);
            for (call_position, call) in choice["delta"]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                let Some(index) = call["index"].as_u64() else {
                    continue;
                };
                let slot = (choice_index, index);
                let id = call["id"].as_str().filter(|id| !id.is_empty());
                if id.is_some_and(|id| id.len() > MAX_TOOL_ID_BYTES) {
                    return Err(AiSurfaceFinalizeError::new(
                        "custom tool ID exceeds compatibility buffer limit",
                    ));
                }
                let mut key = self.chat_active.get(&slot).copied();
                if let Some(old_key) = key {
                    let old = self.chat_calls.get_mut(&old_key).expect("active Chat call");
                    if id
                        .zip(old.id.as_deref())
                        .is_some_and(|(next, previous)| next != previous)
                    {
                        self.names
                            .resolve_chat_call(old, true, &mut self.chat_name_bytes);
                        record.close_before.push(old_key);
                        key = None;
                    }
                }
                let key = match key {
                    Some(key) => key,
                    None => {
                        if self.chat_calls.len() >= MAX_TOOL_CALLS {
                            return Err(AiSurfaceFinalizeError::new(
                                "too many pending custom tool calls",
                            ));
                        }
                        let key = self.next_chat_call;
                        self.next_chat_call = key.checked_add(1).ok_or_else(|| {
                            AiSurfaceFinalizeError::new("custom tool identity overflow")
                        })?;
                        self.chat_active.insert(slot, key);
                        self.chat_calls.insert(
                            key,
                            ChatCall {
                                choice: choice_index,
                                index,
                                id: id.map(ToOwned::to_owned),
                                name: String::new(),
                                name_candidates: BTreeSet::new(),
                                namespace: String::new(),
                                kind: ChatCallKind::Pending,
                                header_emitted: false,
                                stream: StreamCall::default(),
                            },
                        );
                        key
                    }
                };
                let state = self.chat_calls.get_mut(&key).expect("Chat call created");
                if state.id.is_none() {
                    state.id = id.map(ToOwned::to_owned);
                }
                if call["type"].as_str().is_some_and(|kind| kind != "function") {
                    if state.kind == ChatCallKind::Custom {
                        return Err(AiSurfaceFinalizeError::new(
                            "custom tool type changed after confirmation",
                        ));
                    }
                    state.kind = ChatCallKind::Ordinary;
                    state.clear_name_candidates(&mut self.chat_name_bytes);
                }
                if let Some(function) = call.get("function") {
                    if let Some(namespace) = function["namespace"].as_str() {
                        if namespace.len() > MAX_TOOL_NAME_BYTES {
                            return Err(AiSurfaceFinalizeError::new(
                                "custom tool namespace exceeds compatibility buffer limit",
                            ));
                        }
                        if state.kind == ChatCallKind::Custom && state.namespace != namespace {
                            return Err(AiSurfaceFinalizeError::new(
                                "custom tool namespace changed after confirmation",
                            ));
                        }
                        if state.kind != ChatCallKind::Ordinary {
                            state.namespace = namespace.into();
                        }
                    }
                    if let Some(name) = function["name"].as_str().filter(|name| !name.is_empty()) {
                        if state.kind != ChatCallKind::Ordinary {
                            if state.kind == ChatCallKind::Custom && state.name != name {
                                return Err(AiSurfaceFinalizeError::new(
                                    "custom tool name changed after confirmation",
                                ));
                            }
                            if state.kind == ChatCallKind::Pending {
                                let candidates = extend_tool_name_candidates(
                                    &state.name_candidates,
                                    name,
                                    &state.namespace,
                                    &self.names.1,
                                )?;
                                state.replace_name_candidates(
                                    candidates,
                                    &mut self.chat_name_bytes,
                                )?;
                                self.names.resolve_chat_call(
                                    state,
                                    false,
                                    &mut self.chat_name_bytes,
                                );
                            }
                        }
                    }
                }
                record.bindings.push((choice_position, call_position, key));
            }
            if choice["finish_reason"]
                .as_str()
                .is_some_and(|reason| !reason.is_empty())
            {
                let slots: Vec<_> = self
                    .chat_active
                    .keys()
                    .filter(|(choice, _)| *choice == choice_index)
                    .copied()
                    .collect();
                for slot in slots {
                    let key = self.chat_active.remove(&slot).expect("active slot");
                    if let Some(state) = self.chat_calls.get_mut(&key) {
                        self.names
                            .resolve_chat_call(state, true, &mut self.chat_name_bytes);
                    }
                    record.close_after.push(key);
                }
            }
        }
        let mut template = record.event.clone();
        if let Some(object) = template.as_object_mut() {
            object.remove("choices");
            object.remove("usage");
        }
        self.chat_template = Some(template);
        let mut output = self.drain_chat()?;
        self.queue_chat_record(record)?;
        output.extend(self.drain_chat()?);
        Ok(output)
    }

    fn queue_chat_record(
        &mut self,
        record: PendingChatRecord,
    ) -> Result<(), AiSurfaceFinalizeError> {
        let awaiting_identity = !self.chat_pending.is_empty()
            || record.bindings.iter().any(|(_, _, key)| {
                self.chat_calls
                    .get(key)
                    .is_some_and(|state| state.kind == ChatCallKind::Pending)
            });
        self.chat_pending_bytes = self
            .chat_pending_bytes
            .saturating_add(record.original.len());
        if awaiting_identity && self.chat_pending_bytes > MAX_PENDING_CHAT_BYTES {
            return Err(AiSurfaceFinalizeError::new(
                "pending custom tool headers exceed compatibility buffer limit",
            ));
        }
        self.chat_pending.push_back(record);
        Ok(())
    }

    fn drain_chat(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut output = Vec::new();
        while let Some(record) = self.chat_pending.front() {
            if record.bindings.iter().any(|(_, _, key)| {
                self.chat_calls
                    .get(key)
                    .is_some_and(|state| state.kind == ChatCallKind::Pending)
            }) {
                break;
            }
            let mut record = self.chat_pending.pop_front().expect("front exists");
            self.chat_pending_bytes -= record.original.len();
            output.extend(self.close_chat_calls(&record.close_before, &record.event)?);
            let mut changed = false;
            for (choice, call, key) in record.bindings {
                let Some(state) = self.chat_calls.get_mut(&key) else {
                    continue;
                };
                if state.kind != ChatCallKind::Custom {
                    continue;
                }
                let call = &mut record.event["choices"][choice]["delta"]["tool_calls"][call];
                let mut custom = Map::new();
                if !state.header_emitted {
                    custom.insert("name".into(), state.name.clone().into());
                    if !state.namespace.is_empty() {
                        custom.insert("namespace".into(), state.namespace.clone().into());
                    }
                }
                if let Some(arguments) = call.pointer("/function/arguments").and_then(Value::as_str)
                {
                    self.argument_bytes = self.argument_bytes.saturating_add(arguments.len());
                    if self.argument_bytes > 64 * 1024 * 1024 {
                        return Err(AiSurfaceFinalizeError::new(
                            "custom tool stream exceeds compatibility buffer limit",
                        ));
                    }
                    state.stream.arguments.push_str(arguments);
                    let input = state.stream.decoder.feed(arguments)?;
                    state.stream.emitted.push_str(&input);
                    custom.insert("input".into(), input.into());
                }
                let call = call
                    .as_object_mut()
                    .ok_or_else(|| AiSurfaceFinalizeError::new("invalid custom tool call"))?;
                call.remove("function");
                if !state.header_emitted || call.contains_key("type") {
                    call.insert("type".into(), "custom".into());
                }
                call.insert("custom".into(), Value::Object(custom));
                state.header_emitted = true;
                changed = true;
            }
            let tail = self.close_chat_calls(&record.close_after, &record.event)?;
            let has_payload = record.event["choices"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|choice| {
                    choice["delta"]
                        .as_object()
                        .is_some_and(|delta| !delta.is_empty())
                });
            if !tail.is_empty() && has_payload {
                // A finish can share a frame with the first/new tool header.
                // Publish that payload before its deferred raw input, then the
                // terminal and usage so SDKs attach the input to the right ID.
                let mut terminal = record.event.clone();
                let finished: Vec<_> = record.event["choices"]
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .filter_map(|choice| {
                        let reason = choice["finish_reason"]
                            .as_str()
                            .filter(|reason| !reason.is_empty())?
                            .to_owned();
                        let terminal =
                            json!({"index":choice["index"],"delta":{},"finish_reason":reason});
                        choice["finish_reason"] = Value::Null;
                        Some(terminal)
                    })
                    .collect();
                terminal["choices"] = finished.into();
                record.event.as_object_mut().unwrap().remove("usage");
                output.extend(crate::formats::shared::sse::encode_json_sse(
                    None,
                    &record.event,
                )?);
                output.extend(tail);
                output.extend(crate::formats::shared::sse::encode_json_sse(
                    None, &terminal,
                )?);
            } else {
                output.extend(tail);
                output.extend(if changed {
                    crate::formats::shared::sse::encode_json_sse(None, &record.event)?
                } else {
                    record.original
                });
            }
        }
        Ok(output)
    }

    fn close_chat_calls(
        &mut self,
        keys: &[u64],
        template: &Value,
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut output = Vec::new();
        for key in keys {
            let Some(mut state) = self.chat_calls.remove(key) else {
                continue;
            };
            state.clear_name_candidates(&mut self.chat_name_bytes);
            if state.kind != ChatCallKind::Custom {
                continue;
            }
            let input =
                custom_input(&state.stream.arguments).expect("custom input has raw fallback");
            let remainder = input.strip_prefix(&state.stream.emitted).ok_or_else(|| {
                AiSurfaceFinalizeError::new("custom tool input disagrees with emitted prefix")
            })?;
            if !remainder.is_empty() {
                let mut delta = template.clone();
                delta["choices"] = json!([{"index":state.choice,"delta":{"tool_calls":[{"index":state.index,"custom":{"input":remainder}}]},"finish_reason":null}]);
                if let Some(object) = delta.as_object_mut() {
                    object.remove("usage");
                }
                output.extend(crate::formats::shared::sse::encode_json_sse(None, &delta)?);
            }
        }
        Ok(output)
    }

    fn finish_chat(&mut self) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        for state in self.chat_calls.values_mut() {
            self.names
                .resolve_chat_call(state, true, &mut self.chat_name_bytes);
        }
        let mut output = self.drain_chat()?;
        let keys: Vec<_> = self.chat_calls.keys().copied().collect();
        if let Some(template) = self.chat_template.clone() {
            output.extend(self.close_chat_calls(&keys, &template)?);
        }
        self.chat_active.clear();
        Ok(output)
    }
}

fn encode_event(event: &Value) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
    crate::formats::shared::sse::encode_json_sse(event.get("type").and_then(Value::as_str), event)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round7_native_context(format: &str) -> Value {
        let tools = if format == "openai:chat" {
            json!([{"type":"custom","custom":{"name":"exec"}},
                   {"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}])
        } else {
            json!([{"type":"custom","name":"exec"},
                   {"type":"function","name":"lookup","parameters":{"type":"object"}}])
        };
        // The original declaration stays custom after the retry request has
        // been wrapped. This is the actual same-protocol response rewrite seam.
        json!({"provider_api_format":format,"client_api_format":format,
               "needs_conversion":false,"upstream_is_stream":true,
               "original_request_body":{"model":"m","tools":tools}})
    }

    fn round7_rewrite(
        format: &str,
        events: &[Value],
        chunk_size: usize,
    ) -> Result<Vec<Value>, AiSurfaceFinalizeError> {
        use crate::formats::shared::sse_framing::SseEventFramer;
        let context = round7_native_context(format);
        let mut rewriter =
            crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
                &context,
            ))
            .unwrap();
        let mut wire = Vec::new();
        for event in events {
            wire.extend(encode_event(event)?);
        }
        if format == "openai:chat" {
            wire.extend_from_slice(b"data: [DONE]\n\n");
        }
        let mut output = Vec::new();
        for chunk in wire.chunks(chunk_size) {
            output.extend(rewriter.push_chunk(chunk)?);
        }
        output.extend(rewriter.finish()?);
        let mut parsed = Vec::new();
        let mut framer = SseEventFramer::new(MAX_ARGUMENT_BYTES);
        framer.push_chunk(&output, |event| {
            if event.data != "[DONE]" {
                parsed.push(serde_json::from_str(&event.data).expect("rewritten event JSON"));
            }
            Ok(())
        })?;
        framer.finish(|event| {
            if event.data != "[DONE]" {
                parsed.push(serde_json::from_str(&event.data).expect("rewritten event JSON"));
            }
            Ok(())
        })?;
        Ok(parsed)
    }

    fn round7_chat_chunk(calls: Value, finish: Value) -> Value {
        // Empty tool_calls is itself a ChatTidy repair. Ordinary byte-preserving
        // fixtures use a normal empty delta so that rule is not under test.
        let delta = if calls.as_array().is_some_and(Vec::is_empty) {
            json!({})
        } else {
            json!({"tool_calls":calls})
        };
        json!({"id":"chatcmpl_round7","object":"chat.completion.chunk","created":1,"model":"m",
               "choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
    }

    fn round7_custom_sdk_projection(
        events: &[Value],
    ) -> (Vec<String>, String, String, String, bool) {
        let mut types = Vec::new();
        let mut id = String::new();
        let mut name = String::new();
        let mut input = String::new();
        let mut function_seen = false;
        for event in events {
            for choice in event["choices"].as_array().into_iter().flatten() {
                for call in choice["delta"]["tool_calls"]
                    .as_array()
                    .into_iter()
                    .flatten()
                {
                    if let Some(value) = call["type"].as_str() {
                        types.push(value.into());
                    }
                    if let Some(value) = call["id"].as_str() {
                        id = value.into();
                    }
                    if let Some(value) = call["custom"]["name"].as_str() {
                        name.push_str(value);
                    }
                    if let Some(value) = call["custom"]["input"].as_str() {
                        input.push_str(value);
                    }
                    function_seen |= call.get("function").is_some();
                }
            }
        }
        (types, id, name, input, function_seen)
    }

    fn round7_wire(format: &str, wire: &[u8]) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let context = round7_native_context(format);
        round7_wire_context(&context, wire)
    }

    fn round7_wire_context(
        context: &Value,
        wire: &[u8],
    ) -> Result<Vec<u8>, AiSurfaceFinalizeError> {
        let mut rewriter =
            crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
                context,
            ))
            .unwrap();
        let mut output = Vec::new();
        for chunk in wire.chunks(7) {
            output.extend(rewriter.push_chunk(chunk)?);
        }
        output.extend(rewriter.finish()?);
        Ok(output)
    }

    fn round8_assert_custom_name_fragments(name: &str, first: &str, second: &str) {
        round8_assert_custom_name_parts(name, &[first, second]);
    }

    fn round8_name_wire(parts: &[&str]) -> Vec<u8> {
        let mut wire = Vec::new();
        for (index, part) in parts.iter().enumerate() {
            let mut call = json!({"index":0,"function":{"name":part}});
            if index == 0 {
                call["id"] = "call_round8".into();
                call["type"] = "function".into();
            }
            let final_part = index == parts.len() - 1;
            if final_part {
                call["function"]["arguments"] = r#"{"input":"x"}"#.into();
            }
            wire.extend(
                encode_event(&round7_chat_chunk(
                    json!([call]),
                    if final_part {
                        json!("tool_calls")
                    } else {
                        Value::Null
                    },
                ))
                .unwrap(),
            );
        }
        wire.extend_from_slice(b"data: [DONE]\n\n");
        wire
    }

    fn round8_assert_custom_name_parts(name: &str, parts: &[&str]) {
        let mut context = round7_native_context("openai:chat");
        context["original_request_body"]["tools"] =
            json!([{"type":"custom","custom":{"name":name}}]);
        let wire = round8_name_wire(parts);
        let output = String::from_utf8(
            round7_wire_context(&context, &wire)
                .unwrap_or_else(|error| panic!("name={name}, parts={parts:?}: {error:?}")),
        )
        .unwrap();
        let events: Vec<Value> = output
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        let (types, id, actual_name, input, function_seen) = round7_custom_sdk_projection(&events);
        assert_eq!(
            types,
            ["custom"],
            "function headers must not leak to the SDK: name={name}, parts={parts:?}"
        );
        assert_eq!(id, "call_round8");
        assert_eq!(actual_name, name);
        assert_eq!(input, "x");
        assert!(
            !function_seen,
            "restored custom calls cannot contain function fields"
        );
    }

    #[test]
    fn round8_native_chat_repeated_tool_name_fragment_is_appended() {
        round8_assert_custom_name_fragments("abab", "ab", "ab");
    }

    #[test]
    fn round8_native_chat_tool_name_fragment_with_shared_prefix_is_appended() {
        round8_assert_custom_name_fragments("get_get_weather", "get_", "get_weather");
    }

    #[test]
    fn round8_native_chat_declared_name_delta_partitions_restore_the_same_sdk_call() {
        for name in ["abab", "get_get_weather", "aaaaa", "abcabc"] {
            round8_assert_custom_name_parts(name, &[name]);
            for first in 1..name.len() {
                round8_assert_custom_name_parts(name, &[&name[..first], &name[first..]]);
                for second in first + 1..name.len() {
                    round8_assert_custom_name_parts(
                        name,
                        &[&name[..first], &name[first..second], &name[second..]],
                    );
                }
            }
            let characters: Vec<_> = (0..name.len()).map(|i| &name[i..i + 1]).collect();
            round8_assert_custom_name_parts(name, &characters);
        }
    }

    #[test]
    fn round8_native_chat_repeated_complete_and_cumulative_headers_remain_supported() {
        for (name, parts) in [
            ("exec", vec!["exec", "exec", "exec"]),
            (
                "get_get_weather",
                vec!["get_", "get_get_", "get_get_weather"],
            ),
            ("abab", vec!["ab", "abab", "abab"]),
            ("aaaaa", vec!["a", "aa", "aaa", "aaaa", "aaaaa"]),
        ] {
            round8_assert_custom_name_parts(name, &parts);
        }
        let maximum = "n".repeat(MAX_TOOL_NAME_BYTES);
        round8_assert_custom_name_parts(&maximum, &[&maximum, &maximum]);
    }

    #[test]
    fn round8_native_chat_multiple_complete_name_interpretations_preserve_source_bytes() {
        for (tools, parts) in [
            (
                json!([{"type":"custom","custom":{"name":"ab"}}, {"type":"custom","custom":{"name":"abab"}}]),
                vec!["ab", "ab"],
            ),
            (
                json!([{"type":"function","function":{"name":"ab"}}, {"type":"custom","custom":{"name":"abab"}}]),
                vec!["ab", "ab"],
            ),
            (
                json!([{"type":"function","function":{"name":"get_weather"}}, {"type":"custom","custom":{"name":"get_get_weather"}}]),
                vec!["get_", "get_weather"],
            ),
            (
                json!([{"type":"custom","custom":{"name":"abab"}}]),
                vec!["other", "_unknown"],
            ),
        ] {
            let mut context = round7_native_context("openai:chat");
            context["original_request_body"]["tools"] = tools;
            let wire = round8_name_wire(&parts);
            assert_eq!(
                round7_wire_context(&context, &wire).unwrap(),
                wire,
                "ambiguous/unknown name must not be selected as custom: {parts:?}"
            );
        }
    }

    #[test]
    fn round8_native_chat_name_candidates_are_isolated_between_parallel_choices() {
        let mut context = round7_native_context("openai:chat");
        context["original_request_body"]["tools"] = json!([
            {"type":"custom","custom":{"name":"abab"}},
            {"type":"custom","custom":{"name":"get_get_weather"}}
        ]);
        let mut wire = Vec::new();
        for final_part in [false, true] {
            let mut event = round7_chat_chunk(json!([]), Value::Null);
            event["choices"] = Value::Array([(0, "a", "ab", "ab", "x"),
                (1, "b", "get_", "get_weather", "y")].into_iter().map(|(choice, id, first, last, input)| {
                    let mut call = json!({"index":0,"function":{"name":if final_part { last } else { first }}});
                    if final_part { call["function"]["arguments"] = serde_json::to_string(&json!({"input":input})).unwrap().into(); }
                    else { call["id"] = id.into(); call["type"] = "function".into(); }
                    json!({"index":choice,"delta":{"tool_calls":[call]},"finish_reason":if final_part { json!("tool_calls") } else { Value::Null }})
                }).collect());
            wire.extend(encode_event(&event).unwrap());
        }
        wire.extend_from_slice(b"data: [DONE]\n\n");
        let output = String::from_utf8(round7_wire_context(&context, &wire).unwrap()).unwrap();
        let events: Vec<Value> = output
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|data| serde_json::from_str(data).ok())
            .collect();
        for (choice, id, name, input) in [(0, "a", "abab", "x"), (1, "b", "get_get_weather", "y")] {
            let selected: Vec<_> = events
                .iter()
                .map(|event| {
                    let mut event = event.clone();
                    event["choices"]
                        .as_array_mut()
                        .unwrap()
                        .retain(|value| value["index"] == choice);
                    event
                })
                .collect();
            let (types, actual_id, actual_name, actual_input, function_seen) =
                round7_custom_sdk_projection(&selected);
            assert_eq!(types, ["custom"]);
            assert_eq!(
                (
                    actual_id.as_str(),
                    actual_name.as_str(),
                    actual_input.as_str()
                ),
                (id, name, input)
            );
            assert!(!function_seen);
        }
    }

    #[test]
    fn round8_native_chat_name_candidates_have_a_shared_stream_budget() {
        let mut context = round7_native_context("openai:chat");
        context["original_request_body"]["tools"] = json!([
            {"type":"custom","custom":{"name":"a".repeat(1000)}}
        ]);
        let mut rewriter =
            crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(Some(
                &context,
            ))
            .unwrap();
        let mut failure = None;
        'calls: for index in 0..3 {
            for fragment in 0..900 {
                let mut call = json!({"index":index,"function":{"name":"a"}});
                if fragment == 0 {
                    call["id"] = format!("call_{index}").into();
                    call["type"] = "function".into();
                }
                let bytes = encode_event(&round7_chat_chunk(json!([call]), Value::Null)).unwrap();
                match rewriter.push_chunk(&bytes) {
                    Ok(output) => assert!(
                        output.is_empty(),
                        "unresolved names cannot leak a type before the limit"
                    ),
                    Err(error) => {
                        failure = Some(error);
                        break 'calls;
                    }
                }
            }
        }
        assert!(
            failure.is_some_and(|error| error.0.contains("name candidates exceed")),
            "candidate bytes across calls must be bounded independently of source-record bytes"
        );
        let too_long = "a".repeat(MAX_TOOL_NAME_BYTES + 1);
        assert!(
            round7_wire_context(&context, &round8_name_wire(&[&too_long]))
                .is_err_and(|error| error.0.contains("name exceeds compatibility buffer limit"))
        );
    }

    #[test]
    fn round7_native_chat_split_name_and_parallel_choices_keep_separate_calls() {
        let mut first = round7_chat_chunk(
            json!([{"index":0,"id":"a","type":"function","function":{"arguments":"{\"input\":\""}}]),
            Value::Null,
        );
        first["choices"].as_array_mut().unwrap().push(json!({"index":1,"delta":{"tool_calls":[{"index":0,"id":"b","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":null}));
        let mut second = round7_chat_chunk(
            json!([{"index":0,"function":{"name":"exec","arguments":"x\"}"}}]),
            Value::Null,
        );
        second["choices"].as_array_mut().unwrap().push(json!({"index":1,"delta":{"tool_calls":[{"index":1,"id":"c","type":"function","function":{"name":"ex","arguments":""}}]},"finish_reason":null}));
        let third = json!({"id":"chatcmpl_round7","object":"chat.completion.chunk","model":"m","choices":[{"index":1,"delta":{"tool_calls":[{"index":1,"function":{"name":"ec","arguments":"{\"input\":\"y\"}"}}]},"finish_reason":null}]});
        let mut end = round7_chat_chunk(json!([]), json!("tool_calls"));
        end["choices"]
            .as_array_mut()
            .unwrap()
            .push(json!({"index":1,"delta":{},"finish_reason":"tool_calls"}));
        let output = round7_rewrite("openai:chat", &[first, second, third, end], 1).unwrap();
        for (choice_index, index, id, expected) in [(0, 0, "a", "x"), (1, 1, "c", "y")] {
            let selected: Vec<_> = output
                .iter()
                .flat_map(|event| event["choices"].as_array().into_iter().flatten())
                .filter(|choice| choice["index"] == choice_index)
                .flat_map(|choice| {
                    choice["delta"]["tool_calls"]
                        .as_array()
                        .into_iter()
                        .flatten()
                })
                .filter(|call| call["index"] == index)
                .map(|call| json!({"choices":[{"delta":{"tool_calls":[call]}}]}))
                .collect();
            let (types, actual_id, name, input, function_seen) =
                round7_custom_sdk_projection(&selected);
            assert_eq!(
                (actual_id.as_str(), name.as_str(), input.as_str()),
                (id, "exec", expected)
            );
            assert!(
                !types.is_empty() && types.iter().all(|kind| kind == "custom") && !function_seen
            );
        }
        assert!(
            output.iter().any(
                |event| event["choices"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|choice| choice["index"] == 1
                        && choice["delta"]["tool_calls"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .any(|call| call["id"] == "b"
                                && call["type"] == "function"
                                && call["function"]["arguments"] == "{}"))
            )
        );
    }

    #[test]
    fn round7_native_chat_confirmed_ordinary_and_unresolved_eof_keep_original_bytes() {
        for name in [Some("lookup"), Some("not_declared"), None] {
            let first = round7_chat_chunk(
                json!([{"index":0,"id":"c","type":"function","function":{"arguments":"{\"input\":\"x\"}"}}]),
                Value::Null,
            );
            let mut wire = b": original comment\r\n\r\n".to_vec();
            wire.extend(encode_event(&first).unwrap());
            wire.extend_from_slice(b"data: {\"opaque\":\"keep order\"}\r\n\r\n");
            if let Some(name) = name {
                wire.extend(
                    encode_event(&round7_chat_chunk(
                        json!([{"index":0,"function":{"name":name}}]),
                        Value::Null,
                    ))
                    .unwrap(),
                );
                wire.extend(
                    encode_event(&round7_chat_chunk(json!([]), json!("tool_calls"))).unwrap(),
                );
                wire.extend_from_slice(b"data: [DONE]\n\n");
            }
            assert_eq!(
                round7_wire("openai:chat", &wire).unwrap(),
                wire,
                "ordinary/unknown identity must not be guessed as custom: {name:?}"
            );
        }
    }

    #[test]
    fn round7_native_chat_new_id_at_same_index_finishes_the_previous_call() {
        let output = round7_rewrite("openai:chat", &[
            round7_chat_chunk(json!([{"index":0,"id":"a","type":"function","function":{"name":"exec","arguments":"run(\"a\")"}}]), Value::Null),
            round7_chat_chunk(json!([{"index":0,"id":"b","type":"function"}]), Value::Null),
            round7_chat_chunk(json!([{"index":0,"function":{"name":"exec","arguments":"{\"input\":\"b\"}"}}]), Value::Null),
            round7_chat_chunk(json!([]), json!("tool_calls")),
        ], 7).unwrap();
        let mut current = String::new();
        let mut inputs = BTreeMap::<String, String>::new();
        for call in output
            .iter()
            .flat_map(|event| event["choices"].as_array().unwrap())
            .flat_map(|choice| {
                choice["delta"]["tool_calls"]
                    .as_array()
                    .into_iter()
                    .flatten()
            })
        {
            if let Some(id) = call["id"].as_str() {
                current = id.into();
            }
            if let Some(input) = call["custom"]["input"].as_str() {
                inputs.entry(current.clone()).or_default().push_str(input);
            }
            assert!(call.get("function").is_none());
        }
        assert_eq!(inputs.get("a").map(String::as_str), Some("run(\"a\")"));
        assert_eq!(inputs.get("b").map(String::as_str), Some("b"));
    }

    #[test]
    fn round7_native_chat_same_frame_header_tail_and_finish_preserve_sdk_order() {
        for with_previous in [false, true] {
            let mut events = Vec::new();
            if with_previous {
                events.push(round7_chat_chunk(json!([{"index":0,"id":"a","type":"function","function":{"name":"exec","arguments":"old raw"}}]), Value::Null));
            }
            let mut last = round7_chat_chunk(
                json!([{"index":0,"id":"b","type":"function","function":{"name":"exec","arguments":"run(\"😀\")"}}]),
                json!("tool_calls"),
            );
            last["usage"] = json!({"prompt_tokens":7,"completion_tokens":3,"total_tokens":10});
            events.push(last);
            let output = round7_rewrite("openai:chat", &events, 1).unwrap();
            let mut identities = BTreeMap::<(u64, u64), String>::new();
            let mut inputs = BTreeMap::<String, String>::new();
            let mut finished = false;
            for event in &output {
                for choice in event["choices"].as_array().into_iter().flatten() {
                    for call in choice["delta"]["tool_calls"]
                        .as_array()
                        .into_iter()
                        .flatten()
                    {
                        let slot = (
                            choice["index"].as_u64().unwrap(),
                            call["index"].as_u64().unwrap(),
                        );
                        if let Some(id) = call["id"].as_str() {
                            identities.insert(slot, id.into());
                        }
                        if let Some(input) = call["custom"]["input"]
                            .as_str()
                            .filter(|input| !input.is_empty())
                        {
                            assert!(
                                identities.contains_key(&slot) && !finished,
                                "custom input must follow its header and precede the finish"
                            );
                            inputs
                                .entry(identities[&slot].clone())
                                .or_default()
                                .push_str(input);
                        }
                    }
                    if choice["finish_reason"] == "tool_calls" {
                        assert_eq!(inputs.get("b").map(String::as_str), Some("run(\"😀\")"));
                        finished = true;
                    }
                }
            }
            assert!(finished);
            assert_eq!(
                inputs.get("a").map(String::as_str),
                with_previous.then_some("old raw")
            );
            assert_eq!(
                output
                    .iter()
                    .filter(|event| event.get("usage").is_some())
                    .count(),
                1
            );
            assert_eq!(output.last().unwrap()["usage"]["total_tokens"], 10);
        }
    }

    #[test]
    fn round7_native_chat_declared_prefix_ambiguity_never_changes_an_ordinary_function() {
        let mut context = round7_native_context("openai:chat");
        context["original_request_body"]["tools"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"function","function":{"name":"execute"}}));
        for suffix in ["ute", "execute"] {
            let first = round7_chat_chunk(
                json!([{"index":0,"id":"c","type":"function","function":{"name":"exec","arguments":"{\"input\":\""}}]),
                Value::Null,
            );
            let second = round7_chat_chunk(
                json!([{"index":0,"function":{"name":suffix,"arguments":"x\"}"}}]),
                Value::Null,
            );
            let mut wire = encode_event(&first).unwrap();
            wire.extend(encode_event(&second).unwrap());
            wire.extend(encode_event(&round7_chat_chunk(json!([]), json!("tool_calls"))).unwrap());
            wire.extend_from_slice(b"data: [DONE]\n\n");
            assert_eq!(round7_wire_context(&context, &wire).unwrap(), wire);
            let mut rewriter =
                crate::formats::shared::stream_rewrite::maybe_build_ai_surface_stream_rewriter(
                    Some(&context),
                )
                .unwrap();
            assert!(
                rewriter
                    .push_chunk(&encode_event(&first).unwrap())
                    .unwrap()
                    .is_empty(),
                "arguments cannot disambiguate a declared name prefix"
            );
        }
    }

    #[test]
    fn round7_native_chat_ambiguous_custom_names_resolve_at_real_boundaries() {
        let mut context = round7_native_context("openai:chat");
        context["original_request_body"]["tools"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"custom","custom":{"name":"exec_long"}}));
        for (suffix, boundary, expected) in [
            (None, "finish", "exec"),
            (None, "eof", "exec"),
            (None, "new_id", "exec"),
            (Some("_long"), "finish", "exec_long"),
            (Some("exec_long"), "finish", "exec_long"),
        ] {
            let first = round7_chat_chunk(
                json!([{"index":0,"id":"c","type":"function","function":{"name":"exec","arguments":"{\"input\":\"x\"}"}}]),
                Value::Null,
            );
            let mut wire = encode_event(&first).unwrap();
            if let Some(suffix) = suffix {
                wire.extend(
                    encode_event(&round7_chat_chunk(
                        json!([{"index":0,"function":{"name":suffix}}]),
                        Value::Null,
                    ))
                    .unwrap(),
                );
            }
            if boundary == "new_id" {
                wire.extend(encode_event(&round7_chat_chunk(
                    json!([{"index":0,"id":"ordinary","type":"function","function":{"name":"lookup","arguments":"{}"}}]), Value::Null,
                )).unwrap());
            }
            if boundary != "eof" {
                wire.extend(
                    encode_event(&round7_chat_chunk(json!([]), json!("tool_calls"))).unwrap(),
                );
                wire.extend_from_slice(b"data: [DONE]\n\n");
            }
            let bytes = round7_wire_context(&context, &wire).unwrap_or_else(|error| {
                panic!("suffix={suffix:?}, boundary={boundary}: {error:?}")
            });
            let output = String::from_utf8(bytes).unwrap();
            let events: Vec<Value> = output
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|data| serde_json::from_str(data).ok())
                .collect();
            let mut custom_name = String::new();
            let mut custom_input = String::new();
            for event in events {
                for choice in event["choices"].as_array().into_iter().flatten() {
                    for call in choice["delta"]["tool_calls"]
                        .as_array()
                        .into_iter()
                        .flatten()
                    {
                        if let Some(name) = call["custom"]["name"].as_str() {
                            custom_name.push_str(name);
                        }
                        if let Some(input) = call["custom"]["input"].as_str() {
                            custom_input.push_str(input);
                        }
                        if call["id"] == "c" {
                            assert_eq!(call["type"], "custom");
                        }
                    }
                }
            }
            assert_eq!(custom_name, expected, "boundary={boundary}");
            assert_eq!(custom_input, "x", "boundary={boundary}");
            if boundary == "eof" {
                assert!(
                    !output.contains("[DONE]")
                        && !output.contains(r#""finish_reason":"tool_calls""#)
                );
            }
        }
    }

    #[test]
    fn round7_native_chat_confirmed_custom_identity_cannot_change_kind_or_namespace() {
        let first = round7_chat_chunk(
            json!([{"index":0,"id":"c","type":"function","function":{"name":"exec","arguments":"{\"input\":\"x\"}"}}]),
            Value::Null,
        );
        for changed in [
            json!({"index":0,"function":{"name":"execute"}}),
            json!({"index":0,"function":{"name":"_long"}}),
            json!({"index":0,"function":{"namespace":"other"}}),
            json!({"index":0,"type":"custom"}),
        ] {
            let result = round7_rewrite(
                "openai:chat",
                &[
                    first.clone(),
                    round7_chat_chunk(json!([changed]), Value::Null),
                ],
                7,
            );
            assert!(result.is_err_and(|error| error.0.contains("changed after confirmation")));
        }
    }

    #[test]
    fn round7_native_chat_pending_headers_have_byte_and_identity_limits() {
        let large = round7_chat_chunk(
            json!([{"index":0,"id":"c","type":"function","function":{"arguments":"x".repeat(MAX_PENDING_CHAT_BYTES)}}]),
            Value::Null,
        );
        assert!(round7_rewrite("openai:chat", &[large], 8192).is_err());
        let events: Vec<_> = (0..=MAX_TOOL_CALLS)
            .map(|index| {
                round7_chat_chunk(
                    json!([{"index":index,"id":format!("c{index}"),"type":"function"}]),
                    Value::Null,
                )
            })
            .collect();
        assert!(round7_rewrite("openai:chat", &events, 8192).is_err());
        for identity in [
            json!({"index":0,"id":"i".repeat(MAX_TOOL_ID_BYTES + 1),"type":"function","function":{"name":"lookup"}}),
            json!({"index":0,"id":"ordinary","type":"function","function":{"name":"lookup","namespace":"n".repeat(MAX_TOOL_NAME_BYTES + 1)}}),
        ] {
            let result = round7_rewrite(
                "openai:chat",
                &[round7_chat_chunk(json!([identity]), Value::Null)],
                8192,
            );
            assert!(result.is_err_and(|error| error.0.contains("compatibility buffer limit")));
        }
        let ordinary_header = round7_chat_chunk(
            json!([{"index":0,"id":"ordinary","type":"function","function":{"name":"lookup"}}]),
            Value::Null,
        );
        let oversized_late_namespace = round7_chat_chunk(
            json!([{"index":0,"function":{"namespace":"n".repeat(MAX_TOOL_NAME_BYTES + 1)}}]),
            Value::Null,
        );
        assert!(
            round7_rewrite(
                "openai:chat",
                &[ordinary_header, oversized_late_namespace],
                8192
            )
            .is_err_and(|error| error.0.contains("namespace exceeds"))
        );
        let ordinary = round7_chat_chunk(
            json!([{"index":0,"id":"ordinary","type":"function","function":{"name":"lookup","arguments":serde_json::to_string(&"x".repeat(MAX_PENDING_CHAT_BYTES)).unwrap()}}]),
            json!("tool_calls"),
        );
        assert!(
            round7_rewrite("openai:chat", &[ordinary], 8192).is_ok(),
            "pending bound must not reject a resolved ordinary record"
        );
    }

    #[test]
    fn round7_native_chat_known_custom_eof_flushes_tail_without_inventing_a_terminal() {
        let event = round7_chat_chunk(
            json!([{"index":0,"id":"c","type":"function","function":{"name":"exec","arguments":"raw tail"}}]),
            Value::Null,
        );
        let output =
            String::from_utf8(round7_wire("openai:chat", &encode_event(&event).unwrap()).unwrap())
                .unwrap();
        assert!(output.contains(r#""input":"raw tail""#));
        assert!(!output.contains("[DONE]") && !output.contains(r#""finish_reason":"tool_calls""#));
    }

    #[test]
    fn round7_native_responses_unchanged_records_keep_bytes_and_overflow_never_wraps() {
        let ordinary = concat!(": original comment\r\n\r\nevent: response.output_item.added\r\n",
            r#"data: { "type" : "response.output_item.added", "sequence_number": 7, "item": {"id":"f","type":"function_call","name":"lookup","arguments":"{}"}}"#,
            "\r\n\r\n").as_bytes();
        assert_eq!(round7_wire("openai:responses", ordinary).unwrap(), ordinary);
        let added = json!({"type":"response.output_item.added","sequence_number":0,"item":{"id":"fc","call_id":"c","type":"function_call","name":"exec","arguments":""}});
        for sequence in [u64::MAX, u64::MAX - 1] {
            let done = json!({"type":"response.function_call_arguments.done","sequence_number":sequence,"item_id":"fc","arguments":"raw"});
            let following = json!({"type":"response.output_item.done","sequence_number":u64::MAX,"item":{"id":"fc","call_id":"c","type":"function_call","name":"exec","arguments":"raw"}});
            let result = round7_rewrite("openai:responses", &[added.clone(), done, following], 7);
            assert!(result.is_err_and(|error| error.0.contains("sequence number overflow")));
        }
    }

    #[test]
    fn round7_custom_json_to_responses_sse_keeps_input_and_monotonic_numbers() {
        let context = round7_native_context("openai:responses");
        let response = json!({"id":"r","object":"response","model":"m","status":"completed","output":[{"id":"fc","call_id":"c","type":"function_call","name":"exec","arguments":"run(\"x\")"}],"usage":{"input_tokens":7,"output_tokens":3}});
        let outcome =
            crate::formats::shared::sync_to_stream::maybe_bridge_standard_sync_json_to_stream(
                &response,
                "openai:responses",
                "openai:responses",
                Some(&context),
            )
            .unwrap()
            .unwrap();
        let output = round7_wire("openai:responses", &outcome.sse_body).unwrap();
        let mut sequence = Vec::new();
        let mut input = String::new();
        let mut framer =
            crate::formats::shared::sse_framing::SseEventFramer::new(MAX_ARGUMENT_BYTES);
        framer
            .push_chunk(&output, |event| {
                if let Ok(value) = serde_json::from_str::<Value>(&event.data) {
                    if let Some(number) = value["sequence_number"].as_u64() {
                        sequence.push(number);
                    }
                    if value["type"] == "response.custom_tool_call_input.delta" {
                        input.push_str(value["delta"].as_str().unwrap());
                    }
                }
                Ok(())
            })
            .unwrap();
        assert!(!sequence.is_empty() && sequence.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(input, "run(\"x\")");
    }

    #[test]
    fn round7_native_chat_late_custom_name_never_exposes_a_function_header() {
        let events = [
            round7_chat_chunk(json!([{"index":0,"id":"c","type":"function"}]), Value::Null),
            round7_chat_chunk(
                json!([{"index":0,"function":{"name":"exec","arguments":"{\"input\":\"x\"}"}}]),
                Value::Null,
            ),
            round7_chat_chunk(json!([]), json!("tool_calls")),
        ];
        for chunk_size in [usize::MAX, 7, 1] {
            let output = round7_rewrite("openai:chat", &events, chunk_size).unwrap();
            let (types, id, name, input, function_seen) = round7_custom_sdk_projection(&output);
            assert!(
                !types.is_empty() && types.iter().all(|kind| kind == "custom"),
                "SDK call type must be custom from its first exposed header: {types:?}"
            );
            assert_eq!(
                (id.as_str(), name.as_str(), input.as_str()),
                ("c", "exec", "x")
            );
            assert!(
                !function_seen,
                "wrapped function fields must never reach a custom SDK call"
            );
        }
    }

    #[test]
    fn round7_native_chat_arguments_before_custom_name_keep_the_entire_input() {
        let events = [
            round7_chat_chunk(
                json!([{"index":0,"id":"c","type":"function","function":{"arguments":"{\"input\":\""}}]),
                Value::Null,
            ),
            round7_chat_chunk(
                json!([{"index":0,"function":{"name":"exec","arguments":"x\"}"}}]),
                Value::Null,
            ),
            round7_chat_chunk(json!([]), json!("tool_calls")),
        ];
        let mut sync = json!({"choices":[{"message":{"tool_calls":[{"id":"c","type":"function","function":{"name":"exec","arguments":"{\"input\":\"x\"}"}}]}}]});
        restore_response(&mut sync, &round7_native_context("openai:chat")).unwrap();
        for chunk_size in [usize::MAX, 7, 1] {
            let output = round7_rewrite("openai:chat", &events, chunk_size).unwrap();
            let (types, id, name, input, function_seen) = round7_custom_sdk_projection(&output);
            assert_eq!(
                input,
                sync["choices"][0]["message"]["tool_calls"][0]["custom"]["input"]
                    .as_str()
                    .unwrap(),
                "streamed custom input must match the equivalent JSON reply"
            );
            assert_eq!((id.as_str(), name.as_str()), ("c", "exec"));
            assert!(!types.is_empty() && types.iter().all(|kind| kind == "custom"));
            assert!(!function_seen);
        }
    }

    #[test]
    fn round7_native_responses_inserted_custom_tail_keeps_sequence_numbers_unique() {
        for (fragment, arguments, expected) in [
            ("run(\"x\")", "run(\"x\")", "run(\"x\")"),
            (r#"{"input":"\uD83D"#, r#"{"input":"\uD83D\uDE00"}"#, "😀"),
        ] {
            let custom = json!({"id":"fc_1","type":"function_call","call_id":"c","name":"exec","arguments":arguments});
            let ordinary = json!({"id":"fc_2","type":"function_call","call_id":"ordinary","name":"lookup","arguments":"{}"});
            let events = [
                json!({"type":"response.created","sequence_number":0,"response":{"id":"r","status":"in_progress","output":[]}}),
                json!({"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"id":"fc_1","type":"function_call","call_id":"c","name":"exec","arguments":""}}),
                json!({"type":"response.function_call_arguments.delta","sequence_number":2,"item_id":"fc_1","output_index":0,"delta":fragment}),
                json!({"type":"response.output_item.added","sequence_number":3,"output_index":1,"item":ordinary}),
                json!({"type":"response.function_call_arguments.done","sequence_number":5,"item_id":"fc_1","output_index":0,"arguments":arguments}),
                json!({"type":"response.output_item.done","sequence_number":6,"output_index":0,"item":custom}),
                json!({"type":"response.output_item.done","sequence_number":7,"output_index":1,"item":ordinary}),
                json!({"type":"response.completed","sequence_number":8,"response":{"id":"r","status":"completed","output":[custom,ordinary]}}),
            ];
            for chunk_size in [usize::MAX, 7] {
                let output = round7_rewrite("openai:responses", &events, chunk_size).unwrap();
                let sequence: Vec<_> = output
                    .iter()
                    .filter_map(|event| event["sequence_number"].as_u64())
                    .collect();
                assert!(
                    sequence.windows(2).all(|pair| pair[0] < pair[1]),
                    "inserted custom tail must shift following numbered events: {sequence:?}"
                );
                let text: String = output
                    .iter()
                    .filter(|event| event["type"] == "response.custom_tool_call_input.delta")
                    .filter_map(|event| event["delta"].as_str())
                    .collect();
                assert_eq!(text, expected);
                assert!(
                    output
                        .iter()
                        .any(|event| event["type"] == "response.output_item.done"
                            && event["item"] == ordinary)
                );
            }
        }
    }

    #[test]
    fn allowed_custom_choices_use_each_protocol_container_and_preserve_mode() {
        let chat = json!({"tools":[{"type":"custom","custom":{"name":"exec"}}],"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"custom","custom":{"name":"exec"}}]}}});
        let wrapped = wrap_custom_tools("openai:chat", &chat).unwrap();
        assert_eq!(wrapped["tool_choice"]["allowed_tools"]["mode"], "required");
        assert_eq!(
            wrapped["tool_choice"]["allowed_tools"]["tools"][0],
            json!({"type":"function","function":{"name":"exec"}})
        );
        let responses = json!({"tools":[{"type":"custom","name":"exec"}],"tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"custom","name":"exec"}]}});
        let wrapped = wrap_custom_tools("openai:responses", &responses).unwrap();
        assert_eq!(wrapped["tool_choice"]["mode"], "auto");
        assert_eq!(
            wrapped["tool_choice"]["tools"][0],
            json!({"type":"function","name":"exec"})
        );
        let malformed = json!({"tools":[{"type":"custom","custom":{"name":"exec"}}],"tool_choice":{"type":"allowed_tools","tools":[{"type":"custom","name":"exec"}]}});
        assert!(wrap_custom_tools("openai:chat", &malformed).is_none());
    }

    #[test]
    fn declared_custom_inputs_accept_wrapper_extensions_root_strings_and_raw_text() {
        let ctx = json!({"client_api_format":"openai:responses","original_request_body":{"tools":[{"type":"custom","name":"exec"},{"type":"function","name":"sum","parameters":{"type":"object"}}]}});
        for (arguments, expected) in [
            (r#"{"input":"echo","extra":true}"#, "echo"),
            (r#""echo\nnext""#, "echo\nnext"),
            ("echo raw", "echo raw"),
            (r#"{"other":1}"#, r#"{"other":1}"#),
        ] {
            let mut response = json!({"output":[{"type":"function_call","name":"exec","arguments":arguments},{"type":"function_call","name":"sum","arguments":arguments}]});
            let ordinary = response["output"][1].clone();
            assert!(restore_response(&mut response, &ctx).unwrap());
            assert_eq!(response["output"][0]["input"], expected);
            assert_eq!(response["output"][1], ordinary);
            assert_eq!(
                crate::formats::openai::namespace::wrapped_custom_input(arguments).as_deref(),
                Some(expected)
            );
        }
    }

    #[test]
    fn custom_stream_fallback_matches_complete_input_without_replaying_prefix() {
        let ctx = json!({"client_api_format":"openai:responses","original_request_body":{"tools":[{"type":"custom","name":"exec"}]}});
        for arguments in [
            r#"{"input":"line\n\uD83D\uDE00","extra":1}"#,
            r#""root\n\uD83D\uDE00""#,
            " \n \"root after whitespace\"",
            "raw input",
            "echo \"hello\"\n{ \"ticket\":18446744073709551617 }\n",
            r#"["array text",{"input":"nested"}]"#,
            "  raw {\"input\":\"still raw\"}",
            " \n {\"input\":\"wrapped after whitespace\"}",
            r#"{"other":1}"#,
        ] {
            let mut stream = CustomToolStream::new(&ctx).unwrap();
            let mut output = stream.push_chunk(&encode_event(&json!({"type":"response.output_item.added","item":{"id":"fc","type":"function_call","name":"exec","arguments":""}})).unwrap()).unwrap();
            for character in arguments.chars() {
                output.extend(stream.push_chunk(&encode_event(&json!({"type":"response.function_call_arguments.delta","item_id":"fc","delta":format!("{character}")})).unwrap()).unwrap());
            }
            output.extend(stream.push_chunk(&encode_event(&json!({"type":"response.function_call_arguments.done","item_id":"fc","arguments":arguments})).unwrap()).unwrap());
            let events = String::from_utf8(output)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>();
            let joined = events
                .iter()
                .filter(|event| event["type"] == "response.custom_tool_call_input.delta")
                .filter_map(|event| event["delta"].as_str())
                .collect::<String>();
            assert_eq!(Some(joined), custom_input(arguments));
            assert_eq!(
                events.last().unwrap()["input"].as_str(),
                custom_input(arguments).as_deref()
            );
        }
        let mut stream = CustomToolStream::new(&ctx).unwrap();
        stream.push_chunk(&encode_event(&json!({"type":"response.output_item.added","item":{"id":"fc","type":"function_call","name":"exec","arguments":""}})).unwrap()).unwrap();
        let prefix = r#"{"input":"emitted"#;
        let emitted = stream.push_chunk(&encode_event(&json!({"type":"response.function_call_arguments.delta","item_id":"fc","delta":prefix})).unwrap()).unwrap();
        assert!(String::from_utf8(emitted).unwrap().contains("emitted"));
        assert!(stream.push_chunk(&encode_event(&json!({"type":"response.function_call_arguments.done","item_id":"fc","arguments":prefix})).unwrap()).is_err());
    }

    #[test]
    fn custom_input_json_text_stays_a_string_across_foreign_request_wrapping() {
        let text = "{ \"ticket\" : 18446744073709551617 }";
        let body = json!({"tools":[{"type":"custom","name":"exec"}],"input":[{"type":"custom_tool_call","name":"exec","call_id":"c","input":text}]});
        let prepared =
            prepare_cross_format_custom("openai:responses", "claude:messages", &body, false)
                .unwrap();
        assert_eq!(
            custom_input(prepared["input"][0]["arguments"].as_str().unwrap()).as_deref(),
            Some(text)
        );
        assert!(
            prepare_cross_format_custom("openai:responses", "claude:messages", &body, true)
                .is_err()
        );
        assert_eq!(
            prepare_cross_format_custom("openai:responses", "openai:responses", &body, false)
                .unwrap(),
            body
        );
    }

    #[test]
    fn chat_client_gets_custom_calls_in_json_and_incremental_chunks() {
        let context = json!({"client_api_format":"openai:chat","original_request_body":{"tools":[{"type":"custom","custom":{"name":"exec"}}]}});
        let mut body = json!({"choices":[{"message":{"tool_calls":[{"id":"c","type":"function","function":{"name":"exec","arguments":"{\"input\":\"echo\"}"}}]}}]});
        assert!(restore_response(&mut body, &context).unwrap());
        assert_eq!(
            body["choices"][0]["message"]["tool_calls"][0]["custom"]["input"],
            "echo"
        );
        let mut stream = CustomToolStream::new(&context).unwrap();
        let first = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c","type":"function","function":{"name":"exec","arguments":"{\"input\":\"ec"}}]},"finish_reason":null}]});
        let last = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ho\"}"}}]},"finish_reason":"tool_calls"}]});
        let mut bytes = stream
            .push_chunk(&crate::formats::shared::sse::encode_json_sse(None, &first).unwrap())
            .unwrap();
        bytes.extend(
            stream
                .push_chunk(&crate::formats::shared::sse::encode_json_sse(None, &last).unwrap())
                .unwrap(),
        );
        let output = String::from_utf8(bytes).unwrap();
        assert!(
            output.contains("\"custom\"")
                && output.contains("\"input\":\"ec\"")
                && output.contains("\"input\":\"ho\"")
        );
        assert!(!output.contains("\"arguments\""));
    }

    #[test]
    fn custom_wrapper_updates_declaration_choice_history_and_keeps_business_data() {
        let body = json!({"tools":[{"type":"custom","name":"exec","format":{"type":"grammar","syntax":"regex","definition":".*"}}],"tool_choice":{"type":"custom","name":"exec"},"input":[{"type":"custom_tool_call","call_id":"c","name":"exec","input":"echo 1"},{"type":"custom_tool_call_output","call_id":"c","output":{"type":"custom","input":"business data"}}]});
        let wrapped = wrap_custom_tools("openai:responses", &body).unwrap();
        assert_eq!(wrapped["tools"][0]["type"], "function");
        assert_eq!(wrapped["tool_choice"]["type"], "function");
        assert_eq!(wrapped["input"][0]["arguments"], r#"{"input":"echo 1"}"#);
        assert_eq!(wrapped["input"][1]["output"], body["input"][1]["output"]);
        assert!(custom_tools_refused(
            "Custom tools with a grammar format are not supported"
        ));
        assert!(!custom_tools_refused("invalid input for function exec"));
    }

    #[test]
    fn incremental_custom_input_holds_escapes_and_nested_unrelated_values() {
        let mut stream = CustomInputStream::default();
        assert_eq!(stream.feed(r#"{"input":"a\uD83"#).unwrap(), "a");
        assert_eq!(stream.feed(r#"D\uDE00\n"#).unwrap(), "😀\n");
        assert_eq!(stream.feed(r#"b"}"#).unwrap(), "b");
    }

    #[test]
    fn native_custom_sse_restores_deltas_and_untouched_records() {
        let context = json!({"original_request_body":{"tools":[{"type":"custom","name":"exec"}]}});
        let mut stream = CustomToolStream::new(&context).unwrap();
        let original = b": keep me\r\n\r\n";
        assert_eq!(stream.push_chunk(original).unwrap(), original);
        let added = json!({"type":"response.output_item.added","item":{"id":"fc_1","call_id":"c","type":"function_call","name":"exec","arguments":""}});
        let output = stream.push_chunk(&encode_event(&added).unwrap()).unwrap();
        assert!(
            String::from_utf8(output)
                .unwrap()
                .contains("custom_tool_call")
        );
        let delta = json!({"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"input\":\"hello"});
        let output =
            String::from_utf8(stream.push_chunk(&encode_event(&delta).unwrap()).unwrap()).unwrap();
        assert!(output.contains("custom_tool_call_input.delta") && output.contains("hello"));
    }
}

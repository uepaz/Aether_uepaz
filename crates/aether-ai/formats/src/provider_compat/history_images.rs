//! Fit a refused request by omitting old media, never current inputs or tool data.
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

const OMITTED: &str =
    "[An earlier image was omitted to keep this request within the model's limit.]";
const REPEATED: &str =
    "[This image is omitted here; the same image appears later in this conversation.]";

struct ImagePart {
    path: String,
    history: bool,
    encoded: String,
    gemini_tool_media: Option<GeminiToolMedia>,
}

struct GeminiToolMedia {
    response_path: String,
    message_parts_path: String,
    index: usize,
}

#[derive(Default)]
struct OmissionState {
    // Original positions stay usable when adjacent media are removed in either order.
    removed: BTreeMap<String, BTreeSet<usize>>,
    noted: BTreeSet<String>,
}

fn is_image(protocol: &str, part: &Value) -> bool {
    match protocol {
        "openai:chat" => matches!(
            part.get("type").and_then(Value::as_str),
            Some("image_url" | "input_image")
        ),
        "openai:responses" => part.get("type").and_then(Value::as_str) == Some("input_image"),
        "claude:messages" => part.get("type").and_then(Value::as_str) == Some("image"),
        "gemini:generate_content" => ["inlineData", "inline_data", "fileData", "file_data"]
            .iter()
            .any(|key| {
                part.get(*key)
                    .and_then(|data| data.get("mimeType").or_else(|| data.get("mime_type")))
                    .and_then(Value::as_str)
                    .is_some_and(|mime| mime.starts_with("image/"))
            }),
        _ => false,
    }
}

fn image_parts(protocol: &str, body: &Value) -> Option<Vec<ImagePart>> {
    let (key, content) = match protocol {
        "openai:chat" | "claude:messages" => ("messages", "content"),
        "openai:responses" => ("input", "content"),
        "gemini:generate_content" => ("contents", "parts"),
        _ => return None,
    };
    let messages = body.get(key)?.as_array()?;
    let latest = messages.iter().rposition(|message| {
        let role = message.get("role").and_then(Value::as_str);
        if role != Some("user") && !(protocol == "gemini:generate_content" && role.is_none()) {
            return false;
        }
        match message.get(content) {
            Some(Value::Array(parts)) => parts.iter().any(|part| {
                part.get("type").and_then(Value::as_str) != Some("tool_result")
                    && part
                        .get("functionResponse")
                        .or_else(|| part.get("function_response"))
                        .is_none()
            }),
            Some(Value::String(_)) => true,
            _ => false,
        }
    })?;
    let mut images = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        // Everything from the current user turn onward is protected, including its tool results.
        let history = index < latest;
        if let Some(parts) = message.get(content).and_then(Value::as_array) {
            collect_parts(
                protocol,
                parts,
                &format!("/{key}/{index}/{content}"),
                history,
                0,
                &mut images,
            );
        }
        if protocol == "openai:responses"
            && message.get("type").and_then(Value::as_str) == Some("function_call_output")
        {
            if let Some(parts) = message.get("output").and_then(Value::as_array) {
                collect_parts(
                    protocol,
                    parts,
                    &format!("/{key}/{index}/output"),
                    history,
                    0,
                    &mut images,
                );
            }
        }
    }
    Some(images)
}

fn collect_parts(
    protocol: &str,
    parts: &[Value],
    path: &str,
    history: bool,
    depth: usize,
    images: &mut Vec<ImagePart>,
) {
    if depth > 6 {
        return;
    }
    for (index, part) in parts.iter().enumerate() {
        let part_path = format!("{path}/{index}");
        if is_image(protocol, part) {
            images.push(ImagePart {
                path: part_path,
                history,
                encoded: format!("{part}"),
                gemini_tool_media: None,
            });
        } else if protocol == "claude:messages"
            && part.get("type").and_then(Value::as_str) == Some("tool_result")
        {
            if let Some(content) = part.get("content").and_then(Value::as_array) {
                collect_parts(
                    protocol,
                    content,
                    &format!("{part_path}/content"),
                    history,
                    depth + 1,
                    images,
                );
            }
        } else if protocol == "gemini:generate_content" {
            for key in ["functionResponse", "function_response"] {
                if let Some(content) = part
                    .get(key)
                    .and_then(|response| response.get("parts"))
                    .and_then(Value::as_array)
                {
                    // FunctionResponsePart is a media union, not a recursive Part.
                    // The response's arbitrary business JSON is never an image tree.
                    let response_path = format!("{part_path}/{key}");
                    for (media_index, media) in content.iter().enumerate() {
                        if is_image(protocol, media) {
                            images.push(ImagePart {
                                path: format!("{response_path}/parts/{media_index}"),
                                history,
                                encoded: format!("{media}"),
                                gemini_tool_media: Some(GeminiToolMedia {
                                    response_path: response_path.clone(),
                                    message_parts_path: path.to_owned(),
                                    index: media_index,
                                }),
                            });
                        }
                    }
                }
            }
        }
    }
}

fn gemini_media_data(part: &Value) -> Option<(&Value, Option<&str>)> {
    let object = part.as_object()?;
    let mut data = None;
    let mut metadata = 0;
    let mut processing = false;
    let mut resolution = false;
    for (key, value) in object {
        match key.as_str() {
            "inlineData" | "inline_data" | "fileData" | "file_data" => {
                if data.is_some() {
                    return None;
                }
                let media = value.as_object()?;
                let payload = if matches!(key.as_str(), "fileData" | "file_data") {
                    if media.contains_key("fileUri") && media.contains_key("file_uri") {
                        return None;
                    }
                    media.get("fileUri").or_else(|| media.get("file_uri"))?
                } else {
                    media.get("data")?
                };
                payload.as_str()?;
                if media.contains_key("mimeType") && media.contains_key("mime_type") {
                    return None;
                }
                if let Some(mime) = media.get("mimeType").or_else(|| media.get("mime_type")) {
                    mime.as_str()?;
                }
                data = Some(value);
            }
            "videoMetadata"
            | "video_metadata"
            | "documentMetadata"
            | "document_metadata"
            | "spreadsheetMetadata"
            | "spreadsheet_metadata"
            | "audioMetadata"
            | "audio_metadata" => {
                value.as_object()?;
                metadata += 1;
                if metadata > 1 {
                    return None;
                }
            }
            "mediaProcessing" | "media_processing" => {
                value.as_str()?;
                if processing {
                    return None;
                }
                processing = true;
            }
            "mediaResolution" | "media_resolution" => {
                value.as_object()?;
                if resolution {
                    return None;
                }
                resolution = true;
            }
            _ => return None,
        }
    }
    let data = data?;
    let object = data.as_object()?;
    if object.contains_key("displayName") && object.contains_key("display_name") {
        return None;
    }
    let name = match object
        .get("displayName")
        .or_else(|| object.get("display_name"))
    {
        Some(name) => Some(name.as_str()?),
        None => None,
    };
    Some((data, name))
}

/// Only the protocol's single-key reference object has substitution semantics.
/// Matching mixed objects are ambiguous business data, so the whole repair fails.
fn replace_gemini_refs(
    value: &mut Value,
    name: &str,
    text: &str,
    depth: usize,
    nodes: &mut usize,
) -> Option<bool> {
    if depth > 64 || *nodes == 0 {
        return None;
    }
    *nodes -= 1;
    let mut matched = false;
    match value {
        Value::Object(object) => {
            if object.get("$ref").and_then(Value::as_str) == Some(name) {
                if object.len() != 1 {
                    return None;
                }
                *value = text.into();
                return Some(true);
            }
            for child in object.values_mut() {
                matched |= replace_gemini_refs(child, name, text, depth + 1, nodes)?;
            }
        }
        Value::Array(array) => {
            for child in array {
                matched |= replace_gemini_refs(child, name, text, depth + 1, nodes)?;
            }
        }
        _ => {}
    }
    Some(matched)
}

fn omit_image(
    protocol: &str,
    output: &mut Value,
    image: &ImagePart,
    repeated: bool,
    state: &mut OmissionState,
) -> Option<()> {
    let Some(location) = &image.gemini_tool_media else {
        let target = output.pointer_mut(&image.path)?;
        // An invalid outer data union must not turn an entire tool result into text.
        if protocol == "gemini:generate_content"
            && (target.get("functionResponse").is_some()
                || target.get("function_response").is_some())
        {
            return None;
        }
        *target = replacement(protocol, repeated);
        return Some(());
    };
    let (part_path, _) = location.response_path.rsplit_once('/')?;
    let part = output.pointer(part_path)?.as_object()?;
    if ["functionResponse", "function_response"]
        .iter()
        .filter(|key| part.contains_key(**key))
        .count()
        != 1
        || [
            "text",
            "inlineData",
            "inline_data",
            "fileData",
            "file_data",
            "functionCall",
            "function_call",
            "executableCode",
            "executable_code",
            "codeExecutionResult",
            "code_execution_result",
        ]
        .iter()
        .any(|key| part.contains_key(*key))
    {
        return None;
    }
    let removed = state
        .removed
        .entry(location.response_path.clone())
        .or_default();
    if removed.contains(&location.index) {
        return None;
    }
    let index = location
        .index
        .checked_sub(removed.range(..location.index).count())?;
    let response = output.pointer(&location.response_path)?;
    response.get("response")?.as_object()?;
    let parts = response.get("parts")?.as_array()?;
    let mut names = BTreeMap::<&str, usize>::new();
    for part in parts {
        let (_, name) = gemini_media_data(part)?;
        if let Some(name) = name {
            *names.entry(name).or_default() += 1;
        }
    }
    let (_, name) = gemini_media_data(parts.get(index)?)?;
    if name.is_some_and(|name| name.is_empty() || names.get(name) != Some(&1)) {
        return None;
    }
    let name = name.map(str::to_owned);
    let response = output.pointer_mut(&location.response_path)?;
    let matched = if let Some(name) = name {
        let mut nodes = 16_384;
        replace_gemini_refs(
            response.get_mut("response")?,
            &name,
            if repeated { REPEATED } else { OMITTED },
            0,
            &mut nodes,
        )?
    } else {
        false
    };
    response.get_mut("parts")?.as_array_mut()?.remove(index);
    removed.insert(location.index);
    if !matched && state.noted.insert(location.response_path.clone()) {
        // A legal ordinary Gemini Part keeps the explanation in this tool turn
        // without inventing fields in the caller's business response object.
        output
            .pointer_mut(&location.message_parts_path)?
            .as_array_mut()?
            .push(json!({"text":OMITTED}));
    }
    Some(())
}

fn replacement(protocol: &str, repeated: bool) -> Value {
    let text = if repeated { REPEATED } else { OMITTED };
    match protocol {
        "openai:responses" => json!({"type":"input_text", "text":text}),
        "gemini:generate_content" => json!({"text":text}),
        _ => json!({"type":"text", "text":text}),
    }
}

pub(super) fn fit_count(protocol: &str, body: &Value, max_images: u32) -> Option<Value> {
    if !(1..=4096).contains(&max_images) {
        return None;
    }
    let images = image_parts(protocol, body)?;
    let over = images.len().checked_sub(max_images as usize)?;
    if over == 0 || images.iter().filter(|image| !image.history).count() > max_images as usize {
        return None;
    }
    let mut output = body.clone();
    let mut state = OmissionState::default();
    let mut removed = vec![false; images.len()];
    let mut remaining = over;
    // Prefer redundant earlier copies before discarding distinct history.
    for (index, image) in images.iter().enumerate().filter(|(_, image)| image.history) {
        if remaining == 0 {
            break;
        }
        if images[index + 1..]
            .iter()
            .any(|later| later.encoded == image.encoded)
        {
            omit_image(protocol, &mut output, image, true, &mut state)?;
            removed[index] = true;
            remaining -= 1;
        }
    }
    for (index, image) in images.iter().enumerate().filter(|(_, image)| image.history) {
        if remaining == 0 {
            break;
        }
        if !removed[index] {
            omit_image(protocol, &mut output, image, false, &mut state)?;
            remaining -= 1;
        }
    }
    (remaining == 0).then_some(output)
}

pub(super) fn fit_bytes(protocol: &str, body: &Value, max_bytes: u32) -> Option<Value> {
    if !(1024..=64 * 1024 * 1024).contains(&max_bytes) {
        return None;
    }
    let images = image_parts(protocol, body)?;
    if serde_json::to_vec(body).ok()?.len() <= max_bytes as usize {
        return None;
    }
    let mut output = body.clone();
    let mut state = OmissionState::default();
    for image in images
        .iter()
        .filter(|image| image.history && image.encoded.len() >= 1024)
    {
        omit_image(protocol, &mut output, image, false, &mut state)?;
        if serde_json::to_vec(&output).ok()?.len() <= max_bytes as usize {
            return Some(output);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_prefers_duplicates_and_preserves_current_turn() {
        let image = json!({"type":"image_url","image_url":{"url":"https://example.test/repeated"}});
        let body = json!({"messages":[
            {"role":"user","content":[{"type":"image_url","image_url":{"url":"unique"}}]},
            {"role":"assistant","content":"answer"},
            {"role":"user","content":[image.clone()]},
            {"role":"assistant","content":"answer"},
            {"role":"user","content":[image.clone(),{"type":"text","text":"current"}]}
        ]});
        let output = fit_count("openai:chat", &body, 2).unwrap();
        assert_eq!(output["messages"][0], body["messages"][0]);
        assert_eq!(output["messages"][4], body["messages"][4]);
        assert_eq!(output["messages"][2]["content"][0]["text"], REPEATED);
        assert!(fit_count("openai:chat", &output, 2).is_none());
    }

    #[test]
    fn byte_cap_never_removes_current_media_or_tool_text() {
        let image = json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":"x".repeat(5000)}});
        let body = json!({"messages":[
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"id","content":[{"type":"text","text":"keep tool output"},image.clone()]}]},
            {"role":"user","content":[{"type":"text","text":"current question"},image]}
        ]});
        let output = fit_bytes("claude:messages", &body, 6000).unwrap();
        assert_eq!(output["messages"][1], body["messages"][1]);
        assert_eq!(
            output["messages"][0]["content"][0]["content"][0]["text"],
            "keep tool output"
        );
        assert!(fit_bytes("claude:messages", &body, 1024).is_none());
        assert!(fit_count(
            "claude:messages",
            &json!({"messages":[body["messages"][1].clone(),body["messages"][1].clone()]}),
            1
        )
        .is_some());
    }

    #[test]
    fn current_only_overflow_and_arbitrary_tool_data_are_not_trimmed() {
        let images =
            json!([{"type":"input_image","image_url":"a"},{"type":"input_image","image_url":"b"}]);
        let body = json!({"input":[{"role":"user","content":images}]});
        assert!(fit_count("openai:responses", &body, 1).is_none());
        let body = json!({"contents":[
            {"role":"user","parts":[{"functionResponse":{"name":"f","response":{"payload":{"inlineData":{"mimeType":"image/png","data":"x"}}}}}]},
            {"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"current"}}]}
        ]});
        assert!(fit_count("gemini:generate_content", &body, 1).is_none());
    }

    fn round9_gemini_keys(snake: bool) -> (&'static str, &'static str, &'static str) {
        if snake {
            ("function_response", "inline_data", "display_name")
        } else {
            ("functionResponse", "inlineData", "displayName")
        }
    }

    fn round9_gemini_media(snake: bool, file: bool, mime: &str, name: &str, data: &str) -> Value {
        let mut media = json!({});
        media[if snake { "mime_type" } else { "mimeType" }] = mime.into();
        if !name.is_empty() {
            media[if snake { "display_name" } else { "displayName" }] = name.into();
        }
        let key = if file {
            media[if snake { "file_uri" } else { "fileUri" }] = data.into();
            if snake {
                "file_data"
            } else {
                "fileData"
            }
        } else {
            media["data"] = data.into();
            if snake {
                "inline_data"
            } else {
                "inlineData"
            }
        };
        let mut part = json!({});
        part[key] = media;
        part
    }

    fn round9_gemini_history(snake: bool, large: bool, referenced: bool) -> Value {
        let (function, _, _) = round9_gemini_keys(snake);
        let old_data = if large {
            "a".repeat(4096)
        } else {
            "YQ==".into()
        };
        let old_uri = format!(
            "https://example.test/{}",
            if large {
                "b".repeat(4096)
            } else {
                "old-image".into()
            }
        );
        let mut old = json!({});
        old[function] = json!({
            "name":"capture", "id":"old-call",
            "response":{
                "images":if referenced { json!([{"$ref":"old-a"},{"$ref":"old-b"}]) } else { json!(["first capture","second capture"]) },
                "status":"ok",
                "business":{"inlineData":{"mimeType":"image/png","data":"business-data"},"opaque":"keep"}
            },
            "parts":[
                round9_gemini_media(snake, false, "image/png", "old-a", &old_data),
                round9_gemini_media(snake, true, "image/png", "old-b", &old_uri),
                round9_gemini_media(snake, false, "audio/wav", "old-audio", "AQID")
            ]
        });
        let mut current = json!({});
        current[function] = json!({
            "name":"capture", "id":"current-call",
            "response":{"image":{"$ref":"current-tool"},"status":"keep current tool result"},
            "parts":[round9_gemini_media(snake, false, "image/png", "current-tool", "Yw==")]
        });
        json!({"contents":[
            {"role":"user","parts":[{"text":"earlier request"}]},
            {"role":"model","parts":[{"functionCall":{"id":"old-call","name":"capture","args":{}}}]},
            {"role":"user","parts":[old]},
            {"role":"model","parts":[{"text":"earlier answer"}]},
            {"role":"user","parts":[{"text":"current request"},round9_gemini_media(snake, false, "image/png", "", "Yg==")]},
            {"role":"model","parts":[{"functionCall":{"id":"current-call","name":"capture","args":{}}}]},
            {"role":"user","parts":[current]}
        ]})
    }

    fn round9_assert_gemini_history_omitted(
        original: &Value,
        output: &Value,
        snake: bool,
        referenced: bool,
    ) {
        let (function, _, _) = round9_gemini_keys(snake);
        let before = &original["contents"][2]["parts"][0][function];
        let after = &output["contents"][2]["parts"][0][function];
        assert_eq!(after["name"], before["name"]);
        assert_eq!(after["id"], before["id"]);
        assert_eq!(
            after["parts"],
            json!([before["parts"][2].clone()]),
            "FunctionResponse.parts must retain only the unchanged audio media, never inserted text"
        );
        assert_eq!(after["response"]["status"], before["response"]["status"]);
        assert_eq!(
            after["response"]["business"],
            before["response"]["business"]
        );
        if referenced {
            assert_eq!(
                after["response"]["images"],
                json!([OMITTED, OMITTED]),
                "deleted media must not leave dangling single-key $ref objects"
            );
        } else {
            assert_eq!(
                after["response"], before["response"],
                "unreferenced media omission cannot overwrite business JSON"
            );
            assert!(
                output["contents"][2]["parts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|part| {
                        part.get("text")
                            .and_then(Value::as_str)
                            .is_some_and(|text| text.contains("omitted"))
                    }),
                "unreferenced omitted media requires a legal ordinary Part explaining the omission"
            );
        }
        for index in [0, 1, 3, 4, 5, 6] {
            assert_eq!(
                output["contents"][index], original["contents"][index],
                "current user inputs and their tool results, text and call history must be preserved"
            );
        }
    }

    #[test]
    fn round9_gemini_function_response_count_removes_media_parts_without_text_or_dangling_refs() {
        for snake in [false, true] {
            for referenced in [false, true] {
                let body = round9_gemini_history(snake, false, referenced);
                let output = fit_count("gemini:generate_content", &body, 2)
                    .expect("two adjacent historical tool images can be omitted safely");
                round9_assert_gemini_history_omitted(&body, &output, snake, referenced);
            }
        }
    }

    #[test]
    fn round9_gemini_function_response_byte_limit_uses_legal_container_and_actual_size() {
        for snake in [false, true] {
            for referenced in [false, true] {
                let body = round9_gemini_history(snake, true, referenced);
                assert!(serde_json::to_vec(&body).unwrap().len() > 2048);
                let output = fit_bytes("gemini:generate_content", &body, 2048)
                    .expect("only old inline/file media must be removed to satisfy the cap");
                round9_assert_gemini_history_omitted(&body, &output, snake, referenced);
                assert!(
                    serde_json::to_vec(&output).unwrap().len() <= 2048,
                    "the omission note and updated references must be included in the byte budget"
                );
            }
        }
    }

    #[test]
    fn round9_gemini_media_references_are_scoped_to_their_function_response() {
        for snake in [false, true] {
            let (function, inline, display) = round9_gemini_keys(snake);
            let mut body = round9_gemini_history(snake, false, true);
            body["contents"][6]["parts"][0][function]["parts"][0][inline][display] = "old-a".into();
            body["contents"][6]["parts"][0][function]["response"]["image"]["$ref"] = "old-a".into();
            let output = fit_count("gemini:generate_content", &body, 2)
                .expect("equal labels in a different current tool result are independent");
            round9_assert_gemini_history_omitted(&body, &output, snake, true);
        }
    }

    #[test]
    fn round9_gemini_business_json_with_media_shaped_values_is_not_traversed() {
        for snake in [false, true] {
            let (function, _, _) = round9_gemini_keys(snake);
            let mut body = round9_gemini_history(snake, false, false);
            let business = json!({"parts":[round9_gemini_media(snake, false, "image/png", "fake", &"x".repeat(5000))],
                "functionResponse":{"parts":[{"inlineData":{"mimeType":"image/png","data":"business"}}]}});
            body["contents"][2]["parts"][0][function]["response"] = business;
            body["contents"][2]["parts"][0][function]["parts"] = json!([]);
            assert!(fit_count("gemini:generate_content", &body, 2).is_none());
            assert!(
                fit_bytes("gemini:generate_content", &body, 2048).is_none(),
                "arbitrary response JSON does not become removable media through matching field names"
            );
        }
    }

    #[test]
    fn round9_gemini_current_user_and_current_tool_images_cannot_be_trimmed() {
        for snake in [false, true] {
            let (function, inline, _) = round9_gemini_keys(snake);
            let history = round9_gemini_history(snake, false, true);
            let mut body =
                json!({"contents":history["contents"].as_array().unwrap()[4..].to_vec()});
            body["contents"][0]["parts"][1][inline]["data"] = "x".repeat(4096).into();
            body["contents"][2]["parts"][0][function]["parts"][0][inline]["data"] =
                "y".repeat(4096).into();
            assert!(fit_count("gemini:generate_content", &body, 1).is_none());
            assert!(fit_bytes("gemini:generate_content", &body, 2048).is_none());
        }
    }

    #[test]
    fn round9_gemini_duplicate_media_names_cannot_rebind_a_remaining_reference() {
        for snake in [false, true] {
            let (function, _, display) = round9_gemini_keys(snake);
            let file = if snake { "file_data" } else { "fileData" };
            let mut body = round9_gemini_history(snake, true, true);
            body["contents"][2]["parts"][0][function]["parts"][1][file][display] = "old-a".into();
            body["contents"][2]["parts"][0][function]["response"]["images"][1]["$ref"] =
                "old-a".into();
            assert!(
                fit_count("gemini:generate_content", &body, 3).is_none(),
                "removing one of two same-label media must not silently rebind the reference to the other"
            );
            assert!(fit_bytes("gemini:generate_content", &body, 2048).is_none());
        }
    }

    #[test]
    fn round9_gemini_mixed_reference_objects_block_unsafe_history_omission() {
        for snake in [false, true] {
            let (function, _, _) = round9_gemini_keys(snake);
            let mut body = round9_gemini_history(snake, true, true);
            body["contents"][2]["parts"][0][function]["response"]["images"][0] =
                json!({"$ref":"old-a","caption":"business field must not be overwritten"});
            assert!(fit_count("gemini:generate_content", &body, 2).is_none());
            assert!(
                fit_bytes("gemini:generate_content", &body, 2048).is_none(),
                "only a single-key reference has defined protocol replacement semantics"
            );
        }
    }

    #[test]
    fn round9_gemini_invalid_function_response_parts_refuse_partial_repair() {
        for snake in [false, true] {
            let (function, _, _) = round9_gemini_keys(snake);
            let mut body = round9_gemini_history(snake, true, true);
            body["contents"][2]["parts"][0][function]["parts"]
                .as_array_mut()
                .unwrap()
                .push(json!({"text":"not a FunctionResponsePart media union"}));
            assert!(fit_count("gemini:generate_content", &body, 2).is_none());
            assert!(
                fit_bytes("gemini:generate_content", &body, 2048).is_none(),
                "do not return a partially edited tool result whose media container stays illegal"
            );
        }
    }

    #[test]
    fn round9_gemini_duplicate_first_removal_keeps_adjacent_original_positions() {
        for snake in [false, true] {
            let (function, _, _) = round9_gemini_keys(snake);
            let mut body = round9_gemini_history(snake, false, true);
            body["contents"][6]["parts"][0][function]["parts"][0] =
                body["contents"][2]["parts"][0][function]["parts"][1].clone();
            body["contents"][6]["parts"][0][function]["response"]["image"]["$ref"] = "old-b".into();
            let output = fit_count("gemini:generate_content", &body, 2).unwrap();
            let old = &output["contents"][2]["parts"][0][function];
            assert_eq!(
                old["parts"],
                json!([body["contents"][2]["parts"][0][function]["parts"][2].clone()])
            );
            assert_eq!(old["response"]["images"], json!([OMITTED, REPEATED]));
            assert_eq!(output["contents"][4], body["contents"][4]);
            assert_eq!(output["contents"][6], body["contents"][6]);
        }
    }

    #[test]
    fn round9_gemini_unnamed_media_is_explained_and_named_audio_cannot_be_rebound() {
        for snake in [false, true] {
            let (function, inline, display) = round9_gemini_keys(snake);
            let file = if snake { "file_data" } else { "fileData" };
            let mut body = round9_gemini_history(snake, false, false);
            body["contents"][2]["parts"][0][function]["parts"][0][inline]
                .as_object_mut()
                .unwrap()
                .remove(display);
            body["contents"][2]["parts"][0][function]["parts"][1][file]
                .as_object_mut()
                .unwrap()
                .remove(display);
            let output = fit_count("gemini:generate_content", &body, 2).unwrap();
            round9_assert_gemini_history_omitted(&body, &output, snake, false);

            let mut body = round9_gemini_history(snake, true, true);
            body["contents"][2]["parts"][0][function]["parts"][2][inline][display] = "old-a".into();
            assert!(fit_count("gemini:generate_content", &body, 3).is_none());
            assert!(fit_bytes("gemini:generate_content", &body, 2048).is_none());
        }
    }

    #[test]
    fn round9_gemini_invalid_outer_tool_data_union_is_not_partially_repaired() {
        for snake in [false, true] {
            let mut body = round9_gemini_history(snake, true, true);
            body["contents"][2]["parts"][0]["text"] = "conflicting outer data union".into();
            assert!(fit_count("gemini:generate_content", &body, 2).is_none());
            assert!(fit_bytes("gemini:generate_content", &body, 2048).is_none());
        }
    }

    #[test]
    fn round9_gemini_known_media_metadata_is_preserved_or_removed_with_its_media() {
        for snake in [false, true] {
            let (function, _, _) = round9_gemini_keys(snake);
            let processing = if snake {
                "media_processing"
            } else {
                "mediaProcessing"
            };
            let resolution = if snake {
                "media_resolution"
            } else {
                "mediaResolution"
            };
            let audio = if snake {
                "audio_metadata"
            } else {
                "audioMetadata"
            };
            let video = if snake {
                "video_metadata"
            } else {
                "videoMetadata"
            };
            let mut body = round9_gemini_history(snake, true, true);
            let parts = body["contents"][2]["parts"][0][function]["parts"]
                .as_array_mut()
                .unwrap();
            parts[0][processing] = "MEDIA_PROCESSING_UNSPECIFIED".into();
            parts[0][resolution] = json!({"level":"MEDIA_RESOLUTION_LOW"});
            parts[2][audio] = json!({});
            parts[2][processing] = "MEDIA_PROCESSING_UNSPECIFIED".into();
            parts[2][resolution] = json!({"level":"MEDIA_RESOLUTION_LOW"});
            let output = fit_count("gemini:generate_content", &body, 2).unwrap();
            round9_assert_gemini_history_omitted(&body, &output, snake, true);
            let output = fit_bytes("gemini:generate_content", &body, 2048).unwrap();
            round9_assert_gemini_history_omitted(&body, &output, snake, true);

            let mut invalid = body.clone();
            invalid["contents"][2]["parts"][0][function]["parts"][2][video] = json!({});
            assert!(fit_count("gemini:generate_content", &invalid, 2).is_none());
            let mut invalid = body.clone();
            invalid["contents"][2]["parts"][0][function]["parts"][0][processing] = json!({});
            assert!(fit_count("gemini:generate_content", &invalid, 2).is_none());
            let mut invalid = body.clone();
            invalid["contents"][2]["parts"][0][function]["parts"][0][resolution] = "invalid".into();
            assert!(fit_count("gemini:generate_content", &invalid, 2).is_none());
        }
    }
}

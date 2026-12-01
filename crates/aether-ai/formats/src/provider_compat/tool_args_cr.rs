//! Known GLM-5.3-flash replicas insert lone CR escapes in tool arguments.
//! Removing real lone CR content is intentionally lossy and profile-gated.
use std::collections::BTreeMap;

use serde_json::Value;

use crate::protocol::canonical::{CanonicalContentBlock, CanonicalResponse};
use crate::protocol::stream::{CanonicalStreamEvent, CanonicalStreamFrame};

fn glm_flash(model: &str) -> bool {
    model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase()
        .starts_with("glm-5.3-flash")
}

pub(crate) fn enabled(model: &str, context: &Value, strict: bool) -> bool {
    !strict
        && (glm_flash(model)
            || context
                .get("mapped_model")
                .and_then(Value::as_str)
                .is_some_and(glm_flash))
}

#[derive(Default)]
struct CrDropper {
    pending: String,
    in_string: bool,
    removed: u32,
}

impl CrDropper {
    fn write(&mut self, value: &str, final_piece: bool) -> String {
        let mut input = std::mem::take(&mut self.pending);
        input.push_str(value);
        let bytes = input.as_bytes();
        let mut output = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                self.in_string = !self.in_string;
                output.push(bytes[i]);
                i += 1;
            } else if bytes[i] != b'\\' || !self.in_string {
                output.push(bytes[i]);
                i += 1;
            } else if i + 1 == bytes.len() {
                if final_piece {
                    output.push(b'\\');
                } else {
                    self.pending.push('\\');
                }
                break;
            } else if bytes[i + 1] == b'r' {
                if i + 4 > bytes.len() && !final_piece {
                    self.pending.push_str(&input[i..]);
                    break;
                }
                if bytes.get(i + 2..i + 4) == Some(b"\\n") {
                    output.extend_from_slice(&bytes[i..i + 4]);
                    i += 4;
                } else {
                    self.removed = self.removed.saturating_add(1);
                    i += 2;
                }
            } else {
                // Includes \\r: the escaped backslash and following r stand.
                output.extend_from_slice(&bytes[i..i + 2]);
                i += 2;
            }
        }
        String::from_utf8(output).expect("removing ASCII escapes preserves UTF-8")
    }
}

pub(crate) fn repair_response(response: &mut CanonicalResponse) -> u32 {
    fn blocks(blocks: &mut [CanonicalContentBlock]) -> u32 {
        let mut changed: u32 = 0;
        for block in blocks {
            if let CanonicalContentBlock::ToolUse { input, .. } = block {
                let original = input.to_string();
                let mut dropper = CrDropper::default();
                let adjusted = dropper.write(&original, true);
                // Valid canonical JSON stays valid; this is not a JSON repairer.
                if dropper.removed > 0 {
                    if let Ok(value) = serde_json::from_str(&adjusted) {
                        *input = value;
                        changed = changed.saturating_add(dropper.removed);
                    }
                }
            }
        }
        changed
    }
    let primary = blocks(&mut response.content);
    let outputs = response
        .outputs
        .iter_mut()
        .map(|output| blocks(&mut output.content))
        .fold(0_u32, u32::saturating_add);
    if response.outputs.is_empty() {
        primary
    } else {
        outputs
    }
}

#[derive(Default)]
pub(crate) struct ToolArgsCrStream {
    calls: BTreeMap<usize, (String, String, CrDropper)>,
    reported: u32,
}

impl ToolArgsCrStream {
    pub(crate) fn push(&mut self, mut frame: CanonicalStreamFrame) -> Vec<CanonicalStreamFrame> {
        match &mut frame.event {
            CanonicalStreamEvent::ToolCallArgumentsDelta { index, arguments } => {
                let (_, _, dropper) = self.calls.entry(*index).or_insert_with(|| {
                    (frame.id.clone(), frame.model.clone(), CrDropper::default())
                });
                *arguments = dropper.write(arguments, false);
                if arguments.is_empty() {
                    return Vec::new();
                }
            }
            CanonicalStreamEvent::Finish { .. } | CanonicalStreamEvent::UnknownEvent(_) => {
                let mut out = self.flush();
                out.push(frame);
                return out;
            }
            _ => {}
        }
        vec![frame]
    }

    pub(crate) fn flush(&mut self) -> Vec<CanonicalStreamFrame> {
        self.calls
            .iter_mut()
            .filter_map(|(index, (id, model, dropper))| {
                let arguments = dropper.write("", true);
                (!arguments.is_empty()).then(|| CanonicalStreamFrame {
                    id: id.clone(),
                    model: model.clone(),
                    event: CanonicalStreamEvent::ToolCallArgumentsDelta {
                        index: *index,
                        arguments,
                    },
                })
            })
            .collect()
    }

    pub(crate) fn take_count(&mut self) -> u32 {
        let total = self
            .calls
            .values()
            .map(|(_, _, dropper)| dropper.removed)
            .fold(0_u32, u32::saturating_add);
        let count = total.saturating_sub(self.reported);
        self.reported = total;
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm_cr_dropper_preserves_other_escapes_and_never_fixes_non_json_cr() {
        let original = r#"{"x":"你好\rworld\r\nline\\rliteral\n\t\"ok\""}"#;
        let expected = r#"{"x":"你好world\r\nline\\rliteral\n\t\"ok\""}"#;
        for cut in original
            .char_indices()
            .map(|(index, _)| index)
            .chain([original.len()])
        {
            let mut filter = CrDropper::default();
            let mut output = filter.write(&original[..cut], false);
            output.push_str(&filter.write(&original[cut..], false));
            output.push_str(&filter.write("", true));
            assert_eq!(output, expected, "split {cut}");
            assert_eq!(filter.removed, 1);
            assert!(filter.pending.is_empty());
        }
        for invalid in ["{\\r}", "{\"x\":\"raw\rbyte\"}", "{\"x\":\\r}"] {
            let mut filter = CrDropper::default();
            assert_eq!(filter.write(invalid, true), invalid);
            assert_eq!(filter.removed, 0);
        }
    }
}

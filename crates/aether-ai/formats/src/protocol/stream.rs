use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CanonicalUsage {
    pub input_tokens: u64,
    /// True when `input_tokens` already includes cache read and cache creation
    /// input tokens. Claude-style usage leaves cached input tokens separate.
    #[serde(default, skip_serializing_if = "is_false")]
    pub input_tokens_include_cache: bool,
    pub output_tokens: u64,
    pub total_tokens: u64,
    pub cache_creation_tokens: u64,
    pub cache_creation_ephemeral_5m_tokens: u64,
    pub cache_creation_ephemeral_1h_tokens: u64,
    pub cache_read_tokens: u64,
    pub reasoning_tokens: u64,
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CanonicalContentPart {
    ImageUrl(String),
    File {
        file_data: Option<String>,
        reference: Option<String>,
        mime_type: Option<String>,
        filename: Option<String>,
    },
    Audio {
        data: String,
        format: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CanonicalStreamEvent {
    Start,
    TextDelta(String),
    /// Provider-declared refusal text, distinct from both ordinary text and errors.
    RefusalDelta(String),
    /// Native Gemini state attached to answer text, not a thought summary.
    TextSignature(String),
    ReasoningDelta(String),
    ReasoningSummaryDone,
    ReasoningSignature(String),
    ContentPart(CanonicalContentPart),
    /// Complete native Chat output audio, including metadata received after
    /// finish_reason. The source encoding is never inferred from its bytes.
    AudioOutput {
        audio: Value,
        format: Option<String>,
    },
    ImageGenerationCall {
        index: usize,
        item: Value,
    },
    OpenAiResponsesOutputItem {
        output_index: Option<usize>,
        item: Value,
        raw_event: Value,
    },
    ToolCallStart {
        index: usize,
        call_id: String,
        name: String,
    },
    ToolCallSignature {
        index: usize,
        signature: String,
    },
    ToolCallArgumentsDelta {
        index: usize,
        arguments: String,
    },
    ToolResultDelta {
        index: usize,
        tool_use_id: String,
        name: Option<String>,
        content: String,
    },
    /// A complete tool result with typed media or explicit error semantics.
    /// Binary content remains inside the associated tool result, never text.
    ToolResultSnapshot {
        index: usize,
        block: Box<super::canonical::CanonicalContentBlock>,
    },
    /// Provider-neutral source citations for the answer text streamed so far.
    ///
    /// Emitted once, just before `Finish`, by providers that ground an answer
    /// server-side and report the evidence as metadata instead of a tool call.
    /// Each entry carries `url` plus optional `title`, `cited_text` and
    /// `start_index`/`end_index` character offsets; every target renders them
    /// into its own family's citation shape.
    Citations(Vec<Value>),
    /// A native Claude citation belongs to a source text block. Document
    /// locations and sealed web references are not interchangeable with URL
    /// annotations in another protocol.
    ClaudeCitation {
        block_index: usize,
        citation: Value,
    },
    UnknownEvent(Value),
    Finish {
        finish_reason: Option<String>,
        usage: Option<CanonicalUsage>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanonicalStreamFrame {
    pub id: String,
    pub model: String,
    pub event: CanonicalStreamEvent,
}

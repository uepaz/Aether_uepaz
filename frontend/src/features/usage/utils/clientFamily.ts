const clientNames = new Map<string, string>([
  ['aider', 'Aider'],
  ['anthropic_js_sdk', 'Anthropic JS SDK'],
  ['anthropic_python_sdk', 'Anthropic Python SDK'],
  ['cherrystudio', 'Cherry Studio'],
  ['claude_code', 'Claude Code'],
  ['cline', 'Cline'],
  ['codebuddy', 'CodeBuddy'],
  ['codex', 'Codex'],
  ['codex_vscode', 'Codex VS Code'],
  ['continue', 'Continue'],
  ['cursor', 'Cursor'],
  ['deepseek_harness', 'DeepSeek Harness'],
  ['droid', 'Droid'],
  ['gemini_cli', 'Gemini CLI'],
  ['grok_build', 'Grok Build'],
  ['hermes_agent', 'Hermes Agent'],
  ['kilocode', 'KiloCode'],
  ['kimi_code', 'Kimi Code'],
  ['kimi_code_desktop', 'Kimi Code Desktop'],
  ['langchain', 'LangChain'],
  ['llamaindex', 'LlamaIndex'],
  ['minimax_code', 'MiniMax Code'],
  ['mistral_vibe', 'Mistral Vibe'],
  ['oh_my_pi', 'oh-my-pi'],
  ['openai_js_sdk', 'OpenAI JS SDK'],
  ['openai_python_sdk', 'OpenAI Python SDK'],
  ['opencode', 'OpenCode'],
  ['openui', 'OpenUI'],
  ['qwen_code', 'Qwen Code'],
  ['reasonix_studio', 'Reasonix Studio'],
  ['roo_code', 'Roo Code'],
  ['sdk', 'SDK'],
  ['windsurf', 'Windsurf'],
  ['workbuddy', 'WorkBuddy'],
  ['zed', 'Zed'],
])

export const knownClientFamilies = [...clientNames.keys()]

export function formatClientFamily(value: string | null | undefined): string {
  const normalized = value?.trim().toLowerCase()
  if (!normalized || !/^[a-z0-9][a-z0-9._-]{0,63}$/.test(normalized)) return 'unknown'
  return clientNames.get(normalized) ?? normalized
}

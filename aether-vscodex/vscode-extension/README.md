# Codex Remote Collaboration VS Code Bridge

Companion VS Code extension that connects local and UpToken cloud relay channels to a switchable Codex control host:

- **Synchronous mode (`sync`, default)**: follows the active conversation in the official `openai.chatgpt` Codex panel via its local IPC socket without spawning a separate `codex` process.
- **Asynchronous mode (`async`)**: runs an independent `codex app-server` so the Web UI can list, resume, create, and switch conversations.

## Requirements

- Official `openai.chatgpt` VS Code extension installed and signed in.
- Target Codex conversation open in the official panel (same OS user as the bridge).

## Build and Install

```sh
npm install
npm run check
npm run build
npx --yes @vscode/vsce package
code --install-extension codex-remote-collab-0.4.0.vsix --force
```

Run **Developer: Reload Window** after installing or updating the VSIX.

## Quick Configuration

```json
{
  "codexRemoteCollab.localRelayUrl": "ws://127.0.0.1:8787/v1/connect",
  "codexRemoteCollab.controlMode": "sync",
  "codexRemoteCollab.autoDiscoverThread": true,
  "codexRemoteCollab.autoStart": true
}
```

### Pairing with UpToken Cloud

1. Open **Codex remote control** in UpToken and generate a one-time pairing code.
2. Run **Codex Remote: Pair with Aether** in the VS Code Command Palette and enter the UpToken server URL and code.
3. Device credentials are stored in VS Code `SecretStorage` and can be revoked anytime from UpToken.

## Key Settings

| Setting | Default | Description |
| --- | --- | --- |
| `codexRemoteCollab.controlMode` | `sync` | `sync` follows VS Code; `async` uses an independent app-server. |
| `codexRemoteCollab.localRelayUrl` | `ws://127.0.0.1:8787/v1/connect` | Local bundled loopback relay endpoint. |
| `codexRemoteCollab.aetherUrl` | empty | Paired UpToken server origin. |
| `codexRemoteCollab.cloudRelayUrl` | empty | Cloud WebSocket relay URL populated during pairing. |
| `codexRemoteCollab.threadId` | empty | Pin a specific conversation ID; empty enables auto-discovery. |
| `codexRemoteCollab.autoDiscoverThread` | `true` | Automatically discover and verify the active local VS Code session. |
| `codexRemoteCollab.ipcStrictVersions` | `true` | Reject unsupported IPC stream protocol versions. |
| `codexRemoteCollab.approvalTimeoutMs` | `300000` | Locally deny unanswered approval requests after timeout. |
| `codexRemoteCollab.allowHighRiskApprovals` | `false` | Allow remote high-risk approvals when explicitly enabled. |

## Useful Commands

- **Codex Remote: Start Bridge** / **Stop Bridge**
- **Codex Remote: Pair with Aether**
- **Codex Remote: Configure Aether Cloud Relay**
- **Codex Remote: Set Existing Thread ID**
- **Codex Remote: Set Relay Token**
- **Codex Remote: Show Snapshot**

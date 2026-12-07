# aether-vscodex

用于从本机浏览器或 UpToken 云端远程查看、输入并处理 VS Code Codex 会话的伴随扩展与中继模块。

- **同步模式（默认）**：通过官方 `openai.chatgpt` 扩展的私有 IPC socket 跟随当前 VS Code Codex 会话，不额外启动 `codex` 进程。
- **异步模式**：启动独立 `codex app-server`，支持在网页端列出、恢复、新建和切换会话。

同一扩展可同时连接本机 loopback 控制台（`http://127.0.0.1:8787`，默认免密仅本机访问）与 UpToken 云端控制台（走登录鉴权与一次性配对码）。

## 架构概览

```text
官方 VS Code Codex 会话
        │ 本机私有 IPC
        ▼
                                ┌── 本机 relay ── http://127.0.0.1:8787
VS Code aether-vscodex 扩展 ────┤
                                └── UpToken 网关 ── 云端 relay (sidecar)
```

## 云端部署

使用 Compose 同时启动网关与 `vscodex` sidecar：

```sh
export AETHER_VSCODEX_INTERNAL_TOKEN="$(openssl rand -base64 32)"
export AETHER_VSCODEX_PUBLIC_WS_URL="wss://uptoken.example.com/api/vscodex/ws"
export AETHER_VSCODEX_ALLOWED_ORIGINS="https://uptoken.example.com"

# 源码部署需先构建控制台前端
npm --prefix aether-vscodex/web ci
npm --prefix aether-vscodex/web run build

docker compose \
  -f docker-compose.yml \
  -f docker-compose.local.yml \
  -f aether-vscodex/docker-compose.aether.yml \
  up -d --build
```

登录 UpToken 后打开“远程控制”生成一次性配对码，在 VS Code 命令面板执行 **Codex Remote: Pair with Aether** 填入地址与配对码即可完成绑定。

## 本地快速开始

前提：Node.js 20+、已安装并登录官方 `openai.chatgpt` VS Code 扩展，且与 relay 以同一操作系统用户运行。

1. 构建并安装扩展（或从 GitHub Release 下载 `aether-vscodex-*.vsix`）：

   ```sh
   npm --prefix vscode-extension install
   npm --prefix vscode-extension run build
   code --install-extension vscode-extension/codex-remote-collab-0.4.0.vsix --force
   ```

2. 在 VS Code 设置中配置：

   ```json
   {
     "codexRemoteCollab.localRelayUrl": "ws://127.0.0.1:8787/v1/connect",
     "codexRemoteCollab.controlMode": "sync",
     "codexRemoteCollab.autoDiscoverThread": true,
     "codexRemoteCollab.autoStart": true
   }
   ```

3. 执行 **Developer: Reload Window**，然后浏览器访问 `http://127.0.0.1:8787`。

## 安全与限制

- 本机 relay 默认仅监听 loopback 且免认证，请勿直接暴露至公网；如需认证可配置 `CODEX_REMOTE_AUTH=required` 及对应 token 变量。
- 远程高风险审批默认拒绝，仅在显式开启 `codexRemoteCollab.allowHighRiskApprovals=true` 时允许。
- 同步模式依赖官方扩展私有 IPC 协议，官方扩展大版本升级后可能需要同步适配。

## 测试

```sh
npm test
cd vscode-extension && npm run check && npm run build
```

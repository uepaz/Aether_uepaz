# aether-tunnel

UpToken 配套正向代理节点，部署在海外节点上，通过出站 WebSocket 隧道为 UpToken 网关中转上游 API 流量，**无需对外监听端口**。

## 下载与安装

支持 Linux（`systemd` / Alpine `OpenRC`）、macOS 与 Windows。

<!-- DOWNLOAD_TABLE_START -->
| Platform | Download |
|----------|----------|
| Linux x86_64 (GNU) | [aether-tunnel-linux-amd64.tar.gz](https://github.com/uepaz/Aether_uepaz/releases/download/tunnel-v0.3.17/aether-tunnel-linux-amd64.tar.gz) |
| Linux ARM64 (GNU) | [aether-tunnel-linux-arm64.tar.gz](https://github.com/uepaz/Aether_uepaz/releases/download/tunnel-v0.3.17/aether-tunnel-linux-arm64.tar.gz) |
| Linux x86_64 (musl) | [aether-tunnel-linux-musl-amd64.tar.gz](https://github.com/uepaz/Aether_uepaz/releases/download/tunnel-v0.3.17/aether-tunnel-linux-musl-amd64.tar.gz) |
| Linux ARM64 (musl) | [aether-tunnel-linux-musl-arm64.tar.gz](https://github.com/uepaz/Aether_uepaz/releases/download/tunnel-v0.3.17/aether-tunnel-linux-musl-arm64.tar.gz) |
| macOS x86_64 | [aether-tunnel-macos-amd64.tar.gz](https://github.com/uepaz/Aether_uepaz/releases/download/tunnel-v0.3.17/aether-tunnel-macos-amd64.tar.gz) |
| macOS ARM64 | [aether-tunnel-macos-arm64.tar.gz](https://github.com/uepaz/Aether_uepaz/releases/download/tunnel-v0.3.17/aether-tunnel-macos-arm64.tar.gz) |
| Windows x86_64 | [aether-tunnel-windows-amd64.zip](https://github.com/uepaz/Aether_uepaz/releases/download/tunnel-v0.3.17/aether-tunnel-windows-amd64.zip) |
<!-- DOWNLOAD_TABLE_END -->

### 一键脚本

macOS / Linux：

```bash
curl -fsSL https://raw.githubusercontent.com/uepaz/Aether_uepaz/main/apps/aether-tunnel/install.sh | \
  AETHER_TUNNEL_AETHER_URL="https://uptoken.example.com" \
  AETHER_TUNNEL_MANAGEMENT_TOKEN="ae_xxx" \
  AETHER_TUNNEL_NODE_NAME="jp-proxy-01" \
  AETHER_TUNNEL_SECURITY="off" \
  sh
```

Windows PowerShell：

```powershell
$env:AETHER_TUNNEL_AETHER_URL = "https://uptoken.example.com"
$env:AETHER_TUNNEL_MANAGEMENT_TOKEN = "ae_xxx"
$env:AETHER_TUNNEL_NODE_NAME = "jp-proxy-01"
$env:AETHER_TUNNEL_SECURITY = "off"
irm https://raw.githubusercontent.com/uepaz/Aether_uepaz/main/apps/aether-tunnel/install.ps1 | iex
```

### 手动安装与服务管理

```bash
sudo install -o root -g root -m 0755 ./aether-tunnel /usr/local/bin/aether-tunnel
sudo install -o root -g root -m 0700 -d /etc/aether-tunnel
sudo /usr/local/bin/aether-tunnel setup /etc/aether-tunnel/aether-tunnel.toml

# 日常管理
aether-tunnel status
sudo aether-tunnel logs
sudo aether-tunnel start | stop | restart | upgrade | uninstall
```

## 配置

配置优先级：`CLI 参数` > `环境变量 (AETHER_TUNNEL_*)` > `aether-tunnel.toml`（可用 `AETHER_TUNNEL_CONFIG` 指定路径）。

### 配置文件示例

```toml
# 可选：上游请求出口代理（支持 http:// / socks5:// / socks5h://）
# upstream_proxy_url = "socks5h://microwarp:1080"
# upstream_proxy_remote_dns = true

[[servers]]
aether_url = "https://uptoken.example.com"
management_token = "ae_xxx"
node_name = "jp-proxy-01"
tunnel_security = "off"
```

### 常用参数

| 参数 | 环境变量 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--aether-url` | `AETHER_TUNNEL_AETHER_URL` | 必填 | UpToken 网关地址（公网须使用 HTTPS） |
| `--management-token` | `AETHER_TUNNEL_MANAGEMENT_TOKEN` | 必填 | 管理 Token（`ae_xxx`） |
| `--node-name` | `AETHER_TUNNEL_NODE_NAME` | 必填 | 节点名称 |
| `--tunnel-security` | `AETHER_TUNNEL_SECURITY` | `off` | 通道安全模式：`off` / `non_tls_required` |
| `--tunnel-encryption-key` | `AETHER_TUNNEL_ENCRYPTION_KEY` | 空 | `non_tls_required` 模式的 32 字节 Base64 PSK |
| `--tunnel-profile` | `AETHER_TUNNEL_PROFILE` | `standard` | 连接池档位：`lite` / `standard` / `throughput` |
| `--allowed-ports` | `AETHER_TUNNEL_ALLOWED_PORTS` | `80,443,8080,8443` | 允许代理的目标端口 |
| `--upstream-proxy-url` | `AETHER_TUNNEL_UPSTREAM_PROXY_URL` | 空 | 仅 provider 上游请求使用的出口代理 |
| `--aether-outbound-proxy-url` | `AETHER_TUNNEL_AETHER_OUTBOUND_PROXY_URL` | 空 | 回连 UpToken 网关使用的出口代理 |
| `--log-level` | `AETHER_TUNNEL_LOG_LEVEL` | `info` | 日志级别 |
| `--log-destination` | `AETHER_TUNNEL_LOG_DESTINATION` | `both` | `stdout` / `file` / `both` |

## 发布

推送 `tunnel-v*` 标签后，GitHub Actions 会自动构建各平台二进制并更新本页下载表格。

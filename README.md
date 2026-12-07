<p align="center">
  <img src="frontend/public/uptoken_adaptive.svg" width="120" height="120" alt="UpToken Logo">
</p>

<h1 align="center">UpToken</h1>

<p align="center">
  <strong>自托管 AI API 网关</strong><br>
  统一接入 Claude / OpenAI / Gemini 及其 CLI 客户端，提供多租户管理、智能调度、配额计费与健康监控
</p>

<p align="center">
  <a href="#简介">简介</a> •
  <a href="#部署">部署</a> •
  <a href="#本地开发">本地开发</a> •
  <a href="#常用环境变量">常用环境变量</a>
</p>

---

## 简介

UpToken 是一个自托管的 AI API 网关，支持多租户账户与钱包计费、API Key 分发、模型路由与负载均衡、格式转换、请求追踪以及渠道健康监控，兼容主流 AI 客户端与 CLI 工具。

## 部署

### Docker Compose（推荐）

默认使用预构建镜像 `ghcr.io/uepaz/uptoken:latest`（支持 Linux `amd64` / `arm64`）：

```bash
# 1. 克隆仓库
git clone https://github.com/uepaz/Aether_uepaz.git
cd Aether_uepaz

# 2. 初始化环境变量
cp .env.example .env
chmod 600 .env
./generate_keys.sh
# 编辑 .env 设置 ADMIN_PASSWORD 等配置

# 3. 启动 / 更新（PostgreSQL + Redis）
docker compose pull && docker compose up -d
```

如需使用每日构建镜像，可在 `.env` 中设置：

```bash
APP_IMAGE=ghcr.io/uepaz/uptoken:nightly
```

然后执行 `docker compose pull && docker compose up -d`（或 `./update.sh`）更新。

## 本地开发

依赖 Docker、Rust toolchain、Node.js 与 `make`。首次启动前需在 `.env` 中设置 `ADMIN_PASSWORD`。

```bash
make dev
```

常用命令：

- `make dev`：同时启动后端网关与前端 Vite 开发服务（自动拉起本地 Postgres / Redis）
- `make dev-backend` / `make dev-frontend`：单独启动后端或前端
- `make db-status` / `make db-prepare`：查看或预执行数据库迁移与初始化

## 配套模块

- **代理隧道节点（可选）**：部署在海外节点，通过 WebSocket 隧道为网关中转上游 API 流量，见 [apps/aether-tunnel/README.md](apps/aether-tunnel/README.md)。
- **VS Code Codex 远程协同（可选）**：通过浏览器本地或云端查看并操作 VS Code Codex 会话，见 [aether-vscodex/README.md](aether-vscodex/README.md)。

## 常用环境变量

完整配置项请参考 [.env.example](.env.example)，核心变量如下：

| 变量 | 说明 |
| --- | --- |
| `APP_PORT` | 网关监听端口，绑定 `0.0.0.0:${APP_PORT}` |
| `APP_IMAGE` | Docker 部署镜像，默认 `ghcr.io/uepaz/uptoken:latest` |
| `DATABASE_URL` | PostgreSQL 连接串 |
| `REDIS_URL` | Redis 连接串（Compose / 多节点部署需要） |
| `AETHER_RUNTIME_BACKEND` | 运行时后端：`redis` 或 `memory` |
| `DB_PASSWORD` / `REDIS_PASSWORD` | Compose 数据库与 Redis 密码（首次部署应使用独立随机值） |
| `JWT_SECRET_KEY` / `ENCRYPTION_KEY` | 认证签名与敏感数据加密密钥（可通过 `./generate_keys.sh` 生成） |
| `AETHER_BACKUP_ENCRYPTION_KEY` | S3 备份独立加密密钥（未设置时回退到 `ENCRYPTION_KEY`） |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` / `ADMIN_EMAIL` | 首次启动自动创建的管理员账户 |
| `API_KEY_PREFIX` | 生成 API Key 的前缀，默认 `sk` |
| `CORS_ORIGINS` / `CORS_ALLOW_CREDENTIALS` | 跨域来源与 Cookie 策略 |
| `RUST_LOG` | 日志过滤级别，例如 `aether_gateway=info` |

## 许可证

请参阅 [LICENSE](LICENSE)。

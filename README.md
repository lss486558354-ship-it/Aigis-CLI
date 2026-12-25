# Aigis CLI Agent

A standalone coding-agent CLI and full-screen TUI extracted from Aigis.

默认只读，写入逐轮经过门禁授权；支持文件变更快照、diff、回退、会话账本与交接包导出。

## 特性

- **Read-only by default**：只读轮只允许 `Read` / `Glob` / `Grep`；`Write` / `Edit` / `Bash` 由门禁拒绝。
- **Request-write + 显式确认**：只读轮中模型可输出 `aigis-action` 请求写入；CLI 提示后仅授权下一轮可写（`/yes`），`/no` 保持只读；下一轮结束自动收回。
- **工具集**：`Read`、`Glob`、`Grep`、`Write`、`Edit`、`Bash`（Bash 受命令策略、超时/取消、环境变量清洗与 GitShadow 快照约束）。
- **变更与回退**：写入前快照、change 记录、`/changes`、`/diff`、`/rollback`，Bash 多文件变更按组原子回退。
- **Canonical ledger**：同一会话事件、轮次、用量和变更写入 `<project>/.aigis/conversations.db`，并保留 `trajectory.jsonl`。
- **交接**：`aigis handoff export` / `handoff check` 导出与核对交接文件。
- **全屏 TUI**：类似 Claude Code / Codex 的交互界面，命令补全下拉框、`/resume` 等选择器、流式回答、工具卡片、审批条与状态栏；重定向/管道自动回退 plain 模式。
- **自包含门禁运行时**：内置 MIT 许可的 LongRun 状态机/单轮写租约核心（`aigis_cli/_longrun/`），无需额外安装 LongRun 框架。
- **语音播报（默认关闭）**：复用 LongRun TTS 模式（预生成固定片段 + 变量缓存、本地 TTS 优先 / edge-tts 降级、独立进程播放），只在每轮开始/结束播报；在 Aigis GUI 中优先使用 GUI 自己的播报，CLI TTS 不重复发声。
- **兼容 Anthropic Messages API**：默认读取 `ANTHROPIC_BASE_URL` / `ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL`，也支持 `--base-url`、`--model` 等参数。

## 安装

需要 Python 3.10+。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

开发/测试额外依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
```

语音播报（可选，默认关闭；缺少依赖不会影响门禁和任务，但预生成片段以外的合成需要）：

```powershell
.\.venv\Scripts\python.exe -m pip install edge-tts pygame
# 或者：.\.venv\Scripts\python.exe -m pip install -e ".[tts]"
```

TTS 配置保存在 `<项目>/.aigis/tts.json`（默认 `enabled: false`），项目名缓存与试听音频在 `<项目>/.aigis/tts_cache/`。预生成固定片段可离线播放；项目名等变量优先调用本地 `tts_local.py`（若提供），否则调用 edge-tts（需要可访问外网）。如果需要在 Aigis GUI 的终端里强制使用 CLI 播报，可设置 `AIGIS_TTS_FORCE_CLI=1`。

也可以直接安装为可编辑包并使用 `aigis` 命令：

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

## 配置

设置兼容 Anthropic Messages API 的环境变量：

```powershell
$env:ANTHROPIC_BASE_URL = "https://api.example.com"
$env:ANTHROPIC_AUTH_TOKEN = "your-token"
$env:ANTHROPIC_MODEL = "your-model"
```

或通过命令行参数：

```powershell
aigis --base-url https://api.example.com --model your-model --project-root .
```

密钥只从环境变量或请求参数读取，不会写入仓库或日志。

## 使用

```powershell
# 交互式全屏 TUI（交互终端自动启用）
.\bin\aigis.cmd --project-root .

# 强制 plain 模式
.\bin\aigis.cmd --project-root . --ui plain

# 单次运行（只读）
.\bin\aigis.cmd --project-root . -p "概括这个项目的结构"

# 单次运行并授权本轮写入
.\bin\aigis.cmd --project-root . -p "更新 README" --allow-writes
```

不使用启动脚本时：

```powershell
.\.venv\Scripts\python.exe -m aigis_cli --project-root .
```

### 交互命令

| 命令 | 说明 |
|---|---|
| `/help` | 命令列表 |
| `/status` | 项目、模型、轮次、读写状态、语音与待确认请求 |
| `/compact [比例]` | 查看上下文或设置自动压缩比例（如 `80%`） |
| `/tts-on` / `/tts-off` | 开关语音播报（默认关闭） |
| `/tts-test` / `/tts-status` | 试听 / 查看音色、语速、音调与播报通道 |
| `/tts-voice <名字>` | 切换音色（`xiaoxiao` / `yunxi` / `yunyang` / `yunjian` / `xiaoyi`） |
| `/tts-rate <±N%>` | 设置语速，例如 `-10%` |
| `/tts-pitch <±NHz>` | 设置音调，例如 `+20Hz` |
| `/yes` / `/no` | 批准写入请求（仅授权下一轮）/ 保持只读 |
| `/changes` | 查看变更编号 |
| `/diff [编号]` | 查看差异 |
| `/rollback [编号]` | 回退变更（Bash 原子组可整组回退） |
| `/sessions` / `/resume [编号]` | 查看 / 恢复会话 |
| `/trace [编号]` | 查看会话轨迹 |
| `/handoff` / `/handoff check` | 导出 / 核对交接 |
| `/quit` / `/exit` | 退出 |

TUI 中输入 `/` 显示命令下拉菜单；`/resume`、`/diff`、`/rollback`、`/trace` 无编号时打开选择器。

### 子命令

```powershell
aigis sessions list
aigis sessions show 1
aigis trace show 1
aigis changes [--all]
aigis diff [编号]
aigis rollback [编号]
aigis handoff export
aigis handoff check
```

支持 `--json` 输出和 `--no-color`。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_native_agent.py -q
```

## 第三方代码

`aigis_cli/_longrun/` 包含从 Agent-LongRun-Framework 抽取的 MIT 许可运行时核心；`aigis_cli/native_agent/tts.py` 与 `audio/` 复用其 MIT 许可的 TTS 模式与预生成片段。详见 `THIRD_PARTY_NOTICES.md`、`aigis_cli/_longrun/LICENSE` 与 `aigis_cli/native_agent/audio/LICENSE`。

## 安全边界

- 门禁与命令策略是应用层控制，不是操作系统沙箱；它们约束 Agent 的工具调用，不限制外部进程。
- Bash 仅适用于项目内非交互命令；命令仍受内置策略、GitShadow 快照与门禁约束。
- 不在项目内保存模型 API Key；不要把密钥写入提交或聊天。
- 写入授权绑定当前轮次，轮次结束自动收回；回退前会在项目内创建 revert 记录与快照。
- 本项目只包含 Aigis CLI Agent；不包含 Aigis Electron GUI、发布页或 daemon HTTP 服务。

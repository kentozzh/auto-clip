# Auto Clip

[English](README.md) · [快速开始](#快速开始) · [四集试剪](#四集试剪) · [接口与队列](#接口与队列) · [常见问题](#常见问题)

Auto Clip 是面向英文短剧的本地剪辑工作台。一次导入连续分集，系统会按不同的集数组合生成 MP4 短片。你可以在浏览器里逐条查看剪辑结果、下载成片，并追踪每个任务的处理时间和模型用量。

## 产品功能

- **按集序批量剪辑。** 每组连续两集、三集和四集各生成一个任务。每条成片按原剧顺序使用至少两集，优先选择 120–180 秒的版本。合格候选都短于两分钟时，选取其中最长的一条。
- **结合对白和画面选段。** 默认由本地 faster-whisper 转写英文对白，百炼 `qwen3.8-omni-flash` 理解分集并规划跨集剪辑。同一批次中，重叠组合可复用已完成的分集分析。
- **从原片渲染。** FFmpeg 从原片裁切并编码为 H.264/AAC MP4。系统解码成片核验音画，实际时长不超过 180 秒。通过检查的组合可立即下载。
- **保留处理记录。** 批次页汇总各组合进度，任务详情提供状态、失败原因和可用下载。历史页可查看处理耗时、模型用量和可估算的费用。

## 适用人群

剪辑人员可以用同一组素材对比不同的开场、对白衔接和悬念结尾。运营人员可以用一张 Excel 表导入多部剧。开发者可以通过本地 HTTP 接口提交任务、查询进度并下载结果。

**提交前请确认素材权限。** 默认流程会把带音轨的压缩视频代理和剪辑规划所需的上下文发送给云端模型，真实请求可能产生费用。请保留原片备份。

## 快速开始

### 1. 安装依赖并准备英文识别模型

准备 Python 3.11、uv、FFmpeg 和 ffprobe。FFmpeg 需要支持 libx264 和 AAC 编码。在仓库根目录打开 PowerShell，运行以下命令。已有的本地配置会保留。

```powershell
Get-Command uv, ffmpeg, ffprobe
uv sync --locked
if (-not (Test-Path config/local.yaml)) {
    Copy-Item config/example.yaml config/local.yaml
}
uv run python scripts/download_asr_model.py
```

下载脚本按[模型清单](config/models.lock.json)指定的版本获取 `base.en`。看到 `Local ASR model ready` 后，确认输出路径与配置中的 `profiles.asr_default.options.model_path` 一致。之后启动工作台可跳过下载步骤。

### 2. 配置百炼并运行预检

在 `config/local.yaml` 中，将 `providers.bailian_main.base_url` 的 `YOUR_WORKSPACE_ID` 和地域替换为控制台提供的业务空间地址。保留末尾的 `/compatible-mode/v1`，客户端会追加 `/chat/completions`。确认账号可以使用所选模型。

程序从进程环境读取 `DASHSCOPE_API_KEY`，不会自动读取 `.env`。如果当前终端尚未设置密钥，以下命令会提示输入。

```powershell
if (-not $env:DASHSCOPE_API_KEY) {
    $env:DASHSCOPE_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'DASHSCOPE_API_KEY' -AsSecureString)).Password
}
uv run auto-clip check-config --config config/local.yaml
```

成功时会看到 `Configuration valid`、三个角色的模型映射和配置摘要。预检只检查配置和环境变量，不联网，也不验证权重、显卡、密钥有效性或模型权限。

### 3. 启动工作台

在同一终端运行以下命令。

```powershell
uv run auto-clip web --port 8000
```

打开[本地工作台](http://127.0.0.1:8000/)，确认能看到「原片与集序」和「提交设置」。`web` 同时启动网页与队列处理程序。保持终端运行，按 `Ctrl+C` 停止服务。希望先跑一个任务时，只选择连续两集。

## 四集试剪

假设有同一部剧的四个文件，从 `Harbor E01.mp4` 到 `Harbor E04.mp4`。

1. 选择「本地文件」，一次选中四集。核对排序，将「第一集的集号」设为 `1`。
2. 保留「原方案」，确认预览显示 **6 个组合**，点击「提交整剧剪辑」。
3. 在[整剧记录](http://127.0.0.1:8000/batches)打开批次。每个组合独立处理，六个任务最终可能交付少于六条视频。

| 组合长度 | 提交范围 | 任务数 |
| --- | --- | ---: |
| 两集 | 1–2、2–3、3–4 | 3 |
| 三集 | 1–3、2–4 | 2 |
| 四集 | 1–4 | 1 |

打开一条成功任务，下载 MP4 和 `manifest.json`，核对实际入剪集数和时长，再播放检查对白衔接与结尾。若第 1–4 集的任务只用到前两集，默认成片路径为 `成片/Harbor/Harbor第1-2集（提交第1-4集）.mp4`。

### 对比两种方案

| 剪辑方案 | 适用场景 | 如何看结果 |
| --- | --- | --- |
| 原方案 `original` | 首次试剪，按分集线索规划 | 查看选段、实际时长和技检结果。 |
| 新方案 `enhanced`（实验） | 对比剧情衔接、对白、动作和剪口时机 | 查看任务详情中的实际交付版本与原因。增强版还会复核成片中的关键画面和声音。 |

选择同一批素材并切换方案即可对比，无需强制重提。增强方案每个组合最多追加一次文本决策请求。满足条件时优先渲染增强版，复核未通过且预算允许时回退到基础版。短片和接近截止时间的任务优先保留基础成片。

同一批次的所有组合共用一个方案。相同素材、配置和方案可能复用已有批次。勾选「相同素材和配置已有整剧任务时，仍重新提交」会创建新批次，可能再次计费。

## 交付内容

| 位置 | 用途 |
| --- | --- |
| [工作台与处理程序](src/auto_clip/) | 网页、HTTP 接口、任务队列、模型适配器、剪辑与媒体处理。 |
| [配置样例](config/example.yaml) · [下载脚本](scripts/download_asr_model.py) | 创建本地配置并准备英文识别模型。 |
| [自动化测试](tests/) | 检查配置、剪辑、导入和任务处理行为。 |
| `data/jobs.sqlite3` | 运行后生成的批次、任务、配置快照和清单数据库。可在[剪辑记录](http://127.0.0.1:8000/history)查阅。 |
| `成片/` | 默认按剧名保存通过检查的 MP4。同剧独立重提时会生成带批次编号的目录。 |

仓库不含剧集、模型权重、内部发布接口或真实模型调用记录。任务结束后系统会回收不再使用的上传副本。移动成片后，历史记录仍在，但原下载链接可能失效。

### 接口与队列

工作台运行时，可在另一个 PowerShell 窗口查询可用方案和已有批次。从批次结果页地址 `/batches/{batch_id}/view` 取出中间的编号。

```powershell
$base = 'http://127.0.0.1:8000'
$strategies = Invoke-RestMethod "$base/api/editing-strategies"
$strategies.options | Select-Object value, pipeline, available
$batchId = Read-Host 'batch_id'
Invoke-RestMethod "$base/batches/$batchId"
```

| 接口 | 用法 |
| --- | --- |
| `POST /jobs` | 2–6 集作为一个组合提交，整包最多 2 GB。返回 `job_id`。 |
| `POST /batches` | 按整剧拆分连续组合。与单组合接口一样使用 multipart 表单，提供 JSON 字符串 `metadata` 和重复的 `files` 字段。 |
| `POST /batches/urls` | 发送 JSON 对象，`urls` 按集序排列，`first_index` 默认为 1。下载完成后返回 `batch_id`、`status` 和 `total`。 |
| `POST /batches/xlsx` | 表单字段 `file` 为工作簿，`preview=true` 只校验分组。正式提交返回 207 时，逐剧检查 `series`，只重试失败的剧。 |
| `GET /jobs/{job_id}` | 查看 `status`、`current_stage`、`reason` 和 `artifacts`。成功后从 `/jobs/{job_id}/artifacts/clip.mp4` 或同目录下的 `manifest.json` 下载。 |

默认可省略策略字段。使用增强方案时同时传入 `editing_strategy=enhanced` 和 `strategy_version=enhanced-1`。收到 HTTP 409 时重新查询可用版本。

用上面的 `$batchId` 暂停或恢复未完成的组合。按需单独执行其中一条命令。

```powershell
uv run auto-clip pause-batch --batch-id $batchId --data-dir data
uv run auto-clip resume-batch --batch-id $batchId --data-dir data
```

若需分开运行服务和队列，分别在两个终端执行 `uv run auto-clip serve --data-dir data` 和 `uv run auto-clip worker --data-dir data`。两边使用相同的数据目录并提供所需环境变量。此时无需再启动 `web`。

## 使用要求与限制

### 导入素材

每部剧支持 2–200 集，每集一个 MP4 或 MOV，最多 500 MB，整剧最多 50 GB。集号从非负整数开始，必须连续且不重复。

| 方式 | 准备与核对 |
| --- | --- |
| 本地文件 | 按文件名中的数字排序，可用上下按钮调整。 |
| 下载地址 | 粘贴公网 HTTP/HTTPS 视频直链，或导入 UTF-8 TXT，每行一集。需要登录、Cookie 或自定义请求头的地址无法直接下载。 |
| Excel 导入 | 下载[工作簿模板](http://127.0.0.1:8000/batches/xlsx/template)。首张表的第一行依次为 `短剧名`、`短剧集号`、`video_url`。每行一集，重复填写剧名，直链使用纯文本。 |

Excel 文件限 5 MiB，表头下最多 10,000 行。可以混排多部剧，预览时按剧名分组、按集号排序。核对后点击「下载并提交整剧剪辑」，等待页面返回结果。

### 配置与性能

修改 `config/local.yaml` 后重新预检。新提交读取更新后的配置，已有任务保留提交时的快照。

| 配置项 | 样例值 | 调整说明 |
| --- | --- | --- |
| `execution.max_source_duration_s` | `300` | 改为 `600` 可接收最长 10 分钟的分集，成片仍限 180 秒。 |
| `execution.job_timeout_s` | `1800` | 每个组合的处理期限，单位为秒。整剧组合从首次领取时起计。 |
| `execution.max_active_jobs` / `execution.max_encode_jobs` | `2` / `1` | 两个组合可并行处理，同时只编码一条成片。 |
| `roles.asr` | `asr_default` | 默认 CPU。切换到 `asr_gpu` 需要兼容的 NVIDIA CUDA/cuDNN 环境，失败时不会自动退回 CPU。 |
| `output.video_encoder` | `libx264` | 支持 NVENC 时可独立切换到 `h264_nvenc`。硬件编码命令失败时会用 `libx264` 重试一次。 |

### 常见问题

| 现象 | 先检查什么 |
| --- | --- |
| `configuration_invalid` | 检查报错字段、角色引用和当前终端的密钥环境变量。 |
| 预检成功但云端调用失败 | 核对业务空间地址、地域和模型权限。查看失败阶段、错误信息与请求编号。 |
| 一直处于 `queued` 或 `paused` | 确认工作进程正在读取相同数据目录。暂停的批次需手动恢复。 |
| `rejected_input` | 核对失败集号、时长、文件格式和音视频轨。可用 `ffprobe -hide_banner "Harbor E01.mp4"` 初查。 |
| `no_suitable_clip` | 该组合缺少足够的剧情证据或没有合格剪法。先查看相邻组合。 |
| `processing_failed` | 按失败阶段检查模型、FFmpeg、技检记录和处理期限。 |
| 历史记录存在但视频无法下载 | 运行 `uv run auto-clip export-finished --data-dir data` 核对目录和现存成片数。该命令不会重新渲染。 |

### 开发测试

```powershell
uv run pytest -q tests/unit
node --test tests/js/test_job_page.cjs tests/js/test_url_import.cjs
```

页面测试需要 Node.js。部分媒体集成测试依赖 Windows 语音合成和模型清单中的 Silero VAD 权重。真实模型测试需要显式开启。

## 许可与支持

Auto Clip 采用 [Apache License 2.0](LICENSE) 开源。

请仅处理有权使用并可发送给所选服务商的素材。第三方模型的许可信息见[模型清单](config/models.lock.json)。建议仅在本机访问工作台，远程部署需另行配置身份验证与访问控制。

可在 [GitHub Issues](https://github.com/kentozzh/auto-clip/issues) 提交复现步骤、运行环境和失败阶段。请先移除密钥、签名链接、私密素材和本机路径。

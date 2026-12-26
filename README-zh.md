# Auto Clip

[English](README.md)

Auto Clip 是面向英文短剧的自动剪辑工作台。一次导入按集序排列的原片，即可为不同的连续分集组合生成 MP4 短片，并在本地网页中查看每条成片和处理记录。

## 产品功能

- 支持上传 MP4、MOV 文件，粘贴视频直链，或用表格批量导入链接。
- 对连续两集、三集和四集分别规划。每条成片至少使用两集，音画实际时长不超过 180 秒。
- 使用本地 faster-whisper 识别英文对白。默认配置会将压缩后的视频代理和规划所需的上下文发送给云端模型。
- 通过 FFmpeg 从原片渲染，检查音画并在本地 SQLite 数据库记录结果。

## 快速开始

准备 Python 3.11、uv、FFmpeg 和 ffprobe。在项目根目录打开 PowerShell，安装依赖并下载英语识别模型。

```powershell
uv sync --locked
Copy-Item config/example.yaml config/local.yaml
uv run python scripts/download_asr_model.py
```

在 `config/local.yaml` 中将 `providers.bailian_main.base_url` 改为自己业务空间和地域对应的兼容接口地址，并选择账号可用的模型。通过进程环境变量提供 `DASHSCOPE_API_KEY`。程序不会自动读取 dotenv 文件。

```powershell
uv run auto-clip check-config --config config/local.yaml
uv run auto-clip web --port 8000
```

打开[本地工作台](http://127.0.0.1:8000/)。配置预检在本地完成，不会验证云端访问权限或模型可用性。

## 用四集素材试剪

选中四集连续的原片，核对顺序后点击 **提交整剧剪辑**。工作台会排入六个任务，包括三个两集组合、两个三集组合和一个四集组合。每个任务独立交付。剧情线索不足的组合可能不会生成成片。

| 选项 | 剪辑方式 |
| --- | --- |
| 原方案 | 默认策略，依据分集线索直接规划。 |
| 新方案 | 实验策略，检查剧情衔接、对白、动作与剪口时机，并对成片中的关键事件复核音画。 |

新方案会优先渲染满足条件的增强版。若复核失败且剩余预算允许，任务会回退至基础方案。短片和接近截止时间的任务优先保留基础成片。

## 本地文件和使用限制

仓库提供工作台、任务处理程序、模型适配器、配置样例、模型下载脚本和自动化测试。剧集素材、模型权重、内部发布接口和模型请求记录均不随代码发布。

- 样例配置允许每集最长 300 秒，可调整 `execution.max_source_duration_s`。任务使用提交时的配置快照。
- 默认采用 CPU 识别和 `libx264` 编码。具备 NVIDIA 运行环境时，可分别设置 `roles.asr: asr_gpu` 和 `output.video_encoder: h264_nvenc`。
- 建议仅在本机访问工作台。请勿提交密钥、签名链接、媒体、本地配置或运行产物。云端请求可能产生费用，请确认素材允许处理及发送给所选服务商。
- 默认数据目录为 `data/`，视频保存在 `成片/`。任务详情提供处理结果、耗时和下载入口。

## 开发测试

```powershell
uv run pytest -q tests/unit
node --test tests/js/test_job_page.cjs tests/js/test_url_import.cjs
```

部分媒体集成测试依赖 Windows 语音合成和[模型清单](config/models.lock.json)中指定的 Silero VAD 权重。真实模型接口测试需要显式启用。可在 [GitHub Issues](https://github.com/kentozzh/auto-clip/issues) 提交可复现的问题，请先删除私密素材、本机路径和凭据。

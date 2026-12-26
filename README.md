# Auto Clip

[简体中文](README-zh.md)

Auto Clip turns consecutive episodes of an English-language short drama into reviewable MP4 clips. Import a series once, try different editing strategies, and inspect the delivered clips in a local web app.

## What it does

- Accepts ordered MP4 or MOV files, direct media URLs, and spreadsheets of links.
- Plans clips for each consecutive group of two, three, and four episodes. Each result uses at least two episodes and stays within 180 seconds.
- Runs English transcription locally with faster-whisper. The default configuration sends compressed video proxies and planning context to a cloud provider.
- Renders from the original media with FFmpeg, verifies audio and video, and records each result in a local SQLite database.

## Quick start

Use Python 3.11, uv, FFmpeg and ffprobe. The examples use PowerShell. Run these commands from the repository root.

```powershell
uv sync --locked
Copy-Item config/example.yaml config/local.yaml
uv run python scripts/download_asr_model.py
```

Set `providers.bailian_main.base_url` in `config/local.yaml` to the compatible endpoint for your workspace and region. Select models available to your account. Provide `DASHSCOPE_API_KEY` in the process environment. The app does not load dotenv files.

```powershell
uv run auto-clip check-config --config config/local.yaml
uv run auto-clip web --port 8000
```

Open [the local workbench](http://127.0.0.1:8000/). The interface is in Simplified Chinese. Configuration validation is offline and does not verify remote access or model availability.

## Try four episodes

Select four consecutive files, check their order, and choose **提交整剧剪辑**. The queue contains six jobs covering three pairs, two triples, and one four-episode group. Review each job independently. Some groups may lack enough evidence for a usable clip.

| Option | Behavior |
| --- | --- |
| 原方案 | Default editing strategy. Plans clips directly from episode evidence. |
| 新方案 | Experimental strategy. Evaluates story continuity, dialogue, motion and cut timing. Checks key events against the rendered output and keeps a fallback plan. |

The enhanced strategy can render a qualified edit first. A failed review triggers fallback when the remaining budget permits. Short edits and jobs near their deadline prioritize the base render.

## Local files and limits

The repository includes the web app, worker, model adapters, configuration examples, model download script, and automated tests. It contains no episodes, model weights, private deployment integrations, or recorded provider sessions.

- The example accepts up to 300 seconds per source. Adjust `execution.max_source_duration_s` as needed. Jobs keep the configuration captured at submission.
- CPU transcription and `libx264` are the defaults. NVIDIA users can configure `roles.asr: asr_gpu` and `output.video_encoder: h264_nvenc` independently.
- Keep the workbench on localhost. Keep credentials, signed URLs, media, local configuration, and generated files out of Git. Cloud requests may incur fees. Only submit material you have permission to process and share with the configured provider.
- The default data directory is `data/`. Finished clips are stored in `成片/`. Job details include the result, timing data and downloadable artifacts.

## Development

```powershell
uv run pytest -q tests/unit
node --test tests/js/test_job_page.cjs tests/js/test_url_import.cjs
```

Some media integration tests require Windows speech synthesis and the Silero VAD model specified in [the model manifest](config/models.lock.json). Live provider tests require explicit opt-in. Use [GitHub Issues](https://github.com/kentozzh/auto-clip/issues) for reproducible bugs. Remove private media, paths, and credentials from reports.

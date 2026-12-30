# Auto Clip

[Simplified Chinese](README-zh.md) · [Quick start](#quick-start) · [Try four episodes](#try-four-episodes) · [API and queue](#api-and-queue) · [Troubleshooting](#troubleshooting)

Auto Clip turns consecutive episodes of an English-language short drama into MP4 clips. Import a series once, review each edit in a local web app, and track processing time and model usage for each job.

## What it does

- **Plans overlapping edits.** Each consecutive group of two, three, or four episodes gets its own job. A clip uses at least two episodes in story order. The planner favors 120–180 seconds. If every eligible edit falls short of two minutes, it picks the longest one.
- **Combines dialogue and visual cues.** By default, faster-whisper transcribes English locally. Bailian's `qwen3.8-omni-flash` interprets episodes and plans edits. Jobs in the same batch can reuse completed analysis of shared episodes.
- **Renders from the originals.** FFmpeg cuts the source files and produces H.264/AAC MP4s. The app decodes the result to check audio and video and enforces a 180-second limit. Each verified clip becomes available immediately.
- **Records each outcome.** Follow progress by batch, inspect individual jobs for errors and downloads, and open history for timings, model usage, and cost estimates where available.

## Who it’s for

Editors can compare openings, dialogue transitions, and cliffhangers across overlapping episode groups. Operations teams can import several series from one spreadsheet. Developers can use the local HTTP API to submit jobs, track progress, and retrieve results.

**Check media permissions before submitting.** The default workflow sends compressed video proxies with audio and the context needed for editing to a cloud provider. Requests may incur charges. Keep a separate copy of your originals.

## Quick start

### 1. Install dependencies and prepare the English speech model

Use Python 3.11, uv, FFmpeg, and ffprobe. FFmpeg needs libx264 and AAC encoding support. Open PowerShell at the repository root. These commands preserve an existing local configuration.

```powershell
Get-Command uv, ffmpeg, ffprobe
uv sync --locked
if (-not (Test-Path config/local.yaml)) {
    Copy-Item config/example.yaml config/local.yaml
}
uv run python scripts/download_asr_model.py
```

The download script fetches the revision of `base.en` pinned in the [model manifest](config/models.lock.json). When it prints `Local ASR model ready`, check that the path matches `profiles.asr_default.options.model_path`. You can skip this download on subsequent starts.

### 2. Configure Bailian and validate the settings

Edit `providers.bailian_main.base_url` in `config/local.yaml`. Replace `YOUR_WORKSPACE_ID` and the region with the endpoint from your workspace console. Keep the `/compatible-mode/v1` suffix. The client appends `/chat/completions`. Confirm that your account has access to the selected models.

The app reads `DASHSCOPE_API_KEY` from the process environment. It does not load `.env` automatically. The following commands prompt for the key if the current shell lacks it.

```powershell
if (-not $env:DASHSCOPE_API_KEY) {
    $env:DASHSCOPE_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'DASHSCOPE_API_KEY' -AsSecureString)).Password
}
uv run auto-clip check-config --config config/local.yaml
```

Look for `Configuration valid`, the model assigned to each of the three roles, and a configuration checksum. This offline check validates settings and required environment variables. It does not test model files, GPU support, credentials, or remote access.

### 3. Start the workbench

Run this command in the same terminal.

```powershell
uv run auto-clip web --port 8000
```

Open the [local workbench](http://127.0.0.1:8000/) and look for the source and submission panels. The interface is in Simplified Chinese. The `web` command runs both the web app and the queue worker. Keep the terminal open and press `Ctrl+C` to stop both. To try just one job, select two consecutive episodes.

## Try four episodes

Suppose you have four files from the same series, named `Harbor E01.mp4` through `Harbor E04.mp4`.

1. Choose the first source tab for local files and select all four episodes. Check their order and set the first episode number to `1`.
2. Keep the default editing strategy (`original`). Check that the preview shows **six jobs**, then use the button below the preview to submit the series.
3. Open the batch in [series history](http://127.0.0.1:8000/batches). Each group is evaluated independently, so six jobs can yield fewer than six clips.

| Group size | Episode ranges | Jobs |
| --- | --- | ---: |
| Two | 1–2, 2–3, 3–4 | 3 |
| Three | 1–3, 2–4 | 2 |
| Four | 1–4 | 1 |

Open a successful job and download the MP4 and `manifest.json`. Check the episodes used and the actual duration, then play the clip to review dialogue transitions and the ending. If the job for episodes 1–4 uses only episodes 1 and 2, the filename in the `Harbor` folder shows both the edited range (`1-2`) and the submitted range (`1-4`).

### Compare editing strategies

| Option | When to use it | What to review |
| --- | --- | --- |
| `original` (default) | First pass based on episode evidence | Selected segments, actual duration, and technical checks. |
| `enhanced` (experimental) | Compare continuity, dialogue, motion, and cut timing | Check which version was delivered and why. The enhanced workflow also checks key visual and audio events in the rendered clip. |

To compare strategies, submit the same files with the other option selected. You can leave forced resubmission off. The enhanced strategy can add one text-only decision request per group. It can render a qualified enhanced edit first and fall back to the base edit if review fails and the budget permits. Short edits and jobs near their deadline prioritize the base render.

All groups in a batch use the same strategy. Matching media, configuration, and strategy may reuse an existing batch. Forcing resubmission creates another batch and can incur additional charges.

## What’s included

| Location | Purpose |
| --- | --- |
| [Application and worker](src/auto_clip/) | Web interface, HTTP API, queue, model adapters, editing, and media processing. |
| [Example configuration](config/example.yaml) · [Download script](scripts/download_asr_model.py) | Set up local settings and English speech recognition. |
| [Automated tests](tests/) | Check configuration, editing, imports, and job processing. |
| `data/jobs.sqlite3` | Created at runtime for batches, jobs, configuration snapshots, and manifests. Browse [job history](http://127.0.0.1:8000/history) in the app. |
| Finished clips folder | Run `uv run auto-clip export-finished --data-dir data` to see its path. Verified MP4s are grouped by title. A separate submission for the same title gets a numbered folder. |

The repository excludes episodes, model weights, private deployment integrations, and recorded provider sessions. The app reclaims uploaded copies once jobs no longer need them. Moving a finished clip can break its download link while leaving the history entry intact.

### API and queue

While the workbench is running, open a second PowerShell terminal to inspect strategies and an existing batch. Copy the ID from the results page URL, `/batches/{batch_id}/view`.

```powershell
$base = 'http://127.0.0.1:8000'
$strategies = Invoke-RestMethod "$base/api/editing-strategies"
$strategies.options | Select-Object value, pipeline, available
$batchId = Read-Host 'batch_id'
Invoke-RestMethod "$base/batches/$batchId"
```

| Endpoint | Usage |
| --- | --- |
| `POST /jobs` | Submit 2–6 episodes as one group, up to 2 GB total. Returns a `job_id`. |
| `POST /batches` | Split a series into overlapping groups. Both upload endpoints use multipart forms with a JSON string in `metadata` and repeated `files` fields. |
| `POST /batches/urls` | Send a JSON object with an ordered `urls` array. The `first_index` defaults to 1. Returns `batch_id`, `status`, and `total` after download. |
| `POST /batches/xlsx` | Upload a workbook as `file`. Use `preview=true` to validate grouping only. For HTTP 207, inspect `series` and retry only failed titles. |
| `GET /jobs/{job_id}` | Inspect `status`, `current_stage`, `reason`, and `artifacts`. On success, download `/jobs/{job_id}/artifacts/clip.mp4` or `manifest.json` under the same path. |

Omit strategy fields for the default. For enhanced editing, send both `editing_strategy=enhanced` and `strategy_version=enhanced-1`. If you get HTTP 409, check the available versions again.

To pause or resume unfinished jobs, use the `$batchId` from above. Run the command you need.

```powershell
uv run auto-clip pause-batch --batch-id $batchId --data-dir data
uv run auto-clip resume-batch --batch-id $batchId --data-dir data
```

To operate the API and queue separately, run `uv run auto-clip serve --data-dir data` and `uv run auto-clip worker --data-dir data` in separate terminals. Give both processes the same data directory and required environment variables. Leave `web` stopped in this setup.

## Requirements and limitations

### Importing episodes

Each series accepts 2–200 consecutive episodes with unique, nonnegative episode numbers. Use one MP4 or MOV per episode, up to 500 MB per file and 50 GB per series.

| Source | Preparation |
| --- | --- |
| Local files | Files sort by number. Use the up and down controls to correct the order. |
| Direct URLs | Paste public HTTP/HTTPS video links or load a UTF-8 TXT file, one link per line. Links that require login, cookies, or custom headers are unsupported. |
| Excel | Download the [workbook template](http://127.0.0.1:8000/batches/xlsx/template). Keep the first sheet's header row exactly as supplied. Enter the series title in column A, the episode number in B, and the plain-text video URL in C. Repeat the title on every row. |

Workbooks can be up to 5 MiB with 10,000 rows below the header. You can mix titles and episode order. Review the preview grouped by title and sorted by episode number, then use the submit button to start downloading the episodes. Wait for the results page.

### Configuration and performance

After editing `config/local.yaml`, run the preflight again. New submissions read the updated settings. Existing jobs keep the snapshot taken at submission.

| Setting | Example value | Effect |
| --- | --- | --- |
| `execution.max_source_duration_s` | `300` | Set to `600` to accept ten-minute episodes. Clips still have a 180-second limit. |
| `execution.job_timeout_s` | `1800` | Time allowance in seconds per job. For series batches, the clock starts when a worker first claims the group. |
| `execution.max_active_jobs` / `execution.max_encode_jobs` | `2` / `1` | Two groups can run concurrently while one output encodes at a time. |
| `roles.asr` | `asr_default` | CPU by default. Selecting `asr_gpu` requires compatible NVIDIA CUDA/cuDNN libraries. There is no automatic CPU fallback. |
| `output.video_encoder` | `libx264` | Select `h264_nvenc` independently on supported systems. A failed hardware encoding command triggers one `libx264` retry. |

### Troubleshooting

| Symptom | First check |
| --- | --- |
| `configuration_invalid` | Review the reported field, role references, and key environment variable in the current shell. |
| Cloud request fails after preflight | Check the workspace endpoint, region, and model access. Inspect the failed stage, error, and request ID. |
| Job stays `queued` or `paused` | Check that a worker is using the same data directory. Resume paused batches explicitly. |
| `rejected_input` | Check the reported episode, duration, format, and streams with `ffprobe -hide_banner "Harbor E01.mp4"`. |
| `no_suitable_clip` | The group lacked sufficient story evidence or a valid edit. Review neighboring groups. |
| `processing_failed` | Use the failing stage to narrow the issue to model calls, FFmpeg, verification, or the deadline. |
| Clip listed in history but unavailable | Run `uv run auto-clip export-finished --data-dir data` to check the folder and count existing clips. This command does not render missing files. |

### Development

```powershell
uv run pytest -q tests/unit
node --test tests/js/test_job_page.cjs tests/js/test_url_import.cjs
```

The browser UI tests require Node.js. Some media integration tests require Windows speech synthesis and the Silero VAD weights listed in the model manifest. Live provider tests require explicit opt-in.

## License and support

Auto Clip is licensed under the [Apache License 2.0](LICENSE).

Only use material you have permission to process and share with your chosen provider. See the [model manifest](config/models.lock.json) for third-party model licenses. Keep the app on localhost. Remote deployments need authentication and access controls.

Use [GitHub Issues](https://github.com/kentozzh/auto-clip/issues) to report reproducible problems. Include the steps, environment, and failed stage. Remove credentials, signed links, private media, and local paths before posting.

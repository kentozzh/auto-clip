"""Internal v2 upload, status and success-only artifact endpoints."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header

from auto_clip.config import (
    ConfigError,
    ConfigSnapshot,
    EditingStrategy,
    freeze_config,
    load_config,
)
from auto_clip.jobs.store import (
    ENHANCED_PIPELINE,
    OUTPUT_FIRST_PIPELINE,
    DuplicateEpisode,
    EpisodeUpload,
    JobStore,
    Pipeline,
    UploadSizeExceeded,
)
from auto_clip.media.download import MAX_URL_LENGTH, DownloadError, url_uploads
from auto_clip.media.episode_sheet import MAX_SHEET_BYTES, SheetError, read_series, template
from auto_clip.models import MAX_SERIES_EPISODES

_TEMPLATES = Path(__file__).resolve().parent / "templates"
_DEFAULT_STRATEGY: EditingStrategy = "original"
_ENHANCED_DESCRIPTION = (
    "结合人物、跨场景因果、画面与原声选段。默认比较 8–12 段的剪法，成片不超过 180 秒。"
    "每个组合最多增加一次文本模型决策，可能增加费用和处理时间。"
)


class SeriesUrls(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    urls: list[Annotated[str, Field(min_length=1, max_length=MAX_URL_LENGTH)]] = Field(
        min_length=2, max_length=MAX_SERIES_EPISODES,
    )
    first_index: int = Field(default=1, ge=0)
    force: bool = False
    editing_strategy: EditingStrategy = _DEFAULT_STRATEGY
    strategy_version: str | None = None


class _UploadLimitExceeded(Exception):
    pass


class _MultipartFileCounter:
    """Shadow multipart parser that rejects a file before Starlette spools it."""

    def __init__(self, boundary: bytes, maximum: int):
        self.maximum = maximum
        self.disposition = bytearray()
        self.header_name = bytearray()
        self.header_value = bytearray()
        self.is_file = False
        self.size = 0
        self.parser = MultipartParser(
            boundary,
            {
                "on_part_begin": self.part_begin,
                "on_header_field": self.on_header_field,
                "on_header_value": self.on_header_value,
                "on_header_end": self.on_header_end,
                "on_headers_finished": self.on_headers_finished,
                "on_part_data": self.on_part_data,
            },
        )

    def part_begin(self):
        self.disposition.clear()
        self.is_file = False
        self.size = 0

    def on_header_field(self, data, start, end):
        self.header_name.extend(data[start:end])

    def on_header_value(self, data, start, end):
        self.header_value.extend(data[start:end])

    def on_header_end(self):
        if bytes(self.header_name).lower() == b"content-disposition":
            self.disposition.extend(self.header_value)
        self.header_name.clear()
        self.header_value.clear()

    def on_headers_finished(self):
        _, options = parse_options_header(bytes(self.disposition))
        self.is_file = b"filename" in options

    def on_part_data(self, data, start, end):
        if self.is_file:
            self.size += end - start
            if self.size > self.maximum:
                raise _UploadLimitExceeded

    def feed(self, body: bytes):
        self.parser.write(body)


class _UploadBodyLimit:
    """Count ASGI body bytes before multipart parsing spools uploaded files."""

    def __init__(self, app, maximums: dict[str, int], per_file: int):
        self.app = app
        self.maximums = maximums
        self.per_file = per_file

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        maximum = self.maximums.get(scope.get("path", "").rstrip("/"))
        if maximum is None:
            return await self.app(scope, receive, send)
        declared = next(
            (
                value
                for name, value in scope.get("headers", ())
                if name.lower() == b"content-length"
            ),
            None,
        )
        content_type = next(
            (value for name, value in scope.get("headers", ()) if name.lower() == b"content-type"),
            b"",
        )
        media_type, options = parse_options_header(content_type)
        counter = (
            _MultipartFileCounter(
                options[b"boundary"],
                MAX_SHEET_BYTES if scope["path"].rstrip("/") == "/batches/xlsx" else self.per_file,
            )
            if media_type == b"multipart/form-data" and b"boundary" in options
            else None
        )
        rejection = JSONResponse({"detail": "Upload size limit exceeded"}, status_code=413)
        if declared is not None and declared.isdigit() and int(declared) > maximum:
            return await rejection(scope, receive, send)
        received = 0
        exceeded = False
        response_started = False

        async def limited_receive():
            nonlocal received, exceeded, counter
            message = await receive()
            if message["type"] == "http.request":
                body = message.get("body", b"")
                received += len(body)
                if received > maximum:
                    exceeded = True
                    raise _UploadLimitExceeded
                if counter is not None:
                    try:
                        counter.feed(body)
                    except _UploadLimitExceeded:
                        exceeded = True
                        raise
                    except MultipartParseError:
                        counter = None  # Leave malformed multipart errors to FastAPI.
            return message

        async def tracked_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                if exceeded:
                    message = {**message, "status": 413, "headers": rejection.raw_headers}
            elif message["type"] == "http.response.body" and exceeded:
                message = {**message, "body": rejection.body, "more_body": False}
            await send(message)

        try:
            return await self.app(scope, limited_receive, tracked_send)
        except _UploadLimitExceeded:
            if response_started:
                raise
            return await rejection(scope, receive, send)


def _uploads(
    metadata: str, files: list[UploadFile], *, max_episodes: int = 6,
) -> tuple[EpisodeUpload, ...]:
    try:
        value = json.loads(metadata)
        entries = value["episodes"]
        if (
            not isinstance(entries, list)
            or len(entries) != len(files)
            or not 2 <= len(entries) <= max_episodes
        ):
            raise ValueError
        used = set()
        result = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise TypeError
            episode_id = entry["episode_id"]
            index = entry["episode_index"]
            file_index = entry["file_index"]
            if (
                not isinstance(episode_id, str)
                or not episode_id
                or type(index) is not int
                or not 0 <= index < 2**53
                or type(file_index) is not int
                or file_index < 0
                or file_index >= len(files)
                or file_index in used
            ):
                raise ValueError
            used.add(file_index)
            result.append(
                EpisodeUpload(
                    episode_id=episode_id,
                    episode_index=index,
                    original_name=files[file_index].filename or "",
                    stream=files[file_index].file,
                )
            )
        if used != set(range(len(files))):
            raise ValueError
        return tuple(result)
    except (TypeError, ValueError, KeyError, IndexError):
        raise HTTPException(status_code=422, detail="Invalid ordered episode metadata") from None


def create_app(
    store: JobStore,
    *,
    config_path: Path = Path("config/local.yaml"),
    snapshot_loader: Callable[[], ConfigSnapshot] | None = None,
    enhanced_available: bool = True,
) -> FastAPI:
    """Create the local service; a separate worker advances queued jobs."""
    snapshot_loader = snapshot_loader or (lambda: freeze_config(load_config(config_path)))
    app = FastAPI(title="Auto Clip internal v2", version="2")
    app.mount("/static", StaticFiles(directory=_TEMPLATES.parent / "static"), name="static")

    app.add_middleware(
        _UploadBodyLimit,
        maximums={
            "/jobs": store.upload_limits.total_bytes + 65_536,
            "/batches": store.upload_limits.series_total_bytes + 1_048_576,
            "/batches/urls": 2 * 1024 * 1024,
            "/batches/xlsx": MAX_SHEET_BYTES + 65536,
        },
        per_file=store.upload_limits.per_file_bytes,
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        # FastAPI's default validation details can include signed URLs.
        if any(e["loc"] == ("body", "editing_strategy") for e in error.errors()):
            return JSONResponse({"detail": "请选择原方案或新方案。"}, status_code=422)
        if request.url.path.rstrip("/") == "/batches/urls":
            return JSONResponse({"detail": "请检查下载地址列表、集数和起始集号。"}, status_code=422)
        return await request_validation_exception_handler(request, error)

    @app.get("/api/editing-strategies")
    def editing_strategies():
        return {
            "default": _DEFAULT_STRATEGY,
            "options": [
                {"value": "original", "label": "原方案", "experimental": False,
                 "description": "沿用现有剪辑流程。", "pipeline": OUTPUT_FIRST_PIPELINE,
                 "available": True, "max_extra_model_calls_per_window": 0},
                {"value": "enhanced", "label": "新方案", "experimental": True,
                 "description": _ENHANCED_DESCRIPTION, "pipeline": ENHANCED_PIPELINE,
                 "available": enhanced_available, "max_extra_model_calls_per_window": 1},
            ],
        }

    @app.get("/", response_class=HTMLResponse)
    def index():
        try:
            seconds = snapshot_loader().config.execution.max_source_duration_s
        except ConfigError:
            duration_hint = "请先检查服务配置。"
        else:
            limit = f"{seconds // 60} 分钟" if seconds % 60 == 0 else f"{seconds} 秒"
            duration_hint = f"每集最长 {limit}。"
        return (
            (_TEMPLATES / "index.html").read_text(encoding="utf-8")
            .replace("{{DURATION_HINT}}", duration_hint)
            .replace("{{DEFAULT_EDITING_STRATEGY}}", _DEFAULT_STRATEGY)
            .replace("{{ENHANCED_PIPELINE}}", ENHANCED_PIPELINE if enhanced_available else "")
            .replace("{{ENHANCED_DESCRIPTION}}", _ENHANCED_DESCRIPTION)
            .replace("{{MAX_EPISODES}}", str(MAX_SERIES_EPISODES))
            .replace("{{MAX_EPISODE_BYTES}}", str(store.upload_limits.per_file_bytes))
            .replace("{{MAX_SERIES_BYTES}}", str(store.upload_limits.series_total_bytes))
        )

    @app.get("/history", response_class=HTMLResponse)
    def history_view():
        return (_TEMPLATES / "history.html").read_text(encoding="utf-8")

    @app.get("/api/history")
    def history(
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    ):
        return JSONResponse(
            store.history(limit=limit, offset=offset), headers={"Cache-Control": "no-store"}
        )

    def submission_pipeline(strategy: EditingStrategy, version: str | None) -> Pipeline:
        # Never upgrade a stale prompt-only submission to a more expensive workflow.
        if strategy == "original" and version in (None, OUTPUT_FIRST_PIPELINE):
            return OUTPUT_FIRST_PIPELINE
        if strategy != "enhanced" or version != ENHANCED_PIPELINE:
            raise HTTPException(status_code=409, detail="剪辑方案版本已变更，请刷新后重新选择。")
        if not enhanced_available:
            raise HTTPException(status_code=503, detail="当前服务暂未启用增强方案。")
        return ENHANCED_PIPELINE

    def submission_snapshot(strategy: EditingStrategy) -> ConfigSnapshot:
        try:
            return snapshot_loader().with_editing_strategy(strategy)
        except ConfigError as error:
            raise HTTPException(status_code=400, detail=f"configuration_invalid: {error}") from None

    def submit_uploads(
        save, uploads, *, force: bool, snapshot: ConfigSnapshot, pipeline: Pipeline,
    ) -> str:
        try:
            return save(uploads, snapshot, force=force, pipeline=pipeline)
        except UploadSizeExceeded as error:
            raise HTTPException(
                status_code=413, detail=f"第 {error.index} 集超出单集或整剧大小限制。",
            ) from None
        except DuplicateEpisode as error:
            raise HTTPException(
                status_code=422, detail=f"第 {error.index} 集与第 {error.previous} 集视频内容相同。",
            ) from None
        except (ValueError, ValidationError) as error:
            detail = str(error)
            if "size" in detail or "bytes" in detail:
                raise HTTPException(status_code=413, detail="Upload size limit exceeded") from None
            raise HTTPException(status_code=422, detail="Invalid multi-episode bundle") from None

    @app.post("/jobs", status_code=202)
    def submit(
        metadata: Annotated[str, Form()],
        files: Annotated[list[UploadFile], File()],
        force: Annotated[bool, Form()] = False,
        editing_strategy: Annotated[EditingStrategy, Form()] = _DEFAULT_STRATEGY,
        strategy_version: Annotated[str | None, Form()] = None,
    ):
        pipeline = submission_pipeline(editing_strategy, strategy_version)
        job_id = submit_uploads(
            store.submit_uploads, _uploads(metadata, files), force=force,
            snapshot=submission_snapshot(editing_strategy), pipeline=pipeline,
        )
        return {"job_id": job_id, "status": store.get(job_id).status}

    @app.post("/batches", status_code=202)
    def submit_series(
        metadata: Annotated[str, Form()],
        files: Annotated[list[UploadFile], File()],
        force: Annotated[bool, Form()] = False,
        editing_strategy: Annotated[EditingStrategy, Form()] = _DEFAULT_STRATEGY,
        strategy_version: Annotated[str | None, Form()] = None,
    ):
        pipeline = submission_pipeline(editing_strategy, strategy_version)
        uploads = _uploads(metadata, files, max_episodes=MAX_SERIES_EPISODES)
        batch_id = submit_uploads(
            store.submit_series, uploads, force=force,
            snapshot=submission_snapshot(editing_strategy), pipeline=pipeline,
        )
        return batch_result(batch_id)

    def submit_url_series(
        urls: list[str], first_index: int, *, force: bool,
        snapshot: ConfigSnapshot, pipeline: Pipeline, title: str | None = None,
    ):
        try:
            uploads = url_uploads(
                urls, first_index, store.upload_limits.per_file_bytes, title=title,
            )
            save = partial(store.submit_series, match_filename=title is not None)
            batch_id = submit_uploads(
                save, uploads, force=force, snapshot=snapshot, pipeline=pipeline,
            )
        except DownloadError as error:
            raise HTTPException(status_code=error.status, detail=str(error)) from None
        return batch_result(batch_id)

    @app.post("/batches/urls", status_code=202)
    def submit_urls(payload: SeriesUrls):
        if payload.first_index + len(payload.urls) > 2**53:
            raise HTTPException(status_code=422, detail="起始集号过大。")
        return submit_url_series(
            payload.urls, payload.first_index, force=payload.force,
            pipeline=submission_pipeline(payload.editing_strategy, payload.strategy_version),
            snapshot=submission_snapshot(payload.editing_strategy),
        )

    def batch_result(batch_id: str):
        batch = store.batch_details(batch_id)
        return {"batch_id": batch_id, "status": batch["status"], "total": batch["total"]}

    @app.get("/batches/xlsx/template")
    def excel_template():
        return Response(
            template(),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="auto-clip.xlsx"'},
        )

    @app.post("/batches/xlsx")
    def submit_excel(
        file: Annotated[UploadFile, File()],
        preview: Annotated[bool, Form()] = False,
        force: Annotated[bool, Form()] = False,
        editing_strategy: Annotated[EditingStrategy, Form()] = _DEFAULT_STRATEGY,
        strategy_version: Annotated[str | None, Form()] = None,
    ):
        pipeline = submission_pipeline(editing_strategy, strategy_version)
        if not (file.filename or "").lower().endswith(".xlsx"):
            raise HTTPException(status_code=422, detail="请选择 .xlsx 文件。")
        try:
            series = read_series(file.file)
        except SheetError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        if preview:
            return {"series": [item.summary() for item in series]}
        snapshot = submission_snapshot(editing_strategy)
        results = []
        for item in series:
            try:
                batch = submit_url_series(
                    item.urls, item.first_index, force=force, title=item.title,
                    snapshot=snapshot, pipeline=pipeline,
                )
            except HTTPException as error:
                results.append({**item.summary(), "error": error.detail, "code": error.status_code})
            else:
                results.append({**item.summary(), **batch})
        failed = [item for item in results if "error" in item]
        if len(failed) == len(results):
            return JSONResponse(
                {"series": results, "detail": failed[0]["error"]}, status_code=failed[0]["code"],
            )
        return JSONResponse({"series": results}, status_code=207 if failed else 202)

    @app.get("/batches", response_class=HTMLResponse)
    def batch_history_view():
        return (_TEMPLATES / "batches.html").read_text(encoding="utf-8")

    @app.get("/api/batches")
    def batch_history(
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    ):
        return JSONResponse(
            store.batch_history(limit=limit, offset=offset), headers={"Cache-Control": "no-store"}
        )

    @app.get("/batches/{batch_id}")
    def batch_status(batch_id: str):
        try:
            batch = store.batch_details(batch_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Batch not found") from None
        return JSONResponse(batch, headers={"Cache-Control": "no-store"})

    @app.get("/batches/{batch_id}/view", response_class=HTMLResponse)
    def batch_view(batch_id: str):
        try:
            store.batch_details(batch_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Batch not found") from None
        return (_TEMPLATES / "batch.html").read_text(encoding="utf-8").replace(
            "{{BATCH_ID}}", batch_id
        )

    @app.get("/jobs/{job_id}")
    def status(job_id: str):
        try:
            job = store.get(job_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Job not found") from None
        manifest = job.manifest or {}
        return {
            "job_id": job.job_id,
            "pipeline": job.pipeline,
            "editing_strategy": job.editing_strategy,
            **store.enhancement_result(job),
            "status": job.status,
            "current_stage": job.current_stage,
            "bundle_hash": job.bundle.bundle_hash,
            "reason": job.reason,
            "artifacts": store.available_artifacts(job),
            "actual_duration_ms": manifest.get("actual_duration_ms"),
            "delivery_mode": manifest.get("delivery_mode"),
            "batch_id": job.batch_id,
        }

    @app.get("/jobs/{job_id}/view", response_class=HTMLResponse)
    def job_view(job_id: str):
        try:
            store.get(job_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Job not found") from None
        return (_TEMPLATES / "job.html").read_text(encoding="utf-8").replace("{{JOB_ID}}", job_id)

    @app.get("/jobs/{job_id}/artifacts/{name}")
    def artifact(job_id: str, name: str):
        content = store.stored_attachment(job_id, name)
        if content is not None:
            return Response(content, media_type=(
                "application/json" if name == "manifest.json" else "application/x-subrip"
            ), headers={"Cache-Control": "no-store", "Content-Disposition": f'attachment; filename="{name}"'})
        try:
            path = store.artifact_path(job_id, name)
        except (KeyError, FileNotFoundError):
            raise HTTPException(status_code=404, detail="Artifact not found") from None
        mime = {
            "clip.mp4": "video/mp4",
            "clip.srt": "application/x-subrip",
            "manifest.json": "application/json",
        }[name]
        filename = store.download_filename(job_id) if name == "clip.mp4" else name
        return FileResponse(
            path, media_type=mime, filename=filename, headers={"Cache-Control": "no-store"}
        )

    return app

"""Exercise the complete import path against a controlled HTTP origin."""

import socket
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Thread

import pytest
import xlsxwriter
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from auto_clip.api import create_app
from auto_clip.jobs.store import JobStore, UploadLimits
from tests.fixtures.build_media import build_media
from tests.integration.test_bundle_job import snapshot


@pytest.fixture
def service(tmp_path, config_data, write_config, credentials):
    snap = snapshot(config_data, write_config, credentials)
    store = JobStore(tmp_path / "store")
    return TestClient(create_app(store, snapshot_loader=lambda: snap)), store


@pytest.fixture
def origin(monkeypatch):
    replies = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers["Host"] != "media.example":
                self.send_error(400)
                return
            status, headers, data = replies.get(self.path, (404, {}, b""))
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    resolve = socket.getaddrinfo
    connect = socket.create_connection
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:

        def dns(host, port, *args, **kwargs):
            if host == "media.example":
                host = "93.184.216.34"
            return resolve(host, port, *args, **kwargs)

        def route(address, *args, **kwargs):
            assert address == ("93.184.216.34", 80)
            return connect(server.server_address, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", dns)
        monkeypatch.setattr(socket, "create_connection", route)
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield replies
        finally:
            server.shutdown()
            thread.join()


def test_import_preserves_signed_query_order_and_batch_reuse(service, origin, tmp_path):
    client, store = service
    first, second = [
        build_media(tmp_path / f"{i}.mov", duration=i, audio=False).read_bytes() for i in (1, 2)
    ]
    origin["/Show%20EP10.mov?sig=private%2Bkey"] = (302, {"Location": "/file"}, b"")
    origin["/file"] = (200, {"Content-Length": str(len(first))}, first)
    origin["/get?id=2"] = (200, {"Content-Type": "application/octet-stream"}, second)
    payload = {
        "urls": [
            "http://media.example/Show%20EP10.mov?sig=private%2Bkey",
            "http://media.example/get?id=2",
        ],
        "first_index": 8,
    }
    response = client.post("/batches/urls", json=payload)
    assert response.status_code == 202, response.text
    batch = response.json()
    assert batch["total"] == 1 and batch["status"] == "queued"
    (job,) = store.list_jobs()
    a, b = job.bundle.episodes
    assert [a.episode_index, b.episode_index] == [8, 9]
    assert a.asset.original_name == "Show EP10.mov"
    assert a.asset.path.read_bytes() == first and b.asset.path.read_bytes() == second
    assert "private" not in job.bundle.model_dump_json()
    assert client.post("/batches/urls", json=payload).json()["batch_id"] == batch["batch_id"]
    payload["force"] = True
    assert client.post("/batches/urls", json=payload).json()["batch_id"] != batch["batch_id"]


@pytest.mark.parametrize(
    "bad",
    [
        {"urls": ["https://example.org/1"]},
        {"urls": ["file:///video.mp4", "https://example.org/2"]},
        {"urls": ["https://user:private@example.org/1", "https://example.org/2"]},
        {"urls": ["http://127.0.0.1/private", "https://example.org/2"]},
        {"urls": ["http://[::1]/1", "https://example.org/2"]},
        {"urls": ["https://example.org/1", "https://example.org/1"]},
        {"urls": ["https://example.org/1", "https://example.org/2"], "first_index": 2**53 - 1},
        {"urls": ["https://example.org/1", "https://example.org/2"], "force": "private"},
    ],
)
def test_invalid_lists_are_rejected_without_echoing_urls(service, bad):
    client, store = service
    response = client.post("/batches/urls", json=bad)
    assert response.status_code == 422
    assert "private" not in response.text
    assert not store.list_jobs()


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ((302, {"Location": "http://169.254.169.254/private"}, b""), 422),
        ((403, {}, b"private"), 502),
        ((200, {}, b"<html>sign in</html>"), 422),
        ((200, {}, b"\x00\x00\x00\x10ftypisom0000"), 422),
        ((200, {"Content-Length": "65"}, b""), 413),
        ((200, {"Content-Length": "60"}, b"\x00\x00\x00\x10ftypisom"), 502),
        ((200, {}, b"\x00\x00\x00\x10ftyp" + b"x" * 64), 413),
    ],
)
def test_second_failure_rolls_back_staging_and_reports_episode(service, origin, reply, expected):
    client, store = service
    store.upload_limits = UploadLimits(per_file_bytes=64)
    origin["/one"] = (200, {}, b"\x00\x00\x00\x10ftypisom0000")
    origin["/two?sig=private"] = reply
    response = client.post(
        "/batches/urls",
        json={
            "urls": ["http://media.example/one", "http://media.example/two?sig=private"],
            "first_index": 5,
        },
    )
    assert response.status_code == expected, response.text
    assert "第 6 集" in response.text and "private" not in response.text
    assert not store.list_jobs()
    assert not list((store.root / "inputs").iterdir())
    assert not list((store.root / ".incoming").iterdir())


def test_url_list_body_and_streamed_series_have_separate_limits(service, origin):
    client, store = service
    response = client.post("/batches/urls", json={"urls": ["x" * (2 * 1024 * 1024)]})
    assert response.status_code == 413
    store.upload_limits = UploadLimits(series_total_bytes=31)
    for digit in ("1", "2"):
        origin["/" + digit] = (200, {}, b"\x00\x00\x00\x10ftypisom000" + digit.encode())
    response = client.post(
        "/batches/urls",
        json={
            "urls": ["http://media.example/1", "http://media.example/2"],
        },
    )
    assert response.status_code == 413 and "第 2 集" in response.text
    assert not store.list_jobs()


HEADERS = ("短剧名", "短剧集号", "video_url")


def excel(rows, headers=HEADERS):
    stream = BytesIO()
    with xlsxwriter.Workbook(stream, {"in_memory": True}) as book:
        sheet = book.add_worksheet()
        sheet.write_row(0, 0, headers)
        for number, row in enumerate(rows, 1):
            sheet.write_row(number, 0, row)
    return {"file": ("episodes.xlsx", stream.getvalue())}


def test_excel_groups_orders_and_names_each_batch(service, origin, tmp_path):
    client, store = service
    template = client.get("/batches/xlsx/template")
    assert template.status_code == 200
    assert next(load_workbook(BytesIO(template.content)).active.values) == HEADERS
    files = excel(
        [
            ("甲剧", 11, "http://media.example/b?sig=private"),
            ("乙剧", "02", "http://media.example/d"),
            (),
            ("甲剧", 10, "http://media.example/a"),
            ("乙剧", 1, "http://media.example/c"),
        ]
    )
    preview = client.post("/batches/xlsx", files=files, data={"preview": "true"})
    assert preview.status_code == 200 and "private" not in preview.text
    assert preview.json()["series"] == [
        {"title": "甲剧", "first_index": 10, "count": 2},
        {"title": "乙剧", "first_index": 1, "count": 2},
    ]
    assert not store.list_jobs()
    for i, key in enumerate(["/a", "/b?sig=private", "/c", "/d"], 1):
        content = build_media(tmp_path / f"{i}.mov", duration=i, audio=False).read_bytes()
        origin[key] = (200, {}, content)
    response = client.post("/batches/xlsx", files=files)
    assert response.status_code == 202, response.text
    a, b = response.json()["series"]
    assert client.get(f"/batches/{a['batch_id']}").json()["first_episode"] == 10
    assert client.get(f"/batches/{b['batch_id']}").json()["first_episode"] == 1
    jobs = {job.batch_id: job for job in store.list_jobs()}
    assert store.download_filename(jobs[a["batch_id"]].job_id) == "甲剧（提交第10-11集）.mp4"
    assert store.download_filename(jobs[b["batch_id"]].job_id) == "乙剧（提交第1-2集）.mp4"
    assert jobs[a["batch_id"]].bundle.episodes[0].asset.path.read_bytes() == origin["/a"][2]
    renamed = excel(
        [
            ("新剧名", 1, "http://media.example/c"),
            ("新剧名", 2, "http://media.example/d"),
        ]
    )
    named = client.post("/batches/xlsx", files=renamed).json()["series"][0]
    assert named["batch_id"] != b["batch_id"]
    assert client.post("/batches/xlsx", files=renamed).json()["series"][0] == named
    del origin["/a"]
    partial = client.post("/batches/xlsx", files=files, data={"force": "true"})
    assert partial.status_code == 207
    failure, success = partial.json()["series"]
    assert "第 10 集" in failure["error"] and success["batch_id"] != b["batch_id"]


@pytest.mark.parametrize(
    "files",
    [
        {"file": ("bad.xlsx", b"broken")},
        excel([], ("短剧名", "集号", "video_url")),
        excel([]),
        excel([("剧", 1, "https://example.org/a", "extra")]),
        excel([("剧", 1, "https://example.org/a"), ("剧", 1, "https://example.org/b")]),
        excel([("剧", 1, "https://example.org/a"), ("剧", 3, "https://example.org/b")]),
        excel([("剧", 1.5, "https://example.org/a")]),
        excel([("剧", 1, "not-a-link"), ("剧", 2, "https://example.org/b")]),
        excel([("剧", 1, "https://example.org/a"), ("剧", 2, "=B2")]),
    ],
)
def test_excel_validation_precedes_download(service, files):
    client, store = service
    result = client.post("/batches/xlsx", files=files)
    assert result.status_code == 422
    assert "example.org" not in result.text and not store.list_jobs()


OSS_HOST = "sample-media.oss-us-west-1.aliyuncs.com"


@pytest.fixture
def fake_dns(monkeypatch):
    def resolve(host, port, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.158", port))]

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(
        socket, "create_connection", lambda *a, **kw: pytest.fail("unexpected connection")
    )


def test_excel_accepts_https_oss_via_fake_dns(service, fake_dns, monkeypatch):
    client, store = service
    targets = []

    class TLS:
        def wrap_socket(self, sock, *, server_hostname):
            assert server_hostname == OSS_HOST
            return sock

    def connect(address, timeout):
        assert address == ("198.18.0.158", 443)
        sock, server = socket.socketpair()
        targets.append(server)
        content = b"\x00\x00\x00\x10ftypisom000" + bytes([len(targets)])
        server.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n" + content)
        return sock

    monkeypatch.setattr(socket, "create_connection", connect)
    monkeypatch.setattr(ssl, "create_default_context", TLS)
    try:
        files = excel([("示例", n, f"https://{OSS_HOST}/{n}.mp4") for n in (1, 2)])
        result = client.post("/batches/xlsx", files=files)
        assert result.status_code == 202, result.text
        assert len(store.list_jobs()) == 1
        assert len(targets) == 2
        for target in targets:
            assert f"Host: {OSS_HOST}\r\n".encode() in target.recv(4096)
    finally:
        for target in targets:
            target.close()


@pytest.mark.parametrize(
    "source",
    [
        "https://198.18.0.158",
        "https://untrusted.example",
        f"http://{OSS_HOST}",
        f"https://{OSS_HOST}:8443",
        f"https://{OSS_HOST}.example",
        "https://sample-media.oss-us-west-1-internal.aliyuncs.com",
    ],
)
def test_fake_dns_does_not_open_arbitrary_targets(service, fake_dns, source):
    client, store = service
    result = client.post("/batches/urls", json={"urls": [f"{source}/{i}.mp4" for i in (1, 2)]})
    assert result.status_code == 422 and not store.list_jobs()


def test_oss_rejects_private_dns_answers_even_with_fake_address(service, fake_dns, monkeypatch):
    client, store = service
    resolve = socket.getaddrinfo

    def mixed(*args, **kwargs):
        return resolve(*args, **kwargs) + [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.1.2.3", 443))
        ]

    monkeypatch.setattr(socket, "getaddrinfo", mixed)
    result = client.post(
        "/batches/urls", json={"urls": [f"https://{OSS_HOST}/{i}" for i in (1, 2)]}
    )
    assert result.status_code == 422 and not store.list_jobs()


def test_oss_fake_dns_does_not_retry_or_ignore_invalid_certificate(service, fake_dns, monkeypatch):
    client, store = service
    attempts = []

    class BadCertificate:
        def wrap_socket(self, sock, *, server_hostname):
            attempts.append(server_hostname)
            raise ssl.SSLCertVerificationError("invalid certificate")

    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: socket.socket())
    monkeypatch.setattr(ssl, "create_default_context", BadCertificate)
    result = client.post(
        "/batches/urls", json={"urls": [f"https://{OSS_HOST}/{i}" for i in (1, 2)]}
    )
    assert result.status_code == 502 and not store.list_jobs()
    assert attempts == [OSS_HOST]


def test_redirect_to_an_untrusted_fake_address_is_blocked(service, origin, monkeypatch):
    client, store = service
    resolve = socket.getaddrinfo

    def redirect_dns(host, port, *args, **kwargs):
        if host == "other.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.19.1.2", port))]
        return resolve(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", redirect_dns)
    origin["/1"] = (302, {"Location": "https://other.example/video.mp4"}, b"")
    result = client.post(
        "/batches/urls", json={"urls": ["http://media.example/1", "http://media.example/2"]}
    )
    assert result.status_code == 422 and not store.list_jobs()


@pytest.mark.parametrize(("failures", "status"), [(1, 202), (3, 502)])
def test_connection_retry_is_bounded_and_keeps_earlier_episodes(
    service,
    origin,
    monkeypatch,
    failures,
    status,
):
    client, store = service
    for i in (1, 2):
        origin[f"/{i}"] = (200, {}, b"\x00\x00\x00\x10ftypisom000" + bytes([i]))
    connect = socket.create_connection
    attempts = 0

    def interrupted(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if 2 <= attempts <= 1 + failures:
            raise ConnectionResetError
        return connect(*args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", interrupted)
    result = client.post(
        "/batches/urls", json={"urls": ["http://media.example/1", "http://media.example/2"]}
    )
    assert result.status_code == status
    if status == 202:
        assert attempts == 3
        (job,) = store.list_jobs()
        assert [ep.asset.path.read_bytes() for ep in job.bundle.episodes] == [
            origin["/1"][2],
            origin["/2"][2],
        ]
    else:
        assert attempts == 4 and not store.list_jobs()
        assert "第 2 集" in result.text

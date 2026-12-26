"""The operator pages load their shared design from the installed application."""

from fastapi.testclient import TestClient

from auto_clip.api import create_app
from auto_clip.jobs.store import JobStore


def test_shared_styles_are_served_with_the_operator_page(tmp_path):
    client = TestClient(create_app(JobStore(tmp_path)))
    page = client.get("/")
    assert 'href="/static/workbench.css"' in page.text
    for name in ("workbench.css", "tokens.css", "base.css"):
        response = client.get(f"/static/{name}")
        assert response.status_code == 200
        assert "text/css" in response.headers["content-type"]
        assert len(response.content) > 100
    assert client.get("/static/../api.py").status_code == 404

from fastapi.testclient import TestClient

from rag_pipeline.api import app


def test_api_end_to_end(pipeline):
    app.state.pipeline = pipeline
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").status_code == 200

        files = [("files", ("faq.md", b"# FAQ\n\nThe office opens at 8am.", "text/markdown"))]
        r = client.post("/documents", files=files)
        assert r.status_code == 200 and r.json()[0]["chunks"] == 1

        assert client.get("/documents").json() == {"faq.md": 1}

        r = client.post("/query", json={"question": "When does the office open?"})
        assert r.status_code == 200
        assert r.json()["citations"][0]["source"] == "faq.md"

        r = client.post("/query/stream", json={"question": "When does the office open?"})
        assert "event: sources" in r.text and "event: done" in r.text

        # The `sources` filter must apply to streaming too.
        other = [("files", ("other.md", b"# Other\n\nThe office opens at 9am.", "text/markdown"))]
        client.post("/documents", files=other)
        r = client.post(
            "/query/stream",
            json={"question": "When does the office open?", "sources": ["other.md"]},
        )
        assert '"source": "other.md"' in r.text
        assert "faq.md" not in r.text


def test_rejects_unsupported_files(pipeline):
    app.state.pipeline = pipeline
    with TestClient(app) as client:
        r = client.post(
            "/documents", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]
        )
        assert r.status_code == 422

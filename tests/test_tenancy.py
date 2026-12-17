import pytest
from fastapi.testclient import TestClient

from rag_pipeline.api import app
from rag_pipeline.auth import Authenticator, RateLimiter, parse_api_keys
from rag_pipeline.loaders import load_bytes

A = {"Authorization": "Bearer key-acme"}
B = {"Authorization": "Bearer key-globex"}
DOC = b"# Policy\n\nThe office opens at 8am."


# ---------------------------------------------------------------- store / pipeline level


def test_tenants_cannot_retrieve_each_others_chunks(pipeline):
    pipeline.ingest(load_bytes(b"# Salaries\n\nThe CEO earns 500k.", "secret.md"), "acme")
    assert pipeline.retrieve("CEO salary", top_k=5, tenant="acme")
    assert pipeline.retrieve("CEO salary", top_k=5, tenant="globex") == []
    assert pipeline.retrieve("CEO salary", top_k=5) == []  # the default tenant sees nothing too


def test_same_filename_and_text_do_not_collide(pipeline):
    """Both tenants upload an identical file: neither overwrites or deletes the other's copy."""
    doc = load_bytes(DOC, "policy.md")
    pipeline.ingest(doc, "acme")
    pipeline.ingest(doc, "globex")
    assert pipeline.store.list_sources("acme") == {"policy.md": 1}
    assert pipeline.store.list_sources("globex") == {"policy.md": 1}

    pipeline.store.delete_document(doc.doc_id, "acme")
    assert pipeline.store.list_sources("acme") == {}
    assert pipeline.store.list_sources("globex") == {"policy.md": 1}


def test_reingest_only_replaces_own_chunks(pipeline):
    pipeline.ingest(load_bytes(b"# P\n\nLimit is 10.", "p.md"), "acme")
    pipeline.ingest(load_bytes(b"# P\n\nLimit is 99.", "p.md"), "globex")
    pipeline.ingest(load_bytes(b"# P\n\nLimit is 20.", "p.md"), "acme")
    assert "99" in pipeline.retrieve("limit", top_k=1, tenant="globex")[0].chunk.text
    assert "20" in pipeline.retrieve("limit", top_k=1, tenant="acme")[0].chunk.text


def test_source_filter_cannot_cross_tenants(pipeline):
    pipeline.ingest(load_bytes(DOC, "policy.md"), "acme")
    assert pipeline.retrieve("office", top_k=5, sources=["policy.md"], tenant="globex") == []


# ------------------------------------------------------------------------- auth helpers


def test_parse_api_keys():
    assert parse_api_keys("a:acme, b:globex") == {"a": "acme", "b": "globex"}
    assert parse_api_keys("") == {}


@pytest.mark.parametrize("raw", ["nokeyhere", "a:", ":acme", "a:x,a:y"])
def test_parse_api_keys_rejects_bad_input(raw):
    with pytest.raises(ValueError):
        parse_api_keys(raw)


def test_authenticator():
    auth = Authenticator({"k1": "acme"})
    assert auth.tenant_for("k1") == "acme"
    assert auth.tenant_for("nope") is None
    assert auth.tenant_for(None) is None
    assert Authenticator({}).tenant_for(None) == "default"  # open mode


def test_rate_limiter_window():
    now = [0.0]
    limiter = RateLimiter(2, clock=lambda: now[0])
    assert limiter.retry_after("t") is None
    assert limiter.retry_after("t") is None
    assert limiter.retry_after("t") is not None  # third request in the window
    assert limiter.retry_after("other") is None  # separate tenant, separate budget
    now[0] = 61
    assert limiter.retry_after("t") is None  # new window


def test_rate_limiter_disabled_at_zero():
    limiter = RateLimiter(0)
    assert all(limiter.retry_after("t") is None for _ in range(1000))


# ---------------------------------------------------------------------------- HTTP level


@pytest.fixture
def secured(pipeline):
    app.state.pipeline = pipeline
    app.state.auth = Authenticator({"key-acme": "acme", "key-globex": "globex"})
    app.state.limiter = RateLimiter(0)
    with TestClient(app) as client:
        yield client
    del app.state.auth, app.state.limiter


def _upload(client, headers, name="policy.md", data=DOC):
    return client.post(
        "/documents", files=[("files", (name, data, "text/markdown"))], headers=headers
    )


def test_requests_without_a_valid_key_are_rejected(secured):
    for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic abc"}):
        assert secured.get("/documents", headers=headers).status_code == 401
        assert secured.post("/query", json={"question": "x"}, headers=headers).status_code == 401
        assert _upload(secured, headers).status_code == 401
    assert secured.get("/documents", headers={}).headers["www-authenticate"] == "Bearer"


def test_health_probes_stay_unauthenticated(secured):
    assert secured.get("/healthz").status_code == 200
    assert secured.get("/readyz").status_code == 200


def test_http_isolation_between_tenants(secured):
    assert _upload(secured, A).status_code == 200

    assert secured.get("/documents", headers=A).json() == {"policy.md": 1}
    assert secured.get("/documents", headers=B).json() == {}

    q = {"question": "When does the office open?"}
    assert secured.post("/search", json=q, headers=A).json()["results"]
    assert secured.post("/search", json=q, headers=B).json()["results"] == []

    answer = secured.post("/query", json=q, headers=B).json()
    assert answer["retrieved"] == [] and answer["citations"] == []

    stream = secured.post("/query/stream", json=q, headers=B)
    assert "faq" not in stream.text and "policy.md" not in stream.text


def test_tenant_in_request_body_is_ignored(secured):
    _upload(secured, A)
    body = {"question": "When does the office open?", "tenant": "acme"}
    assert secured.post("/search", json=body, headers=B).json()["results"] == []


def test_deleting_by_another_tenant_does_nothing(secured):
    doc_id = _upload(secured, A).json()[0]["doc_id"]
    assert secured.delete(f"/documents/{doc_id}", headers=B).status_code == 204
    assert secured.get("/documents", headers=A).json() == {"policy.md": 1}
    assert secured.delete(f"/documents/{doc_id}", headers=A).status_code == 204
    assert secured.get("/documents", headers=A).json() == {}


def test_rate_limit_returns_429_with_retry_after(pipeline):
    app.state.pipeline = pipeline
    app.state.auth = Authenticator({"key-acme": "acme"})
    app.state.limiter = RateLimiter(2)
    try:
        with TestClient(app) as client:
            q = {"question": "anything"}
            assert client.post("/search", json=q, headers=A).status_code == 200
            assert client.post("/query", json=q, headers=A).status_code == 200
            r = client.post("/query", json=q, headers=A)
            assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
            assert client.get("/documents", headers=A).status_code == 200  # not rate limited
    finally:
        del app.state.auth, app.state.limiter

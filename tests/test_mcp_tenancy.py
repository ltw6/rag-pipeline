import anyio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp import Client

from rag_pipeline.loaders import load_bytes
from rag_pipeline.mcp_server import BearerTokenMiddleware, build_server


def _call(pipeline, tenant: str, tool: str, args: dict) -> str:
    async def run():
        async with Client(build_server(pipeline, tenant)) as client:
            result = await client.call_tool(tool, args)
            return "".join(b.text for b in result.content if b.type == "text")

    return anyio.run(run)


def test_mcp_server_only_sees_its_own_tenant(pipeline):
    pipeline.ingest(load_bytes(b"# A\n\nAcme opens at 8am.", "acme.md"), "acme")
    pipeline.ingest(load_bytes(b"# G\n\nGlobex opens at 9am.", "globex.md"), "globex")

    acme = _call(pipeline, "acme", "search_documents", {"question": "when does it open"})
    assert 'file="acme.md"' in acme and "globex.md" not in acme

    globex = _call(pipeline, "globex", "search_documents", {"question": "when does it open"})
    assert 'file="globex.md"' in globex and "acme.md" not in globex

    assert "acme.md" in _call(pipeline, "acme", "list_sources", {})
    assert "acme.md" not in _call(pipeline, "globex", "list_sources", {})


def test_mcp_ask_is_scoped_to_the_tenant(pipeline):
    pipeline.ingest(load_bytes(b"# A\n\nAcme opens at 8am.", "acme.md"), "acme")
    assert "couldn't find anything" in _call(
        pipeline, "globex", "ask_documents", {"question": "when"}
    )


def test_bearer_middleware_rejects_missing_or_wrong_credentials():
    app = FastAPI()

    @app.get("/mcp")
    def mcp():
        return {"ok": True}

    app.add_middleware(BearerTokenMiddleware, secret="s3cret-value")
    client = TestClient(app)

    assert client.get("/mcp").status_code == 401
    assert client.get("/mcp", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert client.get("/mcp", headers={"Authorization": "Basic s3cret-value"}).status_code == 401
    assert client.get("/mcp", headers={"Authorization": "Bearer s3cret-value"}).status_code == 200

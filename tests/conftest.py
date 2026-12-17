import os
import uuid
import pytest
import httpx
import app.vec as vec_mod
from app.cfg import env, uid_to_token
from app.db import init_db
from app.main import app as fastapi_app
from app.otel import setup_otel
from app.rag import index_knowledge

os.environ['LLM_MODE'] = 'mock'
env.llm_mode = 'mock'


@pytest.fixture(scope='session', autouse=True)
async def _seed_once():
    setup_otel()
    init_db()
    await index_knowledge(force=True)
    if vec_mod._qcli is not None:
        await vec_mod._qcli.close()
        vec_mod._qcli = None


@pytest.fixture(autouse=True)
async def _reset_qcli():
    # сбрасываем async-клиент qdrant между тестами, чтобы не падать на закрытом event loop
    vec_mod._qcli = None
    yield
    if vec_mod._qcli is not None:
        await vec_mod._qcli.close()
        vec_mod._qcli = None


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(transport=transport, base_url='http://testserver', timeout=30.0) as cli:
        yield cli


@pytest.fixture
async def ns(client: httpx.AsyncClient):
    name = f'test-{uuid.uuid4().hex[:8]}'
    r = await client.post('/internal/reset', params={'ns': name})
    assert r.status_code == 200
    yield name
    await client.post('/internal/reset', params={'ns': name})


def auth_h(user_id: str, ns_name: str, extra: dict | None = None) -> dict:
    h = {'Authorization': f'Bearer {uid_to_token(user_id)}', 'X-Test-Namespace': ns_name}
    if extra:
        h.update(extra)
    return h


def parse_sse(raw: str) -> list[tuple[str, dict]]:
    import json
    out = []
    ev = 'message'
    for line in raw.splitlines():
        if line.startswith('event: '):
            ev = line[7:].strip()
        elif line.startswith('data: '):
            out.append((ev, json.loads(line[6:])))
    return out

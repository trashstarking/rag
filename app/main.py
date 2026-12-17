import asyncio
import hashlib
import json
import uuid
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, Header, HTTPException, Request, Query
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from app.agent import AgentCtx, LoopGuardError, run_agent_stream
from app.cfg import env, load_run_cfg, token_identities
from app.db import (
    find_idem_request,
    get_pool,
    init_db,
    load_history,
    reset_ns,
    save_msg,
    save_request_row,
    set_fault,
)
from app.memory import delete_fact, list_active_facts, rebuild_memory_index, remember_fact, update_fact
from app.otel import setup_otel
from app.rag import index_knowledge
from app.tools_api import confirm_proposal, list_proposals
from app.vec import delete_ns_memory_vecs, get_qcli

_session_locks: dict[str, asyncio.Lock] = {}


def _get_lock(ns: str, session_id: str) -> asyncio.Lock:
    k = f'{ns}:{session_id}'
    if k not in _session_locks:
        _session_locks[k] = asyncio.Lock()
    return _session_locks[k]


def _auth(authorization: str | None) -> tuple[dict, str]:
    if not authorization or not authorization.startswith('Bearer '):
        raise HTTPException(status_code=401, detail='missing bearer token')
    tok = authorization.removeprefix('Bearer ').strip()
    ident = token_identities().get(tok)
    if not ident:
        raise HTTPException(status_code=401, detail='invalid token')
    return ident, tok


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ChatIn(BaseModel):
    session_id: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=8000)
    config_name: str | None = None


class MemIn(BaseModel):
    memory_key: str = Field(min_length=1, max_length=120)
    value: str = Field(min_length=1, max_length=2000)


class MemDelIn(BaseModel):
    memory_key: str = Field(min_length=1, max_length=120)


class ConfirmIn(BaseModel):
    idempotency_key: str | None = None


class FaultIn(BaseModel):
    ns: str
    fault_type: str
    remaining: int = 1


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_otel()
    init_db()
    yield


app = FastAPI(title='NimbusDesk Support Agent', lifespan=lifespan)


@app.get('/health')
async def health(check_llm: bool = Query(default=False)):
    pg_ok = False
    qdrant_ok = False
    domain_ok = False
    phoenix_ok = False

    try:
        with get_pool().connection() as conn:
            with conn.cursor() as cur:
                cur.execute('SELECT 1')
        pg_ok = True
    except Exception:
        pass

    try:
        await get_qcli().get_collections()
        qdrant_ok = True
    except Exception:
        pass

    async with httpx.AsyncClient(timeout=4.0) as cli:
        try:
            r = await cli.get(f"{env.domain_api_url.rstrip('/')}/health")
            domain_ok = r.status_code == 200
        except Exception:
            pass
        try:
            px_base = env.otel_endpoint.rsplit('/v1/traces', 1)[0]
            r = await cli.get(f"{px_base}/healthz")
            phoenix_ok = r.status_code == 200
        except Exception:
            pass

    llm_info = {'status': 'skipped'}
    if check_llm:
        if env.llm_mode == 'mock':
            llm_info = {'status': 'mock_ok', 'model': 'mock'}
        elif not env.llm_api_key or env.llm_api_key == 'replace_me':
            llm_info = {'status': 'missing_api_key', 'model': env.llm_model}
        else:
            try:
                ocli = AsyncOpenAI(api_key=env.llm_api_key, base_url=env.llm_base_url, timeout=15.0)
                resp = await ocli.chat.completions.create(
                    model=env.llm_model,
                    messages=[{'role': 'user', 'content': 'ping'}],
                    max_tokens=5,
                )
                llm_info = {'status': 'ok', 'model': env.llm_model, 'id': resp.id}
            except Exception as exc:
                llm_info = {'status': 'error', 'model': env.llm_model, 'detail': str(exc)}

    cfg = load_run_cfg()
    deps_ok = pg_ok and qdrant_ok and domain_ok
    return {
        'status': 'ok' if deps_ok else 'degraded',
        'config_name': cfg.name,
        'config_version': cfg.version,
        'dependencies': {
            'postgres': pg_ok,
            'qdrant': qdrant_ok,
            'domain_api': domain_ok,
            'phoenix': phoenix_ok,
        },
        'llm': llm_info,
    }


@app.post('/chat/stream')
async def chat_stream(
    body: ChatIn,
    request: Request,
    authorization: str | None = Header(default=None),
    idempotency_key: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    ident, tok = _auth(authorization)
    ns = x_test_namespace or 'prod'
    cfg = load_run_cfg(body.config_name)
    uid = ident['user_id']
    tid = ident['tenant_id']
    req_hash = hashlib.sha256(body.text.encode('utf-8')).hexdigest()

    if idempotency_key:
        prev = find_idem_request(ns, uid, body.session_id, idempotency_key)
        if prev:
            if prev['req_hash'] != req_hash:
                raise HTTPException(status_code=409, detail='idempotency_key_payload_mismatch')
            if prev['status'] == 'running':
                raise HTTPException(status_code=409, detail='request_in_progress')
            if prev['status'] == 'completed':
                async def replay_gen():
                    yield _sse('meta', {
                        'request_id': prev['request_id'],
                        'trace_id': prev['trace_id'],
                        'config_version': prev['config_version'],
                        'replayed': True,
                    })
                    yield _sse('delta', {'text': prev['response_text'] or ''})
                    yield _sse('done', {
                        'request_id': prev['request_id'],
                        'status': 'completed',
                        'response_text': prev['response_text'] or '',
                        'sources': json.loads(prev['sources_json'] or '[]'),
                        'replayed': True,
                    })
                return StreamingResponse(replay_gen(), media_type='text/event-stream')

    lock = _get_lock(ns, body.session_id)
    if lock.locked():
        # явный отказ для параллельного запроса в одном диалоге
        raise HTTPException(status_code=409, detail='dialogue_busy: concurrent request in same session')

    req_id = f'req-{uuid.uuid4().hex[:12]}'
    if idempotency_key:
        prev = find_idem_request(ns, uid, body.session_id, idempotency_key)
        if prev and prev['status'] in ('cancelled', 'failed'):
            req_id = prev['request_id']

    async def event_gen():
        await lock.acquire()
        base_row = {
            'request_id': req_id,
            'ns': ns,
            'session_id': body.session_id,
            'user_id': uid,
            'idem_key': idempotency_key,
            'req_hash': req_hash,
            'status': 'running',
            'config_name': cfg.name,
            'config_version': cfg.version,
            'prompt_version': cfg.prompt_version,
            'index_version': cfg.index_version,
            'response_text': None,
            'sources': [],
            'trace_id': None,
            'ttft_ms': None,
            'total_ms': None,
            'tokens_in': 0,
            'tokens_out': 0,
            'cost_usd': 0.0,
            'error': None,
        }
        save_request_row(base_row)
        history = load_history(ns, body.session_id, cfg.budget.max_history_msgs)
        save_msg(ns, body.session_id, uid, tid, 'user', body.text, request_id=req_id)

        ctx = AgentCtx(
            ns=ns,
            session_id=body.session_id,
            user_id=uid,
            tenant_id=tid,
            role=ident['role'],
            token=tok,
            cfg=cfg,
        )
        yield _sse('meta', {'request_id': req_id, 'config_version': cfg.version, 'replayed': False})

        try:
            done_ev = None
            async for ev in run_agent_stream(ctx, body.text, history, is_disconnected=request.is_disconnected):
                if ev['type'] == 'status':
                    yield _sse('status', ev)
                elif ev['type'] == 'delta':
                    yield _sse('delta', {'text': ev['text']})
                elif ev['type'] == 'done':
                    done_ev = ev

            if done_ev:
                save_msg(ns, body.session_id, uid, tid, 'assistant', done_ev['response_text'], request_id=req_id)
                base_row.update({
                    'status': 'completed',
                    'response_text': done_ev['response_text'],
                    'sources': done_ev['sources'],
                    'trace_id': done_ev['trace_id'],
                    'ttft_ms': done_ev['ttft_ms'],
                    'total_ms': done_ev['total_ms'],
                    'tokens_in': done_ev['tokens_in'],
                    'tokens_out': done_ev['tokens_out'],
                    'cost_usd': done_ev['cost_usd'],
                })
                save_request_row(base_row)
                yield _sse('done', {'request_id': req_id, 'status': 'completed', 'replayed': False, **done_ev})
        except asyncio.CancelledError:
            # незавершенный ответ не записываем в историю диалога
            base_row.update({'status': 'cancelled', 'error': 'client_disconnected'})
            save_request_row(base_row)
            yield _sse('error', {'request_id': req_id, 'status': 'cancelled', 'error': 'client_disconnected'})
        except LoopGuardError as exc:
            base_row.update({'status': 'failed', 'error': str(exc)})
            save_request_row(base_row)
            yield _sse('error', {'request_id': req_id, 'status': 'failed', 'error': str(exc)})
        except Exception as exc:
            base_row.update({'status': 'failed', 'error': str(exc)})
            save_request_row(base_row)
            yield _sse('error', {'request_id': req_id, 'status': 'failed', 'error': str(exc)})
        finally:
            if lock.locked():
                lock.release()

    return StreamingResponse(event_gen(), media_type='text/event-stream')


@app.post('/memory/remember')
async def api_remember(
    body: MemIn,
    authorization: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    ident, _ = _auth(authorization)
    return await remember_fact(x_test_namespace or 'prod', ident['user_id'], body.memory_key, body.value)


@app.post('/memory/update')
async def api_update_mem(
    body: MemIn,
    authorization: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    ident, _ = _auth(authorization)
    return await update_fact(x_test_namespace or 'prod', ident['user_id'], body.memory_key, body.value)


@app.post('/memory/delete')
async def api_delete_mem(
    body: MemDelIn,
    authorization: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    ident, _ = _auth(authorization)
    return await delete_fact(x_test_namespace or 'prod', ident['user_id'], body.memory_key)


@app.get('/memory')
def api_list_mem(
    authorization: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    ident, _ = _auth(authorization)
    return {'items': list_active_facts(x_test_namespace or 'prod', ident['user_id'])}


@app.post('/memory/rebuild')
async def api_rebuild_mem(x_test_namespace: str = Header(default='prod')):
    return await rebuild_memory_index(x_test_namespace or 'prod')


@app.get('/proposals')
def api_proposals(
    session_id: str = Query(...),
    authorization: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    ident, _ = _auth(authorization)
    return {'items': list_proposals(x_test_namespace or 'prod', session_id, ident['user_id'])}


@app.post('/proposals/{proposal_id}/confirm')
async def api_confirm_proposal(
    proposal_id: str,
    body: ConfirmIn | None = None,
    authorization: str | None = Header(default=None),
    idempotency_key: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    ident, tok = _auth(authorization)
    idem = idempotency_key or (body.idempotency_key if body else None)
    if not idem:
        raise HTTPException(status_code=400, detail='idempotency_key required')
    try:
        return await confirm_proposal(
            ns=x_test_namespace or 'prod',
            user_id=ident['user_id'],
            token=tok,
            proposal_id=proposal_id,
            idempotency_key=idem,
        )
    except ValueError as exc:
        msg = str(exc)
        code = 404 if msg == 'proposal_not_found' else 409
        raise HTTPException(status_code=code, detail=msg) from exc


@app.post('/internal/reset')
async def internal_reset(ns: str):
    if ns == 'prod':
        raise HTTPException(status_code=400, detail='cannot reset prod namespace')
    reset_ns(ns)
    await delete_ns_memory_vecs(ns)
    async with httpx.AsyncClient(timeout=5.0) as cli:
        r = await cli.post(f"{env.domain_api_url.rstrip('/')}/internal/seed", params={'ns': ns, 'reset': 'true'})
        r.raise_for_status()
    return {'status': 'ok', 'ns': ns}


@app.post('/internal/fault')
async def internal_fault(body: FaultIn):
    if body.fault_type in ('lost_write_response_once', 'domain_500_once'):
        async with httpx.AsyncClient(timeout=5.0) as cli:
            r = await cli.post(f"{env.domain_api_url.rstrip('/')}/internal/fault", json=body.model_dump())
            r.raise_for_status()
            return r.json()
    set_fault(body.ns, body.fault_type, body.remaining)
    return {'status': 'ok', 'ns': body.ns, 'fault_type': body.fault_type}


@app.post('/internal/reindex')
async def internal_reindex(docs: list[dict] | None = None):
    return await index_knowledge(docs=docs)

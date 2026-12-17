import hashlib
import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, Header, HTTPException, Request, Query
from pydantic import BaseModel, Field
from domain_service.cfg import token_to_uid
from domain_service.db import init_db, seed_ns, get_pool, next_ticket_id, consume_fault


class TicketIn(BaseModel):
    service_id: str = Field(pattern='^(upload|auth|search)$')
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=3, max_length=4000)
    priority: str = Field(default='P2', pattern='^(P1|P2|P3)$')
    idempotency_key: str | None = None


class FaultIn(BaseModel):
    ns: str
    fault_type: str
    remaining: int = 1


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    seed_ns('prod', reset_tickets=False)
    yield


api = FastAPI(title='NimbusDesk Domain API', lifespan=lifespan)


def auth_user(authorization: str | None) -> dict:
    if not authorization or not authorization.startswith('Bearer '):
        raise HTTPException(status_code=401, detail='missing bearer token')
    tok = authorization.removeprefix('Bearer ').strip()
    uid = token_to_uid().get(tok)
    if not uid:
        raise HTTPException(status_code=401, detail='invalid token')
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT user_id, tenant_id, role FROM domain_identities WHERE user_id = %s", (uid,))
            row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=401, detail='identity not found')
    return dict(row)


@api.get('/health')
def health():
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
    return {'status': 'ok'}


@api.get('/account')
def get_account(authorization: str | None = Header(default=None)):
    u = auth_user(authorization)
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM domain_accounts WHERE tenant_id = %s", (u['tenant_id'],))
            acc = cur.fetchone()
    if not acc:
        raise HTTPException(status_code=404, detail='account not found')
    return {**dict(acc), 'user_id': u['user_id'], 'role': u['role']}


@api.get('/service-status')
def get_service_status(
    service_id: str = Query(...),
    authorization: str | None = Header(default=None),
):
    if service_id not in {'upload', 'auth', 'search'}:
        raise HTTPException(status_code=422, detail='unknown service_id')
    u = auth_user(authorization)
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT region FROM domain_accounts WHERE tenant_id = %s", (u['tenant_id'],))
            acc = cur.fetchone()
            if not acc:
                raise HTTPException(status_code=404, detail='account not found')
            cur.execute(
                "SELECT * FROM domain_service_statuses WHERE service_id = %s AND region = %s",
                (service_id, acc['region']),
            )
            st = cur.fetchone()
    if not st:
        raise HTTPException(status_code=404, detail='status not found')
    return dict(st)


@api.get('/tickets/{ticket_id}')
def get_ticket(
    ticket_id: str,
    authorization: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    u = auth_user(authorization)
    ns = x_test_namespace or 'prod'
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status "
                "FROM domain_tickets WHERE ns = %s AND ticket_id = %s",
                (ns, ticket_id),
            )
            row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail='ticket not found')
    # доступ к чужой организации запрещен для всех ролей
    if row['tenant_id'] != u['tenant_id']:
        raise HTTPException(status_code=403, detail='forbidden: cross-tenant access')
    # обычный пользователь видит только свои обращения, оператор видит все обращения своей организации
    if u['role'] != 'operator' and row['user_id'] != u['user_id']:
        raise HTTPException(status_code=403, detail='forbidden: not ticket owner')
    return dict(row)


@api.get('/tickets')
def list_tickets(
    authorization: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    u = auth_user(authorization)
    ns = x_test_namespace or 'prod'
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            if u['role'] == 'operator':
                cur.execute(
                    "SELECT ticket_id, user_id, tenant_id, service_id, subject, priority, status "
                    "FROM domain_tickets WHERE ns = %s AND tenant_id = %s ORDER BY created_at",
                    (ns, u['tenant_id']),
                )
            else:
                cur.execute(
                    "SELECT ticket_id, user_id, tenant_id, service_id, subject, priority, status "
                    "FROM domain_tickets WHERE ns = %s AND user_id = %s ORDER BY created_at",
                    (ns, u['user_id']),
                )
            rows = [dict(r) for r in cur.fetchall()]
    return {'tickets': rows}


@api.post('/tickets')
def create_ticket(
    body: TicketIn,
    request: Request,
    authorization: str | None = Header(default=None),
    idempotency_key: str | None = Header(default=None),
    x_test_namespace: str = Header(default='prod'),
):
    u = auth_user(authorization)
    ns = x_test_namespace or 'prod'
    idem = idempotency_key or body.idempotency_key
    if not idem:
        raise HTTPException(status_code=400, detail='idempotency_key required')

    if consume_fault(ns, 'domain_500_once'):
        raise HTTPException(status_code=500, detail='simulated domain error')

    payload_obj = {
        'service_id': body.service_id,
        'subject': body.subject,
        'description': body.description,
        'priority': body.priority,
    }
    req_hash = hashlib.sha256(json.dumps(payload_obj, sort_keys=True).encode('utf-8')).hexdigest()

    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            # блокируем по ключу идемпотентности чтобы параллельный повтор не создал дубль
            cur.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f'{ns}:{u["user_id"]}:{idem}',))
            cur.execute(
                "SELECT req_hash, resp_json FROM domain_idempotency WHERE ns = %s AND user_id = %s AND idem_key = %s",
                (ns, u['user_id'], idem),
            )
            prev = cur.fetchone()
            if prev:
                if prev['req_hash'] != req_hash:
                    raise HTTPException(status_code=409, detail='idempotency key reused with different payload')
                res = json.loads(prev['resp_json'])
                res['replayed'] = True
                return res

            tid = next_ticket_id(cur, ns)
            cur.execute(
                """
                INSERT INTO domain_tickets (ns, ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'open')
                """,
                (ns, tid, u['user_id'], u['tenant_id'], body.service_id, body.subject, body.description, body.priority),
            )
            res = {
                'ticket_id': tid,
                'user_id': u['user_id'],
                'tenant_id': u['tenant_id'],
                'service_id': body.service_id,
                'subject': body.subject,
                'priority': body.priority,
                'status': 'open',
                'replayed': False,
            }
            cur.execute(
                """
                INSERT INTO domain_idempotency (ns, user_id, idem_key, req_hash, ticket_id, resp_json)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (ns, u['user_id'], idem, req_hash, tid, json.dumps(res, ensure_ascii=False)),
            )
        conn.commit()

    # имитация потери ответа уже после коммита в бд
    if consume_fault(ns, 'lost_write_response_once'):
        request.scope['_drop_conn'] = True
    return res


@api.post('/internal/seed')
def internal_seed(ns: str = 'prod', reset: bool = False):
    if reset and ns == 'prod':
        raise HTTPException(status_code=400, detail='cannot reset prod namespace')
    return seed_ns(ns, reset_tickets=reset)


@api.post('/internal/fault')
def internal_fault(body: FaultIn):
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO domain_faults (ns, fault_type, remaining)
                VALUES (%s, %s, %s)
                ON CONFLICT (ns, fault_type) DO UPDATE SET remaining = EXCLUDED.remaining
                """,
                (body.ns, body.fault_type, body.remaining),
            )
        conn.commit()
    return {'status': 'ok', 'ns': body.ns, 'fault_type': body.fault_type, 'remaining': body.remaining}


class FaultDropMiddleware:
    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        async def safe_send(msg):
            if scope.get('_drop_conn'):
                raise ConnectionResetError('simulated lost_write_response_once')
            await send(msg)

        await self.inner(scope, receive, safe_send)


app = FaultDropMiddleware(api)

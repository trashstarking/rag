import asyncio
import hashlib
import json
import uuid
from typing import Literal
import httpx
from pydantic import BaseModel, Field
from app.cfg import env
from app.db import get_pool


class TicketProposalIn(BaseModel):
    service_id: Literal['upload', 'auth', 'search']
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=3, max_length=2000)
    priority: Literal['P1', 'P2', 'P3'] = 'P2'


class DomainClient:
    def __init__(self, token: str, ns: str = 'prod', timeout_sec: float = 8.0, transport=None):
        self.token = token
        self.ns = ns
        self.timeout_sec = timeout_sec
        self.transport = transport

    def _headers(self, extra: dict | None = None) -> dict:
        h = {
            'Authorization': f'Bearer {self.token}',
            'X-Test-Namespace': self.ns,
        }
        if extra:
            h.update(extra)
        return h

    async def request(self, method: str, path: str, retries: int = 2, **kwargs) -> dict:
        base = env.domain_api_url.rstrip('/')
        headers = self._headers(kwargs.pop('headers', None))
        last_err: Exception | None = None
        async with httpx.AsyncClient(base_url=base, timeout=self.timeout_sec, transport=self.transport) as cli:
            for attempt in range(retries + 1):
                try:
                    resp = await cli.request(method, path, headers=headers, **kwargs)
                    if resp.status_code >= 500 and attempt < retries:
                        await asyncio.sleep(0.05 * (attempt + 1))
                        continue
                    if resp.status_code >= 400:
                        detail = resp.text
                        try:
                            detail = resp.json().get('detail', detail)
                        except Exception:
                            pass
                        raise ValueError(f'domain_api_{resp.status_code}: {detail}')
                    return resp.json()
                except (httpx.TransportError, ConnectionResetError) as exc:
                    last_err = exc
                    if attempt < retries:
                        await asyncio.sleep(0.05 * (attempt + 1))
                        continue
                    raise ConnectionError(f'domain_api_unreachable: {exc}') from exc
        raise ConnectionError(f'domain_api_failed: {last_err}')


def create_proposal(
    ns: str,
    session_id: str,
    user_id: str,
    tenant_id: str,
    data: TicketProposalIn,
) -> dict:
    pid = f'prop-{uuid.uuid4().hex[:10]}'
    body = data.model_dump()
    chash = hashlib.sha256(json.dumps(body, sort_keys=True).encode('utf-8')).hexdigest()

    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            # при подготовке нового или измененного предложения прошлые неподтвержденные сбрасываем
            cur.execute(
                """
                UPDATE app_proposals
                SET status = 'superseded'
                WHERE ns = %s AND session_id = %s AND user_id = %s AND status = 'pending'
                """,
                (ns, session_id, user_id),
            )
            cur.execute(
                """
                INSERT INTO app_proposals (
                    proposal_id, ns, session_id, user_id, tenant_id,
                    service_id, subject, description, priority, content_hash, status
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending')
                """,
                (
                    pid, ns, session_id, user_id, tenant_id,
                    data.service_id, data.subject, data.description, data.priority, chash,
                ),
            )
        conn.commit()
    return {
        'proposal_id': pid,
        'status': 'pending',
        'content_hash': chash,
        **body,
    }


def list_proposals(ns: str, session_id: str, user_id: str) -> list[dict]:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT proposal_id, service_id, subject, description, priority, status, ticket_id, created_at
                FROM app_proposals
                WHERE ns = %s AND session_id = %s AND user_id = %s
                ORDER BY created_at DESC
                """,
                (ns, session_id, user_id),
            )
            return [dict(r) for r in cur.fetchall()]


async def confirm_proposal(
    ns: str,
    user_id: str,
    token: str,
    proposal_id: str,
    idempotency_key: str,
    transport=None,
) -> dict:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM app_proposals
                WHERE ns = %s AND proposal_id = %s AND user_id = %s
                """,
                (ns, proposal_id, user_id),
            )
            prop = cur.fetchone()
    if not prop:
        raise ValueError('proposal_not_found')
    if prop['status'] == 'superseded':
        raise ValueError('proposal_superseded: предложение устарело после изменения, требуется новое подтверждение')
    if prop['status'] == 'cancelled':
        raise ValueError('proposal_cancelled')
    if prop['status'] == 'confirmed' and prop['ticket_id']:
        # повторное подтверждение того же предложения возвращает уже созданный тикет
        return {
            'proposal_id': proposal_id,
            'status': 'confirmed',
            'ticket_id': prop['ticket_id'],
            'replayed': True,
        }

    cli = DomainClient(token=token, ns=ns, transport=transport)
    res = await cli.request(
        'POST',
        '/tickets',
        retries=2,
        headers={'Idempotency-Key': idempotency_key},
        json={
            'service_id': prop['service_id'],
            'subject': prop['subject'],
            'description': prop['description'],
            'priority': prop['priority'],
        },
    )

    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE app_proposals
                SET status = 'confirmed', ticket_id = %s
                WHERE proposal_id = %s
                """,
                (res['ticket_id'], proposal_id),
            )
        conn.commit()

    return {
        'proposal_id': proposal_id,
        'status': 'confirmed',
        'ticket_id': res['ticket_id'],
        'replayed': bool(res.get('replayed', False)),
    }

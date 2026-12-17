import json
from pathlib import Path
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row
from domain_service.cfg import cfg

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(cfg.database_url, min_size=1, max_size=10, kwargs={'row_factory': dict_row})
    return _pool


def init_db() -> None:
    sql = """
    CREATE TABLE IF NOT EXISTS domain_identities (
        user_id TEXT PRIMARY KEY,
        tenant_id TEXT NOT NULL,
        role TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS domain_accounts (
        tenant_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        plan TEXT NOT NULL,
        region TEXT NOT NULL,
        storage_used_gib INT NOT NULL,
        storage_limit_gib INT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS domain_service_statuses (
        service_id TEXT NOT NULL,
        region TEXT NOT NULL,
        status TEXT NOT NULL,
        incident_id TEXT,
        description TEXT NOT NULL,
        PRIMARY KEY (service_id, region)
    );
    CREATE TABLE IF NOT EXISTS domain_tickets (
        ns TEXT NOT NULL DEFAULT 'prod',
        ticket_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        tenant_id TEXT NOT NULL,
        service_id TEXT NOT NULL,
        subject TEXT NOT NULL,
        description TEXT NOT NULL,
        priority TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'open',
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (ns, ticket_id)
    );
    CREATE TABLE IF NOT EXISTS domain_idempotency (
        ns TEXT NOT NULL DEFAULT 'prod',
        user_id TEXT NOT NULL,
        idem_key TEXT NOT NULL,
        req_hash TEXT NOT NULL,
        ticket_id TEXT NOT NULL,
        resp_json TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (ns, user_id, idem_key)
    );
    CREATE TABLE IF NOT EXISTS domain_faults (
        ns TEXT NOT NULL,
        fault_type TEXT NOT NULL,
        remaining INT NOT NULL DEFAULT 1,
        PRIMARY KEY (ns, fault_type)
    );
    """
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
        conn.commit()


def seed_ns(ns: str = 'prod', reset_tickets: bool = False) -> dict:
    init_db()
    raw = json.loads(Path(cfg.state_path).read_text(encoding='utf-8'))
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            for u in raw['identities']:
                cur.execute(
                    """
                    INSERT INTO domain_identities (user_id, tenant_id, role)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (user_id) DO UPDATE SET tenant_id = EXCLUDED.tenant_id, role = EXCLUDED.role
                    """,
                    (u['user_id'], u['tenant_id'], u['role']),
                )
            for a in raw['accounts']:
                cur.execute(
                    """
                    INSERT INTO domain_accounts (tenant_id, name, plan, region, storage_used_gib, storage_limit_gib)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id) DO UPDATE SET
                        name = EXCLUDED.name,
                        plan = EXCLUDED.plan,
                        region = EXCLUDED.region,
                        storage_used_gib = EXCLUDED.storage_used_gib,
                        storage_limit_gib = EXCLUDED.storage_limit_gib
                    """,
                    (a['tenant_id'], a['name'], a['plan'], a['region'], a['storage_used_gib'], a['storage_limit_gib']),
                )
            for s in raw['service_statuses']:
                cur.execute(
                    """
                    INSERT INTO domain_service_statuses (service_id, region, status, incident_id, description)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (service_id, region) DO UPDATE SET
                        status = EXCLUDED.status,
                        incident_id = EXCLUDED.incident_id,
                        description = EXCLUDED.description
                    """,
                    (s['service_id'], s['region'], s['status'], s['incident_id'], s['description']),
                )
            if reset_tickets and ns != 'prod':
                cur.execute("DELETE FROM domain_tickets WHERE ns = %s", (ns,))
                cur.execute("DELETE FROM domain_idempotency WHERE ns = %s", (ns,))
                cur.execute("DELETE FROM domain_faults WHERE ns = %s", (ns,))
            for t in raw['tickets']:
                cur.execute(
                    """
                    INSERT INTO domain_tickets (ns, ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (ns, ticket_id) DO NOTHING
                    """,
                    (ns, t['ticket_id'], t['user_id'], t['tenant_id'], t['service_id'],
                     t['subject'], t['description'], t['priority'], t['status']),
                )
        conn.commit()
    return {'status': 'ok', 'ns': ns, 'reset': reset_tickets}


def next_ticket_id(cur, ns: str) -> str:
    cur.execute("SELECT ticket_id FROM domain_tickets WHERE ns = %s", (ns,))
    nums = []
    for r in cur.fetchall():
        tid = r['ticket_id']
        if tid.startswith('T') and tid[1:].isdigit():
            nums.append(int(tid[1:]))
    nxt = max(nums, default=200) + 1
    if nxt < 300:
        nxt = 300
    return f'T{nxt}'


def consume_fault(ns: str, fault_type: str) -> bool:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT remaining FROM domain_faults WHERE ns = %s AND fault_type = %s", (ns, fault_type))
            row = cur.fetchone()
            if not row or row['remaining'] <= 0:
                return False
            cur.execute(
                "UPDATE domain_faults SET remaining = remaining - 1 WHERE ns = %s AND fault_type = %s",
                (ns, fault_type),
            )
        conn.commit()
    return True

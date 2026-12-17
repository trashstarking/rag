import json
from psycopg_pool import ConnectionPool
from psycopg.rows import dict_row
from app.cfg import env

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(env.database_url, min_size=1, max_size=20, kwargs={'row_factory': dict_row})
    return _pool


def init_db() -> None:
    sql = """
    CREATE TABLE IF NOT EXISTS app_sessions (
        ns TEXT NOT NULL DEFAULT 'prod',
        session_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        tenant_id TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (ns, session_id)
    );
    CREATE TABLE IF NOT EXISTS app_messages (
        id BIGSERIAL PRIMARY KEY,
        ns TEXT NOT NULL DEFAULT 'prod',
        session_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        request_id TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );
    CREATE INDEX IF NOT EXISTS idx_app_messages_sess ON app_messages (ns, session_id, id);

    CREATE TABLE IF NOT EXISTS app_requests (
        request_id TEXT PRIMARY KEY,
        ns TEXT NOT NULL DEFAULT 'prod',
        session_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        idem_key TEXT,
        req_hash TEXT,
        status TEXT NOT NULL,
        config_name TEXT NOT NULL,
        config_version TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        index_version TEXT NOT NULL,
        response_text TEXT,
        sources_json TEXT NOT NULL DEFAULT '[]',
        trace_id TEXT,
        ttft_ms DOUBLE PRECISION,
        total_ms DOUBLE PRECISION,
        tokens_in INT NOT NULL DEFAULT 0,
        tokens_out INT NOT NULL DEFAULT 0,
        cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );
    CREATE UNIQUE INDEX IF NOT EXISTS idx_app_req_idem
        ON app_requests (ns, user_id, session_id, idem_key)
        WHERE idem_key IS NOT NULL;

    CREATE TABLE IF NOT EXISTS app_memories (
        memory_id TEXT PRIMARY KEY,
        ns TEXT NOT NULL DEFAULT 'prod',
        user_id TEXT NOT NULL,
        memory_key TEXT NOT NULL,
        value TEXT NOT NULL,
        version INT NOT NULL DEFAULT 1,
        deleted BOOLEAN NOT NULL DEFAULT FALSE,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (ns, user_id, memory_key)
    );

    CREATE TABLE IF NOT EXISTS app_proposals (
        proposal_id TEXT PRIMARY KEY,
        ns TEXT NOT NULL DEFAULT 'prod',
        session_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        tenant_id TEXT NOT NULL,
        service_id TEXT NOT NULL,
        subject TEXT NOT NULL,
        description TEXT NOT NULL,
        priority TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        ticket_id TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    );

    CREATE TABLE IF NOT EXISTS app_docs (
        document_id TEXT NOT NULL,
        version INT NOT NULL,
        title TEXT NOT NULL,
        text TEXT NOT NULL,
        scope TEXT NOT NULL,
        tenant_id TEXT,
        status TEXT NOT NULL,
        source_kind TEXT NOT NULL,
        indexed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (document_id, version)
    );

    CREATE TABLE IF NOT EXISTS app_faults (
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


def reset_ns(ns: str) -> None:
    if ns == 'prod':
        raise ValueError('cannot reset prod namespace')
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            for tbl in ('app_messages', 'app_requests', 'app_sessions', 'app_memories', 'app_proposals', 'app_faults'):
                cur.execute(f"DELETE FROM {tbl} WHERE ns = %s", (ns,))
        conn.commit()


def set_fault(ns: str, fault_type: str, remaining: int = 1) -> None:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO app_faults (ns, fault_type, remaining)
                VALUES (%s, %s, %s)
                ON CONFLICT (ns, fault_type) DO UPDATE SET remaining = EXCLUDED.remaining
                """,
                (ns, fault_type, remaining),
            )
        conn.commit()


def consume_fault(ns: str, fault_type: str) -> bool:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT remaining FROM app_faults WHERE ns = %s AND fault_type = %s", (ns, fault_type))
            row = cur.fetchone()
            if not row or row['remaining'] <= 0:
                return False
            cur.execute(
                "UPDATE app_faults SET remaining = remaining - 1 WHERE ns = %s AND fault_type = %s",
                (ns, fault_type),
            )
        conn.commit()
    return True


def has_active_fault(ns: str, fault_type: str) -> bool:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT remaining FROM app_faults WHERE ns = %s AND fault_type = %s", (ns, fault_type))
            row = cur.fetchone()
            return bool(row and row['remaining'] > 0)


def save_msg(ns: str, session_id: str, user_id: str, tenant_id: str, role: str, content: str, request_id: str | None = None) -> None:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO app_sessions (ns, session_id, user_id, tenant_id)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (ns, session_id) DO NOTHING
                """,
                (ns, session_id, user_id, tenant_id),
            )
            cur.execute(
                """
                INSERT INTO app_messages (ns, session_id, user_id, role, content, request_id)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (ns, session_id, user_id, role, content, request_id),
            )
        conn.commit()


def load_history(ns: str, session_id: str, limit: int) -> list[dict]:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT role, content FROM app_messages
                WHERE ns = %s AND session_id = %s
                ORDER BY id DESC LIMIT %s
                """,
                (ns, session_id, limit),
            )
            rows = cur.fetchall()
    return [dict(r) for r in reversed(rows)]


def save_request_row(row: dict) -> None:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO app_requests (
                    request_id, ns, session_id, user_id, idem_key, req_hash, status,
                    config_name, config_version, prompt_version, index_version,
                    response_text, sources_json, trace_id, ttft_ms, total_ms,
                    tokens_in, tokens_out, cost_usd, error
                ) VALUES (
                    %(request_id)s, %(ns)s, %(session_id)s, %(user_id)s, %(idem_key)s, %(req_hash)s, %(status)s,
                    %(config_name)s, %(config_version)s, %(prompt_version)s, %(index_version)s,
                    %(response_text)s, %(sources_json)s, %(trace_id)s, %(ttft_ms)s, %(total_ms)s,
                    %(tokens_in)s, %(tokens_out)s, %(cost_usd)s, %(error)s
                )
                ON CONFLICT (request_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    response_text = EXCLUDED.response_text,
                    sources_json = EXCLUDED.sources_json,
                    trace_id = EXCLUDED.trace_id,
                    ttft_ms = EXCLUDED.ttft_ms,
                    total_ms = EXCLUDED.total_ms,
                    tokens_in = EXCLUDED.tokens_in,
                    tokens_out = EXCLUDED.tokens_out,
                    cost_usd = EXCLUDED.cost_usd,
                    error = EXCLUDED.error,
                    updated_at = now()
                """,
                {
                    **row,
                    'sources_json': json.dumps(row.get('sources', []), ensure_ascii=False),
                },
            )
        conn.commit()


def find_idem_request(ns: str, user_id: str, session_id: str, idem_key: str) -> dict | None:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM app_requests WHERE ns = %s AND user_id = %s AND session_id = %s AND idem_key = %s",
                (ns, user_id, session_id, idem_key),
            )
            row = cur.fetchone()
    return dict(row) if row else None

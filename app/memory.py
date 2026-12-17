import uuid
from app.db import get_pool, has_active_fault
from app.vec import upsert_memory_vec, delete_memory_vec, delete_ns_memory_vecs, search_memory_vec


def _mem_id(ns: str, user_id: str, key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f'{ns}:{user_id}:{key}'))


async def remember_fact(ns: str, user_id: str, key: str, value: str) -> dict:
    mid = _mem_id(ns, user_id, key)
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO app_memories (memory_id, ns, user_id, memory_key, value, version, deleted)
                VALUES (%s, %s, %s, %s, %s, 1, FALSE)
                ON CONFLICT (ns, user_id, memory_key) DO UPDATE SET
                    value = EXCLUDED.value,
                    version = app_memories.version + 1,
                    deleted = FALSE,
                    updated_at = now()
                RETURNING memory_id, version
                """,
                (mid, ns, user_id, key, value),
            )
            row = cur.fetchone()
        conn.commit()
    ver = int(row['version'])
    await upsert_memory_vec(ns, mid, user_id, key, value, ver)
    return {'memory_id': mid, 'user_id': user_id, 'memory_key': key, 'value': value, 'version': ver, 'deleted': False}


async def update_fact(ns: str, user_id: str, key: str, value: str) -> dict:
    return await remember_fact(ns, user_id, key, value)


async def delete_fact(ns: str, user_id: str, key: str) -> dict:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE app_memories
                SET deleted = TRUE, version = version + 1, updated_at = now()
                WHERE ns = %s AND user_id = %s AND memory_key = %s
                RETURNING memory_id, version
                """,
                (ns, user_id, key),
            )
            row = cur.fetchone()
        conn.commit()
    if not row:
        return {'deleted': False, 'memory_key': key}
    mid = row['memory_id']
    # при активном сбое отставания индекса специально оставляем старую точку в qdrant
    if not has_active_fault(ns, 'stale_vector_memory'):
        await delete_memory_vec(ns, mid)
    return {'deleted': True, 'memory_id': mid, 'memory_key': key, 'version': int(row['version'])}


def list_active_facts(ns: str, user_id: str) -> list[dict]:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT memory_id, memory_key, value, version, updated_at
                FROM app_memories
                WHERE ns = %s AND user_id = %s AND deleted = FALSE
                ORDER BY updated_at DESC
                """,
                (ns, user_id),
            )
            return [dict(r) for r in cur.fetchall()]


async def get_relevant_memories(ns: str, user_id: str, query: str, top_k: int = 4) -> dict:
    stale_filtered = 0
    qdrant_fallback = False
    try:
        vec_hits = await search_memory_vec(ns, user_id, query, top_k=max(top_k * 2, 6))
    except ConnectionError:
        vec_hits = []
        qdrant_fallback = True

    if qdrant_fallback:
        rows = list_active_facts(ns, user_id)[:top_k]
        return {'items': rows, 'stale_filtered': 0, 'qdrant_fallback': True}

    if not vec_hits:
        return {'items': [], 'stale_filtered': 0, 'qdrant_fallback': False}

    mids = [h['memory_id'] for h in vec_hits if 'memory_id' in h]
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT memory_id, user_id, memory_key, value, version, deleted
                FROM app_memories
                WHERE ns = %s AND user_id = %s AND memory_id = ANY(%s)
                """,
                (ns, user_id, mids),
            )
            pg_map = {r['memory_id']: dict(r) for r in cur.fetchall()}

    fresh = []
    seen = set()
    for h in vec_hits:
        mid = h.get('memory_id')
        if not mid or mid in seen:
            continue
        pg_row = pg_map.get(mid)
        # источник истины это postgres: удаленные или устаревшие по версии записи отсеиваем
        if not pg_row or pg_row['deleted'] or int(pg_row['version']) != int(h.get('version', -1)):
            stale_filtered += 1
            continue
        seen.add(mid)
        fresh.append({
            'memory_id': mid,
            'memory_key': pg_row['memory_key'],
            'value': pg_row['value'],
            'version': int(pg_row['version']),
            'score': h.get('score', 0.0),
        })
        if len(fresh) >= top_k:
            break

    return {'items': fresh, 'stale_filtered': stale_filtered, 'qdrant_fallback': False}


async def rebuild_memory_index(ns: str = 'prod') -> dict:
    await delete_ns_memory_vecs(ns)
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT memory_id, user_id, memory_key, value, version FROM app_memories WHERE ns = %s AND deleted = FALSE",
                (ns,),
            )
            rows = [dict(r) for r in cur.fetchall()]
    for r in rows:
        await upsert_memory_vec(ns, r['memory_id'], r['user_id'], r['memory_key'], r['value'], int(r['version']))
    return {'rebuilt_count': len(rows), 'ns': ns}

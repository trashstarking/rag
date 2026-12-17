import uuid
from qdrant_client import AsyncQdrantClient, models
from app.cfg import env
from app.db import consume_fault
from app.embed import embed_texts, embed_one, sparse_bm25_vec

KB_COL = 'kb_chunks'
MEM_COL = 'user_memories'

_qcli: AsyncQdrantClient | None = None


def get_qcli() -> AsyncQdrantClient:
    global _qcli
    if _qcli is None:
        _qcli = AsyncQdrantClient(url=env.qdrant_url, timeout=10.0)
    return _qcli


def _pt_id(seed_str: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, seed_str))


async def _dim_matches(qc: AsyncQdrantClient, col: str) -> bool:
    info = await qc.get_collection(col)
    vecs = info.config.params.vectors
    if isinstance(vecs, dict) and 'dense' in vecs:
        return vecs['dense'].size == env.embed_dim
    return False


async def ensure_collections() -> None:
    qc = get_qcli()
    if await qc.collection_exists(KB_COL) and not await _dim_matches(qc, KB_COL):
        await qc.delete_collection(KB_COL)
    if not await qc.collection_exists(KB_COL):
        await qc.create_collection(
            collection_name=KB_COL,
            vectors_config={'dense': models.VectorParams(size=env.embed_dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={'bm25': models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
    if await qc.collection_exists(MEM_COL) and not await _dim_matches(qc, MEM_COL):
        await qc.delete_collection(MEM_COL)
    if not await qc.collection_exists(MEM_COL):
        await qc.create_collection(
            collection_name=MEM_COL,
            vectors_config={'dense': models.VectorParams(size=env.embed_dim, distance=models.Distance.COSINE)},
        )


async def kb_points_count() -> int:
    qc = get_qcli()
    if not await qc.collection_exists(KB_COL):
        return 0
    return int((await qc.get_collection(KB_COL)).points_count or 0)


async def upsert_kb_chunks(chunks: list[dict]) -> None:
    if not chunks:
        return
    await ensure_collections()
    vecs = await embed_texts([c['embed_text'] for c in chunks])
    pts = []
    for c, v in zip(chunks, vecs):
        pid = _pt_id(f"{c['document_id']}:{c['version']}:{c['chunk_id']}")
        pts.append(
            models.PointStruct(
                id=pid,
                vector={'dense': v, 'bm25': sparse_bm25_vec(c['embed_text'])},
                payload={
                    'document_id': c['document_id'],
                    'version': c['version'],
                    'chunk_id': c['chunk_id'],
                    'title': c['title'],
                    'text': c['text'],
                    'scope': c['scope'],
                    'tenant_id': c['tenant_id'],
                    'status': c['status'],
                    'source_kind': c['source_kind'],
                },
            )
        )
    await get_qcli().upsert(collection_name=KB_COL, points=pts)


async def mark_kb_obsolete(document_id: str, keep_version: int) -> None:
    qc = get_qcli()
    if not await qc.collection_exists(KB_COL):
        return
    flt = models.Filter(
        must=[models.FieldCondition(key='document_id', match=models.MatchValue(value=document_id))],
        must_not=[models.FieldCondition(key='version', match=models.MatchValue(value=keep_version))],
    )
    await qc.set_payload(collection_name=KB_COL, payload={'status': 'obsolete'}, points=flt)


async def search_kb(
    query: str,
    tenant_id: str,
    role: str,
    mode: str = 'dense',
    top_k: int = 4,
    prefetch_k: int = 8,
    score_threshold: float = 0.25,
    ns: str = 'prod',
) -> list[dict]:
    if consume_fault(ns, 'qdrant_down'):
        raise ConnectionError('simulated qdrant unavailable')

    # доступные scope: public всем, tenant только своей организации, operator только роли operator своей орг
    scope_conds = [models.FieldCondition(key='scope', match=models.MatchValue(value='public'))]
    scope_conds.append(
        models.Filter(
            must=[
                models.FieldCondition(key='scope', match=models.MatchValue(value='tenant')),
                models.FieldCondition(key='tenant_id', match=models.MatchValue(value=tenant_id)),
            ]
        )
    )
    if role == 'operator':
        scope_conds.append(
            models.Filter(
                must=[
                    models.FieldCondition(key='scope', match=models.MatchValue(value='operator')),
                    models.FieldCondition(key='tenant_id', match=models.MatchValue(value=tenant_id)),
                ]
            )
        )

    flt = models.Filter(
        must=[models.FieldCondition(key='status', match=models.MatchValue(value='current'))],
        should=scope_conds,
        min_should=models.MinShould(conditions=scope_conds, min_count=1),
    )

    q_dense = await embed_one(query)
    qc = get_qcli()
    if mode == 'hybrid':
        q_sparse = sparse_bm25_vec(query)
        res = await qc.query_points(
            collection_name=KB_COL,
            prefetch=[
                models.Prefetch(query=q_dense, using='dense', filter=flt, limit=prefetch_k),
                models.Prefetch(query=q_sparse, using='bm25', filter=flt, limit=prefetch_k),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
    else:
        res = await qc.query_points(
            collection_name=KB_COL,
            query=q_dense,
            using='dense',
            query_filter=flt,
            limit=top_k,
            score_threshold=score_threshold if env.llm_mode != 'mock' else 0.0,
            with_payload=True,
        )

    out = []
    for pt in res.points:
        pl = dict(pt.payload or {})
        pl['score'] = float(pt.score)
        out.append(pl)
    return out


async def upsert_memory_vec(ns: str, memory_id: str, user_id: str, memory_key: str, value: str, version: int) -> None:
    await ensure_collections()
    vec = await embed_one(f'{memory_key}: {value}', is_query=False)
    pid = _pt_id(f'{ns}:{memory_id}')
    await get_qcli().upsert(
        collection_name=MEM_COL,
        points=[
            models.PointStruct(
                id=pid,
                vector={'dense': vec},
                payload={
                    'ns': ns,
                    'memory_id': memory_id,
                    'user_id': user_id,
                    'memory_key': memory_key,
                    'value': value,
                    'version': version,
                },
            )
        ],
    )


async def delete_memory_vec(ns: str, memory_id: str) -> None:
    qc = get_qcli()
    if not await qc.collection_exists(MEM_COL):
        return
    await qc.delete(collection_name=MEM_COL, points_selector=models.PointIdsList(points=[_pt_id(f'{ns}:{memory_id}')]))


async def delete_ns_memory_vecs(ns: str) -> None:
    qc = get_qcli()
    if not await qc.collection_exists(MEM_COL):
        return
    await qc.delete(
        collection_name=MEM_COL,
        points_selector=models.FilterSelector(
            filter=models.Filter(must=[models.FieldCondition(key='ns', match=models.MatchValue(value=ns))])
        ),
    )


async def search_memory_vec(ns: str, user_id: str, query: str, top_k: int = 4) -> list[dict]:
    if consume_fault(ns, 'qdrant_down'):
        raise ConnectionError('simulated qdrant unavailable')
    qc = get_qcli()
    if not await qc.collection_exists(MEM_COL):
        return []
    vec = await embed_one(query)
    flt = models.Filter(
        must=[
            models.FieldCondition(key='ns', match=models.MatchValue(value=ns)),
            models.FieldCondition(key='user_id', match=models.MatchValue(value=user_id)),
        ]
    )
    res = await qc.query_points(
        collection_name=MEM_COL,
        query=vec,
        using='dense',
        query_filter=flt,
        limit=top_k,
        with_payload=True,
    )
    return [{**(pt.payload or {}), 'score': float(pt.score)} for pt in res.points]

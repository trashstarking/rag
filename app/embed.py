import asyncio
import hashlib
import math
import re
from openai import AsyncOpenAI
from qdrant_client import models
from app.cfg import env

_cli: AsyncOpenAI | None = None
_local_emb = None
_tok_re = re.compile(r'[0-9a-zA-Zа-яА-ЯёЁ_-]{2,}')


def _get_cli() -> AsyncOpenAI:
    global _cli
    if _cli is None:
        _cli = AsyncOpenAI(api_key=env.llm_api_key or 'mock-key', base_url=env.llm_base_url, timeout=30.0)
    return _cli


def _get_local_emb():
    global _local_emb
    if _local_emb is None:
        from fastembed import TextEmbedding
        _local_emb = TextEmbedding(model_name=env.embed_model)
    return _local_emb


def mock_vec(text: str, dim: int = 384) -> list[float]:
    v = [0.0] * dim
    toks = _tok_re.findall(text.lower())
    if not toks:
        v[0] = 1.0
        return v
    for t in toks:
        for sub in (t, t[:4], t[:3]):
            h = int.from_bytes(hashlib.blake2b(sub.encode('utf-8'), digest_size=4).digest(), 'little')
            idx = h % dim
            sign = 1.0 if (h & 1) == 0 else -1.0
            v[idx] += sign
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def sparse_bm25_vec(text: str) -> models.SparseVector:
    toks = _tok_re.findall(text.lower())
    counts: dict[int, float] = {}
    for t in toks:
        # учитываем само слово и основу из первых 5 символов для падежей
        forms = [(t, 1.0)]
        if len(t) >= 6:
            forms.append((t[:5], 0.6))
        for form, w in forms:
            idx = int.from_bytes(hashlib.blake2b(form.encode('utf-8'), digest_size=4).digest(), 'little') & 0x7FFFFFFF
            counts[idx] = counts.get(idx, 0.0) + w
    if not counts:
        return models.SparseVector(indices=[0], values=[1.0])
    items = sorted(counts.items())
    return models.SparseVector(indices=[k for k, _ in items], values=[v for _, v in items])


def _local_embed_sync(texts: list[str]) -> list[list[float]]:
    model = _get_local_emb()
    return [v.tolist() for v in model.embed(texts)]


async def embed_texts(texts: list[str], is_query: bool = False) -> list[list[float]]:
    if env.llm_mode == 'mock':
        return [mock_vec(t, env.embed_dim) for t in texts]
    if env.embed_mode == 'local':
        prep = texts
        if 'e5' in env.embed_model.lower():
            pref = 'query: ' if is_query else 'passage: '
            prep = [pref + t for t in texts]
        return await asyncio.to_thread(_local_embed_sync, prep)
    resp = await _get_cli().embeddings.create(model=env.embed_model, input=texts)
    return [d.embedding for d in resp.data]


async def embed_one(text: str, is_query: bool = True) -> list[float]:
    return (await embed_texts([text], is_query=is_query))[0]

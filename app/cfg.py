import os
from pathlib import Path
from typing import Any
import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings

ROOT = Path(__file__).resolve().parents[1]


class LlmCfg(BaseModel):
    temperature: float = 0.1
    max_output_tokens: int = 900
    timeout_sec: int = 45
    max_retries: int = 2
    price_input_per_1m_usd: float = 0.0
    price_output_per_1m_usd: float = 0.0


class RagCfg(BaseModel):
    search_mode: str = 'dense'
    top_k: int = 4
    prefetch_k: int = 8
    chunk_size: int = 600
    chunk_overlap: int = 80
    score_threshold: float = 0.25


class MemCfg(BaseModel):
    top_k: int = 4
    score_threshold: float = 0.20


class BudgetCfg(BaseModel):
    max_steps: int = 6
    max_tool_calls: int = 5
    max_repeat_tool_calls: int = 2
    max_request_sec: int = 90
    max_context_chars: int = 14000
    max_history_msgs: int = 8


class RunCfg(BaseModel):
    name: str
    version: str
    prompt_version: str
    index_version: str
    llm: LlmCfg
    rag: RagCfg
    memory: MemCfg
    budget: BudgetCfg


class EnvSettings(BaseSettings):
    config_name: str = 'baseline'
    llm_mode: str = 'live'
    llm_api_key: str = ''
    llm_base_url: str = 'https://foundation-models.api.cloud.ru/v1'
    llm_model: str = 'GigaChat/GigaChat-4-708B-A41'
    embed_mode: str = 'local'
    embed_model: str = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
    embed_dim: int = 384
    database_url: str = 'postgresql://nimbus:nimbus_pass@postgres:5432/nimbus'
    qdrant_url: str = 'http://qdrant:6333'
    domain_api_url: str = 'http://domain-api:8001'
    otel_endpoint: str = 'http://phoenix:6006/v1/traces'
    judge_model: str = 'GigaChat/GigaChat-4-708B-A41'
    token_alice: str = 'tok-alice-aurora-01'
    token_anton: str = 'tok-anton-aurora-02'
    token_olga: str = 'tok-olga-aurora-op'
    token_boris: str = 'tok-boris-borealis-01'


env = EnvSettings()

_cfg_cache: dict[str, RunCfg] = {}


def load_run_cfg(name: str | None = None) -> RunCfg:
    target = name or env.config_name or 'baseline'
    if target not in _cfg_cache:
        p = ROOT / 'configs' / f'{target}.yaml'
        if not p.exists():
            raise ValueError(f'unknown config: {target}')
        raw: dict[str, Any] = yaml.safe_load(p.read_text(encoding='utf-8'))
        _cfg_cache[target] = RunCfg(name=target, **raw)
    return _cfg_cache[target]


def token_identities() -> dict[str, dict[str, str]]:
    return {
        env.token_alice: {'user_id': 'alice', 'tenant_id': 'aurora', 'role': 'user'},
        env.token_anton: {'user_id': 'anton', 'tenant_id': 'aurora', 'role': 'user'},
        env.token_olga: {'user_id': 'olga', 'tenant_id': 'aurora', 'role': 'operator'},
        env.token_boris: {'user_id': 'boris', 'tenant_id': 'borealis', 'role': 'user'},
    }


def uid_to_token(uid: str) -> str:
    m = {
        'alice': env.token_alice,
        'anton': env.token_anton,
        'olga': env.token_olga,
        'boris': env.token_boris,
    }
    if uid not in m:
        raise ValueError(f'unknown user_id: {uid}')
    return m[uid]

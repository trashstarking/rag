import os
from pathlib import Path
from pydantic_settings import BaseSettings


class DomainSettings(BaseSettings):
    database_url: str = 'postgresql://nimbus:nimbus_pass@postgres:5432/nimbus'
    state_path: str = str(Path(__file__).resolve().parents[1] / 'data' / 'service_state.json')
    token_alice: str = 'tok-alice-aurora-01'
    token_anton: str = 'tok-anton-aurora-02'
    token_olga: str = 'tok-olga-aurora-op'
    token_boris: str = 'tok-boris-borealis-01'


cfg = DomainSettings()


def token_to_uid() -> dict[str, str]:
    return {
        cfg.token_alice: 'alice',
        cfg.token_anton: 'anton',
        cfg.token_olga: 'olga',
        cfg.token_boris: 'boris',
    }

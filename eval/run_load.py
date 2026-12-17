import argparse
import asyncio
import json
import math
import time
import uuid
import httpx
from app.cfg import ROOT, env, load_run_cfg, uid_to_token

MIX = [
    ('alice', 'Сколько дней хранится корзина на Team?'),
    ('alice', 'Какой у моей организации сейчас тариф?'),
    ('boris', 'На какой срок наша организация может открыть публичную ссылку?'),
    ('olga', 'Покажи статус T101.'),
    ('alice', 'Есть ли сейчас проблема с загрузкой у нас?'),
    ('alice', 'В какой стране расположен каждый физический диск NimbusDesk?'),
]


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return round(s[idx], 2)


async def one_req(cli: httpx.AsyncClient, idx: int, ns: str, config_name: str) -> dict:
    uid, text = MIX[idx % len(MIX)]
    tok = uid_to_token(uid)
    sid = f'load-{idx}-{uuid.uuid4().hex[:6]}'
    t0 = time.perf_counter()
    try:
        done = {}
        err = None
        async with cli.stream(
            'POST',
            '/chat/stream',
            headers={'Authorization': f'Bearer {tok}', 'X-Test-Namespace': ns},
            json={'session_id': sid, 'text': text, 'config_name': config_name},
            timeout=120.0,
        ) as resp:
            if resp.status_code != 200:
                return {'ok': False, 'status': resp.status_code, 'total_ms': round((time.perf_counter() - t0) * 1000, 2)}
            ev = 'message'
            async for line in resp.aiter_lines():
                if not line:
                    continue
                if line.startswith('event: '):
                    ev = line[7:].strip()
                elif line.startswith('data: '):
                    d = json.loads(line[6:])
                    if ev == 'done':
                        done = d
                    elif ev == 'error':
                        err = d
        if err and not done:
            return {'ok': False, 'error': err, 'total_ms': round((time.perf_counter() - t0) * 1000, 2)}
        return {
            'ok': True,
            'ttft_ms': done.get('ttft_ms'),
            'total_ms': done.get('total_ms', round((time.perf_counter() - t0) * 1000, 2)),
            'tokens_in': done.get('tokens_in', 0),
            'tokens_out': done.get('tokens_out', 0),
            'cost_usd': done.get('cost_usd', 0.0),
        }
    except Exception as exc:
        return {'ok': False, 'error': str(exc), 'total_ms': round((time.perf_counter() - t0) * 1000, 2)}


async def run_level(cli: httpx.AsyncClient, conc: int, n_reqs: int, ns: str, config_name: str) -> dict:
    sem = asyncio.Semaphore(conc)

    async def bound(i: int):
        async with sem:
            return await one_req(cli, i, ns, config_name)

    t0 = time.perf_counter()
    rows = await asyncio.gather(*(bound(i) for i in range(n_reqs)))
    wall_s = max(0.001, time.perf_counter() - t0)
    ok_rows = [r for r in rows if r['ok']]
    ttfts = [r['ttft_ms'] for r in ok_rows if r.get('ttft_ms') is not None]
    totals = [r['total_ms'] for r in ok_rows]
    return {
        'concurrency': conc,
        'requests': n_reqs,
        'ok': len(ok_rows),
        'errors': n_reqs - len(ok_rows),
        'ttft_p50_ms': pct(ttfts, 50),
        'ttft_p95_ms': pct(ttfts, 95),
        'total_p50_ms': pct(totals, 50),
        'total_p95_ms': pct(totals, 95),
        'rps': round(n_reqs / wall_s, 3),
        'tokens_in': sum(r.get('tokens_in', 0) for r in ok_rows),
        'tokens_out': sum(r.get('tokens_out', 0) for r in ok_rows),
        'cost_usd': round(sum(r.get('cost_usd', 0.0) for r in ok_rows), 6),
        'note': 'при n=30 оценка p95 имеет повышенную дисперсию',
        'samples': rows,
    }


async def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=env.config_name)
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--requests', type=int, default=30)
    p.add_argument('--all-levels', action='store_true')
    p.add_argument('--url', default='http://127.0.0.1:8000')
    args = p.parse_args()

    cfg = load_run_cfg(args.config)
    ns = f'load-{args.config}-{uuid.uuid4().hex[:6]}'
    levels = [1, 4, 8] if args.all_levels else [args.concurrency]

    async with httpx.AsyncClient(base_url=args.url) as cli:
        await cli.post('/internal/reset', params={'ns': ns})
        # прогрев 3 запроса перед замерами
        for i in range(3):
            await one_req(cli, i, ns, args.config)

        out = []
        for c in levels:
            res = await run_level(cli, c, args.requests, ns, args.config)
            out.append(res)
            print(f"conc={c} ok={res['ok']}/{res['requests']} ttft_p50={res['ttft_p50_ms']} p95={res['ttft_p95_ms']} rps={res['rps']}")
        await cli.post('/internal/reset', params={'ns': ns})

    out_dir = ROOT / 'artifacts'
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = 'all' if args.all_levels else f'c{args.concurrency}'
    out_path = out_dir / f'load_{cfg.name}_{tag}.json'
    out_path.write_text(json.dumps({'config': cfg.name, 'version': cfg.version, 'levels': out}, indent=2, ensure_ascii=False), encoding='utf-8')
    print('saved:', out_path)


if __name__ == '__main__':
    asyncio.run(main())

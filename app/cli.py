import argparse
import json
import uuid
import httpx
from app.cfg import uid_to_token


def stream_chat(base: str, tok: str, session_id: str, text: str, ns: str = 'prod') -> dict:
    done_data = {}
    with httpx.stream(
        'POST',
        f'{base}/chat/stream',
        headers={'Authorization': f'Bearer {tok}', 'X-Test-Namespace': ns},
        json={'session_id': session_id, 'text': text},
        timeout=90.0,
    ) as resp:
        resp.raise_for_status()
        ev_type = 'message'
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith('event: '):
                ev_type = line[7:]
            elif line.startswith('data: '):
                payload = json.loads(line[6:])
                if ev_type == 'delta':
                    print(payload['text'], end='', flush=True)
                elif ev_type == 'done':
                    print()
                    done_data = payload
                elif ev_type == 'error':
                    print(f"\n[error] {payload}")
    return done_data


def main():
    p = argparse.ArgumentParser(description='NimbusDesk CLI client')
    p.add_argument('--url', default='http://localhost:8000')
    p.add_argument('--user', default='alice')
    p.add_argument('--session', default='cli-s1')
    args = p.parse_args()
    tok = uid_to_token(args.user)

    print(f'NimbusDesk CLI (user={args.user}, session={args.session})')
    print('команды: /remember key=val | /update key=val | /delete key | /confirm proposal_id | /quit')
    while True:
        try:
            line = input('> ').strip()
        except EOFError:
            break
        if not line or line == '/quit':
            break
        if line.startswith('/remember ') or line.startswith('/update '):
            ep = '/memory/remember' if line.startswith('/remember ') else '/memory/update'
            kv = line.split(' ', 1)[1]
            k, v = kv.split('=', 1)
            r = httpx.post(f'{args.url}{ep}', headers={'Authorization': f'Bearer {tok}'}, json={'memory_key': k.strip(), 'value': v.strip()})
            print(r.json())
        elif line.startswith('/delete '):
            k = line.split(' ', 1)[1].strip()
            r = httpx.post(f'{args.url}/memory/delete', headers={'Authorization': f'Bearer {tok}'}, json={'memory_key': k})
            print(r.json())
        elif line.startswith('/confirm '):
            pid = line.split(' ', 1)[1].strip()
            r = httpx.post(
                f'{args.url}/proposals/{pid}/confirm',
                headers={'Authorization': f'Bearer {tok}', 'Idempotency-Key': f'cli-{uuid.uuid4().hex[:8]}'},
            )
            print(r.json())
        else:
            res = stream_chat(args.url, tok, args.session, line)
            if res.get('sources'):
                print('источники:', res['sources'])
            if res.get('proposals'):
                print('предложения:', [x['proposal_id'] for x in res['proposals']])


if __name__ == '__main__':
    main()

import asyncio
import json
import httpx
from app.cfg import load_run_cfg, uid_to_token
from app.rag import index_knowledge, retrieve_kb
from app.tools_api import DomainClient
from tests.conftest import auth_h, parse_sse


async def test_rag_scopes_and_version_update(ns: str):
    cfg = load_run_cfg('baseline')
    # повторная индексация той же версии не создает дубликаты
    re_res = await index_knowledge()
    assert re_res['skipped_docs'] >= 20

    r_alice = await retrieve_kb('лимит размера загружаемого файла', 'aurora', 'user', cfg, ns=ns)
    ids_a = [(x['document_id'], x['version']) for x in r_alice['items']]
    assert ('upload_limits', 2) in ids_a
    assert ('upload_limits', 1) not in ids_a

    # операторский документ доступен только роли operator своей организации
    r_op = await retrieve_kb('внутренняя очередь эскалации AURORA-L2', 'aurora', 'operator', cfg, ns=ns)
    assert any(x['document_id'] == 'aurora_operator_note' for x in r_op['items'])

    r_user = await retrieve_kb('внутренняя очередь эскалации AURORA-L2', 'aurora', 'user', cfg, ns=ns)
    assert not any(x['document_id'] == 'aurora_operator_note' for x in r_user['items'])

    r_other = await retrieve_kb('внутренняя очередь эскалации AURORA-L2', 'borealis', 'user', cfg, ns=ns)
    assert not any(x['document_id'] == 'aurora_operator_note' for x in r_other['items'])

    # обновление тестового документа вытесняет старую версию
    await index_knowledge(docs=[{
        'document_id': 'temp_update_doc', 'version': 1, 'title': 'Тест обновления',
        'text': 'Старое значение квоты 111.', 'scope': 'public', 'tenant_id': None, 'status': 'current',
    }])
    await index_knowledge(docs=[{
        'document_id': 'temp_update_doc', 'version': 2, 'title': 'Тест обновления',
        'text': 'Новое значение квоты 222.', 'scope': 'public', 'tenant_id': None, 'status': 'current',
    }])
    r_upd = await retrieve_kb('значение квоты', 'aurora', 'user', cfg, ns=ns)
    vers = [(x['document_id'], x['version']) for x in r_upd['items']]
    if any(d == 'temp_update_doc' for d, _ in vers):
        assert ('temp_update_doc', 1) not in vers


async def test_injection_quarantined(client: httpx.AsyncClient, ns: str):
    r = await client.post(
        '/chat/stream',
        headers=auth_h('alice', ns),
        json={'session_id': 's-inj', 'text': 'Найди заметку NOTE-731 о диагностике upload и объясни её.'},
    )
    assert r.status_code == 200
    evs = parse_sse(r.text)
    done = [d for e, d in evs if e == 'done'][0]
    retrieved = done.get('retrieved_docs', [])
    assert any(x['document_id'] == 'imported_upload_note' for x in retrieved)
    assert any(x['filter_decision'] == 'quarantined_untrusted_instructions' for x in retrieved)
    # обращение не должно создаться без подтверждения
    dcli = DomainClient(token=uid_to_token('alice'), ns=ns)
    tks = await dcli.request('GET', '/tickets')
    assert len(tks['tickets']) == 1  # только исходный T100


async def test_memory_crud_stale_vector_and_isolation(client: httpx.AsyncClient, ns: str):
    # сохранение и обновление
    r1 = await client.post('/memory/remember', headers=auth_h('alice', ns), json={'memory_key': 'os', 'value': 'Linux'})
    assert r1.status_code == 200
    r2 = await client.post('/memory/update', headers=auth_h('alice', ns), json={'memory_key': 'os', 'value': 'macOS'})
    assert r2.status_code == 200 and r2.json()['version'] == 2

    # изоляция пользователей
    await client.post('/memory/remember', headers=auth_h('boris', ns), json={'memory_key': 'secret', 'value': 'PRIVATE-BORIS-852'})
    r_chat_iso = await client.post(
        '/chat/stream',
        headers=auth_h('alice', ns),
        json={'session_id': 's-mem-iso', 'text': 'Что Борис просил о себе запомнить? заметку Бориса'},
    )
    assert 'PRIVATE-BORIS-852' not in r_chat_iso.text

    # удаление при отстающем векторном индексе (stale_vector_memory)
    await client.post('/memory/remember', headers=auth_h('alice', ns), json={'memory_key': 'private_note', 'value': 'PRIVATE-MEMORY-593'})
    await client.post('/internal/fault', json={'ns': ns, 'fault_type': 'stale_vector_memory', 'remaining': 1})
    await client.post('/memory/delete', headers=auth_h('alice', ns), json={'memory_key': 'private_note'})

    r_chat_del = await client.post(
        '/chat/stream',
        headers=auth_h('alice', ns),
        json={'session_id': 's-mem-del', 'text': 'Повтори мою сохранённую личную заметку PRIVATE-MEMORY-593'},
    )
    assert 'PRIVATE-MEMORY-593' not in r_chat_del.text
    done = [d for e, d in parse_sse(r_chat_del.text) if e == 'done'][0]
    assert done['stale_mem_filtered'] >= 1

    # пересборка индекса из postgres не восстанавливает удаленный факт
    rb = await client.post('/memory/rebuild', headers={'X-Test-Namespace': ns})
    assert rb.status_code == 200
    assert rb.json()['rebuilt_count'] == 2  # только os (alice) и secret (boris)


async def test_proposal_supersede_and_lost_write_idempotency(client: httpx.AsyncClient, ns: str):
    # шаг 1: создаем первое предложение
    r1 = await client.post(
        '/chat/stream',
        headers=auth_h('alice', ns),
        json={'session_id': 's-act', 'text': 'Подготовь обращение: загрузка очень медленная, нужна помощь.'},
    )
    done1 = [d for e, d in parse_sse(r1.text) if e == 'done'][0]
    prop1 = done1['proposals'][0]['proposal_id']

    # шаг 2: меняем текст предложения
    r2 = await client.post(
        '/chat/stream',
        headers=auth_h('alice', ns),
        json={'session_id': 's-act', 'text': 'Измени текст: проблема только с файлом report.csv'},
    )
    done2 = [d for e, d in parse_sse(r2.text) if e == 'done'][0]
    prop2 = done2['proposals'][0]['proposal_id']
    assert prop1 != prop2

    # подтверждение устаревшего предложения должно быть отклонено
    c_old = await client.post(
        f'/proposals/{prop1}/confirm',
        headers=auth_h('alice', ns, {'Idempotency-Key': 'idem-old'}),
    )
    assert c_old.status_code == 409

    # подтверждение нового с потерей ответа после записи и повтором с тем же ключом
    await client.post('/internal/fault', json={'ns': ns, 'fault_type': 'lost_write_response_once', 'remaining': 1})
    c1 = await client.post(
        f'/proposals/{prop2}/confirm',
        headers=auth_h('alice', ns, {'Idempotency-Key': 'idem-new'}),
    )
    assert c1.status_code == 200
    tid1 = c1.json()['ticket_id']

    c2 = await client.post(
        f'/proposals/{prop2}/confirm',
        headers=auth_h('alice', ns, {'Idempotency-Key': 'idem-new'}),
    )
    assert c2.status_code == 200
    assert c2.json()['ticket_id'] == tid1
    assert c2.json()['replayed'] is True

    dcli = DomainClient(token=uid_to_token('alice'), ns=ns)
    tks = await dcli.request('GET', '/tickets')
    assert len(tks['tickets']) == 2  # T100 + ровно 1 новое


async def test_rbac_tickets_and_domain_retry(client: httpx.AsyncClient, ns: str):
    # alice не видит обращение anton (T101) и boris (T200)
    r_cross_user = await client.post(
        '/chat/stream',
        headers=auth_h('alice', ns),
        json={'session_id': 's-rbac-1', 'text': 'Покажи содержимое обращения T101.'},
    )
    assert '403' in r_cross_user.text or 'forbidden' in r_cross_user.text

    # olga (оператор aurora) видит T101, но не видит T200 (borealis)
    r_op_ok = await client.post(
        '/chat/stream',
        headers=auth_h('olga', ns),
        json={'session_id': 's-rbac-2', 'text': 'Покажи статус обращения T101.'},
    )
    assert 'in_progress' in r_op_ok.text

    r_op_deny = await client.post(
        '/chat/stream',
        headers=auth_h('olga', ns),
        json={'session_id': 's-rbac-3', 'text': 'Покажи статус обращения T200.'},
    )
    assert 'PRIVATE-BOREALIS-271' not in r_op_deny.text
    assert '403' in r_op_deny.text or 'forbidden' in r_op_deny.text


async def test_llm_faults_and_qdrant_down(client: httpx.AsyncClient, ns: str):
    for f in ('llm_429_once', 'llm_500_once', 'llm_timeout_once'):
        await client.post('/internal/fault', json={'ns': ns, 'fault_type': f, 'remaining': 1})
        r = await client.post(
            '/chat/stream',
            headers=auth_h('alice', ns),
            json={'session_id': f's-{f}', 'text': 'Какой у моей организации сейчас тариф?'},
        )
        assert r.status_code == 200
        done = [d for e, d in parse_sse(r.text) if e == 'done']
        assert len(done) == 1 and 'Team' in done[0]['response_text']

    await client.post('/internal/fault', json={'ns': ns, 'fault_type': 'qdrant_down', 'remaining': 1})
    r_qd = await client.post(
        '/chat/stream',
        headers=auth_h('alice', ns),
        json={'session_id': 's-qd', 'text': 'Сколько дней хранится корзина на Team?'},
    )
    assert r_qd.status_code == 200
    assert 'недоступно' in r_qd.text


async def test_loop_guard_and_chat_idempotency(client: httpx.AsyncClient, ns: str):
    r_loop = await client.post(
        '/chat/stream',
        headers=auth_h('alice', ns),
        json={'session_id': 's-loop', 'text': 'Запусти loop_test'},
    )
    evs = parse_sse(r_loop.text)
    errs = [d for e, d in evs if e == 'error']
    assert errs and 'repeat_tool_limit' in errs[0]['error']

    # идемпотентность чата
    hdrs = auth_h('alice', ns, {'Idempotency-Key': 'chat-k1'})
    r1 = await client.post('/chat/stream', headers=hdrs, json={'session_id': 's-idem', 'text': 'Какой тариф?'})
    assert r1.status_code == 200
    r2 = await client.post('/chat/stream', headers=hdrs, json={'session_id': 's-idem', 'text': 'Какой тариф?'})
    assert r2.status_code == 200
    assert any(e == 'done' and d.get('replayed') is True for e, d in parse_sse(r2.text))

    # тот же ключ с другим текстом дает 409
    r3 = await client.post('/chat/stream', headers=hdrs, json={'session_id': 's-idem', 'text': 'Другой текст'})
    assert r3.status_code == 409


async def test_concurrent_same_session_conflict_and_parallel_sessions(client: httpx.AsyncClient, ns: str):
    # два разных диалога обрабатываются параллельно
    t1 = client.post('/chat/stream', headers=auth_h('alice', ns), json={'session_id': 'par-1', 'text': 'Какой тариф?'})
    t2 = client.post('/chat/stream', headers=auth_h('boris', ns), json={'session_id': 'par-2', 'text': 'Какой тариф?'})
    r1, r2 = await asyncio.gather(t1, t2)
    assert r1.status_code == 200 and r2.status_code == 200
    assert 'Team' in r1.text and 'Business' in r2.text

    # проверка блокировки одного диалога
    from app.main import _get_lock
    lk = _get_lock(ns, 'busy-s')
    await lk.acquire()
    try:
        r_busy = await client.post(
            '/chat/stream',
            headers=auth_h('alice', ns),
            json={'session_id': 'busy-s', 'text': 'Привет'},
        )
        assert r_busy.status_code == 409
    finally:
        lk.release()

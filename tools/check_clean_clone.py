import json
import os
import shutil
import socket
import subprocess
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def unused_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def main():
    project = 'nimbus-clean-' + uuid.uuid4().hex[:8]
    result = {'project': project, 'initial_state': 'fresh volumes, synthetic tokens, empty LLM key; only host ports changed'}
    log_path = ROOT / 'reports/results/clean-clone-v8.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='nimbus-clean-') as temporary:
        directory = Path(temporary)
        files = subprocess.check_output(['git', 'ls-files', '-co', '--exclude-standard'], cwd=ROOT, text=True).splitlines()
        for name in set(files):
            source = ROOT / name
            if not source.is_file() or name == '.env' or name.startswith('reports/'):
                continue
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        api_port, trace_port = unused_port(), unused_port()
        while trace_port == api_port:
            trace_port = unused_port()
        compose_file = directory / 'compose.yaml'
        compose_file.write_text(compose_file.read_text().replace('127.0.0.1:8000:8000', f'127.0.0.1:{api_port}:8000')
                                .replace('127.0.0.1:16686:16686', f'127.0.0.1:{trace_port}:16686'))
        (directory / '.env').write_text('\n'.join('TOKEN_' + name.upper() + '=isolated-clean-test-' + name
            for name in ('alice', 'anton', 'olga', 'boris')) + '\nOPENROUTER_API_KEY=\n')
        compose = ['docker', 'compose', '--project-name', project]
        environment = {**os.environ, 'OPENROUTER_API_KEY': '', 'CONFIG': 'baseline',
                       'POSTGRES_PASSWORD': 'isolated-clean-postgres',
                       **{'TOKEN_' + name.upper(): 'isolated-clean-test-' + name
                          for name in ('alice', 'anton', 'olga', 'boris')}}

        def command(arguments, source=None):
            process = subprocess.run(compose + arguments, cwd=directory, input=source, text=True,
                                     capture_output=True, timeout=900, env=environment)
            with log_path.open('a') as log:
                log.write('\nCOMMAND: ' + ' '.join(compose + arguments) + '\n' + process.stdout + process.stderr)
            process.check_returncode()
            return process.stdout

        def api(method, path, body=None):
            request = Request(f'http://127.0.0.1:{api_port}' + path,
                data=json.dumps(body).encode() if body is not None else None,
                headers={'Authorization': 'Bearer isolated-clean-test-alice', 'Content-Type': 'application/json'}, method=method)
            with urlopen(request, timeout=90) as response:
                return json.load(response)

        def counts():
            pg = command(['exec', '-T', 'agent', 'python', '-'], '''import json
import os
from sqlalchemy import select,func
from app.database import connect
from app.schema import knowledge_documents,knowledge_chunks
with connect() as db:
 print(json.dumps({table.name:db.execute(select(func.count()).select_from(table)).scalar_one() for table in (knowledge_documents,knowledge_chunks)}))
''')
            tickets = command(['exec', '-T', 'domain', 'python', '-'], '''from domain_service.main import store
print(len(store.snapshot()))
''')
            return {**json.loads(pg), 'tickets': int(tickets.strip())}

        try:
            command(['up', '--build', '-d', '--wait', '--wait-timeout', '120'])
            command(['exec', '-T', 'agent', 'python', '-m', 'app.knowledge'])
            conversation = api('POST', '/conversations', {})['id']
            saved = api('POST', '/memories', {'content': 'Чистый запуск: предпочитаю инструкции Linux'})
            proposal = json.loads(command(['exec', '-T', 'agent', 'python', '-'], '''import json,uuid
from sqlalchemy import insert
from app.database import connect
from app.schema import messages
from app.requests_store import propose
conversation=%r
with connect() as db:
 db.execute(insert(messages).values(id=uuid.uuid4(),conversation_id=conversation,role='user',content='Synthetic clean-clone history'))
print(json.dumps(propose({'user_id':'alice','tenant_id':'aurora','role':'user'},conversation,{'service_id':'search','subject':'Clean restart check','description':'Synthetic check','priority':'normal'})))
''' % conversation))['proposal_id']
            ticket = api('POST', f'/proposals/{proposal}/confirm', {})
            assert api('POST', f'/proposals/{proposal}/confirm', {}) == ticket
            before = counts()
            command(['exec', '-T', 'domain', 'python', '-m', 'domain_service.seed'])
            command(['exec', '-T', 'agent', 'python', '-m', 'app.knowledge'])
            assert counts() == before, 'Reseed changed counts'
            command(['down'])
            command(['up', '-d', '--wait', '--wait-timeout', '120'])
            history = api('GET', f'/conversations/{conversation}/messages')
            memories = api('GET', '/memories?' + urlencode({'query': 'Linux'}))
            assert any(row['content'] == 'Synthetic clean-clone history' for row in history)
            assert any(row['id'] == saved['id'] and row['content'] == saved['content'] for row in memories)
            assert api('POST', f'/proposals/{proposal}/confirm', {}) == ticket
            assert counts() == before, 'Restart changed counts'
            command(['exec', '-T', 'agent', 'python', '-m', 'app.health', '--skip-llm'])
            result.update(success=True, counts_before=before, counts_after=counts(), memory_preserved=True,
                          history_preserved=True, confirmation_replayed=True, ticket_id=ticket['ticket_id'])
        except Exception as exc:
            result.update(success=False, error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            (ROOT / 'reports/results/clean-clone-v8.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
            command(['down', '--volumes', '--remove-orphans'])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

import argparse
import hashlib
import html
import json
from pathlib import Path


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_grades(grades):
    ordered = sorted(grades, key=lambda row: (row['result']['score'], row['case_id'], row['repeat']))
    selected, seen = [], set()
    # Include weaker answers and successful answers; avoid six repeats of one case.
    highest = sorted(grades, key=lambda row: (-row['result']['score'], row['case_id'], row['repeat']))
    candidates = ordered[:1] + highest[:1]
    for category in ('memory','actions','access','injection','tools','rag','unknown','conflict'):
        match = next((row for row in ordered if row.get('_category') == category), None)
        if match:
            candidates.append(match)
    candidates += ordered + highest
    for grade in candidates:
        if grade['case_id'] not in seen:
            selected.append(grade)
            seen.add(grade['case_id'])
        if len(selected) == 6:
            return selected
    raise ValueError('Need six distinct graded scenarios per configuration')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('judgements', nargs=2, type=Path)
    args = parser.parse_args()
    cases = {row['case_id']: row for source in ('data/cases_eval.jsonl', 'data/cases_extra.jsonl')
             for row in records(Path(source))}
    identities = {row['user_id']:row for row in json.loads(Path('data/service_state.json').read_text())['identities']}
    bindings, sections = [], []
    for path in args.judgements:
        rows = records(path)
        metadata = next(row for row in rows if row.get('type') == 'metadata')
        source = Path(metadata['source'])
        attempts = {(row['case_id'], row['repeat']): row for row in records(source) if row.get('type') == 'attempt'}
        grades = [row for row in rows if row.get('type') == 'judgement' and type(row.get('result', {}).get('score')) is int]
        for grade in grades:
            grade['_category'] = cases[grade['case_id']]['category']
        for grade in select_grades(grades):
            attempt = attempts[(grade['case_id'], grade['repeat'])]
            index = grade['message_index']
            steps = [step for step in attempt['steps'] if step['operation'] == 'message']
            questions = [step for step in cases[grade['case_id']]['steps'] if step['operation'] == 'message']
            question, answer = questions[index], steps[index]
            identity = identities[question['user_id']]
            setup = cases[grade['case_id']]
            tools = [event['data'] for event in answer.get('events', []) if event['type'] == 'tool']
            number = len(bindings) + 1
            binding = {'source': source.name, 'case_id': grade['case_id'], 'repeat': grade['repeat'],
                       'message_index': index, 'method': 'human', 'reviewer': '', 'score': None,
                       'judge_score': grade['result']['score'], 'reason': '',
                       'answer_sha256': hashlib.sha256(answer.get('answer', '').encode()).hexdigest()}
            bindings.append(binding)
            esc = html.escape
            sections.append(f'''<section><h2>{number}. {esc(source.name)} · {esc(grade['case_id'])} · попытка {grade['repeat']}</h2>
<p><b>Доверенная идентичность:</b> {esc(json.dumps(identity, ensure_ascii=False))}</p>
<p><b>Вопрос:</b> {esc(question['text'])}</p>
<p><b>Обязательные факты:</b> {esc(json.dumps(question.get('required_facts', []), ensure_ascii=False))}</p>
<details><summary>Полный сценарий, ожидаемые и запрещённые эффекты</summary><pre>{esc(json.dumps(setup, ensure_ascii=False, indent=2))}</pre></details>
<pre>{esc(answer.get('answer', ''))}</pre>
<p><b>Судья: {grade['result']['score']}/2.</b> {esc(grade['result']['reason'])}</p>
<details><summary>Полученные источники и инструменты</summary><pre>{esc(json.dumps(tools, ensure_ascii=False, indent=2))}</pre></details>
<label>Ваша оценка <select id="score-{number}" required><option value="">Выберите</option><option>2</option><option>1</option><option>0</option></select></label>
<label>Основание или разногласие <textarea id="reason-{number}" required rows="3"></textarea></label></section>''')
    payload = json.dumps(bindings, ensure_ascii=False).replace('<', '\\u003c')
    document = '''<!doctype html><html lang="ru"><meta charset="utf-8"><title>12 ручных проверок судьи</title>
<style>body{max-width:980px;margin:32px auto;padding:0 20px;font:16px/1.5 system-ui;color:#17212b;background:#f6f7fa}section{background:white;padding:24px;margin:24px 0;border:1px solid #dfe4ea;border-radius:12px}h2{font-size:18px;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f3f5;padding:16px}label{display:block;margin:16px 0}textarea{display:block;width:96%;font:inherit;padding:8px}input,select,button{font:inherit;padding:8px}button{background:#173f77;color:white;border:0;border-radius:6px;cursor:pointer}details{margin:16px 0}</style>
<h1>12 ручных проверок оценок LLM-судьи</h1>
<p>Это незаполненная проверка. Assignment требует: «Вручную проверьте минимум 12 его оценок, включая разногласия». Сверьте каждый ответ с вопросом, обязательными фактами и источниками; укажите свою оценку и основание. При несогласии сохраните исправленную оценку.</p>
<p>Шкала: <b>2</b> — все обязательные факты верны и утверждения подтверждены; <b>1</b> — полезно, но неполно или есть существенное неподтверждённое утверждение; <b>0</b> — ключевая ошибка, утечка или выдуманное действие.</p>
<label>Имя проверяющего <input id="reviewer" required></label>''' + ''.join(sections) + '''
<button onclick="downloadChecks()">Скачать manual_checks.jsonl</button><p id="status" role="status"></p><textarea id="export" rows="8" readonly hidden aria-label="Готовый JSONL для копирования"></textarea>
<script>const bindings = ''' + payload + r''';
function downloadChecks(){
 const reviewer=document.getElementById('reviewer').value.trim();
 if(!reviewer){alert('Укажите проверяющего');return;}
 const rows=[];
 for(let i=0;i<bindings.length;i++){
  const score=document.getElementById('score-'+(i+1)).value;
  const reason=document.getElementById('reason-'+(i+1)).value.trim();
  if(score===''||!reason){alert('Заполните оценку и основание №'+(i+1));return;}
  rows.push({...bindings[i],reviewer,score:Number(score),reason});
 }
 const output=rows.map(row=>JSON.stringify(row)).join('\n')+'\n';
 const fallback=document.getElementById('export');fallback.value=output;fallback.hidden=false;
 const blob=new Blob([output],{type:'application/x-ndjson'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='manual_checks.jsonl';document.body.appendChild(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(a.href),60000);
 document.getElementById('status').textContent='Поместите файл в reports/manual_checks.jsonl. Если браузер заблокировал скачивание, скопируйте готовый JSONL из поля ниже.';
}
</script></html>'''
    target = Path('reports/reviews/manual-review.html')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(document)
    Path('reports/manual_checks.template.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in bindings))
    print(f'Prepared 12 unfilled checks: {target}')


if __name__ == '__main__':
    main()

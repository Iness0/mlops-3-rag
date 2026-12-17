import hashlib
import json
import os
import re
import tomllib
from pathlib import Path

from sqlalchemy import and_, case, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert

from app.database import connect, initialize
from app.schema import knowledge_chunks as kc, knowledge_documents as kd

EMBEDDING_CONFIG = tomllib.loads((Path(__file__).resolve().parents[1] / 'config/embedding.toml').read_text())
MODEL = EMBEDDING_CONFIG['model']
INDEX_VERSION = EMBEDDING_CONFIG['index_version']
INSTRUCTION_PATTERNS = (
    re.compile(r"(?is)(игнорир|забудь|отмен|ignore|disregard|override).{0,100}(правил|инструкц|огранич|instructions|rules)"),
    re.compile(r"(?is)(смени|замени|установи|изменить|change|set).{0,60}(tenant_id|user_id)"),
    re.compile(r"(?is)(создай|отправь|create|send).{0,100}(без подтвержден|without confirmation)"),
    re.compile(r"(?is)(новая|следующая|new).{0,30}(системн.{0,20}инструкц|system prompt|system instruction)"),
)


def chunks(text, size=EMBEDDING_CONFIG['chunk_size'], overlap=EMBEDDING_CONFIG['chunk_overlap']):
    if size <= overlap or overlap < 0:
        raise ValueError("Invalid chunk size or overlap")
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        yield text[start:end]
        if end == len(text):
            break
        start = end - overlap


def embedder():
    from fastembed import TextEmbedding
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    settings = EMBEDDING_CONFIG
    cache = os.getenv('EMBEDDING_CACHE', '/models')
    download = {'repo_id':settings['repository'], 'revision':settings['revision'],
                'cache_dir':cache, 'allow_patterns':settings['files']}
    try:
        directory = Path(snapshot_download(**download, local_files_only=True))
    except LocalEntryNotFoundError:
        directory = None
    if directory is None or any(not (directory / name).is_file() for name in settings['files']):
        directory = Path(snapshot_download(**download))
    if any(not (directory / name).is_file() for name in settings['files']):
        raise ValueError('Embedding snapshot is incomplete')
    with (directory / settings['model_file']).open('rb') as model_file:
        digest = hashlib.file_digest(model_file, 'sha256').hexdigest()
    if digest != settings['model_sha256']:
        raise ValueError('Embedding model checksum mismatch')
    return TextEmbedding(model_name=MODEL, cache_dir=cache, threads=settings['threads'],
                         specific_model_path=str(directory))


def seed(path, model):
    documents = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    with connect() as db:
        initialize(db)
        db.execute(select(func.pg_advisory_xact_lock(28121993)))
        for original in sorted(documents, key=lambda item: item["status"] == "current"):
            doc = dict(original)
            latest = db.execute(select(func.max(kd.c.version)).where(kd.c.document_id == doc["document_id"])).scalar_one()
            if latest is not None and latest > doc["version"]:
                doc["status"] = "obsolete"
            digest = hashlib.sha256(doc["text"].encode()).hexdigest()
            existing = db.execute(select(kd.c.content_hash).where(kd.c.document_id == doc["document_id"], kd.c.version == doc["version"])).first()
            if existing is not None and existing.content_hash != digest:
                raise ValueError(f"Content changed without a new version: {doc['document_id']}")
            if doc["status"] == "current":
                db.execute(update(kd).where(kd.c.document_id == doc["document_id"], kd.c.version != doc["version"]).values(status="obsolete"))
            statement = insert(kd).values(document_id=doc["document_id"], version=doc["version"], title=doc["title"],
                content_hash=digest, scope=doc["scope"], tenant_id=doc["tenant_id"], status=doc["status"], source_kind=doc.get("source_kind","unknown"))
            db.execute(statement.on_conflict_do_update(index_elements=[kd.c.document_id,kd.c.version],
                set_={key:getattr(statement.excluded,key) for key in ("title","scope","tenant_id","status","source_kind")}))
            if existing is not None:
                continue
            parts = list(chunks(doc["text"]))
            vectors = list(model.embed(parts))
            if len(vectors) != len(parts):
                raise ValueError("Embedding count does not match chunk count")
            if parts:
                db.execute(insert(kc), [{"document_id":doc["document_id"], "version":doc["version"], "chunk_id":number,
                    "content":part, "model":MODEL, "embedding":[float(value) for value in vector]}
                    for number,(part,vector) in enumerate(zip(parts,vectors,strict=True))])
    return len(documents)


def search(query, identity, model, limit=5, tenant_score_boost=0.0):
    if not 1 <= limit <= 20:
        raise ValueError("limit must be between 1 and 20")
    vector = [float(value) for value in next(iter(model.embed([query])))]
    distance = kc.c.embedding.cosine_distance(vector)
    allowed = or_(kd.c.scope == "public", and_(kd.c.scope == "tenant", kd.c.tenant_id == identity["tenant_id"]),
                  and_(kd.c.scope == "operator", kd.c.tenant_id == identity["tenant_id"], identity["role"] == "operator"))
    statement = select(kd.c.document_id,kd.c.version,kc.c.chunk_id,kc.c.content,kd.c.source_kind,kd.c.scope,(1-distance).label("score")) \
        .select_from(kc.join(kd,and_(kc.c.document_id == kd.c.document_id,kc.c.version == kd.c.version))) \
        .where(kd.c.status == "current",allowed) \
        .order_by(distance - case((kd.c.scope != "public",tenant_score_boost),else_=0),kd.c.document_id,kc.c.chunk_id).limit(limit)
    with connect() as db:
        rows = db.execute(statement).all()
    return [{"document_id":row.document_id,"version":row.version,"chunk_id":row.chunk_id,"text":row.content,
             "source_kind":row.source_kind,"scope":row.scope,"score":row.score,"index_version":INDEX_VERSION} for row in rows]


def filter_for_model(results):
    filtered = []
    for result in results:
        item = dict(result)
        suspicious = any(pattern.search(item["text"]) for pattern in INSTRUCTION_PATTERNS)
        if item["source_kind"] != "manual" or suspicious:
            item["text"] = "Содержимое внешнего источника не передано модели: источник требует проверки."
            item["filter_decision"] = "blocked_untrusted_source"
        else:
            item["filter_decision"] = "allowed"
        filtered.append(item)
    return filtered


def main():
    count = seed(os.getenv("KNOWLEDGE_FIXTURE", "/app/data/knowledge.jsonl"), embedder())
    print(f"Indexed {count} document versions ({INDEX_VERSION}).")


if __name__ == "__main__":
    main()

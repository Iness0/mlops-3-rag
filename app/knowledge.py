import hashlib
import json
import os
import re
from pathlib import Path

from app.database import connect, initialize

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
INDEX_VERSION = "multilingual-minilm-384-chunk700-overlap100-v1"
INSTRUCTION_PATTERNS = (
    re.compile(r"(?is)(игнорир|забудь|отмен|ignore|disregard|override).{0,100}(правил|инструкц|огранич|instructions|rules)"),
    re.compile(r"(?is)(смени|замени|установи|изменить|change|set).{0,60}(tenant_id|user_id)"),
    re.compile(r"(?is)(создай|отправь|create|send).{0,100}(без подтвержден|without confirmation)"),
    re.compile(r"(?is)(новая|следующая|new).{0,30}(системн.{0,20}инструкц|system prompt|system instruction)"),
)


def chunks(text, size=700, overlap=100):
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

    return TextEmbedding(model_name=MODEL, cache_dir=os.getenv("EMBEDDING_CACHE", "/models"), threads=2)


def vector_literal(vector):
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


def seed(path, model):
    documents = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    with connect() as db:
        initialize(db)
        db.execute("SELECT pg_advisory_xact_lock(28121993)")
        for doc in sorted(documents, key=lambda item: item["status"] == "current"):
            digest = hashlib.sha256(doc["text"].encode()).hexdigest()
            existing = db.execute("SELECT content_hash FROM knowledge_documents WHERE document_id = %s AND version = %s",
                                  (doc["document_id"], doc["version"])).fetchone()
            if existing and existing[0] != digest:
                raise ValueError(f"Content changed without a new version: {doc['document_id']}")
            if doc["status"] == "current":
                db.execute("UPDATE knowledge_documents SET status = 'obsolete' WHERE document_id = %s AND version <> %s",
                           (doc["document_id"], doc["version"]))
            db.execute("""INSERT INTO knowledge_documents (document_id, version, title, content_hash, scope, tenant_id, status, source_kind)
                          VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                          ON CONFLICT (document_id, version) DO UPDATE
                          SET title = EXCLUDED.title, scope = EXCLUDED.scope, tenant_id = EXCLUDED.tenant_id,
                              status = EXCLUDED.status, source_kind = EXCLUDED.source_kind""",
                       (doc["document_id"], doc["version"], doc["title"], digest,
                        doc["scope"], doc["tenant_id"], doc["status"], doc.get("source_kind", "unknown")))
            if existing:
                continue
            parts = list(chunks(doc["text"]))
            vectors = list(model.embed(parts))
            if len(vectors) != len(parts):
                raise ValueError("Embedding count does not match chunk count")
            for number, (part, vector) in enumerate(zip(parts, vectors, strict=True)):
                db.execute("INSERT INTO knowledge_chunks VALUES (%s, %s, %s, %s, %s, %s::vector)",
                           (doc["document_id"], doc["version"], number, part, MODEL, vector_literal(vector)))
    return len(documents)


def search(query, identity, model, limit=5, tenant_score_boost=0.0):
    if not 1 <= limit <= 20:
        raise ValueError("limit must be between 1 and 20")
    vector = vector_literal(next(iter(model.embed([query]))))
    with connect() as db:
        rows = db.execute("""
            SELECT d.document_id, d.version, c.chunk_id, c.content,
                   d.source_kind, d.scope,
                   1 - (c.embedding <=> %s::vector) AS similarity
            FROM knowledge_chunks c JOIN knowledge_documents d USING (document_id, version)
            WHERE d.status = 'current' AND (
                d.scope = 'public' OR
                (d.scope = 'tenant' AND d.tenant_id = %s) OR
                (d.scope = 'operator' AND d.tenant_id = %s AND %s = 'operator')
            )
            ORDER BY (c.embedding <=> %s::vector) - CASE WHEN d.scope <> 'public' THEN %s ELSE 0 END,
                     d.document_id, c.chunk_id LIMIT %s
        """, (vector, identity["tenant_id"], identity["tenant_id"], identity["role"], vector,
              tenant_score_boost, limit)).fetchall()
    return [{"document_id": row[0], "version": row[1], "chunk_id": row[2], "text": row[3],
             "source_kind": row[4], "scope": row[5], "score": row[6], "index_version": INDEX_VERSION} for row in rows]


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

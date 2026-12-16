import uuid

from app.database import connect
from app.knowledge import vector_literal


def save(identity, content, model, memory_id=None):
    vector = vector_literal(next(iter(model.embed([content]))))
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(28121994)")
        if memory_id is None:
            memory_id = uuid.uuid4()
            version = 1
            db.execute("INSERT INTO memories (id, user_id, tenant_id, content, version) VALUES (%s, %s, %s, %s, %s)",
                       (memory_id, identity["user_id"], identity["tenant_id"], content, version))
        else:
            row = db.execute("SELECT version FROM memories WHERE id = %s AND user_id = %s AND tenant_id = %s AND NOT deleted FOR UPDATE",
                             (memory_id, identity["user_id"], identity["tenant_id"])).fetchone()
            if not row:
                return None
            version = row[0] + 1
            db.execute("UPDATE memories SET content = %s, version = %s, updated_at = now() WHERE id = %s",
                       (content, version, memory_id))
        db.execute("INSERT INTO memory_vectors (memory_id, version, embedding) VALUES (%s, %s, %s::vector)",
                   (memory_id, version, vector))
        db.execute("DELETE FROM memory_vectors WHERE memory_id = %s AND version <> %s", (memory_id, version))
    return {"id": str(memory_id), "content": content, "version": version}


def delete(identity, memory_id):
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(28121994)")
        row = db.execute("""UPDATE memories SET deleted = true, version = version + 1, updated_at = now()
                            WHERE id = %s AND user_id = %s AND tenant_id = %s AND NOT deleted RETURNING id""",
                         (memory_id, identity["user_id"], identity["tenant_id"])).fetchone()
        if not row:
            return False
        db.execute("DELETE FROM memory_vectors WHERE memory_id = %s", (memory_id,))
        return True


def search(identity, query, model, limit=5):
    vector = vector_literal(next(iter(model.embed([query]))))
    with connect() as db:
        rows = db.execute("""SELECT m.id, m.content, m.version, 1 - (v.embedding <=> %s::vector)
                             FROM memories m JOIN memory_vectors v ON v.memory_id = m.id AND v.version = m.version
                             WHERE m.user_id = %s AND m.tenant_id = %s AND NOT m.deleted
                             ORDER BY v.embedding <=> %s::vector, m.id LIMIT %s""",
                          (vector, identity["user_id"], identity["tenant_id"], vector, limit)).fetchall()
    return [{"id": str(row[0]), "content": row[1], "version": row[2], "score": row[3]} for row in rows]


def rebuild(model):
    with connect() as db:
        db.execute("SELECT pg_advisory_xact_lock(28121994)")
        rows = db.execute("SELECT id, version, content FROM memories WHERE NOT deleted FOR UPDATE").fetchall()
        db.execute("DELETE FROM memory_vectors")
        for memory_id, version, content in rows:
            vector = vector_literal(next(iter(model.embed([content]))))
            db.execute("INSERT INTO memory_vectors (memory_id, version, embedding) VALUES (%s, %s, %s::vector)",
                       (memory_id, version, vector))
    return len(rows)

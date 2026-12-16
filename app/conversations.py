import uuid

from app.database import connect


def create(identity):
    conversation_id = uuid.uuid4()
    with connect() as db:
        db.execute("INSERT INTO conversations (id, user_id, tenant_id) VALUES (%s, %s, %s)",
                   (conversation_id, identity["user_id"], identity["tenant_id"]))
    return {"id": str(conversation_id)}


def history(identity, conversation_id):
    with connect() as db:
        owner = db.execute("SELECT 1 FROM conversations WHERE id = %s AND user_id = %s AND tenant_id = %s",
                           (conversation_id, identity["user_id"], identity["tenant_id"])).fetchone()
        if not owner:
            return None
        rows = db.execute("SELECT id, role, content, created_at FROM messages WHERE conversation_id = %s ORDER BY sequence",
                          (conversation_id,)).fetchall()
    return [{"id": str(row[0]), "role": row[1], "content": row[2], "created_at": row[3].isoformat()} for row in rows]

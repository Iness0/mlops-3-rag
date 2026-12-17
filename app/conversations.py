import uuid

from sqlalchemy import insert, select

from app.database import connect
from app.schema import conversations, messages


def owned_conversation(identity, conversation_id):
    return (conversations.c.id == conversation_id, conversations.c.user_id == identity["user_id"],
            conversations.c.tenant_id == identity["tenant_id"])


def create(identity):
    conversation_id = uuid.uuid4()
    with connect() as db:
        db.execute(insert(conversations).values(id=conversation_id, user_id=identity["user_id"], tenant_id=identity["tenant_id"]))
    return {"id": str(conversation_id)}


def history(identity, conversation_id):
    with connect() as db:
        if db.execute(select(conversations.c.id).where(*owned_conversation(identity, conversation_id))).first() is None:
            return None
        rows = db.execute(select(messages.c.id, messages.c.role, messages.c.content, messages.c.created_at)
                          .where(messages.c.conversation_id == conversation_id).order_by(messages.c.sequence)).all()
    return [{"id":str(row.id), "role":row.role, "content":row.content, "created_at":row.created_at.isoformat()} for row in rows]

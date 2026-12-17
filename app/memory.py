import uuid

from sqlalchemy import and_, delete as sql_delete, func, insert, select, update

from app.database import connect
from app.schema import memories, memory_vectors


def owned_memory(identity, memory_id=None):
    conditions = [memories.c.user_id == identity["user_id"], memories.c.tenant_id == identity["tenant_id"],
                  memories.c.deleted.is_(False)]
    if memory_id is not None:
        conditions.append(memories.c.id == memory_id)
    return conditions


def save(identity, content, model, memory_id=None):
    vector = [float(value) for value in next(iter(model.embed([content])))]
    with connect() as db:
        db.execute(select(func.pg_advisory_xact_lock(28121994)))
        if memory_id is None:
            memory_id, version = uuid.uuid4(), 1
            db.execute(insert(memories).values(id=memory_id, user_id=identity["user_id"], tenant_id=identity["tenant_id"],
                                               content=content, version=version))
        else:
            previous = db.execute(select(memories.c.version).where(*owned_memory(identity, memory_id)).with_for_update()).scalar_one_or_none()
            if previous is None:
                return None
            version = previous + 1
            db.execute(update(memories).where(memories.c.id == memory_id).values(content=content, version=version, updated_at=func.now()))
        db.execute(insert(memory_vectors).values(memory_id=memory_id, version=version, embedding=vector))
        db.execute(sql_delete(memory_vectors).where(memory_vectors.c.memory_id == memory_id, memory_vectors.c.version != version))
    return {"id":str(memory_id), "content":content, "version":version}


def delete(identity, memory_id):
    with connect() as db:
        db.execute(select(func.pg_advisory_xact_lock(28121994)))
        row = db.execute(update(memories).where(*owned_memory(identity, memory_id))
                         .values(deleted=True, version=memories.c.version + 1, updated_at=func.now()).returning(memories.c.id)).first()
        if row is None:
            return False
        db.execute(sql_delete(memory_vectors).where(memory_vectors.c.memory_id == memory_id))
    return True


def search(identity, query, model, limit=5):
    if not 1 <= limit <= 20:
        raise ValueError("limit must be between 1 and 20")
    vector = [float(value) for value in next(iter(model.embed([query])))]
    distance = memory_vectors.c.embedding.cosine_distance(vector)
    with connect() as db:
        rows = db.execute(select(memories.c.id, memories.c.content, memories.c.version, (1-distance).label("score"))
            .select_from(memories.join(memory_vectors, and_(memory_vectors.c.memory_id == memories.c.id,
                                                           memory_vectors.c.version == memories.c.version)))
            .where(*owned_memory(identity)).order_by(distance, memories.c.id).limit(limit)).all()
    return [{"id":str(row.id), "content":row.content, "version":row.version, "score":row.score} for row in rows]


def rebuild(model):
    with connect() as db:
        db.execute(select(func.pg_advisory_xact_lock(28121994)))
        rows = db.execute(select(memories.c.id, memories.c.version, memories.c.content)
                          .where(memories.c.deleted.is_(False)).with_for_update()).all()
        db.execute(sql_delete(memory_vectors))
        for row in rows:
            vector = [float(value) for value in next(iter(model.embed([row.content])))]
            db.execute(insert(memory_vectors).values(memory_id=row.id, version=row.version, embedding=vector))
    return len(rows)

from pgvector.sqlalchemy import Vector
from sqlalchemy import (BigInteger, Boolean, CheckConstraint, Column, DateTime, ForeignKey,
                        ForeignKeyConstraint, Identity, Index, Integer, MetaData, Table,
                        Text, UniqueConstraint, Uuid, false, func)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()
conversations = Table("conversations", metadata,
    Column("id", Uuid, primary_key=True), Column("user_id", Text, nullable=False),
    Column("tenant_id", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()))
messages = Table("messages", metadata,
    Column("id", Uuid, primary_key=True), Column("conversation_id", Uuid, ForeignKey("conversations.id"), nullable=False),
    Column("role", Text, nullable=False), Column("content", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("sequence", BigInteger, Identity(), nullable=False))
messages.append_constraint(CheckConstraint(messages.c.role.in_(("user", "assistant"))))
requests = Table("requests", metadata,
    Column("id", Uuid, primary_key=True), Column("conversation_id", Uuid, ForeignKey("conversations.id"), nullable=False),
    Column("user_id", Text, nullable=False), Column("idempotency_key", Text, nullable=False),
    Column("input_hash", Text, nullable=False), Column("state", Text, nullable=False),
    Column("config_version", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("user_text", Text), Column("response", Text), Column("error", Text),
    UniqueConstraint("user_id", "idempotency_key"))
requests.append_constraint(CheckConstraint(requests.c.state.in_(("running", "completed", "cancelled", "failed"))))
Index("one_running_request_per_conversation", requests.c.conversation_id, unique=True,
      postgresql_where=requests.c.state == "running")
ticket_proposals = Table("ticket_proposals", metadata,
    Column("id", Uuid, primary_key=True), Column("user_id", Text, nullable=False), Column("tenant_id", Text, nullable=False),
    Column("conversation_id", Uuid, ForeignKey("conversations.id"), nullable=False),
    Column("service_id", Text, nullable=False), Column("subject", Text, nullable=False),
    Column("description", Text, nullable=False), Column("priority", Text, nullable=False), Column("ticket_json", JSONB),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("superseded", Boolean, nullable=False, server_default=false()))
memories = Table("memories", metadata,
    Column("id", Uuid, primary_key=True), Column("user_id", Text, nullable=False), Column("tenant_id", Text, nullable=False),
    Column("content", Text, nullable=False), Column("version", Integer, nullable=False),
    Column("deleted", Boolean, nullable=False, server_default=false()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()))
memory_vectors = Table("memory_vectors", metadata,
    Column("memory_id", Uuid, ForeignKey("memories.id"), primary_key=True),
    Column("version", Integer, primary_key=True), Column("embedding", Vector(384), nullable=False))
knowledge_documents = Table("knowledge_documents", metadata,
    Column("document_id", Text, primary_key=True), Column("version", Integer, primary_key=True),
    Column("title", Text, nullable=False), Column("content_hash", Text, nullable=False),
    Column("scope", Text, nullable=False), Column("tenant_id", Text), Column("status", Text, nullable=False),
    Column("source_kind", Text, nullable=False, server_default="unknown"))
knowledge_documents.append_constraint(CheckConstraint(knowledge_documents.c.status.in_(("current", "obsolete"))))
Index("one_current_document", knowledge_documents.c.document_id, unique=True,
      postgresql_where=knowledge_documents.c.status == "current")
knowledge_chunks = Table("knowledge_chunks", metadata,
    Column("document_id", Text, primary_key=True), Column("version", Integer, primary_key=True),
    Column("chunk_id", Integer, primary_key=True), Column("content", Text, nullable=False),
    Column("model", Text, nullable=False), Column("embedding", Vector(384), nullable=False),
    ForeignKeyConstraint(("document_id", "version"), ("knowledge_documents.document_id", "knowledge_documents.version")))

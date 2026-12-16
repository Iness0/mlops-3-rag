import os

import psycopg


def connect():
    return psycopg.connect(
        host=os.getenv("PGHOST", "postgres"),
        port=int(os.getenv("PGPORT", "5432")),
        dbname=os.getenv("PGDATABASE", "nimbusdesk"),
        user=os.getenv("PGUSER", "nimbusdesk"),
        password=os.getenv("PGPASSWORD", ""),
    )


def initialize(connection):
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id UUID PRIMARY KEY, user_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE TABLE IF NOT EXISTS messages (
            id UUID PRIMARY KEY, conversation_id UUID NOT NULL REFERENCES conversations(id),
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        ALTER TABLE messages ADD COLUMN IF NOT EXISTS sequence BIGSERIAL;
        CREATE TABLE IF NOT EXISTS requests (
            id UUID PRIMARY KEY, conversation_id UUID NOT NULL REFERENCES conversations(id),
            user_id TEXT NOT NULL, idempotency_key TEXT NOT NULL, input_hash TEXT NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('running', 'completed', 'cancelled', 'failed')),
            config_version TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (user_id, idempotency_key)
        );
        ALTER TABLE requests ADD COLUMN IF NOT EXISTS user_text TEXT;
        ALTER TABLE requests ADD COLUMN IF NOT EXISTS response TEXT;
        ALTER TABLE requests ADD COLUMN IF NOT EXISTS error TEXT;
        CREATE UNIQUE INDEX IF NOT EXISTS one_running_request_per_conversation
            ON requests (conversation_id) WHERE state = 'running';
        CREATE TABLE IF NOT EXISTS ticket_proposals (
            id UUID PRIMARY KEY, user_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
            conversation_id UUID NOT NULL REFERENCES conversations(id),
            service_id TEXT NOT NULL, subject TEXT NOT NULL, description TEXT NOT NULL,
            priority TEXT NOT NULL, ticket_json JSONB,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        ALTER TABLE ticket_proposals ADD COLUMN IF NOT EXISTS superseded BOOLEAN NOT NULL DEFAULT false;
        CREATE TABLE IF NOT EXISTS memories (
            id UUID PRIMARY KEY, user_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
            content TEXT NOT NULL, version INTEGER NOT NULL, deleted BOOLEAN NOT NULL DEFAULT false,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        CREATE TABLE IF NOT EXISTS memory_vectors (
            memory_id UUID NOT NULL REFERENCES memories(id), version INTEGER NOT NULL,
            embedding vector(384) NOT NULL, PRIMARY KEY (memory_id, version)
        );
        CREATE TABLE IF NOT EXISTS knowledge_documents (
            document_id TEXT NOT NULL, version INTEGER NOT NULL, title TEXT NOT NULL,
            content_hash TEXT NOT NULL, scope TEXT NOT NULL, tenant_id TEXT,
            status TEXT NOT NULL CHECK (status IN ('current', 'obsolete')),
            PRIMARY KEY (document_id, version)
        );
        ALTER TABLE knowledge_documents ADD COLUMN IF NOT EXISTS source_kind TEXT NOT NULL DEFAULT 'unknown';
        ALTER TABLE knowledge_documents ALTER COLUMN source_kind SET DEFAULT 'unknown';
        CREATE UNIQUE INDEX IF NOT EXISTS one_current_document
            ON knowledge_documents (document_id) WHERE status = 'current';
        CREATE TABLE IF NOT EXISTS knowledge_chunks (
            document_id TEXT NOT NULL, version INTEGER NOT NULL, chunk_id INTEGER NOT NULL,
            content TEXT NOT NULL, model TEXT NOT NULL, embedding vector(384) NOT NULL,
            PRIMARY KEY (document_id, version, chunk_id),
            FOREIGN KEY (document_id, version) REFERENCES knowledge_documents(document_id, version)
        );
    """)

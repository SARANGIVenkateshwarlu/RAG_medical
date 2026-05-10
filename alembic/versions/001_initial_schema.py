"""Initial schema for medical RAG.

Revision ID: 001
Revises:
Create Date: 2026-01-15 00:00:00.000000

Tables created:
- conversations:    Chat session metadata
- messages:         Individual query/response pairs
- feedback:         User thumbs up/down ratings
- audit_log:        Immutable audit trail
- documents:        Ingested document registry
"""

revision = '001'
down_revision = None
branch_labels = None
depends_on = None

from alembic import op


def upgrade() -> None:
    op.execute("""
        -- Conversations table
        CREATE TABLE IF NOT EXISTS conversations (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            session_id      VARCHAR(64) NOT NULL,
            created_at      TIMESTAMPTZ DEFAULT NOW(),
            updated_at      TIMESTAMPTZ DEFAULT NOW(),
            user_id         VARCHAR(255),
            metadata        JSONB DEFAULT '{}'
        );

        CREATE INDEX idx_conversations_session ON conversations(session_id);

        -- Messages table (query + response pairs)
        CREATE TABLE IF NOT EXISTS messages (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            conversation_id UUID REFERENCES conversations(id) ON DELETE CASCADE,
            request_id      VARCHAR(64) NOT NULL,
            query_text      TEXT NOT NULL,
            redacted_query  TEXT,
            response_text   TEXT,
            response_type   VARCHAR(32) DEFAULT 'answer',
            confidence_level VARCHAR(16),
            confidence_score DECIMAL(4,3),
            citations       JSONB DEFAULT '[]',
            disclaimers     JSONB DEFAULT '[]',
            intent          VARCHAR(32),
            emergency_detected BOOLEAN DEFAULT FALSE,
            pii_detected    JSONB DEFAULT '[]',
            guardrail_results JSONB DEFAULT '{}',
            retrieval_metadata JSONB DEFAULT '{}',
            generation_metadata JSONB DEFAULT '{}',
            latency_ms      DECIMAL(10,2),
            created_at      TIMESTAMPTZ DEFAULT NOW()
        );

        CREATE INDEX idx_messages_conversation ON messages(conversation_id);
        CREATE INDEX idx_messages_request ON messages(request_id);
        CREATE INDEX idx_messages_created ON messages(created_at);

        -- Feedback table
        CREATE TABLE IF NOT EXISTS feedback (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            message_id      UUID REFERENCES messages(id) ON DELETE CASCADE,
            answer_id       VARCHAR(64),
            rating          INTEGER CHECK (rating BETWEEN 1 AND 5),
            feedback_type   VARCHAR(32),
            comment         TEXT,
            correction      TEXT,
            created_at      TIMESTAMPTZ DEFAULT NOW()
        );

        CREATE INDEX idx_feedback_message ON feedback(message_id);

        -- Audit log (append-only, partitioned by month)
        CREATE TABLE IF NOT EXISTS audit_log (
            id              BIGSERIAL,
            timestamp       TIMESTAMPTZ DEFAULT NOW(),
            request_id      VARCHAR(64) NOT NULL,
            session_id      VARCHAR(64),
            event_type      VARCHAR(32) NOT NULL,
            query_hash      VARCHAR(64),
            intent          VARCHAR(32),
            emergency       BOOLEAN DEFAULT FALSE,
            confidence      DECIMAL(4,3),
            response_type   VARCHAR(32),
            model_used      VARCHAR(64),
            prompt_version  VARCHAR(16),
            latency_ms      DECIMAL(10,2),
            metadata        JSONB DEFAULT '{}',
            PRIMARY KEY (id, timestamp)
        ) PARTITION BY RANGE (timestamp);

        -- Create initial partitions
        CREATE TABLE audit_log_2026_01 PARTITION OF audit_log
            FOR VALUES FROM ('2026-01-01') TO ('2026-02-01');
        CREATE TABLE audit_log_2026_02 PARTITION OF audit_log
            FOR VALUES FROM ('2026-02-01') TO ('2026-03-01');
        CREATE TABLE audit_log_2026_03 PARTITION OF audit_log
            FOR VALUES FROM ('2026-03-01') TO ('2026-04-01');
        CREATE TABLE audit_log_2026_04 PARTITION OF audit_log
            FOR VALUES FROM ('2026-04-01') TO ('2026-05-01');
        CREATE TABLE audit_log_2026_05 PARTITION OF audit_log
            FOR VALUES FROM ('2026-05-01') TO ('2026-06-01');

        CREATE INDEX idx_audit_request ON audit_log(request_id);
        CREATE INDEX idx_audit_session ON audit_log(session_id);
        CREATE INDEX idx_audit_timestamp ON audit_log(timestamp);

        -- Documents registry
        CREATE TABLE IF NOT EXISTS documents (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            doc_id          VARCHAR(32) UNIQUE NOT NULL,
            title           VARCHAR(500),
            authors         JSONB DEFAULT '[]',
            publication_date DATE,
            version         VARCHAR(16) DEFAULT '1.0',
            specialties     JSONB DEFAULT '[]',
            content_type    VARCHAR(32),
            authority_level INTEGER DEFAULT 3,
            jurisdiction    VARCHAR(32) DEFAULT 'global',
            source_hash     VARCHAR(64),
            page_count      INTEGER DEFAULT 0,
            ingestion_date  TIMESTAMPTZ DEFAULT NOW(),
            status          VARCHAR(16) DEFAULT 'active',
            metadata        JSONB DEFAULT '{}'
        );

        CREATE INDEX idx_documents_status ON documents(status);
        CREATE INDEX idx_documents_type ON documents(content_type);
    """)


def downgrade() -> None:
    op.execute("""
        DROP TABLE IF EXISTS feedback CASCADE;
        DROP TABLE IF EXISTS messages CASCADE;
        DROP TABLE IF EXISTS conversations CASCADE;
        DROP TABLE IF EXISTS audit_log CASCADE;
        DROP TABLE IF EXISTS documents CASCADE;
    """)

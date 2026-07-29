-- 002_chat_schema.sql
-- Chat persistence schema, ported from v01 migrations/001_chat_schema.sql.
-- Works on both plain PostgreSQL (docker-compose.dev.yml) and Supabase:
-- Supabase-specific grants/RLS are applied conditionally.

-- Chat sessions
CREATE TABLE IF NOT EXISTS chat_sessions (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
    expires_at TIMESTAMPTZ DEFAULT (NOW() + INTERVAL '24 hours') NOT NULL,
    model_preference TEXT DEFAULT 'llama3.2' NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    current_invoice_id TEXT,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Chat messages
CREATE TABLE IF NOT EXISTS chat_messages (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    session_id UUID REFERENCES chat_sessions(id) ON DELETE CASCADE NOT NULL,
    role TEXT CHECK (role IN ('user', 'assistant', 'system', 'tool')) NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb, -- tool_calls, citations, timing, process steps
    created_at TIMESTAMPTZ DEFAULT NOW() NOT NULL
);

-- Files uploaded to sessions
CREATE TABLE IF NOT EXISTS session_files (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    session_id UUID REFERENCES chat_sessions(id) ON DELETE CASCADE NOT NULL,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_size BIGINT,
    mime_type TEXT,
    processing_status TEXT DEFAULT 'pending'
        CHECK (processing_status IN ('pending', 'processed', 'failed')),
    uploaded_at TIMESTAMPTZ DEFAULT NOW() NOT NULL,
    UNIQUE (file_path)
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_chat_sessions_created_at ON chat_sessions (created_at);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_expires_at ON chat_sessions (expires_at);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_invoice_id ON chat_sessions (current_invoice_id);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_id ON chat_messages (session_id);
CREATE INDEX IF NOT EXISTS idx_chat_messages_created_at ON chat_messages (created_at);
CREATE INDEX IF NOT EXISTS idx_chat_messages_role ON chat_messages (role);

CREATE INDEX IF NOT EXISTS idx_session_files_session_id ON session_files (session_id);
CREATE INDEX IF NOT EXISTS idx_session_files_uploaded_at ON session_files (uploaded_at);
CREATE INDEX IF NOT EXISTS idx_session_files_status ON session_files (processing_status);

-- updated_at maintenance
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS update_chat_sessions_updated_at ON chat_sessions;
CREATE TRIGGER update_chat_sessions_updated_at
    BEFORE UPDATE ON chat_sessions
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- Expired-session cleanup (called via SupabaseAdapter.cleanup_expired_sessions)
CREATE OR REPLACE FUNCTION cleanup_expired_sessions()
RETURNS INTEGER AS $$
DECLARE
    deleted_count INTEGER;
BEGIN
    DELETE FROM chat_sessions WHERE expires_at < NOW();
    GET DIAGNOSTICS deleted_count = ROW_COUNT;
    RETURN deleted_count;
END;
$$ LANGUAGE plpgsql;

-- Supabase-only: RLS + role grants. Applied only when the Supabase roles
-- exist so this migration also runs cleanly on plain PostgreSQL.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
        ALTER TABLE chat_sessions ENABLE ROW LEVEL SECURITY;
        ALTER TABLE chat_messages ENABLE ROW LEVEL SECURITY;
        ALTER TABLE session_files ENABLE ROW LEVEL SECURITY;

        DROP POLICY IF EXISTS "Enable all access for chat_sessions" ON chat_sessions;
        CREATE POLICY "Enable all access for chat_sessions" ON chat_sessions FOR ALL USING (true);
        DROP POLICY IF EXISTS "Enable all access for chat_messages" ON chat_messages;
        CREATE POLICY "Enable all access for chat_messages" ON chat_messages FOR ALL USING (true);
        DROP POLICY IF EXISTS "Enable all access for session_files" ON session_files;
        CREATE POLICY "Enable all access for session_files" ON session_files FOR ALL USING (true);

        GRANT ALL ON chat_sessions TO authenticated, anon;
        GRANT ALL ON chat_messages TO authenticated, anon;
        GRANT ALL ON session_files TO authenticated, anon;
        GRANT USAGE ON SCHEMA public TO authenticated, anon;
    END IF;
END
$$;

COMMENT ON TABLE chat_sessions IS 'Chat sessions with configurable expiration and model preferences';
COMMENT ON TABLE chat_messages IS 'Chat messages with role-based structure and metadata for tool calls';
COMMENT ON TABLE session_files IS 'Uploaded files tied to chat sessions with processing status tracking';

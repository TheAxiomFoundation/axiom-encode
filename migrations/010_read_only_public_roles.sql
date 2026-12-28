-- Limit public dashboard roles to reads, including on partial deployments.
-- Keep existing policies and row-level security in place.

DO $$
BEGIN
    IF to_regclass('encodings.encoding_runs') IS NOT NULL THEN
        REVOKE ALL PRIVILEGES ON encodings.encoding_runs FROM anon, authenticated, PUBLIC;
        GRANT SELECT ON encodings.encoding_runs TO anon, authenticated;
    END IF;

    IF to_regclass('telemetry.agent_transcripts') IS NOT NULL THEN
        REVOKE ALL PRIVILEGES ON telemetry.agent_transcripts FROM anon, authenticated, PUBLIC;
        GRANT SELECT ON telemetry.agent_transcripts TO anon, authenticated;
    END IF;

    IF to_regclass('telemetry.sdk_sessions') IS NOT NULL THEN
        REVOKE ALL PRIVILEGES ON telemetry.sdk_sessions FROM anon, authenticated, PUBLIC;
        GRANT SELECT ON telemetry.sdk_sessions TO anon, authenticated;
    END IF;

    IF to_regclass('telemetry.sdk_session_events') IS NOT NULL THEN
        REVOKE ALL PRIVILEGES ON telemetry.sdk_session_events FROM anon, authenticated, PUBLIC;
        GRANT SELECT ON telemetry.sdk_session_events TO anon, authenticated;
    END IF;
END;
$$;

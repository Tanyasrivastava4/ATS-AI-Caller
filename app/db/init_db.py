"""PostgreSQL schema initialization and lightweight session helpers."""

import json
import psycopg
from psycopg.rows import dict_row
from app.config import settings

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS screening_templates (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    round_type TEXT NOT NULL,
    title TEXT NOT NULL,
    conversation_mode TEXT NOT NULL DEFAULT 'hybrid_probing',
    language_mode TEXT NOT NULL DEFAULT 'auto',
    greeting_script TEXT NOT NULL,
    questions_or_topics_json JSONB NOT NULL,
    created_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS call_campaigns (
    campaign_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    creator_id TEXT NOT NULL,
    template_id TEXT REFERENCES screening_templates(id),
    total_candidates INT NOT NULL DEFAULT 0,
    completed_count INT NOT NULL DEFAULT 0,
    failed_count INT NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'running',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS call_sessions (
    call_id TEXT PRIMARY KEY,
    parent_call_id TEXT NULL REFERENCES call_sessions(call_id),
    campaign_id TEXT NULL REFERENCES call_campaigns(campaign_id),
    round_type TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    resume_id TEXT NULL,
    job_id TEXT NOT NULL,
    creator_id TEXT NOT NULL,
    phones_json JSONB NOT NULL,
    active_phone_idx INT NOT NULL DEFAULT 0,
    active_language TEXT NOT NULL DEFAULT 'en',
    provider_call_sid TEXT NULL,
    context_snapshot_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    conversation_plan_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'queued',
    attempt_number INT NOT NULL DEFAULT 1,
    next_retry_at TIMESTAMPTZ NULL,
    duration_seconds INT NULL,
    cand_audio_path TEXT NULL,
    mixed_audio_path TEXT NULL,
    voice_embedding_json JSONB NULL,
    full_transcript_native TEXT NULL,
    full_transcript_en TEXT NULL,
    extracted_data_json JSONB NULL,
    ai_fit_score INT NULL,
    verification_report_json JSONB NULL,
    callback_requested_at TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS call_turns (
    id BIGSERIAL PRIMARY KEY,
    call_id TEXT NOT NULL REFERENCES call_sessions(call_id) ON DELETE CASCADE,
    topic_or_q_id TEXT NOT NULL,
    thread_depth INT NOT NULL DEFAULT 0,
    speaker TEXT NOT NULL,
    detected_language TEXT NOT NULL DEFAULT 'en',
    spoken_text TEXT NOT NULL,
    intent_or_move TEXT NULL,
    turn_start_ms INT NULL,
    turn_end_ms INT NULL,
    response_latency_ms INT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS blocked_contacts (
    id BIGSERIAL PRIMARY KEY,
    candidate_id TEXT NULL,
    phone_number TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (phone_number)
);
"""


def get_conn() -> psycopg.Connection:
    return psycopg.connect(settings.database_url, row_factory=dict_row)


def init_db() -> None:
    """Create all required Phase 1 tables if they do not exist."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(SCHEMA_SQL)
        conn.commit()


def log_turn(
    call_id: str,
    topic_or_q_id: str,
    speaker: str,
    spoken_text: str,
    detected_language: str = "en",
    intent_or_move: str | None = None,
    thread_depth: int = 0,
    response_latency_ms: int | None = None,
) -> None:
    """Persist one conversation turn immediately to PostgreSQL."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO call_turns (
                    call_id, topic_or_q_id, thread_depth, speaker,
                    detected_language, spoken_text, intent_or_move, response_latency_ms
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    call_id,
                    topic_or_q_id,
                    thread_depth,
                    speaker,
                    detected_language,
                    spoken_text,
                    intent_or_move,
                    response_latency_ms,
                ),
            )
        conn.commit()


def create_call_session(
    call_id: str,
    candidate_id: str,
    job_id: str = "job_42",
    creator_id: str = "creator_1",
    resume_id: str | None = "66",
    round_type: str = "screening_r1",
    phones: list[str] | None = None,
    active_language: str = "en",
    context_snapshot: dict | None = None,
    conversation_plan: dict | None = None,
) -> None:
    """Insert a new call_sessions row for an outbound screening call."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO call_sessions (
                    call_id, round_type, candidate_id, resume_id, job_id, creator_id,
                    phones_json, active_phone_idx, active_language,
                    context_snapshot_json, conversation_plan_json, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s::jsonb, %s)
                """,
                (
                    call_id,
                    round_type,
                    candidate_id,
                    resume_id,
                    job_id,
                    creator_id,
                    json.dumps(phones or ["+919800000001"]),
                    0,
                    active_language,
                    json.dumps(context_snapshot or {}, ensure_ascii=False),
                    json.dumps(conversation_plan or {}, ensure_ascii=False),
                    "in_progress",
                ),
            )
        conn.commit()


def save_session_result(
    call_id: str,
    status: str,
    active_language: str,
    extracted: dict,
    full_transcript_native: str | None = None,
    callback_requested_at: str | None = None,
    ai_fit_score: int | None = None,
) -> None:
    """Update final status, transcript, fit score, and extracted fields on a call_session."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE call_sessions
                SET status = %s,
                    active_language = %s,
                    extracted_data_json = %s::jsonb,
                    full_transcript_native = COALESCE(%s, full_transcript_native),
                    callback_requested_at = COALESCE(%s, callback_requested_at),
                    ai_fit_score = COALESCE(%s, ai_fit_score),
                    updated_at = NOW()
                WHERE call_id = %s
                """,
                (
                    status,
                    active_language,
                    json.dumps(extracted, ensure_ascii=False),
                    full_transcript_native,
                    callback_requested_at,
                    ai_fit_score,
                    call_id,
                ),
            )
        conn.commit()

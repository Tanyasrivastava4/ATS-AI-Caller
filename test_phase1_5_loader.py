"""
Phase 1.5 Test: Live Qdrant Pre-Call Loader + Skill-Gap Planner + Personalized Brain & Postgres Storage.
"""

import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.db.init_db import create_call_session, get_conn, init_db
from app.voice_bot.context_loader import DEFAULT_GENAI_JD, QdrantContextLoader
from app.voice_bot.pre_call_planner import build_pre_call_plan
from app.voice_bot.voice_pipeline import GroqBrain, PiperTTS


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "samples" / "phase1_5"

    init_db()
    loader = QdrantContextLoader()
    brain = GroqBrain()
    tts = PiperTTS()

    try:
        # 1. Inspect 3 real candidates from Qdrant with different profiles
        for rid in ["399", "450", "468"]:
            profile = loader.load_by_resume_id(rid)
            plan = build_pre_call_plan(profile, DEFAULT_GENAI_JD)

            print("=" * 88)
            print(f"QDRANT LOADED | resume_id={profile.resume_id} (point={profile.point_id}) | {profile.name}")
            print(f"  Phones (E.164)   : {profile.phones}")
            print(f"  Exp / Role       : {profile.total_experience_years}y | {profile.current_role} @ {profile.current_company}")
            print(f"  Matched Skills   : {plan.matched_must_have} | Nice: {plan.matched_nice_to_have}")
            print(f"  Gap Skills Probe : {plan.missing_must_have}")
            print(f"  Resume Flags     : {plan.resume_flags}")
            print(f"  Greeting (EN)    : {plan.greeting_en}")
            print(f"  Skill Question   : {plan.dynamic_slots[0][1]}")

        # 2. Persist candidate 399's pre-call snapshot & plan to PostgreSQL + synthesize personalized greeting + 1 Brain turn
        strong_profile = loader.load_by_resume_id("399")
        strong_plan = build_pre_call_plan(strong_profile, DEFAULT_GENAI_JD)

        call_id = f"p15_{uuid.uuid4().hex[:8]}"
        create_call_session(
            call_id=call_id,
            candidate_id=strong_profile.candidate_id,
            job_id=strong_plan.job.job_id,
            creator_id=strong_profile.creator_id,
            resume_id=strong_profile.resume_id,
            phones=strong_profile.phones,
            context_snapshot=strong_plan.context_snapshot,
            conversation_plan=strong_plan.conversation_plan,
        )

        greeting_wav = out_dir / "greeting_resume_399.wav"
        tts_res = tts.synthesize(strong_plan.greeting_en, "en", greeting_wav)

        # Simulate candidate responding to personalized greeting
        brain_res = brain.understand(
            transcript="Yes sure, I have 3 minutes. I work on Azure OpenAI and AWS in my current AI role, tell me if you need FastAPI too.",
            detected_lang="en",
            bot_asked=strong_plan.greeting_en,
            already_collected={},
            pending_questions=[q for _, q in strong_plan.dynamic_slots],
            job_facts=strong_plan.job.to_facts_text(),
            candidate_context=strong_plan.to_candidate_context_text(),
        )

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT resume_id, phones_json, context_snapshot_json, conversation_plan_json
                    FROM call_sessions WHERE call_id = %s
                    """,
                    (call_id,),
                )
                row = cur.fetchone()

        print("\n" + "=" * 88)
        print(f"POSTGRES PRE-CALL PERSISTENCE & PERSONALIZED TURN (call_id={call_id})")
        print(f"  DB resume_id    : {row['resume_id']} | phones_json={row['phones_json']}")
        print(f"  DB snapshot name: {row['context_snapshot_json']['candidate']['name']} | exp={row['context_snapshot_json']['candidate']['total_experience_years']}")
        print(f"  DB plan gaps    : {row['conversation_plan_json']['missing_must_have']}")
        print(f"  Greeting WAV    : {greeting_wav.name} ({tts_res.audio_duration_s:.2f}s audio in {tts_res.elapsed_s:.2f}s)")
        print(f"  Brain ({brain_res.elapsed_s:.2f}s): intent={brain_res.intent} | extracted={brain_res.extracted_info}")
        print(f"  Priya Reply     : {brain_res.reply_text}")
    finally:
        loader.close()
        brain.close()


if __name__ == "__main__":
    main()

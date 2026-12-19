"""
Full Multi-Turn Screening Call Simulation + PostgreSQL Logging (Local CPU STT + Groq Brain + Piper TTS).
Runs 2 realistic real-audio calls end-to-end and verifies call_sessions + call_turns rows in PostgreSQL.
"""

import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.db.init_db import get_conn, init_db
from app.voice_bot.call_orchestrator import GREETING_TEXT_EN, ScreeningCallOrchestrator
from app.voice_bot.voice_pipeline import GroqBrain, LocalWhisperSTT, PiperTTS

SCENARIOS = [
    {
        "name": "Call A: Complete Multi-Turn English Call (FAQ -> Skills -> CTC -> Notice -> Hybrid/JD Mail Close)",
        "candidate_id": "cand_real_en_01",
        "clips": [
            "clip3_14350.wav",   # FAQ: remote or office?
            "clip1_14316.wav",   # Skills: FastAPI, Streamlit, LangChain, LangGraph, HF, Docker, AWS
            "clip4_14413.wav",   # CTC: 12 LPA current, 16 LPA expected
            "clip2_14330.wav",   # Notice: 60 days fixed
            "clip14_155112.wav", # Hybrid/WFO+WFH confirmed + email JD + compensation FAQ -> close!
        ],
    },
    {
        "name": "Call B: Hindi/Hinglish Switch + Multi-Slot Jump + 5 PM Callback Request",
        "candidate_id": "cand_real_hi_02",
        "clips": [
            "clip5_151821.wav",  # Hindi: 12L current + 16L expected + 60d negotiable (skips directly to remaining slots!)
            "clip6_151840.wav",  # Hindi: Docker + AWS + busy -> callback at 5 PM
        ],
    },
]


def verify_db(call_id: str) -> None:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT status, active_language, ai_fit_score, callback_requested_at, extracted_data_json
                FROM call_sessions WHERE call_id = %s
                """,
                (call_id,),
            )
            sess = cur.fetchone()
            cur.execute("SELECT COUNT(*) AS cnt FROM call_turns WHERE call_id = %s", (call_id,))
            turns_cnt = cur.fetchone()["cnt"]

    print(f"  [PostgreSQL Verified] call_id={call_id} | call_turns={turns_cnt}")
    print(
        f"    status={sess['status']} | lang={sess['active_language']} "
        f"| ai_fit_score={sess['ai_fit_score']} | callback={sess['callback_requested_at']}"
    )
    print("    extracted_data_json:", json.dumps(sess["extracted_data_json"], ensure_ascii=False))


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    real_dir = base_dir / "samples" / "real"
    runs_dir = base_dir / "samples" / "call_runs"

    init_db()
    stt = LocalWhisperSTT()
    brain = GroqBrain()
    tts = PiperTTS()

    try:
        for sc in SCENARIOS:
            call_id = f"call_{uuid.uuid4().hex[:8]}"
            orch = ScreeningCallOrchestrator(
                call_id=call_id,
                candidate_id=sc["candidate_id"],
                stt=stt,
                brain=brain,
                tts=tts,
                audio_out_dir=runs_dir / call_id,
            )
            greeting_wav = orch.start()
            print("\n" + "=" * 88)
            print(f"{sc['name']} (call_id={call_id})")
            print("=" * 88)
            print(f"  [Turn 0 BOT en -> {greeting_wav.name}]: {GREETING_TEXT_EN}")

            for clip_name in sc["clips"]:
                if orch.done:
                    break
                turn = orch.step_audio(real_dir / clip_name)
                print(
                    f"  [Turn {turn.turn_num} | {turn.clip_name}] "
                    f"STT {turn.stt_s:.2f}s + Brain {turn.brain_s:.2f}s + TTS {turn.tts_s:.2f}s | intent={turn.intent}"
                )
                print(f"    CANDIDATE : {turn.transcript}")
                print(f"    BOT ({turn.reply_lang})  : {turn.reply_text} -> [{turn.reply_wav.name}]")

            if not orch.done:
                orch.finalize()
            verify_db(call_id)
    finally:
        brain.close()


if __name__ == "__main__":
    main()

"""Phase 1 Step 1 test: creates PostgreSQL tables, caches all Piper prompts, and runs Round 1 simulation."""

import argparse
import json
import time
import uuid

from app.db.init_db import get_conn, init_db, log_turn, save_session_result
from app.voice_bot.audio_cache import PromptAudioCache
from app.voice_bot.r1_state_machine import PROMPTS, Round1State


def seed_template_and_session(call_id: str) -> None:
    tpl_id = "tpl_python_r1_v1"
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO screening_templates (
                    id, job_id, round_type, title, conversation_mode, language_mode,
                    greeting_script, questions_or_topics_json, created_by
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    tpl_id,
                    "job_42",
                    "screening_r1",
                    "Python Backend Screening R1",
                    "hybrid_probing",
                    "auto",
                    PROMPTS["greeting"]["en"],
                    json.dumps(list(PROMPTS.keys())),
                    "creator_1",
                ),
            )
            cur.execute(
                """
                INSERT INTO call_sessions (
                    call_id, round_type, candidate_id, resume_id, job_id, creator_id,
                    phones_json, active_phone_idx, active_language, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s)
                """,
                (
                    call_id,
                    "screening_r1",
                    "cand_demo_901",
                    "66",
                    "job_42",
                    "creator_1",
                    json.dumps(["+919800000001", "+919900000002"]),
                    0,
                    "en",
                    "in_progress",
                ),
            )
        conn.commit()


def play_prompt(cache: PromptAudioCache, state: Round1State, prompt_keys: list[str]) -> None:
    for key in prompt_keys:
        wav_path = cache.path_for(key, state.active_language)
        text = PROMPTS[key][state.active_language]
        log_turn(state.call_id, state.current_step()["id"] if not key.endswith("bye") else key, "bot", text, state.active_language)
        print(f"  [BOT | {state.active_language} | {wav_path.name}] {text}")


def run_scripted_demo(cache: PromptAudioCache) -> None:
    call_id = f"sim_{uuid.uuid4().hex[:8]}"
    seed_template_and_session(call_id)
    state = Round1State(call_id=call_id)

    print(f"\n=== Running Automated Round 1 Simulation (call_id={call_id}) ===")
    play_prompt(cache, state, ["greeting"])

    scripted_inputs = [
        ("Is this remote or hybrid?", "en"),
        ("Yes, now is fine.", "en"),
        ("Currently building Python APIs at Intileo, looking for senior backend work.", "en"),
        ("It depends on the overall offer.", "en"),
        ("Twelve lakhs per year.", "en"),
        ("मेरा एक्सपेक्टेड सीटीसी सोलह लाख है।", "hi"),
        ("साठ दिन का नोटिस है।", "hi"),
        ("हाँ बिल्कुल।", "hi"),
        ("Yes, I have deployed FastAPI and Docker in production.", "en"),
    ]

    for cand_text, lang in scripted_inputs:
        t0 = time.perf_counter()
        decision = state.handle_utterance(cand_text, detected_lang=lang)
        latency_ms = max(1, int((time.perf_counter() - t0) * 1000))
        q_id = state.current_step()["id"] if state.step_idx < 7 else "done"
        log_turn(call_id, q_id, "candidate", cand_text, lang, decision.intent, response_latency_ms=latency_ms)
        print(f"[CAND | {lang} | {latency_ms}ms | intent={decision.intent}] {cand_text}")
        if decision.next_prompt_keys:
            play_prompt(cache, state, decision.next_prompt_keys)
        if decision.done:
            save_session_result(call_id, decision.final_status, state.active_language, state.answers)
            break

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS cnt FROM call_turns WHERE call_id = %s", (call_id,))
            turn_count = cur.fetchone()["cnt"]
            cur.execute("SELECT status, active_language, extracted_data_json FROM call_sessions WHERE call_id = %s", (call_id,))
            row = cur.fetchone()

    print("\n=== PostgreSQL Verification Result ===")
    print(f"call_turns saved: {turn_count}")
    print(f"call_sessions -> status={row['status']} | final_lang={row['active_language']}")
    print("extracted_data_json:", json.dumps(row["extracted_data_json"], ensure_ascii=False, indent=2))


def run_interactive(cache: PromptAudioCache) -> None:
    call_id = f"cli_{uuid.uuid4().hex[:8]}"
    seed_template_and_session(call_id)
    state = Round1State(call_id=call_id)
    print(f"\n=== Interactive Round 1 Chat (call_id={call_id}) | Type 'quit' to exit ===")
    play_prompt(cache, state, ["greeting"])

    while True:
        user_text = input("\n[YOU] > ").strip()
        if user_text.lower() in ("quit", "exit"):
            break
        lang = "hi" if any("\u0900" <= ch <= "\u097f" for ch in user_text) or "hindi" in user_text.lower() else "en"
        decision = state.handle_utterance(user_text, detected_lang=lang)
        log_turn(call_id, "interactive", "candidate", user_text, lang, decision.intent)
        if decision.next_prompt_keys:
            play_prompt(cache, state, decision.next_prompt_keys)
        if decision.done:
            save_session_result(call_id, decision.final_status, state.active_language, state.answers)
            print("\n[SAVED ANSWERS]:", json.dumps(state.answers, ensure_ascii=False, indent=2))
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true", help="Chat interactively in terminal")
    args = parser.parse_args()

    init_db()
    print("[OK] PostgreSQL schema ready (5 tables initialized).")

    cache = PromptAudioCache()
    generated, secs = cache.ensure_all_cached()
    print(f"[OK] Prompt cache ready: {generated} new WAV files generated in {secs:.2f}s ({len(PROMPTS)*2} total EN+HI).")

    if args.interactive:
        run_interactive(cache)
    else:
        run_scripted_demo(cache)


if __name__ == "__main__":
    main()

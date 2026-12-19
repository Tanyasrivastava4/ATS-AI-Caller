"""
Interactive Live Microphone Call with Priya.
Supports BOTH:
  - Default / Qdrant Pre-Call screening mode:
      ./.venv/bin/python live_mic_call.py --stt groq [--resume-id 399]
  - Mode #1 Dynamic User-Provided Questions (Name Confirm -> Custom Questions -> Counter-Q & Retry):
      ./.venv/bin/python live_mic_call.py --stt groq --custom-qa
      ./.venv/bin/python live_mic_call.py --stt groq --questions-file my_questions.json --candidate "Rahul"
"""

import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.db.init_db import get_conn, init_db
from app.voice_bot.call_orchestrator import GREETING_TEXT_EN, ScreeningCallOrchestrator
from app.voice_bot.context_loader import DEFAULT_GENAI_JD, QdrantContextLoader
from app.voice_bot.dynamic_qa import (
    CustomQuestion,
    DynamicCallConfig,
    DynamicQABrain,
    DynamicQAOrchestrator,
    load_screening_template,
)
from app.voice_bot.live_mic import StreamingSileroVAD, capture_speech_turn, play_wav
from app.voice_bot.pre_call_planner import build_pre_call_plan
from app.voice_bot.voice_pipeline import GroqBrain, PiperTTS, build_stt_engine


def _collect_interactive_questions() -> tuple[str, str, list[CustomQuestion]]:
    print("\n--- Enter Your Custom Questions (Mode #1) ---")
    cand_name = input("Candidate Name to confirm [Rahul Verma]: ").strip() or "Rahul Verma"
    role_name = input("Job Role [GenAI / Python Developer]: ").strip() or "GenAI / Python Developer"
    print("Type your questions one by one (leave blank & press Enter when finished):")
    questions: list[CustomQuestion] = []
    idx = 1
    while True:
        q_text = input(f"  Question {idx}: ").strip()
        if not q_text:
            break
        questions.append(CustomQuestion(id=f"q{idx}", question=q_text, max_retries=2))
        idx += 1
    if not questions:
        questions = [
            CustomQuestion(id="q1", question="What is your current and expected CTC in LPA?", max_retries=2),
            CustomQuestion(id="q2", question="What is your notice period in days and is it negotiable?", max_retries=2),
            CustomQuestion(id="q3", question="Are you comfortable with our Hybrid Noida setup?", max_retries=2),
        ]
        print("  (Using 3 default questions since none were typed.)")
    return cand_name, role_name, questions


def main() -> None:
    parser = argparse.ArgumentParser(description="Live interactive mic call with Priya")
    parser.add_argument("--stt", choices=["local_cpu", "groq"], default=None, help="STT backend override")
    parser.add_argument("--resume-id", type=str, default=None, help="Optional Qdrant resume_id for personalized call")
    parser.add_argument("--custom-qa", action="store_true", help="Run Mode #1 Dynamic Custom Questions interactively")
    parser.add_argument("--questions-file", type=str, default=None, help="JSON file of custom questions for Mode #1")
    parser.add_argument("--template-id", type=str, default=None, help="Load saved custom questions template from Postgres (e.g. tpl_dynamic_custom)")
    parser.add_argument("--candidate", type=str, default=None, help="Candidate name for Mode #1 confirmation")
    parser.add_argument("--no-speaker", action="store_true", help="Skip speaker playback (print only)")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    call_id = f"mic_{uuid.uuid4().hex[:8]}"
    out_dir = base_dir / "samples" / "call_runs" / call_id

    init_db()
    use_dynamic_qa = bool(args.custom_qa or args.questions_file or args.template_id)

    plan = None
    candidate_id = "cand_live_mic"
    if args.resume_id:
        loader = QdrantContextLoader()
        try:
            profile = loader.load_by_resume_id(args.resume_id)
            plan = build_pre_call_plan(profile, DEFAULT_GENAI_JD)
            candidate_id = profile.candidate_id
            print(f"[Qdrant] Loaded resume_id={args.resume_id} ({profile.name}) | Gaps={plan.missing_must_have}")
        finally:
            loader.close()

    dyn_config = None
    if use_dynamic_qa:
        if args.template_id:
            questions = load_screening_template(args.template_id)
            cand_name = args.candidate or (plan.candidate.name if plan else "Rahul Verma")
            role_name = plan.job.role if plan else "Python Developer"
            print(f"[Postgres] Loaded template={args.template_id} ({len(questions)} questions)")
        elif args.questions_file:
            raw_qs = json.loads(Path(args.questions_file).read_text(encoding="utf-8"))
            questions = [CustomQuestion.from_dict(item, i) for i, item in enumerate(raw_qs, 1)]
            cand_name = args.candidate or (plan.candidate.name if plan else "Rahul Verma")
            role_name = plan.job.role if plan else "GenAI / Python Developer"
        else:
            cand_name, role_name, questions = _collect_interactive_questions()
        dyn_config = DynamicCallConfig(
            candidate_name=cand_name,
            role=role_name,
            company="Intileo Technologies",
            job_facts=plan.job.to_facts_text() if plan else DEFAULT_GENAI_JD.to_facts_text(),
            questions=questions,
            template_id=args.template_id or "tpl_dynamic_custom",
            candidate_id=candidate_id,
            resume_id=plan.candidate.resume_id if plan else None,
            phones=plan.candidate.phones if plan else ["+919800000001"],
        )

    print("[Init] Loading Silero VAD, STT, Brain, and Piper Voices...", flush=True)
    vad = StreamingSileroVAD()
    stt = build_stt_engine(args.stt)
    tts = PiperTTS()
    brain = DynamicQABrain() if use_dynamic_qa else GroqBrain()

    if use_dynamic_qa and dyn_config is not None:
        orch = DynamicQAOrchestrator(
            call_id=call_id,
            config=dyn_config,
            brain=brain,
            tts=tts,
            audio_out_dir=out_dir,
            stt=stt,
        )
    else:
        orch = ScreeningCallOrchestrator(
            call_id=call_id,
            candidate_id=candidate_id,
            stt=stt,
            brain=brain,
            tts=tts,
            audio_out_dir=out_dir,
            plan=plan,
        )

    try:
        greeting_wav = orch.start()
        greeting_text = orch.last_bot_text if use_dynamic_qa else (plan.greeting_en if plan else GREETING_TEXT_EN)
        print("\n" + "=" * 80)
        print(f"LIVE CALL STARTED (call_id={call_id} | mode={'Mode#1 DynamicQA' if use_dynamic_qa else 'R1'} | STT={stt.model_size})")
        print("Speak after Priya finishes. Pause ~1.1s when done. Press Ctrl+C to end.")
        print("=" * 80)
        print(f"\n[PRIYA]: {greeting_text}")
        if not args.no_speaker:
            play_wav(greeting_wav)

        silence_retries = 0
        while not orch.done:
            turn_wav = out_dir / f"turn_{orch.turn_num + 1:02d}_cand_mic.wav"
            print("\n[Mic] Listening... speak now.", flush=True)
            captured = capture_speech_turn(turn_wav, vad=vad, no_speech_timeout_s=12.0, verbose=True)
            if captured is None:
                silence_retries += 1
                print("[Mic] No speech heard.", flush=True)
                if silence_retries >= 2:
                    print("[Call] Ending due to silence.")
                    break
                continue

            silence_retries = 0
            turn = orch.step_audio(captured.wav_path)
            total_s = round(turn.stt_s + turn.brain_s + turn.tts_s, 2)
            label = getattr(turn, "decision", None) or getattr(turn, "intent", "")
            print(f"[YOU]  : {turn.transcript}")
            print(f"[INFO] : {label} | lang={turn.reply_lang} | total={total_s:.2f}s (STT {turn.stt_s:.2f}s + Brain {turn.brain_s:.2f}s + TTS {turn.tts_s:.2f}s)")
            print(f"[PRIYA]: {turn.reply_text}")
            if not args.no_speaker:
                play_wav(turn.reply_wav)

        if not orch.done:
            if orch.final_status == "in_progress":
                orch.final_status = "no_answer_silence" if silence_retries >= 2 else "ended_early"
            orch.finalize()

        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status, active_language, ai_fit_score, callback_requested_at, extracted_data_json FROM call_sessions WHERE call_id=%s",
                    (call_id,),
                )
                row = cur.fetchone()
        print("\n" + "=" * 80)
        print(f"CALL FINISHED | call_id={call_id} | status={row['status']} | score={row['ai_fit_score']} | callback={row['callback_requested_at']}")
        print("EXTRACTED:", json.dumps(row["extracted_data_json"], ensure_ascii=False, indent=2))
        print(f"Audio saved in: {out_dir}")
    except KeyboardInterrupt:
        print("\n[Call interrupted by user]")
        if not orch.done:
            if orch.final_status == "in_progress":
                orch.final_status = "interrupted"
            orch.finalize()
    finally:
        brain.close()
        if hasattr(stt, "close"):
            stt.close()


if __name__ == "__main__":
    main()

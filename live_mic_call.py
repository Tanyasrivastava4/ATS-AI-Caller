"""
Interactive Live Microphone Call with Priya.
Supports BOTH:
  - Default / Qdrant Pre-Call screening mode:
      ./.venv/bin/python live_mic_call.py --stt groq [--resume-id 399]
  - Mode #1 Dynamic User-Provided Questions (Name Confirm -> Custom Questions -> Counter-Q & Retry):
      ./.venv/bin/python live_mic_call.py --stt groq --custom-qa
      ./.venv/bin/python live_mic_call.py --stt groq --questions-file my_questions.json --candidate "Rahul"
  - Mode #2 Intelligent Adaptive Interview (Mixed Provided OR Auto JD+Qdrant Questions + Follow-Ups):
      ./.venv/bin/python live_mic_call.py --stt groq --mode intelligent --resume-id 399 [--jd-file /path/to/jd.pdf]
      ./.venv/bin/python live_mic_call.py --stt groq --mode intelligent --questions-file mixed_questions.json --resume-id 399
"""

import argparse
import json
import re
import sys
import uuid
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import settings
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
from app.voice_bot.intelligent_qa import (
    IntelligentCallConfig,
    IntelligentQABrain,
    IntelligentQAOrchestrator,
)
from app.voice_bot.live_mic import StreamingSileroVAD, capture_speech_turn, play_wav
from app.voice_bot.pre_call_planner import build_pre_call_plan
from app.voice_bot.question_assistant import QuestionAssistant
from app.voice_bot.question_planner import (
    PlannedInterview,
    build_mixed_interview_plan,
    load_candidate_from_file,
    load_jd_requirement,
    refine_interview_plan,
    save_intelligent_template,
)
from app.voice_bot.voice_pipeline import (
    DEVANAGARI_RE,
    GROQ_CHAT_URL,
    GroqBrain,
    PiperTTS,
    TTSResult,
    build_stt_engine,
)

ROMAN_HINGLISH_WORDS = {
    "haan", "han", "nahi", "nhi", "mera", "meri", "mere", "main", "mein", "hoon", "hu",
    "hai", "hain", "kya", "batao", "bataiye", "pehle", "kitna", "kitne", "kab", "kahan",
    "kaha", "kar", "karna", "sakta", "sakti", "chalega", "dono", "abhi", "aap", "ji",
    "theek", "thik", "baad", "baje", "kaam", "din", "kyunki", "samajh", "baat",
}


def _to_devanagari_hinglish(text: str) -> str:
    """Transliterate typed Roman Hinglish into Devanagari so Hindi Piper speaks cleanly."""
    if not settings.groq_api_key:
        return text
    payload: dict = {
        "model": settings.groq_llm_model,
        "temperature": 0.0,
        "max_tokens": 120,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Convert the user's Roman Hinglish/Hindi sentence into natural Devanagari Hindi "
                    "for speech synthesis. Keep digits as numbers (e.g. 30, 12) and spell English "
                    "tech/HR/city words phonetically in Devanagari (e.g. नोएडा, नोटिस पीरियड, एडब्ल्यूएस). "
                    "Return ONLY the converted text, nothing else."
                ),
            },
            {"role": "user", "content": text},
        ],
    }
    if "qwen3" in settings.groq_llm_model:
        payload["reasoning_effort"] = "none"
    elif "gpt-oss" in settings.groq_llm_model:
        payload["reasoning_effort"] = "low"
    try:
        resp = httpx.post(
            GROQ_CHAT_URL,
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            json=payload,
            timeout=8.0,
        )
        resp.raise_for_status()
        out = (resp.json()["choices"][0]["message"].get("content") or "").strip()
        out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL).strip()
        return out or text
    except Exception:
        return text


def _synthesize_typed_candidate_turn(typed_text: str, tts: PiperTTS, out_wav: Path) -> TTSResult:
    """Convert typed candidate answer (EN, Hindi, or Roman Hinglish) into a candidate WAV turn."""
    clean = typed_text.strip()
    explicit_hi = False
    if clean.lower().startswith("hi:"):
        explicit_hi = True
        clean = clean[3:].strip()

    if DEVANAGARI_RE.search(clean):
        return tts.synthesize(clean, "hi", out_wav)

    tokens = re.findall(r"[a-z]+", clean.lower())
    hi_hits = sum(1 for tok in tokens if tok in ROMAN_HINGLISH_WORDS)
    if explicit_hi or hi_hits >= 2:
        deva = _to_devanagari_hinglish(clean)
        use_lang = "hi" if DEVANAGARI_RE.search(deva) else "en"
        return tts.synthesize(deva, use_lang, out_wav)

    return tts.synthesize(clean, "en", out_wav)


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


def _print_planned_topics(planned: PlannedInterview, version_label: str) -> None:
    print(f"\n[Planner] Draft Questions ({version_label} | source={planned.source_mode} | {len(planned.topics)} topics):")
    if planned.refinement_note:
        print(f"  Changes applied: {planned.refinement_note}")
    for idx, t in enumerate(planned.topics, 1):
        cond = f" | trigger_if={t.trigger_if}" if t.trigger_if else ""
        print(f"  {idx}. [{t.id} | {t.category} | max_fu={t.max_follow_ups}{cond}] {t.question}")
        print(f"     -> Criteria: {t.answer_criteria}")
        print(f"     -> Follow-up: {t.follow_up_hint}")


def _interactive_review_plan(
    planned: PlannedInterview,
    plan_only: bool = False,
) -> PlannedInterview | None:
    """Allow recruiter to approve or iteratively refine questions before dialing/saving."""
    version = 1
    _print_planned_topics(planned, f"v{version}")
    action_label = "save questions" if plan_only else "start call"
    while True:
        try:
            ans = input(
                f"\nApprove & {action_label}? (Press Enter/'yes' to {action_label}, type changes e.g. 'increase complexity', or 'exit'): > "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            return None if isinstance(sys.exc_info()[1], KeyboardInterrupt) else planned
        low = ans.lower()
        if low in {"", "y", "yes", "ok", "approve", "start", "save"}:
            return planned
        if low in {"exit", "quit", "cancel", "stop"}:
            return None
        print("[Planner] Refining questions based on your feedback...", flush=True)
        planned = refine_interview_plan(planned, ans)
        version += 1
        _print_planned_topics(planned, f"v{version}")


def _run_ai_assistant_session(
    jd_req,
    jd_resp: str,
    profile,
    plan_only: bool = False,
    mix_strategy: str = "given",
) -> PlannedInterview | None:
    """Interactive multi-turn AI Assistant conversation using Dynamic Prompting."""
    assistant = QuestionAssistant(job=jd_req, extra_responsibilities=jd_resp, candidate=profile)
    print("\n" + "=" * 80)
    print("[AI ASSISTANT]: " + assistant.opening_prompt())
    print("=" * 80)
    action_hint = "approve/save" if plan_only else "approve/start call"
    while True:
        try:
            msg = input(f"\n[YOU -> AI ASSISTANT] (type request, '{action_hint}', or 'exit'): > ").strip()
        except (EOFError, KeyboardInterrupt):
            return assistant.current_plan(mix_strategy) if (assistant.topics and not isinstance(sys.exc_info()[1], KeyboardInterrupt)) else None
        if not msg:
            continue
        if msg.lower() in {"exit", "quit", "cancel", "stop"}:
            return None
        turn = assistant.step(msg)
        print(f"\n[AI ASSISTANT]: {turn.assistant_message}")
        if turn.action == "APPROVED" and turn.plan is not None:
            return assistant.current_plan(mix_strategy)
        if turn.topics:
            for idx, t in enumerate(turn.topics, 1):
                cond = f" | trigger_if={t.trigger_if}" if t.trigger_if else ""
                print(f"  {idx}. [{t.id} | {t.category} | max_fu={t.max_follow_ups}{cond}] {t.question}")
                print(f"     -> Criteria: {t.answer_criteria}")
                print(f"     -> Follow-up: {t.follow_up_hint}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live interactive mic call with Priya")
    parser.add_argument("--stt", choices=["local_cpu", "groq"], default=None, help="STT backend override")
    parser.add_argument("--mode", choices=["auto", "r1", "dynamic", "intelligent"], default="auto", help="Call engine mode (Mode #2 = intelligent)")
    parser.add_argument("--lang", choices=["auto", "en", "hi"], default="auto", help="Speech recognition language mode (default: auto for EN/HI/Hinglish)")
    parser.add_argument("--skip-lang-check", action="store_true", help="Skip Turn-1 'English, Hindi, or both?' check in Mode #1/#2")
    parser.add_argument("--resume-id", type=str, default=None, help="Optional Qdrant resume_id for personalized call & JD skill comparison")
    parser.add_argument("--resume-file", type=str, default=None, help="Optional uploaded candidate resume (.pdf, .txt, .json) for JD vs Resume planning")
    parser.add_argument("--jd-file", type=str, default=None, help="Optional JD file (.pdf, .json, .txt) — skills & facts auto-extracted")
    parser.add_argument("--jd-text", type=str, default=None, help="Optional raw JD text snippet")
    parser.add_argument("--ai-assistant", action="store_true", help="Interactive multi-turn AI Assistant chat to ask & pick question types/mix/edits before calling")
    parser.add_argument("--copilot", dest="ai_assistant", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mix-strategy", choices=["interleaved", "given"], default="interleaved", help="Mode #2 question ordering")
    parser.add_argument("--num-questions", type=int, default=6, help="Number of auto-generated Mode #2 questions when none supplied")
    parser.add_argument("--review", action="store_true", help="Interactively review/refine Mode #2 questions before starting call (ON by default)")
    parser.add_argument("--no-review", action="store_true", help="Skip Mode #2 interactive review and start immediately")
    parser.add_argument("--plan-only", action="store_true", help="Generate/review/refine Mode #2 questions, save to PostgreSQL, and exit without starting a call")
    parser.add_argument("--custom-qa", action="store_true", help="Run Mode #1 Dynamic Custom Questions interactively")
    parser.add_argument("--questions-file", type=str, default=None, help="JSON file of custom or Mode #2 mixed questions")
    parser.add_argument("--template-id", type=str, default=None, help="Load saved custom questions template from Postgres (e.g. tpl_dynamic_custom)")
    parser.add_argument("--candidate", type=str, default=None, help="Candidate name for confirmation")
    parser.add_argument("--text-audio", action="store_true", help="Type candidate replies in terminal and convert to WAV audio -> STT -> Brain (office-silent mode)")
    parser.add_argument("--no-speaker", action="store_true", help="Skip speaker playback (print only)")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    call_id = f"mic_{uuid.uuid4().hex[:8]}"
    out_dir = base_dir / "samples" / "call_runs" / call_id

    init_db()
    use_intelligent_qa = (
        args.mode == "intelligent"
        or (args.mode == "auto" and bool(args.jd_file or args.jd_text or args.plan_only or args.ai_assistant or args.resume_file) and not args.custom_qa)
    )
    use_dynamic_qa = (not use_intelligent_qa) and (
        args.mode == "dynamic" or bool(args.custom_qa or args.questions_file or args.template_id)
    )

    jd_req, jd_resp = load_jd_requirement(jd_file=args.jd_file, jd_text=args.jd_text)
    if args.jd_file or args.jd_text:
        print(f"[JD] Loaded role={jd_req.role} | must_have={jd_req.must_have_skills}")

    profile = None
    plan = None
    candidate_id = "cand_live_mic"
    if args.resume_id:
        loader = QdrantContextLoader()
        try:
            profile = loader.load_by_resume_id(args.resume_id)
            plan = build_pre_call_plan(profile, jd_req)
            candidate_id = profile.candidate_id
            print(
                f"[Qdrant] Loaded resume_id={args.resume_id} ({profile.name}) | "
                f"Matched={plan.matched_must_have} | Gaps={plan.missing_must_have}"
            )
        finally:
            loader.close()
    elif args.resume_file:
        profile = load_candidate_from_file(args.resume_file)
        plan = build_pre_call_plan(profile, jd_req)
        candidate_id = profile.candidate_id
        print(
            f"[Resume] Loaded {args.resume_file} ({profile.name}) | "
            f"Matched={plan.matched_must_have} | Gaps={plan.missing_must_have}"
        )

    intel_config = None
    dyn_config = None
    if use_intelligent_qa:
        provided_qs = None
        if args.questions_file:
            provided_qs = json.loads(Path(args.questions_file).read_text(encoding="utf-8"))
        elif args.custom_qa:
            _, _, custom_qs = _collect_interactive_questions()
            provided_qs = [q.to_dict() for q in custom_qs]

        cand_name = args.candidate or (profile.name if profile else "Rahul Verma")
        if args.ai_assistant and not provided_qs:
            planned = _run_ai_assistant_session(
                jd_req=jd_req,
                jd_resp=jd_resp,
                profile=profile,
                plan_only=args.plan_only,
                mix_strategy=args.mix_strategy,
            )
            if planned is None:
                print("[AI Assistant] Cancelled before saving/dialing.")
                return
        else:
            print("[Planner] Building Mode #2 mixed interview plan...", flush=True)
            planned = build_mixed_interview_plan(
                job=jd_req,
                candidate=profile,
                provided_questions=provided_qs,
                extra_responsibilities=jd_resp,
                mix_strategy=args.mix_strategy,
                target_count=args.num_questions,
            )
            should_review = (not args.no_review) or args.review or args.plan_only
            if should_review:
                reviewed = _interactive_review_plan(planned, plan_only=args.plan_only)
                if reviewed is None:
                    print("[Planner] Cancelled before saving/dialing.")
                    return
                planned = reviewed
            else:
                _print_planned_topics(planned, "auto")

        intel_config = IntelligentCallConfig(
            plan=planned,
            candidate_name=cand_name,
            template_id=args.template_id or f"tpl_mode2_{planned.source_mode}",
            candidate_id=candidate_id,
            resume_id=profile.resume_id if profile else None,
            phones=profile.phones if profile else ["+919800000001"],
            ask_language_preference=not args.skip_lang_check,
        )
        if args.plan_only:
            greeting_script = (
                f"Hello, am I speaking with {cand_name}? "
                f"This is Priya calling from {planned.job.company} regarding the {planned.job.role} role."
            )
            save_intelligent_template(
                template_id=intel_config.template_id,
                plan=planned,
                greeting_script=greeting_script,
                created_by=intel_config.creator_id,
            )
            print(
                f"\n[Planner] Saved approved plan to PostgreSQL "
                f"(template_id={intel_config.template_id}, topics={len(planned.topics)}) — exiting (--plan-only)."
            )
            return
    elif use_dynamic_qa:
        if args.template_id:
            questions = load_screening_template(args.template_id)
            cand_name = args.candidate or (plan.candidate.name if plan else "Rahul Verma")
            role_name = plan.job.role if plan else jd_req.role
            print(f"[Postgres] Loaded template={args.template_id} ({len(questions)} questions)")
        elif args.questions_file:
            raw_qs = json.loads(Path(args.questions_file).read_text(encoding="utf-8"))
            questions = [CustomQuestion.from_dict(item, i) for i, item in enumerate(raw_qs, 1)]
            cand_name = args.candidate or (plan.candidate.name if plan else "Rahul Verma")
            role_name = plan.job.role if plan else jd_req.role
        else:
            cand_name, role_name, questions = _collect_interactive_questions()
        dyn_config = DynamicCallConfig(
            candidate_name=cand_name,
            role=role_name,
            company=jd_req.company,
            job_facts=plan.job.to_facts_text() if plan else jd_req.to_facts_text(),
            questions=questions,
            template_id=args.template_id or "tpl_dynamic_custom",
            candidate_id=candidate_id,
            resume_id=plan.candidate.resume_id if plan else None,
            phones=plan.candidate.phones if plan else ["+919800000001"],
            ask_language_preference=not args.skip_lang_check,
        )

    print("[Init] Loading Silero VAD, STT, Brain, and Piper Voices...", flush=True)
    vad = None if args.text_audio else StreamingSileroVAD()
    stt = build_stt_engine(args.stt)
    tts = PiperTTS()

    stt_lang = None if args.lang == "auto" else args.lang
    if use_intelligent_qa and intel_config is not None:
        brain = IntelligentQABrain()
        orch = IntelligentQAOrchestrator(
            call_id=call_id,
            config=intel_config,
            brain=brain,
            tts=tts,
            audio_out_dir=out_dir,
            stt=stt,
            stt_language=stt_lang,
        )
        mode_label = f"Mode#2 Intelligent ({intel_config.plan.source_mode})"
    elif use_dynamic_qa and dyn_config is not None:
        brain = DynamicQABrain()
        orch = DynamicQAOrchestrator(
            call_id=call_id,
            config=dyn_config,
            brain=brain,
            tts=tts,
            audio_out_dir=out_dir,
            stt=stt,
            stt_language=stt_lang,
        )
        mode_label = "Mode#1 DynamicQA"
    else:
        brain = GroqBrain()
        orch = ScreeningCallOrchestrator(
            call_id=call_id,
            candidate_id=candidate_id,
            stt=stt,
            brain=brain,
            tts=tts,
            audio_out_dir=out_dir,
            plan=plan,
            stt_language=stt_lang,
        )
        mode_label = "R1"

    try:
        greeting_wav = orch.start()
        greeting_text = (
            orch.last_bot_text
            if (use_dynamic_qa or use_intelligent_qa)
            else (plan.greeting_en if plan else GREETING_TEXT_EN)
        )
        input_mode = "Text->WAV->STT" if args.text_audio else "Mic"
        print("\n" + "=" * 80)
        print(f"LIVE CALL STARTED (call_id={call_id} | mode={mode_label} | STT={stt.model_size} | input={input_mode})")
        if args.text_audio:
            print("Type candidate reply after Priya prompts (prefix 'hi:' to force Hindi TTS, or 'exit' to stop).")
        else:
            print("Speak after Priya finishes. Pause ~1.1s when done. Press Ctrl+C to end.")
        print("=" * 80)
        print(f"\n[PRIYA]: {greeting_text}")
        if not args.no_speaker:
            play_wav(greeting_wav)

        silence_retries = 0
        while not orch.done:
            if args.text_audio:
                turn_wav = out_dir / f"turn_{orch.turn_num + 1:02d}_cand_tts.wav"
                try:
                    typed = input("\n[TYPE CANDIDATE REPLY] > ").strip()
                except EOFError:
                    break
                if not typed:
                    continue
                if typed.lower() in {"exit", "quit", "/quit"}:
                    break
                cand_tts = _synthesize_typed_candidate_turn(typed, tts, turn_wav)
                print(f"[SimAudio] {turn_wav.name} ({cand_tts.voice_name}, {cand_tts.audio_duration_s:.2f}s)")
                turn = orch.step_audio(cand_tts.wav_path)
            else:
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

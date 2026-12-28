"""Slot-aware multi-turn screening call orchestrator backed by PostgreSQL."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.db.init_db import create_call_session, log_turn, save_session_result
from app.voice_bot.pre_call_planner import PreCallPlan
from app.voice_bot.voice_pipeline import GroqBrain, PiperTTS, build_dynamic_stt_prompt

GREETING_TEXT_EN = (
    "Hi, this is Priya calling from Intileo Technologies regarding the GenAI Python Developer role. "
    "Could you briefly tell me about your current role and main tech stack?"
)

# Priority order of screening slots after greeting
SCREENING_SLOTS: list[tuple[str, str]] = [
    ("skills", "[skills] Could you briefly tell me about your current role and main tech stack?"),
    ("ctc", "[ctc] What is your current CTC and expected CTC in LPA?"),
    ("notice_period_days", "[notice_period] What is your official notice period in days, and is it negotiable?"),
    ("work_mode_confirmed", "[work_mode] Are you comfortable working in our Hybrid Noida setup (3 days office, 2 days WFH)?"),
]

CORE_JD_SKILLS = {"python", "fastapi", "langchain", "docker", "aws"}


def compute_fit_score(
    collected: dict[str, Any],
    core_skills: set[str] | None = None,
    budget_max_lpa: int = 18,
    max_notice_days: int = 60,
) -> int:
    """Calculate a transparent 0-100 screening fit score from extracted slot data."""
    score = 0
    target_skills = core_skills or CORE_JD_SKILLS
    skills_lower = {str(s).strip().lower() for s in collected.get("skills", [])}
    overlap = len(skills_lower & target_skills)
    if target_skills:
        score += min(30, round(30 * overlap / len(target_skills)))

    expected_ctc = collected.get("expected_ctc_lpa")
    if isinstance(expected_ctc, (int, float)):
        if expected_ctc <= budget_max_lpa:
            score += 25
        elif expected_ctc <= budget_max_lpa + 4:
            score += 12

    notice = collected.get("notice_period_days")
    if isinstance(notice, (int, float)):
        if notice <= max(30, max_notice_days // 2):
            score += 25
        elif notice <= max_notice_days:
            score += 20 if collected.get("notice_negotiable") else 15

    if collected.get("work_mode_confirmed") is True:
        score += 20

    return min(100, score)


@dataclass
class TurnLog:
    """Summary of one processed audio turn."""

    turn_num: int
    clip_name: str
    transcript: str
    intent: str
    reply_lang: str
    reply_text: str
    reply_wav: Path
    stt_s: float
    brain_s: float
    tts_s: float


@dataclass
class ScreeningCallOrchestrator:
    """Coordinates a multi-turn screening call across STT, Brain, TTS, and Postgres."""

    call_id: str
    candidate_id: str
    stt: Any
    brain: GroqBrain
    tts: PiperTTS
    audio_out_dir: Path
    plan: PreCallPlan | None = None
    stt_language: str | None = None
    active_language: str = "en"
    collected: dict[str, Any] = field(default_factory=dict)
    transcript_lines: list[str] = field(default_factory=list)
    last_bot_text: str = GREETING_TEXT_EN
    turn_num: int = 0
    done: bool = False
    final_status: str = "in_progress"

    def start(self) -> Path:
        """Create DB session row, log Turn 0 greeting, and synthesize greeting WAV."""
        greeting_text = self.plan.greeting_en if self.plan else GREETING_TEXT_EN
        create_call_session(
            call_id=self.call_id,
            candidate_id=self.candidate_id,
            job_id=self.plan.job.job_id if self.plan else "job_42",
            creator_id=self.plan.candidate.creator_id if self.plan else "creator_1",
            resume_id=self.plan.candidate.resume_id if self.plan else "66",
            phones=self.plan.candidate.phones if self.plan else None,
            active_language=self.active_language,
            context_snapshot=self.plan.context_snapshot if self.plan else None,
            conversation_plan=self.plan.conversation_plan if self.plan else None,
        )
        greeting_wav = self.audio_out_dir / "turn_00_bot_greeting.wav"
        self.tts.synthesize(greeting_text, "en", greeting_wav)
        log_turn(
            call_id=self.call_id,
            topic_or_q_id="greeting_skills",
            speaker="bot",
            spoken_text=greeting_text,
            detected_language="en",
            intent_or_move="OPENING_QUESTION",
            thread_depth=0,
        )
        self.transcript_lines.append(f"[BOT en] {greeting_text}")
        self.last_bot_text = greeting_text
        return greeting_wav

    def pending_questions(self) -> list[str]:
        """Return ordered screening questions whose slots are not yet populated."""
        slots = self.plan.dynamic_slots if self.plan else SCREENING_SLOTS
        pending: list[str] = []
        for key, prompt in slots:
            if key == "ctc":
                if self.collected.get("current_ctc_lpa") is None or self.collected.get("expected_ctc_lpa") is None:
                    pending.append(prompt)
            elif key == "skills":
                if not self.collected.get("skills"):
                    pending.append(prompt)
            elif self.collected.get(key) is None:
                pending.append(prompt)
        return pending

    def _merge_extracted(self, new_fields: dict[str, Any]) -> None:
        for k, v in new_fields.items():
            if k == "skills" and isinstance(v, list):
                existing = list(self.collected.get("skills", []))
                seen = {s.lower() for s in existing}
                for item in v:
                    if str(item).lower() not in seen:
                        existing.append(item)
                        seen.add(str(item).lower())
                if existing:
                    self.collected["skills"] = existing
            elif v is not None:
                self.collected[k] = v

    def step_audio(self, wav_path: str | Path) -> TurnLog:
        """Process one candidate audio WAV turn, update state, log to DB, and return reply audio."""
        self.turn_num += 1
        in_path = Path(wav_path)

        stt_prompt = build_dynamic_stt_prompt(
            role=self.plan.job.role if self.plan else "GenAI Python Developer",
            company=self.plan.job.company if self.plan else "Intileo Technologies",
            last_bot_text=self.last_bot_text,
        )
        stt_out = self.stt.transcribe(
            in_path,
            language=self.stt_language,
            prompt=stt_prompt,
            sticky_lang=self.active_language,
        )
        pending_before = self.pending_questions()
        brain_out = self.brain.understand(
            transcript=stt_out.text,
            detected_lang=stt_out.language,
            bot_asked=self.last_bot_text,
            already_collected=self.collected,
            pending_questions=pending_before,
            job_facts=self.plan.job.to_facts_text() if self.plan else None,
            candidate_context=self.plan.to_candidate_context_text() if self.plan else None,
        )

        self._merge_extracted(brain_out.extracted_info)
        self.active_language = brain_out.reply_lang
        topic_id = pending_before[0].split("]")[0].lstrip("[") if pending_before else "closing"

        cand_latency_ms = int((stt_out.elapsed_s + brain_out.elapsed_s) * 1000)
        log_turn(
            call_id=self.call_id,
            topic_or_q_id=topic_id,
            speaker="candidate",
            spoken_text=stt_out.text,
            detected_language=stt_out.language,
            intent_or_move=brain_out.intent,
            response_latency_ms=cand_latency_ms,
        )
        self.transcript_lines.append(f"[CAND {stt_out.language}] {stt_out.text}")

        reply_wav = self.audio_out_dir / f"turn_{self.turn_num:02d}_bot_{brain_out.reply_lang}.wav"
        tts_out = self.tts.synthesize(brain_out.reply_text, brain_out.reply_lang, reply_wav)

        log_turn(
            call_id=self.call_id,
            topic_or_q_id=topic_id,
            speaker="bot",
            spoken_text=brain_out.reply_text,
            detected_language=brain_out.reply_lang,
            intent_or_move=f"REPLY_{brain_out.intent}",
            response_latency_ms=int(tts_out.elapsed_s * 1000),
        )
        self.transcript_lines.append(f"[BOT {brain_out.reply_lang}] {brain_out.reply_text}")
        self.last_bot_text = brain_out.reply_text

        pending_after = self.pending_questions()
        if brain_out.intent == "CALLBACK_REQUESTED":
            self.done = True
            self.final_status = "callback_requested"
        elif brain_out.intent == "DECLINED":
            self.done = True
            self.final_status = "declined"
        elif not pending_after:
            self.done = True
            self.final_status = "completed"

        if self.done:
            self.finalize()

        return TurnLog(
            turn_num=self.turn_num,
            clip_name=in_path.name,
            transcript=stt_out.text,
            intent=brain_out.intent,
            reply_lang=brain_out.reply_lang,
            reply_text=brain_out.reply_text,
            reply_wav=reply_wav,
            stt_s=stt_out.elapsed_s,
            brain_s=brain_out.elapsed_s,
            tts_s=tts_out.elapsed_s,
        )

    def finalize(self) -> int:
        """Persist final session status, transcript, callback time, and fit score."""
        fit_score = compute_fit_score(
            self.collected,
            core_skills=self.plan.core_jd_skills if self.plan else None,
            budget_max_lpa=self.plan.job.budget_lpa_max if self.plan else 18,
            max_notice_days=self.plan.job.max_notice_days if self.plan else 60,
        )
        save_session_result(
            call_id=self.call_id,
            status=self.final_status,
            active_language=self.active_language,
            extracted=self.collected,
            full_transcript_native="\n".join(self.transcript_lines),
            callback_requested_at=self.collected.get("callback_time"),
            ai_fit_score=fit_score,
        )
        return fit_score

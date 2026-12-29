"""
Mode #2 Intelligent Adaptive Interviewer Orchestrator (`intelligent_qa.py`).

Builds on the verified voice pipeline + Mode #1 protections (Name Confirmation,
Turn-1 Language Selection, EN/HI/Hinglish switching, Solutions 1+2 STT hints &
Sticky Guard, Counter-Questions, Mid-Call Revision, and Postgres persistence) while adding:
  - Mixed Technical + Behavioral + Conditional topics (provided OR auto-planned from JD + Qdrant)
  - Answer-aware follow-up threading (`thread_depth = 0..max_follow_ups`)
  - Conditional branch evaluation (`trigger_if`) with automatic skip + spoken-question sync
  - Per-topic depth rubric scoring (1-5) & category summary scorecard in PostgreSQL
"""

from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any

from app.db.init_db import create_call_session, log_turn, save_session_result
from app.voice_bot.dynamic_qa import (
    DynamicCallConfig,
    DynamicQABrain,
    DynamicTurnResult,
)
from app.voice_bot.question_planner import (
    InterviewTopic,
    PlannedInterview,
    save_intelligent_template,
)
from app.voice_bot.voice_pipeline import PiperTTS, build_dynamic_stt_prompt

CONDITION_CHECK_PROMPT = """You are checking whether a conditional interview question should be asked based on what the candidate has revealed so far.

CANDIDATE BACKGROUND:
{candidate_block}

ANSWERS RECORDED SO FAR:
{answered_block}

CONDITIONAL QUESTION TO DECIDE ON:
- Question: "{question}"
- Condition (`trigger_if`): "{trigger_if}"

RULES:
- Return `should_ask: true` ONLY if the condition is satisfied (or not yet contradicted and relevant to verify).
- Return `should_ask: false` if earlier answers clearly show this branch does NOT apply (e.g. condition says "only if candidate has Kubernetes experience" and candidate clearly said they have zero Kubernetes experience).
- Keep `reason` short (1 concise sentence).

Return ONLY valid JSON:
{"should_ask": true, "reason": "..."}"""

INTELLIGENT_TURN_PROMPT = """You are Priya, a polite, sharp AI Technical & HR Recruiter at {company} interviewing {candidate_name} for the {role} role.
You are reading noisy phone ASR transcripts in English, Hindi, or Hinglish.

JOB & FAQ FACTS:
{job_facts}

CANDIDATE PROFILE & JD GAPS (from Resume / Qdrant):
{candidate_block}

ACTIVE TOPIC (id={topic_id} | category={category}):
- Root Question: {root_question}
- Answer Criteria: {answer_criteria}
- Follow-Up Focus: {follow_up_hint}
- Thread Status: Follow-Up Depth {follow_up_count} of {max_follow_ups} ({followup_budget_hint}) | Clarification Attempt {clarify_num} of {max_clarify} ({clarify_hint})
- Current Thread History So Far:
{thread_history_block}

PREVIOUS TOPICS ALREADY COMPLETED/RECORDED:
{previous_block}

UPCOMING ELIGIBLE TOPICS:
{upcoming_block}

RULES:
1. Classify candidate's response into EXACTLY ONE decision:
   - "COUNTER_QUESTION": Candidate asks a question of their own (role, salary, Noida hybrid, company, or asks to repeat) BEFORE answering active prompt.
   - "REVISION": Candidate wants to update/change/revisit an earlier completed topic WITHOUT answering the active prompt.
   - "CALLBACK_REQUESTED": Candidate says they are busy / asks to call back later (extract `callback_time`).
   - "DECLINED": Candidate refuses the interview / asks to hang up.
   - "INCOMPLETE": Answer is unintelligible noise, totally off-topic, or too vague to evaluate (e.g. answering "yes" to "How did you optimize latency?"). Action: {clarify_action_rule}.
   - "FOLLOW_UP": ONLY allowed when ({can_followup})! Use this when the candidate gave a real answer, AND probing deeper adds real interview signal (e.g. verifying a claimed architecture/RAG/API detail, asking for concrete individual ownership in behavioral answers, or exploring edge cases per Follow-Up Focus). Do NOT choose `FOLLOW_UP` if candidate simply said they have NO experience on that skill — score honestly and choose `COMPLETE` instead!
   - "COMPLETE": Topic is satisfactorily covered (thorough answer, honest lack of experience, OR follow-up thread finished / depth cap reached).
2. Evaluation & Extraction:
   - `summary_answer`: concise English summary combining root + follow-up answers in this thread so far (null if INCOMPLETE/COUNTER_QUESTION).
   - `rubric_score`: integer 1 to 5 when `decision=="COMPLETE"` (5=deep concrete ownership & trade-offs, 4=solid clear answer, 3=decent/surface-level, 2=weak/minimal, 1=none/no experience); null otherwise.
   - `depth_rating`: `"strong"|"moderate"|"surface"|"weak"|"none"` when `decision=="COMPLETE"`, else `null`.
   - `evaluation_note`: crisp 1-sentence recruiter justification when `decision=="COMPLETE"`, else `null`.
   - `verified_skills`: list of concrete verified skills/tools demonstrated in this thread (e.g. `["FastAPI", "Qdrant"]`).
   - `also_answered`: dict of `{topic_id: concise_answer}` ONLY if candidate explicitly answered an upcoming topic in the same turn.
   - `updated_previous`: dict of `{topic_id: concise_updated_answer}` if candidate revised a previous topic.
   - `revisit_topic_id`: string `topic_id` ONLY when `decision=="REVISION"` and they want to re-answer an earlier topic without stating the new answer yet.
3. Language & Persona rules:
   - Priya is FEMALE: when speaking Hindi, ALWAYS use female grammar ("समझ नहीं पाई", "नोट कर लूंगी", "पूछूंगी"), NEVER male ("समझ नहीं पाया", "करूंगा").
   - Only set `reply_lang="hi"` if candidate clearly spoke Hindi/Hinglish words; keep `"en"` if they spoke English (even Indian names/cities).
   - If `reply_lang="en"`: `reply_text` MUST be 100% pure English ASCII (ZERO Devanagari).
   - If `reply_lang="hi"`: polite natural Hindi in Devanagari (spell technical/HR words phonetically in Devanagari so TTS speaks smoothly).
4. Anti-hallucination & Spoken Reply (`reply_text`, 1-2 crisp spoken sentences for TTS, no markdown):
   - Answer `COUNTER_QUESTION` strictly from JOB & FAQ FACTS (or defer kindly to HR post-call if missing), then re-ask active question/follow-up.
   - If `FOLLOW_UP`: acknowledge naturally in 3-5 words, then ask ONE crisp, specific follow-up question directly building on what they just said!
   - If `COMPLETE` (or exhausted `INCOMPLETE`): acknowledge briefly and {next_step_instruction}. If you filled `also_answered`, skip answered upcoming topics and ask the next still-unanswered one.

Return ONLY valid JSON:
{"decision":"COMPLETE|FOLLOW_UP|INCOMPLETE|COUNTER_QUESTION|REVISION|CALLBACK_REQUESTED|DECLINED","reply_lang":"en|hi","summary_answer":null,"rubric_score":null,"depth_rating":null,"evaluation_note":null,"verified_skills":[],"also_answered":{},"updated_previous":{},"revisit_topic_id":null,"callback_time":null,"reply_text":"..."}"""


@dataclass
class TopicOutcome:
    """Tracks full threaded Q&A, depth count, conditional skip status, and rubric score for one InterviewTopic."""

    topic_id: str
    category: str
    question: str
    status: str = "pending"  # pending | answered | incomplete | skipped_condition
    summary_answer: str | None = None
    rubric_score: int | None = None
    depth_rating: str | None = None
    evaluation_note: str | None = None
    verified_skills: list[str] = field(default_factory=list)
    follow_up_count: int = 0
    clarify_attempts: int = 0
    thread_turns: list[dict[str, Any]] = field(default_factory=list)
    counter_questions: list[str] = field(default_factory=list)
    skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.topic_id,
            "category": self.category,
            "question": self.question,
            "status": self.status,
            "summary_answer": self.summary_answer,
            "rubric_score": self.rubric_score,
            "depth_rating": self.depth_rating,
            "evaluation_note": self.evaluation_note,
            "verified_skills": self.verified_skills,
            "follow_up_count": self.follow_up_count,
            "clarify_attempts": self.clarify_attempts,
            "thread_turns": self.thread_turns,
            "counter_questions": self.counter_questions,
            "skip_reason": self.skip_reason,
        }


@dataclass
class IntelligentCallConfig:
    """Runtime call configuration wrapping a Mode #2 PlannedInterview."""

    plan: PlannedInterview
    candidate_name: str
    template_id: str = "tpl_mode2_intelligent"
    creator_id: str = "creator_1"
    candidate_id: str = "cand_mode2"
    resume_id: str | None = None
    phones: list[str] = field(default_factory=lambda: ["+919800000001"])
    max_name_retries: int = 2
    ask_language_preference: bool = True

    def as_name_lang_cfg(self) -> DynamicCallConfig:
        """Adapter exposing company/role/job_facts/questions[0] for shared Name & Language evaluators."""
        return DynamicCallConfig(
            candidate_name=self.candidate_name,
            role=self.plan.job.role,
            company=self.plan.job.company,
            questions=self.plan.topics,  # type: ignore[arg-type]
            job_facts=self.plan.job.to_facts_text(),
            template_id=self.template_id,
            job_id=self.plan.job.job_id,
            creator_id=self.creator_id,
            candidate_id=self.candidate_id,
            resume_id=self.resume_id,
            phones=self.phones,
            max_name_retries=self.max_name_retries,
            ask_language_preference=self.ask_language_preference,
        )


class IntelligentQABrain(DynamicQABrain):
    """Mode #2 Brain extending DynamicQABrain with follow-up threading, conditional checks, and rubric scoring."""

    def evaluate_condition(
        self,
        plan: PlannedInterview,
        topic: InterviewTopic,
        outcomes: dict[str, TopicOutcome],
    ) -> tuple[bool, str]:
        cand_block = (
            plan.pre_call_plan.to_candidate_context_text()
            if plan.pre_call_plan
            else "No prior resume loaded."
        )
        answered_lines = [
            f"- [{t.id} | {t.category}] {t.question} => {outcomes[t.id].summary_answer or outcomes[t.id].status}"
            for t in plan.topics
            if outcomes[t.id].status in {"answered", "incomplete"}
        ]
        sys_prompt = (
            CONDITION_CHECK_PROMPT
            .replace("{candidate_block}", cand_block)
            .replace("{answered_block}", "\n".join(answered_lines) or "- NONE YET")
            .replace("{question}", topic.question)
            .replace("{trigger_if}", topic.trigger_if or "")
        )
        parsed, _ = self._post_json(sys_prompt, "Evaluate whether this conditional question should be asked.")
        return bool(parsed.get("should_ask", True)), str(parsed.get("reason") or "")

    def evaluate_intelligent_turn(
        self,
        plan: PlannedInterview,
        candidate_name: str,
        active_topic: InterviewTopic,
        outcome: TopicOutcome,
        upcoming_topics: list[InterviewTopic],
        previous_outcomes: list[tuple[InterviewTopic, TopicOutcome]],
        bot_asked: str,
        transcript: str,
        detected_lang: str,
    ) -> tuple[dict[str, Any], float]:
        can_followup = outcome.follow_up_count < active_topic.max_follow_ups
        followup_budget_hint = (
            f"may ask 1 targeted follow-up (remaining={active_topic.max_follow_ups - outcome.follow_up_count})"
            if can_followup
            else "FOLLOW-UP CAP REACHED — MUST score and return COMPLETE (or INCOMPLETE if completely unintelligible)"
        )
        next_after = upcoming_topics[0] if upcoming_topics else None
        if next_after:
            next_step_instruction = f'smoothly ask the next question: "{next_after.question}"'
        else:
            next_step_instruction = "thank them warmly and close the call cleanly (all topics covered)"

        max_clarify = 1 + active_topic.max_retries
        clarify_num = outcome.clarify_attempts + 1
        clarify_hint = (
            "CRITICAL FINAL ATTEMPT: DO NOT re-ask this topic on INCOMPLETE — move straight to next step!"
            if clarify_num >= max_clarify
            else "clarification budget remaining — stay on active topic"
        )
        clarify_action_rule = (
            f"FINAL clarification attempt — DO NOT re-ask this topic; briefly acknowledge and {next_step_instruction}"
            if clarify_num >= max_clarify
            else "politely clarify what is missing on THIS ACTIVE TOPIC and re-ask (DO NOT advance to any upcoming topic yet)"
        )

        thread_lines = [
            f"  [Depth {item['depth']}] Priya asked: {item['bot_question']} | Candidate: {item['candidate_answer']}"
            for item in outcome.thread_turns
        ]
        thread_history_block = "\n".join(thread_lines) or "  (First turn on this root topic)"

        previous_block = "\n".join(
            f'- [{t.id} | {t.category}] "{t.question}" => {out.summary_answer or "None"} (status={out.status})'
            for t, out in previous_outcomes
        ) or "- NONE"

        upcoming_block = "\n".join(
            f"- [{t.id} | {t.category}] {t.question}"
            + (f" (trigger_if: {t.trigger_if})" if t.trigger_if else "")
            for t in upcoming_topics
        ) or "- NONE (this is the final topic)"

        cand_block = (
            plan.pre_call_plan.to_candidate_context_text()
            if plan.pre_call_plan
            else f"- Candidate: {candidate_name} (no Qdrant resume loaded)"
        )
        if plan.candidate and plan.candidate.skills:
            cand_block += f"\n- Resume Skills: {', '.join(plan.candidate.skills[:18])}"

        sys_prompt = (
            INTELLIGENT_TURN_PROMPT
            .replace("{company}", plan.job.company)
            .replace("{candidate_name}", candidate_name)
            .replace("{role}", plan.job.role)
            .replace("{job_facts}", plan.job.to_facts_text())
            .replace("{candidate_block}", cand_block)
            .replace("{topic_id}", active_topic.id)
            .replace("{category}", active_topic.category)
            .replace("{root_question}", active_topic.question)
            .replace("{answer_criteria}", active_topic.answer_criteria)
            .replace("{follow_up_hint}", active_topic.follow_up_hint)
            .replace("{follow_up_count}", str(outcome.follow_up_count))
            .replace("{max_follow_ups}", str(active_topic.max_follow_ups))
            .replace("{followup_budget_hint}", followup_budget_hint)
            .replace("{clarify_num}", str(clarify_num))
            .replace("{max_clarify}", str(max_clarify))
            .replace("{clarify_hint}", clarify_hint)
            .replace("{clarify_action_rule}", clarify_action_rule)
            .replace("{can_followup}", "true" if can_followup else "false")
            .replace("{thread_history_block}", thread_history_block)
            .replace("{previous_block}", previous_block)
            .replace("{upcoming_block}", upcoming_block)
            .replace("{next_step_instruction}", next_step_instruction)
        )
        user_prompt = (
            f"BOT JUST ASKED: {bot_asked}\n"
            f"CANDIDATE TRANSCRIPT (detected={detected_lang}): {transcript}"
        )
        return self._post_json(sys_prompt, user_prompt)


class IntelligentQAOrchestrator:
    """
    Runs Mode #2 Intelligent Adaptive Interview:
      Greeting + Name Confirm -> Turn-1 Language Choice ->
      Mixed Technical/Behavioral/Conditional Topics + Threaded Follow-ups ->
      Rubric Scorecard in PostgreSQL.
    """

    def __init__(
        self,
        call_id: str,
        config: IntelligentCallConfig,
        brain: IntelligentQABrain,
        tts: PiperTTS,
        audio_out_dir: Path,
        stt: Any = None,
        stt_language: str | None = None,
    ) -> None:
        if not config.plan.topics:
            raise ValueError("PlannedInterview.topics must contain at least 1 topic.")
        self.call_id = call_id
        self.config = config
        self.plan = config.plan
        self.name_lang_cfg = config.as_name_lang_cfg()
        self.stt = stt
        self.stt_language = stt_language
        self.brain = brain
        self.tts = tts
        self.audio_out_dir = audio_out_dir

        self.stage: str = "confirm_name"  # confirm_name | confirm_language | ask_questions | done
        self.name_confirmed: bool = False
        self.name_attempts: int = 0
        self.lang_attempts: int = 0
        self.language_preference: str = stt_language or "auto"
        self.outcomes: dict[str, TopicOutcome] = {
            t.id: TopicOutcome(topic_id=t.id, category=t.category, question=t.question)
            for t in self.plan.topics
        }
        self.current_idx: int = 0
        self.active_language: str = "en"
        self.turn_num: int = 0
        self.done: bool = False
        self.final_status: str = "in_progress"
        self.callback_time: str | None = None
        self.transcript_lines: list[str] = []
        self.last_bot_text: str = (
            f"Hello, am I speaking with {config.candidate_name}? "
            f"This is Priya calling from {self.plan.job.company} regarding the {self.plan.job.role} role."
        )

    def start(self) -> Path:
        """Persist Mode #2 template & session in PostgreSQL and synthesize opening greeting WAV."""
        save_intelligent_template(
            template_id=self.config.template_id,
            plan=self.plan,
            greeting_script=self.last_bot_text,
            created_by=self.config.creator_id,
        )
        ctx_snap = (
            self.plan.pre_call_plan.context_snapshot
            if self.plan.pre_call_plan
            else {
                "candidate_name": self.config.candidate_name,
                "job": {
                    "job_id": self.plan.job.job_id,
                    "role": self.plan.job.role,
                    "company": self.plan.job.company,
                    "must_have_skills": self.plan.job.must_have_skills,
                },
            }
        )
        create_call_session(
            call_id=self.call_id,
            candidate_id=self.config.candidate_id,
            job_id=self.plan.job.job_id,
            creator_id=self.config.creator_id,
            resume_id=self.config.resume_id,
            round_type="technical_r2",
            phones=self.config.phones,
            active_language=self.active_language,
            context_snapshot=ctx_snap,
            conversation_plan=self.plan.to_plan_json(),
        )
        greeting_wav = self.audio_out_dir / "turn_00_bot_greeting.wav"
        self.tts.synthesize(self.last_bot_text, "en", greeting_wav)
        log_turn(
            call_id=self.call_id,
            topic_or_q_id="confirm_name",
            speaker="bot",
            spoken_text=self.last_bot_text,
            detected_language="en",
            intent_or_move="NAME_CONFIRM_PROMPT",
            thread_depth=0,
        )
        self.transcript_lines.append(f"[BOT en] {self.last_bot_text}")
        return greeting_wav

    def _next_eligible_index(self, start_from: int = 0) -> int | None:
        """Find next pending topic whose conditional `trigger_if` (if any) evaluates True."""
        for idx in range(start_from, len(self.plan.topics)):
            topic = self.plan.topics[idx]
            out = self.outcomes[topic.id]
            if out.status != "pending":
                continue
            if topic.trigger_if:
                should_ask, reason = self.brain.evaluate_condition(self.plan, topic, self.outcomes)
                if not should_ask:
                    out.status = "skipped_condition"
                    out.skip_reason = reason or f"Condition unmet: {topic.trigger_if}"
                    self.transcript_lines.append(
                        f"[SKIP {topic.id}] condition={topic.trigger_if!r} | reason={out.skip_reason}"
                    )
                    continue
            return idx
        return None

    def _upcoming_pending_raw(self) -> list[InterviewTopic]:
        return [
            self.plan.topics[i]
            for i in range(self.current_idx + 1, len(self.plan.topics))
            if self.outcomes[self.plan.topics[i].id].status == "pending"
        ]

    def _previous_outcomes(self) -> list[tuple[InterviewTopic, TopicOutcome]]:
        return [
            (t, self.outcomes[t.id])
            for idx, t in enumerate(self.plan.topics)
            if idx != self.current_idx and self.outcomes[t.id].status in {"answered", "incomplete"}
        ]

    _STOPWORDS = frozenset({
        "have", "with", "your", "that", "this", "from", "what", "when", "where", "which",
        "would", "could", "should", "about", "there", "their", "they", "were", "been",
        "will", "into", "more", "some", "also", "then", "than", "only", "very", "just",
        "experience", "approach", "worked", "using", "used", "directly", "explain", "tell",
    })

    @classmethod
    def _reply_mentions_topic(cls, topic_question: str, reply_text: str) -> bool:
        content_words = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]{4,}", topic_question)
            if w.lower() not in cls._STOPWORDS
        ]
        if not content_words:
            content_words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", topic_question)]
        low_reply = reply_text.lower()
        hits = sum(1 for w in content_words if w in low_reply)
        needed = max(1, min(3, (len(content_words) + 2) // 3))
        return hits >= needed

    def _sync_transition_reply(
        self,
        reply_text: str,
        reply_lang: str,
        expected_next_id: str | None,
        nxt_idx: int | None,
        always_verify_target: bool = False,
    ) -> str:
        """Guarantee Priya's spoken next question stays 100% locked to nxt_idx (never off-by-one)."""
        if nxt_idx is None:
            if expected_next_id is not None or always_verify_target:
                if always_verify_target and ("thank" in reply_text.lower() or "धन्यवाद" in reply_text):
                    return reply_text
                return (
                    f"Thank you, {self.config.candidate_name}. That covers everything for today's discussion, and our team will get back to you soon. Have a great day!"
                    if reply_lang == "en"
                    else f"धन्यवाद {self.config.candidate_name}। आज के सभी सवाल पूरे हो गए हैं, हमारी टीम आपसे जल्द संपर्क करेगी। आपका दिन शुभ हो!"
                )
            return reply_text

        next_topic = self.plan.topics[nxt_idx]
        if always_verify_target or next_topic.id != expected_next_id:
            if not self._reply_mentions_topic(next_topic.question, reply_text):
                prefix = "No problem, we can move ahead." if always_verify_target else "Got it, thank you. Moving to the next question:"
                prefix_hi = "कोई बात नहीं, हम आगे बढ़ते हैं।" if always_verify_target else "जी ठीक है, धन्यवाद। अगला सवाल:"
                return (
                    f"{prefix} {next_topic.question}"
                    if reply_lang == "en"
                    else f"{prefix_hi} {next_topic.question}"
                )
        return reply_text

    def step_audio(self, wav_path: str | Path) -> DynamicTurnResult:
        """Transcribe WAV with dynamic JD+Resume STT context & Sticky Guard, then advance Mode #2."""
        if self.stt is None:
            raise RuntimeError("No STT engine configured on IntelligentQAOrchestrator.")
        stt_prompt = build_dynamic_stt_prompt(
            role=self.plan.job.role,
            company=self.plan.job.company,
            last_bot_text=self.last_bot_text,
            extra_terms=self.plan.extra_stt_terms,
        )
        stt_out = self.stt.transcribe(
            wav_path,
            language=self.stt_language,
            prompt=stt_prompt,
            sticky_lang=self.active_language,
        )
        return self.step_text(
            transcript=stt_out.text,
            detected_lang=stt_out.language,
            stt_s=stt_out.elapsed_s,
        )

    def step_text(
        self,
        transcript: str,
        detected_lang: str = "en",
        stt_s: float = 0.0,
    ) -> DynamicTurnResult:
        """Process one candidate turn through Name Confirm -> Language Choice -> Threaded Q&A."""
        if self.done:
            raise RuntimeError(f"Call {self.call_id} is already finished (status={self.final_status}).")

        self.turn_num += 1
        stage_before = self.stage
        turn_depth = 0

        if self.stage == "confirm_name":
            topic_id = "confirm_name"
            should_ask_lang = self.config.ask_language_preference and self.stt_language is None
            brain_res, brain_s = self.brain.evaluate_name_confirmation(
                cfg=self.name_lang_cfg,
                bot_asked=self.last_bot_text,
                transcript=transcript,
                detected_lang=detected_lang,
                ask_language_preference=should_ask_lang,
            )
            decision = brain_res.get("decision", "UNCLEAR")
            reply_lang = brain_res.get("reply_lang", "en")
            reply_text = brain_res.get("reply_text", "")

            if decision == "CONFIRMED":
                self.name_confirmed = True
                pref = brain_res.get("preferred_lang")
                if pref in {"en", "hi", "both"}:
                    self.language_preference = pref
                    if pref in {"en", "hi"}:
                        self.stt_language = pref
                        reply_lang = pref
                    self.stage = "ask_questions"
                    self.current_idx = self._next_eligible_index(0) or 0
                elif should_ask_lang:
                    self.stage = "confirm_language"
                    lang_markers = ("english", "hindi", "language", "अंग्रेज़ी", "इंग्लिश", "हिंदी", "भाषा")
                    if not any(m in reply_text.lower() for m in lang_markers):
                        reply_text = (
                            f"Thank you, {self.config.candidate_name}. Would you prefer to continue in English, Hindi, or both?"
                            if reply_lang == "en"
                            else f"धन्यवाद {self.config.candidate_name}। क्या आप यह बातचीत इंग्लिश, हिंदी, या दोनों में जारी रखना चाहेंगे?"
                        )
                else:
                    self.stage = "ask_questions"
                    self.current_idx = self._next_eligible_index(0) or 0
            elif decision == "WRONG_PERSON":
                self.done = True
                self.stage = "done"
                self.final_status = "wrong_number"
            elif decision == "CALLBACK_REQUESTED":
                self.callback_time = brain_res.get("callback_time")
                self.done = True
                self.stage = "done"
                self.final_status = "callback_requested"
            elif decision == "DECLINED":
                self.done = True
                self.stage = "done"
                self.final_status = "declined"
            else:
                if decision == "UNCLEAR":
                    self.name_attempts += 1
                if self.name_attempts > self.config.max_name_retries:
                    self.done = True
                    self.stage = "done"
                    self.final_status = "failed_name_confirm"
                    reply_text = (
                        "I am having trouble hearing clearly right now. I will try calling again later. Goodbye."
                        if reply_lang == "en"
                        else "अभी आवाज़ स्पष्ट नहीं आ रही है। मैं बाद में फिर कॉल करूंगी। धन्यवाद।"
                    )

        elif self.stage == "confirm_language":
            topic_id = "confirm_language"
            brain_res, brain_s = self.brain.evaluate_language_preference(
                cfg=self.name_lang_cfg,
                bot_asked=self.last_bot_text,
                transcript=transcript,
                detected_lang=detected_lang,
            )
            decision = brain_res.get("decision", "UNCLEAR")
            reply_lang = brain_res.get("reply_lang", "en")
            reply_text = brain_res.get("reply_text", "")

            if decision in {"ENGLISH", "HINDI", "BOTH"}:
                if decision == "ENGLISH":
                    self.stt_language = "en"
                    self.language_preference = "en"
                    reply_lang = "en"
                elif decision == "HINDI":
                    self.stt_language = "hi"
                    self.language_preference = "hi"
                    reply_lang = "hi"
                else:
                    self.language_preference = "both"
                self.stage = "ask_questions"
                self.current_idx = self._next_eligible_index(0) or 0
            elif decision == "CALLBACK_REQUESTED":
                self.callback_time = brain_res.get("callback_time")
                self.done = True
                self.stage = "done"
                self.final_status = "callback_requested"
            elif decision == "DECLINED":
                self.done = True
                self.stage = "done"
                self.final_status = "declined"
            else:
                if decision == "UNCLEAR":
                    self.lang_attempts += 1
                if self.lang_attempts >= 2:
                    self.language_preference = "both"
                    self.stage = "ask_questions"
                    self.current_idx = self._next_eligible_index(0) or 0
                    first_q = self.plan.topics[self.current_idx].question
                    reply_text = (
                        f"No problem, we can continue in English or Hindi. {first_q}"
                        if reply_lang == "en"
                        else f"कोई बात नहीं, आप इंग्लिश या हिंदी किसी में भी बात कर सकते हैं। {first_q}"
                    )

        else:
            active_topic = self.plan.topics[self.current_idx]
            outcome = self.outcomes[active_topic.id]
            topic_id = active_topic.id
            turn_depth = outcome.follow_up_count
            upcoming = self._upcoming_pending_raw()
            previous = self._previous_outcomes()

            brain_res, brain_s = self.brain.evaluate_intelligent_turn(
                plan=self.plan,
                candidate_name=self.config.candidate_name,
                active_topic=active_topic,
                outcome=outcome,
                upcoming_topics=upcoming,
                previous_outcomes=previous,
                bot_asked=self.last_bot_text,
                transcript=transcript,
                detected_lang=detected_lang,
            )
            decision = brain_res.get("decision", "INCOMPLETE")
            reply_lang = brain_res.get("reply_lang", "en")
            reply_text = brain_res.get("reply_text", "")
            summary_ans = brain_res.get("summary_answer")
            updated_prev = brain_res.get("updated_previous") or {}

            for prev_id, prev_val in updated_prev.items():
                if prev_id in self.outcomes and prev_val and prev_id != active_topic.id:
                    self.outcomes[prev_id].status = "answered"
                    self.outcomes[prev_id].summary_answer = str(prev_val).strip()
                    self.outcomes[prev_id].thread_turns.append(
                        {"depth": -1, "bot_question": "[REVISION]", "candidate_answer": transcript}
                    )

            # Enforce hard Python thread_depth cap even if LLM attempted FOLLOW_UP past max_follow_ups
            if decision == "FOLLOW_UP" and outcome.follow_up_count >= active_topic.max_follow_ups:
                decision = "COMPLETE"

            if decision in {"FOLLOW_UP", "COMPLETE"}:
                outcome.thread_turns.append(
                    {
                        "depth": outcome.follow_up_count,
                        "bot_question": self.last_bot_text,
                        "candidate_answer": transcript,
                    }
                )
                if summary_ans:
                    outcome.summary_answer = str(summary_ans).strip()
                for sk in brain_res.get("verified_skills") or []:
                    sk_s = str(sk).strip()
                    if sk_s and sk_s not in outcome.verified_skills:
                        outcome.verified_skills.append(sk_s)

            if decision == "FOLLOW_UP":
                outcome.follow_up_count += 1

            elif decision == "COMPLETE":
                expected_next_id = upcoming[0].id if upcoming else None
                outcome.status = "answered"
                if not outcome.summary_answer:
                    outcome.summary_answer = transcript
                raw_score = brain_res.get("rubric_score")
                if isinstance(raw_score, (int, float)):
                    outcome.rubric_score = max(1, min(5, int(round(raw_score))))
                else:
                    outcome.rubric_score = 3
                outcome.depth_rating = str(brain_res.get("depth_rating") or "moderate")
                if brain_res.get("evaluation_note"):
                    outcome.evaluation_note = str(brain_res["evaluation_note"]).strip()

                for extra_id, extra_val in (brain_res.get("also_answered") or {}).items():
                    if extra_id in self.outcomes and extra_val and self.outcomes[extra_id].status == "pending":
                        self.outcomes[extra_id].status = "answered"
                        self.outcomes[extra_id].summary_answer = str(extra_val).strip()
                        self.outcomes[extra_id].rubric_score = 3
                        self.outcomes[extra_id].depth_rating = "moderate"

                nxt = self._next_eligible_index(self.current_idx + 1)
                reply_text = self._sync_transition_reply(reply_text, reply_lang, expected_next_id, nxt)
                if nxt is None:
                    self.done = True
                    self.stage = "done"
                    self.final_status = "completed"
                else:
                    self.current_idx = nxt

            elif decision == "REVISION":
                rev_id = brain_res.get("revisit_topic_id")
                if not updated_prev and rev_id in self.outcomes and rev_id != active_topic.id:
                    rev_idx = next(i for i, t in enumerate(self.plan.topics) if t.id == rev_id)
                    self.outcomes[rev_id].status = "pending"
                    self.outcomes[rev_id].clarify_attempts = 0
                    self.outcomes[rev_id].follow_up_count = 0
                    self.current_idx = rev_idx

            elif decision == "INCOMPLETE":
                outcome.clarify_attempts += 1
                if summary_ans and not outcome.summary_answer:
                    outcome.summary_answer = str(summary_ans).strip()
                if outcome.clarify_attempts > active_topic.max_retries:
                    expected_next_id = upcoming[0].id if upcoming else None
                    if outcome.follow_up_count >= 1 and (outcome.summary_answer or outcome.thread_turns):
                        outcome.status = "answered"
                        outcome.rubric_score = outcome.rubric_score or 2
                        outcome.depth_rating = "surface"
                        outcome.evaluation_note = (
                            outcome.evaluation_note
                            or "Answered main question, but could not substantiate deeper follow-up details."
                        )
                    else:
                        outcome.status = "incomplete"
                        outcome.rubric_score = outcome.rubric_score or 1
                        outcome.depth_rating = outcome.depth_rating or "weak"
                        outcome.evaluation_note = (
                            outcome.evaluation_note
                            or "Did not provide a clear answer to the root question within retry limit."
                        )
                    nxt = self._next_eligible_index(self.current_idx + 1)
                    reply_text = self._sync_transition_reply(
                        reply_text, reply_lang, expected_next_id, nxt, always_verify_target=True
                    )
                    if nxt is None:
                        self.done = True
                        self.stage = "done"
                        self.final_status = "completed"
                    else:
                        self.current_idx = nxt

            elif decision == "COUNTER_QUESTION":
                outcome.counter_questions.append(transcript)

            elif decision == "CALLBACK_REQUESTED":
                self.callback_time = brain_res.get("callback_time")
                self.done = True
                self.stage = "done"
                self.final_status = "callback_requested"

            elif decision == "DECLINED":
                self.done = True
                self.stage = "done"
                self.final_status = "declined"

        self.active_language = reply_lang
        cand_latency_ms = int((stt_s + brain_s) * 1000)
        log_turn(
            call_id=self.call_id,
            topic_or_q_id=topic_id,
            speaker="candidate",
            spoken_text=transcript,
            detected_language=detected_lang,
            intent_or_move=decision,
            thread_depth=turn_depth,
            response_latency_ms=cand_latency_ms,
        )
        self.transcript_lines.append(f"[CAND {detected_lang} d={turn_depth}] {transcript}")

        reply_wav = self.audio_out_dir / f"turn_{self.turn_num:02d}_bot_{reply_lang}.wav"
        tts_out = self.tts.synthesize(reply_text, reply_lang, reply_wav)

        log_turn(
            call_id=self.call_id,
            topic_or_q_id=topic_id,
            speaker="bot",
            spoken_text=reply_text,
            detected_language=reply_lang,
            intent_or_move=f"REPLY_{decision}",
            thread_depth=turn_depth + (1 if decision == "FOLLOW_UP" else 0),
            response_latency_ms=int(tts_out.elapsed_s * 1000),
        )
        self.transcript_lines.append(f"[BOT {reply_lang}] {reply_text}")
        self.last_bot_text = reply_text

        if self.done:
            self.finalize()

        return DynamicTurnResult(
            turn_num=self.turn_num,
            stage_before=stage_before,
            topic_id=topic_id,
            transcript=transcript,
            decision=decision,
            reply_lang=reply_lang,
            reply_text=reply_text,
            reply_wav=reply_wav,
            stt_s=stt_s,
            brain_s=brain_s,
            tts_s=tts_out.elapsed_s,
        )

    def build_extracted_payload(self) -> dict[str, Any]:
        """Serialize Mode #2 rubric scores, category averages, follow-up threads, and JD match context."""
        answered = [o for o in self.outcomes.values() if o.status == "answered"]
        scored = [o for o in self.outcomes.values() if o.rubric_score is not None]
        category_scores: dict[str, int] = {}
        for cat in ("technical", "behavioral", "conditional", "logistics"):
            cat_vals = [o.rubric_score for o in scored if o.category == cat and o.rubric_score is not None]
            if cat_vals:
                category_scores[cat] = round(20 * sum(cat_vals) / len(cat_vals))  # scale 1..5 -> 20..100

        overall_score = (
            round(20 * sum(o.rubric_score for o in scored if o.rubric_score is not None) / len(scored))
            if (self.name_confirmed and scored)
            else 0
        )
        return {
            "mode": "mode2_intelligent",
            "source_mode": self.plan.source_mode,
            "name_confirmed": self.name_confirmed,
            "language_preference": self.language_preference,
            "total_topics": len(self.plan.topics),
            "answered_count": len(answered),
            "skipped_condition_count": sum(1 for o in self.outcomes.values() if o.status == "skipped_condition"),
            "overall_ai_fit_score": overall_score,
            "category_scores": category_scores,
            "matched_must_have": self.plan.pre_call_plan.matched_must_have if self.plan.pre_call_plan else [],
            "missing_must_have": self.plan.pre_call_plan.missing_must_have if self.plan.pre_call_plan else [],
            "topic_threads": [self.outcomes[t.id].to_dict() for t in self.plan.topics],
        }

    def finalize(self) -> dict[str, Any]:
        """Persist final Mode #2 threaded scorecard into PostgreSQL call_sessions."""
        payload = self.build_extracted_payload()
        save_session_result(
            call_id=self.call_id,
            status=self.final_status,
            active_language=self.active_language,
            extracted=payload,
            full_transcript_native="\n".join(self.transcript_lines),
            callback_requested_at=self.callback_time,
            ai_fit_score=payload["overall_ai_fit_score"],
        )
        return payload

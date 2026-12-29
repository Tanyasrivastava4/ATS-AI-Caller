"""
Mode #1: Dynamic User-Provided Q&A Screening Orchestrator.
Flow:
  1. Greeting + Candidate Name Confirmation (handles Wrong Person / Callback / Declined)
  2. Custom User-Defined Questions Loop (NOT hardcoded slots)
     - Counter-question handling (answers from JD/FAQs + returns to active question)
     - Incomplete / vague answer probing (up to per-question max_retries, then moves on cleanly)
     - Multi-question extraction if candidate answers ahead
  3. Warm Closing + Structured Per-Question JSON saved in PostgreSQL
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any

import httpx

from app.config import settings
from app.db.init_db import create_call_session, get_conn, log_turn, save_session_result
from app.voice_bot.voice_pipeline import (
    DEVANAGARI_RE,
    GROQ_CHAT_URL,
    PiperTTS,
    build_dynamic_stt_prompt,
)

NAME_CONFIRM_PROMPT = """You are Priya, a polite HR screening voice assistant at {company} calling {candidate_name} regarding the {role} role.
You just asked to confirm if you are speaking with {candidate_name} (on a noisy phone line).

COMPANY / JOB FACTS:
{job_facts}

NEXT STEP ONCE NAME IS CONFIRMED:
{next_step_instruction}

RULES:
1. Classify the candidate's response into ONE decision:
   - "CONFIRMED": Speaker confirms they are {candidate_name} (e.g. "Yes speaking", "Haan main bol raha hoon", "Yes tell me"). If they ALSO ask a quick question while confirming, answer it briefly in `reply_text` AND smoothly perform the NEXT STEP!
   - "WRONG_PERSON": Wrong number or different person (e.g. "Wrong number", "Nobody by that name here").
   - "CALLBACK_REQUESTED": Not available right now / driving / busy / asks to call back later.
   - "DECLINED": Not interested in the job / stop calling.
   - "COUNTER_QUESTION": Asks who is calling or what the call/company is about BEFORE confirming identity.
   - "UNCLEAR": Unintelligible / only "Hello?" / background noise.
2. Check if the candidate ALREADY stated a call language preference in this reply (`preferred_lang`):
   - "en" if they explicitly asked to speak in English (e.g. "Please speak in English", "English mein baat karein")
   - "hi" if they explicitly asked to speak in Hindi (e.g. "Hindi mein baat karo", "Can we speak in Hindi?")
   - "both" if they explicitly asked for both / Hinglish
   - null otherwise
3. Language & Persona:
   - Priya is FEMALE: when speaking Hindi, ALWAYS use female grammar ("समझ नहीं पाई", "करूंगी", "नोट कर लूंगी"), NEVER male ("समझ नहीं पाया", "करूंगा").
   - Only set reply_lang="hi" if candidate clearly used Hindi/Hinglish words; keep "en" if they spoke English (even with Indian city names like Gurugram/Noida).
   - If reply_lang="en": reply_text MUST be pure English ASCII (ZERO Devanagari).
   - If reply_lang="hi": write polite Hindi in Devanagari (spell loanwords phonetically in Devanagari like "नोएडा", "हाइब्रिड", "ऑफिस").
4. reply_text (1-2 short spoken sentences for TTS, no markdown):
   - If CONFIRMED: thank briefly and perform NEXT STEP ({next_step_instruction}).
   - If WRONG_PERSON: apologize politely and say goodbye.
   - If CALLBACK_REQUESTED / DECLINED: confirm politely and say goodbye.
   - If COUNTER_QUESTION / UNCLEAR: answer briefly (never invent facts not in COMPANY / JOB FACTS) and re-ask if you are speaking with {candidate_name}.

Return ONLY valid JSON:
{{"decision":"CONFIRMED|WRONG_PERSON|CALLBACK_REQUESTED|DECLINED|COUNTER_QUESTION|UNCLEAR","preferred_lang":"en|hi|both|null","reply_lang":"en|hi","callback_time":null,"reply_text":"..."}}"""


LANGUAGE_CONFIRM_PROMPT = """You are Priya, a polite female HR screening voice assistant at {company} speaking with {candidate_name} regarding the {role} role.
You just asked whether they prefer to continue this call in English, Hindi, or both (Hinglish).

COMPANY / JOB FACTS:
{job_facts}

FIRST_QUESTION TO ASK ONCE LANGUAGE IS CHOSEN:
"{first_question}"

RULES:
1. Classify the candidate's response into ONE decision:
   - "ENGLISH": Candidate chooses English (e.g. "English", "English please", "English is fine", "अंग्रेज़ी"). Set chosen_lang="en", reply_lang="en".
   - "HINDI": Candidate chooses Hindi (e.g. "Hindi", "Hindi mein", "हिंदी में बात करते हैं"). Set chosen_lang="hi", reply_lang="hi".
   - "BOTH": Candidate chooses both / Hinglish / either (e.g. "Both", "Dono", "Hinglish", "Either is fine", "Koi bhi chalega"). Set chosen_lang="both", and match reply_lang to what they spoke ("en" or "hi").
   - "CALLBACK_REQUESTED": Busy / asks to call back later. Set callback_time.
   - "DECLINED": Not interested / hang up.
   - "COUNTER_QUESTION": Asks a job/company question before choosing a language. Answer briefly from COMPANY / JOB FACTS and re-ask English, Hindi, or both.
   - "UNCLEAR": Unintelligible / unrelated. Politely apologize ("I did not catch that..." / "माफ़ कीजिए, मैं समझ नहीं पाई...") and re-ask English, Hindi, or both.
2. Language & Persona:
   - Priya is FEMALE: in Hindi, ALWAYS use female grammar ("समझ नहीं पाई", "करूंगी", "नोट कर लूंगी").
   - If reply_lang="en": reply_text MUST be pure English ASCII (ZERO Devanagari).
   - If reply_lang="hi": write polite Hindi in Devanagari (spell loanwords phonetically in Devanagari like "नॉएडा", "हाइब्रिड", "ऑफिस").
3. reply_text (1-2 short spoken sentences for TTS, no markdown):
   - When decision is ENGLISH, HINDI, or BOTH: thank briefly (e.g. "Sure, let's continue in English." / "ठीक है, हम हिंदी में बात करते हैं।") and immediately ask FIRST_QUESTION ("{first_question}") translated naturally into reply_lang!

Return ONLY valid JSON:
{{"decision":"ENGLISH|HINDI|BOTH|CALLBACK_REQUESTED|DECLINED|COUNTER_QUESTION|UNCLEAR","chosen_lang":"en|hi|both|null","reply_lang":"en|hi","callback_time":null,"reply_text":"..."}}"""


QUESTION_TURN_PROMPT = """You are Priya, a polite HR screening voice assistant at {company} speaking with {candidate_name} about the {role} role.
You are reading noisy phone ASR transcripts in English, Hindi, or Hinglish.

JOB & RECRUITER FAQ FACTS:
{job_facts}

ACTIVE QUESTION (id={q_id}):
- Question: {q_text}
- What counts as a complete answer: {q_criteria}
- Retry Status: Attempt {attempt_num} of {max_attempts} ({retry_hint})

PREVIOUS QUESTIONS ALREADY ASKED (candidate may ask to correct/change one):
{previous_block}

UPCOMING QUESTIONS (only note if candidate already answered one in the same breath):
{upcoming_block}

RULES:
1. Classify the candidate's response into EXACTLY ONE decision:
   - "COUNTER_QUESTION": Candidate asks their own question (FAQ, salary, location, cab, shift, role detail) instead of clearly answering ACTIVE QUESTION, OR asks a question and expects an answer first.
   - "REVISION": Candidate wants to change, correct, or revisit an answer from PREVIOUS QUESTIONS ALREADY ASKED WITHOUT answering ACTIVE QUESTION in the same turn.
   - "CALLBACK_REQUESTED": Candidate says they are busy / asks to call later / gives a callback time.
   - "DECLINED": Candidate refuses the role or wants to end the interview.
   - "COMPLETE": Candidate gave a clear, concrete answer satisfying ACTIVE QUESTION's criteria (even if they ALSO changed a previous answer in the same turn).
   - "INCOMPLETE": Answer is vague ("depends", "maybe", "will check"), off-topic, unclear, or misses what ACTIVE QUESTION asked for.
2. Extraction:
   - `extracted_answer`: concise English summary of what they answered for ACTIVE QUESTION (or partial note if INCOMPLETE; null if none).
   - `also_answered`: dict of `{{question_id: concise_answer}}` ONLY if candidate clearly answered an UPCOMING question too; otherwise `{{}}`.
   - `updated_previous`: dict of `{{question_id: concise_updated_answer}}` whenever candidate changed or corrected an answer in PREVIOUS QUESTIONS (for BOTH `REVISION` and `COMPLETE` turns); otherwise `{{}}`.
   - `revisit_question_id`: string `question_id` ONLY when `decision == "REVISION"` and candidate asked to go back to re-answer that previous question WITHOUT stating the new value yet; otherwise `null`.
3. Language & Persona rules:
   - Priya is FEMALE: when speaking Hindi, ALWAYS use female grammar ("समझ नहीं पाई", "नोट कर लूंगी", "करूंगी"), NEVER male ("समझ नहीं पाया", "करूंगा").
   - Only set reply_lang="hi" if candidate clearly spoke Hindi/Hinglish words; keep "en" if they spoke English (even with Indian names/cities like Gurugram/Noida).
   - If reply_lang="en": reply_text MUST be 100% pure English ASCII (ZERO Devanagari).
   - If reply_lang="hi": polite Hindi in Devanagari (spell English HR terms phonetically in Devanagari so TTS pronounces cleanly).
4. Anti-hallucination & Closing rules:
   - Answer COUNTER_QUESTION strictly from JOB & RECRUITER FAQ FACTS. If NOT in the facts, say politely that the HR recruiter will share those exact details after this brief screening.
   - NEVER promise to send a Job Description email unless the candidate explicitly asked for it in this turn!
5. reply_text (1-2 concise spoken sentences for TTS, no markdown):
   - If COUNTER_QUESTION: answer briefly, then politely re-ask ACTIVE QUESTION.
   - If REVISION with `updated_previous`: confirm the updated answer for that previous question briefly, then politely re-ask ACTIVE QUESTION.
   - If REVISION with `revisit_question_id` (no new value yet): acknowledge politely and ask that previous question again.
   - If INCOMPLETE and NOT final attempt: politely clarify/probe specifically for what is missing in ACTIVE QUESTION.
   - If COMPLETE, OR INCOMPLETE on FINAL attempt: briefly acknowledge ({final_ack_rule}, plus note any previous-answer update if `updated_previous` was set). If you marked any upcoming question in `also_answered`, DO NOT ask that already-answered question — instead ask the FIRST still-unanswered question from UPCOMING QUESTIONS (or close warmly if all remaining questions are now answered); otherwise {next_step_instruction}.
   - If CALLBACK_REQUESTED / DECLINED: confirm politely and say goodbye.

Return ONLY valid JSON:
{{"decision":"COMPLETE|INCOMPLETE|COUNTER_QUESTION|REVISION|CALLBACK_REQUESTED|DECLINED","reply_lang":"en|hi","extracted_answer":null,"also_answered":{{}},"updated_previous":{{}},"revisit_question_id":null,"callback_time":null,"reply_text":"..."}}"""


@dataclass
class CustomQuestion:
    """One dynamic screening question configured by the recruiter/user."""

    id: str
    question: str
    answer_criteria: str = "A clear, direct, specific answer addressing the question."
    required: bool = True
    max_retries: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "answer_criteria": self.answer_criteria,
            "required": self.required,
            "max_retries": self.max_retries,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], idx: int = 1) -> "CustomQuestion":
        return cls(
            id=str(data.get("id") or f"q{idx}"),
            question=str(data["question"]).strip(),
            answer_criteria=str(
                data.get("answer_criteria") or "A clear, direct, specific answer addressing the question."
            ).strip(),
            required=bool(data.get("required", True)),
            max_retries=max(0, int(data.get("max_retries", 2))),
        )


@dataclass
class QuestionOutcome:
    """Tracks progress, retries, counter-questions, and answer for one CustomQuestion."""

    q_id: str
    question: str
    status: str = "pending"  # pending | answered | incomplete | skipped
    answer: str | None = None
    attempts: int = 0
    raw_responses: list[str] = field(default_factory=list)
    counter_questions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.q_id,
            "question": self.question,
            "status": self.status,
            "answer": self.answer,
            "attempts": self.attempts,
            "raw_responses": self.raw_responses,
            "counter_questions": self.counter_questions,
        }


@dataclass
class DynamicCallConfig:
    """User/CRM-provided call script configuration (zero hardcoded slots)."""

    candidate_name: str
    role: str
    company: str
    questions: list[CustomQuestion]
    job_facts: str = ""
    template_id: str = "tpl_dynamic_custom"
    job_id: str = "job_custom"
    creator_id: str = "creator_1"
    candidate_id: str = "cand_custom"
    resume_id: str | None = None
    phones: list[str] = field(default_factory=lambda: ["+919800000001"])
    max_name_retries: int = 2
    ask_language_preference: bool = True


@dataclass
class DynamicTurnResult:
    """Result returned for one processed user turn (text or audio)."""

    turn_num: int
    stage_before: str
    topic_id: str
    transcript: str
    decision: str
    reply_lang: str
    reply_text: str
    reply_wav: Path
    stt_s: float
    brain_s: float
    tts_s: float


def save_screening_template(
    template_id: str,
    job_id: str,
    title: str,
    greeting_script: str,
    questions: list[CustomQuestion],
    created_by: str = "creator_1",
) -> None:
    """Persist a custom dynamic Q&A template in PostgreSQL screening_templates."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO screening_templates (
                    id, job_id, round_type, title, conversation_mode, language_mode,
                    greeting_script, questions_or_topics_json, created_by
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (id) DO UPDATE SET
                    title = EXCLUDED.title,
                    greeting_script = EXCLUDED.greeting_script,
                    questions_or_topics_json = EXCLUDED.questions_or_topics_json
                """,
                (
                    template_id,
                    job_id,
                    "screening_r1",
                    title,
                    "dynamic_qa",
                    "auto",
                    greeting_script,
                    json.dumps([q.to_dict() for q in questions], ensure_ascii=False),
                    created_by,
                ),
            )
        conn.commit()


def load_screening_template(template_id: str) -> list[CustomQuestion]:
    """Load custom questions JSON from PostgreSQL screening_templates."""
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT questions_or_topics_json FROM screening_templates WHERE id = %s",
                (template_id,),
            )
            row = cur.fetchone()
    if not row:
        raise LookupError(f"Template {template_id!r} not found in screening_templates")
    raw_items = row["questions_or_topics_json"] or []
    return [CustomQuestion.from_dict(item, i) for i, item in enumerate(raw_items, 1)]


class DynamicQABrain:
    """Stage-aware Groq LLM evaluator for Name Confirmation + Custom Dynamic Q&A."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.model = model or settings.groq_llm_model
        self.api_key = api_key or settings.groq_api_key
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is missing from environment/.env.")
        self.client = httpx.Client(
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )

    def close(self) -> None:
        self.client.close()

    def _post_json(self, system_prompt: str, user_prompt: str) -> tuple[dict[str, Any], float]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 500,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if "qwen3" in self.model:
            payload["reasoning_effort"] = "none"
        elif "gpt-oss" in self.model:
            payload["reasoning_effort"] = "low"

        t0 = time.perf_counter()
        resp: httpx.Response | None = None
        for attempt in range(4):
            t0 = time.perf_counter()
            resp = self.client.post(GROQ_CHAT_URL, json=payload)
            if resp.status_code not in {429, 503}:
                break
            wait_s = min(
                max(float(resp.headers.get("retry-after", "3.0")), 2.0 * (attempt + 1)) + 0.4,
                20.0,
            )
            time.sleep(wait_s)
        assert resp is not None
        resp.raise_for_status()
        elapsed = round(time.perf_counter() - t0, 3)

        raw = resp.json()["choices"][0]["message"].get("content") or "{}"
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        parsed = json.loads(cleaned)

        reply_lang = parsed.get("reply_lang", "en")
        reply_text = (parsed.get("reply_text") or "").strip()
        if reply_lang == "en" and DEVANAGARI_RE.search(reply_text):
            reply_lang = "hi"
        parsed["reply_lang"] = reply_lang
        parsed["reply_text"] = reply_text
        return parsed, elapsed

    def evaluate_name_confirmation(
        self,
        cfg: DynamicCallConfig,
        bot_asked: str,
        transcript: str,
        detected_lang: str,
        ask_language_preference: bool = False,
    ) -> tuple[dict[str, Any], float]:
        first_q = cfg.questions[0].question if cfg.questions else "thank you"
        if ask_language_preference:
            next_step = (
                "politely ask which language they prefer to continue in: English, Hindi, or both"
            )
        else:
            next_step = f'ask FIRST_QUESTION: "{first_q}"'
        sys_prompt = (
            NAME_CONFIRM_PROMPT
            .replace("{company}", cfg.company)
            .replace("{candidate_name}", cfg.candidate_name)
            .replace("{role}", cfg.role)
            .replace("{job_facts}", cfg.job_facts or f"- Role: {cfg.role} at {cfg.company}")
            .replace("{next_step_instruction}", next_step)
        )
        user_prompt = (
            f"BOT ASKED: {bot_asked}\n"
            f"CANDIDATE TRANSCRIPT (detected={detected_lang}): {transcript}"
        )
        return self._post_json(sys_prompt, user_prompt)

    def evaluate_language_preference(
        self,
        cfg: DynamicCallConfig,
        bot_asked: str,
        transcript: str,
        detected_lang: str,
    ) -> tuple[dict[str, Any], float]:
        first_q = cfg.questions[0].question if cfg.questions else "thank you"
        sys_prompt = (
            LANGUAGE_CONFIRM_PROMPT
            .replace("{company}", cfg.company)
            .replace("{candidate_name}", cfg.candidate_name)
            .replace("{role}", cfg.role)
            .replace("{job_facts}", cfg.job_facts or f"- Role: {cfg.role} at {cfg.company}")
            .replace("{first_question}", first_q)
        )
        user_prompt = (
            f"BOT ASKED: {bot_asked}\n"
            f"CANDIDATE TRANSCRIPT (detected={detected_lang}): {transcript}"
        )
        return self._post_json(sys_prompt, user_prompt)

    def evaluate_question_turn(
        self,
        cfg: DynamicCallConfig,
        active_q: CustomQuestion,
        attempts_so_far: int,
        upcoming_questions: list[CustomQuestion],
        bot_asked: str,
        transcript: str,
        detected_lang: str,
        previous_outcomes: list[tuple[CustomQuestion, QuestionOutcome]] | None = None,
    ) -> tuple[dict[str, Any], float]:
        max_attempts = 1 + active_q.max_retries
        attempt_num = attempts_so_far + 1
        is_final_attempt = attempt_num >= max_attempts

        next_after = upcoming_questions[0] if upcoming_questions else None
        if next_after:
            next_step_instruction = f'smoothly ask the next question: "{next_after.question}"'
        else:
            next_step_instruction = "thank them warmly and close the call cleanly (all questions covered)"

        previous_block = "\n".join(
            f'- [{q.id}] Question: "{q.question}" | Recorded Answer: {out.answer or "None"} (status={out.status})'
            for q, out in (previous_outcomes or [])
        ) or "- NONE"

        upcoming_block = "\n".join(
            f"- [{q.id}] {q.question}" for q in upcoming_questions
        ) or "- NONE (this is the final question)"

        retry_hint = (
            "CRITICAL FINAL ATTEMPT: DO NOT re-ask or probe this question again even if INCOMPLETE — accept whatever partial info was given, say 'No problem, we can check that later', and move straight to the next step!"
            if is_final_attempt
            else "can politely probe once more if answer is vague or incomplete"
        )
        final_ack_rule = (
            "if INCOMPLETE on final attempt, say 'No problem, we can check on that later' before moving on"
            if is_final_attempt
            else "acknowledge answer briefly"
        )

        sys_prompt = (
            QUESTION_TURN_PROMPT
            .replace("{company}", cfg.company)
            .replace("{candidate_name}", cfg.candidate_name)
            .replace("{role}", cfg.role)
            .replace("{job_facts}", cfg.job_facts or f"- Role: {cfg.role} at {cfg.company}")
            .replace("{q_id}", active_q.id)
            .replace("{q_text}", active_q.question)
            .replace("{q_criteria}", active_q.answer_criteria)
            .replace("{attempt_num}", str(attempt_num))
            .replace("{max_attempts}", str(max_attempts))
            .replace("{retry_hint}", retry_hint)
            .replace("{previous_block}", previous_block)
            .replace("{upcoming_block}", upcoming_block)
            .replace("{final_ack_rule}", final_ack_rule)
            .replace("{next_step_instruction}", next_step_instruction)
        )
        user_prompt = (
            f"BOT JUST ASKED: {bot_asked}\n"
            f"CANDIDATE TRANSCRIPT (detected={detected_lang}): {transcript}"
        )
        return self._post_json(sys_prompt, user_prompt)


class DynamicQAOrchestrator:
    """
    Runs Mode #1 dynamic interview flow:
      Greeting + Name Confirmation -> Custom Questions Loop -> PostgreSQL Report.
    """

    def __init__(
        self,
        call_id: str,
        config: DynamicCallConfig,
        brain: DynamicQABrain,
        tts: PiperTTS,
        audio_out_dir: Path,
        stt: Any = None,
        stt_language: str | None = None,
    ) -> None:
        if not config.questions:
            raise ValueError("DynamicCallConfig.questions must contain at least 1 custom question.")
        self.call_id = call_id
        self.config = config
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
        self.outcomes: dict[str, QuestionOutcome] = {
            q.id: QuestionOutcome(q_id=q.id, question=q.question)
            for q in config.questions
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
            f"This is Priya calling from {config.company} regarding the {config.role} role."
        )

    def start(self) -> Path:
        """Persist pre-call template & session in PostgreSQL and generate greeting WAV."""
        save_screening_template(
            template_id=self.config.template_id,
            job_id=self.config.job_id,
            title=f"{self.config.role} Custom Screening",
            greeting_script=self.last_bot_text,
            questions=self.config.questions,
            created_by=self.config.creator_id,
        )
        create_call_session(
            call_id=self.call_id,
            candidate_id=self.config.candidate_id,
            job_id=self.config.job_id,
            creator_id=self.config.creator_id,
            resume_id=self.config.resume_id,
            phones=self.config.phones,
            active_language=self.active_language,
            context_snapshot={
                "candidate_name": self.config.candidate_name,
                "role": self.config.role,
                "company": self.config.company,
                "job_facts": self.config.job_facts,
            },
            conversation_plan={
                "mode": "dynamic_qa_v1",
                "template_id": self.config.template_id,
                "questions": [q.to_dict() for q in self.config.questions],
            },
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
        )
        self.transcript_lines.append(f"[BOT en] {self.last_bot_text}")
        return greeting_wav

    def _next_pending_index(self, start_from: int = 0) -> int | None:
        for idx in range(start_from, len(self.config.questions)):
            q_id = self.config.questions[idx].id
            if self.outcomes[q_id].status == "pending":
                return idx
        return None

    def _upcoming_questions(self) -> list[CustomQuestion]:
        return [
            self.config.questions[i]
            for i in range(self.current_idx + 1, len(self.config.questions))
            if self.outcomes[self.config.questions[i].id].status == "pending"
        ]

    def _previous_outcomes(self) -> list[tuple[CustomQuestion, QuestionOutcome]]:
        return [
            (q, self.outcomes[q.id])
            for idx, q in enumerate(self.config.questions)
            if idx != self.current_idx and self.outcomes[q.id].status in {"answered", "incomplete"}
        ]

    def step_audio(self, wav_path: str | Path) -> DynamicTurnResult:
        """Transcribe WAV via configured STT, then advance state machine via Brain + TTS."""
        if self.stt is None:
            raise RuntimeError("No STT engine configured on DynamicQAOrchestrator.")
        stt_prompt = build_dynamic_stt_prompt(
            role=self.config.role,
            company=self.config.company,
            last_bot_text=self.last_bot_text,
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
        """Process one candidate text turn through Name Confirmation or Custom Q&A."""
        if self.done:
            raise RuntimeError(f"Call {self.call_id} is already finished (status={self.final_status}).")

        self.turn_num += 1
        stage_before = self.stage

        if self.stage == "confirm_name":
            topic_id = "confirm_name"
            should_ask_lang = self.config.ask_language_preference and self.stt_language is None
            brain_res, brain_s = self.brain.evaluate_name_confirmation(
                cfg=self.config,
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
                    self.current_idx = self._next_pending_index(0) or 0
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
                    self.current_idx = self._next_pending_index(0) or 0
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
                cfg=self.config,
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
                self.current_idx = self._next_pending_index(0) or 0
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
                    self.current_idx = self._next_pending_index(0) or 0
                    first_q = self.config.questions[self.current_idx].question
                    reply_text = (
                        f"No problem, we can continue in English or Hindi. {first_q}"
                        if reply_lang == "en"
                        else f"कोई बात नहीं, आप इंग्लिश या हिंदी किसी में भी बात कर सकते हैं। {first_q}"
                    )
        else:
            active_q = self.config.questions[self.current_idx]
            outcome = self.outcomes[active_q.id]
            topic_id = active_q.id
            upcoming = self._upcoming_questions()
            previous = self._previous_outcomes()

            brain_res, brain_s = self.brain.evaluate_question_turn(
                cfg=self.config,
                active_q=active_q,
                attempts_so_far=outcome.attempts,
                upcoming_questions=upcoming,
                bot_asked=self.last_bot_text,
                transcript=transcript,
                detected_lang=detected_lang,
                previous_outcomes=previous,
            )
            decision = brain_res.get("decision", "INCOMPLETE")
            reply_lang = brain_res.get("reply_lang", "en")
            reply_text = brain_res.get("reply_text", "")
            ext_ans = brain_res.get("extracted_answer")
            updated_prev = brain_res.get("updated_previous") or {}

            for prev_id, prev_val in updated_prev.items():
                if prev_id in self.outcomes and prev_val and prev_id != active_q.id:
                    self.outcomes[prev_id].status = "answered"
                    self.outcomes[prev_id].answer = str(prev_val).strip()
                    self.outcomes[prev_id].raw_responses.append(f"[REVISED] {transcript}")

            if decision != "REVISION":
                outcome.raw_responses.append(transcript)

            if decision == "COMPLETE":
                expected_next_id = upcoming[0].id if upcoming else None
                outcome.status = "answered"
                outcome.answer = str(ext_ans).strip() if ext_ans else transcript
                for extra_id, extra_val in (brain_res.get("also_answered") or {}).items():
                    if extra_id in self.outcomes and extra_val and self.outcomes[extra_id].status == "pending":
                        self.outcomes[extra_id].status = "answered"
                        self.outcomes[extra_id].answer = str(extra_val).strip()
                nxt = self._next_pending_index(self.current_idx + 1)
                if nxt is None:
                    self.done = True
                    self.stage = "done"
                    self.final_status = "completed"
                    if expected_next_id is not None:
                        reply_text = (
                            f"Thank you, {self.config.candidate_name}. That covers all my questions today, and our HR team will get back to you soon. Have a great day!"
                            if reply_lang == "en"
                            else f"धन्यवाद {self.config.candidate_name}। आज के सभी सवाल पूरे हो गए हैं, हमारी एचआर टीम आपसे जल्द संपर्क करेगी। आपका दिन शुभ हो!"
                        )
                else:
                    self.current_idx = nxt
                    next_q = self.config.questions[nxt]
                    # If also_answered skipped expected_next_id, guarantee Priya speaks the real next_q
                    if next_q.id != expected_next_id:
                        q_words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", next_q.question)]
                        overlap = sum(1 for w in q_words if w in reply_text.lower())
                        if overlap < min(2, len(q_words)):
                            reply_text = (
                                f"Great, I have noted that down. Moving to the next question: {next_q.question}"
                                if reply_lang == "en"
                                else f"बहुत बढ़िया, मैंने इसे नोट कर लिया है। अगला सवाल: {next_q.question}"
                            )

            elif decision == "REVISION":
                rev_id = brain_res.get("revisit_question_id")
                if not updated_prev and rev_id in self.outcomes and rev_id != active_q.id:
                    rev_idx = next(i for i, q in enumerate(self.config.questions) if q.id == rev_id)
                    self.outcomes[rev_id].status = "pending"
                    self.outcomes[rev_id].attempts = 0
                    self.current_idx = rev_idx

            elif decision == "INCOMPLETE":
                outcome.attempts += 1
                if ext_ans:
                    outcome.answer = str(ext_ans).strip()
                if outcome.attempts > active_q.max_retries:
                    outcome.status = "incomplete"
                    nxt = self._next_pending_index(self.current_idx + 1)
                    if nxt is None:
                        self.done = True
                        self.stage = "done"
                        self.final_status = "completed"
                        if "thank" not in reply_text.lower() and "धन्यवाद" not in reply_text:
                            reply_text = (
                                "No problem, thank you for your time today. Our HR team will get back to you soon. Goodbye!"
                                if reply_lang == "en"
                                else "कोई बात नहीं, आपके समय के लिए धन्यवाद। हमारी टीम आपसे जल्द संपर्क करेगी। अलविदा।"
                            )
                    else:
                        self.current_idx = nxt
                        next_q = self.config.questions[nxt]
                        # Guarantee spoken transition advances to next_q instead of re-probing exhausted active_q
                        q_words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", next_q.question)]
                        overlap = sum(1 for w in q_words if w in reply_text.lower())
                        if overlap < min(2, len(q_words)):
                            reply_text = (
                                f"No problem at all, we will note that down. Moving to the next question: {next_q.question}"
                                if reply_lang == "en"
                                else f"कोई बात नहीं, हम इसे नोट कर लेंगे। अगला सवाल: {next_q.question}"
                            )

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
            response_latency_ms=cand_latency_ms,
        )
        self.transcript_lines.append(f"[CAND {detected_lang}] {transcript}")

        reply_wav = self.audio_out_dir / f"turn_{self.turn_num:02d}_bot_{reply_lang}.wav"
        tts_out = self.tts.synthesize(reply_text, reply_lang, reply_wav)

        log_turn(
            call_id=self.call_id,
            topic_or_q_id=topic_id,
            speaker="bot",
            spoken_text=reply_text,
            detected_language=reply_lang,
            intent_or_move=f"REPLY_{decision}",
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
        """Serialize complete Name Confirmation + per-question Q&A results."""
        answered_cnt = sum(1 for o in self.outcomes.values() if o.status == "answered")
        return {
            "name_confirmed": self.name_confirmed,
            "language_preference": self.language_preference,
            "total_questions": len(self.config.questions),
            "answered_count": answered_cnt,
            "qa_results": [self.outcomes[q.id].to_dict() for q in self.config.questions],
        }

    def finalize(self) -> dict[str, Any]:
        """Persist final dynamic Q&A scorecard into PostgreSQL call_sessions."""
        payload = self.build_extracted_payload()
        answered_cnt = payload["answered_count"]
        total_cnt = max(1, payload["total_questions"])
        score = round(100 * answered_cnt / total_cnt) if self.name_confirmed else 0
        save_session_result(
            call_id=self.call_id,
            status=self.final_status,
            active_language=self.active_language,
            extracted=payload,
            full_transcript_native="\n".join(self.transcript_lines),
            callback_requested_at=self.callback_time,
            ai_fit_score=score,
        )
        return payload

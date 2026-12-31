"""
Dynamic-Prompting Multi-Turn AI Assistant (`question_assistant.py`).

Lets a recruiter or hiring manager collaborate conversationally in ANY phrasing or
language (handling typos, missing spaces like `technicalbehavioural`, Hindi/Hinglish):
  1. Minimal opening greeting — waits for user to ask first before showing options.
  2. Semantic Intent Classifier (`DIRECTIVE_PARSE_PROMPT`) understands noisy text,
     fused words, typos, and Hindi/Hinglish, and clarifies category choice when open-ended.
  3. Dynamically builds the system prompt from ONLY relevant context blocks:
      * Strict category lock ("technical only", "technical+behavioral", "mix of all", etc.)
      * JD-only vs JD + Resume gap/project comparison (Qdrant OR uploaded resume file)
      * Complexity shifts & recruiter-typed manual questions mixed cleanly
"""

from dataclasses import dataclass
import json
from typing import Any

from app.voice_bot.context_loader import CandidateProfile, JobRequirement
from app.voice_bot.pre_call_planner import PreCallPlan, build_pre_call_plan
from app.voice_bot.question_planner import (
    VALID_CATEGORIES,
    InterviewTopic,
    PlannedInterview,
    _build_stt_terms,
    _format_candidate_block,
    _groq_json_call,
    _interleave_topics,
)

CATEGORY_DESCRIPTIONS = {
    "technical": '"technical": Core functional/domain skills strictly from THIS JD (never inject unrelated IT jargon into non-IT roles).',
    "behavioral": '"behavioral": Past real-life ownership, escalations, stakeholder alignment, failures, or deadline trade-offs.',
    "conditional": '"conditional": "What-if" situational scenarios for this role AND/OR conditional follow-on questions with `trigger_if`.',
    "logistics": '"logistics": Practical checks like notice period, CTC, location/relocation, or work mode.',
}

DIRECTIVE_PARSE_PROMPT = """You are a semantic intent parser for an HR Interview Question AI Assistant.
The recruiter may write with typos (e.g. "techncial", "behavorial"), NO spaces (e.g. "technicalbehavioural", "techcond"), Hinglish ("sirf technical sawal do", "dono mix chahiye"), Hindi (Devanagari), or any other language.

STATE:
- Has draft questions already: {has_draft}
- Current draft categories: {current_categories}
- Recent chat context:
{recent_chat}

CURRENT RECRUITER MESSAGE:
"{user_message}"

Classify into ONE `intent`:
1. "APPROVE": ONLY if `has_draft` is true and recruiter approves/confirms/says done/yes/save/start.
2. "ASK_TYPE_CLARIFICATION": ONLY when `has_draft` is false AND recruiter has NOT confirmed a complete final choice yet:
   - e.g., greeting ("hi", "hello"), vague ("prepare questions", "give questions from this JD", "prepare questions from JD and resume"),
   - OR asked broadly for one area without specifying "only" or a mix (e.g. "provide technical questions for this JD", "can you give technical questions") -> set `suggested_categories` to what they mentioned (e.g. `["technical"]`) and ask cleanly whether they want ONLY that type, or a mix with behavioral/conditional/custom!
   - IMPORTANT: Do NOT choose ASK_TYPE_CLARIFICATION if they ALREADY said "only" / "sirf" / "strictly" (e.g. "technical only", "4 technical questions only", "sirf technical"), OR asked for a mix/multiple types (e.g. "technicalbehavioural", "mix of technical and behavioral", "all types", "everything"), OR typed their own custom question directly (`"add: ..."`), OR already replied to a clarification question!
3. "GENERATE": `has_draft` is false and intent is clear enough to generate now (strict single category with "only/sirf", multiple combined like "technicalbehavioural", "mix", "all", or answering clarification).
4. "EDIT_OR_ADD": `has_draft` is true and recruiter wants to add categories/questions, refine complexity, swap/delete questions, regenerate, or type custom questions.

Also extract:
- `requested_categories`: list from ["technical","behavioral","conditional","logistics"] mentioned/implied (infer accurately across typos, missing spaces like "technicalbehavioural" -> ["technical","behavioral"], Hindi "तकनीकी" -> ["technical"], "व्यावहारिक" -> ["behavioral"], "परिस्थितिजन्य/situational" -> ["conditional"], "mix/all/everything" -> ["technical","behavioral","conditional"]).
- `keep_existing`: boolean (true when editing/adding onto existing draft; false if replacing all).
- `requested_count`: integer if recruiter stated a number of questions, else null.
- `reply_language`: short language name/code matching the recruiter's message ("English", "Hindi", "Hinglish", etc.).
- `clarification_message`: If `intent == "ASK_TYPE_CLARIFICATION"`, write a concise, friendly reply in `reply_language` asking what question types they want (1. Technical/domain only, 2. Behavioral, 3. Conditional/situational, 4. Mix of types, or type their own questions). Else empty string "".

Return ONLY valid JSON:
{"intent":"APPROVE|ASK_TYPE_CLARIFICATION|GENERATE|EDIT_OR_ADD","requested_categories":["technical"],"keep_existing":true,"requested_count":null,"reply_language":"English","clarification_message":""}"""

ASSISTANT_SYSTEM_HEADER = """You are an intelligent, conversational AI Interview Assistant helping a recruiter prepare screening questions for Priya (AI Recruiter).

JOB DESCRIPTION:
{job_facts}
{responsibilities_block}

{resume_section}
{draft_section}
{dynamic_rules_section}

RESPONSE RULES:
1. Reply in `{reply_language}` (matching the recruiter's language) inside `assistant_message` (concise, friendly, 1-2 sentences).
   - After generating or updating questions, ask ONE helpful follow-up question (e.g., whether they want to add missing types like behavioral/conditional/situational, adjust complexity, or add their own typed question).
2. Schema for each item in `questions`:
   - `id`: short snake_case slug (keep existing IDs when editing existing questions)
   - `category`: strictly one of {allowed_categories_json}
   - `question`: short, natural spoken sentence (15-25 words max for phone/voice interview, no markdown)
   - `answer_criteria`: concrete elements expected in a good answer
   - `follow_up_hint`: 1-line hint for follow-up probing
   - `trigger_if`: optional conditional rule string, or null
   - `max_follow_ups`: integer 0-2 (0 for simple logistics, 1-2 for technical/behavioral/conditional)
3. Stay 100% inside THIS JD's actual domain/industry (and THIS candidate's resume if provided). Handle any typos, missing spaces, or non-English requests gracefully.

Return ONLY valid JSON:
{"action":"GENERATED|UPDATED","assistant_message":"...","questions":[{"id":"...","category":"technical","question":"...","answer_criteria":"...","follow_up_hint":"...","trigger_if":null,"max_follow_ups":1}]}"""


@dataclass
class AssistantTurnResult:
    """Result of one conversational turn with QuestionAssistant."""

    action: str  # ASK_USER | GENERATED | UPDATED | APPROVED
    assistant_message: str
    topics: list[InterviewTopic]
    plan: PlannedInterview | None = None


def _parse_assistant_directives_semantic(
    user_message: str,
    existing_topics: list[InterviewTopic],
    history: list[dict[str, str]],
) -> dict[str, Any]:
    """Use LLM semantic intent classification so typos, missing spaces, & non-English work reliably."""
    recent_chat = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in history[-4:]
    ) or "(None yet)"
    current_cats = list(dict.fromkeys(t.category for t in existing_topics))
    sys_prompt = (
        DIRECTIVE_PARSE_PROMPT
        .replace("{has_draft}", "true" if existing_topics else "false")
        .replace("{current_categories}", json.dumps(current_cats))
        .replace("{recent_chat}", recent_chat)
        .replace("{user_message}", user_message.replace('"', '\\"'))
    )
    parsed = _groq_json_call(sys_prompt, "Parse the recruiter intent and categories accurately.", max_tokens=280)

    raw_cats = parsed.get("requested_categories") or []
    clean_cats = [str(c).strip().lower() for c in raw_cats if str(c).strip().lower() in VALID_CATEGORIES]
    if not clean_cats:
        clean_cats = current_cats if existing_topics else ["technical", "behavioral", "conditional"]

    keep_existing = bool(parsed.get("keep_existing", bool(existing_topics)))
    if existing_topics and keep_existing:
        allowed = list(dict.fromkeys(current_cats + clean_cats))
    else:
        allowed = list(dict.fromkeys(clean_cats))

    req_count = parsed.get("requested_count")
    if isinstance(req_count, (int, float)):
        req_count = max(1, min(12, int(req_count)))
    else:
        req_count = None

    return {
        "intent": str(parsed.get("intent") or ("EDIT_OR_ADD" if existing_topics else "GENERATE")).upper(),
        "requested_categories": clean_cats,
        "allowed_categories": allowed,
        "keep_existing": keep_existing,
        "requested_count": req_count,
        "reply_language": str(parsed.get("reply_language") or "English").strip() or "English",
        "clarification_message": str(parsed.get("clarification_message") or "").strip(),
    }


def _build_dynamic_assistant_prompt(
    job: JobRequirement,
    extra_responsibilities: str,
    candidate: CandidateProfile | None,
    pre_plan: PreCallPlan | None,
    topics: list[InterviewTopic],
    directives: dict[str, Any],
) -> tuple[str, list[str]]:
    """Assemble a tailored system prompt containing ONLY relevant JD, Resume, Draft, and Category blocks."""
    allowed = directives["allowed_categories"]
    req_cats = directives["requested_categories"]

    resp_block = f"- Key Responsibilities: {extra_responsibilities[:600]}" if extra_responsibilities else ""

    if candidate is not None and pre_plan is not None:
        resume_section = (
            "CANDIDATE RESUME & JD COMPARISON (Uploaded/Qdrant Profile):\n"
            + _format_candidate_block(candidate, pre_plan)
            + "\n- RESUME INTELLIGENCE RULE: Tailor questions to verify this candidate's claimed projects/experience against the JD and probe any missing JD must-have skills!"
        )
    else:
        resume_section = (
            "CANDIDATE RESUME: Not provided yet — design questions strictly from the Job Description above."
        )

    if topics:
        draft_section = "CURRENT DRAFT QUESTIONS (JSON):\n" + json.dumps(
            [t.to_dict() for t in topics], ensure_ascii=False, indent=2
        )
    else:
        draft_section = "CURRENT DRAFT QUESTIONS: None yet."

    if not topics:
        strict_note = (
            f"STRICT CATEGORY LOCK: Recruiter requested categories {req_cats}. "
            f"Generate ONLY categories in {allowed}; DO NOT include unrequested categories!"
        )
    elif directives["keep_existing"]:
        strict_note = (
            f"Keep untouched existing questions intact, and apply recruiter edits / additions "
            f"(focus categories: {req_cats}). Allowed categories: {allowed}."
        )
    else:
        strict_note = (
            f"Recruiter asked to replace/set categories to {allowed}. Generate cleanly within {allowed}."
        )

    cat_guide = "\n  ".join(CATEGORY_DESCRIPTIONS[c] for c in allowed if c in CATEGORY_DESCRIPTIONS)
    count_rule = (
        f"- Requested count hint: target ~{directives['requested_count']} questions as requested."
        if directives["requested_count"]
        else "- Default count if generating fresh: 4-6 questions unless recruiter specified otherwise."
    )
    dynamic_rules_section = (
        "DYNAMIC GENERATION / EDIT CONSTRAINTS FOR THIS TURN:\n"
        f"- {strict_note}\n"
        f"{count_rule}\n"
        f"- Allowed Categories Guide:\n  {cat_guide}\n"
        "- If recruiter types custom/manual question(s) in any language (even with typos or missing spaces), add them cleanly using their intent while preserving approved questions."
    )

    prompt = (
        ASSISTANT_SYSTEM_HEADER
        .replace("{job_facts}", job.to_facts_text())
        .replace("{responsibilities_block}", resp_block)
        .replace("{resume_section}", resume_section)
        .replace("{draft_section}", draft_section)
        .replace("{dynamic_rules_section}", dynamic_rules_section)
        .replace("{reply_language}", directives["reply_language"])
        .replace("{allowed_categories_json}", json.dumps(allowed))
    )
    return prompt, allowed


class QuestionAssistant:
    """Interactive multi-turn AI Assistant using semantic intent detection + dynamic prompting."""

    def __init__(
        self,
        job: JobRequirement,
        extra_responsibilities: str = "",
        candidate: CandidateProfile | None = None,
    ) -> None:
        self.job = job
        self.extra_responsibilities = extra_responsibilities
        self.candidate = candidate
        self.pre_plan: PreCallPlan | None = build_pre_call_plan(candidate, job) if candidate else None
        self.topics: list[InterviewTopic] = []
        self.history: list[dict[str, str]] = []
        self.approved: bool = False

    def attach_resume(self, candidate: CandidateProfile) -> None:
        """Attach or swap a candidate resume mid-conversation and recompute JD gap plan."""
        self.candidate = candidate
        self.pre_plan = build_pre_call_plan(candidate, self.job)

    def opening_prompt(self) -> str:
        """Clean initial prompt — lets user speak/ask first without dumping all options upfront."""
        if self.candidate:
            gaps = ", ".join(self.pre_plan.missing_must_have[:4]) if self.pre_plan and self.pre_plan.missing_must_have else "None"
            cand_note = (
                f" along with **{self.candidate.name}**'s resume "
                f"(Matched: {', '.join(self.pre_plan.matched_must_have) or 'None'} | Gaps: {gaps})"
            )
        else:
            cand_note = ""
        return (
            f"I loaded the JD for **{self.job.role}** ({len(self.job.must_have_skills)} must-have skills){cand_note}.\n"
            "What would you like me to prepare? (Ask in English, Hindi, or Hinglish — or type your own questions.)"
        )

    def current_plan(self, mix_strategy: str = "given") -> PlannedInterview | None:
        """Build a PlannedInterview from the current AI Assistant topic list."""
        if not self.topics:
            return None
        topics = _interleave_topics(self.topics) if mix_strategy == "interleaved" else list(self.topics)
        source = "auto_jd_resume" if self.candidate else "ai_assistant_jd"
        return PlannedInterview(
            source_mode=source,
            job=self.job,
            topics=topics,
            candidate=self.candidate,
            pre_call_plan=self.pre_plan,
            extra_responsibilities=self.extra_responsibilities,
            extra_stt_terms=_build_stt_terms(self.job, self.candidate),
        )

    def step(self, user_message: str) -> AssistantTurnResult:
        """Process one conversational turn using semantic intent parsing + dynamically assembled prompt."""
        clean = user_message.strip()
        if not clean:
            return AssistantTurnResult(
                action="ASK_USER",
                assistant_message=self.opening_prompt(),
                topics=list(self.topics),
                plan=self.current_plan(),
            )

        directives = _parse_assistant_directives_semantic(clean, self.topics, self.history)
        intent = directives["intent"]

        if intent == "APPROVE" and self.topics:
            self.approved = True
            return AssistantTurnResult(
                action="APPROVED",
                assistant_message=f"Approved {len(self.topics)} questions.",
                topics=list(self.topics),
                plan=self.current_plan(),
            )

        if intent == "ASK_TYPE_CLARIFICATION":
            clarify_msg = directives["clarification_message"] or (
                f"Sure! For **{self.job.role}**, what type of questions would you like?\n"
                "  1. Technical / domain questions only\n"
                "  2. Behavioral questions\n"
                "  3. Conditional / situational scenarios\n"
                "  4. Mix of all types (or type your own questions directly)"
            )
            self.history.append({"role": "recruiter", "content": clean})
            self.history.append({"role": "ai_assistant", "content": clarify_msg})
            return AssistantTurnResult(
                action="ASK_USER",
                assistant_message=clarify_msg,
                topics=list(self.topics),
                plan=self.current_plan(),
            )

        sys_prompt, allowed = _build_dynamic_assistant_prompt(
            job=self.job,
            extra_responsibilities=self.extra_responsibilities,
            candidate=self.candidate,
            pre_plan=self.pre_plan,
            topics=self.topics,
            directives=directives,
        )

        recent_hist = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in self.history[-6:]
        )
        user_payload = (
            (f"RECENT CHAT:\n{recent_hist}\n\n" if recent_hist else "")
            + f"RECRUITER MESSAGE: {clean}"
        )

        parsed = _groq_json_call(sys_prompt, user_payload, max_tokens=1600)
        action = str(parsed.get("action") or ("UPDATED" if self.topics else "GENERATED")).upper()
        assistant_msg = str(parsed.get("assistant_message") or "").strip()

        raw_qs = parsed.get("questions") or []
        parsed_topics: list[InterviewTopic] = []
        allowed_set = set(allowed)
        for i, item in enumerate(raw_qs, 1):
            if not str(item.get("question") or "").strip():
                continue
            topic = InterviewTopic.from_dict(item, i)
            if topic.category not in allowed_set and len(allowed) == 1:
                topic.category = allowed[0]
            if topic.category in allowed_set or self.topics:
                parsed_topics.append(topic)

        if parsed_topics:
            self.topics = parsed_topics

        self.history.append({"role": "recruiter", "content": clean})
        self.history.append({"role": "ai_assistant", "content": assistant_msg})

        return AssistantTurnResult(
            action=action if action in {"GENERATED", "UPDATED"} else "GENERATED",
            assistant_message=assistant_msg or "Updated your question list. Want any changes, or say 'approve' to lock these in?",
            topics=list(self.topics),
            plan=self.current_plan(),
        )

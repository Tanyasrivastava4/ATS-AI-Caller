"""
Dynamic-Prompting Multi-Turn AI Assistant (`question_assistant.py`).

Lets a recruiter or hiring manager collaborate conversationally with the AI BEFORE
starting a call or saving a screening template:
  - Asks proactive guiding questions when requirements are open-ended
  - Dynamically builds the system prompt from ONLY what is needed:
      * Strict category lock (e.g. "technical only", "behavioral + conditional", or "mix of all")
      * JD-only vs JD + Resume gap/project comparison (from Qdrant OR uploaded resume file)
      * Complexity adjustments ("harder", "simpler", "for fresher", "senior trade-offs")
      * User-typed manual questions mixed cleanly with AI-generated questions
  - Outputs a conversational reply + validated PlannedInterview ready for Mode #2 calls.
"""

from dataclasses import dataclass
import json
import re
from typing import Any

from app.voice_bot.context_loader import CandidateProfile, JobRequirement
from app.voice_bot.pre_call_planner import PreCallPlan, build_pre_call_plan
from app.voice_bot.question_planner import (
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

ASSISTANT_SYSTEM_HEADER = """You are an intelligent, conversational AI Interview Assistant helping a recruiter prepare screening questions for Priya (AI Recruiter).

JOB DESCRIPTION:
{job_facts}
{responsibilities_block}

{resume_section}
{draft_section}
{dynamic_rules_section}

RESPONSE RULES:
1. Respond naturally and helpfully to the recruiter in `assistant_message` (concise, friendly, max 2-3 sentences).
   - After generating or updating questions, proactively ask ONE helpful follow-up question offering relevant next options: specifically mention whether they want to add missing categories (like behavioral or conditional/situational if they only picked technical), adjust complexity, or add/type their own question!
   - If the recruiter has NOT given enough direction yet (just said "hi" or "help") or asks a question about what options are available, set `action="ASK_USER"`, keep `questions` as-is (do not invent unrequested questions), and politely ask what mix/complexity they want!
2. Schema for each item in `questions`:
   - `id`: short snake_case slug (keep existing IDs when editing existing questions)
   - `category`: strictly one of {allowed_categories_json}
   - `question`: short, natural spoken sentence (15-25 words max, TTS-friendly, no markdown)
   - `answer_criteria`: concrete elements expected in a good answer
   - `follow_up_hint`: 1-line hint for follow-up probing (or empty for simple logistics)
   - `trigger_if`: optional conditional rule string, or null
   - `max_follow_ups`: integer 0-2 (0 for simple logistics, 1-2 for technical/behavioral/conditional)
3. Stay 100% inside THIS JD's actual domain/industry (and THIS candidate's resume if provided).

Return ONLY valid JSON:
{"action":"ASK_USER|GENERATED|UPDATED","assistant_message":"...","questions":[{"id":"...","category":"technical","question":"...","answer_criteria":"...","follow_up_hint":"...","trigger_if":null,"max_follow_ups":1}]}"""


@dataclass
class AssistantTurnResult:
    """Result of one conversational turn with QuestionAssistant."""

    action: str  # ASK_USER | GENERATED | UPDATED | APPROVED
    assistant_message: str
    topics: list[InterviewTopic]
    plan: PlannedInterview | None = None


def _parse_assistant_directives(
    user_message: str,
    existing_topics: list[InterviewTopic],
) -> dict[str, Any]:
    """Infer dynamic prompt constraints (categories, counts, mode) from recruiter's natural input."""
    low = user_message.lower().strip()
    mentioned: list[str] = []
    if re.search(r"\b(tech|technical|domain|skill|skills|coding)\b", low):
        mentioned.append("technical")
    if re.search(r"\b(behav|behavioral|behavioural)\b", low):
        mentioned.append("behavioral")
    if re.search(r"\b(cond|conditional|situational|scenario|what-if|what if)\b", low):
        mentioned.append("conditional")
    if re.search(r"\b(logistics|notice|ctc|salary|location|relocat)\b", low):
        mentioned.append("logistics")

    wants_mix = bool(re.search(r"\b(mix|mixed|everything|all types|all categories|combine)\b", low))
    wants_add = bool(re.search(r"\b(add|also|include|plus|along with|type my own|my own)\b", low))

    if wants_mix:
        allowed = ["technical", "behavioral", "conditional"]
        strict_note = "Include a balanced mix of technical, behavioral, and conditional/situational questions."
    elif mentioned:
        if existing_topics and wants_add:
            existing_cats = [t.category for t in existing_topics]
            allowed = list(dict.fromkeys(existing_cats + mentioned))
            strict_note = (
                f"Recruiter asked to keep/add categories. Allowed categories: {allowed}. "
                f"Specifically include new questions for: {mentioned}."
            )
        else:
            allowed = mentioned
            strict_note = (
                f"STRICT CATEGORY LOCK: Recruiter explicitly requested ONLY {allowed}. "
                f"Generate ONLY categories in {allowed}; DO NOT include any other category!"
            )
    else:
        if existing_topics:
            allowed = list(dict.fromkeys(t.category for t in existing_topics))
            strict_note = "Apply the recruiter's refinement feedback cleanly while keeping untouched questions intact."
        else:
            allowed = ["technical", "behavioral", "conditional"]
            strict_note = (
                "Recruiter did not restrict to one category — if generating questions, cover a smart mix of "
                "technical, behavioral, and conditional/situational questions (or ask clarifying options if their request is only a greeting)."
            )

    count_match = re.search(r"\b(\d{1,2})\s*(?:total\s*)?(?:questions?|qs?|technical|behavioral|behavioural|conditional|situational)\b", low)
    explicit_count = int(count_match.group(1)) if count_match else None
    if explicit_count is not None:
        explicit_count = max(1, min(12, explicit_count))

    return {
        "allowed_categories": allowed,
        "explicit_mentioned": mentioned,
        "strict_note": strict_note,
        "explicit_count": explicit_count,
        "wants_mix": wants_mix,
    }


def _build_dynamic_assistant_prompt(
    job: JobRequirement,
    extra_responsibilities: str,
    candidate: CandidateProfile | None,
    pre_plan: PreCallPlan | None,
    topics: list[InterviewTopic],
    user_message: str,
) -> tuple[str, list[str]]:
    """Assemble a tailored system prompt containing ONLY relevant JD, Resume, Draft, and Category blocks."""
    directives = _parse_assistant_directives(user_message, topics)
    allowed = directives["allowed_categories"]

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

    cat_guide = "\n  ".join(CATEGORY_DESCRIPTIONS[c] for c in allowed if c in CATEGORY_DESCRIPTIONS)
    count_rule = (
        f"- Requested count hint: target ~{directives['explicit_count']} questions as asked."
        if directives["explicit_count"]
        else "- Default count if generating fresh: 5-6 questions unless recruiter specified otherwise."
    )
    dynamic_rules_section = (
        "DYNAMIC GENERATION / EDIT CONSTRAINTS FOR THIS TURN:\n"
        f"- {directives['strict_note']}\n"
        f"{count_rule}\n"
        f"- Allowed Categories Guide:\n  {cat_guide}\n"
        "- If recruiter types custom/manual question(s) (e.g. 'add: ...' or 'include my question ...'), add them cleanly using their wording with appropriate category and criteria while keeping existing approved questions."
    )

    prompt = (
        ASSISTANT_SYSTEM_HEADER
        .replace("{job_facts}", job.to_facts_text())
        .replace("{responsibilities_block}", resp_block)
        .replace("{resume_section}", resume_section)
        .replace("{draft_section}", draft_section)
        .replace("{dynamic_rules_section}", dynamic_rules_section)
        .replace("{allowed_categories_json}", json.dumps(allowed))
    )
    return prompt, allowed


class QuestionAssistant:
    """Interactive multi-turn AI Assistant using dynamic prompting over JD + optional Resume."""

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
        """Return initial proactive greeting asking recruiter how they want questions built."""
        if self.candidate:
            gaps = ", ".join(self.pre_plan.missing_must_have[:5]) if self.pre_plan and self.pre_plan.missing_must_have else "None"
            cand_note = (
                f"\nCandidate resume loaded: **{self.candidate.name}** "
                f"(Matched skills: {', '.join(self.pre_plan.matched_must_have) or 'None'} | Gaps: {gaps})."
            )
        else:
            cand_note = "\n(No candidate resume loaded — questions will be tailored strictly to the JD.)"

        return (
            f"I loaded the JD for **{self.job.role}** ({len(self.job.must_have_skills)} must-have skills).{cand_note}\n"
            "How would you like to build the interview questions?\n"
            "  1. Technical / domain questions only\n"
            "  2. Behavioral or Conditional / Situational questions only\n"
            "  3. Mix of Technical + Behavioral + Conditional/Situational\n"
            "  4. Tailor specifically around the JD vs Resume gaps, OR type your own questions directly (e.g. 'add: ...')"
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
        """Process one conversational turn from the recruiter with dynamically assembled prompting."""
        clean = user_message.strip()
        if not clean:
            return AssistantTurnResult(
                action="ASK_USER",
                assistant_message=self.opening_prompt(),
                topics=list(self.topics),
                plan=self.current_plan(),
            )

        low = clean.lower()
        if self.topics and low in {"yes", "y", "ok", "approve", "start", "save", "done"}:
            self.approved = True
            return AssistantTurnResult(
                action="APPROVED",
                assistant_message=f"Approved {len(self.topics)} questions.",
                topics=list(self.topics),
                plan=self.current_plan(),
            )

        if not self.topics and low in {"hi", "hello", "hey", "help", "?"}:
            return AssistantTurnResult(
                action="ASK_USER",
                assistant_message=self.opening_prompt(),
                topics=[],
                plan=None,
            )

        sys_prompt, allowed = _build_dynamic_assistant_prompt(
            job=self.job,
            extra_responsibilities=self.extra_responsibilities,
            candidate=self.candidate,
            pre_plan=self.pre_plan,
            topics=self.topics,
            user_message=clean,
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

        if action != "ASK_USER" and parsed_topics:
            self.topics = parsed_topics

        self.history.append({"role": "recruiter", "content": clean})
        self.history.append({"role": "ai_assistant", "content": assistant_msg})

        return AssistantTurnResult(
            action=action if action in {"ASK_USER", "GENERATED", "UPDATED"} else "GENERATED",
            assistant_message=assistant_msg or "Updated your question list. Want any changes, or say 'approve' to lock these in?",
            topics=list(self.topics),
            plan=self.current_plan(),
        )

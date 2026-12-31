"""
Pre-call Intelligent Interview Planner (Mode #2).

Supports TWO seamless ways to create a mixed interview plan before dialing:
  - Path 2A (Provided Mixed Questions): Recruiter/CRM supplies mixed questions tagged
    by category (technical | behavioral | conditional), optional `trigger_if`, and follow-up depth.
  - Path 2B (Auto-Generated from JD + Qdrant Resume): Zero manual questions required —
    extracts required skills/role details from a JD (JSON / PDF / text / default) and compares
    them with live Qdrant candidate skills/projects/experience to build a balanced mix of
    technical, behavioral, and conditional questions with tailored follow-up hints.
"""

from dataclasses import dataclass, field
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from app.config import settings
from app.db.init_db import get_conn
from app.voice_bot.context_loader import (
    DEFAULT_GENAI_JD,
    CandidateProfile,
    JobRequirement,
    parse_indian_phones,
)
from app.voice_bot.pre_call_planner import PreCallPlan, build_pre_call_plan
from app.voice_bot.voice_pipeline import GROQ_CHAT_URL

VALID_CATEGORIES = {"technical", "behavioral", "conditional", "logistics"}

JD_EXTRACT_PROMPT = """You are a precise HR Job Description parser.
Extract structured requirements from the provided Job Description text into JSON.

RULES:
- Do NOT invent skills, budgets, or locations that are absent.
- `must_have_skills`: core required technical/domain skills (list of concise names, max 12).
- `nice_to_have_skills`: secondary/preferred skills (list of concise names, max 8).
- `min_exp_years`: numeric minimum years of experience (default 2.0 if not stated).
- `budget_lpa_min`, `budget_lpa_max`: integers in LPA if stated in INR lakhs, else 0.
- `max_notice_days`: integer days if stated, else 60.
- `key_responsibilities`: concise 1-sentence summary of core role duties.

Return ONLY valid JSON:
{"role":"...","company":"Intileo Technologies","work_mode":"...","location":"...","budget_lpa_min":0,"budget_lpa_max":0,"max_notice_days":60,"min_exp_years":2.0,"must_have_skills":[],"nice_to_have_skills":[],"key_responsibilities":"..."}"""

RESUME_EXTRACT_PROMPT = """You are a precise HR Resume parser.
Extract candidate details from the uploaded resume text into JSON.

RULES:
- Do NOT invent skills, companies, or projects that are absent.
- `total_experience_years`: numeric float if clear (or null if unknown / fresher).
- `skills`: list of key skills/tools from the resume (max 25).
- `projects`: list of concise 1-sentence summaries of projects/key achievements from the resume (max 6).

Return ONLY valid JSON:
{"name":"Candidate","email":null,"phone":null,"total_experience_years":null,"current_role":"","current_company":"","skills":[],"projects":[]}"""

AUTO_PLAN_PROMPT = """You are a senior domain & HR interviewer designing an intelligent phone screening plan for Priya (AI Recruiter at {company}).

JOB REQUIREMENT:
{job_facts}
{responsibilities_block}

CANDIDATE PROFILE & JD GAP COMPARISON (from Qdrant Resume):
{candidate_block}

GOAL:
Design a crisp, natural, high-signal {target_count}-question screening plan strictly matched to THIS JD's domain/industry that mixes:
1. "technical" questions (2-3 questions — meaning core functional & domain skills for THIS role, e.g. coding/cloud for Software, ROAS/SEO/campaigns for Marketing, credit/KYC/compliance for Banking, clinical/SOPs for Healthcare, enterprise sales/pipeline for BD; NEVER inject software terms into non-IT JDs):
   - If candidate resume is provided: probe hands-on depth on candidate's CLAIMED projects/work overlapping JD must-haves, and verify MISSING JD must-have skills cleanly.
   - If no resume is provided: focus on the core functional competencies and real-world workflows required by THIS JD.
2. "behavioral" questions (1-2 questions):
   - Ownership, handling unexpected failures/escalations, stakeholder alignment, or deadline trade-offs tailored to this role.
3. "conditional" questions (1-2 questions):
   - Include at least ONE situational/what-if scenario question realistic to THIS role, AND/OR a conditional follow-on topic with `trigger_if` (e.g. "Ask only if candidate confirms direct ownership of X in earlier turns").

RULES FOR EACH QUESTION:
- `id`: short snake_case slug like "q1_domain_core", "q2_beh_ownership", "q3_cond_scenario"
- `category`: strictly one of "technical", "behavioral", "conditional"
- `question`: short, natural spoken sentence (15-25 words max, TTS-friendly, no markdown)
- `answer_criteria`: what a genuine, concrete answer must include
- `follow_up_hint`: what deeper detail, metric, ownership check, or trade-off Priya should ask if the candidate gives a valid answer (1-line hint)
- `trigger_if`: optional string condition for conditional branching, or null if always asked
- `max_follow_ups`: integer 1 or 2 (2 for core domain/behavioral, 1 for conditional)
- Interleave categories naturally so the conversation flows smoothly.

Return ONLY valid JSON:
{"questions":[{"id":"...","category":"technical|behavioral|conditional","question":"...","answer_criteria":"...","follow_up_hint":"...","trigger_if":null,"max_follow_ups":1}]}"""

REFINE_PLAN_PROMPT = """You are refining an AI screening question plan based strictly on the recruiter's feedback.

JOB REQUIREMENT:
{job_facts}
{responsibilities_block}

CANDIDATE CONTEXT:
{candidate_block}

CURRENT DRAFT QUESTIONS (JSON):
{current_questions_json}

RECRUITER FEEDBACK:
{recruiter_feedback}

RULES:
1. Interpret and apply the recruiter's feedback accurately:
   - Increase complexity ("harder", "more senior", "deeper", "increase complexity"): rewrite the targeted questions (or all non-logistics questions if unspecified) to probe strategic trade-offs, edge cases, risk/failure handling, and measurable impact/KPIs; raise `answer_criteria` and `follow_up_hint` rigor accordingly.
   - Decrease complexity ("simpler", "easier", "entry-level", "fresher", "decrease complexity"): simplify the targeted questions (or all non-logistics questions) into clear, foundational, practical day-to-day execution checks.
   - Targeted edits ("change Q2", "replace behavioral question", "focus more on X", "add a question on Y", "remove Q3"): modify, add, or remove ONLY what the recruiter requested while keeping other questions intact!
   - Full regeneration ("regenerate", "change all", "didn't like these", "new set"): generate a completely fresh, non-repetitive question set grounded in THIS JD.
2. Strict Grounding & Schema:
   - Stay 100% inside THIS JD's real domain/industry (never inject unrelated IT jargon into non-IT roles).
   - Keep each `question` concise (15-25 words, natural spoken English ready for TTS, no markdown).
   - Preserve valid fields on every item: `id`, `category` ("technical" | "behavioral" | "conditional" | "logistics"), `question`, `answer_criteria`, `follow_up_hint`, `trigger_if` (null or string), `max_follow_ups` (0-3).

Return ONLY valid JSON:
{"change_summary":"1-sentence summary of edits made","questions":[{"id":"...","category":"technical|behavioral|conditional|logistics","question":"...","answer_criteria":"...","follow_up_hint":"...","trigger_if":null,"max_follow_ups":1}]}"""

NORMALIZE_PROVIDED_PROMPT = """You are organizing recruiter-supplied screening questions for Priya (AI HR Recruiter).
Tag any missing metadata cleanly without changing the meaning of the recruiter's questions.

JOB CONTEXT:
{job_facts}

INPUT QUESTIONS (JSON):
{raw_questions_json}

RULES:
- Preserve every question the recruiter gave (only assign `category`, `answer_criteria`, `follow_up_hint`, `trigger_if`, and `max_follow_ups` if missing).
- `category`: one of "technical", "behavioral", "conditional", "logistics".
- `max_follow_ups`: 1 or 2 for technical/behavioral/conditional, 0 for simple yes/no logistics unless follow-up is useful.
- Do NOT invent new unrelated questions.

Return ONLY valid JSON:
{"questions":[{"id":"...","category":"technical|behavioral|conditional|logistics","question":"...","answer_criteria":"...","follow_up_hint":"...","trigger_if":null,"max_follow_ups":1}]}"""


@dataclass
class InterviewTopic:
    """One question node in Mode #2 supporting category tagging, conditional branching, and follow-up caps."""

    id: str
    question: str
    category: str = "technical"  # technical | behavioral | conditional | logistics
    answer_criteria: str = "A clear, concrete, experience-backed answer."
    follow_up_hint: str = "Probe for concrete implementation details, trade-offs, or real examples."
    trigger_if: str | None = None
    max_follow_ups: int = 1
    max_retries: int = 1
    required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "question": self.question,
            "answer_criteria": self.answer_criteria,
            "follow_up_hint": self.follow_up_hint,
            "trigger_if": self.trigger_if,
            "max_follow_ups": self.max_follow_ups,
            "max_retries": self.max_retries,
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], idx: int = 1) -> "InterviewTopic":
        raw_cat = str(data.get("category") or "technical").strip().lower()
        category = raw_cat if raw_cat in VALID_CATEGORIES else "technical"
        default_fu = 0 if category == "logistics" else 1
        trig = data.get("trigger_if")
        trig_clean = str(trig).strip() if trig not in (None, "", "null") else None
        return cls(
            id=str(data.get("id") or f"q{idx}_{category[:4]}"),
            question=str(data["question"]).strip(),
            category=category,
            answer_criteria=str(
                data.get("answer_criteria") or "A clear, concrete, experience-backed answer."
            ).strip(),
            follow_up_hint=str(
                data.get("follow_up_hint") or "Probe for concrete implementation details or real examples."
            ).strip(),
            trigger_if=trig_clean,
            max_follow_ups=max(0, min(3, int(data.get("max_follow_ups", default_fu)))),
            max_retries=max(0, int(data.get("max_retries", 1))),
            required=bool(data.get("required", True)),
        )


@dataclass
class PlannedInterview:
    """Complete Mode #2 pre-call blueprint ready for IntelligentQAOrchestrator."""

    source_mode: str  # provided_mixed | auto_jd_resume
    job: JobRequirement
    topics: list[InterviewTopic]
    candidate: CandidateProfile | None = None
    pre_call_plan: PreCallPlan | None = None
    extra_responsibilities: str = ""
    extra_stt_terms: list[str] = field(default_factory=list)
    refinement_note: str = ""

    def to_plan_json(self) -> dict[str, Any]:
        return {
            "mode": "mode2_intelligent_v1",
            "source_mode": self.source_mode,
            "job": {
                "job_id": self.job.job_id,
                "role": self.job.role,
                "company": self.job.company,
                "must_have_skills": self.job.must_have_skills,
                "nice_to_have_skills": self.job.nice_to_have_skills,
            },
            "matched_must_have": self.pre_call_plan.matched_must_have if self.pre_call_plan else [],
            "missing_must_have": self.pre_call_plan.missing_must_have if self.pre_call_plan else [],
            "resume_flags": self.pre_call_plan.resume_flags if self.pre_call_plan else [],
            "topics": [t.to_dict() for t in self.topics],
        }


def _groq_json_call(system_prompt: str, user_prompt: str, max_tokens: int = 900) -> dict[str, Any]:
    """Run one structured JSON Groq chat completion using project settings."""
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is required for Mode #2 planning.")
    model = settings.groq_llm_model
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.15,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if "qwen3" in model:
        payload["reasoning_effort"] = "none"
    elif "gpt-oss" in model:
        payload["reasoning_effort"] = "low"

    with httpx.Client(
        headers={
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        },
        timeout=35.0,
    ) as client:
        resp: httpx.Response | None = None
        for attempt in range(6):
            resp = client.post(GROQ_CHAT_URL, json=payload)
            if resp.status_code not in {429, 503}:
                break
            wait_s = min(
                max(float(resp.headers.get("retry-after", "5.0")), 4.0 * (attempt + 1)) + 0.5,
                25.0,
            )
            time.sleep(wait_s)
        assert resp is not None
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"].get("content") or "{}"

    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    return json.loads(cleaned)


def _parse_int_field(val: Any, default: int) -> int:
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str):
        m = re.search(r"\d+", val)
        if m:
            return int(m.group(0))
    return default


def _parse_float_field(val: Any, default: float) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        m = re.search(r"\d+(?:\.\d+)?", val)
        if m:
            return float(m.group(0))
    return default


def _split_skills(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        return [s.strip() for s in re.split(r"[,;/|\n]+", raw) if s.strip()]
    return []


def job_requirement_from_dict(
    data: dict[str, Any],
    job_id: str = "job_custom",
    company: str = "Intileo Technologies",
) -> tuple[JobRequirement, str]:
    """
    Build a JobRequirement from either internal schema OR CRM jd-matcher JSON schema
    (keys like 'Job Title', 'Location', 'Work mode', 'MIn.Experience', 'Budget', 'Skills').
    """
    if "role" in data and "must_have_skills" in data:
        skills = _split_skills(data.get("must_have_skills"))
        nice = _split_skills(data.get("nice_to_have_skills"))
        req = JobRequirement(
            job_id=str(data.get("job_id") or job_id),
            role=str(data.get("role") or "Specialist"),
            company=str(data.get("company") or company),
            work_mode=str(data.get("work_mode") or "Hybrid"),
            location=str(data.get("location") or "Noida"),
            budget_lpa_min=_parse_int_field(data.get("budget_lpa_min"), 0),
            budget_lpa_max=_parse_int_field(data.get("budget_lpa_max"), 0),
            max_notice_days=_parse_int_field(data.get("max_notice_days"), 60),
            min_exp_years=_parse_float_field(data.get("min_exp_years"), 2.0),
            must_have_skills=skills,
            nice_to_have_skills=nice,
        )
        return req, str(data.get("key_responsibilities") or "")

    # Map jd-matcher /api/extract-jd-structured JSON keys cleanly
    skills = _split_skills(data.get("Skills") or data.get("skills"))
    budget_nums = [int(n) for n in re.findall(r"\d+", str(data.get("Budget") or ""))]
    b_min = budget_nums[0] if budget_nums else 0
    b_max = budget_nums[1] if len(budget_nums) > 1 else b_min

    req = JobRequirement(
        job_id=job_id,
        role=str(data.get("Job Title") or data.get("job_title") or "Specialist"),
        company=company,
        work_mode=str(data.get("Work mode") or data.get("work_mode") or "Not specified in JD"),
        location=str(data.get("Location") or data.get("location") or "Not specified in JD"),
        budget_lpa_min=b_min,
        budget_lpa_max=b_max,
        max_notice_days=60,
        min_exp_years=_parse_float_field(
            data.get("MIn.Experience") or data.get("Min.Experience") or data.get("min_exp"),
            2.0,
        ),
        must_have_skills=skills[:10],
        nice_to_have_skills=skills[10:18],
    )
    resp_text = str(data.get("Key Responsibilities") or data.get("Job Description") or "").strip()
    return req, resp_text


def _extract_pdf_text(pdf_path: Path) -> str:
    """Extract plain text from a JD PDF via pdftotext CLI or pypdf if available."""
    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        proc = subprocess.run(
            [pdftotext_bin, "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(pdf_path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        if text:
            return text
    except Exception:
        pass
    raise RuntimeError(
        f"Could not extract text from PDF {pdf_path}. Install poppler-utils (`pdftotext`) or `pypdf`, or start jd-matcher API."
    )


def load_jd_requirement(
    jd_file: str | Path | None = None,
    jd_text: str | None = None,
    jd_matcher_url: str = "http://127.0.0.1:8001/api/extract-jd-structured",
    company: str = "Intileo Technologies",
) -> tuple[JobRequirement, str]:
    """
    Resolve JD automatically from structured JSON, PDF (via jd-matcher API or text+LLM),
    plain text, or DEFAULT_GENAI_JD fallback.
    """
    if jd_file is not None:
        p = Path(jd_file)
        if not p.exists():
            raise FileNotFoundError(f"JD file not found: {p}")
        suffix = p.suffix.lower()
        if suffix == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            return job_requirement_from_dict(raw, job_id=p.stem, company=company)
        if suffix == ".pdf":
            # Optional zero-duplicate integration if local jd-matcher API is running
            try:
                with open(p, "rb") as fh:
                    resp = httpx.post(
                        jd_matcher_url,
                        files={"jd_file": (p.name, fh, "application/pdf")},
                        timeout=15.0,
                    )
                if resp.status_code == 200:
                    return job_requirement_from_dict(resp.json(), job_id=p.stem, company=company)
            except Exception:
                pass
            jd_text = _extract_pdf_text(p)
        else:
            jd_text = p.read_text(encoding="utf-8")

    if jd_text and jd_text.strip():
        parsed = _groq_json_call(JD_EXTRACT_PROMPT, jd_text.strip()[:8000], max_tokens=500)
        return job_requirement_from_dict(parsed, company=company)

    return DEFAULT_GENAI_JD, ""


def load_candidate_from_file(
    resume_file: str | Path | None = None,
    resume_text: str | None = None,
) -> CandidateProfile:
    """Parse an uploaded resume (.pdf, .txt, .md, or .json) into CandidateProfile."""
    data: dict[str, Any]
    tag = "uploaded"
    if resume_file is not None:
        p = Path(resume_file)
        if not p.exists():
            raise FileNotFoundError(f"Resume file not found: {p}")
        tag = p.stem
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
        elif p.suffix.lower() == ".pdf":
            raw_text = _extract_pdf_text(p)
            data = _groq_json_call(RESUME_EXTRACT_PROMPT, raw_text[:8000], max_tokens=600)
        else:
            raw_text = p.read_text(encoding="utf-8")
            data = _groq_json_call(RESUME_EXTRACT_PROMPT, raw_text[:8000], max_tokens=600)
    elif resume_text and resume_text.strip():
        data = _groq_json_call(RESUME_EXTRACT_PROMPT, resume_text.strip()[:8000], max_tokens=600)
    else:
        raise ValueError("Provide resume_file or resume_text")

    raw_name = str(data.get("name") or "Candidate").strip() or "Candidate"
    exp_raw = data.get("total_experience_years")
    exp_years = float(exp_raw) if isinstance(exp_raw, (int, float)) else None
    return CandidateProfile(
        point_id=f"file_{tag}",
        candidate_id=f"cand_file_{tag}",
        resume_id=None,
        creator_id="creator_1",
        client_id="client_1",
        name=raw_name,
        first_name=raw_name.split()[0],
        email=str(data.get("email")).strip() if data.get("email") else None,
        phones=parse_indian_phones(data.get("phone") or data.get("mobile_number")),
        total_experience_years=exp_years,
        current_role=str(data.get("current_role") or "").strip(),
        current_company=str(data.get("current_company") or "").strip(),
        skills=_split_skills(data.get("skills")),
        projects=list(data.get("projects") or []),
    )


def _interleave_topics(topics: list[InterviewTopic]) -> list[InterviewTopic]:
    """Mix-match unconditional questions across categories while keeping `trigger_if` branches after root topics."""
    gated = [t for t in topics if t.trigger_if]
    buckets: dict[str, list[InterviewTopic]] = {
        "technical": [],
        "behavioral": [],
        "conditional": [],
        "logistics": [],
    }
    for t in topics:
        if not t.trigger_if:
            buckets.setdefault(t.category, []).append(t)

    order = ["technical", "behavioral", "technical", "conditional", "behavioral", "logistics"]
    mixed: list[InterviewTopic] = []
    while any(buckets.values()):
        added = False
        for cat in order:
            if buckets.get(cat):
                mixed.append(buckets[cat].pop(0))
                added = True
        if not added:
            for cat in list(buckets.keys()):
                if buckets[cat]:
                    mixed.append(buckets[cat].pop(0))
    return mixed + gated


def _build_stt_terms(job: JobRequirement, candidate: CandidateProfile | None) -> list[str]:
    seen: set[str] = set()
    terms: list[str] = []
    sources = list(job.must_have_skills) + list(job.nice_to_have_skills)
    if candidate:
        sources.extend(candidate.skills[:10])
    for item in sources:
        clean = item.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            terms.append(clean)
    return terms[:16]


def build_mixed_interview_plan(
    job: JobRequirement,
    candidate: CandidateProfile | None = None,
    provided_questions: list[dict[str, Any] | str | InterviewTopic] | None = None,
    extra_responsibilities: str = "",
    mix_strategy: str = "interleaved",  # interleaved | given
    target_count: int = 6,
) -> PlannedInterview:
    """
    Create a unified Mode #2 PlannedInterview from EITHER:
      - Path 2A (`provided_questions` supplied): normalizes/tags + optionally mix-matches categories
      - Path 2B (no questions supplied): auto-generates technical, behavioral, and conditional
        questions by comparing JD requirements against Qdrant candidate resume details.
    """
    pre_plan = build_pre_call_plan(candidate, job) if candidate else None

    if provided_questions:
        raw_items: list[dict[str, Any]] = []
        needs_llm_tagging = False
        for idx, item in enumerate(provided_questions, 1):
            if isinstance(item, InterviewTopic):
                raw_items.append(item.to_dict())
            elif isinstance(item, str):
                raw_items.append({"id": f"q{idx}", "question": item.strip()})
                needs_llm_tagging = True
            else:
                d = dict(item)
                max_fu = int(d.get("max_follow_ups", 1))
                if not d.get("category") or (max_fu > 0 and not d.get("follow_up_hint")):
                    needs_llm_tagging = True
                raw_items.append(d)

        if needs_llm_tagging:
            norm = _groq_json_call(
                NORMALIZE_PROVIDED_PROMPT
                .replace("{job_facts}", job.to_facts_text())
                .replace("{raw_questions_json}", json.dumps(raw_items, ensure_ascii=False)),
                "Tag categories, follow_up_hint, and trigger_if where clearly implied.",
                max_tokens=1100,
            )
            topics = [InterviewTopic.from_dict(it, i) for i, it in enumerate(norm.get("questions") or [], 1)]
            if len(topics) != len(raw_items):
                topics = [InterviewTopic.from_dict(it, i) for i, it in enumerate(raw_items, 1)]
        else:
            topics = [InterviewTopic.from_dict(it, i) for i, it in enumerate(raw_items, 1)]

        if mix_strategy == "interleaved":
            topics = _interleave_topics(topics)
        source_mode = "provided_mixed"
    else:
        cand_block = _format_candidate_block(candidate, pre_plan)

        resp_block = f"- Key Responsibilities: {extra_responsibilities[:500]}" if extra_responsibilities else ""
        sys_prompt = (
            AUTO_PLAN_PROMPT
            .replace("{company}", job.company)
            .replace("{target_count}", str(target_count))
            .replace("{job_facts}", job.to_facts_text())
            .replace("{responsibilities_block}", resp_block)
            .replace("{candidate_block}", cand_block)
        )
        generated = _groq_json_call(
            sys_prompt,
            "Generate the balanced technical + behavioral + conditional interview plan now.",
            max_tokens=1300,
        )
        topics = [
            InterviewTopic.from_dict(it, i)
            for i, it in enumerate(generated.get("questions") or [], 1)
            if str(it.get("question") or "").strip()
        ]
        if not topics:
            raise RuntimeError("Auto planner failed to generate interview topics from JD + resume.")
        if mix_strategy == "interleaved":
            topics = _interleave_topics(topics)
        source_mode = "auto_jd_resume"

    return PlannedInterview(
        source_mode=source_mode,
        job=job,
        topics=topics,
        candidate=candidate,
        pre_call_plan=pre_plan,
        extra_responsibilities=extra_responsibilities,
        extra_stt_terms=_build_stt_terms(job, candidate),
    )


def _format_candidate_block(
    candidate: CandidateProfile | None,
    pre_plan: PreCallPlan | None,
) -> str:
    if pre_plan and candidate:
        projects_str = "; ".join(str(p)[:120] for p in candidate.projects[:4]) or "None listed"
        return (
            pre_plan.to_candidate_context_text()
            + f"\n- Full Candidate Skills: {', '.join(candidate.skills[:20]) or 'None listed'}"
            + f"\n- Resume Projects Sample: {projects_str}"
        )
    return "- No prior resume loaded from Qdrant (focus purely on JD must-haves, scenario depth, and behavioral fit)."


def refine_interview_plan(
    plan: PlannedInterview,
    recruiter_feedback: str,
    mix_strategy: str = "given",
) -> PlannedInterview:
    """
    Refine an existing PlannedInterview using natural-language recruiter feedback:
    increase/decrease complexity, swap/add/remove specific questions, or regenerate all.
    """
    feedback = recruiter_feedback.strip()
    if not feedback:
        return plan

    cand_block = _format_candidate_block(plan.candidate, plan.pre_call_plan)
    resp_block = f"- Key Responsibilities: {plan.extra_responsibilities[:500]}" if plan.extra_responsibilities else ""
    current_json = json.dumps([t.to_dict() for t in plan.topics], ensure_ascii=False, indent=2)

    sys_prompt = (
        REFINE_PLAN_PROMPT
        .replace("{job_facts}", plan.job.to_facts_text())
        .replace("{responsibilities_block}", resp_block)
        .replace("{candidate_block}", cand_block)
        .replace("{current_questions_json}", current_json)
        .replace("{recruiter_feedback}", feedback)
    )
    refined = _groq_json_call(
        sys_prompt,
        "Apply the recruiter's feedback carefully and return the updated JSON question plan.",
        max_tokens=1500,
    )
    topics = [
        InterviewTopic.from_dict(it, i)
        for i, it in enumerate(refined.get("questions") or [], 1)
        if str(it.get("question") or "").strip()
    ]
    if not topics:
        raise RuntimeError("Refinement returned no valid questions; keeping previous plan.")

    if mix_strategy == "interleaved":
        topics = _interleave_topics(topics)

    return PlannedInterview(
        source_mode=plan.source_mode,
        job=plan.job,
        topics=topics,
        candidate=plan.candidate,
        pre_call_plan=plan.pre_call_plan,
        extra_responsibilities=plan.extra_responsibilities,
        extra_stt_terms=plan.extra_stt_terms,
        refinement_note=str(refined.get("change_summary") or "Updated per recruiter feedback.").strip(),
    )


def save_intelligent_template(
    template_id: str,
    plan: PlannedInterview,
    greeting_script: str,
    created_by: str = "creator_1",
) -> None:
    """Persist Mode #2 plan in PostgreSQL screening_templates cleanly."""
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
                    round_type = EXCLUDED.round_type,
                    conversation_mode = EXCLUDED.conversation_mode,
                    title = EXCLUDED.title,
                    greeting_script = EXCLUDED.greeting_script,
                    questions_or_topics_json = EXCLUDED.questions_or_topics_json
                """,
                (
                    template_id,
                    plan.job.job_id,
                    "technical_r2",
                    f"{plan.job.role} Mode#2 Intelligent Screening",
                    f"hybrid_probing:{plan.source_mode}",
                    "auto",
                    greeting_script,
                    json.dumps([t.to_dict() for t in plan.topics], ensure_ascii=False),
                    created_by,
                ),
            )
        conn.commit()

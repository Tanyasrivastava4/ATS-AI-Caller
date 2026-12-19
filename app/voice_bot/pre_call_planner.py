"""Deterministic Pre-Call Planner: computes resume-vs-JD skill gaps and builds a personalized call plan."""

from dataclasses import dataclass, field
import re
from typing import Any

from app.voice_bot.context_loader import CandidateProfile, JobRequirement

NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _norm_token(text: str) -> str:
    return NON_ALNUM_RE.sub(" ", text.lower()).strip()


def match_skills(candidate_skills: list[str], target_skills: list[str]) -> tuple[list[str], list[str]]:
    """Return (matched, missing) target skills using whole-term + prefix/compound awareness."""
    cand_norm = [_norm_token(s) for s in candidate_skills]
    matched: list[str] = []
    missing: list[str] = []

    for req in target_skills:
        req_n = _norm_token(req)
        if any(
            req_n == cs or f" {req_n} " in f" {cs} " or cs.startswith(f"{req_n} ")
            for cs in cand_norm
        ):
            matched.append(req)
        else:
            missing.append(req)
    return matched, missing


@dataclass
class PreCallPlan:
    """Personalized greeting, gap-targeted screening slots, and DB snapshot for one call."""

    candidate: CandidateProfile
    job: JobRequirement
    matched_must_have: list[str]
    missing_must_have: list[str]
    matched_nice_to_have: list[str]
    resume_flags: list[str]
    greeting_en: str
    greeting_hi: str
    dynamic_slots: list[tuple[str, str]]
    core_jd_skills: set[str] = field(default_factory=set)

    @property
    def context_snapshot(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate.to_snapshot(),
            "job": {
                "job_id": self.job.job_id,
                "role": self.job.role,
                "company": self.job.company,
                "work_mode": self.job.work_mode,
                "location": self.job.location,
                "budget_lpa": [self.job.budget_lpa_min, self.job.budget_lpa_max],
                "max_notice_days": self.job.max_notice_days,
                "must_have_skills": self.job.must_have_skills,
            },
        }

    @property
    def conversation_plan(self) -> dict[str, Any]:
        return {
            "greeting_en": self.greeting_en,
            "greeting_hi": self.greeting_hi,
            "matched_must_have": self.matched_must_have,
            "missing_must_have": self.missing_must_have,
            "matched_nice_to_have": self.matched_nice_to_have,
            "resume_flags": self.resume_flags,
            "dynamic_slots": [{"slot": k, "question": q} for k, q in self.dynamic_slots],
        }

    def to_candidate_context_text(self) -> str:
        """Render concise resume summary + gap flags for Brain prompt injection."""
        exp = (
            f"{self.candidate.total_experience_years} yrs"
            if self.candidate.total_experience_years is not None
            else "unknown exp"
        )
        role_desc = self.candidate.current_role or "not specified"
        if self.candidate.current_company:
            role_desc += f" at {self.candidate.current_company}"
        return (
            f"- Name: {self.candidate.name} (first_name={self.candidate.first_name}, resume_id={self.candidate.resume_id})\n"
            f"- Experience & Current Role: {exp}, {role_desc}\n"
            f"- Matched Must-Have Skills: {', '.join(self.matched_must_have) or 'None'}\n"
            f"- Skill Gaps to Verify: {', '.join(self.missing_must_have) or 'None'}\n"
            f"- Resume Flags: {', '.join(self.resume_flags) or 'Clean match'}"
        )


def build_pre_call_plan(profile: CandidateProfile, job: JobRequirement) -> PreCallPlan:
    """Compare candidate resume against JD and build targeted Round 1 call plan."""
    matched_must, missing_must = match_skills(profile.skills, job.must_have_skills)
    matched_nice, _ = match_skills(profile.skills, job.nice_to_have_skills)

    flags: list[str] = []
    if (
        profile.total_experience_years is not None
        and profile.total_experience_years < job.min_exp_years
    ):
        flags.append(
            f"Experience {profile.total_experience_years}y is below JD minimum {job.min_exp_years}y"
        )
    if missing_must:
        flags.append(f"Missing JD must-haves on resume: {', '.join(missing_must)}")
    if not profile.phones:
        flags.append("No valid phone number on resume")
    elif len(profile.phones) > 1:
        flags.append(f"Backup phone available ({len(profile.phones)} numbers)")

    role_phrase = ""
    if profile.current_role and profile.current_company:
        role_phrase = f" I saw your experience as {profile.current_role} at {profile.current_company}."
    elif profile.current_role:
        role_phrase = f" I saw your background as {profile.current_role}."

    if missing_must and matched_must:
        skills_q = (
            f"[skills] Your resume highlights {', '.join(matched_must)}, "
            f"have you also worked hands-on with {', '.join(missing_must)} in production?"
        )
    elif missing_must:
        skills_q = (
            f"[skills] For this {job.role} role, could you share your hands-on experience "
            f"with {', '.join(missing_must)}?"
        )
    else:
        skills_q = (
            f"[skills] Your resume covers all our core skills ({', '.join(matched_must)}) — "
            "which of these have you used most recently in production?"
        )

    greeting_en = (
        f"Hi {profile.first_name}, this is Priya calling from {job.company} regarding the {job.role} position."
        f"{role_phrase} Do you have 3 minutes to chat, and could you tell me briefly about your recent work?"
    )
    greeting_hi = (
        f"नमस्ते {profile.first_name}, मैं प्रिया बोल रही हूँ {job.company} से {job.role} रोल के लिए।"
        " क्या आपके पास अभी तीन मिनट हैं बात करने के लिए?"
    )

    dynamic_slots: list[tuple[str, str]] = [
        ("skills", skills_q),
        ("ctc", "[ctc] What is your current CTC and expected CTC in LPA?"),
        (
            "notice_period_days",
            f"[notice_period] What is your official notice period in days (we target up to {job.max_notice_days} days), and is it negotiable?",
        ),
        (
            "work_mode_confirmed",
            f"[work_mode_confirmed] Are you comfortable with our {job.work_mode} setup in {job.location}?",
        ),
    ]

    return PreCallPlan(
        candidate=profile,
        job=job,
        matched_must_have=matched_must,
        missing_must_have=missing_must,
        matched_nice_to_have=matched_nice,
        resume_flags=flags,
        greeting_en=greeting_en,
        greeting_hi=greeting_hi,
        dynamic_slots=dynamic_slots,
        core_jd_skills={s.strip().lower() for s in job.must_have_skills},
    )

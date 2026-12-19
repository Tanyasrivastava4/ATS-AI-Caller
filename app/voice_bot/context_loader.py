"""Pre-call candidate profile & JD loader backed by live Qdrant resume payloads."""

from dataclasses import dataclass, field
import re
from typing import Any

import httpx

from app.config import settings

PHONE_SPLIT_RE = re.compile(r"[/,;|\n]+")
NON_DIGIT_RE = re.compile(r"\D+")
INVALID_LABEL_RE = re.compile(r"^(unknown|none|null|n/?a|-+)$", re.IGNORECASE)


def parse_indian_phones(raw_phone: Any) -> list[str]:
    """Normalize single or multi-number phone strings into ordered E.164 +91 strings."""
    if not raw_phone:
        return []
    parts = PHONE_SPLIT_RE.split(str(raw_phone))
    normalized: list[str] = []
    seen: set[str] = set()
    for part in parts:
        digits = NON_DIGIT_RE.sub("", part)
        if not digits:
            continue
        if len(digits) == 10:
            e164 = f"+91{digits}"
        elif len(digits) == 12 and digits.startswith("91"):
            e164 = f"+{digits}"
        elif len(digits) >= 11 and digits.startswith("0"):
            e164 = f"+91{digits[-10:]}"
        else:
            e164 = f"+{digits}"
        if e164 not in seen:
            seen.add(e164)
            normalized.append(e164)
    return normalized


def _clean_text(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if not text or INVALID_LABEL_RE.match(text):
        return ""
    return text


def _clean_work_label(value: Any, is_company: bool = False) -> str:
    text = _clean_text(value)
    if not text:
        return ""
    text = re.sub(r"^(company\s*name|designation|position)\s*[:|]\s*", "", text, flags=re.IGNORECASE).strip()
    if is_company:
        text = text.split("·", 1)[0].strip()
    if not text or INVALID_LABEL_RE.match(text):
        return ""
    return text


@dataclass
class CandidateProfile:
    """Normalized candidate snapshot loaded from Qdrant before dialing."""

    point_id: int | str
    candidate_id: str
    resume_id: str | None
    creator_id: str
    client_id: str
    name: str
    first_name: str
    email: str | None
    phones: list[str]
    total_experience_years: float | None
    current_role: str
    current_company: str
    skills: list[str] = field(default_factory=list)
    projects: list[Any] = field(default_factory=list)
    company_details: list[str] = field(default_factory=list)

    def to_snapshot(self) -> dict[str, Any]:
        """Serialize compact candidate snapshot for call_sessions.context_snapshot_json."""
        return {
            "point_id": self.point_id,
            "resume_id": self.resume_id,
            "creator_id": self.creator_id,
            "client_id": self.client_id,
            "name": self.name,
            "email": self.email,
            "phones": self.phones,
            "total_experience_years": self.total_experience_years,
            "current_role": self.current_role,
            "current_company": self.current_company,
            "skills_count": len(self.skills),
            "skills_sample": self.skills[:15],
        }


@dataclass
class JobRequirement:
    """Target JD specification used to find resume gaps and answer candidate FAQs."""

    job_id: str
    role: str
    company: str
    work_mode: str
    location: str
    budget_lpa_min: int
    budget_lpa_max: int
    max_notice_days: int
    min_exp_years: float
    must_have_skills: list[str]
    nice_to_have_skills: list[str] = field(default_factory=list)
    email_jd_note: str = "Yes, we will send the detailed Job Description to your email right after this call."

    def to_facts_text(self) -> str:
        """Render concise JD facts block for Brain prompt injection."""
        return (
            f"- Job ID: {self.job_id}\n"
            f"- Role: {self.role} at {self.company}\n"
            f"- Work Mode & Location: {self.work_mode} ({self.location})\n"
            f"- Compensation / Budget: {self.budget_lpa_min} to {self.budget_lpa_max} LPA\n"
            f"- Notice Period Target: Immediate to {self.max_notice_days} days\n"
            f"- Must-Have Skills: {', '.join(self.must_have_skills)}\n"
            f"- Email JD: {self.email_jd_note}"
        )


DEFAULT_GENAI_JD = JobRequirement(
    job_id="job_42",
    role="GenAI / Python Developer",
    company="Intileo Technologies",
    work_mode="Hybrid (3 days Work From Office, 2 days Work From Home)",
    location="Noida",
    budget_lpa_min=12,
    budget_lpa_max=18,
    max_notice_days=60,
    min_exp_years=2.0,
    must_have_skills=["Python", "FastAPI", "LangChain", "Docker", "AWS"],
    nice_to_have_skills=["LangGraph", "Qdrant", "RAG", "Agentic AI"],
)


class QdrantContextLoader:
    """Loads candidate profiles straight from Qdrant `resumes` collection."""

    def __init__(self, base_url: str | None = None, collection: str | None = None) -> None:
        self.base_url = (base_url or settings.qdrant_url).rstrip("/")
        self.collection = collection or settings.qdrant_collection
        self.client = httpx.Client(timeout=10.0)

    def close(self) -> None:
        self.client.close()

    def _to_profile(self, point_id: int | str, payload: dict[str, Any]) -> CandidateProfile:
        raw_name = _clean_text(payload.get("name")) or "Candidate"
        first_name = raw_name.split()[0]
        work_exp = payload.get("work_experience") or []
        top_job = work_exp[0] if work_exp and isinstance(work_exp[0], dict) else {}
        desig_list = payload.get("designation") or []

        current_role = _clean_work_label(top_job.get("role"))
        if not current_role and desig_list:
            first_desig = _clean_work_label(desig_list[0])
            if "company name" not in str(desig_list[0]).lower():
                current_role = first_desig
        current_company = _clean_work_label(top_job.get("company"), is_company=True)

        exp_raw = payload.get("total_experience")
        exp_years = float(exp_raw) if isinstance(exp_raw, (int, float)) else None

        rid = payload.get("resume_id")
        rid_str = str(rid) if rid not in (None, "") else None

        return CandidateProfile(
            point_id=point_id,
            candidate_id=f"cand_qdrant_{point_id}",
            resume_id=rid_str,
            creator_id=_clean_text(payload.get("creator_id")) or "creator_1",
            client_id=_clean_text(payload.get("client_id")) or "client_1",
            name=raw_name,
            first_name=first_name,
            email=_clean_text(payload.get("email")) or None,
            phones=parse_indian_phones(payload.get("mobile_number")),
            total_experience_years=exp_years,
            current_role=current_role,
            current_company=current_company,
            skills=[str(s).strip() for s in (payload.get("skills") or []) if str(s).strip()],
            projects=list(payload.get("projects") or []),
            company_details=list(payload.get("company_details") or []),
        )

    def load_by_point_id(self, point_id: int | str) -> CandidateProfile:
        """Fetch one candidate record using Qdrant point ID."""
        resp = self.client.get(f"{self.base_url}/collections/{self.collection}/points/{point_id}")
        resp.raise_for_status()
        result = resp.json()["result"]
        return self._to_profile(result["id"], result.get("payload") or {})

    def load_by_resume_id(self, resume_id: str | int) -> CandidateProfile:
        """Fetch first candidate matching CRM `resume_id` stored in Qdrant payload."""
        target = str(resume_id)
        candidates_to_try: list[Any] = [target]
        if target.isdigit():
            candidates_to_try.append(int(target))

        for val in candidates_to_try:
            resp = self.client.post(
                f"{self.base_url}/collections/{self.collection}/points/scroll",
                json={
                    "limit": 1,
                    "with_payload": True,
                    "with_vector": False,
                    "filter": {"must": [{"key": "resume_id", "match": {"value": val}}]},
                },
            )
            resp.raise_for_status()
            pts = resp.json().get("result", {}).get("points", [])
            if pts:
                return self._to_profile(pts[0]["id"], pts[0].get("payload") or {})

        raise LookupError(f"No Qdrant point found with resume_id={resume_id!r}")

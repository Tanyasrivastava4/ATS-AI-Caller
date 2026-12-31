"""
Verification Suite for Domain-Neutral JD Question Generation & Recruiter Refinement Loop:
  1. Non-IT Marketing JD -> Auto Plan (verifies zero IT/Python bias)
  2. Surgical Recruiter Feedback -> Increase Complexity on Q1 + Swap Behavioral Q (keeps others intact)
  3. Decrease Complexity -> Simplifies questions for entry/junior level
  4. Non-IT Banking/KYC JD -> Full Regeneration ("did not like these, give fresh set")
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.voice_bot.question_planner import (
    build_mixed_interview_plan,
    job_requirement_from_dict,
    refine_interview_plan,
)

FORBIDDEN_IT_TERMS = ("python", "kubernetes", "docker", "fastapi", "rag ", "qdrant")


def _print_plan(title: str, plan) -> None:
    print(f"\n=== {title} (topics={len(plan.topics)}) ===")
    if plan.refinement_note:
        print(f"  Change Summary: {plan.refinement_note}")
    for idx, t in enumerate(plan.topics, 1):
        print(f"  {idx}. [{t.id} | {t.category}] {t.question}")


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Marketing JD Auto-Generation (Zero IT leakage)
    # ------------------------------------------------------------------
    mkt_jd, mkt_resp = job_requirement_from_dict(
        {
            "Job Title": "Performance Marketing Specialist",
            "Location": "Gurugram",
            "Work mode": "Work From Office",
            "MIn.Experience": "2",
            "Budget": "6 - 10 LPA",
            "Skills": "Meta Ads, Google Ads, ROAS, CAC Optimization, Google Analytics 4, Landing Page CRO",
            "Key Responsibilities": "Manage paid search and social campaigns, lower cost per qualified lead, and report weekly ROAS.",
        },
        job_id="job_mkt_01",
    )
    assert "python" not in [s.lower() for s in mkt_jd.must_have_skills], mkt_jd.must_have_skills

    v1 = build_mixed_interview_plan(
        job=mkt_jd,
        extra_responsibilities=mkt_resp,
        target_count=4,
    )
    _print_plan("1. Marketing v1 (Auto-Generated)", v1)
    assert len(v1.topics) >= 3
    for t in v1.topics:
        low = t.question.lower()
        assert not any(bad in low for bad in FORBIDDEN_IT_TERMS), f"IT bias leaked into Marketing JD: {t.question}"

    time.sleep(0.5)

    # ------------------------------------------------------------------
    # 2. Surgical Feedback: Increase Complexity on Q1 + Swap Behavioral
    # ------------------------------------------------------------------
    kept_q2_before = v1.topics[1].question if len(v1.topics) > 1 else ""
    v2 = refine_interview_plan(
        v1,
        "Make question 1 much more complex to test scaling ad budgets and attribution trade-offs, "
        "and change the behavioral question to handling an angry stakeholder when leads dropped. "
        "Keep the remaining questions untouched.",
    )
    _print_plan("2. Marketing v2 (Harder Q1 + Swapped Behavioral)", v2)
    assert v2.refinement_note, "Expected non-empty refinement_note"
    assert v2.topics[0].question != v1.topics[0].question, "Expected Q1 to change"
    assert len(v2.topics) >= 3
    if len(v1.topics) > 1 and v1.topics[1].category != "behavioral" and len(v2.topics) > 1:
        assert v2.topics[1].question == kept_q2_before, (
            f"Untouched Q2 changed unexpectedly: {kept_q2_before!r} -> {v2.topics[1].question!r}"
        )

    time.sleep(0.5)

    # ------------------------------------------------------------------
    # 3. Decrease Complexity Across All Questions
    # ------------------------------------------------------------------
    v3 = refine_interview_plan(
        v2,
        "Decrease complexity on all questions so they are simpler and suitable for a fresher or junior marketer.",
    )
    _print_plan("3. Marketing v3 (Decreased Complexity)", v3)
    assert any(a.question != b.question for a, b in zip(v2.topics, v3.topics)), "Expected v3 questions to simplify"

    time.sleep(0.5)

    # ------------------------------------------------------------------
    # 4. Banking / BFSI JD -> Auto Plan + Full Regeneration
    # ------------------------------------------------------------------
    bank_jd, bank_resp = job_requirement_from_dict(
        {
            "Job Title": "Credit & KYC Risk Analyst",
            "Location": "Mumbai",
            "Work mode": "Work From Office",
            "MIn.Experience": "3",
            "Budget": "9 - 14 LPA",
            "Skills": "KYC Verification, Credit Underwriting, Financial Statement Analysis, RBI Compliance, NPA Monitoring",
            "Key Responsibilities": "Assess MSME borrower risk, verify KYC/AML red flags, and recommend credit limits.",
        },
        job_id="job_bfsi_01",
    )
    b1 = build_mixed_interview_plan(job=bank_jd, extra_responsibilities=bank_resp, target_count=4)
    _print_plan("4a. Banking v1 (Auto-Generated)", b1)
    for t in b1.topics:
        assert not any(bad in t.question.lower() for bad in FORBIDDEN_IT_TERMS), f"IT leak in Banking: {t.question}"

    time.sleep(0.5)

    b2 = refine_interview_plan(
        b1,
        "I did not like these questions. Regenerate completely with fresh credit risk and AML compliance questions.",
    )
    _print_plan("4b. Banking v2 (Full Regeneration)", b2)
    old_set = {t.question.strip().lower() for t in b1.topics}
    new_set = {t.question.strip().lower() for t in b2.topics}
    assert old_set != new_set, "Expected fresh regenerated banking questions"
    for t in b2.topics:
        assert not any(bad in t.question.lower() for bad in FORBIDDEN_IT_TERMS), f"IT leak in regenerated Banking: {t.question}"

    print("\n[PASS] All Marketing + Banking Generation & Refinement Checks Passed!")


if __name__ == "__main__":
    main()

"""
Verification Suite for Dynamic-Prompting Multi-Turn AI Assistant & Uploaded Resume Support:
  1. Proactive greeting/questioning (`opening_prompt` + `"hi"` -> ASK_USER)
  2. Strict `"technical only"` request -> 100% technical questions (0 behavioral/conditional)
  3. Multi-turn follow-up adding behavioral + conditional + recruiter's own typed question
  4. Uploaded Resume file (`load_candidate_from_file`) + JD comparison -> tailored gap/project plan
"""

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.voice_bot.question_assistant import QuestionAssistant
from app.voice_bot.question_planner import job_requirement_from_dict, load_candidate_from_file


def main() -> None:
    mkt_jd, mkt_resp = job_requirement_from_dict(
        {
            "Job Title": "Performance Marketing Manager",
            "Location": "Noida",
            "Work mode": "Hybrid",
            "MIn.Experience": "3",
            "Budget": "10 - 15 LPA",
            "Skills": "Meta Ads, Google Ads, ROAS, CAC Optimization, Google Analytics 4, Budget Forecasting",
            "Key Responsibilities": "Scale paid acquisition across Meta & Google Ads while hitting CAC and ROAS targets.",
        },
        job_id="job_ai_assistant_mkt",
    )

    assistant = QuestionAssistant(job=mkt_jd, extra_responsibilities=mkt_resp)
    print("=== Opening Prompt ===")
    print(assistant.opening_prompt())

    # 1. Greeting triggers proactive ASK_USER
    t0 = assistant.step("hi")
    assert t0.action == "ASK_USER" and not t0.topics, t0
    print(f"\n[Turn 1 - ASK_USER OK]: {t0.assistant_message[:120]}...")

    # 2. Strict "technical only"
    t1 = assistant.step("Provide 4 technical questions only for this JD.")
    print(f"\n[Turn 2 - Technical Only] AI: {t1.assistant_message}")
    for q in t1.topics:
        print(f"  - [{q.category}] {q.question}")
    assert t1.action == "GENERATED" and len(t1.topics) >= 3, t1
    assert all(q.category == "technical" for q in t1.topics), f"Expected ONLY technical, got: {[q.category for q in t1.topics]}"

    time.sleep(0.5)

    # 3. Multi-turn mix expansion + user's own typed question
    t2 = assistant.step(
        "Keep the technical questions, add 1 behavioral question, 1 conditional scenario question, "
        "and add my own question: What is your current notice period and location?"
    )
    print(f"\n[Turn 3 - Added Beh + Cond + Custom] AI: {t2.assistant_message}")
    for q in t2.topics:
        print(f"  - [{q.category}] {q.question}")
    cats = {q.category for q in t2.topics}
    assert "technical" in cats and ("behavioral" in cats or "conditional" in cats), cats
    assert any("notice" in q.question.lower() for q in t2.topics), t2.topics

    time.sleep(2.0)

    # 4. Uploaded Resume File + JD AI Assistant Scenario
    sample_resume = """Sneha Nair
Email: sneha.nair@example.com | Phone: +91 9811122334
Role: Digital Marketing Executive at BrightAds Studio
Total Experience: 2.5 years
Skills: Meta Ads, Instagram Growth, Canva, Google Analytics 4
Projects:
- Managed Rs 4 lakh monthly Meta Ads budget for a skincare D2C brand, improving CTR from 0.9% to 1.8%.
- Built weekly GA4 funnel dashboards for landing page drop-offs.
"""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        tmp.write(sample_resume)
        resume_path = Path(tmp.name)

    try:
        profile = load_candidate_from_file(resume_file=resume_path)
        print(f"\n[Resume Parsed] name={profile.name} | exp={profile.total_experience_years} | skills={profile.skills}")
        assert "Sneha" in profile.name and profile.phones == ["+919811122334"], profile

        assistant_res = QuestionAssistant(job=mkt_jd, extra_responsibilities=mkt_resp, candidate=profile)
        t_res = assistant_res.step(
            "Prepare 5 mixed technical, behavioral, and conditional questions comparing this JD with Sneha's uploaded resume."
        )
        print(f"\n[Turn - JD + Uploaded Resume] Matched={assistant_res.pre_plan.matched_must_have} | Gaps={assistant_res.pre_plan.missing_must_have}")
        print(f"AI: {t_res.assistant_message}")
        for q in t_res.topics:
            print(f"  - [{q.category}] {q.question}")
        assert len(t_res.topics) >= 4, t_res.topics
        joined = " ".join(q.question.lower() for q in t_res.topics)
        assert any(k in joined for k in ("google ads", "forecasting", "budget", "meta", "ga4", "ctr")), joined

        t_app = assistant_res.step("approve")
        assert t_app.action == "APPROVED" and t_app.plan is not None and len(t_app.plan.topics) == len(t_res.topics)
    finally:
        resume_path.unlink(missing_ok=True)

    print("\n[PASS] Dynamic-Prompting AI Assistant & Uploaded Resume Checks Passed!")


if __name__ == "__main__":
    main()

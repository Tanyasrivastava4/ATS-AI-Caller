"""
Verification Suite for Mode #2 (Intelligent Adaptive Interviewer):
  Case 1 (Path 2A): Provided Mixed Questions (Technical + Behavioral + Conditional + Follow-Ups)
    - Mix-match interleaving + answer-driven follow-up (`FOLLOW_UP` thread_depth 0 -> 1)
    - Conditional branching (`trigger_if`) automatically skipped when unmet
    - Full PostgreSQL `call_turns.thread_depth` & rubric scorecard verification
  Case 2 (Path 2B): Zero Manual Questions -> Auto-Generated from JD + Live Qdrant Resume (399)
    - Auto parses structured JD schema + compares against live Qdrant candidate skills/projects
    - Generates balanced technical/behavioral/conditional plan + runs Turn-1 Language Lock + Follow-up
"""

import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.db.init_db import get_conn, init_db
from app.voice_bot.context_loader import QdrantContextLoader
from app.voice_bot.intelligent_qa import (
    IntelligentCallConfig,
    IntelligentQABrain,
    IntelligentQAOrchestrator,
)
from app.voice_bot.question_planner import (
    build_mixed_interview_plan,
    job_requirement_from_dict,
)
from app.voice_bot.voice_pipeline import PiperTTS


def verify_mode2_db(call_id: str) -> dict:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT round_type, status, active_language, ai_fit_score, conversation_plan_json, extracted_data_json "
                "FROM call_sessions WHERE call_id=%s",
                (call_id,),
            )
            row = cur.fetchone()
            cur.execute(
                "SELECT topic_or_q_id, thread_depth, speaker, intent_or_move FROM call_turns "
                "WHERE call_id=%s ORDER BY id",
                (call_id,),
            )
            turns = cur.fetchall()
    assert row is not None, f"Missing call_sessions row for {call_id}"
    return {**dict(row), "turns": [dict(t) for t in turns]}


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    runs_dir = base_dir / "samples" / "mode2_runs"

    init_db()
    brain = IntelligentQABrain()
    tts = PiperTTS()

    try:
        # ------------------------------------------------------------------
        # CASE 1: Path 2A — Provided Mixed Questions + Follow-Up + Conditional Skip
        # ------------------------------------------------------------------
        jd_dict = {
            "Job Title": "Senior Python & GenAI Engineer",
            "Location": "Noida",
            "Work mode": "Hybrid (3 days office, 2 days WFH)",
            "MIn.Experience": "3",
            "Budget": "18 - 25 LPA",
            "Skills": "Python, FastAPI, RAG, Qdrant, Docker, Kubernetes",
            "Key Responsibilities": "Build low-latency RAG pipelines and scalable FastAPI microservices.",
        }
        jd_req, jd_resp = job_requirement_from_dict(jd_dict, job_id="job_mode2_test")
        mixed_provided = [
            {
                "id": "q_tech_rag",
                "category": "technical",
                "question": "Tell me about the most complex RAG or Python backend system you built recently.",
                "answer_criteria": "Architecture, retrieval/API design, and concrete tech stack.",
                "follow_up_hint": "Probe how they tuned retrieval quality, chunking, or latency.",
                "max_follow_ups": 1,
            },
            {
                "id": "q_tech_k8s",
                "category": "technical",
                "question": "Have you managed Kubernetes deployments in production?",
                "answer_criteria": "Clear yes/no and production exposure.",
                "follow_up_hint": "Ask about debugging pods if experienced.",
                "max_follow_ups": 0,
            },
            {
                "id": "q_beh_incident",
                "category": "behavioral",
                "question": "Tell me about a time a production service broke under deadline pressure and how you handled it.",
                "answer_criteria": "Specific incident, candidate's direct action, and resolution.",
                "follow_up_hint": "Ask what root fix or preventive check they added afterward.",
                "max_follow_ups": 1,
            },
            {
                "id": "q_cond_k8s_debug",
                "category": "conditional",
                "question": "In Kubernetes, how do you debug a pod stuck in CrashLoopBackOff?",
                "answer_criteria": "Logs, describe pod, events, resource limits.",
                "trigger_if": "Ask ONLY if candidate confirmed hands-on Kubernetes production experience in q_tech_k8s.",
                "max_follow_ups": 0,
            },
        ]

        plan1 = build_mixed_interview_plan(
            job=jd_req,
            provided_questions=mixed_provided,
            extra_responsibilities=jd_resp,
            mix_strategy="interleaved",
        )
        print("\n=== CASE 1: Path 2A Provided Mixed Order ===")
        for t in plan1.topics:
            print(f"  -> [{t.id} | {t.category} | trig={t.trigger_if}] {t.question}")

        # Verify conditional Kubernetes debug question stays eligible only when needed;
        # we order given strategy OR confirm interleaved put technical/behavioral/conditional
        cats = [t.category for t in plan1.topics]
        assert "technical" in cats and "behavioral" in cats and "conditional" in cats, cats

        # Use given order so q_tech_k8s is guaranteed before q_cond_k8s_debug in test script
        plan1_seq = build_mixed_interview_plan(
            job=jd_req,
            provided_questions=mixed_provided,
            extra_responsibilities=jd_resp,
            mix_strategy="given",
        )
        cid1 = f"m2_prov_{uuid.uuid4().hex[:6]}"
        cfg1 = IntelligentCallConfig(
            plan=plan1_seq,
            candidate_name="Rahul Verma",
            template_id="tpl_mode2_provided_test",
            ask_language_preference=False,
        )
        orch1 = IntelligentQAOrchestrator(cid1, cfg1, brain, tts, runs_dir / cid1)
        orch1.start()

        turns1 = [
            ("Yes, Rahul speaking.", "en"),
            # Answer root technical question briefly -> expects FOLLOW_UP!
            ("I built a hybrid RAG pipeline using Python, FastAPI, and Qdrant for document search.", "en"),
            # Answer follow-up -> reaches max_follow_ups=1 -> COMPLETE & asks q_tech_k8s
            ("We combined BM25 keyword scores with vector search using Reciprocal Rank Fusion and cached frequent queries in Redis.", "en"),
            # Say NO to Kubernetes -> q_tech_k8s COMPLETE -> q_cond_k8s_debug must get skipped_condition!
            ("No, I have only used Docker Compose so far, not Kubernetes in production.", "en"),
            # Answer behavioral -> may follow up or complete
            ("Once our API memory spiked after a bad deploy; I checked container metrics, rolled back in 5 minutes, and found a connection leak.", "en"),
        ]
        for utext, ulang in turns1:
            res = orch1.step_text(utext, ulang)
            print(f"  [Turn {res.turn_num} | topic={res.topic_id} | {res.decision}] BOT: {res.reply_text}")
            time.sleep(0.3)
            if orch1.done:
                break

        if not orch1.done:
            # Handle follow-up on behavioral if requested
            res_extra = orch1.step_text("After rolling back, I added connection pooling limits and memory alerts in Prometheus.", "en")
            print(f"  [Turn {res_extra.turn_num} | topic={res_extra.topic_id} | {res_extra.decision}] BOT: {res_extra.reply_text}")

        assert orch1.done and orch1.final_status == "completed", (orch1.done, orch1.final_status)
        assert orch1.outcomes["q_tech_rag"].follow_up_count >= 1, orch1.outcomes["q_tech_rag"]
        assert orch1.outcomes["q_cond_k8s_debug"].status == "skipped_condition", orch1.outcomes["q_cond_k8s_debug"]

        db1 = verify_mode2_db(cid1)
        assert db1["round_type"] == "technical_r2", db1
        assert db1["extracted_data_json"]["skipped_condition_count"] == 1, db1["extracted_data_json"]
        assert any(t["thread_depth"] >= 1 for t in db1["turns"]), db1["turns"]
        print(f"[PASS Case 1 - Path 2A] fit_score={db1['ai_fit_score']} | cat_scores={db1['extracted_data_json']['category_scores']}")

        # ------------------------------------------------------------------
        # CASE 2: Path 2B — Auto JD + Qdrant Resume 399 (Zero Manual Questions)
        # ------------------------------------------------------------------
        loader = QdrantContextLoader()
        try:
            profile = loader.load_by_resume_id("399")
        finally:
            loader.close()

        plan2 = build_mixed_interview_plan(
            job=jd_req,
            candidate=profile,
            provided_questions=None,
            extra_responsibilities=jd_resp,
            target_count=4,
        )
        print(f"\n=== CASE 2: Path 2B Auto Plan from JD + Qdrant resume_id={profile.resume_id} ({profile.name}) ===")
        print(f"  Matched Must-Have: {plan2.pre_call_plan.matched_must_have if plan2.pre_call_plan else []}")
        print(f"  Missing Must-Have: {plan2.pre_call_plan.missing_must_have if plan2.pre_call_plan else []}")
        for t in plan2.topics:
            print(f"  -> [{t.id} | {t.category} | max_fu={t.max_follow_ups}] {t.question}")

        assert len(plan2.topics) >= 3, plan2.topics
        assert any(t.category == "technical" for t in plan2.topics)
        assert any(t.category in {"behavioral", "conditional"} for t in plan2.topics)

        cid2 = f"m2_auto_{uuid.uuid4().hex[:6]}"
        cfg2 = IntelligentCallConfig(
            plan=plan2,
            candidate_name=profile.name,
            template_id="tpl_mode2_auto_test",
            candidate_id=profile.candidate_id,
            resume_id=profile.resume_id,
            phones=profile.phones or ["+919800000001"],
            ask_language_preference=True,
        )
        orch2 = IntelligentQAOrchestrator(cid2, cfg2, brain, tts, runs_dir / cid2)
        orch2.start()

        r_n = orch2.step_text(f"Yes, {profile.first_name} speaking.", "en")
        assert orch2.stage == "confirm_language", r_n
        r_l = orch2.step_text("English please.", "en")
        assert r_l.decision == "ENGLISH" and orch2.stt_language == "en", (r_l, orch2.stt_language)

        # Drive remaining topics automatically with solid engineering answers
        turn_guard = 0
        while not orch2.done and turn_guard < 12:
            turn_guard += 1
            r_step = orch2.step_text(
                "In my recent AI backend role, I implemented asynchronous FastAPI APIs, chunked documents cleanly, added Redis caching, and monitored latency closely.",
                "en",
            )
            print(f"  [Auto Turn {r_step.turn_num} | topic={r_step.topic_id} | {r_step.decision}] BOT: {r_step.reply_text}")
            time.sleep(0.3)

        assert orch2.done, "Expected Case 2 auto call to finish within 12 turns"
        db2 = verify_mode2_db(cid2)
        for th in db2["extracted_data_json"]["topic_threads"]:
            if th["follow_up_count"] >= 1 and th["status"] == "answered":
                assert th["rubric_score"] >= 2, th
            elif th["status"] == "incomplete":
                assert th["follow_up_count"] == 0 and th["rubric_score"] == 1, th
        print(f"[PASS Case 2 - Path 2B Auto JD+Qdrant] score={db2['ai_fit_score']} | answered={db2['extracted_data_json']['answered_count']}/{db2['extracted_data_json']['total_topics']}")
    finally:
        brain.close()


if __name__ == "__main__":
    main()

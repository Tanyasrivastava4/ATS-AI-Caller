"""
Verification Suite for Mode #1 (Dynamic User-Provided Q&A Flow):
  Case 1: Wrong Number / Wrong Person exit
  Case 2: Name Confirmation -> Counter-Question mid-Q1 -> Answer Q1 -> Vague answer twice on Q2 (probe then move on) -> Hinglish Q3 -> Postgres verification
  Case 3: Real Audio (.wav) turns through DynamicQAOrchestrator.step_audio()
"""

import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.db.init_db import get_conn, init_db
from app.voice_bot.dynamic_qa import (
    CustomQuestion,
    DynamicCallConfig,
    DynamicQABrain,
    DynamicQAOrchestrator,
    load_screening_template,
)
from app.voice_bot.voice_pipeline import GroqWhisperSTT, PiperTTS


def verify_db_row(call_id: str) -> dict:
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT status, active_language, ai_fit_score, extracted_data_json FROM call_sessions WHERE call_id=%s",
                (call_id,),
            )
            row = cur.fetchone()
            cur.execute("SELECT COUNT(*) AS cnt FROM call_turns WHERE call_id=%s", (call_id,))
            turns_cnt = cur.fetchone()["cnt"]
    assert row is not None, f"Missing call_sessions row for {call_id}"
    return {**dict(row), "turns_cnt": turns_cnt}


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    runs_dir = base_dir / "samples" / "dynamic_qa_runs"

    init_db()
    brain = DynamicQABrain()
    tts = PiperTTS()
    stt = GroqWhisperSTT()

    try:
        # ------------------------------------------------------------------
        # CASE 1: Wrong Person / Wrong Number at Name Confirmation stage
        # ------------------------------------------------------------------
        cfg_wrong = DynamicCallConfig(
            candidate_name="Priya Sharma",
            role="Operations Lead",
            company="Intileo Technologies",
            questions=[CustomQuestion(id="q1", question="Are you open to relocating to Pune?")],
            template_id="tpl_mode1_wrong_test",
        )
        cid1 = f"m1_wrong_{uuid.uuid4().hex[:6]}"
        orch1 = DynamicQAOrchestrator(cid1, cfg_wrong, brain, tts, runs_dir / cid1)
        orch1.start()
        t1 = orch1.step_text("No, you have dialed the wrong number. There is no Priya here.", "en")
        assert orch1.done and orch1.final_status == "wrong_number", (orch1.done, orch1.final_status, t1)
        db1 = verify_db_row(cid1)
        assert db1["status"] == "wrong_number" and db1["extracted_data_json"]["name_confirmed"] is False
        print(f"[PASS Case 1 - Wrong Number] bot_reply={t1.reply_text!r} | status={db1['status']}")

        # ------------------------------------------------------------------
        # CASE 2: Full Custom Q&A Flow (Name Confirm -> Counter-Q -> Vague Retry Limit -> Hinglish Close)
        # ------------------------------------------------------------------
        custom_qs = [
            CustomQuestion(
                id="q1_shift",
                question="Are you comfortable working US night shifts from 6 PM to 3 AM IST?",
                answer_criteria="Clear yes or no willingness to work 6 PM to 3 AM IST night shifts.",
                max_retries=1,
            ),
            CustomQuestion(
                id="q2_team_size",
                question="How many team members have you directly managed in your last role?",
                answer_criteria="Must mention an explicit number or range of direct reports (or clearly state 0 / individual contributor).",
                max_retries=1,
            ),
            CustomQuestion(
                id="q3_joining",
                question="When is the earliest date you can join if selected?",
                answer_criteria="Notice period or concrete joining timeline in days/weeks/date.",
                max_retries=1,
            ),
        ]
        cfg_full = DynamicCallConfig(
            candidate_name="Rahul Verma",
            role="Technical Delivery Manager",
            company="Intileo Technologies",
            job_facts=(
                "- Role: Technical Delivery Manager at Intileo Technologies (FinEdge US client)\n"
                "- Shift & Perks: 6 PM to 3 AM IST; company provides two-way cab facility and Rs. 5,000/month night-shift allowance.\n"
                "- Work Mode: Hybrid in Noida (3 days office, 2 days WFH).\n"
                "- Budget: 18 to 24 LPA."
            ),
            questions=custom_qs,
            template_id="tpl_mode1_custom_test",
        )
        cid2 = f"m1_full_{uuid.uuid4().hex[:6]}"
        orch2 = DynamicQAOrchestrator(cid2, cfg_full, brain, tts, runs_dir / cid2)
        g2 = orch2.start()

        print(f"\n=== CASE 2: Full Dynamic Q&A Flow ({cid2}) ===")
        print(f"  [Turn 0 BOT -> {g2.name}]: {orch2.last_bot_text}")

        scripted_turns = [
            ("Yes, Rahul speaking.", "en"),
            ("Before I answer that, do you provide cab facility and allowance for night shifts?", "en"),
            ("Okay great, then yes I am comfortable working night shifts.", "en"),
            ("I worked closely with cross-functional teams across multiple projects.", "en"),
            ("Honestly the team size kept changing every quarter, so there is no fixed count.", "en"),
            ("मैं 15 दिन में जॉइन कर सकता हूँ।", "hi"),
        ]

        results = []
        for utext, ulang in scripted_turns:
            res = orch2.step_text(utext, ulang)
            results.append(res)
            print(f"  [Turn {res.turn_num} | stage={res.stage_before} | topic={res.topic_id} | {res.decision} ({res.brain_s:.2f}s)]")
            print(f"    CAND ({ulang}): {utext}")
            print(f"    BOT  ({res.reply_lang}): {res.reply_text}")
            time.sleep(0.5)

        assert results[0].decision == "CONFIRMED", results[0]
        assert results[1].decision == "COUNTER_QUESTION", results[1]
        assert results[2].decision == "COMPLETE", results[2]
        assert results[3].decision == "INCOMPLETE", results[3]
        assert results[4].decision == "INCOMPLETE", results[4]
        assert any(w in results[4].reply_text.lower() for w in ("join", "earliest", "date")), f"Expected Turn 5 to advance to Q3, got: {results[4].reply_text}"
        assert results[5].decision == "COMPLETE" and results[5].reply_lang == "hi", results[5]
        assert orch2.done and orch2.final_status == "completed", (orch2.done, orch2.final_status)

        db2 = verify_db_row(cid2)
        qa_map = {item["id"]: item for item in db2["extracted_data_json"]["qa_results"]}
        assert qa_map["q1_shift"]["status"] == "answered" and len(qa_map["q1_shift"]["counter_questions"]) == 1, qa_map
        assert qa_map["q2_team_size"]["status"] == "incomplete" and qa_map["q2_team_size"]["attempts"] == 2, qa_map
        assert qa_map["q3_joining"]["status"] == "answered", qa_map
        loaded_tpl = load_screening_template("tpl_mode1_custom_test")
        assert len(loaded_tpl) == 3 and loaded_tpl[0].id == "q1_shift"
        print(f"[PASS Case 2 - Full Flow + Postgres + Template Reload] status={db2['status']} score={db2['ai_fit_score']} turns={db2['turns_cnt']}")

        # ------------------------------------------------------------------
        # CASE 3: Real Audio (.wav) through DynamicQAOrchestrator.step_audio()
        # ------------------------------------------------------------------
        cfg_audio = DynamicCallConfig(
            candidate_name="Ankit Rao",
            role="GenAI / Python Developer",
            company="Intileo Technologies",
            job_facts="- Work Mode: Hybrid in Noida (3 days office, 2 days WFH)\n- Budget: 12 to 18 LPA",
            questions=[
                CustomQuestion(
                    id="q1_notice",
                    question="What is your official notice period in days?",
                    answer_criteria="Number of notice period days and whether negotiable.",
                    max_retries=1,
                )
            ],
            template_id="tpl_mode1_audio_test",
        )
        cid3 = f"m1_audio_{uuid.uuid4().hex[:6]}"
        orch3 = DynamicQAOrchestrator(cid3, cfg_audio, brain, tts, runs_dir / cid3, stt=stt)
        orch3.start()
        r_confirm = orch3.step_text("Yes, Ankit speaking.", "en")
        assert r_confirm.decision == "CONFIRMED"
        r_faq = orch3.step_audio(base_dir / "samples" / "real" / "clip3_14350.wav")  # "Is this a remote job or work from office?"
        assert r_faq.decision == "COUNTER_QUESTION", r_faq
        r_ans = orch3.step_audio(base_dir / "samples" / "real" / "clip2_14330.wav")  # "I have 60 days of fixed notice period, not flexible."
        assert r_ans.decision == "COMPLETE" and orch3.done, (r_ans, orch3.done)
        db3 = verify_db_row(cid3)
        print(f"[PASS Case 3 - Real Audio .wav Turns] faq_stt={r_faq.transcript!r} | ans_extracted={db3['extracted_data_json']['qa_results'][0]['answer']!r}")
    finally:
        brain.close()
        stt.close()


if __name__ == "__main__":
    main()

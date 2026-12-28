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
from app.voice_bot.voice_pipeline import (
    DEVANAGARI_RE,
    GroqWhisperSTT,
    PiperTTS,
    build_dynamic_stt_prompt,
)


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
            ask_language_preference=False,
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
            ask_language_preference=False,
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

        # ------------------------------------------------------------------
        # CASE 4: Solution 3 (Turn-1 Language Choice: English Lock & Both/Hinglish)
        # ------------------------------------------------------------------
        cfg_lang = DynamicCallConfig(
            candidate_name="Rahul Verma",
            role="Python Developer",
            company="Intileo Technologies",
            questions=[CustomQuestion(id="q1_exp", question="How many years of Python experience do you have?")],
            template_id="tpl_mode1_lang_test",
            ask_language_preference=True,
        )
        cid4a = f"m1_lang_en_{uuid.uuid4().hex[:6]}"
        orch4a = DynamicQAOrchestrator(cid4a, cfg_lang, brain, tts, runs_dir / cid4a, stt=stt, stt_language=None)
        orch4a.start()
        t_name = orch4a.step_text("Yes, Rahul speaking.", "en")
        assert orch4a.stage == "confirm_language", (orch4a.stage, t_name)
        t_choice_en = orch4a.step_text("English please.", "en")
        assert t_choice_en.decision == "ENGLISH" and orch4a.stt_language == "en", (t_choice_en, orch4a.stt_language)
        assert orch4a.stage == "ask_questions", orch4a.stage
        t_q1 = orch4a.step_text("I have 4 years of Python experience.", "en")
        assert t_q1.decision == "COMPLETE" and orch4a.done, (t_q1, orch4a.done)
        db4a = verify_db_row(cid4a)
        assert db4a["extracted_data_json"]["language_preference"] == "en", db4a["extracted_data_json"]
        print(f"[PASS Case 4a - Solution 3 English Lock] lang_q={t_name.reply_text!r} | locked={orch4a.stt_language}")

        cid4b = f"m1_lang_both_{uuid.uuid4().hex[:6]}"
        orch4b = DynamicQAOrchestrator(cid4b, cfg_lang, brain, tts, runs_dir / cid4b, stt=stt, stt_language=None)
        orch4b.start()
        t_name_b = orch4b.step_text("Yes, I am Rahul.", "en")
        assert orch4b.stage == "confirm_language", (orch4b.stage, t_name_b)
        t_choice_both = orch4b.step_text("Both are fine, we can speak in Hinglish.", "en")
        assert t_choice_both.decision == "BOTH" and orch4b.stt_language is None and orch4b.language_preference == "both", (t_choice_both, orch4b.stt_language, orch4b.language_preference)
        assert orch4b.stage == "ask_questions", orch4b.stage
        print(f"[PASS Case 4b - Solution 3 Both/Hinglish Mode] stt_language={orch4b.stt_language} | pref={orch4b.language_preference}")

        # ------------------------------------------------------------------
        # CASE 5: Solutions 1+2 (Dynamic STT Context + Sticky Language Guard on Real WAVs)
        # ------------------------------------------------------------------
        mic_dir = base_dir / "samples" / "call_runs" / "mic_e612a450"
        real_dir = base_dir / "samples" / "real"
        stt_checks = [
            (
                "turn_04 (Gurugram)",
                mic_dir / "turn_04_cand_mic.wav",
                build_dynamic_stt_prompt("Python Developer", "Intileo Technologies", "What is your current location?"),
                "en",
            ),
            (
                "turn_05 (Yes)",
                mic_dir / "turn_05_cand_mic.wav",
                build_dynamic_stt_prompt("Python Developer", "Intileo Technologies", "Are you willing to relocate to Noida?"),
                "en",
            ),
            (
                "turn_14 (Career growth)",
                mic_dir / "turn_14_cand_mic.wav",
                build_dynamic_stt_prompt("Python Developer", "Intileo Technologies", "Why are you looking for a change?"),
                "en",
            ),
            (
                "turn_06 (Genuine Hindi)",
                mic_dir / "turn_06_cand_mic.wav",
                build_dynamic_stt_prompt("Python Developer", "Intileo Technologies", "क्या आप री-एलोकेशन के लिए सक्षम हैं?"),
                "hi",
            ),
            (
                "clip5 (Genuine Hindi)",
                real_dir / "clip5_151821.wav",
                build_dynamic_stt_prompt("GenAI Python Developer", "Intileo Technologies", "Are you comfortable working in Hybrid Noida?"),
                "hi",
            ),
        ]
        print("\n=== CASE 5: Solutions 1+2 Dynamic Context + Sticky Guard on Real WAVs ===")
        for label, wav_path, dyn_prompt, expected_lang in stt_checks:
            res = stt.transcribe(wav_path, language=None, prompt=dyn_prompt, sticky_lang="en")
            print(f"  [{label}] expected={expected_lang} got={res.language} ({res.elapsed_s:.2f}s): {res.text!r}")
            assert res.language == expected_lang, f"{label}: expected lang={expected_lang}, got {res.language} ({res.text!r})"
            if expected_lang == "en":
                assert not DEVANAGARI_RE.search(res.text), f"{label} still has Devanagari: {res.text!r}"
        print("[PASS Case 5 - Solutions 1+2 Real WAV Sticky Guard]")

        # ------------------------------------------------------------------
        # CASE 6: Revisiting & Changing Already-Answered Previous Questions
        # ------------------------------------------------------------------
        cfg_rev = DynamicCallConfig(
            candidate_name="Rahul Verma",
            role="Python Developer",
            company="Intileo Technologies",
            questions=[
                CustomQuestion(id="q1_location", question="What is your current location?"),
                CustomQuestion(id="q2_ctc", question="What is your current and expected CTC?"),
                CustomQuestion(id="q3_notice", question="What is your notice period in days?"),
            ],
            template_id="tpl_mode1_revision_test",
            ask_language_preference=False,
        )
        cid6 = f"m1_rev_{uuid.uuid4().hex[:6]}"
        orch6 = DynamicQAOrchestrator(cid6, cfg_rev, brain, tts, runs_dir / cid6)
        orch6.start()
        assert orch6.step_text("Yes, Rahul speaking.", "en").decision == "CONFIRMED"
        assert orch6.step_text("Pune.", "en").decision == "COMPLETE"
        assert orch6.step_text("My current CTC is 12 LPA and expected is 16 LPA.", "en").decision == "COMPLETE"
        assert orch6.current_idx == 2

        r_inline_rev = orch6.step_text("Wait, earlier for location I said Pune, please change it to Noida.", "en")
        assert r_inline_rev.decision == "REVISION", r_inline_rev
        assert "noida" in (orch6.outcomes["q1_location"].answer or "").lower(), orch6.outcomes["q1_location"]
        assert orch6.current_idx == 2 and orch6.outcomes["q3_notice"].attempts == 0, (orch6.current_idx, orch6.outcomes["q3_notice"])

        r_goback = orch6.step_text("Also can I go back and change my CTC answer from earlier?", "en")
        assert r_goback.decision == "REVISION" and orch6.current_idx == 1, (r_goback, orch6.current_idx)

        r_reanswer = orch6.step_text("Current CTC is 12 LPA and expected CTC is 18 LPA.", "en")
        assert r_reanswer.decision == "COMPLETE" and orch6.current_idx == 2, (r_reanswer, orch6.current_idx)
        assert "18" in (orch6.outcomes["q2_ctc"].answer or ""), orch6.outcomes["q2_ctc"]

        r_final = orch6.step_text("My notice period is 30 days.", "en")
        assert r_final.decision == "COMPLETE" and orch6.done, (r_final, orch6.done)
        db6 = verify_db_row(cid6)
        qa6 = {item["id"]: item for item in db6["extracted_data_json"]["qa_results"]}
        assert "noida" in qa6["q1_location"]["answer"].lower(), qa6["q1_location"]
        assert "18" in qa6["q2_ctc"]["answer"], qa6["q2_ctc"]
        assert "30" in qa6["q3_notice"]["answer"], qa6["q3_notice"]
        print(f"[PASS Case 6 - Mid-Call Revision] q1={qa6['q1_location']['answer']!r} | q2={qa6['q2_ctc']['answer']!r} | q3={qa6['q3_notice']['answer']!r}")

        # ------------------------------------------------------------------
        # CASE 7: Multi-Question Answer (also_answered) Syncs Spoken Next Question
        # ------------------------------------------------------------------
        cfg_skip = DynamicCallConfig(
            candidate_name="Rahul Verma",
            role="Python Developer",
            company="Intileo Technologies",
            questions=[
                CustomQuestion(id="q1_prod", question="Have you done any production project?"),
                CustomQuestion(id="q2_deploy", question="Have you deployed any project on a server?"),
                CustomQuestion(id="q3_aws", question="Do you have hands-on experience in AWS?"),
            ],
            template_id="tpl_mode1_skip_sync_test",
            ask_language_preference=False,
        )
        cid7 = f"m1_skip_{uuid.uuid4().hex[:6]}"
        orch7 = DynamicQAOrchestrator(cid7, cfg_skip, brain, tts, runs_dir / cid7)
        orch7.start()
        assert orch7.step_text("Yes, Rahul speaking.", "en").decision == "CONFIRMED"
        r_both = orch7.step_text("I built a hybrid RAG production project and deployed it on a server.", "en")
        assert r_both.decision == "COMPLETE", r_both
        if orch7.outcomes["q2_deploy"].status == "answered":
            assert orch7.current_idx == 2, f"Expected skip to q3_aws (idx 2), got {orch7.current_idx}"
            assert "aws" in r_both.reply_text.lower(), f"Spoken reply desynced from q3_aws: {r_both.reply_text!r}"
        print(f"[PASS Case 7 - also_answered Sync] idx={orch7.current_idx} | reply={r_both.reply_text!r}")
    finally:
        brain.close()
        stt.close()


if __name__ == "__main__":
    main()

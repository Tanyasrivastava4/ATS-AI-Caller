"""Pure LLM end-to-end test on all 8 real WhatsApp clips (zero if/else keyword rules).

Pipeline per clip:
  Real WAV -> faster-whisper STT -> Ollama qwen2.5:3b (JSON intent + reply) -> Piper TTS WAV
"""

import json
import os
import time
import wave
from pathlib import Path

import httpx
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from piper_tts.voice import PiperVoice

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_DIR = Path(__file__).resolve().parent
REAL_DIR = BASE_DIR / "samples" / "real"
OUT_DIR = REAL_DIR / "llm_replies"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PIPER_DIR = BASE_DIR / "models" / "piper"


def ask_ollama_json(stt_text: str, stt_lang: str, current_question: str) -> tuple[dict, float]:
    prompt = f"""You are an AI HR Screening Recruiter conducting a phone call in English or Hindi/Hinglish.
No hardcoded rules are used — understand the MEANING of what the candidate said, even if Speech-to-Text made slight spelling mistakes in Indian English or Hinglish.

Current question the bot just asked: "{current_question}"
Candidate's spoken reply (STT raw text, detected_lang={stt_lang}): "{stt_text}"

Job Facts (use ONLY these if candidate asks a question):
- Role: Python Backend / GenAI Engineer at Intileo
- Work mode: Hybrid (3 days from office per week, Gurgaon)

Return STRICT JSON with exactly these keys:
{{
  "intent": "ANSWERED" | "CALLBACK_REQUESTED" | "FAQ_QUESTION" | "OPT_OUT" | "VAGUE",
  "reply_lang": "en" | "hi",
  "extracted_info": "brief extracted CTC / notice period / tech stack / callback time, or null",
  "reason": "1 short sentence explaining why you picked this intent",
  "reply_text": "1 short natural polite spoken sentence to say back. If reply_lang is 'hi', write ONLY in simple Devanagari Hindi (write HR/tech words phonetically in Devanagari like सीटीसी, नोटिस पीरियड, हाइब्रिड so Hindi TTS reads cleanly)."
}}"""

    t0 = time.perf_counter()
    resp = httpx.post(
        f"{os.environ['OLLAMA_BASE_URL']}/api/generate",
        json={
            "model": os.environ["OLLAMA_MODEL"],
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "keep_alive": -1,
            "options": {"temperature": 0.1, "num_predict": 220},
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    dt = time.perf_counter() - t0
    raw = resp.json().get("response", "{}")
    return json.loads(raw), dt


def main() -> None:
    clips = sorted(REAL_DIR.glob("clip*.wav"))
    print(f"Found {len(clips)} real WhatsApp WAV clips.")

    print("Loading Piper EN & HI voices...")
    voices = {
        "en": PiperVoice.load(PIPER_DIR / f"{os.environ['PIPER_EN_VOICE']}.onnx"),
        "hi": PiperVoice.load(PIPER_DIR / f"{os.environ['PIPER_HI_VOICE']}.onnx"),
    }

    print("Loading faster-whisper 'base' (int8, threads=4) for STT...")
    stt = WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=4)

    # Warm up Ollama once
    _ = httpx.post(
        f"{os.environ['OLLAMA_BASE_URL']}/api/generate",
        json={"model": os.environ["OLLAMA_MODEL"], "prompt": "OK", "stream": False, "keep_alive": -1},
        timeout=60.0,
    )

    question_context = {
        "clip1_14316.wav": "Could you briefly describe your current role and tech stack?",
        "clip2_14330.wav": "What is your official notice period, and is it negotiable?",
        "clip3_14350.wav": "What is your current annual CTC in lakhs?",
        "clip4_14413.wav": "What is your current CTC and expected CTC?",
        "clip5_151821.wav": "What is your current CTC, expected CTC, and notice period?",
        "clip6_151840.wav": "Have you worked with Docker and AWS in production?",
        "clip7_151853.wav": "Is now a good time for a quick 3-minute screening call?",
        "clip8_151901.wav": "Is now a good time for a quick 3-minute screening call?",
    }

    for c in clips:
        q = question_context.get(c.name, "What is your current CTC and notice period?")
        print(f"\n==================== {c.name} ====================")
        print(f"[Context Question] {q}")

        t0 = time.perf_counter()
        segs, info = stt.transcribe(str(c), beam_size=1, condition_on_previous_text=False, vad_filter=False)
        stt_text = " ".join(s.text.strip() for s in segs).strip()
        stt_s = time.perf_counter() - t0
        print(f"[1. STT: faster-whisper base ({stt_s:.2f}s)] lang={info.language} ({info.language_probability:.2f}) -> {stt_text!r}")

        llm_out, llm_s = ask_ollama_json(stt_text, info.language, q)
        print(f"[2. LLM: Ollama qwen2.5:3b ({llm_s:.2f}s)] -> {json.dumps(llm_out, ensure_ascii=False)}")

        reply_lang = llm_out.get("reply_lang", "en")
        if reply_lang not in voices:
            reply_lang = "en"
        reply_text = llm_out.get("reply_text") or "Thank you."
        out_wav = OUT_DIR / f"llm_reply_{c.stem}.wav"
        t_tts = time.perf_counter()
        with wave.open(str(out_wav), "wb") as wf:
            voices[reply_lang].synthesize_wav(reply_text, wf)
        tts_s = time.perf_counter() - t_tts
        print(f"[3. TTS: Piper ({reply_lang}, {tts_s:.2f}s)] -> saved {out_wav.name}")
        print(f"[TOTAL TURN TIME] {stt_s + llm_s + tts_s:.2f}s")


if __name__ == "__main__":
    main()

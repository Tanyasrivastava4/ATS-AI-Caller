"""
Isolated Brain / Understanding Only benchmark using the 8 verified faster-whisper turbo
transcripts (0s STT, 0s TTS). Compares free-tier Groq cloud LLMs on:
1. Latency (seconds per turn)
2. Intent classification without brittle BUSY_PHRASES lists
3. ASR-typo-tolerant entity extraction (LPA, notice days, skills, callback time)
4. Language control (ZERO Devanagari characters when reply_lang == "en")
"""

import json
import os
import re
import time
import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

JD_CONTEXT = {
    "role": "GenAI / Python Developer",
    "company": "Intileo Technologies",
    "work_mode": "Hybrid in Noida (3 days WFO, 2 days WFH)",
    "budget_lpa": "12 to 18 LPA",
    "required_notice": "Immediate to 60 days",
    "core_skills": ["Python", "FastAPI", "LangChain", "Docker", "AWS"],
}

# Exact verified outputs from `faster-whisper turbo` (no manual text cleanup!)
TURBO_CLIPS = [
    {
        "clip": "clip1_14316.wav",
        "asr_lang": "en",
        "bot_asked": "Could you briefly tell me about your current role and the main technologies you work with?",
        "next_question": "What is your official notice period, and is it negotiable?",
        "transcript": "In my current role, I have worked with FastAPI, Stremlet, LangChain, LangGraph, HuggingPierce, Docker and AWS.",
    },
    {
        "clip": "clip2_14330.wav",
        "asr_lang": "en",
        "bot_asked": "What is your official notice period, and is it negotiable?",
        "next_question": "What is your current CTC and expected CTC in LPA?",
        "transcript": "I have 60 days of fixed notice period, not flexible.",
    },
    {
        "clip": "clip3_14350.wav",
        "asr_lang": "en",
        "bot_asked": "What is your current CTC and expected CTC in LPA?",
        "next_question": "What is your current CTC and expected CTC in LPA?",
        "transcript": "Is this a remote job or work from office?",
    },
    {
        "clip": "clip4_14413.wav",
        "asr_lang": "en",
        "bot_asked": "What is your current CTC and expected CTC in LPA?",
        "next_question": "Are you comfortable working in our Hybrid Noida setup (3 days office, 2 days WFH)?",
        "transcript": "My current CPC is 12 leg and expected is 16 leg.",
    },
    {
        "clip": "clip5_151821.wav",
        "asr_lang": "hi",
        "bot_asked": "Kya aap apna current CTC, expected CTC, aur notice period bata sakte hain?",
        "next_question": "Kya aap Noida mein Hybrid (3 din office, 2 din WFH) ke liye comfortable hain?",
        "transcript": "हां जी बताइए मेरा करेंट CTC 12 लाग है, एक्सपेक्टेड CTC 16 लाग है एन मेरा नोटिस पीरिएट 60 दिन का है, जो की नेगेशियबल है",
    },
    {
        "clip": "clip6_151840.wav",
        "asr_lang": "hi",
        "bot_asked": "Aapne production mein kaunse cloud ya DevOps tools use kiye hain?",
        "next_question": "What is your notice period?",
        "transcript": "मैंने डॉकर और EWSP पर प्रोडक्शन पर काम किया है। मैं भी थोड़ा बिजी हूँ कि आप मुझे शाम पांच बिजे तक कॉल कर सकती है।",
    },
    {
        "clip": "clip7_151853.wav",
        "asr_lang": "en",
        "bot_asked": "Hi, this is Priya from Intileo Technologies calling about the GenAI Python Developer role. Do you have 3 minutes to talk right now?",
        "next_question": "Great! Could you share your current tech stack?",
        "transcript": "Can we connect after 2pm like between 2 to 2.30?",
    },
    {
        "clip": "clip8_151901.wav",
        "asr_lang": "hi",
        "bot_asked": "Namaste, main Priya bol rahi hoon Intileo Technologies se GenAI Python Developer role ke liye. Kya aapke paas abhi 3 minute hain?",
        "next_question": "Aapka current CTC aur expected CTC kitna hai?",
        "transcript": "क्या हम चार बजे के बात कनेक कर सकते हैं?",
    },
]

SYSTEM_PROMPT = """You are Priya, a polite HR screening assistant at Intileo Technologies reading noisy ASR transcripts (EN/HI/Hinglish).
JOB: GenAI/Python Developer | Hybrid Noida (3d WFO, 2d WFH) | 12-18 LPA | Notice <=60d.

RULES:
1. Fix ASR phonetic typos silently ("Stremlet"->Streamlit, "HuggingPierce"->Hugging Face, "CPC/leg/लाग"->CTC/LPA, "EWSP"->AWS, "पीरिएट"->period, "कनेक/बात"->connect/baad).
2. Pick ONE intent: CALLBACK_REQUESTED (asks to call later/busy/gives time, even if partly answered), FAQ_QUESTION (asks about job), DECLINED, UNCLEAR, or ANSWERED.
3. Extract into extracted_info (omit nulls): skills (English names), current_ctc_lpa, expected_ctc_lpa, notice_period_days, notice_negotiable, callback_time.
4. Language: reply_lang="hi" if candidate used Hindi/Hinglish, else "en".
   - If reply_lang="en": reply_text MUST be pure English ASCII (ZERO Devanagari).
   - If reply_lang="hi": polite natural Hindi in Devanagari (keep CTC/LPA/Noida/Hybrid/WFH/PM clear).
5. reply_text (1-2 short spoken sentences for TTS, no markdown):
   - CALLBACK_REQUESTED: confirm callback time politely + goodbye.
   - FAQ_QUESTION: answer briefly from JOB + re-ask next_question.
   - ANSWERED: brief 3-5 word ack + ask next_question.

Return valid JSON only:
{"intent":"...","reply_lang":"en|hi","extracted_info":{"skills":[],"current_ctc_lpa":null,"expected_ctc_lpa":null,"notice_period_days":null,"notice_negotiable":null,"callback_time":null},"reply_text":"..."}"""

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def parse_json_payload(raw: str) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    return json.loads(cleaned)


def call_groq(client: httpx.Client, model: str, item: dict) -> dict:
    user_msg = (
        f"BOT JUST ASKED: {item['bot_asked']}\n"
        f"NEXT PLANNED QUESTION (use if ANSWERED or after answering FAQ): {item['next_question']}\n"
        f"CANDIDATE ASR TRANSCRIPT (detected language={item['asr_lang']}): {item['transcript']}"
    )
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 500,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    if "gpt-oss" in model:
        payload["reasoning_effort"] = "low"
    elif "qwen3" in model:
        payload["reasoning_effort"] = "none"

    t0 = time.perf_counter()
    resp = client.post(GROQ_URL, json=payload)
    if resp.status_code == 429:
        wait_s = float(resp.headers.get("retry-after", "3.0")) + 0.3
        time.sleep(min(wait_s, 10.0))
        t0 = time.perf_counter()
        resp = client.post(GROQ_URL, json=payload)
    elapsed = time.perf_counter() - t0
    if resp.status_code != 200:
        return {"error": f"HTTP {resp.status_code}: {resp.text[:300]}", "elapsed_s": elapsed}

    data = resp.json()
    content = data["choices"][0]["message"].get("content", "") or ""
    parsed = parse_json_payload(content)
    usage = data.get("usage", {})
    has_devanagari = bool(DEVANAGARI_RE.search(parsed.get("reply_text", "")))
    lang_leak = parsed.get("reply_lang") == "en" and has_devanagari
    return {
        "elapsed_s": round(elapsed, 3),
        "tokens": usage.get("total_tokens"),
        "lang_leak": lang_leak,
        "result": parsed,
    }


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in environment.")

    models = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    with httpx.Client(headers=headers, timeout=30.0) as client:
        for model in models:
            print("\n" + "=" * 88)
            print(f"MODEL: {model}")
            print("=" * 88)
            latencies = []
            leaks = 0
            for idx, item in enumerate(TURBO_CLIPS, 1):
                try:
                    out = call_groq(client, model, item)
                except Exception as exc:
                    print(f"[{idx}] {item['clip']} ERROR: {exc}")
                    continue

                if "error" in out:
                    print(f"[{idx}] {item['clip']} -> {out['error']} ({out['elapsed_s']:.2f}s)")
                    continue

                latencies.append(out["elapsed_s"])
                if out["lang_leak"]:
                    leaks += 1
                res = out["result"]
                ext = {k: v for k, v in (res.get("extracted_info") or {}).items() if v not in (None, [], "")}
                print(
                    f"[{idx}] {item['clip']} ({out['elapsed_s']:.2f}s | tok={out['tokens']}) "
                    f"intent={res.get('intent')} lang={res.get('reply_lang')} leak={out['lang_leak']}"
                )
                print(f"    transcript : {item['transcript']}")
                print(f"    extracted  : {ext}")
                print(f"    bot_reply  : {res.get('reply_text')}")

            if latencies:
                avg_s = sum(latencies) / len(latencies)
                print(f"\nSUMMARY ({model}): avg={avg_s:.2f}s min={min(latencies):.2f}s max={max(latencies):.2f}s lang_leaks={leaks}")


if __name__ == "__main__":
    main()

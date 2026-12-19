"""Quick benchmark helper to capture Groq whisper-large-v3 on clips 1-8 and Brain+TTS on clips 9-15."""

import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.voice_bot.voice_pipeline import GroqBrain, PiperTTS

REAL_DIR = Path("/home/intileo/Desktop/ai-caller/samples/real")
GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def main() -> None:
    api_key = os.environ["GROQ_API_KEY"]
    client = httpx.Client(headers={"Authorization": f"Bearer {api_key}"}, timeout=30.0)

    clips_1_to_8 = [
        "clip1_14316.wav",
        "clip2_14330.wav",
        "clip3_14350.wav",
        "clip4_14413.wav",
        "clip5_151821.wav",
        "clip6_151840.wav",
        "clip7_151853.wav",
        "clip8_151901.wav",
    ]

    print("=== 1. GROQ whisper-large-v3 ON CLIPS 1-8 ===")
    for fn in clips_1_to_8:
        p = REAL_DIR / fn
        t0 = time.perf_counter()
        with open(p, "rb") as f:
            r = client.post(
                GROQ_STT_URL,
                data={"model": "whisper-large-v3", "response_format": "verbose_json"},
                files={"file": (fn, f, "audio/wav")},
            )
        dt = time.perf_counter() - t0
        if r.status_code == 429:
            time.sleep(3.0)
            t0 = time.perf_counter()
            with open(p, "rb") as f:
                r = client.post(
                    GROQ_STT_URL,
                    data={"model": "whisper-large-v3", "response_format": "verbose_json"},
                    files={"file": (fn, f, "audio/wav")},
                )
            dt = time.perf_counter() - t0
        j = r.json()
        print(f"  {fn} ({dt:.2f}s) [{j.get('language')}]: {j.get('text', '').strip()}")

    print("\n=== 2. BRAIN (qwen/qwen3.8-27b) + MOUTH (Piper) ON GROQ LARGE-V3 CLIPS 9-15 ===")
    clips_9_to_15_transcripts = [
        ("clip9_145532.wav", "en", "Do you have 3 minutes to talk right now?", "Could you share your tech stack?", "Julian, I'm looking for a job change right now. Sorry."),
        ("clip10_145601.wav", "en", "What is your current CTC and expected CTC in LPA?", "What is your current CTC and expected CTC in LPA?", "Before I say my CDC, can you tell me what is the salary, must attend exact location for this role?"),
        ("clip11_145742.wav", "hi", "Have you worked with Python in production?", "Which backend languages have you used?", "नहीं मैंने पाइथन पर काम नहीं किया, मैं सेवन चार पर डबलत रहूंगा"),
        ("clip12_145902.wav", "hi", "Are you comfortable with our Hybrid Noida setup?", "What is your notice period?", "निविना में हाइब्रिक मेरे लिए ओके हैं बस मुझे फाइड ओवर क्रोमागो मिल जाए तो सही रहेगा"),
        ("clip13_145914.wav", "hi", "What is your current CTC, expected CTC, and notice period?", "Are you comfortable working in Hybrid Noida?", "कि मेरा करेंजी इसी 18 लाख परिणामेंच हो मैं कम से कम 22 लाख परिणामेंच रिस्पेट कर रहा हूं पर नोटिस परियोड पर इस डेज में मैनेज हो जाएगा"),
        ("clip14_155112.wav", "en", "Are you comfortable with Hybrid Noida?", "What is your current CTC and expected CTC?", "I am comfortable in doing work from office and work from home both. Can you just send me the GD over the mail and can you tell me the compensation provided by the company?"),
        ("clip15_155142.wav", "hi", "Are you comfortable with Hybrid Noida and relocation?", "What is your current CTC and expected CTC?", "क्या आप मुझे company का budget बता सकते हैं? मैं hybrid and work from home दोनों के लिए compatible हूँ and after selection I am able to relocate also."),
    ]

    brain = GroqBrain()
    tts = PiperTTS()
    out_dir = Path("/home/intileo/Desktop/ai-caller/samples/chart_replies")
    try:
        for fn, lang, bot_asked, next_q, text in clips_9_to_15_transcripts:
            b = brain.understand(
                transcript=text,
                detected_lang=lang,
                bot_asked=bot_asked,
                pending_questions=[next_q],
            )
            t_res = tts.synthesize(b.reply_text, b.reply_lang, out_dir / fn.replace(".wav", "_reply.wav"))
            print(f"  {fn} | Brain={b.elapsed_s:.2f}s | TTS={t_res.elapsed_s:.2f}s ({t_res.voice_name})")
            print(f"    intent={b.intent} lang={b.reply_lang} extracted={b.extracted_info}")
            print(f"    reply : {b.reply_text}")
            time.sleep(0.6)
    finally:
        brain.close()
        client.close()


if __name__ == "__main__":
    main()

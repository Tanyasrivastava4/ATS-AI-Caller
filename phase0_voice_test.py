"""Phase 0 Step 2 voice benchmark: tests Piper TTS (EN+HI), faster-whisper STT, and Ollama qwen2.5:3b on CPU."""

import os
import time
import wave
from pathlib import Path

import httpx
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from piper_tts.voice import PiperVoice

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
PIPER_DIR = BASE_DIR / "models" / "piper"
OUT_DIR = BASE_DIR / "samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tts_to_wav(voice: PiperVoice, text: str, path: Path) -> float:
    t0 = time.perf_counter()
    with wave.open(str(path), "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    return time.perf_counter() - t0


def ask_ollama(prompt: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    resp = httpx.post(
        f"{os.environ['OLLAMA_BASE_URL']}/api/generate",
        json={
            "model": os.environ["OLLAMA_MODEL"],
            "prompt": prompt,
            "stream": False,
            "keep_alive": -1,
            "options": {"temperature": 0.2, "num_predict": 60},
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip(), time.perf_counter() - t0


def run_turn(
    label: str,
    candidate_spoken_text: str,
    tts_voice: PiperVoice,
    stt_model: WhisperModel,
    system_instruction: str,
) -> None:
    print(f"\n=== {label} ===")
    cand_wav = OUT_DIR / f"cand_{label.lower()}.wav"
    reply_wav = OUT_DIR / f"reply_{label.lower()}.wav"

    # 1) Create test candidate audio clip
    gen_s = tts_to_wav(tts_voice, candidate_spoken_text, cand_wav)
    print(f"1. Test candidate audio generated ({gen_s:.2f}s) -> {cand_wav.name}")

    # 2) Speech-to-Text + auto language detection
    t0 = time.perf_counter()
    segments, info = stt_model.transcribe(str(cand_wav), beam_size=1, vad_filter=False)
    heard_text = " ".join(seg.text.strip() for seg in segments).strip()
    stt_s = time.perf_counter() - t0
    print(f"2. STT ({stt_s:.2f}s) | lang={info.language} ({info.language_probability:.2f}) -> {heard_text!r}")

    # 3) Direct LLM reasoning in detected language (no separate translation!)
    prompt = (
        f"{system_instruction}\n"
        f"Detected candidate language: {info.language}\n"
        f"Candidate said: {heard_text}\n"
        f"Reply in 1 short natural spoken sentence:"
    )
    reply_text, llm_s = ask_ollama(prompt)
    print(f"3. LLM ({llm_s:.2f}s) -> {reply_text!r}")

    # 4) Bot reply TTS
    tts_s = tts_to_wav(tts_voice, reply_text, reply_wav)
    print(f"4. TTS ({tts_s:.2f}s) -> saved {reply_wav.name}")

    total_turn_s = stt_s + llm_s + tts_s
    print(f"--> Total Live Turn Delay (STT + LLM + TTS): {total_turn_s:.2f}s")


def main() -> None:
    print("Loading Piper EN & HI voices...")
    en_voice = PiperVoice.load(PIPER_DIR / f"{os.environ['PIPER_EN_VOICE']}.onnx")
    hi_voice = PiperVoice.load(PIPER_DIR / f"{os.environ['PIPER_HI_VOICE']}.onnx")

    print("Generating pre-cached filler clips...")
    tts_to_wav(en_voice, "Okay, got it, one moment.", OUT_DIR / "filler_en.wav")
    tts_to_wav(hi_voice, "जी ठीक है, एक सेकंड।", OUT_DIR / "filler_hi.wav")

    stt_size = os.environ.get("STT_MODEL", "small")
    stt_type = os.environ.get("STT_COMPUTE_TYPE", "int8")
    print(f"Loading faster-whisper '{stt_size}' ({stt_type}) on CPU...")
    stt_model = WhisperModel(stt_size, device="cpu", compute_type=stt_type, cpu_threads=8)

    # Warm up Ollama once before measuring turn latency
    _, warm_s = ask_ollama("Say OK.")
    print(f"Ollama warmup took {warm_s:.2f}s (model now stays warm in RAM).")

    run_turn(
        label="EN",
        candidate_spoken_text="Hi, yes I am looking for a new role. My current salary is twelve lakhs and notice period is sixty days.",
        tts_voice=en_voice,
        stt_model=stt_model,
        system_instruction="You are a polite HR screening voice bot. Acknowledge the candidate's current CTC and notice period, and ask their expected CTC.",
    )

    run_turn(
        label="HI",
        candidate_spoken_text="हाँ जी, मेरी अभी सैलरी बारह लाख है और नोटिस पीरियड साठ दिन का है।",
        tts_voice=hi_voice,
        stt_model=stt_model,
        system_instruction="You are a polite HR screening voice bot. If language is 'hi', reply strictly in simple natural Devanagari Hindi only (avoid Roman English letters so Hindi TTS reads cleanly). Acknowledge salary & notice period and ask expected CTC.",
    )


if __name__ == "__main__":
    main()

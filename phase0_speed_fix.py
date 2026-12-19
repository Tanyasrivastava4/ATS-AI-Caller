"""Phase 0 Step 3 speed optimization test on CPU:
1) Compare faster-whisper 'tiny' vs 'base' (int8, cpu_threads=4) on cand_en.wav & cand_hi.wav
2) Measure qwen2.5:3b short intent-tag speed (num_predict=10) vs full-sentence generation
3) Measure pre-cached Piper question audio + instant rule extraction (Round 1 fast path)
"""

import os
import re
import time
import wave
from pathlib import Path

import httpx
from dotenv import load_dotenv
from faster_whisper import WhisperModel
from piper_tts.voice import PiperVoice

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = BASE_DIR / "samples"
PIPER_DIR = BASE_DIR / "models" / "piper"


def benchmark_stt(model_size: str, threads: int = 4) -> None:
    print(f"\n--- STT Benchmark: faster-whisper '{model_size}' (int8, threads={threads}) ---")
    t_load = time.perf_counter()
    model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=threads)
    print(f"Load time: {time.perf_counter() - t_load:.2f}s")

    for name in ("cand_en.wav", "cand_hi.wav"):
        wav_path = SAMPLES_DIR / name
        t0 = time.perf_counter()
        segments, info = model.transcribe(str(wav_path), beam_size=1, vad_filter=False)
        text = " ".join(s.text.strip() for s in segments).strip()
        dt = time.perf_counter() - t0
        print(f"  {name}: {dt:.2f}s | lang={info.language} ({info.language_probability:.2f}) -> {text!r}")


def benchmark_short_llm_tag(candidate_text: str) -> None:
    prompt = (
        "Classify candidate reply to 'What is your current CTC and notice period?' "
        "into ONE label only: ANSWERED, VAGUE, BUSY, DND, WRONG_NUMBER.\n"
        f"Reply: {candidate_text}\n"
        "Label:"
    )
    t0 = time.perf_counter()
    resp = httpx.post(
        f"{os.environ['OLLAMA_BASE_URL']}/api/generate",
        json={
            "model": os.environ["OLLAMA_MODEL"],
            "prompt": prompt,
            "stream": False,
            "keep_alive": -1,
            "options": {"temperature": 0.0, "num_predict": 8},
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    dt = time.perf_counter() - t0
    tag = resp.json().get("response", "").strip()
    print(f"  Ollama short-tag ({dt:.2f}s) -> {tag!r} (for: {candidate_text!r})")


def benchmark_fast_regex_extract(text: str) -> None:
    t0 = time.perf_counter()
    nums = re.findall(r"\d+(?:\.\d+)?", text)
    dt_ms = (time.perf_counter() - t0) * 1000
    print(f"  Instant Python rule extract ({dt_ms:.3f}ms) -> numbers={nums}")


def precache_round1_questions() -> None:
    en_voice = PiperVoice.load(PIPER_DIR / f"{os.environ['PIPER_EN_VOICE']}.onnx")
    hi_voice = PiperVoice.load(PIPER_DIR / f"{os.environ['PIPER_HI_VOICE']}.onnx")

    questions = {
        "q_expected_ctc_en.wav": (en_voice, "Thanks! What is your expected annual CTC?"),
        "q_expected_ctc_hi.wav": (hi_voice, "धन्यवाद। आपका एक्सपेक्टेड सीटीसी कितना है?"),
    }
    print("\n--- Pre-Caching Fixed Round 1 Questions (0.00s wait during live call) ---")
    for fname, (voice, text) in questions.items():
        t0 = time.perf_counter()
        out = SAMPLES_DIR / fname
        with wave.open(str(out), "wb") as wf:
            voice.synthesize_wav(text, wf)
        print(f"  Pre-cached {fname} in {time.perf_counter() - t0:.2f}s (live playback = 0.00s)")


def main() -> None:
    benchmark_stt("tiny", threads=4)
    benchmark_stt("base", threads=4)

    print("\n--- LLM Short-Tag Benchmark (num_predict=8 vs previous 21s sentence generation) ---")
    benchmark_short_llm_tag("My current salary is 12 lakhs and notice period is 60 days.")
    benchmark_short_llm_tag("अभी थोड़ा बिजी हूँ शाम को कॉल करिए")

    print("\n--- Instant Python Number Check (0ms fast-path for clear answers) ---")
    benchmark_fast_regex_extract("My current salary is 12 lakhs and notice period is 60 days.")

    precache_round1_questions()


if __name__ == "__main__":
    main()

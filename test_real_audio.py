"""Test real human WhatsApp voice clips with faster-whisper (tiny/base/small) and Round1State."""

import time
import wave
from pathlib import Path

from faster_whisper import WhisperModel
from app.voice_bot.r1_state_machine import PROMPTS, Round1State

REAL_DIR = Path(__file__).resolve().parent / "samples" / "real"


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def main() -> None:
    clips = sorted(REAL_DIR.glob("*.wav"))
    print("Real clips found:")
    for c in clips:
        print(f"  {c.name}: {wav_duration(c):.2f}s")

    transcripts_by_model: dict[str, list[tuple[str, str, str]]] = {}

    for size in ("tiny", "base", "small"):
        print(f"\n=== faster-whisper '{size}' (int8, threads=4) ===")
        t_load = time.perf_counter()
        model = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=4)
        print(f"Load time: {time.perf_counter() - t_load:.2f}s")

        rows = []
        for c in clips:
            t0 = time.perf_counter()
            segs, info = model.transcribe(str(c), beam_size=1, vad_filter=False)
            text = " ".join(s.text.strip() for s in segs).strip()
            dt = time.perf_counter() - t0
            print(f"  {c.name} ({dt:.2f}s) | lang={info.language} ({info.language_probability:.2f}) -> {text!r}")
            rows.append((c.name, info.language, text))
        transcripts_by_model[size] = rows

    print("\n=== Round1State Response Check (using 'small' transcripts) ===")
    for name, lang, text in transcripts_by_model["small"]:
        # Test against relevant step kind so we see real extraction & routing
        state_ctc = Round1State(call_id="real_test", step_idx=2)  # current_ctc (number step)
        dec_ctc = state_ctc.handle_utterance(text, detected_lang=lang)
        keys = dec_ctc.next_prompt_keys
        reply_preview = " | ".join(PROMPTS[k][state_ctc.active_language] for k in keys) if keys else "(hangup)"
        print(f"\n[{name}] STT({lang}) -> {text!r}")
        print(f"  Intent={dec_ctc.intent} | Extracted={dec_ctc.extracted_value} | ActiveLang={state_ctc.active_language}")
        print(f"  Next WAV(s)={keys} -> {reply_preview}")


if __name__ == "__main__":
    main()

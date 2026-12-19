"""STT-only comparison on all 8 real WhatsApp clips: faster-whisper 'small' vs 'turbo' (large-v3-turbo)."""

import time
import wave
from pathlib import Path
from faster_whisper import WhisperModel

REAL_DIR = Path(__file__).resolve().parent / "samples" / "real"


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def run_model(model_name: str, clips: list[Path], beam_size: int = 1) -> list[dict]:
    print(f"\n=== Loading faster-whisper '{model_name}' (int8, threads=4) ===")
    t_load = time.perf_counter()
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=4)
    print(f"Loaded in {time.perf_counter() - t_load:.2f}s")

    results = []
    for c in clips:
        t0 = time.perf_counter()
        segs, info = model.transcribe(
            str(c),
            beam_size=beam_size,
            condition_on_previous_text=False,
            vad_filter=True,
        )
        text = " ".join(s.text.strip() for s in segs).strip()
        dt = time.perf_counter() - t0
        row = {
            "clip": c.name,
            "audio_s": round(wav_duration(c), 2),
            "stt_s": round(dt, 2),
            "lang": info.language,
            "prob": round(info.language_probability, 2),
            "text": text,
        }
        results.append(row)
        print(f"  {row['clip']} ({row['audio_s']}s audio -> {row['stt_s']}s STT) [{row['lang']} {row['prob']}]: {row['text']!r}")
    return results


def main() -> None:
    clips = sorted(REAL_DIR.glob("clip*.wav"))
    print(f"Testing STT-only across {len(clips)} real WhatsApp clips...")
    small_res = run_model("small", clips, beam_size=1)
    turbo_res = run_model("turbo", clips, beam_size=2)

    print("\n================ SIDE-BY-SIDE SUMMARY ================")
    for s_row, t_row in zip(small_res, turbo_res):
        print(f"\n[{s_row['clip']}] ({s_row['audio_s']}s)")
        print(f"  small ({s_row['stt_s']}s, {s_row['lang']}): {s_row['text']}")
        print(f"  turbo ({t_row['stt_s']}s, {t_row['lang']}): {t_row['text']}")


if __name__ == "__main__":
    main()

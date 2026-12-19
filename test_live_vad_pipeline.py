"""
Step A Verification: Tests StreamingSileroVAD turn detection end-to-end without requiring interactive speaking.
Pads real human speech (clip1_14316.wav) with leading + trailing silence, feeds 32ms chunks into
detect_speech_turn_from_frames, verifies clean turn cut, then runs STT -> Brain -> Piper TTS.
"""

import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.voice_bot.live_mic import (
    FRAME_BYTES,
    SAMPLE_RATE,
    StreamingSileroVAD,
    detect_speech_turn_from_frames,
)
from app.voice_bot.voice_pipeline import GroqBrain, PiperTTS, build_stt_engine


def iter_padded_wav_frames(wav_path: Path, lead_sil_s: float = 1.0, trail_sil_s: float = 2.0):
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == SAMPLE_RATE and wf.getnchannels() == 1
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    lead = np.zeros(int(lead_sil_s * SAMPLE_RATE), dtype=np.int16)
    trail = np.zeros(int(trail_sil_s * SAMPLE_RATE), dtype=np.int16)
    combined = np.concatenate([lead, pcm, trail])
    raw = combined.tobytes()

    for pos in range(0, len(raw) - FRAME_BYTES + 1, FRAME_BYTES):
        yield raw[pos : pos + FRAME_BYTES]


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    src_clip = base_dir / "samples" / "real" / "clip1_14316.wav"
    vad_out = base_dir / "samples" / "live_vad_test" / "vad_cut_clip1.wav"
    tts_out = base_dir / "samples" / "live_vad_test" / "vad_reply_clip1.wav"

    vad = StreamingSileroVAD()
    captured = detect_speech_turn_from_frames(
        frames_iter=iter_padded_wav_frames(src_clip, lead_sil_s=1.0, trail_sil_s=2.0),
        vad=vad,
        out_wav=vad_out,
        verbose=True,
    )
    assert captured is not None, "StreamingSileroVAD failed to detect speech turn!"
    print(
        f"[PASS VAD] speech_started_at={captured.speech_started_at_s}s "
        f"| saved_dur={captured.duration_s}s | peak={captured.peak_before_norm}->{captured.peak_after_norm}"
    )

    stt = build_stt_engine("groq")
    brain = GroqBrain()
    tts = PiperTTS()
    try:
        t_stt = stt.transcribe(captured.wav_path)
        b_res = brain.understand(
            transcript=t_stt.text,
            detected_lang=t_stt.language,
            bot_asked="Could you tell me about your current role and tech stack?",
            pending_questions=["What is your current CTC and expected CTC in LPA?"],
        )
        t_tts = tts.synthesize(b_res.reply_text, b_res.reply_lang, tts_out)
        print(f"[PASS STT ({stt.model_size}, {t_stt.elapsed_s}s)]: {t_stt.text}")
        print(f"[PASS Brain ({b_res.elapsed_s}s)]: intent={b_res.intent} | extracted={b_res.extracted_info}")
        print(f"[PASS TTS ({t_tts.elapsed_s}s, {t_tts.voice_name})]: {b_res.reply_text}")
    finally:
        brain.close()
        if hasattr(stt, "close"):
            stt.close()


if __name__ == "__main__":
    main()

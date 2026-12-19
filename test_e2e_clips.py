"""
End-to-end test on real voice clips using the current active stack:
Local CPU Ears (faster-whisper turbo) -> Groq Brain (qwen/qwen3.8-27b) -> Piper Mouth (Lessac + Priyamvada).
Saves Priya's spoken .wav responses to samples/e2e_replies/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.voice_bot.voice_pipeline import GroqBrain, LocalWhisperSTT, PiperTTS

CLIPS = [
    {
        "clip": "clip14_155112.wav",
        "bot_asked": "Are you comfortable working in our Hybrid Noida setup (3 days office, 2 days WFH)?",
        "next_question": "What is your current CTC and expected CTC in LPA?",
    },
    {
        "clip": "clip15_155142.wav",
        "bot_asked": "Are you comfortable working in our Hybrid Noida setup and relocating to Noida if selected?",
        "next_question": "What is your current CTC and expected CTC in LPA?",
    },
]


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    in_dir = base_dir / "samples" / "real"
    out_dir = base_dir / "samples" / "e2e_replies"

    stt = LocalWhisperSTT()
    brain = GroqBrain()
    tts = PiperTTS()

    try:
        for item in CLIPS:
            wav_in = in_dir / item["clip"]
            stt_out = stt.transcribe(wav_in)
            brain_out = brain.understand(
                transcript=stt_out.text,
                detected_lang=stt_out.language,
                bot_asked=item["bot_asked"],
                next_question=item["next_question"],
            )
            reply_wav = out_dir / item["clip"].replace(".wav", "_priya_reply.wav")
            tts_out = tts.synthesize(brain_out.reply_text, brain_out.reply_lang, reply_wav)

            total_s = round(stt_out.elapsed_s + brain_out.elapsed_s + tts_out.elapsed_s, 2)
            print("=" * 84)
            print(f"CLIP: {item['clip']} | TOTAL TURN LATENCY: {total_s:.2f}s (STT {stt_out.elapsed_s:.2f}s + Brain {brain_out.elapsed_s:.2f}s + TTS {tts_out.elapsed_s:.2f}s)")
            print(f"  [Ears / Local {stt.model_size}] ({stt_out.language} {stt_out.language_probability}): {stt_out.text}")
            print(f"  [Brain / {brain.model}] intent={brain_out.intent} | lang={brain_out.reply_lang} | extracted={brain_out.extracted_info}")
            print(f"  [Bot Text] : {brain_out.reply_text}")
            print(f"  [Mouth / {tts_out.voice_name}] -> {tts_out.wav_path.name} ({tts_out.audio_duration_s:.2f}s audio)")
    finally:
        brain.close()


if __name__ == "__main__":
    main()

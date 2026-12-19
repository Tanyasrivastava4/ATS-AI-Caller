"""Pre-renders all Round 1 English & Hindi prompts into WAV cache for 0.00s live playback."""

from pathlib import Path
import time
import wave

from piper_tts.voice import PiperVoice
from app.config import settings
from app.voice_bot.r1_state_machine import PROMPTS, Lang


class PromptAudioCache:
    def __init__(self) -> None:
        self.cache_dir = settings.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._voices: dict[Lang, PiperVoice] | None = None

    def _load_voices(self) -> dict[Lang, PiperVoice]:
        if self._voices is None:
            self._voices = {
                "en": PiperVoice.load(settings.piper_dir / f"{settings.piper_en_voice}.onnx"),
                "hi": PiperVoice.load(settings.piper_dir / f"{settings.piper_hi_voice}.onnx"),
            }
        return self._voices

    def path_for(self, key: str, lang: Lang) -> Path:
        return self.cache_dir / f"{key}_{lang}.wav"

    def ensure_all_cached(self) -> tuple[int, float]:
        """Generate any missing prompt WAVs upfront. Returns (files_generated, seconds)."""
        t0 = time.perf_counter()
        generated = 0
        voices: dict[Lang, PiperVoice] | None = None

        for key, translations in PROMPTS.items():
            for lang, text in translations.items():
                out_path = self.path_for(key, lang)
                if not out_path.exists():
                    if voices is None:
                        voices = self._load_voices()
                    with wave.open(str(out_path), "wb") as wf:
                        voices[lang].synthesize_wav(text, wf)
                    generated += 1

        return generated, time.perf_counter() - t0

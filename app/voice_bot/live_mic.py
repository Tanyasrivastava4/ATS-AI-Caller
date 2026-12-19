"""Real-time microphone capture + streaming Silero VAD (ONNX) + speaker playback helpers."""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from typing import Iterable, Optional
import wave

from faster_whisper.vad import get_vad_model
import numpy as np

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512      # 32 ms at 16 kHz (required by Silero VAD v6)
CONTEXT_SAMPLES = 64
FRAME_BYTES = FRAME_SAMPLES * 2  # int16 mono


class StreamingSileroVAD:
    """Stateful 32ms-chunk Silero VAD using faster-whisper's bundled ONNX session (no PyTorch)."""

    def __init__(self) -> None:
        self.session = get_vad_model().session
        self.reset()

    def reset(self) -> None:
        """Reset LSTM hidden states and audio context between turns."""
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)

    def score_frame(self, pcm_int16: np.ndarray) -> float:
        """Score one 512-sample int16 frame and return speech probability in [0, 1]."""
        frame_f32 = pcm_int16.astype(np.float32) / 32768.0
        inp = np.concatenate([self.context[0], frame_f32]).reshape(1, CONTEXT_SAMPLES + FRAME_SAMPLES)
        out, self.h, self.c = self.session.run(
            None,
            {"input": inp, "h": self.h, "c": self.c},
        )
        self.context = frame_f32[-CONTEXT_SAMPLES:].reshape(1, CONTEXT_SAMPLES)
        return float(np.asarray(out).ravel()[0])


@dataclass
class CapturedTurn:
    """Captured speech turn ready for STT."""

    wav_path: Path
    duration_s: float
    speech_started_at_s: float
    peak_before_norm: int
    peak_after_norm: int


def detect_speech_turn_from_frames(
    frames_iter: Iterable[bytes],
    vad: StreamingSileroVAD,
    out_wav: str | Path,
    speech_threshold: float = 0.45,
    silence_threshold: float = 0.35,
    min_speech_frames: int = 3,
    pre_roll_frames: int = 12,
    end_silence_frames: int = 35,
    max_turn_frames: int = 780,
    no_speech_timeout_frames: int = 375,
    verbose: bool = True,
) -> Optional[CapturedTurn]:
    """
    Consume 32ms raw int16 PCM frames and stop ~1.1s after user stops speaking.
    Returns CapturedTurn or None if no speech was detected before timeout.
    """
    vad.reset()
    ring: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
    recorded: list[np.ndarray] = []

    speech_started = False
    speech_start_idx = 0
    above_count = 0
    silence_count = 0
    total_frames = 0

    for raw in frames_iter:
        if len(raw) < FRAME_BYTES:
            break
        frame = np.frombuffer(raw[:FRAME_BYTES], dtype=np.int16).copy()
        total_frames += 1
        prob = vad.score_frame(frame)

        if not speech_started:
            ring.append(frame)
            if prob >= speech_threshold:
                above_count += 1
            else:
                above_count = 0

            if above_count >= min_speech_frames:
                speech_started = True
                speech_start_idx = max(0, total_frames - len(ring))
                recorded.extend(ring)
                silence_count = 0
                if verbose:
                    print("  [Mic] Speech detected... (recording)", flush=True)
            elif total_frames >= no_speech_timeout_frames:
                return None
        else:
            recorded.append(frame)
            if prob < silence_threshold:
                silence_count += 1
            else:
                silence_count = 0

            if silence_count >= end_silence_frames or len(recorded) >= max_turn_frames:
                if verbose:
                    print("  [Mic] End of speech detected.", flush=True)
                break

    if not speech_started or len(recorded) < min_speech_frames + 4:
        return None

    samples = np.concatenate(recorded)
    peak_before = int(np.max(np.abs(samples))) if len(samples) else 0
    if 0 < peak_before < 6000:
        gain = min(8.0, 12000.0 / float(peak_before))
        samples = np.clip(samples.astype(np.float32) * gain, -32767, 32767).astype(np.int16)
    peak_after = int(np.max(np.abs(samples))) if len(samples) else 0

    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())

    return CapturedTurn(
        wav_path=out_path,
        duration_s=round(len(samples) / float(SAMPLE_RATE), 2),
        speech_started_at_s=round((speech_start_idx * FRAME_SAMPLES) / float(SAMPLE_RATE), 2),
        peak_before_norm=peak_before,
        peak_after_norm=peak_after,
    )


def _mic_command() -> list[str]:
    if shutil.which("pw-record"):
        return ["pw-record", "--rate", str(SAMPLE_RATE), "--channels", "1", "--format", "s16", "-"]
    if shutil.which("arecord"):
        return ["arecord", "-q", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw"]
    raise RuntimeError("Neither 'pw-record' nor 'arecord' was found on PATH.")


def capture_speech_turn(
    out_wav: str | Path,
    vad: StreamingSileroVAD,
    no_speech_timeout_s: float = 12.0,
    verbose: bool = True,
) -> Optional[CapturedTurn]:
    """Open laptop microphone, wait for speech + pause via Silero VAD, and save 16kHz WAV."""
    cmd = _mic_command()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None

    def _iter_frames() -> Iterable[bytes]:
        while True:
            chunk = proc.stdout.read(FRAME_BYTES)
            if not chunk or len(chunk) < FRAME_BYTES:
                break
            yield chunk

    timeout_frames = max(32, int((no_speech_timeout_s * SAMPLE_RATE) / FRAME_SAMPLES))
    try:
        return detect_speech_turn_from_frames(
            frames_iter=_iter_frames(),
            vad=vad,
            out_wav=out_wav,
            no_speech_timeout_frames=timeout_frames,
            verbose=verbose,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()


def play_wav(wav_path: str | Path) -> None:
    """Play a WAV file on the default desktop speaker/headset."""
    path_str = str(wav_path)
    if shutil.which("pw-play"):
        subprocess.run(["pw-play", path_str], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif shutil.which("aplay"):
        subprocess.run(["aplay", "-q", path_str], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

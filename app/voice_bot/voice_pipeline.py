"""End-to-end voice turn components: Local CPU STT, Groq Cloud Brain, and Piper TTS."""

from dataclasses import dataclass
import json
import re
import time
import wave
from pathlib import Path
from typing import Any

import httpx
from faster_whisper import WhisperModel
from piper_tts import PiperVoice
from piper_tts.config import SynthesisConfig

from app.config import settings

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_STT_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
STRONG_HINDI_WORDS = {
    "मैं", "मेरा", "मेरी", "मुझे", "हम", "हमारा", "हाँ", "हां", "जी", "नहीं",
    "बजे", "क्योंकि", "कर", "करते", "सकता", "सकती", "हूँ", "हूं", "है", "हैं",
    "चाहिए", "बताइए", "कितना", "कहाँ", "कब", "अभी", "थोड़ा", "बात", "कॉल",
}


def build_dynamic_stt_prompt(
    role: str = "",
    company: str = "",
    last_bot_text: str = "",
    extra_terms: list[str] | None = None,
) -> str:
    """Build dynamic STT context from active question & job context (no hardcoded city list)."""
    parts: list[str] = []
    if role or company:
        parts.append(f"HR interview for {role or 'role'} at {company or 'company'}.")
    if last_bot_text:
        parts.append(f"Question: {last_bot_text}")
    if extra_terms:
        parts.append(f"Context: {', '.join(extra_terms[:10])}")
    return " ".join(parts).strip()[:240]

DEFAULT_JOB_FACTS = """- Role: GenAI / Python Developer
- Work Mode: Hybrid in Noida (3 days Work From Office, 2 days Work From Home)
- Compensation / Budget: 12 to 18 LPA
- Notice Period Target: Immediate to 60 days
- Email JD: Yes, we will send the detailed Job Description to your email right after this call."""

BRAIN_SYSTEM_PROMPT_TEMPLATE = """You are Priya, a polite HR screening assistant reading noisy phone ASR transcripts (English, Hindi, or Hinglish).

JOB FACTS:
{job_facts}

{candidate_block}RULES:
1. Silently tolerate ASR phonetic errors ("GD"->"JD", "re-look it"->"relocate", "Stremlet"->"Streamlit", "HuggingPierce"->"Hugging Face", "CPC/leg/लाग"->"CTC/LPA", "EWSP"->"AWS", "पीरिएट"->"period", "कनेक/बात"->"connect/baad").
2. Choose ONE intent:
   - CALLBACK_REQUESTED: Candidate asks to call later / says busy / gives callback time (even if partly answered).
   - FAQ_QUESTION: Candidate asks a question about JD, email, location, hybrid/WFH, or budget/salary without fully moving on (or answers + asks questions).
   - DECLINED: Candidate refuses / not interested / wrong fit.
   - UNCLEAR: Gibberish or cannot tell what they meant.
   - ANSWERED: Candidate answered cleanly with no pending question.
3. Extract all mentioned details into extracted_info (omit/null missing fields):
   - skills: list of English skill names
   - current_ctc_lpa, expected_ctc_lpa, notice_period_days: numbers
   - notice_negotiable, work_mode_confirmed, willing_to_relocate, jd_email_requested: booleans
   - callback_time: string
4. Language rules:
   - Set reply_lang="hi" if candidate spoke Hindi/Hinglish (Devanagari or Hinglish words), else "en".
   - If reply_lang="en": reply_text MUST be 100% pure English ASCII (ZERO Devanagari characters).
   - If reply_lang="hi": write natural polite Hindi in Devanagari script so our Hindi voice pronounces smoothly (spell common English words in Devanagari: "नोएडा", "हाइब्रिड", "तीन दिन ऑफिस", "दो दिन वर्क फ्रॉम होम", "सीटीसी", "जॉब डिस्क्रिप्शन", "कम्फर्टेबल"; avoid abbreviations like "WFH" or Roman Hindi words like "din").
5. reply_text (1-2 concise spoken sentences ready for TTS, no markdown):
   - First answer ANY candidate FAQ from JOB FACTS and briefly acknowledge what they answered in this turn.
   - If intent is CALLBACK_REQUESTED or DECLINED: confirm callback time politely (or thank them) and say goodbye.
   - Otherwise, check PENDING QUESTIONS after incorporating this turn's extracted_info: ask the FIRST remaining unanswered question from PENDING QUESTIONS. If ALL pending questions are now answered, close warmly and say goodbye (do NOT invent extra questions).

Respond ONLY with valid JSON:
{"intent":"ANSWERED|FAQ_QUESTION|CALLBACK_REQUESTED|DECLINED|UNCLEAR","reply_lang":"en|hi","extracted_info":{"skills":[],"current_ctc_lpa":null,"expected_ctc_lpa":null,"notice_period_days":null,"notice_negotiable":null,"work_mode_confirmed":null,"willing_to_relocate":null,"jd_email_requested":null,"callback_time":null},"reply_text":"..."}"""


@dataclass
class TranscriptResult:
    """Result returned by Ears (STT)."""

    text: str
    language: str
    language_probability: float
    elapsed_s: float


@dataclass
class BrainResult:
    """Structured result returned by Brain (LLM)."""

    intent: str
    reply_lang: str
    extracted_info: dict[str, Any]
    reply_text: str
    elapsed_s: float
    total_tokens: int | None = None


@dataclass
class TTSResult:
    """Result returned by Mouth (TTS)."""

    wav_path: Path
    voice_name: str
    audio_duration_s: float
    elapsed_s: float


class LocalWhisperSTT:
    """CPU speech-to-text wrapper backed by faster-whisper."""

    def __init__(
        self,
        model_size: str | None = None,
        compute_type: str | None = None,
        cpu_threads: int = 4,
    ) -> None:
        self.model_size = model_size or settings.stt_model
        self.compute_type = compute_type or settings.stt_compute_type
        self.model = WhisperModel(
            self.model_size,
            device="cpu",
            compute_type=self.compute_type,
            cpu_threads=cpu_threads,
        )

    def transcribe(
        self,
        wav_path: str | Path,
        language: str | None = None,
        prompt: str | None = None,
        sticky_lang: str | None = None,
    ) -> TranscriptResult:
        """Transcribe a 16kHz mono WAV file on CPU."""
        t0 = time.perf_counter()
        segments, info = self.model.transcribe(
            str(wav_path),
            beam_size=1,
            language=language,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return TranscriptResult(
            text=text,
            language=info.language,
            language_probability=round(float(info.language_probability), 2),
            elapsed_s=round(time.perf_counter() - t0, 3),
        )


class GroqWhisperSTT:
    """Fast cloud speech-to-text via Groq whisper-large-v3 (~0.5s-0.8s/turn)."""

    def __init__(
        self,
        model: str = "whisper-large-v3",
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.model_size = model
        self.api_key = api_key or settings.groq_api_key
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is missing from environment/.env.")
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=timeout,
        )

    def close(self) -> None:
        """Close underlying HTTP client."""
        self.client.close()

    def _call_groq_stt(
        self,
        in_path: Path,
        language: str | None,
        prompt: str | None,
    ) -> tuple[dict[str, Any], float]:
        data = {"model": self.model_size, "response_format": "verbose_json"}
        if language:
            data["language"] = language
        if prompt:
            data["prompt"] = prompt

        t0 = time.perf_counter()
        with open(in_path, "rb") as fh:
            resp = self.client.post(
                GROQ_STT_URL,
                data=data,
                files={"file": (in_path.name, fh, "audio/wav")},
            )
        if resp.status_code == 429:
            wait_s = min(float(resp.headers.get("retry-after", "3.0")) + 0.3, 10.0)
            time.sleep(wait_s)
            t0 = time.perf_counter()
            with open(in_path, "rb") as fh:
                resp = self.client.post(
                    GROQ_STT_URL,
                    data=data,
                    files={"file": (in_path.name, fh, "audio/wav")},
                )
        resp.raise_for_status()
        return resp.json(), round(time.perf_counter() - t0, 3)

    def transcribe(
        self,
        wav_path: str | Path,
        language: str | None = None,
        prompt: str | None = None,
        sticky_lang: str | None = None,
    ) -> TranscriptResult:
        """
        Transcribe a 16kHz mono WAV file using Groq Audio API.
        Includes Sticky Language Short-Clip Guard when auto-detecting from English context.
        """
        in_path = Path(wav_path)
        body, elapsed = self._call_groq_stt(in_path, language=language, prompt=prompt)

        raw_lang = str(body.get("language") or "en").strip().lower()
        norm_lang = "hi" if raw_lang.startswith("hi") else ("en" if raw_lang.startswith("en") else raw_lang[:2])
        text = (body.get("text") or "").strip()

        # Solution 2: Sticky Language Guard (prevents short noisy English clips from accidentally flipping to Hindi)
        if language is None and sticky_lang == "en" and norm_lang == "hi":
            with wave.open(str(in_path), "rb") as wf:
                wav_dur = wf.getnframes() / float(wf.getframerate() or 16000)
            words = [w.strip(".,?!।") for w in text.split() if w.strip()]
            has_strong_hi = any(w in STRONG_HINDI_WORDS for w in words)
            if not has_strong_hi and (wav_dur <= 2.8 or len(words) <= 4):
                en_body, en_elapsed = self._call_groq_stt(in_path, language="en", prompt=prompt)
                en_text = (en_body.get("text") or "").strip()
                elapsed = round(elapsed + en_elapsed, 3)
                # Accept English re-check if it isn't fragmented single-letter spelling like "G-H-R"
                if en_text and not re.search(r"\b[A-Za-z]-[A-Za-z]\b", en_text):
                    text = en_text
                    norm_lang = "en"

        return TranscriptResult(
            text=text,
            language=norm_lang,
            language_probability=1.0,
            elapsed_s=elapsed,
        )


def build_stt_engine(mode: str | None = None) -> LocalWhisperSTT | GroqWhisperSTT:
    """Create STT engine from explicit mode or settings.stt_engine ('local_cpu' | 'groq')."""
    selected = (mode or settings.stt_engine or "local_cpu").strip().lower()
    if selected == "groq":
        return GroqWhisperSTT()
    return LocalWhisperSTT()


class GroqBrain:
    """Groq Cloud LLM client for ASR-tolerant HR screening understanding."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.model = model or settings.groq_llm_model
        self.api_key = api_key or settings.groq_api_key
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is missing from environment/.env.")
        self.client = httpx.Client(
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )

    def close(self) -> None:
        """Close underlying HTTP client."""
        self.client.close()

    def understand(
        self,
        transcript: str,
        detected_lang: str,
        bot_asked: str,
        next_question: str | None = None,
        already_collected: dict[str, Any] | None = None,
        pending_questions: list[str] | None = None,
        job_facts: str | None = None,
        candidate_context: str | None = None,
    ) -> BrainResult:
        """Classify intent, extract fields, and produce a TTS-ready reply."""
        collected_summary = json.dumps(already_collected or {}, ensure_ascii=False)
        if pending_questions is not None:
            pending_block = "\n".join(f"- {q}" for q in pending_questions) or "- NONE (all done, close call warmly)"
        else:
            pending_block = f"- {next_question or 'NONE (close call warmly)'}"
        cand_block = f"CANDIDATE RESUME PROFILE:\n{candidate_context}\n\n" if candidate_context else ""
        system_prompt = (
            BRAIN_SYSTEM_PROMPT_TEMPLATE
            .replace("{job_facts}", job_facts or DEFAULT_JOB_FACTS)
            .replace("{candidate_block}", cand_block)
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.1,
            "max_tokens": 500,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"ALREADY COLLECTED SO FAR: {collected_summary}\n"
                        f"BOT JUST ASKED: {bot_asked}\n"
                        f"PENDING QUESTIONS IN ORDER (pick first still unanswered after this turn):\n{pending_block}\n"
                        f"CANDIDATE ASR TRANSCRIPT (detected={detected_lang}): {transcript}"
                    ),
                },
            ],
        }
        if "qwen3" in self.model:
            payload["reasoning_effort"] = "none"
        elif "gpt-oss" in self.model:
            payload["reasoning_effort"] = "low"

        t0 = time.perf_counter()
        resp = self.client.post(GROQ_CHAT_URL, json=payload)
        if resp.status_code == 429:
            wait_s = min(float(resp.headers.get("retry-after", "3.0")) + 0.3, 10.0)
            time.sleep(wait_s)
            t0 = time.perf_counter()
            resp = self.client.post(GROQ_CHAT_URL, json=payload)
        resp.raise_for_status()
        elapsed = round(time.perf_counter() - t0, 3)

        body = resp.json()
        raw = body["choices"][0]["message"].get("content") or "{}"
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        parsed = json.loads(cleaned)

        reply_lang = parsed.get("reply_lang", "en")
        reply_text = (parsed.get("reply_text") or "").strip()
        if reply_lang == "en" and DEVANAGARI_RE.search(reply_text):
            reply_lang = "hi"

        extracted = {
            k: v
            for k, v in (parsed.get("extracted_info") or {}).items()
            if v not in (None, [], "")
        }
        return BrainResult(
            intent=parsed.get("intent", "UNCLEAR"),
            reply_lang=reply_lang,
            extracted_info=extracted,
            reply_text=reply_text,
            elapsed_s=elapsed,
            total_tokens=body.get("usage", {}).get("total_tokens"),
        )


class PiperTTS:
    """Offline CPU text-to-speech wrapper with matching female EN + HI Piper voices."""

    def __init__(
        self,
        length_scale: float | None = None,
        sentence_silence: float | None = None,
    ) -> None:
        self.voice_names = {
            "en": settings.piper_en_voice,
            "hi": settings.piper_hi_voice,
        }
        self.voices = {
            lang: PiperVoice.load(str(settings.piper_dir / f"{name}.onnx"))
            for lang, name in self.voice_names.items()
        }
        self.syn_config = SynthesisConfig(
            length_scale=length_scale if length_scale is not None else settings.tts_length_scale,
            sentence_silence=sentence_silence if sentence_silence is not None else settings.tts_sentence_silence,
        )

    def synthesize(self, text: str, lang: str, out_wav: str | Path) -> TTSResult:
        """Synthesize spoken reply text into a WAV file."""
        use_lang = "hi" if lang == "hi" else "en"
        voice = self.voices[use_lang]
        out_path = Path(out_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        with wave.open(str(out_path), "wb") as wf:
            voice.synthesize_wav(text, wf, syn_config=self.syn_config)
        elapsed = round(time.perf_counter() - t0, 3)

        with wave.open(str(out_path), "rb") as wf:
            duration_s = round(wf.getnframes() / float(wf.getframerate()), 2)

        return TTSResult(
            wav_path=out_path,
            voice_name=self.voice_names[use_lang],
            audio_duration_s=duration_s,
            elapsed_s=elapsed,
        )

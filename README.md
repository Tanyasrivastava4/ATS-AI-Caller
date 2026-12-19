# AI Candidate Voice Caller (`ats-voice-caller`)

Bilingual (**English + Hindi / Hinglish**) AI Outbound Candidate Screening Voice Bot with live Silero VAD microphone support, Groq/Whisper STT, LLM interview orchestration, offline Piper TTS, Qdrant resume gap analysis, and PostgreSQL persistence.

---

## What's Implemented

- **Voice Pipeline ([`app/voice_bot/voice_pipeline.py`](app/voice_bot/voice_pipeline.py)):**
  - **Ears (STT):** Supports both offline CPU STT (`faster-whisper turbo`) and fast Cloud STT (`Groq whisper-large-v3`, `~0.5s–0.8s`).
  - **Brain (LLM):** Groq `qwen/qwen3.8-27b` (`~0.3s–0.7s`) with automatic tolerance for noisy phone ASR transcripts and strict JSON output.
  - **Mouth (TTS):** Offline CPU Piper with matching female voices (`en_US-lessac-medium` for English and `hi_IN-priyamvada-medium` for Hindi/Hinglish) plus configurable natural pacing (`TTS_LENGTH_SCALE=1.15`, `TTS_SENTENCE_SILENCE=0.25`).
- **Mode #1 Dynamic Q&A Orchestrator ([`app/voice_bot/dynamic_qa.py`](app/voice_bot/dynamic_qa.py)):**
  - Runs user-provided custom question lists (no hardcoded questions) stored in PostgreSQL `screening_templates`.
  - Starts with **Candidate Name Confirmation** (handles confirmed identity, wrong person/number, callback request, or declined calls).
  - Answers candidate **counter-questions** strictly from configured job facts and returns to the active question without burning a retry.
  - Probes vague or **incomplete answers** up to `max_retries`, then cleanly marks them incomplete and advances to the next question.
  - Saves per-question outcomes, transcripts, and fit scores in PostgreSQL (`call_sessions` & `call_turns`).
- **Live Interactive Microphone Call ([`app/voice_bot/live_mic.py`](app/voice_bot/live_mic.py), [`live_mic_call.py`](live_mic_call.py)):**
  - Uses streaming Silero VAD ONNX (`32ms` frames, no PyTorch required) via PipeWire/ALSA to detect when a candidate starts and finishes speaking (`~1.1s` pause) and plays Priya's replies through speakers.
- **Pre-Call Qdrant Loader & Gap Planner ([`app/voice_bot/context_loader.py`](app/voice_bot/context_loader.py), [`app/voice_bot/pre_call_planner.py`](app/voice_bot/pre_call_planner.py)):**
  - Loads candidate resumes directly from Qdrant (`resumes` collection), normalizes single or multiple Indian phone numbers to `+91` E.164 format, identifies JD skill and experience gaps, and stores pre-call context snapshots in Postgres.
- **Infrastructure & Persistence ([`docker-compose.yml`](docker-compose.yml), [`app/db/init_db.py`](app/db/init_db.py)):**
  - PostgreSQL (`5` tables: `screening_templates`, `call_campaigns`, `call_sessions`, `call_turns`, `blocked_contacts`), Redis, and MinIO object storage.
  - Full 15-clip real voice benchmark results documented in [`COMPLETE_15_CLIP_BENCHMARK_CHART.md`](COMPLETE_15_CLIP_BENCHMARK_CHART.md).

---

## Project Structure

```text
ai-caller/
├── app/
│   ├── config.py
│   ├── db/init_db.py                   # PostgreSQL schema & session helpers
│   └── voice_bot/
│       ├── audio_cache.py              # Pre-cached Piper prompt generator
│       ├── call_orchestrator.py        # Slot-aware R1 multi-turn orchestrator
│       ├── context_loader.py           # Qdrant candidate loader & phone normalizer
│       ├── dynamic_qa.py               # Mode #1 Dynamic Q&A + Name Confirmation
│       ├── live_mic.py                 # Streaming Silero VAD + mic/speaker I/O
│       ├── pre_call_planner.py         # Resume-vs-JD skill gap planner
│       ├── r1_state_machine.py         # Fast-path deterministic state machine
│       └── voice_pipeline.py           # STT, GroqBrain, and PiperTTS wrappers
├── docker-compose.yml                  # PostgreSQL, Redis, MinIO containers
├── live_mic_call.py                    # Interactive live microphone CLI
├── run_multiturn_call.py               # Multi-turn recorded audio E2E demo
├── test_dynamic_qa_mode1.py            # Mode #1 verification tests
├── test_live_vad_pipeline.py           # Streaming Silero VAD + STT/LLM/TTS test
├── test_phase1_5_loader.py             # Live Qdrant pre-call loader test
├── COMPLETE_15_CLIP_BENCHMARK_CHART.md # 15-clip STT/LLM/TTS benchmark matrix
└── requirements-phase0.txt
```

---

## Quick Setup & Run

### 1. Start Infrastructure (PostgreSQL, Redis, MinIO)
```bash
docker compose up -d
```

### 2. Configure Environment
Copy `.env.example` to `.env` and export your Groq API key (`GROQ_API_KEY`):
```bash
cp .env.example .env
export GROQ_API_KEY="your_groq_api_key"
```

### 3. Run Live Microphone Calls (`live_mic_call.py`)
```bash
# Enter custom questions interactively and talk live (~1.5s turn latency)
./.venv/bin/python live_mic_call.py --stt groq --custom-qa

# Reload a saved custom question template from PostgreSQL
./.venv/bin/python live_mic_call.py --stt groq --template-id tpl_dynamic_custom

# Load questions from a JSON file
./.venv/bin/python live_mic_call.py --stt groq --questions-file questions.json --candidate "Rahul Verma"

# Load a real candidate profile & skill gaps from Qdrant
./.venv/bin/python live_mic_call.py --stt groq --resume-id 399
```

### 4. Run Automated Verification Tests
```bash
./.venv/bin/python test_dynamic_qa_mode1.py
./.venv/bin/python test_live_vad_pipeline.py
./.venv/bin/python test_phase1_5_loader.py
```

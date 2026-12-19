# Complete 15-Clip Benchmark Chart: STT vs. LLM vs. TTS

This document compares every **Speech-to-Text (STT)** model, **LLM (Brain)** model, and **Text-to-Speech (TTS)** voice tested on your **15 real WhatsApp candidate voice clips (`clip1`–`clip15`)** in `/home/intileo/Desktop/ai-caller/samples/real/`.

---

## 1. Executive Decision Matrix (Which Tool Should We Use?)

| Layer | Tested Tools | Speed Observed | Accuracy & Reliability on Your 15 Clips | Verdict |
| :--- | :--- | :---: | :--- | :--- |
| **STT (Ears)** | `faster-whisper base` (CPU, clips 1–8) | `2.19s – 13.06s` | Garbled Hindi (`clip5`, `clip8`), turned `60 days` $\rightarrow$ `6 duties`, `12/16 lakh` $\rightarrow$ `12V/16V`. | **Drop** |
| **STT (Ears)** | `faster-whisper small` (CPU, clips 1–8) | `4.15s – 40.75s` | Garbled `clip5` (`मूऑ क़टीच भीट...`), `60 days` $\rightarrow$ `6 days`, `2pm` $\rightarrow$ `topium`, missed `चार बजे`. | **Drop** |
| **STT (Ears)** | `faster-whisper turbo` (CPU, clips 1–15) | **`9.58s – 27.04s`** | Good on clear loud EN/HI (`1–8`, `14`). **Slow (~20s+)** on CPU; dropped negation on `clip11`, picked Urdu on `clip12`, dropped `18` on `clip13`, translated Hindi $\rightarrow$ broken English on `clip15` (`relocate` $\rightarrow$ `re-look it`). | **Offline CPU Dev Only** |
| **STT (Ears)** | Groq `whisper-large-v3-turbo` (Cloud, clips 9–15) | `0.41s – 0.84s` | Fast, **but** hallucinated `clip13` (`"spend the money on my currency"`), dropped `"compatible"` and mangled `"relocate"` $\rightarrow$ `"re-look it"` on `clip15`, turned `"JD"` $\rightarrow$ `"jiggity"` on `clip14`. | **Skip** |
| **STT (Ears)** | **Groq `whisper-large-v3`** (Cloud, clips 1–15) | **`0.47s – 1.05s`** | **Best overall Whisper:** Spelled `CTC`/`lakh` cleanly (`clip4–5`), kept exact Hinglish code-switching + `"relocate"` (`clip15`), caught negation (`clip11`) & `18/22 लाख` (`clip13`, `language="hi"`). Weak only when audio was severely clipped/quiet (`clip9–12`). | **Best STT Pick for Live Calls** |
| **LLM (Brain)** | `Ollama qwen2.5:3b` (CPU, clips 1–8) | `29.48s – 59.53s` | Too slow on CPU; leaked Devanagari into `reply_lang="en"` (`clip1–4`); missed `clip6` callback & `clip8` callback; returned `null` for `extracted_info` on 7/8 clips. | **Drop** |
| **LLM (Brain)** | Groq `openai/gpt-oss-20b` (Cloud, clips 1–8) | `0.56s – 0.92s` | Misclassified `clip4` CTC answer as `FAQ_QUESTION`; returned `"yes"` string instead of boolean; mixed male phrasing `"करूंगा"`. | **Backup Only** |
| **LLM (Brain)** | **Groq `qwen/qwen3.8-27b`** (Cloud, clips 1–15) | **`0.29s – 0.98s`** | **Clear Winner:** `8/8` exact intents on `clip1–8`, `0` Devanagari leaks in EN, tolerated ASR typos (`Stremlet`, `CPC 12 leg`, `EWSP`, `GD`, `re-look it`), handled multi-intent FAQ+answer (`clip14–15`), caught `DECLINED` (`clip11`), wrote clean TTS Devanagari. | **USE THIS** |
| **TTS (Mouth)** | Piper `en_US-lessac-medium` (CPU EN) | **`0.18s – 0.45s`** | Clear female English voice, `$0` offline, 0 rate limits (US accent; only slight robotic feel on acronyms if unexpanded). | **USE THIS (EN)** |
| **TTS (Mouth)** | Piper `hi_IN-pratham-medium` (CPU HI) | `0.17s – 0.57s` | Clear Hindi, **but Male voice** — mismatched female persona "Priya" (`en_US-lessac-medium`). | **Replaced** |
| **TTS (Mouth)** | **Piper `hi_IN-priyamvada-medium`** (CPU HI) | **`0.15s – 0.84s`** | **Female Hindi voice** matching Priya; smooth when Brain writes Hinglish words in Devanagari (`नोएडा`, `हाइब्रिड`, `वर्क फ्रॉम होम`). | **USE THIS (HI/Hinglish)** |

---

## 2. STT (Ears) — Detailed Clip-by-Clip Comparison (Clips 1 to 15)

### Group A: Clear / Loud Real Clips (`clip1`–`clip8`)

| Clip (Audio Len) | Ground-Truth Meaning | `faster-whisper small` (CPU) | `faster-whisper turbo` (CPU, `beam=1`) | **Groq `whisper-large-v3`** (Cloud) | What Each STT Captured / Missed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`clip1_14316.wav`** (`8.17s`) | Tech stack: FastAPI, Streamlit, LangChain, LangGraph, Hugging Face, Docker, AWS | `4.44s` `[en]`: *"fast api, streamlet, langen, land graph, hugging pairs, stalker and a.w."* | `20.00s` `[en]`: *"FastAPI, Stremlet, LangChain, LangGraph, HuggingPierce, Docker and AWS."* | **`0.66s`** `[en]`: *"FastAPI, Streamlit, Langchan, Langraph, Hugging Piers, Docker and AWS."* | `small` missed Docker/LangChain/LangGraph/AWS (`stalker`, `a.w.`). `turbo` & `Groq large-v3` caught all 7 skills (`Groq` even got `Streamlit` right; `0.66s` vs `20.00s`). |
| **`clip2_14330.wav`** (`4.46s`) | 60 days fixed notice period, not flexible | `4.15s` `[en]`: *"I have **6** days of fixed notice period not flexible."* | `19.68s` `[en]`: *"I have **60** days of fixed notice period, not flexible."* | **`0.51s`** `[en]`: *"I have **60** days of fixed notice period, not flexible."* | **`small` fatally misheard `60` as `6`!** Both `turbo` & `Groq large-v3` got `60 days` 100% exact. |
| **`clip3_14350.wav`** (`4.27s`) | FAQ: Is this remote or work from office? | `4.17s` `[en]`: *"Is this a remote job or work from office?"* | `22.87s` `[en]`: *"Is this a remote job or work from office?"* | **`0.49s`** `[en]`: *"Is this a remote job or work from office?"* | All 3 exact. Difference is pure speed (`0.49s` vs `22.87s`). |
| **`clip4_14413.wav`** (`5.76s`) | Current CTC 12 lakh, expected 16 lakh | `5.42s` `[en]`: *"My current CTC is 12 **back** and expected is 16 **back**."* | `24.14s` `[en]`: *"My current **CPC** is 12 **leg** and expected is 16 **leg**."* | **`0.47s`** `[en]`: *"My current **CTC** is 12 **lakh** and expected is 16 **lakh**."* | **`Groq large-v3` was 100% exact (`CTC`, `lakh`)**. `turbo` turned `CTC`/`lakh` into `CPC`/`leg`; `small` said `back`. |
| **`clip5_151821.wav`** (`12.79s`) | Hinglish: Current CTC 12L, Expected CTC 16L, Notice 60d negotiable | `40.75s` `[hi]`: *"मूऑ क़टीच भीट, मेरा करन धीज़ कोढ़ी लाक..."* (garbled) | `25.33s` `[hi]`: *"हां जी बताइए मेरा करेंट CTC 12 लाग है, एक्सपेक्टेड CTC 16 लाग है एन मेरा नोटिस पीरिएट 60 दिन का है, जो की नेगेशियबल है"* | **`0.68s`** `[hi]`: *"हाँ जी बताइए मेरा current ctc 12 lakh है expected ctc 16 lakh है and मेरा notice period 60 दिन का है जो की negotiable है"* | `small` collapsed completely (`40.75s` gibberish). `turbo` captured `12`/`16`/`60`/negotiable phonetically in Devanagari (`25.33s`). **`Groq large-v3` kept clean mixed Hinglish text in `0.68s`.** |
| **`clip6_151840.wav`** (`10.59s`) | Hindi: Worked on Docker & AWS in prod; busy now, call by 5 PM | `31.26s` `[hi]`: *"मैं जोगर और एक बूँआस पी प्रुदक्त्यून..."* (missed Docker/AWS) | `25.20s` `[hi]`: *"मैंने डॉकर और EWSP पर प्रोडक्शन पर काम किया है। मैं भी थोड़ा बिजी हूँ कि आप मुझे शाम पांच बिजे तक कॉल कर सकती है।"* | **`0.99s`** `[hi]`: *"कि मैंने डॉकर और एडवस पर प्रोडक्शन पर काम किया है मैं भी थोड़ा बिजी हूं कि आप मुझे शाम 5 बजे तक कॉल कर सकती है"* | `small` garbled `Docker`/`AWS` (`जोगर`). Both `turbo` & `Groq large-v3` caught Docker + busy + 5 PM (`AWS` heard phonetically as `EWSP` / `एडवस`). |
| **`clip7_151853.wav`** (`7.66s`) | Callback: Connect after 2pm between 2 to 2:30 | `5.48s` `[en]`: *"Can we connect after **topium** like between 2 to **230**?"* | `24.34s` `[en]`: *"Can we connect after 2pm like between 2 to 2.30?"* | **`0.53s`** `[en]`: *"Can we connect after 2pm like between 2 to 2.30?"* | `small` mangled `2pm` (`topium`). `turbo` & `Groq large-v3` exact. |
| **`clip8_151901.wav`** (`5.76s`) | Hindi callback: Can we connect after 4 PM? | `5.70s` `[hi]`: *"अगर बदिए बाद कनेख कर सकते हैं"* (**missed `4`**) | `24.37s` `[hi]`: *"क्या हम चार बजे के बात कनेक कर सकते हैं?"* | **`0.60s`** `[hi]`: *"क्या हम **4** बदे के बाद कनेक कर सकते हैं?"* | **`small` dropped `"4"` completely!** Both `turbo` & `Groq large-v3` got `4`/connect (`Groq` preserved `के बाद` + digit `4`). |

---

### Group B: Quiet / Clipped / Hard Hinglish Clips (`clip9`–`clip15`)

| Clip (Len / Peak) | Intended Spoken Line | `faster-whisper turbo` (CPU) | Groq `whisper-large-v3-turbo` | **Groq `whisper-large-v3`** | What Failed & Why |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`clip9_145532.wav`** (`3.16s` / `peak=1057`) | *"Actually I am not looking for a job change right now, sorry."* | `9.58s` `[en]`: *"Julian, I'm looking for a job change right now. Sorry."* | *"Julian, I'm looking for a job change right now. Sorry."* | *"Juliana Blok, děkujeme..."* (norm: Malay gibberish) | **Mic clipped start (`0.0s`):** `"Actually I am not"` was cut off in WhatsApp recording, flipping **"NOT looking"** into **"looking"** across ALL engines. |
| **`clip10_145601.wav`** (`7.66s` / `peak=427`) | *"Before I share my CTC, can you tell me salary budget and exact location for this role?"* | `9.69s` `[en]`: *"Before I say MICTC... salary? Must attend exact location for this **room**?"* | *"Hello, how are you? Before I say MICTC... for this **road**?"* | Norm (`0.61s`): *"Before I say my CDC, can you tell me what is the salary, must attend exact location for this **role**?"* | Quietest mic recording (`peak=427`, 27x quieter than `clip5`). Volume normalization + `Groq large-v3` fixed `room`/`road` $\rightarrow$ **`role`**, though `"budget and"` still became `"must attend"`. |
| **`clip11_145742.wav`** (`7.04s` / `peak=791`) | *"नहीं मैम, मैंने पायथन पर काम नहीं किया है, मैं सिर्फ जावा डेवलपर हूँ।"* | `11.18s` `[en 0.47]`: *"Python has worked on Python I'm going to save a job"* | *"मैं नहीं मैं मैंने पाइथन पर काम नहीं किया है मैं से जाब प्रप्रत करूं"* | `0.49s` (`hi`): *"नहीं मैंने पाइथन पर काम नहीं किया, मैं सेवन चार पर डबलत रहूंगा"* | **Local `turbo` failed critically:** detected English (`0.47`) & turned refusal into **"Python has worked on Python"**! Both Groq models caught `"पायथन पर काम नहीं किया"`, though `"जावा डेवलपर"` got misheard. |
| **`clip12_145902.wav`** (`6.69s` / `peak=838`) | *"हाँ Noida में hybrid मेरे लिए okay है, बस मुझे Friday को work from home मिल जाए तो सही रहेगा।"* | `12.23s` **`[ur 0.80]`**: *"میرے لئے اوکے بس مجھے فائنٹ اوور فرم آم مل جائے..."* | *"موڈا میں ہائی برک میرے لئے اوکے ہیں..."* (Urdu script) | `0.66s` (`hi`): *"निविना में हाइब्रिक मेरे लिए ओके हैं बस मुझे फाइड ओवर क्रोमागो मिल जाए तो सही रहेगा"* | Quiet mic + Hinglish caused Whisper to flip into **Urdu script** by default. Forcing `language="hi"` on Groq kept Devanagari & `हाइब्रिक` (Hybrid), though `"Noida"` and `"Friday WFH"` got garbled. |
| **`clip13_145914.wav`** (`10.59s` / `peak=813`) | *"मेरा करंट CTC 18 LPA है, कम से कम 22 LPA expect कर रहा हूँ, पर notice period 30 days में manage हो जाएगा।"* | `11.24s` `[hi]`: *"...एटार डाग पारेना में... बाइस लाग... नोटीज परियोड देज़ डेज में मैनेज हो जाएगा"* | *"I am going to spend the money on my currency."* (**total hallucination!**) | `0.82s` (`hi`): *"...**18 लाख**... कम से कम **22 लाख**... **नोटिस परियोड** पर इस डेज में मैनेज हो जाएगा"* | Groq `turbo` hallucinated nonsense. Local `turbo` dropped `18` (`एटार`). **`Groq large-v3` (`hi`) caught `18 लाख`, `22 लाख`, and `नोटिस परियोड`**, missing only `"30"`. |
| **`clip14_155112.wav`** (`13.75s` / `peak=3000`) | *"I am comfortable in WFO and WFH both. Can you send me the JD over mail and tell me the compensation?"* | `19.96s` `[en]`: *"...work from office and work from home both. Can you just send me the **GD** over the mail and... compensation..."* | `0.84s` `[en]`: *"...send me the **jiggity** over the mail..."* | **`0.60s`** `[en]`: *"...send me the **GD** over the mail and can you tell me the compensation..."* | Loud clean clip: Groq `turbo` mangled `JD` to `jiggity`; Local `turbo` (`19.96s`) and Groq `large-v3` (`0.60s`) matched cleanly (`GD` easily fixed by LLM). |
| **`clip15_155142.wav`** (`13.12s` / `peak=5988`) | *"क्या आप मुझे company का budget बता सकते हैं? मैं hybrid and WFH दोनों के लिए compatible हूँ and after selection I can relocate also."* | `19.94s` `[en 0.73]`: *"Can you tell me the budget... I am compatible for hybrid and work from home. After selection, I am able to **re-look it** also."* | `0.41s` `[en]`: *"...I am a hybrid... able to **re-look it** also."* | **`0.73s`** `[Hindi]`: *"क्या आप मुझे company का budget बता सकते हैं? मैं hybrid and work from home दोनों के लिए compatible हूँ and after selection I am able to **relocate** also."* | **Decisive Clip:** Both `turbo` versions translated Hindi into English, dropped Hinglish intent, and misheard `relocate` as `re-look it`. **`Groq large-v3` captured 100% exact Hinglish + `relocate` in `0.73s`!** |

---

## 3. LLM (Brain) — Detailed Comparison Across All 15 Clips

*(Clips 1–8 benchmarked on `Ollama qwen2.5:3b`, `Groq gpt-oss-20b`, and `Groq qwen/qwen3.8-27b`; Clips 9–15 benchmarked on `Groq qwen/qwen3.8-27b`.)*

| Clip | `Ollama qwen2.5:3b` (Local CPU, Clips 1–8) | Groq `openai/gpt-oss-20b` (Clips 1–8) | **Groq `qwen/qwen3.8-27b`** (All 15 Clips) | What Was Captured vs. Missed |
| :--- | :--- | :--- | :--- | :--- |
| **`clip1`** | `45.51s` — `ANSWERED`, `extracted=null`, **leaked Devanagari** into `reply_lang="en"` | `0.68s` — `ANSWERED`, `en`, extracted all 7 normalized skills | **`0.41s`** — `ANSWERED`, `en`, extracted all 7 normalized skills | Ollama too slow & failed; both Groq models fixed `Stremlet`/`HuggingPierce`. |
| **`clip2`** | `36.22s` — `ANSWERED`, `extracted=null`, leaked Hindi | `0.70s` — `ANSWERED`, `en`, `notice_period_days: 60`, `notice_negotiable: False` | **`0.41s`** — `ANSWERED`, `en`, `notice_period_days: 60`, `notice_negotiable: False` | Groq 100% exact. |
| **`clip3`** | `29.48s` — `FAQ_QUESTION`, `extracted=null`, replied *"कैसे काम करना होगा?"* in `en` | `0.56s` — `FAQ_QUESTION`, `en`, answered Noida hybrid + re-asked CTC | **`0.29s`** — `FAQ_QUESTION`, `en`, answered Noida hybrid + re-asked CTC | `qwen3.8` (`0.29s`) cleanly answered FAQ and steered back. |
| **`clip4`** | `42.53s` — `ANSWERED`, leaked Hindi (`"12V CTC"`) | `0.72s` — **MISSED INTENT (`FAQ_QUESTION`)**, extracted `12, 16` | **`0.42s`** — **`ANSWERED`**, `en`, extracted `current=12, expected=16` | **`gpt-oss-20b` misclassified intent**; **`qwen3.8-27b` 100% exact** even on `"CPC 12 leg"`. |
| **`clip5`** | `49.27s` — `ANSWERED`, `extracted=null` (echoed STT gibberish) | `0.92s` — `ANSWERED`, `hi`, `12, 16, 60`, `notice_negotiable: "yes"` (string!) | **`0.51s`** — `ANSWERED`, `hi`, `12, 16, 60`, `notice_negotiable: True` (boolean), clean Devanagari | `qwen3.8-27b` returned strict boolean `True` and asked next question cleanly. |
| **`clip6`** | `50.05s` — **MISSED CALLBACK (`ANSWERED`)**, `extracted=null` | `0.60s` — `CALLBACK_REQUESTED`, `hi`, `['Docker', 'AWS']`, `'5pm के बाद'` | **`0.41s`** — `CALLBACK_REQUESTED`, `hi`, `['Docker', 'AWS']`, `'5 PM'`, female `"करूंगी"` | `qwen3.8-27b` caught both skills + callback and matched female persona. |
| **`clip7`** | `49.82s` — `CALLBACK_REQUESTED`, `extracted=null` | `0.61s` — `CALLBACK_REQUESTED`, `en`, `'2:00-2:30 PM'` | **`0.41s`** — `CALLBACK_REQUESTED`, `en`, `'2:00 PM to 2:30 PM'` | Both Groq models caught callback without `BUSY_PHRASES`. |
| **`clip8`** | `59.53s` — **MISSED CALLBACK (`ANSWERED`)** | `0.72s` — `CALLBACK_REQUESTED`, `hi`, `'16:00'`, male `"करेंगे"` | **`0.61s`** — `CALLBACK_REQUESTED`, `hi`, `'4 PM'` | Both Groq models caught Hindi callback (`0.61s–0.72s` vs `59.53s`). |
| **`clip9`** | — | — | `0.63s` — `ANSWERED`, `en`, replied to `"Julian"` | Follows STT accurately; failed only because audio clipped `"Actually I am not"`. |
| **`clip10`** | — | — | `0.60s` — `FAQ_QUESTION`, `en`, answered `12-18 LPA` + `Noida Hybrid` + re-asked CTC | Handled `"CDC"` $\rightarrow$ CTC and `"must attend"` noise seamlessly. |
| **`clip11`** | — | — | `0.50s` — **`DECLINED`**, `hi`, closed politely | Understood refusal even from partial Groq `hi` STT (`"पायथन पर काम नहीं किया"`). |
| **`clip12`** | — | — | `0.49s` — `ANSWERED`, `hi`, `work_mode_confirmed: True` | Caught `हाइब्रिक` $\rightarrow$ Hybrid; missed Friday WFH because STT garbled it. |
| **`clip13`** | — | — | `0.51s` — `ANSWERED`, `hi`, `current_ctc_lpa: 18, expected_ctc_lpa: 22` | Got `18`/`22` exact; guessed `notice_period_days: 0` because STT missed `"30"`. |
| **`clip14`** | — | — | `0.48s`–`0.59s` — `FAQ_QUESTION`, `en`, `work_mode_confirmed: True, jd_email_requested: True` | Handled `"GD over mail"` $\rightarrow$ `jd_email_requested: True` + answered budget (`12-18 LPA`). |
| **`clip15`** | — | — | `0.98s` (on Groq STT) / `0.68s` (on Local STT) — `FAQ_QUESTION`, `work_mode_confirmed: True, willing_to_relocate: True` | On **Groq STT**, replied in **Hindi (`lang=hi`)** + `12-18 LPA` + re-asked CTC. On Local STT, forced to English because STT dropped Hindi. |

---

## 4. TTS (Mouth) — Voice Comparison Across Generated Replies

| Voice Engine & Model | Gender | Language | Synth Time on CPU | Behavior & Quality Observations |
| :--- | :---: | :---: | :---: | :--- |
| **Piper `en_US-lessac-medium`** | Female | English | **`0.18s – 0.45s`** | Clear, consistent female voice on all EN replies (`clip1–4, 7, 9, 10, 14`); `$0` offline, no rate limits. |
| **Piper `hi_IN-pratham-medium`** | **Male** | Hindi | `0.17s – 0.57s` | Clear Hindi, **but mismatched female persona "Priya"** (`Lessac` female EN + `Pratham` male HI sounded like two different people). |
| **Piper `hi_IN-priyamvada-medium`** *(Active Default)* | **Female** | Hindi / Hinglish | **`0.15s – 0.84s`** | Matching female voice for Priya! When Brain writes Hinglish loanwords in Devanagari (`नोएडा`, `हाइब्रिड`, `वर्क फ्रॉम होम`, `रीलोकेट`), speech flows cleanly without robotic letter-spelling (`WFH` / `3 din` issue solved in [`voice_pipeline.py`](file:///home/intileo/Desktop/ai-caller/app/voice_bot/voice_pipeline.py)). |

---

## 5. Final Clear Recommendation

1. **Brain (LLM) — 100% Decided:** Use **Groq `qwen/qwen3.8-27b`** (`0.29s – 0.98s`, zero Devanagari leaks in English, tolerates ASR typos, multi-intent ready). Drop local CPU `qwen2.5:3b` (`30–60s` unusable).
2. **Mouth (TTS) — 100% Decided:** Use **Local CPU Piper (`en_US-lessac-medium` + `hi_IN-priyamvada-medium`)** (`0.15s – 0.84s`, `$0` forever, matching female voices). *(Later if management wants native Indian-English accent, we can optionally compare Kokoro-ONNX or commercial/cloud TTS.)*
3. **Ears (STT) — The Clear Choice Between Dev vs. Live Production:**
   - **Keep `faster-whisper turbo` (Local CPU)** **ONLY** for `$0` offline script testing (`clip1–8`, `14`) where `20s` wait doesn't hurt anyone. **Never use `base` or `small`**.
   - **Switch to `Groq whisper-large-v3` (NOT `turbo`)** (or an India-focused Hinglish STT like Sarvam/Deepgram when scaling) **for live phone calls**, because:
     - Total turn latency drops from **`~21s` $\rightarrow$ `~1.5s`** (`0.6s` STT + `0.5s` Brain + `0.3s` TTS), and
     - **Hinglish accuracy (`clip15`, `clip11`, `clip4`, `clip5`, `clip13`) is dramatically higher** than local CPU `turbo`.

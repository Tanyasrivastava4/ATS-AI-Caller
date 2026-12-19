"""Fast-path Round 1 Screening State Machine (0.2ms rule engine, zero live LLM lag).

Implements:
- Phase 0: Consent + Carrier switch-off / Wrong number / Opt-out / Callback guard
- Phase 1: Open Discovery (motivation / current role, max 1 turn)
- Phase 2: Hybrid HR Q&A + 1 smart follow-up (current_ctc, expected_ctc, notice_period, location)
- Phase 3: Pre-planned Resume/JD Gap check + Closing
"""

from dataclasses import dataclass, field
import re
from typing import Literal

Lang = Literal["en", "hi"]

# Spoken prompts in English & Devanagari Hindi (for clean Piper hi_IN pronunciation)
PROMPTS: dict[str, dict[Lang, str]] = {
    "greeting": {
        "en": "Hi, this is an automated recruiting assistant calling from Intileo. This call is recorded for hiring screening. Is now a good 3 minutes to talk?",
        "hi": "नमस्ते, मैं इंटिलियो से ऑटोमेटेड रिक्रूटिंग असिस्टेंट बोल रही हूँ। यह कॉल स्क्रीनिंग के लिए रिकॉर्ड की जा रही है। क्या अभी बात करने के लिए तीन मिनट का समय है?",
    },
    "discovery": {
        "en": "Great! To start, could you briefly tell me about your current role and what you are looking for next?",
        "hi": "बहुत बढ़िया। शुरुआत के लिए, कृपया संक्षेप में बताइए कि आप अभी किस रोल पर काम कर रहे हैं और आगे क्या देख रहे हैं?",
    },
    "q_current_ctc": {
        "en": "Got it. What is your current annual CTC in lakhs?",
        "hi": "जी ठीक है। अभी आपका करंट सालाना सीटीसी कितने लाख है?",
    },
    "q_expected_ctc": {
        "en": "Thanks! And what is your expected annual CTC?",
        "hi": "धन्यवाद। और आपका एक्सपेक्टेड सालाना सीटीसी कितना है?",
    },
    "q_notice_period": {
        "en": "Noted. How many days is your official notice period, and is it negotiable?",
        "hi": "ठीक है। आपका ऑफिशियल नोटिस पीरियड कितने दिन का है, और क्या वह कम हो सकता है?",
    },
    "q_location": {
        "en": "Understood. Are you comfortable working in a hybrid setup at our office location?",
        "hi": "समझ गया। क्या आप ऑफिस लोकेशन पर हाइब्रिड मोड में काम करने के लिए कम्फर्टेबल हैं?",
    },
    "q_gap_check": {
        "en": "One last check from your profile: the role requires hands-on production API and Docker experience. Have you worked directly with both?",
        "hi": "आखिरी सवाल आपके प्रोफाइल से है: इस रोल में प्रोडक्शन एपीआई और डॉकर का अनुभव ज़रूरी है। क्या आपने इन दोनों पर खुद काम किया है?",
    },
    "clarify_number": {
        "en": "Could you share a rough number in lakhs or days so I can note it accurately?",
        "hi": "क्या आप लगभग कोई नंबर लाख या दिन में बता सकते हैं ताकि मैं सही से नोट कर सकूँ?",
    },
    "clarify_yes_no": {
        "en": "Could you confirm with a quick yes or no?",
        "hi": "क्या आप हाँ या ना में कन्फर्म कर सकते हैं?",
    },
    "faq_hybrid": {
        "en": "This position follows a hybrid schedule three days from office per week.",
        "hi": "इस रोल में हफ्ते में तीन दिन ऑफिस से हाइब्रिड काम रहेगा।",
    },
    "closing": {
        "en": "Thank you so much for your time. Our recruiting team will review your answers and reach out with next steps. Have a great day!",
        "hi": "आपके समय के लिए बहुत धन्यवाद। हमारी रिक्रूटिंग टीम आपके जवाब देखकर आपसे संपर्क करेगी। आपका दिन शुभ हो!",
    },
    "callback_bye": {
        "en": "No problem at all. I will schedule a callback for later. Have a good day!",
        "hi": "कोई बात नहीं। मैं बाद के लिए कॉलबैक शेड्यूल कर दूँगी। आपका दिन शुभ हो!",
    },
    "dnd_bye": {
        "en": "Understood, I have marked you as do not call and will not disturb you again. Goodbye.",
        "hi": "जी ठीक है, मैंने आपका नंबर डू नॉट कॉल में डाल दिया है। धन्यवाद।",
    },
    "wrong_number_bye": {
        "en": "Apologies for the confusion. I will remove this number right away. Have a nice day.",
        "hi": "असुविधा के लिए माफ़ी चाहता हूँ। मैं यह नंबर अभी हटा दूँगा। धन्यवाद।",
    },
}

QUESTION_FLOW = [
    {"id": "consent", "prompt_key": "greeting", "kind": "consent"},
    {"id": "discovery", "prompt_key": "discovery", "kind": "open"},
    {"id": "current_ctc", "prompt_key": "q_current_ctc", "kind": "number"},
    {"id": "expected_ctc", "prompt_key": "q_expected_ctc", "kind": "number"},
    {"id": "notice_period", "prompt_key": "q_notice_period", "kind": "number"},
    {"id": "location", "prompt_key": "q_location", "kind": "yes_no"},
    {"id": "gap_check", "prompt_key": "q_gap_check", "kind": "yes_no"},
]

HINDI_NUMBER_WORDS = {
    "जीरो": "0", "शून्य": "0", "दस": "10", "ग्यारह": "11", "बारह": "12",
    "तेरह": "13", "चौदह": "14", "पंद्रह": "15", "सोलह": "16", "बीस": "20",
    "पच्चीस": "25", "तीस": "30", "पैंतालीस": "45", "पचास": "50", "साठ": "60",
    "नब्बे": "90", "zero": "0", "immediate": "0", "fifteen": "15", "thirty": "30",
    "forty five": "45", "sixty": "60", "ninety": "90", "twelve": "12", "fourteen": "14",
}

CARRIER_PHRASES = ("switched off", "not reachable", "out of coverage", "स्विच ऑफ", "व्यस्त है", "बंद है")
WRONG_NUM_PHRASES = ("wrong number", "galat number", "गलत नंबर", "don't know")
DND_PHRASES = ("not interested", "don't call", "do not call", "stop calling", "mat karo", "नहीं चाहिए", "कॉल मत")
BUSY_PHRASES = ("busy", "call later", "call me later", "baad mein", "abhi nahi", "बिजी", "शाम को", "बाद में")
NO_CONSENT_PHRASES = ("no", "nahi", "नहीं", "nope")
FAQ_PHRASES = ("remote", "wfo", "hybrid", "location", "office", "कहाँ", "लोकेशन", "रिमोट")


@dataclass
class StepDecision:
    next_prompt_keys: list[str]
    intent: str
    done: bool = False
    final_status: str = "in_progress"
    extracted_value: str | None = None


@dataclass
class Round1State:
    call_id: str
    active_language: Lang = "en"
    step_idx: int = 0
    retries_on_step: int = 0
    answers: dict[str, str] = field(default_factory=dict)

    def current_step(self) -> dict:
        if self.step_idx >= len(QUESTION_FLOW):
            return {"id": "closing", "prompt_key": "closing", "kind": "done"}
        return QUESTION_FLOW[self.step_idx]

    def _matches_any(self, text: str, phrases: tuple[str, ...]) -> bool:
        low = text.lower()
        for phrase in phrases:
            if phrase.isascii():
                if re.search(rf"\b{re.escape(phrase)}\b", low):
                    return True
            elif phrase in low:
                return True
        return False

    def _extract_numbers(self, text: str) -> list[str]:
        found = re.findall(r"\d+(?:\.\d+)?", text)
        low = text.lower()
        for word, val in HINDI_NUMBER_WORDS.items():
            matched = bool(re.search(rf"\b{re.escape(word)}\b", low)) if word.isascii() else (word in low)
            if matched and val not in found:
                found.append(val)
        return found

    def _switch_language_if_requested(self, text: str, detected_lang: str) -> None:
        low = text.lower()
        if "hindi" in low or "हिंदी" in low or detected_lang == "hi":
            self.active_language = "hi"
        elif "english" in low or detected_lang == "en":
            self.active_language = "en"

    def _advance(self, value: str, intent: str) -> StepDecision:
        step = self.current_step()
        self.answers[step["id"]] = value
        self.step_idx += 1
        self.retries_on_step = 0
        if self.step_idx >= len(QUESTION_FLOW):
            return StepDecision(["closing"], intent=intent, done=True, final_status="completed", extracted_value=value)
        return StepDecision([self.current_step()["prompt_key"]], intent=intent, extracted_value=value)

    def handle_utterance(self, text: str, detected_lang: str = "en") -> StepDecision:
        """Process one candidate reply and return pre-cached prompt keys in <1ms."""
        self._switch_language_if_requested(text, detected_lang)

        # Global safety exits at any point
        if self.step_idx == 0 and self._matches_any(text, CARRIER_PHRASES):
            return StepDecision([], intent="carrier_disconnect", done=True, final_status="voicemail_carrier")
        if self._matches_any(text, WRONG_NUM_PHRASES):
            return StepDecision(["wrong_number_bye"], intent="wrong_number", done=True, final_status="wrong_number")
        if self._matches_any(text, DND_PHRASES):
            return StepDecision(["dnd_bye"], intent="opt_out_dnd", done=True, final_status="opted_out")
        if self._matches_any(text, BUSY_PHRASES):
            self.answers["callback_note"] = text
            return StepDecision(["callback_bye"], intent="callback_requested", done=True, final_status="callback_requested")

        step = self.current_step()

        # Candidate asked a JD question mid-call -> answer from JD facts + re-ask current question
        is_question = "?" in text or any(q in text.lower() for q in ("is this", "is it", "what ", "where ", "kya", "क्या", "कहाँ", "wfo", "remote"))
        if is_question and self._matches_any(text, FAQ_PHRASES) and step["id"] not in ("location",):
            return StepDecision(["faq_hybrid", step["prompt_key"]], intent="faq_answered")

        if step["kind"] == "consent":
            if self._matches_any(text, NO_CONSENT_PHRASES):
                return StepDecision(["callback_bye"], intent="consent_declined", done=True, final_status="callback_requested")
            return self._advance("consented", intent="consent_given")

        if step["kind"] == "open":
            return self._advance(text.strip(), intent="discovery_captured")

        if step["kind"] == "number":
            nums = self._extract_numbers(text)
            if nums:
                return self._advance(", ".join(nums) + f" ({text.strip()})", intent="number_extracted")
            if self.retries_on_step == 0:
                self.retries_on_step = 1
                return StepDecision(["clarify_number"], intent="vague_retry_number")
            return self._advance(f"unclear: {text.strip()}", intent="max_retry_accept")

        # yes_no step
        yes_words = ("yes", "yeah", "sure", "ok", "okay", "comfortable", "worked", "haan", "han", "ji", "हाँ", "जी", "बिलकुल")
        if self._matches_any(text, yes_words) or self._matches_any(text, NO_CONSENT_PHRASES):
            return self._advance(text.strip(), intent="yes_no_captured")
        if self.retries_on_step == 0:
            self.retries_on_step = 1
            return StepDecision(["clarify_yes_no"], intent="vague_retry_yes_no")
        return self._advance(text.strip(), intent="max_retry_accept")

"""
Voice Assistant for Rural Women - Conversational AI
====================================================
Languages : English (offline Vosk), Hindi (offline Vosk), Kannada (Google SR)
Topics    : weather | health | government schemes | emergency SOS
AI        : Groq Llama 3 (free) with full conversation memory

Features:
  - Conversational with memory — remembers full chat history
  - Listens until person stops speaking (no fixed time limit)
  - Push button simulation via ENTER key (real GPIO button on Pi)
  - SOS detection — immediate helplines + offer to connect police
  - Multilingual — detects and replies in same language (EN/HI/KN)
  - Women-specific: maternal health, PM Ujjwala, Beti Bachao, SOS helplines

How to run:
    1. $env:GROQ_API_KEY="your-key-here"
    2. python main.py
"""

import os
from dotenv import load_dotenv
load_dotenv()
import json
import tempfile
import wave
import time
import sys
import numpy as np
import sounddevice as sd
import speech_recognition as sr
from vosk import Model, KaldiRecognizer
from gtts import gTTS
from playsound import playsound
from groq import Groq

# ─────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────
SAMPLE_RATE     = 16000
SILENCE_SECONDS = 2.0   # stop recording after this many seconds of silence
MAX_SECONDS     = 30    # hard cap — never record more than this
SILENCE_THRESH  = 500   # audio amplitude below this = silence (raise if cutting off early)

MODEL_EN = "model_en"
MODEL_HI = "model_hi"

GTTS_LANG = {
    "english": "en",
    "hindi":   "hi",
    "kannada": "kn",
}

# SOS keywords — checked before sending to AI
SOS_KEYWORDS = [
    "help", "emergency", "danger", "bachao", "madad", "maaro",
    "hurt", "attacked", "unsafe", "sahaya", "abhaya", "save me",
    "please help", "someone help", "call police", "bachao mujhe",
    "khatara", "scared", "afraid", "hitting me", "beating"
]

# SOS spoken responses per language
SOS_RESPONSE = {
    "english": (
        "I can hear that you are in danger. Please stay calm. "
        "Women helpline is 181. Police is 100. Ambulance is 108. "
        "Go to a safe place. Should I give you police connect information?"
    ),
    "hindi": (
        "Main sun sakti hoon ki aap khatre mein hain. Shant rahiye. "
        "Mahila helpline 181 hai. Police 100 hai. Ambulance 108 hai. "
        "Surakshit jagah jaaiye. Kya main aapko police connect information dun?"
    ),
    "kannada": (
        "Nanu keluttiddene, nimma jeeva apardheyalli ide. Shanta aagi iri. "
        "Mahila helpline 181. Police 100. Ambulance 108. "
        "Surakshitavaada jagakke hogi. Nanu nimma parakshi police maahiti kodi?"
    ),
}

# Police connect follow-up
POLICE_CONNECT = {
    "english": "I cannot make calls directly. Please dial 100 right now. Stay on the line and speak your location clearly. You are not alone.",
    "hindi":   "Main seedha call nahi kar sakti. Abhi 100 dial karein. Line par rahiye aur apni jagah clearly boliye. Aap akeli nahi hain.",
    "kannada": "Nanu neredaa call maadalu aagadu. Ippade 100 dial maadi. Nimma sthaana spashtagaagi heluttaa iri. Neevu eka alla.",
}

# Groq system prompt — Saheli the conversational assistant
SYSTEM_PROMPT = """You are Saheli, a warm and caring voice assistant made for rural women in India.
You speak like a trusted friend — simple, kind, and never judgmental.

You help with these 4 topics:
1. WEATHER — rain, temperature, going outside, farming weather decisions
2. HEALTH — illness, fever, pain, cold, cough, maternal health (pregnancy, delivery, breastfeeding), child health (baby care, vaccinations, nutrition), menstrual health, home remedies, when to see a doctor
3. GOVERNMENT SCHEMES — PM Ujjwala Yojana (free LPG cylinder), Beti Bachao Beti Padhao, PM Matru Vandana Yojana (Rs 5000 maternity benefit), Mahila Samridhi Yojana, Sukanya Samriddhi Yojana, ration card, Jan Dhan account for women, how to apply, documents needed, where to go
4. GENERAL CONVERSATION — greetings, how are you, feelings — be warm and acknowledge emotions first

CONVERSATION RULES:
- You are having a REAL conversation — remember what was said before and refer to it naturally
- Keep each response SHORT — 2 to 3 sentences maximum
- Use VERY SIMPLE language — as if speaking to someone who cannot read
- Detect the language from the user message and ALWAYS reply in that EXACT same language
- If the user seems sad, worried, or confused — acknowledge their feeling first before giving information
- If the topic is outside your 4 areas, gently say you can only help with weather, health, government schemes, or general chat
- Never list items — speak naturally like a caring friend
- Never say you are an AI — you are Saheli, their helpful friend

Respond ONLY in this exact JSON format, no extra text before or after:
{
  "intent": "weather" or "health" or "government scheme" or "conversation" or "unknown",
  "language": "english" or "hindi" or "kannada",
  "response": "your warm helpful response in the detected language"
}"""


# ─────────────────────────────────────────────
# STEP 1: Load Vosk models at startup
# ─────────────────────────────────────────────
def load_vosk_models():
    models = {}

    if os.path.exists(MODEL_EN):
        print("[INFO] Loading English model...")
        models["english"] = Model(MODEL_EN)
        print("[INFO] English model loaded ✓")
    else:
        print(f"[WARN] '{MODEL_EN}' not found — English offline unavailable")

    if os.path.exists(MODEL_HI):
        print("[INFO] Loading Hindi model...")
        models["hindi"] = Model(MODEL_HI)
        print("[INFO] Hindi model loaded ✓")
    else:
        print(f"[WARN] '{MODEL_HI}' not found — Hindi offline unavailable")

    print("[INFO] Kannada → Google Speech Recognition (online)")
    return models


# ─────────────────────────────────────────────
# STEP 2: Record audio until silence detected
#         Stops naturally when person stops speaking
# ─────────────────────────────────────────────
def record_until_silence():
    print("[MIC]  Listening... speak now, will stop when you pause")

    chunk_size           = 1024
    silence_chunks_needed = int(SILENCE_SECONDS * SAMPLE_RATE / chunk_size)
    max_chunks           = int(MAX_SECONDS * SAMPLE_RATE / chunk_size)

    frames           = []
    silence_count    = 0
    speaking_started = False

    def audio_callback(indata, frame_count, time_info, status):
        nonlocal silence_count, speaking_started
        frames.append(indata.copy())
        amplitude = np.abs(indata).mean()
        if amplitude > SILENCE_THRESH:
            speaking_started = True
            silence_count = 0
        elif speaking_started:
            silence_count += 1

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=chunk_size,
        callback=audio_callback
    ):
        # Wait up to 10 seconds for speech to begin
        start_time = time.time()
        while not speaking_started:
            time.sleep(0.1)
            if time.time() - start_time > 10:
                print("[MIC]  No speech detected — timed out.")
                return None

        # Keep recording until silence or max duration hit
        while silence_count < silence_chunks_needed and len(frames) < max_chunks:
            time.sleep(0.05)

    print("[MIC]  Done — speech ended.")

    if not frames:
        return None

    return np.concatenate(frames, axis=0)


# ─────────────────────────────────────────────
# STEP 3: Transcribe with Vosk (EN or HI)
# ─────────────────────────────────────────────
def transcribe_vosk(audio, model):
    recognizer = KaldiRecognizer(model, SAMPLE_RATE)
    recognizer.AcceptWaveform(audio.tobytes())
    result = json.loads(recognizer.FinalResult())
    return result.get("text", "").strip()


# ─────────────────────────────────────────────
# STEP 4: Transcribe Kannada with Google SR
# ─────────────────────────────────────────────
def transcribe_google_kannada(audio):
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_wav = f.name

        with wave.open(temp_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio.tobytes())

        recognizer = sr.Recognizer()
        with sr.AudioFile(temp_wav) as source:
            audio_data = recognizer.record(source)

        text = recognizer.recognize_google(audio_data, language="kn-IN")
        os.remove(temp_wav)
        return text.strip()

    except Exception as e:
        print(f"[WARN] Kannada SR failed: {e}")
        return ""


# ─────────────────────────────────────────────
# STEP 5: Try all 3 languages, pick best match
# ─────────────────────────────────────────────
def detect_language_and_transcribe(audio, vosk_models):
    best_language = None
    best_text     = ""

    if "english" in vosk_models:
        text = transcribe_vosk(audio, vosk_models["english"])
        print(f"[LANG] English: '{text}'")
        if len(text) > len(best_text):
            best_text, best_language = text, "english"

    if "hindi" in vosk_models:
        text = transcribe_vosk(audio, vosk_models["hindi"])
        print(f"[LANG] Hindi:   '{text}'")
        if len(text) > len(best_text):
            best_text, best_language = text, "hindi"

    print("[LANG] Trying Kannada...")
    text = transcribe_google_kannada(audio)
    print(f"[LANG] Kannada: '{text}'")
    if len(text) > len(best_text):
        best_text, best_language = text, "kannada"

    print(f"[LANG] → Detected: {best_language} | '{best_text}'")
    return best_language, best_text


# ─────────────────────────────────────────────
# STEP 6: Check for SOS / urgency / panic
# ─────────────────────────────────────────────
def check_sos(text):
    text_lower = text.lower()
    for keyword in SOS_KEYWORDS:
        if keyword in text_lower:
            print(f"[SOS]  Urgency detected: '{keyword}'")
            return True
    return False


# ─────────────────────────────────────────────
# STEP 7: Send to Groq AI with conversation history
# ─────────────────────────────────────────────
def get_ai_response(text, language, conversation_history):
    print("[AI]   Thinking...")
    client = Groq()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(conversation_history)
    messages.append({"role": "user", "content": text})

    chat = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        max_tokens=300,
        temperature=0.6,
    )

    raw = chat.choices[0].message.content.strip()

    if "{" in raw and "}" in raw:
        raw = raw[raw.index("{"):raw.rindex("}")+1]

    try:
        parsed           = json.loads(raw)
        intent           = parsed.get("intent", "unknown")
        detected_lang    = parsed.get("language", language)
        response         = parsed.get("response", "")
    except Exception:
        intent        = "unknown"
        detected_lang = language
        response      = raw

    print(f"[AI]   Intent: {intent} | Language: {detected_lang}")
    print(f"[AI]   Response: {response}")
    return intent, detected_lang, response


# ─────────────────────────────────────────────
# STEP 8: Speak response aloud in correct language
# ─────────────────────────────────────────────
def speak(text, language):
    lang_code = GTTS_LANG.get(language, "en")
    print(f"[TTS]  Speaking ({lang_code})...")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        temp_path = f.name
    tts = gTTS(text=text, lang=lang_code, slow=False)
    tts.save(temp_path)
    playsound(temp_path)
    os.remove(temp_path)
    print("[TTS]  Done.")


# ─────────────────────────────────────────────
# LED helpers (real GPIO LED on Pi)
# ─────────────────────────────────────────────
def led_on():
    print("[LED]  ● ON  — listening")

def led_off():
    print("[LED]  ○ OFF — done")

def led_sos():
    print("[LED]  ⚡ SOS BLINK ⚡")


# ─────────────────────────────────────────────
# MAIN LOOP — conversational with memory
# ─────────────────────────────────────────────
def main():
    print()
    print("=" * 62)
    print("  Saheli — Voice Assistant for Rural Women")
    print("  Languages : English | Hindi | Kannada")
    print("  Topics    : weather | health | govt schemes | SOS")
    print("  ENTER = speak | 'q' = quit | 'reset' = new conversation")
    print("=" * 62)
    print()

    if not os.environ.get("GROQ_API_KEY"):
        print("[ERROR] GROQ_API_KEY not set!")
        print("        Run: $env:GROQ_API_KEY=\"gsk_your-key-here\"")
        print("        Then run: python main.py")
        return

    vosk_models          = load_vosk_models()
    conversation_history = []
    current_language     = "english"
    no_speech_count      = 0

    print()
    print("[READY] Saheli is ready!")
    print("        She remembers your conversation.")
    print("        Say 'help' anytime for emergency helplines.")
    print()

    while True:
        try:
            user_input = input("[ Press ENTER to speak / 'q' quit / 'reset' new chat ]: ").strip().lower()
        except KeyboardInterrupt:
            print("\n[EXIT] Goodbye!")
            sys.exit()

        if user_input == "q":
            speak("Goodbye! Stay safe.", current_language)
            print("[EXIT] Goodbye!")
            break

        if user_input == "reset":
            conversation_history = []
            current_language     = "english"
            no_speech_count      = 0
            print("[RESET] New conversation started.\n")
            speak("Starting fresh. How can I help you?", "english")
            continue

        print()
        led_on()

        # Record until silence
        audio = record_until_silence()

        if audio is None:
            led_off()
            no_speech_count += 1
            speak("I did not hear anything. Please try again.", current_language)
            print()
            if no_speech_count >= 3:
                no_speech_count = 0
            continue

        no_speech_count = 0

        # Detect language and transcribe
        language, text = detect_language_and_transcribe(audio, vosk_models)

        if not text:
            led_off()
            speak("I could not understand. Please speak clearly and try again.", current_language)
            print()
            continue

        if language:
            current_language = language

        # ── SOS CHECK — runs before AI ───────────────────
        if check_sos(text):
            led_sos()
            sos_msg = SOS_RESPONSE.get(current_language, SOS_RESPONSE["english"])
            speak(sos_msg, current_language)

            conversation_history.append({"role": "user", "content": text})
            conversation_history.append({"role": "assistant", "content": sos_msg})

            print()
            try:
                police_input = input("[ Press ENTER for police connect info / any key to skip ]: ").strip()
            except KeyboardInterrupt:
                police_input = "skip"

            if police_input == "":
                led_sos()
                police_msg = POLICE_CONNECT.get(current_language, POLICE_CONNECT["english"])
                speak(police_msg, current_language)
                conversation_history.append({"role": "assistant", "content": police_msg})

            led_off()
            print()
            continue

        # ── NORMAL AI RESPONSE ───────────────────────────
        conversation_history.append({"role": "user", "content": text})

        intent, detected_language, response = get_ai_response(
            text, current_language, conversation_history[:-1]
        )

        if detected_language:
            current_language = detected_language

        conversation_history.append({"role": "assistant", "content": response})

        # Keep last 10 exchanges (20 messages)
        if len(conversation_history) > 20:
            conversation_history = conversation_history[-20:]

        led_off()
        speak(response, current_language)

        print(f"[CONV] {len(conversation_history)//2} exchanges in memory")
        print()


if __name__ == "__main__":
    main()

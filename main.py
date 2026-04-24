"""
Voice Assistant for Rural Women - Raspberry Pi 4 Version
=========================================================
Languages : English (offline Vosk), Hindi (offline Vosk), Kannada (Google SR)
Topics    : weather | health | government schemes | emergency SOS
AI        : Groq Llama 3 (free) with full conversation memory

Hardware:
  - Push Button → GPIO17 (Pin 11) + GND (Pin 9)
  - LED         → GPIO18 (Pin 12) → 10k resistor → GND (Pin 14)
  - USB Mic     → any USB port
  - Speaker     → 3.5mm audio jack

How to run on Pi:
    export GROQ_API_KEY="gsk_your-key-here"
    python3 main.py
"""

import os
from dotenv import load_dotenv
load_dotenv()
import json
import tempfile
import wave
import time
import sys
import platform
import numpy as np
import sounddevice as sd
import speech_recognition as sr
from vosk import Model, KaldiRecognizer
from gtts import gTTS
from playsound import playsound
from groq import Groq

# ─────────────────────────────────────────────
# Conditional GPIO import (Raspberry Pi only)
# ─────────────────────────────────────────────
IS_RASPBERRY_PI = platform.machine() in ['armv7l', 'armv6l', 'aarch64']
try:
    import RPi.GPIO as GPIO
    HAS_GPIO = True
except (ImportError, RuntimeError):
    HAS_GPIO = False
    # Create dummy GPIO class for testing on Windows
    class GPIO:
        BCM = None
        IN = None
        OUT = None
        LOW = 0
        HIGH = 1
        FALLING = 'FALLING'
        PUD_UP = None
        
        @staticmethod
        def setmode(mode):
            pass
        
        @staticmethod
        def setup(pin, mode, pull_up_down=None):
            pass
        
        @staticmethod
        def output(pin, state):
            pass
        
        @staticmethod
        def input(pin):
            return GPIO.HIGH
        
        @staticmethod
        def wait_for_edge(pin, edge):
            pass
        
        @staticmethod
        def cleanup():
            pass

# ─────────────────────────────────────────────
# GPIO PIN SETUP
# ─────────────────────────────────────────────
BUTTON_PIN = 17   # GPIO17 — physical pin 11
LED_PIN    = 18   # GPIO18 — physical pin 12

GPIO.setmode(GPIO.BCM)
GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
GPIO.setup(LED_PIN, GPIO.OUT)
GPIO.output(LED_PIN, GPIO.LOW)

# ─────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────
SAMPLE_RATE     = 16000
SILENCE_SECONDS = 1.5  # Reduced for faster response
MAX_SECONDS     = 20   # Reduced max recording time
SILENCE_THRESH  = 0.02 # Normalized threshold (0-1 range for amplitude)
MIN_SPEECH_TIME = 0.5  # Minimum speech duration before processing

MODEL_EN = "model_en"
MODEL_HI = "model_hi"

GTTS_LANG = {
    "english": "en",
    "hindi":   "hi",
    "kannada": "kn",
}

EXIT_KEYWORDS = [
    # English
    "stop", "exit", "goodbye", "bye", "quit", "end", "bye bye", "see you",
    # Hindi
    "ruko", "ruk", "band karo", "band kar", "exit karo", "bye bye",
    "thik hai", "bas", "enough", "vidaai", "vidai", "tata", "chhodo",
    "band kar do", "aap rok do", "ho gaya", "bas kar",
    # Kannada
    "mundha", "hoydu", "thagodu", "sigbeku", "banda madi", "banda koli",
    "sigala", "sigalu", "halt", "stop maadi", "mundhe"
]

SOS_KEYWORDS = [
    "help", "emergency", "danger", "bachao", "madad", "maaro",
    "hurt", "attacked", "unsafe", "sahaya", "abhaya", "save me",
    "please help", "someone help", "call police", "bachao mujhe",
    "khatara", "scared", "afraid", "hitting me", "beating"
]

SOS_RESPONSE = {
    "english": (
        "I can hear that you are in danger. Please stay calm. "
        "Women helpline is 181. Police is 100. Ambulance is 108. "
        "Go to a safe place. Press the button again if you need police information."
    ),
    "hindi": (
        "Main sun sakti hoon ki aap khatre mein hain. Shant rahiye. "
        "Mahila helpline 181 hai. Police 100 hai. Ambulance 108 hai. "
        "Surakshit jagah jaaiye. Police jaankari ke liye button dobara dabaaiye."
    ),
    "kannada": (
        "Nanu keluttiddene, nimma jeeva apardheyalli ide. Shanta aagi iri. "
        "Mahila helpline 181. Police 100. Ambulance 108. "
        "Surakshitavaada jagakke hogi. Police maahiti ge button matte okkali."
    ),
}

POLICE_CONNECT = {
    "english": "I cannot make calls directly. Please dial 100 right now. Stay on the line and speak your location clearly. You are not alone.",
    "hindi":   "Main seedha call nahi kar sakti. Abhi 100 dial karein. Line par rahiye aur apni jagah clearly boliye. Aap akeli nahi hain.",
    "kannada": "Nanu neredaa call maadalu aagadu. Ippade 100 dial maadi. Nimma sthaana spashtagaagi heluttaa iri. Neevu eka alla.",
}

STARTUP_MESSAGE = {
    "english": "Hello! I am Saheli, your voice assistant. Press the button to speak. Say goodbye or stop to exit.",
    "hindi": "Namaste! Main Saheli hoon, aapki voice assistant. Button daba kar boliye. Alvida bolne ke liye goodbye ya stop kahiye.",
    "kannada": "Namaskara! Nanu Saheli, nimma voice assistant. Button osu matte kelali. Exit aagodu goodbye ya stop andu heluttaa iri."
}

GOODBYE_MESSAGE = {
    "english": "Thank you for talking with me. Goodbye! Stay safe and take care.",
    "hindi": "Mere saath baat karne ke liye shukriya. Alvida! Surakshit rahiye. Khayal rakhiye.",
    "kannada": "Nange kotre batte heliddarige shukriya. Goodbye! Surakshitavaagi iri. Nimma care take maadi."
}

def get_system_prompt(detected_language):
    """Generate system prompt with detected language instruction."""
    lang_map = {
        "english": "English",
        "hindi": "Hindi",
        "kannada": "Kannada"
    }
    lang_name = lang_map.get(detected_language, "English")
    
    return f"""You are Saheli, a warm and caring voice assistant made for rural women in India.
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
- The user is speaking in {lang_name}. ALWAYS reply ONLY in {lang_name}. Do NOT translate or use any other language.
- If the user seems sad, worried, or confused — acknowledge their feeling first before giving information
- If the topic is outside your 4 areas, gently say you can only help with weather, health, government schemes, or general chat
- Never list items — speak naturally like a caring friend
- Never say you are an AI — you are Saheli, their helpful friend

Respond ONLY in this exact JSON format, no extra text before or after:
{{
  "intent": "weather" or "health" or "government scheme" or "conversation" or "unknown",
  "language": "{detected_language}",
  "response": "your warm helpful response ONLY in {lang_name}"
}}"""


# ─────────────────────────────────────────────
# GPIO LED HELPERS
# ─────────────────────────────────────────────
def led_on():
    GPIO.output(LED_PIN, GPIO.HIGH)
    print("[LED]  ● ON")

def led_off():
    GPIO.output(LED_PIN, GPIO.LOW)
    print("[LED]  ○ OFF")

def led_sos():
    # Rapid blink 5 times for SOS
    for _ in range(5):
        GPIO.output(LED_PIN, GPIO.HIGH)
        time.sleep(0.1)
        GPIO.output(LED_PIN, GPIO.LOW)
        time.sleep(0.1)
    print("[LED]  ⚡ SOS BLINK ⚡")

def wait_for_button():
    """Wait for button press. Returns 'short' or 'long' based on hold duration."""
    if HAS_GPIO:
        print("[BTN]  Waiting for button press (hold 3s to exit)...")
        # Wait until button is released first (debounce)
        while GPIO.input(BUTTON_PIN) == GPIO.LOW:
            time.sleep(0.05)
        # Now wait for button press
        GPIO.wait_for_edge(BUTTON_PIN, GPIO.FALLING)
        print("[BTN]  Button pressed!")
        
        # Detect how long button is held
        button_hold_start = time.time()
        while GPIO.input(BUTTON_PIN) == GPIO.LOW:
            time.sleep(0.05)
            elapsed = time.time() - button_hold_start
            if elapsed > 3.0:  # 3 second hold = exit
                print("[BTN]  Long press detected (3s+) - Exiting...")
                return "exit"
        
        return "short"
    else:
        # Windows/testing mode: use keyboard input
        print("[BTN]  Press ENTER to speak, type 'q' to quit...")
        try:
            user_input = input()
            if user_input.lower() == 'q':
                return "exit"
            print("[BTN]  Recording started!")
            return "short"
        except EOFError:
            return "exit"


# ─────────────────────────────────────────────
# STEP 1: Load Vosk models
# ─────────────────────────────────────────────
def load_vosk_models():
    models = {}

    if os.path.exists(MODEL_EN):
        print("[INFO] Loading English model...")
        models["english"] = Model(MODEL_EN)
        print("[INFO] English model loaded ✓")
    else:
        print(f"[WARN] '{MODEL_EN}' not found")

    if os.path.exists(MODEL_HI):
        print("[INFO] Loading Hindi model...")
        models["hindi"] = Model(MODEL_HI)
        print("[INFO] Hindi model loaded ✓")
    else:
        print(f"[WARN] '{MODEL_HI}' not found")

    print("[INFO] Kannada → Google Speech Recognition (online)")
    return models


# ─────────────────────────────────────────────
# STEP 2: Record until silence
# ─────────────────────────────────────────────
def record_until_silence():
    print("[MIC]  Listening... speak now, stops when you pause")

    chunk_size            = 1024
    silence_chunks_needed = int(SILENCE_SECONDS * SAMPLE_RATE / chunk_size)
    max_chunks            = int(MAX_SECONDS * SAMPLE_RATE / chunk_size)
    min_speech_chunks     = int(MIN_SPEECH_TIME * SAMPLE_RATE / chunk_size)

    frames            = []
    silence_count     = 0
    speaking_started  = False
    speech_chunks     = 0
    max_amplitude     = 0.0

    def audio_callback(indata, frame_count, time_info, status):
        nonlocal silence_count, speaking_started, speech_chunks, max_amplitude
        frames.append(indata.copy())
        
        # Normalize amplitude to 0-1 range (int16 max is 32767)
        amplitude = np.abs(indata).mean() / 32768.0
        max_amplitude = max(max_amplitude, amplitude)
        
        if amplitude > SILENCE_THRESH:
            speaking_started = True
            speech_chunks += 1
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
        start_time = time.time()
        # Wait for speech to start (timeout after 10 seconds)
        while not speaking_started:
            time.sleep(0.1)
            if time.time() - start_time > 10:
                print("[MIC]  No speech — timed out.")
                return None

        # Keep recording until silence or max duration
        # Stop if: enough silence detected AND minimum speech duration reached
        while silence_count < silence_chunks_needed and len(frames) < max_chunks:
            if speech_chunks >= min_speech_chunks and silence_count > silence_chunks_needed // 2:
                break  # Early stop if we have enough speech and some silence
            time.sleep(0.05)

    print("[MIC]  Done.")
    if not frames:
        return None
    audio_data = np.concatenate(frames, axis=0)
    print(f"[MIC]  Recorded {len(audio_data)/SAMPLE_RATE:.2f}s (max amplitude: {max_amplitude:.3f})")
    return audio_data


# ─────────────────────────────────────────────
# STEP 3: Transcribe with Vosk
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
# STEP 5: Detect language + transcribe
# ─────────────────────────────────────────────
def detect_language_and_transcribe(audio, vosk_models, previous_language="english"):
    results = {}
    best_language = previous_language  # Default to previous language
    best_score = 0

    if "english" in vosk_models:
        text = transcribe_vosk(audio, vosk_models["english"])
        word_count = len(text.split())
        confidence = word_count * 10  # Vosk doesn't give confidence, use word count as proxy
        results["english"] = (text, confidence, word_count)
        print(f"[LANG] English: '{text}' (words: {word_count})")
        if confidence > best_score:
            best_score = confidence
            best_language = "english"

    if "hindi" in vosk_models:
        text = transcribe_vosk(audio, vosk_models["hindi"])
        word_count = len(text.split())
        confidence = word_count * 10
        results["hindi"] = (text, confidence, word_count)
        print(f"[LANG] Hindi:   '{text}' (words: {word_count})")
        if confidence > best_score:
            best_score = confidence
            best_language = "hindi"

    print("[LANG] Trying Kannada...")
    text = transcribe_google_kannada(audio)
    word_count = len(text.split())
    confidence = word_count * 8  # Google SR might be less reliable
    results["kannada"] = (text, confidence, word_count)
    print(f"[LANG] Kannada: '{text}' (words: {word_count})")
    if confidence > best_score:
        best_score = confidence
        best_language = "kannada"

    best_text = results[best_language][0]
    print(f"[LANG] → Detected: {best_language} | '{best_text}'")
    return best_language, best_text


# ─────────────────────────────────────────────
# STEP 6: Check for exit intent
# ─────────────────────────────────────────────
def check_exit_intent(text):
    """Check if user wants to exit based on spoken text."""
    text_lower = text.lower()
    for keyword in EXIT_KEYWORDS:
        if keyword in text_lower:
            print(f"[EXIT] Exit keyword detected: '{keyword}'")
            return True
    return False


# ─────────────────────────────────────────────
# STEP 6b: Check for SOS
# ─────────────────────────────────────────────
def check_sos(text):
    """Check if user is in emergency/SOS situation."""
    text_lower = text.lower()
    for keyword in SOS_KEYWORDS:
        if keyword in text_lower:
            print(f"[SOS]  Urgency detected: '{keyword}'")
            return True
    return False


# ─────────────────────────────────────────────
# STEP 7: Get AI response with conversation history
# ─────────────────────────────────────────────
def get_ai_response(text, language, conversation_history):
    print("[AI]   Thinking...")
    client = Groq()
    
    # Use language-specific prompt
    system_prompt = get_system_prompt(language)

    messages = [{"role": "system", "content": system_prompt}]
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
        parsed        = json.loads(raw)
        intent        = parsed.get("intent", "unknown")
        detected_lang = parsed.get("language", language)
        response      = parsed.get("response", "")
    except Exception:
        intent        = "unknown"
        detected_lang = language
        response      = raw

    print(f"[AI]   Intent: {intent} | Language: {detected_lang}")
    print(f"[AI]   Response: {response}")
    return intent, detected_lang, response


# ─────────────────────────────────────────────
# STEP 8: Speak response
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
# MAIN LOOP
# ─────────────────────────────────────────────
def main():
    print()
    print("=" * 62)
    print("  Saheli — Voice Assistant for Rural Women (Pi 4)")
    mode = "Raspberry Pi Mode" if HAS_GPIO else "Windows Testing Mode"
    print(f"  [{mode}]")
    if not HAS_GPIO:
        print("  Press ENTER to speak, 'q' to quit")
    else:
        print("  Press the BUTTON to speak")
    print("=" * 62)
    print()

    if not os.environ.get("GROQ_API_KEY"):
        print("[ERROR] GROQ_API_KEY not set!")
        print("        Run: export GROQ_API_KEY=\"gsk_your-key-here\"")
        print("        Then run: python3 main.py")
        if HAS_GPIO:
            GPIO.cleanup()
        return

    # GPIO setup only on Raspberry Pi
    if HAS_GPIO:
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)
        GPIO.setup(LED_PIN, GPIO.OUT)
        GPIO.output(LED_PIN, GPIO.LOW)

    vosk_models          = load_vosk_models()
    conversation_history = []
    current_language     = "english"
    sos_mode             = False

    # Startup blink — 3 blinks = system ready (Pi only)
    if HAS_GPIO:
        for _ in range(3):
            GPIO.output(LED_PIN, GPIO.HIGH)
            time.sleep(0.3)
            GPIO.output(LED_PIN, GPIO.LOW)
            time.sleep(0.3)

    # Startup greeting in all three languages
    print("[STARTUP] Greeting in all languages...")
    for lang in ["english", "hindi", "kannada"]:
        speak(STARTUP_MESSAGE[lang], lang)
        time.sleep(0.5)  # Small pause between languages
    print("[READY] Waiting for button press...\n")

    try:
        while True:

            # ── Wait for button press ─────────────────────
            button_action = wait_for_button()
            if button_action == "exit":
                break  # Exit loop on long button press
            print()

            # If in SOS mode — second button press = police info
            if sos_mode:
                sos_mode = False
                led_sos()
                police_msg = POLICE_CONNECT.get(current_language, POLICE_CONNECT["english"])
                speak(police_msg, current_language)
                conversation_history.append({"role": "assistant", "content": police_msg})
                led_off()
                print("[READY] Waiting for button press...\n")
                continue

            led_on()

            # ── Record until silence ──────────────────────
            audio = record_until_silence()

            if audio is None:
                led_off()
                speak("I did not hear anything. Please try again.", current_language)
                print("[READY] Waiting for button press...\n")
                continue

            # ── Detect language + transcribe ──────────────
            language, text = detect_language_and_transcribe(audio, vosk_models, current_language)

            if not text:
                led_off()
                speak("I could not understand. Please speak clearly.", current_language)
                print("[READY] Waiting for button press...\n")
                continue

            if language:
                current_language = language

            # ── CHECK FOR EXIT INTENT ────────────────────
            if check_exit_intent(text):
                led_off()
                speak(GOODBYE_MESSAGE.get(current_language, GOODBYE_MESSAGE["english"]), current_language)
                break  # Exit main loop

            # ── SOS CHECK ────────────────────────────────
            if check_sos(text):
                led_sos()
                sos_msg = SOS_RESPONSE.get(current_language, SOS_RESPONSE["english"])
                speak(sos_msg, current_language)
                conversation_history.append({"role": "user",      "content": text})
                conversation_history.append({"role": "assistant", "content": sos_msg})
                sos_mode = True   # next button press = police connect
                led_off()
                print("[SOS MODE] Press button again for police connect info\n")
                continue

            # ── NORMAL AI RESPONSE ────────────────────────
            conversation_history.append({"role": "user", "content": text})

            intent, detected_language, response = get_ai_response(
                text, current_language, conversation_history[:-1]
            )

            if detected_language:
                current_language = detected_language

            conversation_history.append({"role": "assistant", "content": response})

            if len(conversation_history) > 20:
                conversation_history = conversation_history[-20:]

            led_off()
            speak(response, current_language)

            print(f"[CONV] {len(conversation_history)//2} exchanges in memory")
            print("[READY] Waiting for button press...\n")

    except KeyboardInterrupt:
        print("\n[EXIT] Shutting down Saheli...")
        speak("Goodbye! Stay safe.", current_language)
    finally:
        if HAS_GPIO:
            GPIO.cleanup()
        print("[GPIO] Cleaned up. Goodbye.")


if __name__ == "__main__":
    main()

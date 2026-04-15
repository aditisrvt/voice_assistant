"""
generate_responses.py
======================
Run this ONCE to create the audio response mp3 files.

Usage:
    python generate_responses.py
"""

from gtts import gTTS
import os

RESPONSES = {
    "weather": (
        "Today's weather is sunny with a temperature of 32 degrees. "
        "Please carry water if you are going outside."
    ),
    "health tips": (
        "Here is a health tip. Drink at least 8 glasses of water every day. "
        "Wash your hands before eating. Visit a doctor if you have fever for more than 2 days."
    ),
    "government scheme": (
        "You can benefit from the Pradhan Mantri Jan Dhan Yojana scheme. "
        "Visit your nearest bank or gram panchayat office for more details."
    ),
}

LANGUAGE = "en"  # change to "hi" for Hindi

os.makedirs("responses", exist_ok=True)

for label, text in RESPONSES.items():
    filename = label.lower().replace(" ", "_") + ".mp3"
    filepath = os.path.join("responses", filename)
    print(f"Generating: {filepath}")
    tts = gTTS(text=text, lang=LANGUAGE, slow=False)
    tts.save(filepath)
    print(f"  Saved!")

print("\nDone! All 3 response files created.")
print("Now run: python main.py")

# Saheli Voice Assistant - Raspberry Pi 4 Deployment Guide

## Hardware Setup Verification

Based on your connections in the image, verify you have:
- ✅ **Raspberry Pi 4** (the green circuit board)
- ✅ **Push Button** → GPIO17 (Pin 11) + GND (Pin 9)
- ✅ **LED** → GPIO18 (Pin 12) with 10k resistor → GND (Pin 14)
- ✅ **USB Microphone** → Any USB port on RPi
- ✅ **Speaker/Audio Jack** → 3.5mm audio jack on RPi

---

## Step 1: Prepare Your Raspberry Pi

### 1.1 Install OS
1. Download **Raspberry Pi OS (Lite or Desktop)**
   - https://www.raspberrypi.com/software/
2. Flash to SD card using Raspberry Pi Imager
3. Insert SD card into RPi and boot

### 1.2 Initial Setup
```bash
# Connect to internet (WiFi or Ethernet)
# Update system
sudo apt update
sudo apt upgrade -y
```

---

## Step 2: Install Dependencies

### 2.1 Install Python & Required Libraries
```bash
sudo apt install -y python3 python3-pip

# Audio libraries
sudo apt install -y alsa-utils portaudio19-dev

# For GPIO
sudo apt install -y python3-rpi.gpio python3-gpiozero

# For Vosk (speech recognition)
sudo apt install -y libatlas-base-dev libjasper-dev libtiff5 libjasper1 libharfbuzz0b libwebp6 libtiff5
```

### 2.2 Install Python Packages
```bash
# Create a virtual environment (optional but recommended)
python3 -m venv ~/voice_assistant_env
source ~/voice_assistant_env/bin/activate

# Install required Python packages
pip install --upgrade pip setuptools wheel
pip install numpy sounddevice speech-recognition vosk groq python-dotenv gtts playsound
```

---

## Step 3: Configure Audio Devices

### 3.1 Test Audio Devices
```bash
# List audio devices
arecord -l  # Record devices (microphone)
aplay -l    # Playback devices (speaker)

# Test microphone
arecord -D plughw:1,0 -f cd test.wav  # Record 5 seconds, Ctrl+C to stop
aplay test.wav  # Play back the recording
```

### 3.2 Configure Default Audio Input/Output
Create/edit `~/.asoundrc`:
```bash
nano ~/.asoundrc
```

Add (adjust device numbers based on `arecord -l` and `aplay -l` output):
```
pcm.!default {
    type hw
    card 1        # USB Microphone card number
}

ctl.!default {
    type hw
    card 1
}
```

---

## Step 4: Deploy Voice Assistant Code

### 4.1 Transfer Files to RPi
```bash
# From your Windows machine, use SCP (or WinSCP GUI)
scp -r C:\Users\Badakar\Desktop\voice_assistant pi@<RPi_IP>:~/voice_assistant/

# Example:
# scp -r C:\Users\Badakar\Desktop\voice_assistant pi@192.168.1.100:~/voice_assistant/
```

Or **via USB drive**:
1. Copy entire `voice_assistant` folder to USB drive
2. Plug into RPi
3. Copy from USB to home directory

### 4.2 Verify Files on RPi
```bash
cd ~/voice_assistant
ls -la
# You should see: main.py, requirements.txt, model_en/, model_hi/, responses/
```

---

## Step 5: Set Environment Variables

### 5.1 Create `.env` File on RPi
```bash
nano ~/voice_assistant/.env
```

Add:
```
GROQ_API_KEY=gsk_your_actual_key_here
```

Get your free Groq API key from: https://console.groq.com

### 5.2 Verify `.env` is Loaded
```bash
cd ~/voice_assistant
python3 -c "from dotenv import load_dotenv; import os; load_dotenv(); print('GROQ_API_KEY:', 'SET' if os.environ.get('GROQ_API_KEY') else 'NOT SET')"
```

---

## Step 6: Test Voice Assistant

### 6.1 Test on Command Line
```bash
cd ~/voice_assistant
python3 main.py
```

Expected output:
```
==============================================================
  Saheli — Voice Assistant for Rural Women (Pi 4)
  [Raspberry Pi Mode]
  Press the BUTTON to speak
==============================================================

[INFO] Loading English model...
[INFO] English model loaded ✓
[INFO] Loading Hindi model...
[INFO] Hindi model loaded ✓
[INFO] Kannada → Google Speech Recognition (online)
[TTS]  Speaking (en)...
[TTS]  Done.
[READY] Waiting for button press...
```

**Test sequence:**
1. Press button → "Listening..." appears
2. Speak in English/Hindi/Kannada
3. Wait for response
4. Hold button 3+ seconds to exit (or say "stop")

---

## Step 7: Run as Auto-Start Service (Optional)

### 7.1 Create Systemd Service File
```bash
sudo nano /etc/systemd/system/saheli.service
```

Add:
```ini
[Unit]
Description=Saheli Voice Assistant
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/voice_assistant
Environment="GROQ_API_KEY=gsk_your_key_here"
ExecStart=/usr/bin/python3 /home/pi/voice_assistant/main.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

### 7.2 Enable & Start Service
```bash
sudo systemctl daemon-reload
sudo systemctl enable saheli.service
sudo systemctl start saheli.service

# Check status
sudo systemctl status saheli.service

# View logs
sudo journalctl -u saheli.service -f
```

---

## Step 8: GPIO Pin Verification

### 8.1 Test GPIO (Before Running Code)
```bash
python3 << 'EOF'
import RPi.GPIO as GPIO
import time

GPIO.setmode(GPIO.BCM)
GPIO.setup(17, GPIO.IN, pull_up_down=GPIO.PUD_UP)   # Button
GPIO.setup(18, GPIO.OUT)                             # LED

print("Testing LED (should turn ON)...")
GPIO.output(18, GPIO.HIGH)
time.sleep(2)
GPIO.output(18, GPIO.LOW)
print("Testing Button (press button now)...")
GPIO.wait_for_edge(17, GPIO.FALLING)
print("Button pressed!")
GPIO.cleanup()
EOF
```

---

## Step 9: Troubleshooting

| Issue | Solution |
|-------|----------|
| **Audio not working** | Run `alsamixer` to check volume levels, verify USB device in `arecord -l` |
| **Microphone not detected** | Check USB connection, use `lsusb` to verify device is recognized |
| **GPIO errors** | Ensure running as `sudo`, verify pins are correct |
| **"GROQ_API_KEY not set"** | Create `.env` file with valid API key, check with `env \| grep GROQ` |
| **Speech recognition poor** | Speak clearly, check microphone sensitivity with `alsamixer` |
| **No internet connection** | WiFi setup: `sudo raspi-config` → System Options → Wireless |

---

## Step 10: Quick Reference Commands on RPi

```bash
# Navigate to project
cd ~/voice_assistant

# Run the assistant
python3 main.py

# Stop (from running terminal)
# Press button for 3+ seconds OR say "stop"

# View logs (if running as service)
sudo journalctl -u saheli.service -f

# Test audio input
arecord -D plughw:1,0 -f cd -t wav test.wav

# Test audio output
aplay test.wav

# Check connected USB devices
lsusb

# SSH into RPi from Windows
ssh pi@<RPi_IP>
```

---

## Important Notes

⚠️ **Before Deployment:**
- Get a Groq API key (free tier available)
- Test GPIO connections with `test_gpio.py` script above
- Test audio input/output separately
- Ensure stable WiFi connection
- Use good quality USB microphone (avoid cheap ones)

✅ **After Deployment:**
- Keep `GROQ_API_KEY` private (don't share `.env` file)
- Monitor logs for errors
- Adjust microphone sensitivity if needed
- Test in the environment where it will be used (background noise varies)

---

## Need Help?

If you encounter issues:
1. Check the troubleshooting table above
2. Test individual components separately (GPIO, audio, network)
3. Check system logs: `sudo journalctl -u saheli.service -f`
4. Verify Groq API key works: https://console.groq.com

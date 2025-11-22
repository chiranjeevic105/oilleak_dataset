import os
# New (same API, drop-in replacement)
from playsound3 import playsound
import threading


def play_alert_sound():
    """
    Plays an alert sound (non-blocking) when a leak is detected.
    Runs in a background thread so Flask server doesn't freeze.
    """
    sound_file = os.path.join(os.path.dirname(__file__), "alert_sound.wav")

    if not os.path.exists(sound_file):
        print("⚠️ Alert sound file not found:", sound_file)
        return

    # Play sound asynchronously
    def _play():
        try:
            playsound(sound_file)
            print("🔊 Alert sound played.")
        except Exception as e:
            print("❌ Sound playback failed:", e)

    threading.Thread(target=_play, daemon=True).start()

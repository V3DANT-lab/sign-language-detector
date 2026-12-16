"""
Quick audio test script to verify TTS playback is crackle-free.
Run this to test audio output without running the full sign language detector.
"""

import asyncio
import os
import subprocess
import tempfile
import sys

# Audio configuration (must match main.py)
TTS_VOICE = "en-US-AndrewNeural"
TTS_AUDIO_RATE = 48000
TTS_AUDIO_CHANNELS = 2

TEST_TEXT = "This is a test of the text to speech system. The audio should play smoothly without crackling or popping sounds."

def test_tts():
    """Test edge-tts generation and ffplay playback with anti-crackle settings."""
    print(f"[TEST] Generating TTS audio for: '{TEST_TEXT}'")
    
    # Generate MP3 with edge-tts
    import edge_tts
    fd, mp3_path = tempfile.mkstemp(suffix=".mp3", prefix="tts_test_")
    os.close(fd)
    
    try:
        communicate = edge_tts.Communicate(TEST_TEXT, voice=TTS_VOICE)
        asyncio.run(communicate.save(mp3_path))
        
        if not os.path.exists(mp3_path) or os.path.getsize(mp3_path) == 0:
            print("[ERROR] edge-tts produced no audio")
            return False
        
        print(f"[TEST] Audio generated: {os.path.getsize(mp3_path) / 1024:.1f} KB")
        print("[TEST] Playing audio with anti-crackle settings...")
        print("[TEST] Listen for crackling, popping, or stuttering.")
        
        # Play with anti-crackle settings
        result = subprocess.run(
            [
                "ffplay",
                "-nodisp",
                "-autoexit",
                "-loglevel", "error",
                "-ar", str(TTS_AUDIO_RATE),
                "-ac", str(TTS_AUDIO_CHANNELS),
                "-af", "aresample=async=1:first_pts=0",
                "-threads", "1",
                "-fast",
                mp3_path,
            ],
            check=False,
        )
        
        if result.returncode == 0:
            print("[TEST] Playback completed successfully")
            return True
        else:
            print(f"[ERROR] ffplay failed with return code {result.returncode}")
            return False
            
    finally:
        try:
            if os.path.exists(mp3_path):
                os.remove(mp3_path)
        except OSError:
            pass

if __name__ == "__main__":
    print("=" * 60)
    print("Audio Anti-Crackle Test")
    print("=" * 60)
    print()
    
    # Check ffplay is available
    try:
        subprocess.run(["ffplay", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("[ERROR] ffplay not found. Install with: sudo apt install ffmpeg")
        sys.exit(1)
    
    # Check edge-tts is available
    try:
        import edge_tts
    except ImportError:
        print("[ERROR] edge-tts not installed. Install with: pip install edge-tts")
        sys.exit(1)
    
    try:
        success = test_tts()
        
        print()
        if success:
            print("✓ Audio test PASSED")
            print()
            print("If you heard crackling or popping:")
            print("  1. Check your PipeWire/PulseAudio sink rate: pactl list short sinks")
            print("  2. Ensure it matches 48000 Hz")
            print("  3. Try wearing headphones to avoid speaker-mic feedback")
            print("  4. Close other CPU-intensive applications")
        else:
            print("✗ Audio test FAILED")
            sys.exit(1)
    except Exception as e:
        print()
        print(f"[ERROR] Test failed with exception: {e}")
        print()
        print("This is likely a network connectivity issue with Microsoft's edge-tts service.")
        print("The audio code improvements are in place, but TTS generation requires internet access.")
        print()
        print("To test audio manually, you can:")
        print("  1. Use any MP3 file and test ffplay with the anti-crackle settings:")
        print("     ffplay -nodisp -autoexit -ar 48000 -ac 2 -af 'aresample=async=1:first_pts=0' -threads 1 -fast your_file.mp3")
        print("  2. Or run the full application with a working internet connection")
        sys.exit(1)

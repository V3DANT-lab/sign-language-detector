"""
main.py — Real-time sign-language detection loop for Zorin OS 18.1.

Hardware target (DO NOT assume otherwise):
    CPU:  AMD E2-9000 RADEON R2 (2C/2T, ~1.8 GHz, Stoney Ridge)
    RAM:  3.6 GiB total, ~1.4 GiB free, NO SWAP — keep RSS under ~600 MB.
    GPU:  AMD Radeon R2 iGPU, shared memory, no CUDA/OpenCL.
    Cam:  Syntek EasyCamera 174f:116a, 720p / 30 fps max — process at 640x480.
    Out:  Realtek ALC236 headphones (3.5mm jack), PipeWire 1.0.5 / PulseAudio 15.

Pipeline:
    1. cv2.VideoCapture at 640x480 / 30 fps.
    2. MediaPipe Hands (model_complexity=0, min_detection=0.6, min_tracking=0.5)
       - draws 2 hands if present, uses ONLY the first hand for prediction.
       - fingertip landmarks (4, 8, 12, 16, 20) -> RED   (BGR 0,0,255)
       - all other landmarks + all bone connections -> YELLOW (BGR 0,255,255)
    3. RandomForest predict on 42 features (x,y for 21 landmarks).
    4. Require N consecutive identical predictions (default 10) before acting.
    5. On stable sign, send the label to Gemini 2.5-flash, which returns a
       <=12-word TTS-ready sentence. The Gemini call is wrapped in try/except;
       on any failure (no key, network down, API error) it falls back to
       "Detected sign: <label>" so the loop NEVER crashes.
       - Gemini is configured to detect if the label is in Hindi/Marathi script
         and output the sentence in the same language.
    6. Speak the sentence via TTS + ffplay.
       - TTS provider options:
         * edge-tts (default, free, English-only): en-US-AndrewNeural voice
         * ElevenLabs (optional, requires API key): supports Hindi, Marathi, English
           with automatic language detection and appropriate model selection.
       - The whole Gemini->TTS->playback chain runs in a daemon worker thread
         driven by a queue.Queue — the main video loop never blocks on audio.
       - Anti-echo: while audio is playing, the main loop PAUSES webcam capture
         (mic cannot "hear" speakers via the same capture loop), then after
         playback ends it reads & discards 5 buffered frames so the next shown
         frame is fresh (not stale buffered data).
       - Anti-crackle: audio playback happens off the main thread, so OpenCV's
         imshow loop keeps a steady cadence -> no buffer underruns. ffplay is
         launched with `-ar 48000` to lock the PipeWire sink to 48 kHz.
    7. If no hand is detected for >=1 second, the displayed label is cleared.
    8. FPS is printed every 30 frames so the user can verify real-time perf.
    9. Press 'q' to quit.

CLI flags:
    --no-gemini       skip the Gemini API call (use plain "Detected sign: <label>")
    --no-tts          skip TTS playback entirely (silent testing)
    --tts-provider    TTS provider: "edge" (free, English-only) or "elevenlabs" (supports Hindi/Marathi)
    --stable-frames N number of consecutive identical predictions before acting (default 10)
    --camera IDX      camera index (default 0)
    --model PATH      path to the trained .pkl bundle (default: sign_model.pkl)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import pickle
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np


# --------------------------------------------------------------------------- #
# Constants — colors in BGR (OpenCV convention), NOT RGB.
# --------------------------------------------------------------------------- #
FINGERTIP_IDS = {4, 8, 12, 16, 20}     # thumb tip, index, middle, ring, pinky
RED_BGR = (0, 0, 255)                   # solid RED for fingertips
YELLOW_BGR = (0, 255, 255)             # YELLOW for all other landmarks + bones

FRAME_W = 640
FRAME_H = 480
TARGET_FPS = 30

N_STABLE_FRAMES_DEFAULT = 10
NO_HAND_CLEAR_SECONDS = 1.0
BUFFER_FLUSH_FRAMES = 5
FPS_REPORT_EVERY = 30

DEFAULT_MODEL_PATH = "sign_model.pkl"
GEMINI_MODEL = "gemini-2.5-flash"
TTS_VOICE = "en-US-AndrewNeural"
TTS_AUDIO_RATE = 48000  # Must match PipeWire/PulseAudio sink rate
TTS_AUDIO_CHANNELS = 2  # Stereo for better compatibility

# TTS Provider: "edge" (free, edge-tts) or "elevenlabs" (requires API key, supports Hindi/Marathi)
DEFAULT_TTS_PROVIDER = "edge"

# Language configuration
SUPPORTED_LANGUAGES = ["english", "hindi", "marathi"]
LANGUAGE_PATTERNS = {
    "hindi": r"[\u0900-\u097F]",  # Devanagari script
    "marathi": r"[\u0900-\u097F]",  # Devanagari script (same as Hindi)
}

GEMINI_PROMPT = (
    "You are an assistant that converts a sign-language label into a short, "
    "natural, text-to-speech-ready sentence. Rules:\n"
    "1. Output ONLY the sentence, with no quotes, no preamble, no trailing punctuation noise.\n"
    "2. At most 12 words.\n"
    "3. If the label is in Hindi or Marathi script, output the sentence in the same language.\n"
    "4. Otherwise, use simple, conversational English.\n"
    f"Sign label: \"{{label}}\"\n"
    "Sentence:"
)

WINDOW_NAME = "Sign Language Detector"


# --------------------------------------------------------------------------- #
# SpeechWorker — runs the Gemini call AND TTS playback off the main thread.
# Two events let the main loop know exactly what state the worker is in:
#   is_processing  -> True while ANY work is happening (Gemini call, TTS gen,
#                     or audio playback). Used to prevent re-enqueue spam.
#   is_playing     -> True ONLY while audio is physically playing through the
#                     speakers. The main loop pauses webcam capture during this
#                     window so the Realtek mic cannot pick up the speakers
#                     (anti-echo) and so OpenCV's buffer doesn't accumulate
#                     stale frames (we flush 5 frames on resume).
# --------------------------------------------------------------------------- #
class SpeechWorker:
    def __init__(self, use_gemini: bool, use_tts: bool, gemini_client, tts_provider: str = "edge", elevenlabs_client=None) -> None:
        self.queue: "queue.Queue[str]" = queue.Queue()
        self.use_gemini = use_gemini
        self.use_tts = use_tts
        self.gemini_client = gemini_client
        self.tts_provider = tts_provider
        self.elevenlabs_client = elevenlabs_client
        self.is_processing = threading.Event()
        self.is_playing = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="SpeechWorker", daemon=True)
        self._thread.start()

    # ---- public API -------------------------------------------------------
    def enqueue(self, sign_label: str) -> bool:
        """Try to enqueue a sign label. Returns False if the worker is busy.

        We set is_processing HERE (before queue.put) instead of inside _run()
        so there is no window between the item landing on the queue and the
        worker picking it up during which a duplicate enqueue could slip in.
        The worker's own is_processing.set() in _run() is then a no-op
        (Event.set is idempotent).
        """
        if self.is_processing.is_set() or self._stop.is_set():
            return False
        self.is_processing.set()
        self.queue.put(sign_label)
        return True

    def shutdown(self) -> None:
        self._stop.set()
        self.queue.put(None)  # sentinel to unblock the get()

    # ---- internal worker loop ---------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            sign_label = self.queue.get()  # blocks until item available
            if sign_label is None:
                break
            self.is_processing.set()
            try:
                sentence = self._build_sentence(sign_label)
                if self.use_tts and sentence:
                    self.is_playing.set()
                    try:
                        self._speak(sentence)
                    except Exception as exc:
                        print(f"[TTS-ERROR] {exc}", flush=True)
                    finally:
                        self.is_playing.clear()
            except Exception as exc:
                print(f"[WORKER-ERROR] {exc}", flush=True)
            finally:
                self.is_processing.clear()
                self.queue.task_done()

    # ---- Gemini -----------------------------------------------------------
    def _build_sentence(self, sign_label: str) -> str:
        """Return a natural TTS sentence, with safe fallbacks."""
        if not self.use_gemini or self.gemini_client is None:
            return f"Detected sign: {sign_label}"
        try:
            prompt = GEMINI_PROMPT.format(label=sign_label)
            response = self.gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
            text = (response.text or "").strip().strip('"').strip()
            if not text:
                return f"Detected sign: {sign_label}"
            return text
        except Exception as exc:
            # Network down / bad key / quota / etc — never crash the loop.
            print(f"[GEMINI-ERROR] {exc} -- using fallback label", flush=True)
            return f"Detected sign: {sign_label}"

    # ---- TTS -------------------------------------------------------------
    def _speak(self, text: str) -> None:
        """Route to ElevenLabs or edge-tts based on configuration, then play with anti-crackle settings.

        Anti-crackle strategy (optimized for real-time on weak CPUs):
          * Runs inside the worker thread (NOT the OpenCV loop) so video frame
            cadence is unaffected by audio device I/O latency.
          * `-ar 48000` forces output sample rate to match PipeWire/PulseAudio default.
            Mismatched rates cause PipeWire's resampler to reclock on the fly, which
            is the #1 cause of periodic pops/crackle on weak CPUs.
          * `-ac 2` forces stereo output for better sink compatibility.
          * `-af aresample=async=1:first_pts=0` enables async resampling to handle
            timing mismatches without buffer underruns.
          * `-threads 1` limits ffplay to single-thread to avoid CPU contention on 2-core systems.
          * `-fast` enables faster decoding at minimal quality cost.
          * `-nodisp -autoexit` prevents UI and auto-exits after playback.
          * `-loglevel error` suppresses chatter but shows actual errors.

        Anti-echo strategy:
          * Main loop pauses webcam capture while is_playing is set (see main()).
          * This prevents the Realtek ALC236 mic from picking up speaker output.

        To verify the sink rate from the shell:
            pactl list short sinks
            pw-metadata -n settings        # look for the default clock rate
        """
        # Route to appropriate TTS provider
        if self.tts_provider == "elevenlabs" and self.elevenlabs_client is not None:
            self._speak_elevenlabs(text)
        else:
            self._speak_edge_tts(text)

    # ---- ElevenLabs TTS ----------------------------------------------------
    def _speak_elevenlabs(self, text: str) -> None:
        """Generate audio via ElevenLabs, play it via ffplay with anti-crackle settings, cleanup.

        ElevenLabs supports Hindi, Marathi, English, and many other languages with high quality.
        Falls back to edge-tts if ElevenLabs fails or is not configured.

        Anti-crackle strategy (same as edge-tts):
          * Runs inside the worker thread (NOT the OpenCV loop)
          * Sample rate locked to 48 kHz
          * Stereo output, async resampling, single-threaded ffplay
        """
        if self.elevenlabs_client is None:
            print("[TTS-INFO] ElevenLabs client not available, falling back to edge-tts")
            self._speak_edge_tts(text)
            return

        # Detect language for voice selection
        detected_lang = detect_language(text)
        print(f"[TTS-INFO] Detected language: {detected_lang} for text: {text[:50]}...")

        fd, mp3_path = tempfile.mkstemp(suffix=".mp3", prefix="tts_eleven_")
        os.close(fd)

        try:
            # Generate audio with ElevenLabs
            # Use auto voice selection based on language
            try:
                from elevenlabs import VoiceSettings

                # Language to ElevenLabs model mapping
                lang_model_map = {
                    "hindi": "eleven_multilingual_v2",
                    "marathi": "eleven_multilingual_v2",
                    "english": "eleven_turbo_v2_5",
                }

                model_id = lang_model_map.get(detected_lang, "eleven_multilingual_v2")

                # Generate audio
                audio = self.elevenlabs_client.generate(
                    text=text,
                    model=model_id,
                    voice_settings=VoiceSettings(
                        stability=0.5,
                        similarity_boost=0.75,
                    )
                )

                # Save to file
                with open(mp3_path, "wb") as f:
                    for chunk in audio:
                        f.write(chunk)

                if not os.path.exists(mp3_path) or os.path.getsize(mp3_path) == 0:
                    print(f"[TTS-ERROR] ElevenLabs produced no audio for: {text!r}", flush=True)
                    print("[TTS-INFO] Falling back to edge-tts")
                    self._speak_edge_tts(text)
                    return

                print(f"[TTS-INFO] ElevenLabs audio generated: {os.path.getsize(mp3_path) / 1024:.1f} KB")

            except Exception as exc:
                print(f"[TTS-ERROR] ElevenLabs generation failed: {exc}", flush=True)
                print("[TTS-INFO] Falling back to edge-tts")
                self._speak_edge_tts(text)
                return

            # Play with anti-crackle settings
            subprocess.run(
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
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            try:
                if os.path.exists(mp3_path):
                    os.remove(mp3_path)
            except OSError:
                pass

    def _speak_edge_tts(self, text: str) -> None:
        """Edge-tts fallback method (original implementation)."""
        fd, mp3_path = tempfile.mkstemp(suffix=".mp3", prefix="tts_edge_")
        os.close(fd)
        try:
            import edge_tts
            communicate = edge_tts.Communicate(text, voice=TTS_VOICE)
            asyncio.run(communicate.save(mp3_path))

            if not os.path.exists(mp3_path) or os.path.getsize(mp3_path) == 0:
                print(f"[TTS-ERROR] edge-tts produced no audio for: {text!r}", flush=True)
                return

            subprocess.run(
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
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            try:
                if os.path.exists(mp3_path):
                    os.remove(mp3_path)
            except OSError:
                pass


# --------------------------------------------------------------------------- #
# Drawing — custom (NOT mp_drawing.draw_landmarks) so we can color fingertips
# RED and everything else YELLOW.
# --------------------------------------------------------------------------- #
def draw_hand(frame: np.ndarray, hand_landmarks) -> None:
    """Draw bones (YELLOW) and landmarks (fingertips RED, others YELLOW).

    Operates in-place on `frame`. Low thickness / small radius keep draw cost
    low on the E2-9000 (a 2-core Stoney Ridge).
    """
    h, w, _ = frame.shape
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]

    # Bone connections — all YELLOW, thin (thickness=1).
    for start_idx, end_idx in mp.solutions.hands.HAND_CONNECTIONS:
        cv2.line(frame, pts[start_idx], pts[end_idx], YELLOW_BGR, thickness=1, lineType=cv2.LINE_4)

    # Landmark points — RED for fingertips, YELLOW for others.
    for idx, (x, y) in enumerate(pts):
        if idx in FINGERTIP_IDS:
            cv2.circle(frame, (x, y), radius=4, color=RED_BGR, thickness=-1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(frame, (x, y), radius=2, color=YELLOW_BGR, thickness=-1, lineType=cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Model loader + Gemini client factory + ElevenLabs client factory.
# --------------------------------------------------------------------------- #
def load_model_bundle(path: str):
    if not os.path.exists(path):
        print(f"[ERROR] Model bundle '{path}' not found. Run train.py first.")
        sys.exit(1)
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["label_encoder"]


def detect_language(text: str) -> str:
    """Detect if text is in Hindi, Marathi, or English based on Unicode patterns."""
    # Check for Devanagari script (Hindi/Marathi)
    if re.search(r"[\u0900-\u097F]", text):
        # Can't reliably distinguish Hindi from Marathi purely by script
        # Default to Hindi for Devanagari (user can override if needed)
        return "hindi"
    return "english"


def build_gemini_client(use_gemini: bool):
    """Return a google-genai Client, or None if disabled / unavailable."""
    if not use_gemini:
        print("[INFO] --no-gemini set: using plain 'Detected sign: <label>' fallback.")
        return None
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("[WARN] GEMINI_API_KEY env var not set. Falling back to plain labels.")
        return None
    try:
        from google import genai  # the new google-genai SDK
        client = genai.Client(api_key=api_key)
        print("[INFO] Gemini client initialised (model: gemini-2.5-flash).")
        return client
    except Exception as exc:
        print(f"[WARN] Could not init Gemini client: {exc}. Falling back to plain labels.")
        return None


def build_elevenlabs_client(use_elevenlabs: bool):
    """Return an ElevenLabs client, or None if disabled / unavailable."""
    if not use_elevenlabs:
        print("[INFO] ElevenLabs TTS disabled; using edge-tts instead.")
        return None
    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        print("[WARN] ELEVENLABS_API_KEY env var not set. Falling back to edge-tts.")
        return None
    try:
        from elevenlabs import ElevenLabs
        client = ElevenLabs(api_key=api_key)
        print("[INFO] ElevenLabs client initialised (supports Hindi, Marathi, English).")
        return client
    except Exception as exc:
        print(f"[WARN] Could not init ElevenLabs client: {exc}. Falling back to edge-tts.")
        return None


def extract_features_from_hand(hand_landmarks) -> np.ndarray:
    """Return shape (1, 42) feature vector for the RandomForest model."""
    feats: list[float] = []
    for lm in hand_landmarks.landmark:
        feats.extend([lm.x, lm.y])
    return np.asarray(feats, dtype=np.float32).reshape(1, -1)


# --------------------------------------------------------------------------- #
# Main loop.
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time sign-language detection (Zorin OS 18.1 target).")
    p.add_argument("--no-gemini", action="store_true", help="Skip Gemini API call (use plain label fallback).")
    p.add_argument("--no-tts", action="store_true", help="Skip TTS playback (silent testing).")
    p.add_argument("--tts-provider", choices=["edge", "elevenlabs"], default=DEFAULT_TTS_PROVIDER,
                   help=f"TTS provider: 'edge' (free, English only) or 'elevenlabs' (requires API key, supports Hindi/Marathi) (default {DEFAULT_TTS_PROVIDER}).")
    p.add_argument("--stable-frames", type=int, default=N_STABLE_FRAMES_DEFAULT,
                   help=f"Consecutive identical predictions needed before acting (default {N_STABLE_FRAMES_DEFAULT}).")
    p.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0).")
    p.add_argument("--model", default=DEFAULT_MODEL_PATH, help=f"Path to .pkl bundle (default {DEFAULT_MODEL_PATH}).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Load model + label encoder.
    model, label_encoder = load_model_bundle(args.model)
    print(f"[INFO] Loaded model from '{args.model}'. Known classes: {list(label_encoder.classes_)}")

    # 2. Init Gemini client (or None).
    gemini_client = build_gemini_client(use_gemini=not args.no_gemini)

    # 3. Init ElevenLabs client (or None) if using elevenlabs provider.
    use_elevenlabs = (args.tts_provider == "elevenlabs")
    elevenlabs_client = build_elevenlabs_client(use_elevenlabs=use_elevenlabs)

    # 4. Start the speech worker (Gemini -> TTS -> ffplay) on a daemon thread.
    speech_worker = SpeechWorker(
        use_gemini=not args.no_gemini,
        use_tts=not args.no_tts,
        gemini_client=gemini_client,
        tts_provider=args.tts_provider,
        elevenlabs_client=elevenlabs_client,
    )

    # 5. Open webcam at 640x480 / 30 fps.
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera index {args.camera}.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    print(f"[INFO] Webcam opened at {FRAME_W}x{FRAME_H} @ {TARGET_FPS} fps target (camera idx {args.camera}).")

    # 5. MediaPipe Hands — lite model, 2 hands drawn, first hand predicted.
    with mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:

        # ---- runtime state ----
        prediction_history: deque[str] = deque(maxlen=args.stable_frames)
        last_spoken: Optional[str] = None                # last label we triggered TTS for
        stable_label: Optional[str] = None               # currently displayed/stable label
        last_hand_time: float = time.time()
        was_playing: bool = False                        # for detecting playback->resume edge
        last_frame_for_overlay: Optional[np.ndarray] = None

        # ---- FPS counter ----
        frame_count: int = 0
        fps_window_start: float = time.time()

        print("[INFO] Running. Press 'q' in the window to quit.")

        try:
            while True:
                # ----- Anti-echo pause window -----
                playing_now = speech_worker.is_playing.is_set()
                if playing_now:
                    # Don't read from the camera while speakers are active — the
                    # Realtek ALC236 mic would otherwise pick up the speaker output
                    # and we'd loop. Just show the last frame with a "Speaking..."
                    # overlay so the user has feedback.
                    was_playing = True
                    overlay_frame = last_frame_for_overlay.copy() if last_frame_for_overlay is not None else \
                        np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
                    cv2.rectangle(overlay_frame, (0, 0), (FRAME_W, 40), (0, 0, 0), -1)
                    cv2.putText(overlay_frame, "Speaking...", (12, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow(WINDOW_NAME, overlay_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                    continue

                if was_playing and not playing_now:
                    # Just finished playback — flush 5 buffered frames so the
                    # next shown frame is fresh (not stale data from while capture
                    # was paused). cap.grab() is cheaper than cap.read() because
                    # it skips decode.
                    for _ in range(BUFFER_FLUSH_FRAMES):
                        cap.grab()
                    was_playing = False

                # ----- Read a fresh frame -----
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("[WARN] Empty frame from camera, retrying ...")
                    continue

                # We ALWAYS process at 640x480 — never upscale (CPU is too weak).
                # If the camera ignored our resolution request, resize defensively.
                if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
                    frame = cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)

                # ----- MediaPipe inference -----
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                current_prediction: Optional[str] = None

                if results.multi_hand_landmarks:
                    # Draw ALL hands (we promised the user two hands visible),
                    # but predict on ONLY the first one (the spec requirement).
                    for hand_landmarks in results.multi_hand_landmarks:
                        draw_hand(frame, hand_landmarks)

                    first_hand = results.multi_hand_landmarks[0]
                    feats = extract_features_from_hand(first_hand)
                    pred_idx = int(model.predict(feats)[0])
                    current_prediction = str(label_encoder.inverse_transform([pred_idx])[0])

                    last_hand_time = time.time()
                    prediction_history.append(current_prediction)

                    # ---- Stability check ----
                    if (len(prediction_history) == args.stable_frames
                            and len(set(prediction_history)) == 1
                            and current_prediction != last_spoken
                            and not speech_worker.is_processing.is_set()):
                        if speech_worker.enqueue(current_prediction):
                            last_spoken = current_prediction
                            stable_label = current_prediction
                else:
                    # No hand detected.
                    if time.time() - last_hand_time > NO_HAND_CLEAR_SECONDS:
                        # Clear the displayed label and reset state so the same
                        # sign can be re-triggered after dropping the hand.
                        stable_label = None
                        last_spoken = None
                        prediction_history.clear()

                # ----- Overlay label -----
                overlay_text = ""
                if stable_label is not None:
                    overlay_text = f"Sign: {stable_label}"
                elif current_prediction is not None:
                    n = len(prediction_history)
                    overlay_text = f"Detecting... ({current_prediction}, {n}/{args.stable_frames})"
                elif time.time() - last_hand_time > NO_HAND_CLEAR_SECONDS:
                    overlay_text = "Show a sign"

                if overlay_text:
                    cv2.rectangle(frame, (0, 0), (FRAME_W, 40), (0, 0, 0), -1)
                    cv2.putText(frame, overlay_text, (12, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

                # ----- Show frame -----
                cv2.imshow(WINDOW_NAME, frame)
                last_frame_for_overlay = frame.copy()

                # ----- FPS reporting (every 30 frames) -----
                frame_count += 1
                if frame_count % FPS_REPORT_EVERY == 0:
                    elapsed = time.time() - fps_window_start
                    fps = FPS_REPORT_EVERY / elapsed if elapsed > 0 else 0.0
                    print(f"[FPS] {fps:.1f}  (last {FPS_REPORT_EVERY} frames in {elapsed:.2f}s)", flush=True)
                    fps_window_start = time.time()

                # ----- Quit -----
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            speech_worker.shutdown()
            cap.release()
            cv2.destroyAllWindows()
            print("[INFO] Clean exit.")


if __name__ == "__main__":
    main()

# Sign Language Detector — Zorin OS 18.1 Edition

A real-time sign-language detection application designed for a **very constrained
AMD E2-9000 laptop** (2 cores, 3.6 GiB RAM, no swap, no GPU acceleration).
The pipeline uses MediaPipe Hands (lite model) for landmark extraction, a
scikit-learn RandomForest for classification, Google Gemini 2.5-flash for
repackaging the detected sign into a natural TTS-ready sentence, and edge-tts
+ ffplay for clean neural speech. The audio playback path is engineered for
no echo and no crackle on the target hardware (see §6 below).

---

## 1. Target System (fixed)

| Component | Spec |
|---|---|
| OS | Zorin OS 18.1 (Ubuntu 24.04 "noble" base), Kernel 7.0.0-38-generic, x86-64, UEFI |
| CPU | AMD E2-9000 RADEON R2 — 2 cores / 2 threads, base 1.8 GHz, boost ~2.2 GHz (Stoney Ridge) |
| RAM | 3.6 GiB total, ~1.4 GiB free, **NO SWAP** configured |
| GPU | AMD Radeon R2 integrated, shared memory, no CUDA, no OpenCL |
| Audio | Realtek ALC236 (card 1, "HD-Audio Generic"), PipeWire 1.0.5 + PulseAudio 15.0.0 compatibility layer |
| Webcam | Syntek EasyCamera (USB `174f:116a`), max 720p / 30 fps |
| Display | 1366x768 eDP, Xfce 4.20 |
| Python | 3.12.3 (system) |
| Disk | 155 GB free on `/` |

The application is tuned around these constraints: webcam is processed at
640x480 (never higher), MediaPipe runs the lite `model_complexity=0` graph,
no TensorFlow / PyTorch / ultralytics is imported anywhere, and the predicted
label must be stable for N consecutive frames before TTS fires (prevents
flicker and false triggers).

---

## 2. Architecture Overview

```
                    ┌──────────────────────────────────────────────┐
                    │              main thread                     │
                    │  cv2.VideoCapture(640x480@30)                 │
                    │  MediaPipe Hands (model_complexity=0)        │
                    │  ──> draw landmarks (RED fingertips,         │
                    │       YELLOW bones + other landmarks)       │
                    │  ──> predict on first hand only              │
                    │  ──> N-frame stability window               │
                    │  ──> enqueue sign to SpeechWorker           │
                    │  ──> pause capture during audio playback     │
                    │       (anti-echo)                            │
                    │  ──> flush 5 buffered frames on resume      │
                    │  ──> cv2.imshow + cv2.waitKey(1)             │
                    └───────────────┬──────────────────────────────┘
                                    │ queue.Queue
                    ┌───────────────▼──────────────────────────────┐
                    │        SpeechWorker daemon thread            │
                    │  Gemini 2.5-flash ─> ≤12-word sentence       │
                    │       (try/except → "Detected sign: <lbl>") │
                    │  edge-tts en-US-AndrewNeural ─> temp MP3     │
                    │  ffplay -ar 48000 -nodisp -autoexit          │
                    │       (audio playback off the main loop =   │
                    │        anti-crackle)                          │
                    └──────────────────────────────────────────────┘
```

---

## 3. Prerequisites (system packages)

### 3.1 Update apt and install ffmpeg

`ffplay` ships with the `ffmpeg` apt package. It is **not** a pip dependency.

```bash
sudo apt update
sudo apt install -y ffmpeg
```

Verify:

```bash
ffplay -version
ffmpeg -version
```

### 3.2 (Optional) PulseAudio utils for sink inspection

PipeWire 1.0.5 on Zorin OS 18.1 exposes a PulseAudio-compatible interface, so
`pactl` works out of the box. Install if missing:

```bash
sudo apt install -y pulseaudio-utils
```

---

## 4. Python Virtualenv Setup

The system Python on Zorin OS 18.1 is 3.12.3. **Do NOT install into the
system Python** — use a venv so apt-managed system packages don't break.

```bash
# from the project root (the folder containing requirements.txt)
sudo apt install -y python3-venv python3-pip
python3 -m venv .venv --system-site-packages=False
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Sanity check:

```bash
python -c "import cv2, mediapipe, sklearn, numpy, edge_tts; print('ok')"
# google-genai is imported lazily inside main.py, so test it separately:
python -c "from google import genai; print('ok')"
```

---

## 5. PipeWire / PulseAudio Audio Setup (anti-crackle + anti-echo)

The single biggest cause of audio crackle on this hardware is a sample-rate
mismatch between what ffplay delivers and what the PipeWire sink expects.
PipeWire on Zorin 18.1 defaults to **48 kHz**; we hard-code `-ar 48000` in
the `ffplay` subprocess call inside `main.py` to lock it.

### 5.1 List available sinks

```bash
pactl list short sinks
```

You will see something like:

```
0   alsa_output.pci-0000_00_01.1_hdmi-stereo-extra1   module-alsa-card.c   s32le 2ch 48000Hz   SUSPENDED
1   alsa_output.pci-0000_00_09.1_hdmi-stereo          module-alsa-card.c   s32le 2ch 48000Hz   RUNNING
2   alsa_output.pci-0000_00_03.1_analog-stereo        module-alsa-card.c   s32le 2ch 48000Hz   RUNNING
```

The `2  alsa_output.pci-0000_00_03.1_analog-stereo` row is your Realtek
ALC236 headphone jack — note the **sink name** (column 2).

### 5.2 Verify the default sink's clock rate (PipeWire metadata)

```bash
pw-metadata -n settings
```

Look for a `force-quantum` / `force-rate` entry. The default rate is normally
48000. If it isn't, you can set it for the running session:

```bash
pw-metadata -n settings 0 force.rate 48000
```

### 5.3 (Optional) Selecting a non-default sink

If you have multiple sinks (e.g., HDMI + headphone) and want TTS to go to a
specific sink, you can either:

* Set the default sink globally:
  ```bash
  pactl set-default-sink alsa_output.pci-0000_00_03.1_analog-stereo
  ```
* Or use `paplay -d <sink-name> file.wav` instead of `ffplay`. The code in
  `main.py` uses `ffplay` because it natively resamples to 48 kHz with
  `-ar`, which `paplay` does not — but you can swap it if you prefer.

### 5.4 Anti-echo strategy (why we pause capture during playback)

The Realtek ALC236 chip shares audio pathways between speakers and mic. If
the mic captures audio during TTS playback, you get a feedback loop. We
avoid this by **pausing webcam capture for the duration of audio playback**
and flushing 5 buffered frames on resume (see `BUFFER_FLUSH_FRAMES` in
`main.py`). For maximum safety we also recommend **wearing headphones** via
the 3.5 mm jack — the analog stereo sink above is exactly that path.

### 5.5 Anti-crackle strategy (why TTS playback is on a separate thread)

On a 2-core E2-9000, any blocking work inside the `cv2.imshow` loop causes
OpenCV to miss its frame cadence, which causes PipeWire's audio buffer to
underrun, which sounds like periodic clicks. The `SpeechWorker` daemon
thread isolates all audio device I/O from the video loop. ffplay is launched
with `-ar 48000` so no on-the-fly resampling happens.

---

## 6. Gemini API Key

The app reads the key from the `GEMINI_API_KEY` environment variable.

### 6.1 Get a key

1. Go to <https://aistudio.google.com/app/apikey>
2. Sign in with a Google account.
3. Click **Create API key**.
4. Copy the key (it starts with `AIza...`).

### 6.2 Set it in your shell (per session)

```bash
export GEMINI_API_KEY="AIza...your...key..."
```

To persist across sessions, add the same line to `~/.bashrc` (or `~/.zshrc`)
and `source` it.

### 6.3 Verify

```bash
echo "${GEMINI_API_KEY:0:8}..."   # shows just the first 8 chars, sanity check
```

If the key is missing or the network is down, `main.py` automatically falls
back to `"Detected sign: <label>"` (plain) — the loop never crashes.

You can also bypass Gemini entirely for pure local testing:

```bash
python main.py --no-gemini
```

---

## 6.5 ElevenLabs API Key (for Hindi/Marathi TTS)

The app supports ElevenLabs for high-quality multilingual TTS (Hindi, Marathi, English).
This is optional - the app defaults to edge-tts (free, English-only) if not configured.

### 6.5.1 Get a key

1. Go to <https://elevenlabs.io>
2. Sign up for an account (free tier available)
3. Navigate to API Keys section
4. Copy your API key

### 6.5.2 Set it in your shell (per session)

```bash
export ELEVENLABS_API_KEY="your_elevenlabs_api_key_here"
```

To persist across sessions, add the same line to `~/.bashrc` (or `~/.zshrc`)
and `source` it.

### 6.5.3 Verify

```bash
echo "${ELEVENLABS_API_KEY:0:8}..."   # shows just the first 8 chars, sanity check
```

### 6.5.4 Usage

To use ElevenLabs for TTS (supports Hindi, Marathi, English):

```bash
python main.py --tts-provider elevenlabs
```

If the key is missing or ElevenLabs fails, the app automatically falls back to edge-tts.

---

## 7. Dataset Layout (for training)

`train.py` reads from a directory tree like:

```
dataset/
├── hello/        <- one folder per label
│   ├── img01.jpg
│   ├── img02.jpg
│   └── ...
├── thank_you/
│   ├── img01.jpg
│   └── ...
├── yes/
│   └── ...
└── no/
    └── ...
```

Each image is treated as a **synthetic** sample. MediaPipe Hands is run on
each image, the **first detected hand's 21 landmarks** (x, y) are extracted
as a 42-feature vector, and the resulting matrix is fed to a
`RandomForestClassifier`. Images where MediaPipe detects no hand are
skipped (with a warning) so they don't pollute the training set.

Suggested synthetic sources:
* Kaggle "Sign Language MNIST" (CSVs you can render to PNGs)
* The [MediaPipe Hands Gallery](https://google.github.io/mediapipe/solutions/hands.html)
  demo images
* Frames you yourself grab from the webcam with a one-line capture script:
  ```bash
  # example: capture 50 frames into dataset/hello/
  mkdir -p dataset/hello
  python -c "import cv2,sys; c=cv2.VideoCapture(0); [c.read()[1] and cv2.imwrite(f'dataset/hello/{i:03d}.jpg', c.read()[1]) for i in range(50)]"
  ```

You need at least 2 classes with at least ~10-20 samples each for a
meaningful model.

---

## 8. Training

```bash
source .venv/bin/activate
python train.py
```

Or with custom paths:

```bash
python train.py --dataset dataset --output sign_model.pkl
```

You will see:

```
[INFO] Loading label 'hello' ...
        Kept 30 sample(s); skipped 2 (no hand detected).
[INFO] Loading label 'thank_you' ...
        Kept 28 sample(s); skipped 1 (no hand detected).
...
[INFO] Training RandomForestClassifier ...

============================================================
Train accuracy : 1.0000
Test  accuracy : 0.9167
============================================================

Per-class classification report (test set):
              precision    recall  f1-score   support
       hello       1.00      0.83      0.91         6
   thank_you       0.83      1.00      0.91         5
...
```

The model and label encoder are bundled into a single `sign_model.pkl`
(typically 100-500 KB — perfectly within RAM budget).

---

## 9. Running the Real-Time Loop

```bash
source .venv/bin/activate
export GEMINI_API_KEY="AIza..."    # only if you didn't add it to ~/.bashrc
python main.py
```

### 9.1 CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--no-gemini` | off | Skip the Gemini API call; use plain `Detected sign: <label>` text. |
| `--no-tts` | off | Skip TTS playback entirely (silent testing). |
| `--tts-provider` | `edge` | TTS provider: `edge` (free, English-only) or `elevenlabs` (requires API key, supports Hindi/Marathi). |
| `--stable-frames N` | 10 | Consecutive identical predictions needed before TTS fires. |
| `--camera IDX` | 0 | OpenCV camera index (try 1, 2 ... if 0 doesn't work). |
| `--model PATH` | `sign_model.pkl` | Path to trained model bundle. |

### 9.2 Examples

Pure local sanity check (no API, no audio):

```bash
python main.py --no-gemini --no-tts
```

Test audio playback (without running full app):

```bash
python test_audio.py
```

Real run with everything on (English TTS via edge-tts):

```bash
python main.py
```

Real run with ElevenLabs multilingual TTS (Hindi, Marathi, English):

```bash
export ELEVENLABS_API_KEY="your_key_here"
python main.py --tts-provider elevenlabs
```

Tighten stability window (useful if predictions flicker):

```bash
python main.py --stable-frames 15
```

### 9.3 In-window controls

* **`q`** — quit.
* On-screen overlays: `Sign: <label>` (stable), `Detecting... (<label>, N/10)`
  (building up stability), `Show a sign` (no hand for >1 second), `Speaking...`
  (audio is playing — capture paused for anti-echo).

### 9.4 FPS verification

Every 30 frames the script prints:

```
[FPS] 14.7  (last 30 frames in 2.04s)
```

On the E2-9000 expect roughly **8-15 FPS** when MediaPipe is actively
tracking a hand and ~22-28 FPS when no hand is in frame (cheaper inference
path). Anything below ~6 FPS will feel laggy — use `--no-gemini --no-tts` to
isolate whether the bottleneck is the Gemini call or MediaPipe.

---

## 10. Hardware-Specific Notes (READ THESE)

### 10.1 No swap → keep the app lightweight

The machine has **3.6 GiB RAM, NO swap**. If the app's RSS exceeds ~600 MB,
the OOM killer will start killing processes (and may kill your shell). To
monitor:

```bash
watch -n 2 "ps -o rss,cmd -p $(pgrep -f main.py) | head"
```

The app's design choices that keep RSS low:
* No TensorFlow / PyTorch / ultralytics imports.
* MediaPipe `model_complexity=0` (lite graph, ~3-4 MB on disk).
* RandomForest with 100 trees (inference is a handful of microseconds per
  sample; the trained model fits in <1 MB).
* Webcam processed at 640x480 (no upscales).
* TTS temp MP3 files are deleted immediately after playback.

### 10.2 Battery health ~47% → expect thermal throttling if run >30 min

If you're running on battery, the E2-9000 will throttle after ~30 minutes of
continuous load and the FPS will dip by ~30%. **Plug the laptop in** for
extended sessions. You can monitor:

```bash
# battery health / state
upower -i $(upower -e | grep BAT) | grep -E "state|percentage|energy-rate"

# current CPU freq
watch -n 1 cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq
```

### 10.3 Idle temp 53 °C → use a cooling pad

The Stoney Ridge SoC idles around 50-55 °C and hits 75-85 °C under sustained
load. The camera + MediaPipe + TTS pipeline pegs both cores at ~80% each, so
the case **will** get hot. Use a cooling pad or elevate the laptop. To
monitor:

```bash
# sensors (install if missing: sudo apt install lm-sensors)
sensors
```

If `sensors` returns nothing for temperature:

```bash
sudo sensors-detect --auto
```

### 10.4 GPU has no acceleration

There is **no CUDA, no OpenCL, no ROCm** for the Radeon R2 iGPU on this
kernel. All inference is CPU-bound. Do not try to "fix" low FPS by installing
GPU drivers — there is no driver path that helps here.

### 10.5 Webcam warm-up

The Syntek EasyCamera (`174f:116a`) sometimes returns empty frames for the
first ~1 second after `cv2.VideoCapture` opens. The script logs
`[WARN] Empty frame from camera, retrying ...` and continues — it self-heals
within a few seconds. If the camera never produces frames:

```bash
# verify device exists
lsusb | grep 174f:116a

# verify v4l2 sees it
sudo apt install v4l-utils
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats
```

---

## 11. Troubleshooting

### "Could not open camera index 0"

Try other indices:

```bash
python main.py --camera 1
python main.py --camera 2
```

Check what `/dev/video*` devices exist:

```bash
ls -la /dev/video*
```

If the Syntek camera shows up but you can't open it, another process (often
a browser tab with an active WebRTC session) may be holding it. Close all
browser tabs that use the camera and retry.

### Audio crackle / pops

The application uses optimized ffplay settings to prevent crackling on weak CPUs:
- Sample rate locked to 48 kHz (matches PipeWire default)
- Stereo output for better sink compatibility
- Async resampling to handle timing mismatches
- Single-threaded ffplay to avoid CPU contention
- Fast decoding mode

If you still hear crackling:
1. Confirm PipeWire sink rate is 48 kHz:
   ```bash
   pw-metadata -n settings
   pactl list short sinks
   ```
   Both should report 48000.
2. If your headphone jack isn't the default sink, set it:
   ```bash
   pactl set-default-sink alsa_output.pci-0000_00_03.1_analog-stereo
   ```
   (substitute the actual sink name from `pactl list short sinks`).
3. Wear headphones — the on-laptop speakers couple strongly into the ALC236
   mic path and cause crackle even with the pause-resume logic.
4. Close other CPU-intensive applications (browsers, etc.) to free up cores.
5. Test audio playback with the test script:
   ```bash
   python test_audio.py
   ```

### Echo loop (TTS speaks, mic picks it up, TTS speaks again ...)

The anti-echo logic in `main.py` pauses webcam capture during audio
playback, so the loop should never re-trigger on its own audio. If you still
see an echo loop:
* You almost certainly have the on-laptop speakers routed as the output
  sink. Switch to the 3.5 mm headphone jack (see §5.3 above).
* Verify the `is_playing` pause is happening: during TTS the on-screen text
  should change to `Speaking...` and the frame should freeze for the
  duration of the sentence. If it doesn't, the SpeechWorker daemon thread
  has died — check stderr for `[TTS-ERROR]` or `[WORKER-ERROR]` lines.

### `edge-tts` fails with network error

`edge-tts` calls Microsoft's public TTS endpoint over the internet. If you're
offline or behind a restrictive firewall, TTS will silently fail (the worker
prints `[TTS-ERROR]` and the loop continues). You can fall back to silent
testing:

```bash
python main.py --no-tts
```

### Gemini call fails / 429 / quota

If you exceed the free-tier quota, the Gemini SDK raises an exception that
the SpeechWorker catches — the worker then falls back to
`"Detected sign: <label>"` and continues. No crash. Same for network-down
and missing-key scenarios.

### MediaPipe reports "no hand" constantly

* Lighting: the Syntek camera has poor low-light performance. Aim for
  daylight or a desk lamp aimed at the wall behind the laptop (not directly
  at the camera).
* Background: a cluttered background drops MediaPipe's confidence below 0.6.
  Use a plain wall if possible.
* Hand distance: at 640x480 you should fill ~30% of the frame with your
  hand. Too small = missed detection; too large = parts of the hand exit
  frame and landmarks become unstable.

### FPS is much lower than 10

* Make sure nothing else heavy is running:
  ```bash
  top -o %CPU
  ```
  A web browser with several tabs can chew up the entire second core.
* Verify you're not accidentally loading a heavy model:
  ```bash
  python -c "import sys; [print(m) for m in ['tensorflow','torch','ultralytics'] if m in sys.modules]"
  ```
  This should print nothing.
* Drop `--stable-frames` to a smaller value (won't help FPS but reduces
  latency).
* As a last resort, run with `--no-gemini --no-tts` to confirm the
  bottleneck is MediaPipe itself, not the audio path.

---

## 12. Project Layout

```
sign-language-detector/
├── requirements.txt     # pinned deps for Python 3.12 / Ubuntu 24.04
├── train.py             # synthetic-data training pipeline -> sign_model.pkl
├── main.py              # real-time detection + Gemini + edge-tts + ffplay
├── test_audio.py        # standalone audio playback test
├── README.md            # this file
├── sign_model.pkl       # produced by train.py (after training)
├── tests/               # test suite
│   ├── happy_path_train.py   # training pipeline test
│   └── smoke_test_worker.py  # SpeechWorker threading test
└── dataset/             # YOU create this: dataset/<LABEL>/*.jpg
    ├── hello/
    ├── thank_you/
    └── ...
```

---

## 13. Quick Start (one-screen summary)

```bash
# 1. System packages
sudo apt update
sudo apt install -y ffmpeg python3-venv python3-pip pulseaudio-utils

# 2. venv
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 3. Audio sanity check (should show 48000 Hz sinks)
pactl list short sinks
pw-metadata -n settings

# 4. API keys (optional but recommended)
export GEMINI_API_KEY="AIza..."           # For natural language generation
export ELEVENLABS_API_KEY="your_key..."   # For Hindi/Marathi TTS (optional)

# 5. Build a dataset (see §7) and train
python train.py

# 6. Run (English TTS via edge-tts, free)
python main.py

# 7. Run with ElevenLabs (Hindi, Marathi, English support)
python main.py --tts-provider elevenlabs

# 8. Pure local sanity check (no API, no audio)
python main.py --no-gemini --no-tts
```

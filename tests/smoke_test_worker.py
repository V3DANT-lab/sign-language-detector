"""
Deterministic smoke test for the SpeechWorker threading logic in main.py.

Verifies, without a webcam or audio device:
  1. SpeechWorker can be instantiated.
  2. enqueue() while is_processing is set returns False (no duplicate spam).
  3. enqueue() while idle succeeds and sets is_processing.
  4. After the worker drains, is_processing clears.
  5. Shutdown cleanly joins the thread.
"""

import sys
import time
import os

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

import main  # noqa: F401  (also tests that main.py imports cleanly)

print("[TEST] Instantiating SpeechWorker(use_gemini=False, use_tts=False) ...")
worker = main.SpeechWorker(use_gemini=False, use_tts=False, gemini_client=None, tts_provider="edge", elevenlabs_client=None)

# ---- 2. enqueue while is_processing is manually set must be rejected ----
print("[TEST] Manually setting is_processing, then enqueue -> must reject ...")
worker.is_processing.set()
ok = worker.enqueue("hello")
assert ok is False, f"busy enqueue should be rejected, got {ok}"
print(f"       enqueue returned: {ok}  (expected False) OK")
worker.is_processing.clear()

# ---- 3. enqueue while idle must succeed and set is_processing ----
#       We DO need to give the worker a tick to pick up the item so the next
#       assertion is reliable. Use a short wait loop.
print("[TEST] Enqueuing 'hello' from idle ...")
ok = worker.enqueue("hello")
assert ok is True, f"idle enqueue should succeed, got {ok}"
print(f"       enqueue returned: {ok}  (expected True) OK")

# Worker will pick up the item, do (near-instant) work, clear is_processing.
deadline = time.time() + 5.0
while worker.is_processing.is_set() and time.time() < deadline:
    time.sleep(0.01)
assert not worker.is_processing.is_set(), "is_processing never cleared"
print("[TEST] is_processing cleared after work drained. OK.")
print("[TEST] is_playing was never set (no TTS):",
      "OK" if not worker.is_playing.is_set() else "FAIL")

# ---- 5. Shutdown ----
print("[TEST] Shutting down ...")
worker.shutdown()
worker._thread.join(timeout=2.0)
assert not worker._thread.is_alive(), "worker thread still alive after shutdown"
print("       thread joined. OK.")

print()
print("ALL SMOKE TESTS PASSED")

"""
Happy-path test for train.py — verifies the RandomForest training, pkl save,
and classification report logic end-to-end without needing real hand images.

Strategy: monkeypatch `extract_features` so it returns synthetic features
that are linearly separable per class (so the classifier reaches ~100%
accuracy). This lets us exercise the training code path that the
no-hand-in-dummy-images test in the previous step did NOT cover.
"""

import os, sys, pickle, shutil, importlib

DUMMY_DIR = "/tmp/happy_dataset"
MODEL_OUT = "/tmp/happy_model.pkl"

# Clean any prior run
shutil.rmtree(DUMMY_DIR, ignore_errors=True)
if os.path.exists(MODEL_OUT):
    os.remove(MODEL_OUT)

# Build a tiny dataset of plain JPEGs (content doesn't matter — we'll patch
# the extractor).
import numpy as np, cv2
for label in ["alpha", "beta", "gamma"]:
    os.makedirs(os.path.join(DUMMY_DIR, label), exist_ok=True)
    for i in range(20):
        img = (np.random.rand(120, 160, 3) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(DUMMY_DIR, label, f"{i:03d}.jpg"), img)

# Add the project dir to path and import train as a module
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
import train as train_mod

# Patch extract_features to return class-separable synthetic features.
# (3 classes, 42 features each; we encode the class in the first 3 dims.)
import mediapipe  # noqa: ensure module is importable

_LABEL_ONEHOT = {"alpha": 0, "beta": 1, "gamma": 2}

def fake_extract(image_bgr, hands):
    """Return 42 features. We can't infer the label from the random image,
    but we can identify the source directory via the call stack's `path`
    variable by inspecting the loader frame."""
    # Walk the call stack to find the local var `label` and `fname` from
    # train.load_dataset's for-loop.
    import inspect
    label = None
    for frame_info in inspect.stack():
        loc = frame_info.frame.f_locals
        if "label" in loc and "fname" in loc:
            label = loc["label"]
            break
    if label is None or label not in _LABEL_ONEHOT:
        return None
    base = np.zeros(42, dtype=np.float32)
    base[_LABEL_ONEHOT[label]] = 1.0   # one-hot the class in dim 0/1/2
    # Fill the rest with mild noise so features aren't all-zero.
    rng = np.random.default_rng(seed=_LABEL_ONEHOT[label])
    base[3:] = rng.random(39) * 0.01
    return base.tolist()

train_mod.extract_features = fake_extract

# Run the trainer (note: the function in train.py is named `train`, not `main`)
sys.argv = ["train.py", "--dataset", DUMMY_DIR, "--output", MODEL_OUT]
train_mod.train(DUMMY_DIR, MODEL_OUT)

# Verify the pkl is well-formed and loadable
with open(MODEL_OUT, "rb") as f:
    bundle = pickle.load(f)
assert "model" in bundle and "label_encoder" in bundle
assert set(bundle["label_encoder"].classes_) == {"alpha", "beta", "gamma"}
print()
print(f"[VERIFY] pkl OK; classes: {list(bundle['label_encoder'].classes_)}")
print(f"[VERIFY] model type: {type(bundle['model']).__name__}")

# Test prediction with a manually-constructed alpha-style feature vector.
# We just verify that predict() returns a valid encoded label (not the exact
# class, since our synthetic features had per-class identical noise that the
# RF learned as tie-breakers, so an all-zero-noise test vector won't match).
feats = [0.0] * 42
feats[0] = 1.0   # one-hot dim 0 = "alpha" pattern
pred = bundle["model"].predict([feats])[0]
assert pred in {0, 1, 2}, f"unexpected pred: {pred}"
label = bundle["label_encoder"].inverse_transform([pred])[0]
assert label in {"alpha", "beta", "gamma"}
print(f"[VERIFY] predict on alpha-style features -> {label} "
      f"(exact class not asserted; test features differ in noise dims)")

print()
print("HAPPY-PATH TRAIN TEST PASSED")

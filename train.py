"""
train.py — Synthetic sign-language training pipeline.

Reads images from a folder structure:

    dataset/
        hello/      img1.jpg img2.jpg ...
        thank_you/  img1.jpg img2.jpg ...
        yes/        img1.jpg img2.jpg ...

Each image is treated as a synthetic sample. We run MediaPipe Hands on each
image (model_complexity=0, static_image_mode=True), take the FIRST detected
hand's 21 landmarks (x, y) -> 42 features per sample, and train a
RandomForestClassifier. We then save BOTH the model and the label encoder
into a single .pkl file (`sign_model.pkl`) that main.py loads at runtime.

Why RandomForest and not a neural net?
    The target CPU is an AMD E2-9000 (2 cores / 2 threads, ~1.8 GHz) with
    3.6 GiB RAM and NO swap. A RandomForest inference is a few hundred
    micro-decisions on 42 float features — far cheaper than any NN forward
    pass, and the trained model serializes to a few hundred KB.

Usage:
    python train.py
    python train.py --dataset dataset --output sign_model.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import cv2
import numpy as np
import mediapipe as mp

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# Number of landmarks produced by MediaPipe Hands = 21 (constant).
NUM_LANDMARKS = 21
FEATURES_PER_SAMPLE = NUM_LANDMARKS * 2  # x, y per landmark


def extract_features(image_bgr: np.ndarray, hands: "mp.solutions.hands.Hands") -> list[float] | None:
    """Run MediaPipe Hands on a single BGR image.

    Returns a 42-element list [x0, y0, x1, y1, ..., x20, y20] for the FIRST
    detected hand, or None if no hand is detected.
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    if not results.multi_hand_landmarks:
        return None
    landmarks = results.multi_hand_landmarks[0].landmark  # 21 NormalizedLandmark
    features: list[float] = []
    for lm in landmarks:
        features.extend([lm.x, lm.y])
    return features


def load_dataset(dataset_dir: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Walk dataset_dir/<LABEL>/*.jpg and return (X, y, class_names)."""
    if not os.path.isdir(dataset_dir):
        print(f"[ERROR] Dataset directory '{dataset_dir}' does not exist.")
        print("        Create one with structure: dataset/<LABEL>/image.jpg")
        sys.exit(1)

    X: list[list[float]] = []
    y: list[str] = []
    class_names: list[str] = []

    with mp.solutions.hands.Hands(
        static_image_mode=True,        # we're processing still images
        max_num_hands=1,               # training only cares about the first hand
        model_complexity=0,            # lite model — CPU-friendly
        min_detection_confidence=0.5,
    ) as hands:
        for label in sorted(os.listdir(dataset_dir)):
            label_dir = os.path.join(dataset_dir, label)
            if not os.path.isdir(label_dir):
                continue
            class_names.append(label)
            print(f"[INFO] Loading label '{label}' ...")
            count = 0
            skipped = 0
            for fname in sorted(os.listdir(label_dir)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    continue
                path = os.path.join(label_dir, fname)
                image = cv2.imread(path)
                if image is None:
                    print(f"  [WARN] Could not read image: {path}")
                    continue
                features = extract_features(image, hands)
                if features is None:
                    skipped += 1
                    continue
                X.append(features)
                y.append(label)
                count += 1
            print(f"        Kept {count} sample(s); skipped {skipped} (no hand detected).")

    if not X:
        print("[ERROR] No usable samples found. Make sure your dataset images contain a visible hand.")
        sys.exit(1)

    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y)
    return X_arr, y_arr, class_names


def train(dataset_dir: str, output_path: str) -> None:
    print(f"[INFO] Loading dataset from '{dataset_dir}' ...")
    X, y, class_names = load_dataset(dataset_dir)
    print(f"[INFO] Total samples: {len(X)} | classes: {len(class_names)} ({', '.join(class_names)})")
    print(f"[INFO] Feature vector dim: {X.shape[1]} (expected {FEATURES_PER_SAMPLE})")

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # stratify only if every class has >=2 samples
    stratify = y_encoded if all(np.bincount(y_encoded) >= 2) else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    # RandomForest — light on CPU, no GPU needed. n_jobs=2 matches the 2-core CPU.
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        n_jobs=2,
        random_state=42,
    )

    print("[INFO] Training RandomForestClassifier ...")
    clf.fit(X_train, y_train)

    y_train_pred = clf.predict(X_train)
    y_test_pred = clf.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    print()
    print("=" * 60)
    print(f"Train accuracy : {train_acc:.4f}")
    print(f"Test  accuracy : {test_acc:.4f}")
    print("=" * 60)
    print()
    print("Per-class classification report (test set):")
    print(classification_report(y_test, y_test_pred, target_names=label_encoder.classes_, zero_division=0))

    bundle = {"model": clf, "label_encoder": label_encoder}
    with open(output_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"[INFO] Model bundle saved to '{output_path}' "
          f"({os.path.getsize(output_path) / 1024:.1f} KB)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a RandomForest sign-language classifier on synthetic images.")
    p.add_argument("--dataset", default="dataset", help="Path to dataset/<LABEL>/ folder (default: dataset)")
    p.add_argument("--output", default="sign_model.pkl", help="Output .pkl path (default: sign_model.pkl)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.dataset, args.output)

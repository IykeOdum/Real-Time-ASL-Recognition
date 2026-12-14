"""Live webcam demo for the eight-sign expansion model.

The model is trained on 252 values: median and standard deviation of 126
wrist-relative hand landmark values across five sampled frames. This script
uses the same landmark normalization and feature ordering.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from pathlib import Path
import sys
import time
import urllib.request

import cv2
import joblib
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "artifacts" / "asl_model.pkl"
DEFAULT_HAND_MODEL = ROOT / "artifacts" / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
FRAME_SAMPLE_SECONDS = 0.25
WINDOW_FRAMES = 5
SMOOTHING_PREDICTIONS = 3
EXPECTED_FEATURES = 252


def normalize_hand(hand_landmarks: list) -> np.ndarray:
    """Match the expansion notebook's wrist-relative, scale-normalized data."""
    points = np.asarray(
        [[point.x, point.y, point.z] for point in hand_landmarks],
        dtype=np.float32,
    )
    points -= points[0]
    scale = np.linalg.norm(points[:, :2], axis=1).max()
    return points / max(float(scale), 1e-6)


def frame_features(hand_landmarks: list[list]) -> np.ndarray | None:
    """Return the notebook's 126-value representation for one camera frame."""
    if not hand_landmarks:
        return None

    # Keep the notebook's image-left-to-right ordering and zero-fill a missing hand.
    ordered_hands = sorted(hand_landmarks, key=lambda hand: hand[0].x)[:2]
    arrays = [normalize_hand(hand) for hand in ordered_hands]
    while len(arrays) < 2:
        arrays.append(np.zeros((21, 3), dtype=np.float32))
    return np.concatenate(arrays).flatten()


def aggregate_window(frame_vectors: deque[np.ndarray]) -> np.ndarray:
    """Match the expansion notebook's median + standard-deviation features."""
    stacked = np.asarray(frame_vectors, dtype=np.float32)
    return np.concatenate([
        np.median(stacked, axis=0),
        np.std(stacked, axis=0),
    ]).astype(np.float32)


def load_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Expansion model not found: {path}\n"
            "Run the dataset expansion notebook, download its output ZIP, and "
            "copy asl_model.pkl into the artifacts folder. The old baseline "
            "asl_knn_model.pkl is not compatible with this demo."
        )
    model = joblib.load(path)
    feature_count = getattr(model, "n_features_in_", None)
    if feature_count is not None and feature_count != EXPECTED_FEATURES:
        raise ValueError(
            f"This model expects {feature_count} features, but the webcam demo "
            f"builds {EXPECTED_FEATURES}. Use the eight-sign expansion model."
        )
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError(
            f"The model at {path} does not provide predict_proba(), so it cannot "
            "run with this webcam demo. This usually means the artifact is stale. "
            "Rerun notebooks/ASL_Recognition_Dataset_Expansion.ipynb, download "
            "the newly generated asl_model.pkl, and replace this file. The "
            "notebook's SVM candidate enables probability estimates; do not try "
            "to fix this by changing the loaded model's probability setting, "
            "because calibration must be learned during training."
        )
    return model


def ensure_hand_model(path: Path) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading MediaPipe Hand Landmarker model...")
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the hand model to {path}. Download it manually "
            f"from {HAND_MODEL_URL} or pass --hand-model PATH."
        ) from exc


def draw_text_panel(frame: np.ndarray, lines: list[str]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.68
    line_height = 30
    padding = 12
    panel_height = padding * 2 + line_height * len(lines)
    cv2.rectangle(frame, (12, 12), (min(frame.shape[1] - 12, 560), panel_height),
                  (20, 25, 35), thickness=-1)
    for index, line in enumerate(lines):
        y = padding + 22 + index * line_height
        cv2.putText(frame, line, (24, y), font, font_scale,
                    (245, 247, 250), 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recognize one of the trained ASL signs from a webcam."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help=f"Expansion model path (default: {DEFAULT_MODEL})")
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL,
                        help=f"MediaPipe .task file (default: {DEFAULT_HAND_MODEL})")
    parser.add_argument("--camera", type=int, default=0,
                        help="OpenCV camera index (default: 0)")
    parser.add_argument("--min-confidence", type=float, default=0.0,
                        help="Show 'Uncertain' below this probability (default: 0)")
    args = parser.parse_args()

    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be between 0 and 1")

    model = load_model(args.model)
    ensure_hand_model(args.hand_model)

    classes = np.asarray(model.classes_)
    feature_window: deque[np.ndarray] = deque(maxlen=WINDOW_FRAMES)
    prediction_window: deque[tuple[str, float]] = deque(maxlen=SMOOTHING_PREDICTIONS)
    latest_label: str | None = None
    latest_confidence = 0.0
    last_sample_at = 0.0
    last_timestamp_ms = 0

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.hand_model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.4,
    )
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        capture.release()
        if sys.platform.startswith("linux"):
            try:
                running_in_wsl = "microsoft" in Path("/proc/version").read_text(
                    encoding="utf-8", errors="ignore"
                ).lower()
            except OSError:
                running_in_wsl = False
            if running_in_wsl:
                raise RuntimeError(
                    "No camera is available to OpenCV in WSL. WSL does not expose "
                    "the built-in Windows webcam as /dev/video0 by default. Run "
                    "this script with a Windows Python environment, or configure "
                    "USB/IP pass-through for a supported external USB camera."
                )
        raise RuntimeError(
            f"Could not open camera {args.camera}. Try another --camera index."
        )

    print("Webcam running. Press Q or Esc in the camera window to quit.")
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    print("Camera frame could not be read; stopping.")
                    break

                now = time.monotonic()
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb_frame),
                )
                timestamp_ms = max(int(now * 1000), last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(image, timestamp_ms)

                current_frame_features = frame_features(result.hand_landmarks)
                if current_frame_features is None:
                    feature_window.clear()
                    prediction_window.clear()
                    latest_label = None
                    latest_confidence = 0.0
                else:
                    # Sample about five times per second. The five samples span roughly one second.
                    if now - last_sample_at >= FRAME_SAMPLE_SECONDS:
                        feature_window.append(current_frame_features)
                        last_sample_at = now
                        if len(feature_window) == WINDOW_FRAMES:
                            video_features = aggregate_window(feature_window).reshape(1, -1)
                            probabilities = model.predict_proba(video_features)[0]
                            best_index = int(np.argmax(probabilities))
                            label = str(classes[best_index])
                            confidence = float(probabilities[best_index])
                            prediction_window.append((label, confidence))

                            counts = Counter(label for label, _ in prediction_window)
                            # On a tie, prefer the most recent prediction.
                            latest_label = next(
                                label for label, _ in reversed(prediction_window)
                                if counts[label] == max(counts.values())
                            )
                            latest_confidence = float(np.mean([
                                score for predicted, score in prediction_window
                                if predicted == latest_label
                            ]))

                # Draw the detected landmarks, then mirror only the displayed image.
                height, width = frame.shape[:2]
                for hand in result.hand_landmarks:
                    for point in hand:
                        x = int(point.x * width)
                        y = int(point.y * height)
                        cv2.circle(frame, (x, y), 3, (0, 220, 130), -1, cv2.LINE_AA)
                display_frame = cv2.flip(frame, 1)

                if current_frame_features is None:
                    lines = ["Sign: No hand detected", "Confidence: --"]
                elif len(feature_window) < WINDOW_FRAMES:
                    lines = ["Sign: Collecting frames...",
                             f"Window: {len(feature_window)}/{WINDOW_FRAMES}"]
                elif latest_label is not None:
                    if latest_confidence < args.min_confidence:
                        lines = [f"Sign: Uncertain (top: {latest_label})",
                                 f"Confidence: {latest_confidence:.0%}"]
                    else:
                        lines = [f"Sign: {latest_label}",
                                 f"Confidence: {latest_confidence:.0%}"]
                else:
                    lines = ["Sign: Waiting for prediction", "Confidence: --"]

                draw_text_panel(display_frame, lines)
                cv2.putText(display_frame, "Q / Esc: quit",
                            (18, display_frame.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (245, 247, 250), 1, cv2.LINE_AA)
                cv2.imshow("Real-Time ASL Recognition", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


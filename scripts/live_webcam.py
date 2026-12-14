"""Live webcam demo for the 133-feature Weighted Spatial SVM."""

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

from asl_features import frame_features

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "artifacts" / "asl_model.pkl"
DEFAULT_HAND_MODEL = ROOT / "artifacts" / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_POSE_MODEL = ROOT / "artifacts" / "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
FRAME_SAMPLE_SECONDS = 0.25
SMOOTHING_PREDICTIONS = 3
EXPECTED_FEATURES = 133


def load_model(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Weighted Spatial SVM not found: {path}. Run the weighted SVM notebook "
            "and copy its exported asl_model.pkl into artifacts."
        )
    model = joblib.load(path)
    if getattr(model, "n_features_in_", None) != EXPECTED_FEATURES:
        raise ValueError(
            f"Model expects {getattr(model, 'n_features_in_', 'unknown')} features; "
            f"this demo requires {EXPECTED_FEATURES}. Use the new Weighted Spatial SVM artifact."
        )
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Use the exported SVM trained with probability=True.")
    return model


def ensure_asset(path: Path, url: str) -> None:
    if path.is_file() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {path.name}...")
    try:
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(path)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Download {url} manually to {path}.") from exc


def draw_text_panel(frame: np.ndarray, lines: list[str]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.68
    line_height = 30
    padding = 12
    panel_right = min(frame.shape[1] - 12, 560)
    max_text_width = max(1, panel_right - 36)

    # Wrap by rendered pixel width so longer class lists stay inside the panel.
    wrapped_lines: list[str] = []
    for line in lines:
        current = ""
        for word in line.split():
            candidate = f"{current} {word}".strip()
            text_width = cv2.getTextSize(candidate, font, font_scale, 2)[0][0]
            if current and text_width > max_text_width:
                wrapped_lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            wrapped_lines.append(current)

    panel_height = padding * 2 + line_height * len(wrapped_lines)
    cv2.rectangle(frame, (12, 12), (panel_right, panel_height),
                  (20, 25, 35), thickness=-1)
    for index, line in enumerate(wrapped_lines):
        y = padding + 22 + index * line_height
        cv2.putText(frame, line, (24, y), font, font_scale,
                    (245, 247, 250), 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recognize one of the trained ASL signs from a webcam."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help=f"Weighted Spatial SVM path (default: {DEFAULT_MODEL})")
    parser.add_argument("--hand-model", type=Path, default=DEFAULT_HAND_MODEL,
                        help=f"MediaPipe .task file (default: {DEFAULT_HAND_MODEL})")
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL,
                        help=f"Pose Landmarker asset (default: {DEFAULT_POSE_MODEL})")
    parser.add_argument("--camera", type=int, default=0,
                        help="OpenCV camera index (default: 0)")
    parser.add_argument("--min-confidence", type=float, default=0.0,
                        help="Show 'Uncertain' below this probability (default: 0)")
    args = parser.parse_args()

    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be between 0 and 1")

    model = load_model(args.model)
    ensure_asset(args.hand_model, HAND_MODEL_URL)
    ensure_asset(args.pose_model, POSE_MODEL_URL)

    classes = np.asarray(model.classes_)
    prediction_window: deque[tuple[str, float]] = deque(maxlen=SMOOTHING_PREDICTIONS)
    latest_label: str | None = None
    latest_confidence = 0.0
    last_sample_at = 0.0
    current_frame_features = None

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.hand_model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.4,
    )
    pose_options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.pose_model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=1, min_pose_detection_confidence=0.4,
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
        with (mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker,
              mp.tasks.vision.PoseLandmarker.create_from_options(pose_options) as pose_detector):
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
                # IMAGE mode matches the training notebook. Predict on individual
                # frames; smooth only the displayed predictions, not the inputs.
                result = landmarker.detect(image)
                if not result.hand_landmarks:
                    current_frame_features = None
                    prediction_window.clear()
                    latest_label = None
                    latest_confidence = 0.0
                    last_sample_at = 0.0
                elif now - last_sample_at >= FRAME_SAMPLE_SECONDS:
                    current_frame_features = frame_features(
                        result, image, frame.shape[:2], pose_detector
                    )
                    last_sample_at = now
                    if current_frame_features is not None:
                        vector = current_frame_features.reshape(1, EXPECTED_FEATURES)
                        # The saved pipeline imputes NaNs, standardizes and weights
                        # spatial features internally. Do not weight them again.
                        probabilities = model.predict_proba(vector)[0]
                        label = str(model.predict(vector)[0])
                        confidence = float(probabilities[np.flatnonzero(classes == label)[0]])
                        prediction_window.append((label, confidence))
                        counts = Counter(label for label, _ in prediction_window)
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

<<<<<<< Updated upstream
                if not result.hand_landmarks:
                    lines = ["Sign: No hand detected", "Confidence: --"]
                elif latest_label is not None:
                    if latest_confidence < args.min_confidence:
                        lines = [f"Sign: Uncertain ({latest_label})",
                                 f"Confidence: {latest_confidence:.0%}"]
=======
                if current_frame_features is None:
                    status_lines = ["Sign: No hand detected", "Confidence: --"]
                elif len(feature_window) < WINDOW_FRAMES:
                    status_lines = ["Sign: Collecting frames...",
                                    f"Window: {len(feature_window)}/{WINDOW_FRAMES}"]
                elif latest_label is not None:
                    if latest_confidence < args.min_confidence:
                        status_lines = [f"Sign: Uncertain (top: {latest_label})",
                                        f"Confidence: {latest_confidence:.0%}"]
>>>>>>> Stashed changes
                    else:
                        status_lines = [f"Sign: {latest_label}",
                                        f"Confidence: {latest_confidence:.0%}"]
                else:
                    status_lines = ["Sign: Waiting for prediction", "Confidence: --"]

<<<<<<< Updated upstream
                if current_frame_features is not None and np.isnan(current_frame_features[126:]).all():
                    lines.append("Spatial unavailable: show shoulders")
=======
                signs_line = "Recognizes: " + ", ".join(map(str, classes))
                lines = [signs_line, *status_lines]
>>>>>>> Stashed changes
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


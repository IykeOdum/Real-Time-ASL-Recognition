import numpy as np

def normalize_hand(hand_landmarks):
    # Convert 21 landmarks into a wrist-relative, scale-normalized (21, 3) array.
    points = np.array(
        [[point.x, point.y, point.z] for point in hand_landmarks],
        dtype=np.float32,
    )
    points -= points[0]  # The wrist becomes (0, 0, 0).
    scale = np.linalg.norm(points[:, :2], axis=1).max()
    return points / max(float(scale), 1e-6)  # Avoid division by zero.


def frame_features(hands, image, dimensions, pose_detector):
    if not hands.hand_landmarks:
        return None
    ordered = sorted(hands.hand_landmarks, key=lambda hand: hand[0].x)
    arrays = [normalize_hand(hand) for hand in ordered]
    while len(arrays) < 2:
        arrays.append(np.zeros((21, 3), dtype=np.float32))
    shape = np.concatenate(arrays).flatten()
    spatial = spatial_features(hands, image, dimensions, pose_detector)
    return np.concatenate([shape, spatial])


def spatial_features(hands, image, dimensions, pose_detector):
    spatial = np.full(7, np.nan, dtype=np.float32)
    # Extract body landmarks from the selected frame.
    pose = pose_detector.detect(image)

    if not pose.pose_landmarks:
        return spatial

    points = pose.pose_landmarks[0]

    if min(points[j].visibility for j in (11, 12)) < 0.5:
        return spatial

    h, w = dimensions
    aspect_ratio = w / h

    # Get shoulder and nose positions.
    left_shoulder = np.array([
        points[11].x * aspect_ratio,
        points[11].y
    ])

    right_shoulder = np.array([
        points[12].x * aspect_ratio,
        points[12].y
    ])

    nose = np.array([
        points[0].x * aspect_ratio,
        points[0].y
    ])

    center = (left_shoulder + right_shoulder) / 2

    width = np.linalg.norm(
        left_shoulder - right_shoulder
    )

    if width < 1e-6:
        return spatial

    wrists = {}
    scores = {}

    # Extract wrist positions using consistent hand slots.
    for landmarks, categories in zip(
        hands.hand_landmarks,
        hands.handedness
    ):

        if not categories:
            continue

        category = categories[0]

        if category.category_name not in ('Left', 'Right'):
            continue

        slot = int(category.category_name == 'Right')

        if category.score <= scores.get(slot, -1):
            continue

        scores[slot] = category.score

        wrist = np.array([
            landmarks[0].x * aspect_ratio,
            landmarks[0].y
        ])

        wrists[slot] = wrist

        relative_wrist = (wrist - center) / width

        spatial[slot * 3:slot * 3 + 2] = relative_wrist

        if points[0].visibility >= 0.5:
            spatial[slot * 3 + 2] = (
                np.linalg.norm(wrist - nose) / width
            )

    # Distance between both wrists.
    if len(wrists) == 2:
        spatial[6] = (
            np.linalg.norm(wrists[0] - wrists[1]) / width
        )

    return spatial

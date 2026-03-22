# accident_utils.py

import numpy as np

vehicle_history = {}


def calculate_speed(prev, curr):
    return np.linalg.norm(np.array(prev) - np.array(curr))


def detect_accident(object_id, current_center):
    """
    Detect a likely accident based on a *sudden* stop, not just any slow movement.

    Logic:
    - Track per-vehicle speed across frames.
    - Only trigger if:
        1) The vehicle was moving fast in previous frames, and
        2) It becomes almost stationary for several consecutive frames.
    This avoids early / false alerts when vehicles are just slowing down normally.
    """
    # Default state for a new vehicle
    state = vehicle_history.get(
        object_id,
        {
            "last_center": None,
            "last_speed": 0.0,
            "stationary_frames": 0,
            "frames_seen": 0,
        },
    )

    accident_flag = False

    last_center = state["last_center"]
    last_speed = state["last_speed"]
    stationary_frames = state["stationary_frames"]
    frames_seen = state["frames_seen"]

    if last_center is not None:
        speed = calculate_speed(last_center, current_center)
        frames_seen += 1

        # Thresholds (can be tuned):
        HIGH_SPEED = 6.0   # pixels per frame → consider as "moving fast" (more sensitive)
        LOW_SPEED = 1.0    # pixels per frame → consider as "almost stopped"
        REQUIRED_STATIONARY_FRAMES = 3  # fewer frames so accident can trigger sooner

        if speed > HIGH_SPEED:
            # Vehicle is moving fast; reset stationary counter
            stationary_frames = 0

        elif speed < LOW_SPEED and last_speed > HIGH_SPEED and frames_seen > 5:
            # Vehicle was moving fast and now is almost stopped
            stationary_frames += 1

            if stationary_frames >= REQUIRED_STATIONARY_FRAMES:
                accident_flag = True

        # Update state
        state["last_center"] = current_center
        state["last_speed"] = speed
        state["stationary_frames"] = stationary_frames
        state["frames_seen"] = frames_seen

    else:
        # First time seeing this vehicle
        state["last_center"] = current_center
        state["last_speed"] = 0.0
        state["stationary_frames"] = 0
        state["frames_seen"] = 1

    vehicle_history[object_id] = state
    return accident_flag


def check_collision(box1, box2):
    """
    Strong collision check based on overlap area (to avoid early side-by-side contacts).
    Returns True only if the overlapping area is a large portion
    of at least one of the boxes.
    """
    x1, y1, x2, y2 = box1
    x1b, y1b, x2b, y2b = box2

    # Compute intersection
    inter_x1 = max(x1, x1b)
    inter_y1 = max(y1, y1b)
    inter_x2 = min(x2, x2b)
    inter_y2 = min(y2, y2b)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return False

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2b - x1b) * (y2b - y1b)

    if area1 <= 0 or area2 <= 0:
        return False

    # How much of the smaller box is overlapped
    overlap_ratio = inter_area / float(min(area1, area2))

    # Require significant overlap (tuneable)
    return overlap_ratio > 0.6
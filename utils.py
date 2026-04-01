import math
import cv2


def clamp_box(x, y, w, h, frame_shape):
    h_frame, w_frame = frame_shape[:2]

    x = max(0, min(int(x), w_frame - 1))
    y = max(0, min(int(y), h_frame - 1))
    w = max(1, min(int(w), w_frame - x))
    h = max(1, min(int(h), h_frame - y))

    return x, y, w, h


def valid_bbox(bbox, frame_shape, min_size=12):
    x, y, w, h = [int(v) for v in bbox]
    h_frame, w_frame = frame_shape[:2]

    if w < min_size or h < min_size:
        return False
    if x >= w_frame or y >= h_frame:
        return False
    if x + w <= 0 or y + h <= 0:
        return False

    return True


def smooth_bbox(prev_bbox, new_bbox, alpha=0.65):
    if prev_bbox is None:
        return tuple(float(v) for v in new_bbox)

    return tuple(
        alpha * float(p) + (1.0 - alpha) * float(n)
        for p, n in zip(prev_bbox, new_bbox)
    )


def extract_crop(frame, bbox, padding=0.20):
    x, y, w, h = [int(v) for v in bbox]

    pad_x = int(w * padding)
    pad_y = int(h * padding)

    x = x - pad_x
    y = y - pad_y
    w = w + 2 * pad_x
    h = h + 2 * pad_y

    x, y, w, h = clamp_box(x, y, w, h, frame.shape)
    crop = frame[y:y + h, x:x + w].copy()

    return crop


def draw_pip(frame, crop, pip_w=220, pip_h=220, margin=10):
    if crop is None or crop.size == 0:
        return frame

    pip = cv2.resize(crop, (pip_w, pip_h))
    h_frame, w_frame = frame.shape[:2]

    x1 = w_frame - pip_w - margin
    y1 = margin
    x2 = x1 + pip_w
    y2 = y1 + pip_h

    if x1 >= 0 and y1 >= 0 and x2 <= w_frame and y2 <= h_frame:
        frame[y1:y2, x1:x2] = pip
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(
            frame,
            "PIP",
            (x1 + 8, y1 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    return frame


def select_target(frame):
    bbox = cv2.selectROI(
        "Вибір цілі",
        frame,
        fromCenter=False,
        showCrosshair=True,
    )
    cv2.destroyWindow("Вибір цілі")
    return bbox

def normalize_bbox_for_tracker(bbox, frame_shape):
    if bbox is None or len(bbox) != 4:
        return None

    x, y, w, h = bbox

    x = int(round(x))
    y = int(round(y))
    w = int(round(w))
    h = int(round(h))

    x, y, w, h = clamp_box(x, y, w, h, frame_shape)

    if w <= 0 or h <= 0:
        return None

    return (x, y, w, h)


def bbox_touches_border(bbox, frame_shape, margin=5):
    x, y, w, h = [int(v) for v in bbox]
    h_frame, w_frame = frame_shape[:2]

    left = x <= margin
    top = y <= margin
    right = x + w >= w_frame - margin
    bottom = y + h >= h_frame - margin

    return left or top or right or bottom
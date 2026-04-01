import cv2
import time

from config import (
    VIDEO_PATH,
    WINDOW_NAME,
    DEFAULT_TRACKER,
    PIP_WIDTH,
    PIP_HEIGHT,
    PIP_MARGIN,
    SMOOTH_ALPHA,
    MIN_BBOX_SIZE,
    CROP_PADDING,
    MAX_MISSED_FRAMES,
    MAX_BORDER_FRAMES,
    BORDER_MARGIN,
)
from tracker_factory import create_tracker
from utils import (
    clamp_box,
    valid_bbox,
    smooth_bbox,
    extract_crop,
    draw_pip,
    select_target,
    bbox_touches_border,
    normalize_bbox_for_tracker,
)


def draw_help(display, tracker_name, fps, lost, paused):
    cv2.putText(
        display,
        f"FPS: {fps:.2f}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2,
    )

    cv2.putText(
        display,
        f"Tracker: {tracker_name}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2,
    )

    status_text = "LOST" if lost else "OK"
    status_color = (0, 0, 255) if lost else (0, 255, 0)
    cv2.putText(
        display,
        f"Status: {status_text}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        status_color,
        2,
    )

    if paused:
        cv2.putText(
            display,
            "Paused",
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

    cv2.putText(
        display,
        "q-exit  p-pause  r-reselect  1-CSRT  2-KCF  3-MOSSE",
        (20, display.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        2,
    )


def init_tracker_on_bbox(frame, bbox, tracker_name):
    safe_bbox = normalize_bbox_for_tracker(bbox, frame.shape)

    if safe_bbox is None:
        return None

    tracker = create_tracker(tracker_name)
    tracker.init(frame, safe_bbox)
    return tracker


def run_app():
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print(f"Помилка: не вдалося відкрити відео: {VIDEO_PATH}")
        return

    tracker_name = DEFAULT_TRACKER
    tracker = None

    tracking = False
    lost = False
    paused = False

    bbox = None
    prev_bbox = None

    missed_frames = 0
    border_frames = 0

    ok, frame = cap.read()
    if not ok:
        print("Помилка: не вдалося прочитати перший кадр")
        cap.release()
        return

    print("Керування:")
    print("q - вихід")
    print("p - пауза")
    print("r - повторний вибір цілі")
    print("1 - CSRT")
    print("2 - KCF")
    print("3 - MOSSE")

    bbox = select_target(frame)

    if bbox[2] <= 0 or bbox[3] <= 0:
        print("Ціль не вибрана. Програма завершена.")
        cap.release()
        return

    tracker = init_tracker_on_bbox(frame, bbox, tracker_name)
    tracking = True
    prev_bbox = tuple(float(v) for v in bbox)

    prev_time = time.time()

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                print("Кінець відео або помилка читання.")
                break

        current_time = time.time()
        dt = current_time - prev_time
        prev_time = current_time
        fps = 0.0 if dt <= 0 else 1.0 / dt

        display = frame.copy()

        if tracking and tracker is not None and not paused:
            ok_track, new_bbox = tracker.update(frame)

            if ok_track and valid_bbox(new_bbox, frame.shape, min_size=MIN_BBOX_SIZE):
                new_bbox = smooth_bbox(prev_bbox, new_bbox, alpha=SMOOTH_ALPHA)
                prev_bbox = new_bbox
                bbox = new_bbox
                lost = False
                missed_frames = 0

                x, y, w, h = [int(v) for v in bbox]
                x, y, w, h = clamp_box(x, y, w, h, frame.shape)

                if bbox_touches_border((x, y, w, h), frame.shape, margin=BORDER_MARGIN):
                    border_frames += 1
                else:
                    border_frames = 0

                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    display,
                    "Tracking",
                    (20, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

                crop = extract_crop(frame, (x, y, w, h), padding=CROP_PADDING)
                display = draw_pip(
                    display,
                    crop,
                    pip_w=PIP_WIDTH,
                    pip_h=PIP_HEIGHT,
                    margin=PIP_MARGIN,
                )

            else:
                missed_frames += 1
                lost = True

            if missed_frames >= MAX_MISSED_FRAMES or border_frames >= MAX_BORDER_FRAMES:
                tracking = False
                tracker = None
                lost = True

                cv2.putText(
                    display,
                    "Target left frame / lost",
                    (20, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
                cv2.putText(
                    display,
                    "Press r to reselect",
                    (20, 275),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

        elif not tracking:
            cv2.putText(
                display,
                "No active tracking",
                (20, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                display,
                "Press r to reselect target",
                (20, 275),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

        draw_help(
            display,
            tracker_name=tracker_name,
            fps=fps,
            lost=lost,
            paused=paused,
        )

        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("p"):
            paused = not paused

        elif key == ord("r"):
            temp = frame.copy()
            new_roi = select_target(temp)

            if new_roi[2] > 0 and new_roi[3] > 0:
                new_tracker = init_tracker_on_bbox(frame, new_roi, tracker_name)
                if new_tracker is not None:
                    tracker = new_tracker
                    bbox = tuple(float(v) for v in new_roi)
                    prev_bbox = tuple(float(v) for v in new_roi)
                    tracking = True
                    lost = False
                    missed_frames = 0
                    border_frames = 0

        elif key == ord("1"):
            tracker_name = "CSRT"
            if bbox is not None and tracking:
                new_tracker = init_tracker_on_bbox(frame, bbox, tracker_name)
                if new_tracker is not None:
                    tracker = new_tracker

        elif key == ord("2"):
            tracker_name = "KCF"
            if bbox is not None and tracking:
                new_tracker = init_tracker_on_bbox(frame, bbox, tracker_name)
                if new_tracker is not None:
                    tracker = new_tracker

        elif key == ord("3"):
            tracker_name = "MOSSE"
            if bbox is not None and tracking:
                new_tracker = init_tracker_on_bbox(frame, bbox, tracker_name)
                if new_tracker is not None:
                    tracker = new_tracker

    cap.release()
    cv2.destroyAllWindows()
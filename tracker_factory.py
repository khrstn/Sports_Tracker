import cv2


def create_tracker(name="CSRT"):
    name = name.upper()

    if name == "CSRT":
        if hasattr(cv2, "TrackerCSRT_create"):
            try:
                return cv2.TrackerCSRT_create()
            except Exception:
                pass

        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()

    if name == "KCF":
        if hasattr(cv2, "TrackerKCF_create"):
            try:
                return cv2.TrackerKCF_create()
            except Exception:
                pass

        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerKCF_create"):
            return cv2.legacy.TrackerKCF_create()

    if name == "MOSSE":
        if hasattr(cv2, "TrackerMOSSE_create"):
            try:
                return cv2.TrackerMOSSE_create()
            except Exception:
                pass

        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerMOSSE_create"):
            return cv2.legacy.TrackerMOSSE_create()

    raise AttributeError(
        f"Трекер {name} недоступний. Перевір opencv-contrib-python"
    )
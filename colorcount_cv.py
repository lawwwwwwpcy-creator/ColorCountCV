"""
ColorCount CV
Real-Time Color-Based Object Detection and Counting System
Controls:
    Q - Quit the application

Notes:
    - Detects RED, GREEN, and BLUE regions using HSV color segmentation.
    - Best results: colored bottle caps/objects on a plain white background.
    - This is classical computer vision, not AI object recognition.
"""

import cv2
import numpy as np


# SETTINGS 

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Ignore tiny contours/noise below this area (in pixels).
MIN_CONTOUR_AREA = 500

# HSV color ranges. OpenCV hue range is 0-179.
# Red wraps around the end and beginning of the hue scale,
# so it uses two ranges.
COLOR_RANGES = {
    "RED": [
        (np.array([0, 100, 70]), np.array([10, 255, 255])),
        (np.array([170, 100, 70]), np.array([179, 255, 255])),
    ],
    "GREEN": [
        (np.array([35, 70, 50]), np.array([85, 255, 255])),
    ],
    "BLUE": [
        (np.array([90, 70, 50]), np.array([130, 255, 255])),
    ],
}

BOX_COLORS = {
    "RED": (0, 0, 255),       
    "GREEN": (0, 255, 0),
    "BLUE": (255, 0, 0),
}

KERNEL = np.ones((5, 5), np.uint8)


def build_color_mask(hsv_frame, ranges):
    #Combine HSV masks for a color, then reduce small image noise.
    combined_mask = np.zeros(hsv_frame.shape[:2], dtype=np.uint8)

    for lower, upper in ranges:
        mask = cv2.inRange(hsv_frame, lower, upper)
        combined_mask = cv2.bitwise_or(combined_mask, mask)

    # Opening removes small white specks; closing fills small gaps.
    combined_mask = cv2.morphologyEx(
        combined_mask, cv2.MORPH_OPEN, KERNEL
    )
    combined_mask = cv2.morphologyEx(
        combined_mask, cv2.MORPH_CLOSE, KERNEL
    )

    return combined_mask


def detect_objects(frame, hsv_frame):
    #"Detect colored regions, draw boxes/labels, and return counts and masks.
    counts = {"RED": 0, "GREEN": 0, "BLUE": 0}
    masks = {}

    for color_name, ranges in COLOR_RANGES.items():
        mask = build_color_mask(hsv_frame, ranges)
        masks[color_name] = mask

        # Find outer boundaries of connected regions in this color mask.
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:
            area = cv2.contourArea(contour)

            # Ignore tiny regions that are likely to be noise.
            if area < MIN_CONTOUR_AREA:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            counts[color_name] += 1

            box_color = BOX_COLORS[color_name]
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
            cv2.putText(
                frame,
                f"{color_name} ({int(area)} px)",
                (x, max(y - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2,
                cv2.LINE_AA,
            )

    return frame, counts, masks


def draw_dashboard(frame, counts):
    #Overlay a readable count summary on the camera frame.
    total = sum(counts.values())

    # Dark panel for better text contrast.
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (250, 125), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    cv2.putText(
        frame, "ColorCount CV", (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )
    cv2.putText(
        frame, f"RED: {counts['RED']}", (18, 58),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, BOX_COLORS["RED"], 2
    )
    cv2.putText(
        frame, f"GREEN: {counts['GREEN']}", (18, 82),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, BOX_COLORS["GREEN"], 2
    )
    cv2.putText(
        frame, f"BLUE: {counts['BLUE']}", (18, 106),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, BOX_COLORS["BLUE"], 2
    )

    cv2.putText(
        frame, f"TOTAL OBJECTS: {total}", (frame.shape[1] - 250, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
    )
    cv2.putText(
        frame, "Press Q to quit", (frame.shape[1] - 190, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
    )

    return frame


def main():
    #Open the webcam and run color detection until Q is pressed.
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        print("ERROR: Could not open the webcam.")
        print("Try closing other apps using the camera or change CAMERA_INDEX.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    print("ColorCount CV is running.")
    print("Show red, green, or blue objects against a plain background.")
    print("Press Q in the camera window to quit.")

    while True:
        success, frame = camera.read()

        if not success:
            print("ERROR: Could not read a frame from the webcam.")
            break

        # Mirror the camera view so movement feels natural.
        frame = cv2.flip(frame, 1)

        # Image operations: resize, blur, and convert BGR to HSV.
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv_frame = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Segmentation and contour-based object analysis.
        processed_frame, counts, masks = detect_objects(frame.copy(), hsv_frame)
        processed_frame = draw_dashboard(processed_frame, counts)

        cv2.imshow("ColorCount CV - Live Detection", processed_frame)

        # Optional debugging windows showing each segmentation mask.
        # explanation
        # cv2.imshow("Red Mask", masks["RED"])
        # cv2.imshow("Green Mask", masks["GREEN"])
        # cv2.imshow("Blue Mask", masks["BLUE"])

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()
    print("ColorCount CV closed.")


if __name__ == "__main__":
    main()

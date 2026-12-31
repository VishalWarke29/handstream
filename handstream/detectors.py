import threading

import cv2
import numpy as np

from .geometry import to_pixels
from .gestures import classify

YOLO_WEIGHTS = {"objects": "yolov8n.pt", "segments": "yolov8n-seg.pt", "pose": "yolov8n-pose.pt"}


class HandDetector:
    def __init__(self, model_path, hands=2, confidence=0.35):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._stamp = 0

        def build(mode):
            return vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mode,
                    num_hands=hands,
                    min_hand_detection_confidence=confidence,
                    min_tracking_confidence=confidence,
                )
            )

        self._stream = build(vision.RunningMode.VIDEO)
        self._single = build(vision.RunningMode.IMAGE)

    def __call__(self, frame, _confidence=None, streaming=True):
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if streaming:
            self._stamp += 1
            found = self._stream.detect_for_video(image, self._stamp * 33)
        else:
            found = self._single.detect(image)
        hands = []
        for landmarks, side in zip(found.hand_landmarks, found.handedness):
            points = to_pixels([(p.x, p.y) for p in landmarks], width, height)
            gesture, fingers = classify(points)
            hands.append(
                {
                    "side": side[0].category_name,
                    "score": round(float(side[0].score), 3),
                    "gesture": gesture,
                    "fingers": list(fingers),
                    "points": points,
                    "width": width,
                    "height": height,
                }
            )
        return hands

    def close(self):
        self._stream.close()
        self._single.close()


class YoloDetector:
    def __init__(self, weights):
        from ultralytics import YOLO

        self._model = YOLO(weights)
        self._lock = threading.Lock()

    def __call__(self, frame, confidence=0.5, streaming=True):
        height, width = frame.shape[:2]
        size = np.array([width, height, width, height], dtype=np.float64)
        with self._lock:
            result = self._model(frame, verbose=False, conf=confidence)[0]
        found = []
        for i, box in enumerate(result.boxes):
            item = {
                "label": result.names[int(box.cls[0])],
                "score": round(float(box.conf[0]), 3),
                "box": [round(float(v), 4) for v in box.xyxy[0].cpu().numpy() / size],
            }
            if result.masks is not None:
                contour = result.masks.xy[i]
                step = max(1, len(contour) // 24)
                item["mask"] = [[round(float(x) / width, 4), round(float(y) / height, 4)] for x, y in contour[::step]]
            if result.keypoints is not None:
                item["keypoints"] = [
                    [round(float(x) / width, 4), round(float(y) / height, 4)]
                    for x, y in result.keypoints.xy[i].cpu().numpy()
                ]
            found.append(item)
        return found

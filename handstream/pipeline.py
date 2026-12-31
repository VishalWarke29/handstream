import base64
import binascii
import time

import cv2
import numpy as np

from .interaction import Interaction
from .scheduler import EVERY, Scheduler


class BadRequest(ValueError):
    pass


def decode_frame(text):
    if not isinstance(text, str) or not text:
        raise BadRequest("frame is missing")
    try:
        raw = base64.b64decode(text.split(",", 1)[-1], validate=True)
    except (binascii.Error, ValueError):
        raise BadRequest("frame is not base64") from None
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if frame is None:
        raise BadRequest("frame is not an image")
    return frame


def shrink(frame, long_side):
    height, width = frame.shape[:2]
    scale = long_side / max(height, width)
    if scale >= 1:
        return frame
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def public_hand(hand):
    size = np.array([hand["width"], hand["height"]], dtype=np.float64)
    return {
        "side": hand["side"],
        "score": hand["score"],
        "gesture": hand["gesture"],
        "fingers": hand["fingers"],
        "landmarks": np.round(hand["points"] / size, 4).tolist(),
    }


class Session:
    def __init__(self, detectors, long_side=512, clock=time.monotonic):
        self.detectors = detectors
        self.long_side = long_side
        self.clock = clock
        self.scheduler = Scheduler()
        self.interaction = Interaction()

    def reset(self):
        self.interaction = Interaction()

    def modes(self, wanted):
        if not isinstance(wanted, list) or not wanted:
            raise BadRequest("modes must be a list")
        unknown = [m for m in wanted if m not in EVERY]
        if unknown:
            raise BadRequest(f"unknown mode: {unknown[0]}")
        missing = [m for m in wanted if m not in self.detectors]
        if missing:
            raise BadRequest(f"mode is not loaded: {missing[0]}")
        return sorted(set(wanted), key=lambda m: EVERY[m])

    def run(self, request):
        streaming = request.get("type") == "video_frame"
        modes = self.modes(request.get("modes", ["hands"]))
        confidence = request.get("confidence", 0.5)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise BadRequest("confidence must be between 0 and 1")
        started = self.clock()
        frame = decode_frame(request.get("frame"))
        if streaming:
            frame = shrink(frame, self.long_side)
        results, ran, controls = {}, [], None
        for mode in modes:
            if streaming and not self.scheduler.due(mode):
                results[mode] = self.scheduler.cached[mode]
                continue
            results[mode] = self.detectors[mode](frame, confidence, streaming)
            ran.append(mode)
            if streaming:
                self.scheduler.store(mode, results[mode])
        if "hands" in results:
            if streaming:
                controls = self.interaction.update(results["hands"], self.clock())
            results["hands"] = [public_hand(h) for h in results["hands"]]
        spent = (self.clock() - started) * 1000
        if streaming:
            self.scheduler.finish(spent)
        return {
            "type": "result",
            "id": request.get("id"),
            "results": results,
            "ran": ran,
            "controls": controls,
            "ms": round(spent, 2),
            "overloaded": self.scheduler.overloaded,
        }

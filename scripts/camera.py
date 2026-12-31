import argparse
import asyncio
import base64
import json

import cv2
import numpy as np
import websockets


def paint(frame, canvas, reply, last):
    height, width = frame.shape[:2]
    at = lambda p: (int(p[0] * width), int(p[1] * height))
    for hand in reply["results"].get("hands", []):
        for p in hand["landmarks"]:
            cv2.circle(frame, at(p), 3, (200, 220, 60), -1)
        cv2.putText(frame, hand["gesture"], at(hand["landmarks"][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for item in reply["results"].get("objects", []):
        cv2.rectangle(frame, at(item["box"][:2]), at(item["box"][2:]), (80, 200, 80), 2)
        cv2.putText(frame, item["label"], at(item["box"][:2]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 200, 80), 2)
    draw = (reply["controls"] or {}).get("draw")
    if draw and draw["point"]:
        if last and not draw["started"]:
            cv2.line(canvas, at(last), at(draw["point"]), (60, 120, 255), 4)
        last = draw["point"]
    return cv2.addWeighted(frame, 1, canvas, 1, 0), last


async def main(args):
    video = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    canvas = last = None
    frames = 0
    async with websockets.connect(args.url, max_size=8 * 1024 * 1024) as socket:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            canvas = np.zeros_like(frame) if canvas is None else canvas
            code = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])[1]
            await socket.send(
                json.dumps({"type": "video_frame", "modes": args.modes, "frame": base64.b64encode(code).decode()})
            )
            reply = json.loads(await socket.recv())
            if reply["type"] != "result":
                raise SystemExit(reply["message"])
            frame, last = paint(frame, canvas, reply, last)
            frames += 1
            if args.save:
                cv2.imwrite(args.save, frame)
            else:
                cv2.imshow("handstream", frame)
                if cv2.waitKey(1) == ord("q"):
                    break
    print(frames, "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--url", default="ws://127.0.0.1:8765")
    parser.add_argument("--modes", nargs="+", default=["hands"])
    parser.add_argument("--save")
    asyncio.run(main(parser.parse_args()))

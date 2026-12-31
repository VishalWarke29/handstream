import argparse
import asyncio
import base64
import json
import statistics
import time
from pathlib import Path

import cv2
import websockets


async def bench(url, frames, modes, fps, seconds):
    sent, ages, gaps, busy, last = {}, [], [], [], None
    async with websockets.connect(url, max_size=8 * 1024 * 1024) as socket:

        async def camera():
            start = time.perf_counter()
            for n in range(int(fps * seconds)):
                await asyncio.sleep(max(0, start + n / fps - time.perf_counter()))
                sent[n] = time.perf_counter()
                await socket.send(
                    json.dumps({"type": "video_frame", "id": n, "modes": modes, "frame": frames[n // 15 % len(frames)]})
                )

        task = asyncio.create_task(camera())
        reply = {"id": -1}
        while reply["id"] != int(fps * seconds) - 1:
            reply = json.loads(await asyncio.wait_for(socket.recv(), 60))
            if reply["type"] != "result":
                raise SystemExit(reply["message"])
            now = time.perf_counter()
            ages.append((now - sent[reply["id"]]) * 1000)
            busy.append(reply["ms"])
            if last:
                gaps.append(now - last)
            last = now
        await task
    ages.sort()
    return {
        "modes": modes,
        "camera_fps": fps,
        "sent": len(sent),
        "answered": len(ages),
        "results_per_second": round(1 / statistics.mean(gaps), 1),
        "age_ms_median": round(statistics.median(ages), 1),
        "age_ms_p95": round(ages[int(len(ages) * 0.95)], 1),
        "model_ms_median": round(statistics.median(busy), 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images")
    parser.add_argument("--url", default="ws://127.0.0.1:8765")
    parser.add_argument("--modes", nargs="+", default=["hands"])
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--seconds", type=float, default=20)
    args = parser.parse_args()
    frames = []
    for path in sorted(Path(args.images).rglob("*.jpg")):
        code = cv2.imencode(".jpg", cv2.imread(str(path)), [cv2.IMWRITE_JPEG_QUALITY, 60])[1]
        frames.append(base64.b64encode(code).decode())
    print(json.dumps(asyncio.run(bench(args.url, frames, args.modes, args.fps, args.seconds))))

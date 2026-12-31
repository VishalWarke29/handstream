import argparse
import asyncio
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import websockets

from .detectors import YOLO_WEIGHTS, HandDetector, YoloDetector
from .pipeline import BadRequest, Session

MAX_MESSAGE = 8 * 1024 * 1024
MAX_WAITING = 8


class Mailbox:
    def __init__(self):
        self.latest = None
        self.waiting = deque()
        self.ready = asyncio.Event()
        self.dropped = 0

    def put(self, request):
        if request.get("type") == "video_frame":
            self.dropped += self.latest is not None
            self.latest = request
        elif len(self.waiting) >= MAX_WAITING:
            return False
        else:
            self.waiting.append(request)
        self.ready.set()
        return True

    async def take(self):
        await self.ready.wait()
        if self.waiting:
            request = self.waiting.popleft()
        else:
            request, self.latest = self.latest, None
        if not self.waiting and self.latest is None:
            self.ready.clear()
        return request


def error(message, request=None):
    return json.dumps({"type": "error", "id": (request or {}).get("id"), "message": message})


async def work(socket, mailbox, session, pool):
    loop = asyncio.get_running_loop()
    while True:
        request = await mailbox.take()
        kind = request.get("type")
        if kind == "ping":
            await socket.send(json.dumps({"type": "pong", "id": request.get("id")}))
            continue
        if kind == "reset":
            session.reset()
            await socket.send(json.dumps({"type": "reset", "id": request.get("id")}))
            continue
        if kind not in ("video_frame", "image"):
            await socket.send(error("unknown request type", request))
            continue
        try:
            reply = await loop.run_in_executor(pool, session.run, request)
        except BadRequest as problem:
            await socket.send(error(str(problem), request))
            continue
        except Exception:
            await socket.send(error("the frame could not be processed", request))
            continue
        reply["dropped"] = mailbox.dropped
        await socket.send(json.dumps(reply))


def make_handler(make_session):
    async def handler(socket):
        loop = asyncio.get_running_loop()
        mailbox = Mailbox()
        with ThreadPoolExecutor(max_workers=1) as pool:
            session, close = await loop.run_in_executor(pool, make_session)
            worker = asyncio.create_task(work(socket, mailbox, session, pool))
            try:
                async for raw in socket:
                    try:
                        request = json.loads(raw)
                    except ValueError:
                        request = None
                    if not isinstance(request, dict):
                        await socket.send(error("message is not a JSON object"))
                    elif not mailbox.put(request):
                        await socket.send(error("too many requests are waiting", request))
            except websockets.ConnectionClosed:
                pass
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
                await loop.run_in_executor(pool, close)

    return handler


def session_factory(hand_model, shared):
    def make():
        detectors = dict(shared)
        hands = HandDetector(hand_model) if hand_model else None
        if hands:
            detectors["hands"] = hands
        return Session(detectors), hands.close if hands else lambda: None

    return make


async def serve(make_session, host="127.0.0.1", port=8765):
    return await websockets.serve(make_handler(make_session), host, port, max_size=MAX_MESSAGE, max_queue=4)


async def run(args):
    shared = {mode: YoloDetector(YOLO_WEIGHTS[mode]) for mode in args.modes if mode in YOLO_WEIGHTS}
    if args.custom:
        shared["custom"] = YoloDetector(args.custom)
    hand_model = args.hand_model if "hands" in args.modes else None
    if hand_model and not Path(hand_model).is_file():
        raise SystemExit(f"{hand_model} is missing: run python scripts/get_model.py")
    server = await serve(session_factory(hand_model, shared), args.host, args.port)
    print(f"ws://{args.host}:{args.port} modes: {', '.join([*args.modes, *(['custom'] if args.custom else [])])}")
    await server.wait_closed()


def main():
    parser = argparse.ArgumentParser(prog="handstream")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--modes", nargs="+", default=["hands"], choices=["hands", *YOLO_WEIGHTS])
    parser.add_argument("--hand-model", default="models/hand_landmarker.task")
    parser.add_argument("--custom")
    try:
        asyncio.run(run(parser.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

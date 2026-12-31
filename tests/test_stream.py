import asyncio
import base64
import json
import time

import cv2
import numpy as np
import pytest
import websockets

from handstream.pipeline import BadRequest, Session, decode_frame, shrink
from handstream.scheduler import Scheduler
from handstream.server import Mailbox, serve

PIXELS = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", np.zeros((60, 80, 3), np.uint8))[1]).decode()


def video(n, **more):
    return {"type": "video_frame", "id": n, "frame": PIXELS, "modes": ["objects"], **more}


class Fake:
    def __init__(self, delay=0.0, fail=False):
        self.calls, self.delay, self.fail = 0, delay, fail

    def __call__(self, frame, confidence, streaming):
        self.calls += 1
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("secret path /home/user")
        return [self.calls]


@pytest.mark.parametrize("bad", [None, "", 5, "data:image/png;base64,@@@", "aGVsbG8="])
def test_bad_frames_are_refused(bad):
    with pytest.raises(BadRequest):
        decode_frame(bad)


def test_large_frames_shrink_and_small_ones_do_not():
    assert shrink(np.zeros((1080, 1920, 3), np.uint8), 512).shape == (288, 512, 3)
    assert shrink(np.zeros((60, 80, 3), np.uint8), 512).shape == (60, 80, 3)


def test_stream_reuses_heavy_results_and_images_do_not():
    fake = Fake()
    session = Session({"objects": fake})
    assert [session.run(video(n))["results"]["objects"] for n in range(4)] == [[1], [1], [2], [2]]
    assert session.run({**video(9), "type": "image"})["results"]["objects"] == [3]
    assert session.run(video(5))["results"]["objects"] == [4]


@pytest.mark.parametrize("change", [{"modes": ["nope"]}, {"modes": []}, {"modes": ["pose"]}, {"confidence": 3}, {"confidence": "a"}])
def test_bad_requests_are_refused(change):
    with pytest.raises(BadRequest):
        Session({"objects": Fake()}).run(video(1, **change))


def test_overload_slows_heavy_models_only():
    s = Scheduler()
    for mode in ("hands", "objects"):
        s.store(mode, [])
    s.finish(500)
    assert s.overloaded
    s.frame = 2
    assert s.due("hands") and not s.due("objects")
    s.frame = 6
    assert s.due("objects")


def test_mailbox_keeps_the_newest_frame_and_every_other_request():
    async def go():
        box = Mailbox()
        for n in range(5):
            box.put({"type": "video_frame", "id": n})
        box.put({"type": "image", "id": "a"})
        box.put({"type": "image", "id": "b"})
        return [(await box.take())["id"] for _ in range(3)], box.dropped, box.ready.is_set()

    assert asyncio.run(go()) == (["a", "b", 4], 4, False)


def with_server(make, client):
    async def go():
        server = await serve(make, port=0)
        port = server.sockets[0].getsockname()[1]
        try:
            async with websockets.connect(f"ws://127.0.0.1:{port}") as socket:
                return await client(socket)
        finally:
            server.close()
            await server.wait_closed()

    return asyncio.run(go())


async def ask(socket, message):
    await socket.send(message if isinstance(message, str) else json.dumps(message))
    return json.loads(await asyncio.wait_for(socket.recv(), 5))


def test_server_survives_bad_messages():
    async def client(socket):
        out = [await ask(socket, m) for m in ("{", "[1]", {"type": "x"}, {"type": "load_custom_model", "path": "/tmp/a.pt"}, video(1, frame="@"))]
        return out, await ask(socket, {"type": "ping", "id": 7}), await ask(socket, video(2))

    errors, pong, good = with_server(lambda: (Session({"objects": Fake()}), lambda: None), client)
    assert {e["type"] for e in errors} == {"error"}
    assert pong == {"type": "pong", "id": 7} and good["type"] == "result" and good["id"] == 2


def test_inner_errors_are_not_shown():
    reply = with_server(lambda: (Session({"objects": Fake(fail=True)}), lambda: None), lambda s: ask(s, video(1)))
    assert reply["type"] == "error" and "secret" not in reply["message"]


def test_slow_model_drops_old_frames_and_ends_on_the_newest():
    async def client(socket):
        for n in range(30):
            await socket.send(json.dumps(video(n, modes=["hands"])))
            await asyncio.sleep(0.01)
        ids = []
        while not ids or ids[-1] != 29:
            reply = json.loads(await asyncio.wait_for(socket.recv(), 5))
            ids.append(reply["id"])
        return ids, reply["dropped"]

    class Slow(Fake):
        def __call__(self, *a):
            super().__call__(*a)
            return []

    ids, dropped = with_server(lambda: (Session({"hands": Slow(0.05)}), lambda: None), client)
    assert ids == sorted(ids) and len(ids) < 15 and dropped == 30 - len(ids)


def test_each_client_closes_its_own_model():
    closed = []
    with_server(lambda: (Session({"objects": Fake()}), lambda: closed.append(1)), lambda s: ask(s, video(1)))
    assert closed == [1]

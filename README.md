# handstream

Draw and play notes in the air with a webcam. The browser or a script sends camera frames over a WebSocket. The server finds the hands, reads the gesture, and sends back a smoothed cursor, pinch strokes and notes. It can also run YOLO for objects, body pose and segments on the same frames.

## How it works

```
camera ── frame ──> mailbox (newest frame only) ──> models ──> pinch, cursor, notes ──> reply
```

- **Only the newest frame waits.** If the models are slower than the camera, old frames are dropped. Models run in their own thread, so the server keeps reading while they work.
- **Heavy models run less often.** Hands run on every frame, objects on every second, segments on every eighth. When the average frame takes more than 70 ms, the heavy ones run three times less often and the hands stay smooth.
- **A pinch needs a wider gap to end than to start.** Shaky fingers don't cut a line in two. The gap is measured against the size of the palm, so it works near and far from the camera.
- **Gestures come from geometry.** Each hand is turned upright, scaled to its palm and mirrored if needed. Then each finger is either raised or not, and the five answers name the gesture.
- **Every client has its own hand tracker**, so two people never share one.

## Results

Gestures on 30 labelled photos of real hands from Google's MediaPipe repo. The tracker found a hand in 26 of them.

| Reading the gesture | Right |
|---|---|
| First version: a neural network trained on generated hands (97% on its own generated test set) | 3 of 26 |
| The same network with matching input, five seeds | 6 to 13 of 26 |
| Raised fingers from geometry, used here | **22 of 26** |

The first version failed because it was trained on points in a different scale from the ones it saw live. Its finger check was also upside down. The 97% hid both.

Live speed on 2 CPU cores, 30 frames a second sent for 20 seconds:

| Models | Results per second | Age of a result, median | 95th percentile |
|---|---|---|---|
| Hands | 29.2 | 33 ms | 64 ms |
| Hands and objects | 16.8 | 75 ms | 122 ms |

## Limits

- There is no "no gesture" answer for a relaxed hand. All ten photos of hands doing nothing were read as some gesture.
- 26 hands is a small test, and it covers three of the eleven gestures.
- A finger pointing at the camera looks short and can be read as folded.

## Run it

```bash
pip install -r requirements.txt
python scripts/get_model.py
python -m handstream.server --modes hands objects
python scripts/camera.py --modes hands objects
```

Pinch your thumb and index finger to draw. `q` closes the window. `./run.sh` runs the tests and the gesture check without a camera or a model.

The server listens on this computer only. To open it to others, put it behind something that checks who connects. A client can't load model files: your own YOLO weights go in with `--custom weights.pt` when the server starts, because opening a model file can run code.

### Messages

```json
{"type": "video_frame", "id": 1, "modes": ["hands"], "frame": "<base64 JPEG>"}
```

The reply has `results`, `controls` (cursor, pinch, draw, music), `ms`, `dropped` and `overloaded`. All positions are between 0 and 1. `image` handles a single picture without dropping it, `reset` clears the drawing state, and `ping` answers `pong`.

## Credits

Hand landmarks: MediaPipe. Objects, pose and segments: Ultralytics YOLOv8 (AGPL-3.0). `data/real_hands.json` holds only hand points, taken from the gesture photos in the MediaPipe repo; the photos are not included.

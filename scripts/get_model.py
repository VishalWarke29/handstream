import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
TARGET = Path("models/hand_landmarker.task")

if __name__ == "__main__":
    TARGET.parent.mkdir(exist_ok=True)
    if not TARGET.is_file():
        part = TARGET.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(TARGET)
    print(TARGET, TARGET.stat().st_size, "bytes")

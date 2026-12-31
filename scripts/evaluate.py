import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from handstream.geometry import to_pixels
from handstream.gestures import classify

EXPECTED = {"call": "call_me", "four": "four", "rock": "rock"}

if __name__ == "__main__":
    photos = json.loads(Path("data/real_hands.json").read_text())
    right = seen = 0
    for label in (*EXPECTED, "none"):
        rows = [p for p in photos if p["label"] == label]
        found = [classify(to_pixels(p["hands"][0], p["w"], p["h"]))[0] for p in rows if p["hands"]]
        print(f"{label:5} photos {len(rows)}  hand found {len(found)}  read as {dict(Counter(found))}")
        if label in EXPECTED:
            seen += len(found)
            right += found.count(EXPECTED[label])
    print(f"right: {right} of {seen}")

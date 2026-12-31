import json
from pathlib import Path

import numpy as np
import pytest

from handstream.geometry import finger_states, normalize, pinch_ratio, to_pixels
from handstream.gestures import GESTURES, classify

DATA = json.loads((Path(__file__).parent.parent / "data/real_hands.json").read_text())
EXPECTED = {"call": "call_me", "four": "four", "rock": "rock"}


def real(label):
    return [to_pixels(d["hands"][0], d["w"], d["h"]) for d in DATA if d["label"] == label and d["hands"]]


def test_real_photos_are_mostly_right():
    pairs = [(classify(h)[0], EXPECTED[k]) for k in EXPECTED for h in real(k)]
    assert len(pairs) == 26
    assert sum(a == b for a, b in pairs) >= 22


def test_four_raised_fingers_are_raised():
    for hand in real("four"):
        assert finger_states(hand) == (False, True, True, True, True)


@pytest.mark.parametrize("angle", [0, 40, 90, 180, 270])
@pytest.mark.parametrize("scale", [0.3, 1, 5])
@pytest.mark.parametrize("mirror", [1, -1])
def test_turning_scaling_and_mirroring_change_nothing(angle, scale, mirror):
    t = np.radians(angle)
    turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    for label in EXPECTED:
        for hand in real(label):
            moved = (hand * [mirror, 1]) @ turn.T * scale + [37, -12]
            assert classify(moved) == classify(hand)
            np.testing.assert_allclose(normalize(moved), normalize(hand), atol=1e-6)
            assert pinch_ratio(moved) == pytest.approx(pinch_ratio(hand))


def test_every_gesture_has_its_own_fingers():
    assert len(set(GESTURES.values())) == len(GESTURES) == 11

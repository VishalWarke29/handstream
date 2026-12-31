import numpy as np

from handstream.interaction import Interaction, Settings


def hand(x=0.5, y=0.5, gap=1.0, side="Right"):
    pts = np.zeros((21, 2))
    pts[0] = (x * 1000, y * 1000 + 200)
    pts[9] = (x * 1000, y * 1000 + 100)
    pts[8] = (x * 1000, y * 1000)
    pts[4] = (x * 1000 + gap * 100, y * 1000)
    return {"side": side, "points": pts, "width": 1000, "height": 1000}


def direct():
    return Interaction(Settings(cursor_alpha=1, pinch_alpha=1))


def test_one_pinch_is_one_stroke():
    i = direct()
    out = [i.update([hand(x, gap=g)], n / 30) for n, (x, g) in enumerate([(0.1, 1), (0.2, 0.1), (0.3, 0.1), (0.4, 1)])]
    assert [o["draw"]["started"] for o in out] == [False, True, False, False]
    assert [o["draw"]["ended"] for o in out] == [False, False, False, True]
    assert [o["draw"]["point"] for o in out] == [None, [0.2, 0.5], [0.3, 0.5], None]


def test_shaky_fingers_do_not_break_the_stroke():
    i = direct()
    gaps = [0.25, 0.35, 0.40, 0.33, 0.41]
    out = [i.update([hand(gap=g)], n / 30) for n, g in enumerate(gaps)]
    assert all(o["pinch"] for o in out) and out[-1]["draw"]["stroke"] == 1
    assert not i.update([hand(gap=0.45)], 1)["pinch"]


def test_still_hand_adds_no_points():
    i = direct()
    out = [i.update([hand(gap=0.1)], n / 30) for n in range(5)]
    assert [bool(o["draw"]["point"]) for o in out] == [True, False, False, False, False]


def test_short_loss_keeps_the_stroke_and_long_loss_ends_it():
    i = direct()
    i.update([hand(gap=0.1)], 0.0)
    assert i.update([], 0.1)["pinch"]
    out = i.update([], 0.5)
    assert out["draw"]["ended"] and out["cursor"] is None and out["music"]["off"]
    assert not i.update([], 0.6)["draw"]["ended"]


def test_second_hand_cannot_take_over_a_stroke():
    i = direct()
    i.update([hand(0.2, gap=0.1, side="Left")], 0.0)
    out = i.update([hand(0.2, gap=0.1, side="Left"), hand(0.8, gap=0.1)], 0.1)
    assert out["hand"] == "Left" and out["draw"]["stroke"] == 1 and not out["draw"]["started"]


def test_notes_follow_the_height_and_always_stop():
    i = direct()
    playing = []
    path = [(0.95, 0.1), (0.95, 0.1), (0.5, 0.1), (0.05, 0.1), (0.05, 1)]
    out = [i.update([hand(y=y, gap=g)], n) for n, (y, g) in enumerate(path)]
    for o in out:
        if o["music"]["off"]:
            playing.remove(o["music"]["off"])
        if o["music"]["on"]:
            playing.append(o["music"]["on"])
        assert len(playing) <= 1
    assert [o["music"]["on"] for o in out] == ["C4", None, "G4", "C5", None]
    assert playing == []

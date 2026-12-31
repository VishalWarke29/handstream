from .geometry import finger_states

GESTURES = {
    (0, 0, 0, 0, 0): "fist",
    (1, 0, 0, 0, 0): "thumbs_up",
    (0, 1, 0, 0, 0): "pointing",
    (0, 1, 1, 0, 0): "peace",
    (0, 1, 1, 1, 0): "three",
    (0, 1, 1, 1, 1): "four",
    (1, 1, 1, 1, 1): "open_palm",
    (0, 1, 0, 0, 1): "rock",
    (0, 0, 1, 1, 1): "ok",
    (1, 0, 0, 0, 1): "call_me",
    (1, 1, 0, 0, 1): "spiderman",
}


def classify(pts):
    states = finger_states(pts)
    return GESTURES.get(tuple(int(s) for s in states), "unknown"), states

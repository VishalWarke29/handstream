import numpy as np

WRIST, THUMB_IP, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 3, 4, 5, 8, 9, 17
FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))
EXTENDED = 1.12
THUMB_EXTENDED = 1.15


def to_pixels(points, width, height):
    pts = np.asarray(points, dtype=np.float64)[:, :2]
    return pts * np.array([width, height], dtype=np.float64)


def palm_size(pts):
    return float(np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST])) + 1e-9


def normalize(pts):
    pts = pts - pts[WRIST]
    axis = pts[MIDDLE_MCP] / (np.linalg.norm(pts[MIDDLE_MCP]) + 1e-9)
    rotation = np.array([[-axis[1], axis[0]], [-axis[0], -axis[1]]])
    pts = pts @ rotation.T / palm_size(pts)
    if pts[PINKY_MCP, 0] < pts[INDEX_MCP, 0]:
        pts = pts * np.array([-1.0, 1.0])
    return pts


def finger_states(pts):
    pts = normalize(pts)
    reach = np.linalg.norm(pts, axis=1)
    thumb = np.linalg.norm(pts[THUMB_TIP] - pts[PINKY_MCP]) > THUMB_EXTENDED * np.linalg.norm(
        pts[THUMB_IP] - pts[PINKY_MCP]
    )
    return (bool(thumb),) + tuple(bool(reach[tip] > EXTENDED * reach[pip]) for tip, pip in FINGERS)


def pinch_ratio(pts):
    return float(np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_TIP])) / palm_size(pts)

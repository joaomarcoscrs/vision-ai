"""Estimate a local floor in SAM mesh coordinates, with zero camera roll."""

import json
import cv2
import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from paths import DATA

d = np.load(DATA / "pose.npz", allow_pickle=False)
v = d["pred_vertices"].astype(float)
f = d["faces"]
keys = d["pred_keypoints_3d"].astype(float)
L = [13, 15, 16, 17]
R = [14, 18, 19, 20]
dist, idx = cKDTree(keys[L + R]).query(v)
feet = [(dist < 0.13) & (idx // 4 == i) for i in range(2)]
x, y, X, Y = d["bbox"]
sc, tx, ty = d["pred_camera"] * [-1, 1, -1]
foc = np.hypot(408, 510)
scale = 2 / (max(X - x, Y - y) * sc)
origin = np.array(
    [tx + scale * (x + X - 408) / 2, ty + scale * (y + Y - 510) / 2, foc * scale]
)


def basis(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, s, -c], [0, -c, -s]])


def low(a):
    return np.array([(v[i] @ basis(a)[2]).min() for i in feet])


# Recover the pitch by assuming both feet reach the same floor.
angle = brentq(lambda a: np.diff(low(a))[0], -0.35, 0.52)
B = basis(angle)
base = low(angle).mean()


def world(arr):
    p = arr @ B.T
    p[..., 2] -= base
    return p


cam = world(-origin)
V = world(v)


def floor(uv):
    """Intersect a ray through each image point with z=0."""
    rays = np.column_stack((np.array(uv) - [204, 255], np.full(len(uv), foc))) @ B.T
    return cam + (-cam[2] / rays[:, 2:]) * rays


def reproject(ground):
    pts = (ground - np.array([0.0, 0.0, -base])) @ B + origin
    return pts[:, :2] * foc / pts[:, 2:] + [204, 255]


mask = np.float32(json.loads((DATA / "paint.json").read_text())["mask"])


def contains(points, polygon):
    return np.array(
        [cv2.pointPolygonTest(polygon, tuple(pt), False) >= 0 for pt in points]
    )


def footprint(side, cut=0.075):
    """Trace the exterior of low mesh triangles, omitting the shin."""
    a = np.zeros((1000, 1000), np.uint8)
    p = np.int32((V[:, :2] + 0.5) * 1000)
    sel = (feet[side] & (V[:, 2] < cut))[f].all(1)
    for poly in p[f[sel]]:
        cv2.fillConvexPoly(a, poly, 255)
    contours = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError("No footprint in the expected crop. Check pose and pitch.")
    c = max(contours, key=cv2.contourArea)
    return cv2.approxPolyDP(c, 1.35, True).reshape(-1, 2) / 1000 - 0.5


outlines = [footprint(j) for j in (0, 1)]


def overlap(points, outline):
    """Count registered paint pixel centers inside a continuous floor polygon."""
    return int(contains(floor(points + 0.5)[:, :2], np.float32(outline)).sum())


def result():
    counts = [overlap(mask, outline) for outline in outlines]
    return dict(
        call="INSIDE" if counts[1] else "OUTSIDE",
        pitch_deg=round(float(np.degrees(angle)), 4),
        paint_samples=len(mask),
        left_hits=counts[0],
        right_hits=counts[1],
        meaning="Estimated overlap of the projected right foot and letter S. Contact unknown.",
    )


# The call is based on the source samples, independent of the display zoom.
CALL = result()["call"]
INSIDE = CALL == "INSIDE"
CAPTION = (
    "Part of the right foot projects onto the S."
    if INSIDE
    else "No right-foot overlap was found."
)

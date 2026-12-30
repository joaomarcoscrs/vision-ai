"""Recover the photo camera from the crosses on its glass plate.

Apollo's Hasselblads pressed a glass plate against the film with crosses 10 mm apart. Finding the
crosses in the scan gives pixels per millimetre, and the 60 mm lens gives the focal length in pixels.
"""

import cv2
import numpy as np

LENS_MM, STEP_MM = 60.0, 10.0


def cross_response(grey):
    """High where a thin dark vertical line meets a thin dark horizontal line."""

    def thin(blurred, axis):
        side = (3, 1) if axis == 1 else (1, 3)
        a, b = (cv2.blur(np.roll(blurred, shift, axis), side) for shift in (6, -6))
        return np.minimum(a, b) - blurred

    return np.minimum(thin(cv2.blur(grey, (1, 61)), 1), thin(cv2.blur(grey, (61, 1)), 0))


def calibrate(path):
    grey = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY).astype("f4")
    response = cross_response(grey)
    peak = np.clip(cv2.dilate(response, np.ones((7, 7))), 0, 12)
    height, width = grey.shape
    grid = np.array([(i, j) for i in range(-2, 3) for j in range(-2, 3)], float)

    best = (-1.0,)
    for step in np.arange(420, 480, 1.0):
        for cx in range(1120, 1230, 3):
            for cy in range(1130, 1240, 3):
                x, y = (grid * step + (cx, cy)).astype(int).T
                ok = (x > 4) & (x < width - 4) & (y > 4) & (y < height - 4)
                score = peak[y[ok], x[ok]].sum()
                if score > best[0]:
                    best = (score, step, cx, cy)
    _, step, cx, cy = best

    found, where = [], []
    for i, j in grid:
        x, y = int(cx + i * step), int(cy + j * step)
        window = response[max(y - 9, 0) : y + 10, max(x - 9, 0) : x + 10]
        if window.shape != (19, 19) or window.max() <= 5:
            continue
        dy, dx = np.unravel_index(window.argmax(), window.shape)
        found.append((i, j, 1.0))
        where.append((x - 9 + dx, y - 9 + dy))
    found, where = np.array(found), np.array(where, float)
    fit = np.linalg.lstsq(found, where, rcond=None)[0]
    good = np.abs(found @ fit - where).max(1) < 4
    fit = np.linalg.lstsq(found[good], where[good], rcond=None)[0]
    focal = np.linalg.norm(fit[:2], axis=1).mean() * LENS_MM / STEP_MM
    return dict(
        crosses=int(good.sum()),
        rms_px=float(np.sqrt(((found[good] @ fit - where[good]) ** 2).mean())),
        focal_px=float(focal),
        centre_px=[float(v) for v in fit[2]],
    )

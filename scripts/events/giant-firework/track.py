"""Follow what glows: every spark of the first burst, and the three shells on their way up."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

import sources

SHOTS = ((354, 587), (842, 1065), (1423, 1644))  # first frame lit by each launch and by each burst
FIRST, LAST, MIDDLE = 596, 745, 660  # frames of the first burst where single sparks can be told apart


def sparks(image):
    """Bright points smaller than their surroundings, to a fraction of a pixel: x, y, strength."""
    image = image.astype(np.float32)
    grey = cv2.resize(image.max(2) / 2 + image.mean(2) / 2, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    peak = cv2.GaussianBlur(grey, (0, 0), 2.0) - cv2.GaussianBlur(grey, (0, 0), 4.5)
    y, x = np.nonzero((peak == maximum_filter(peak, 7)) & (peak > 9))
    keep = (x > 640) & (x < 1860) & (y > 60) & (y < 1150)
    y, x = y[keep], x[keep]
    here = peak[y, x]

    def shift(a, b):  # vertex of the parabola through three neighbours
        return np.clip((b - a) / (2 * (2 * here - a - b) + 1e-6), -0.5, 0.5)

    return np.c_[
        (x + shift(peak[y, x - 1], peak[y, x + 1]) + 0.5) / 2 - 0.5,
        (y + shift(peak[y - 1, x], peak[y + 1, x]) + 0.5) / 2 - 0.5,
        here,
    ]


def growth(now, then, scale, offset):
    """How the whole burst grows and falls between two frames."""
    tree = cKDTree(then[:, :2])
    for reach in (6, 4, 3, 2, 1.5, 1.5):
        gap, match = tree.query(now[:, :2] * scale + offset)
        a, b = now[gap < reach, :2], then[match[gap < reach], :2]
        da, db = a - a.mean(0), b - b.mean(0)
        scale = (da * db).sum() / (da**2).sum()
        offset = b.mean(0) - scale * a.mean(0)
    return scale, offset


def follow(points):
    """Link the points of each frame into one path per spark. NaN where a spark is not seen."""
    step, state = {}, (1.004, np.array([638.0, 290.0]) * (1 - 1.004))
    for i in range(MIDDLE, LAST - 1):
        step[i] = state = growth(points[i], points[i + 1], *state)
    state = step[MIDDLE]
    for i in range(MIDDLE - 1, FIRST - 1, -1):
        step[i] = state = growth(points[i], points[i + 1], *state)

    paths = np.full((len(points[MIDDLE]), LAST - FIRST, 2), np.nan)
    paths[:, MIDDLE - FIRST] = points[MIDDLE][:, :2]
    for direction, stop in ((1, LAST - 1), (-1, FIRST)):
        active = [(k, np.zeros(2), 0) for k in range(len(paths))]  # spark, its own drift, frames missed
        for i in range(MIDDLE, stop, direction):
            guess = []
            for k, drift, missed in active:
                at = i - direction * missed
                p = paths[k, at - FIRST]
                for j in range(at, i + direction, direction):
                    scale, offset = step[j] if direction > 0 else step[j - 1]
                    p = scale * p + offset if direction > 0 else (p - offset) / scale
                guess.append(p + drift * (missed + 1))
            if not guess:
                break
            nxt = points[i + direction]
            gap, match = cKDTree(nxt[:, :2]).query(np.array(guess))
            owner = {}
            for a in np.argsort(gap):
                if gap[a] < 2.2:
                    owner.setdefault(match[a], a)
            found = {a: m for m, a in owner.items()}
            still = []
            for a, (k, drift, missed) in enumerate(active):
                if a in found:
                    paths[k, i + direction - FIRST] = nxt[found[a], :2]
                    if missed == 0:
                        drift = drift + 0.3 * (nxt[found[a], :2] - guess[a])
                    still.append((k, drift, 0))
                elif missed < 3:
                    still.append((k, drift, missed + 1))
            active = still
    return paths


def shell(grey, burst):
    """The bright tip of a rising shell, from its burst back to its launch: frame, x, y."""
    path, tip = [], None
    for i in range(len(grey) - 1, 8, -1):
        if tip is None:
            x0, x1, y0, y1 = 560, 720, 100, 640
        else:
            x0, x1, y0, y1 = int(tip[0]) - 9, int(tip[0]) + 10, max(0, int(tip[1]) - 4), int(tip[1]) + 14
        patch = cv2.GaussianBlur(grey[i, y0:y1, x0:x1].astype(np.float32), (0, 0), 1.0)
        level = 90 if tip is None else max(60, 0.45 * patch.max())
        y, x = np.nonzero(patch > level)
        if len(y) == 0:
            continue
        top = y.min()
        column = patch[:, int(round(x[y <= top + 1].mean()))]
        edge = (column[top] - level) / max(1e-3, column[top] - column[top - 1]) if top > 0 and tip is not None else 0
        tip = (x[y <= top + 1].mean() + x0, top + y0 - edge)
        path.append((burst - len(grey) + i, *tip))
    return np.array(path[::-1])


def track():
    """Everything the measurement needs from the pixels."""
    with ThreadPoolExecutor() as pool:
        points = dict(zip(range(FIRST, LAST), pool.map(sparks, sources.frames(FIRST, LAST))))
    paths = follow(points)
    paths = paths[(~np.isnan(paths[:, :, 0])).sum(1) > 90]  # seen for more than 3.6 s
    shells = {}
    for k, (launch, burst) in enumerate(SHOTS):
        grey = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in sources.frames(launch, burst)])
        shells[f"shell{k}"] = shell(grey, burst)
    return dict(paths=paths.astype(np.float32), **shells)

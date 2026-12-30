"""Follow the astronaut's backpack in the TV clip and fit the free fall."""

import cv2
import numpy as np

FPS, START_MS, FRAMES = 29.97, 24500, 260
BOX = (79, 16, 119, 88)  # the backpack at the top of the first jump, x0 y0 x1 y1
APEX_FRAME = 96
JUMPS = ((2.3, 4.4, 0.55), (5.4, 7.4, 0.50))  # search window and half width of the fit, seconds


def frames(path):
    clip = cv2.VideoCapture(str(path))
    clip.set(cv2.CAP_PROP_POS_MSEC, START_MS)
    return [clip.read()[1] for _ in range(FRAMES)]


def _peak(a, b, c):
    bend = a - 2 * b + c
    return 0.0 if bend == 0 else 0.5 * (a - c) / bend


def track(images, box=BOX, template_frame=APEX_FRAME):
    """Template match in every frame, refined below one pixel. Returns x, y and score."""
    grey = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype("f4") for f in images]
    x0, y0, x1, y1 = box
    template = grey[template_frame][y0:y1, x0:x1]
    out = []
    for image in grey:
        r = cv2.matchTemplate(image[:200, :220], template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(r)
        dx = _peak(*r[y, x - 1 : x + 2]) if 0 < x < r.shape[1] - 1 else 0
        dy = _peak(*r[y - 1 : y + 2, x]) if 0 < y < r.shape[0] - 1 else 0
        out.append((x + dx, y + dy, score))
    return np.array(out)


def fall(points):
    """Acceleration in px/s² of each jump, from a parabola through the time in the air."""
    t = np.arange(len(points)) / FPS
    y = points[:, 1]
    out = []
    for start, stop, half in JUMPS:
        inside = (t >= start) & (t <= stop)
        top = t[np.argmin(np.where(inside, y, np.inf))]
        k = abs(t - top) < half
        c = np.polyfit(t[k], y[k], 2)
        apex = -c[1] / 2 / c[0]
        out.append(dict(px_s2=2 * c[0], apex_s=apex, apex_px=np.polyval(c, apex), rms_px=(y[k] - np.polyval(c, t[k])).std()))
    return out


def spread(images):
    """The same fit with other boxes and template frames, to see how much the choice matters."""
    first = track(images)
    found = []
    for frame in (90, 96, 102, 108):
        for box in (BOX, (79, 16, 119, 70), (79, 16, 119, 44), (82, 20, 116, 66)):
            dx, dy = np.round(first[frame, :2] - first[APEX_FRAME, :2]).astype(int)
            moved = (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)
            found.append([j["px_s2"] for j in fall(track(images, moved, frame))])
    return np.array(found)

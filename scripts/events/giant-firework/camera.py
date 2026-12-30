"""Where the camera stood and how high each shell opened, from the three launches and their six bangs.

Axes: x right, y up, z away from the camera, all in metres from the camera. The camera never moves.
"""

import numpy as np
from scipy.optimize import least_squares

import sources
import track

GRAVITY = 9.81
SOUND = 348.5  # metres per second in 28 °C air
CENTRE = np.array([sources.WIDTH / 2, sources.HEIGHT / 2])
# focal length (px), tilt up (rad), drag of a rising shell (1/m), launch site height (m), three distances (m),
# three launch speeds (m/s), three launch instants (frames), sound track offset (frames)
SCALE = np.array([50, 0.02, 1e-4, 5, 50, 50, 50, 10, 10, 10, 0.5, 0.5, 0.5, 1])
START = np.array([850, 0.3, 5.9e-4, -8, 1100, 1050, 1080, 120, 120, 120, 0, 0, 0, 0])
DRAG, DRAG_SD = 5.9e-4, 1.8e-4  # a 300 kg sphere 0.9 m wide
SITE, SITE_SD = -8, 6  # the launch site is on the river bed, a little below the crowd


def climb(speed, drag, t):
    """Height of a shell fired straight up, slowed by gravity and air."""
    terminal, rate = np.sqrt(GRAVITY / drag), np.sqrt(GRAVITY * drag)
    angle = np.arctan(speed / terminal)
    return (np.log(np.cos(np.clip(angle - rate * t, 0, None))) - np.log(np.cos(angle))) / drag


def predict(p, shells):
    """Image height of each shell over time, then distances to launch and burst and the height gained."""
    rows, summary = [], []
    for k, (launch, burst) in enumerate(track.SHOTS):
        distance, speed, late = p[4 + k], p[7 + k], p[10 + k]
        rise = climb(speed, p[2], (shells[k][:, 0] - launch + 0.5 + late) / sources.FPS)
        rows.append(CENTRE[1] - p[0] * np.tan(np.arctan2(p[3] + rise, distance) - p[1]))
        height = climb(speed, p[2], (burst - launch + late) / sources.FPS)
        summary.append((np.hypot(distance, p[3]), np.hypot(distance, p[3] + height), height))
    return rows, np.array(summary)


def residuals(q, shells, bangs, trust_sound):
    p = q * SCALE
    rows, summary = predict(p, shells)
    parts = [(y - s[:, 2]) / 2 / np.sqrt(len(y) / 12) for y, s in zip(rows, shells)]  # about 12 independent looks each
    for k, (launch, burst) in enumerate(track.SHOTS):
        flash = sources.seconds(np.array([launch - 0.5 - p[10 + k], burst - 0.5]))
        parts.append(trust_sound * (flash + summary[k, :2] / SOUND + p[13] / sources.FPS - bangs[k]) / 0.03)
    parts.append([(p[2] - DRAG) / DRAG_SD, (p[3] - SITE) / SITE_SD, *(p[10:13] / 0.5), p[13]])
    return np.concatenate(parts)


def solve(shells, bangs, trust_sound=1.0):
    """Best camera, its covariance and the summary of each shot."""
    shells = [s[(s[:, 0] > a + 16) & (s[:, 0] < b - 1)] for s, (a, b) in zip(shells, track.SHOTS)]  # clear of the bridge
    fit = least_squares(residuals, START / SCALE, args=(shells, bangs, trust_sound))
    covariance = np.linalg.pinv(fit.jac.T @ fit.jac) * np.outer(SCALE, SCALE)
    p = fit.x * SCALE
    return p, covariance, predict(p, shells)[1]


def view(p):
    """Focal length, tilt, distance and height of the first burst as the camera sees it."""
    launch, burst = track.SHOTS[0]
    return np.array([p[0], p[1], p[4], p[3] + climb(p[7], p[2], (burst - launch + p[10]) / sources.FPS)])

"""What happens at each moment of the film: where the camera is and how old the firework is.

Camera axes everywhere: x right, y up, z away from the place it was filmed from, in metres.
"""

import math

import numpy as np
from scipy.interpolate import PchipInterpolator

import burst
import camera
import ground
import sources
import track

W, H, FPS = 1080, 1350, 30
CROP, ZOOM = 350, H / sources.HEIGHT  # left edge of the part of the footage we show, and its enlargement
FLASH = track.SHOTS[0][1] - 0.5  # footage frame of the burst
KEPT = 587, 785  # footage frames the film uses
OPENING = 0.2  # the film starts this long after the flash
LIFT, WIDE, REWIND, CLIMB = 6.0, 9.0, 10.7, 12.3
BURST = CLIMB + 7 / 3  # the shell really climbs for 9.3 s, shown four times faster
FLY = BURST + 6.5
WIPE, NUMBERS, END = FLY + 5.7, FLY + 6.7, FLY + 9.7
AGE = np.array(  # film second, seconds since the burst
    [(0, OPENING), (LIFT, LIFT + OPENING), (LIFT + 1, 6.1), (REWIND, 4.6), (CLIMB - 0.2, 0), (BURST, 0)]
    + [(BURST + 5.7, 5.7), (FLY, 5.7), (WIPE, 3.8), (END, 3.8 + END - WIPE)]
)
TOWER = np.array([-338, ground.RIVER_BED, 0])  # Eiffel Tower, for size, from the point under the burst


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def age(t):
    return float(np.interp(t, *AGE.T))


def tower_height(t):
    """The Eiffel Tower rises from the ground before the shell does. From 0 to 1."""
    return float(smooth((t - CLIMB + 1.0) / 0.7)) if t < FLY + 2.6 else 0.0


def frame(t):
    """The footage frame showing the same instant."""
    return FLASH + age(t) * sources.FPS


class Scene:
    """The measured firework, ready to be looked at from anywhere."""

    STEP = 0.02

    def __init__(self, solution):
        g, s = solution["shared"], solution["sparks"]
        self.times = np.arange(0, 8, self.STEP)
        middle = np.array([g[14], g[3], g[2]])
        # The fit allows a small roll that stands in for sideways wind. Turn the sparks instead of the camera.
        c, k, a, b = np.cos(g[13]), np.sin(g[13]), np.cos(g[1]), np.sin(g[1])
        tilt = np.array([[1, 0, 0], [0, a, -b], [0, b, a]])
        roll = np.array([[c, k, 0], [-k, c, 0], [0, 0, 1]])
        turn = tilt.T @ roll @ tilt
        self.sparks = (burst.fly(g[None], s, self.times) + middle) @ turn.T
        self.middle = middle @ turn.T
        self.towards = np.cos(s[:, 1])  # 1 flies straight at the camera, -1 straight away
        self.focal, self.tilt = g[0], g[1]
        self.launch, self.shots = solution["camera"], solution["shots"]
        self.under = np.array([self.middle[0], ground.RIVER_BED, self.middle[2]])

    def at(self, t):
        """Every spark t seconds after the burst."""
        i = np.clip(np.asarray(t, float) / self.STEP, 0, len(self.times) - 1.001)
        n = np.floor(i).astype(int)
        f = (i - n)[..., None]
        return self.sparks[:, n] * (1 - f) + self.sparks[:, n + 1] * f

    def shell(self, share):
        """Height of the rising shell, from 0 at the launch to 1 at the burst, scaled to end where it opened."""
        p = self.launch
        total = (track.SHOTS[0][1] - track.SHOTS[0][0] + p[10]) / sources.FPS
        rise = camera.climb(p[7], p[2], np.asarray(share) * total) / camera.climb(p[7], p[2], total)
        return self.under + rise[..., None] * (self.middle - self.under)

    def views(self):
        """Key views: film second, position, direction (degrees around and up), focal length and centre in pixels."""
        filmed = (0, 0, 0, 0, math.degrees(self.tilt), self.focal * ZOOM, (sources.WIDTH / 2 - CROP) * ZOOM, H / 2)
        m = self.middle

        def orbit(around, up, far, at, focal, cx, cy, look=None):
            a, e = math.radians(around), math.radians(up)
            p = np.array(at) + far * np.array([math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)])
            return (*p, -around, -up if look is None else look, focal, cx, cy)

        far, scale = 1700, 1.24  # metres, and pixels per metre at the burst
        side = lambda a: orbit(a, 0, far, (m[0] - 5, 290, m[2]), scale * far, 540, 885)
        wide = lambda a: orbit(a, 27, 2750, (0, 190, 640), 1700, 540, 720)
        return [
            (LIFT, *filmed),
            (LIFT + 0.35, *filmed),
            (WIDE, *wide(52)),
            (REWIND, *wide(76)),
            (CLIMB, *side(168)),
            (FLY, *side(180)),
            (FLY + 2.0, m[0] + 80, 400, m[2] + 420, -181, 2, 1000, 540, 700),
            (FLY + 3.0, m[0] + 20, 400, m[2] - 20, -203, 4, 760, 540, 675),
            (FLY + 3.7, m[0] + 20, 330, m[2] - 320, -262, 7, 780, 540, 675),
            (FLY + 4.4, m[0] + 10, 215, m[2] - 640, -322, 11, 960, 540, 675),
            (FLY + 5.0, m[0], 80, m[2] - 910, -350, 15, 1300, 540, 675),
            (WIPE - 0.1, *filmed[:3], -360, *filmed[4:]),
            (END, *filmed[:3], -360, *filmed[4:]),
        ]

    def camera(self, t):
        """Position, rows of the rotation (right, down, ahead), focal length and centre."""
        keys = getattr(self, "keys", None) or self.views()
        self.keys = keys
        through = [k for k in keys if FLY <= k[0] < END]
        if FLY < t < through[-1][0]:  # one smooth flight through the firework
            v = self.flight(t) if hasattr(self, "flight") else None
            if v is None:
                rows = np.array(through)
                rows[:, 6] = np.log(rows[:, 6])
                self.flight = PchipInterpolator(rows[:, 0], rows[:, 1:])
                v = self.flight(t)
            v[5] = math.exp(v[5])
            return self.pose(v)
        i = max(k for k in range(len(keys) - 1) if keys[k][0] <= t or k == 0)
        a, b = np.array(keys[i][1:]), np.array(keys[i + 1][1:])
        u = np.clip((t - keys[i][0]) / (keys[i + 1][0] - keys[i][0]), 0, 1)
        slow = i in (2, 4)  # these two drift through, so they do not stop at their ends
        f = u if slow else smooth(u)
        v = a * (1 - f) + b * f
        v[5] = math.exp(math.log(a[5]) * (1 - f) + math.log(b[5]) * f)
        if i in (1, 3):  # swing around the firework instead of cutting through it
            pivot = np.array([self.middle[0], 200, self.middle[2] - 250 * (i == 1)])
            pa, pb = a[:3] - pivot, b[:3] - pivot
            angle = lambda p: math.atan2(p[0], -p[2])
            r = np.hypot(pa[0], pa[2]) * (1 - f) + np.hypot(pb[0], pb[2]) * f
            q = angle(pa) * (1 - f) + angle(pb) * f
            v[0], v[2] = pivot[0] + r * math.sin(q), pivot[2] - r * math.cos(q)
        return self.pose(v)

    def pose(self, v):
        around, up = math.radians(v[3]), math.radians(v[4])
        ahead = np.array([math.sin(around) * math.cos(up), math.sin(up), math.cos(around) * math.cos(up)])
        right = np.array([math.cos(around), 0, -math.sin(around)])
        return v[:3], np.array([right, np.cross(ahead, right) * -1, ahead]), v[5], v[6], v[7]


def look(points, view):
    """Output pixels and distance ahead of points in metres."""
    p, rows, focal, cx, cy = view
    q = (np.asarray(points, float) - p) @ rows.T
    ahead = np.maximum(q[..., 2], 1e-3)
    return np.stack([cx + focal * q[..., 0] / ahead, cy + focal * q[..., 1] / ahead], -1), q[..., 2]

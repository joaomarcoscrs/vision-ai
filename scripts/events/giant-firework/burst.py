"""Turn the flat paths of the sparks into flights in 3D.

Every spark leaves the same point, slows down in the air and falls with gravity. A spark flying towards the
camera looks different from one flying away, so its path in the picture says which way it went. The unknowns
are two angles, a speed and a drag for each spark, plus the camera, the wind and the drag they all share.
"""

import numpy as np

import sources
import track

SHARED = "focal tilt distance height speed drag growth curve drift_x drift_y drift_z wind_x wind_z roll offset".split()
START = np.array([876, 0.29, 1113, 431, 215, 6.0, 0.15, 0, 0, 5, 0, 0, 0, 0, -2.0])  # drag in 1/km
STEP = np.array([1, 1e-4, 1, 1, 0.2, 0.01, 1e-3, 3e-4, 0.02, 0.02, 0.05, 0.02, 0.05, 1e-4, 0.05])
SPREAD = np.array([0.5, 3e-4, 1, 1, 1e3, 1e3, 0.5, 0.1, 0.5, 1, 0.5, 1, 1, 0.01, 50])  # how far each may move
FREE = np.array([1e4, 5, 1e4, 1e4])  # the first four when the sparks must find the camera on their own
SPEEDS, DRAGS, BALANCE, SOFT = 0.08, 0.08, 0.03, 1.5  # spread of speeds, of drags, of the two halves; px
FIRST_FLIGHT, EVERY, NOTHING = np.array([4, 5, 6, 7, 9]), np.arange(15), np.array([], int)
TICK = 0.05


def directions(s):
    """Unit vectors. Angle 0 is around the line of sight, angle 1 is measured from it, 0 flies at the camera."""
    side = np.sin(s[..., 1])
    return np.stack([side * np.cos(s[..., 0]), side * np.sin(s[..., 0]), -np.cos(s[..., 1])], -1)


def fly(g, s, times):
    """Metres from the burst, for every spark and time."""
    wind = np.stack([g[..., 11], 0 * g[..., 11], g[..., 12]], -1)
    v = directions(s) * (g[..., 4] * np.exp(s[..., 2]))[..., None] + g[..., 8:11]
    drag = (g[..., 5] * 1e-3 * np.exp(s[..., 3]))[..., None]
    growth, curve, down = g[..., 6, None], g[..., 7, None], np.array([0, -9.81, 0])

    def pull(v, t):
        air = v - wind
        return down - drag * np.exp(growth * t + curve * t * t) * np.sqrt((air * air).sum(-1, keepdims=True)) * air

    p = np.zeros_like(v)
    path = [p]
    for i in range(int(np.ceil(times.max() / TICK)) + 1):
        parts = 4 if i == 0 else 1  # they leave at more than 200 m/s, so start with small steps
        h = TICK / parts
        for j in range(parts):
            t = i * TICK + j * h
            a = pull(v, t)
            b = pull(v + h / 2 * a, t + h / 2)
            c = pull(v + h / 2 * b, t + h / 2)
            d = pull(v + h * c, t + h)
            p = p + h * v + h * h / 6 * (a + b + c)
            v = v + h / 6 * (a + 2 * b + 2 * c + d)
        path.append(p)
    path = np.stack(path, -2)
    at = times / TICK
    i = np.floor(at).astype(int)
    f = (at - i)[:, None]
    return path[..., i, :] * (1 - f) + path[..., i + 1, :] * f


def project(points, g):
    """Pixels of points given in metres from the burst."""
    g = g[..., None, :]
    c, s = np.cos(g[..., 1]), np.sin(g[..., 1])
    x, y, z = points[..., 0] + g[..., 14], points[..., 1] + g[..., 3], points[..., 2] + g[..., 2]
    depth = y * s + z * c
    a, b = g[..., 0] * x / depth, -g[..., 0] * (y * c - z * s) / depth
    c, s = np.cos(g[..., 13]), np.sin(g[..., 13])
    return np.stack([sources.WIDTH / 2 + c * a - s * b, sources.HEIGHT / 2 + s * a + c * b], -1)


def mirrored(s):
    other = s.copy()
    other[:, 1] = np.pi - other[:, 1]
    return other


class Burst:
    """One set of spark paths and the prior for what they share."""

    def __init__(self, paths, start=START, spread=SPREAD, every=5, first=track.FIRST, burst=track.SHOTS[0][1] - 0.3):
        frames = np.arange(0, paths.shape[1], every)
        self.seen = ~np.isnan(paths[:, frames, 0])
        self.pixels = np.nan_to_num(paths[:, frames].astype(float))
        self.times = (first + frames - burst) / sources.FPS
        self.start, self.spread = np.array(start, float), np.array(spread, float)

    def miss(self, g, s):
        return np.linalg.norm(project(fly(g[None], s, self.times), g[None]) - self.pixels, axis=-1) * self.seen

    def costs(self, g, s):
        soft = 2 * SOFT**2 * (np.sqrt(1 + (self.miss(g, s) / SOFT) ** 2) - 1)
        return soft.sum(1) + (s[:, 2] / SPEEDS) ** 2 + (s[:, 3] / DRAGS) ** 2

    def total(self, g, s, free):
        prior = (((g - self.start) / self.spread)[free] ** 2).sum()
        return self.costs(g, s).sum() + prior + (np.cos(s[:, 1]).mean() / BALANCE) ** 2

    def refine(self, g, s, free, rounds):
        """Damped Gauss-Newton. The sparks only meet through the shared numbers, so each is solved on its own."""
        n, m, damping = len(s), len(free), 1e-2
        best = self.total(g, s, free)
        for _ in range(rounds):
            gs = np.repeat(g[None], 1 + m + 4, 0)[:, None, :].repeat(n, 1)
            ss = np.repeat(s[None], 1 + m + 4, 0)
            for j, q in enumerate(free):
                gs[1 + j, :, q] += STEP[q]
            for j in range(4):
                ss[1 + m + j, :, j] += 1e-4
            p = project(fly(gs, ss, self.times), gs)
            r = (p[0] - self.pixels) * self.seen[..., None]
            weight = self.seen / np.sqrt(1 + (r**2).sum(-1) / SOFT**2)
            jg = np.stack([(p[1 + j] - p[0]) / STEP[q] for j, q in enumerate(free)] or [p[0]], -1)[..., :m]
            js = np.stack([(p[1 + m + j] - p[0]) / 1e-4 for j in range(4)], -1)
            aa = np.einsum("nt,ntai,ntaj->ij", weight, jg, jg) + np.diag(1 / self.spread[free] ** 2)
            ab = np.einsum("nt,ntai,ntaj->nij", weight, js, jg)
            bb = np.einsum("nt,ntai,ntaj->nij", weight, js, js)
            ra = np.einsum("nt,ntai,nta->i", weight, jg, r) + ((g - self.start) / self.spread**2)[free]
            rb = np.einsum("nt,ntai,nta->ni", weight, js, r)
            for j, size in ((2, SPEEDS), (3, DRAGS)):
                bb[:, j, j] += 1 / size**2
                rb[:, j] += s[:, j] / size**2
            tie = np.zeros((n, 4))  # the balance between the halves links every spark: one extra row
            tie[:, 1] = -np.sin(s[:, 1]) / n / BALANCE
            rb += tie * np.cos(s[:, 1]).mean() / BALANCE
            for _ in range(6):
                inverse = np.linalg.inv(bb + damping * np.einsum("nii->ni", bb)[:, :, None] * np.eye(4) + 1e-9 * np.eye(4))
                small = aa + damping * np.diag(np.diag(aa)) - np.einsum("nji,njk,nkl->il", ab, inverse, ab)

                def step(a, b):
                    y = np.einsum("nij,nj->ni", inverse, b)
                    x = np.linalg.solve(small, a - np.einsum("nji,nj->i", ab, y)) if m else a
                    return x, y - np.einsum("nij,njk,k->ni", inverse, ab, x)

                (xa, xb), (ya, yb) = step(-ra, -rb), step(np.zeros(m), tie)
                pull = (tie * xb).sum() / (1 + (tie * yb).sum())
                g2, s2 = g.copy(), s + np.clip(xb - pull * yb, -0.4, 0.4)
                g2[free] += xa - pull * ya
                cost = self.total(g2, s2, free)
                if np.isfinite(cost) and cost < best:
                    break
                damping *= 5
            else:
                break
            done = best - cost < 1e-5 * best
            g, s, best, damping = g2, s2, cost, max(damping / 4, 1e-6)
            if done:
                break
        return g, s

    def solve(self, rounds=6):
        """Shared numbers and one row per spark."""
        final = np.array([p[np.nonzero(ok)[0][-1]] for p, ok in zip(self.pixels, self.seen)])
        out = final - np.median(final, 0)
        size = np.linalg.norm(out, axis=1)
        tilt = np.arcsin(np.clip(size / np.percentile(size, 97), 0, 0.97))
        s = np.c_[np.arctan2(-out[:, 1], out[:, 0]), tilt, np.zeros((len(out), 2))]
        s[::2] = mirrored(s[::2])
        g = self.start.copy()
        for k in range(rounds):
            g, s = self.refine(g, s, FIRST_FLIGHT if k < 2 else EVERY, 8 if k < 2 else 12)
            # Near half or far half? Fit both and keep the better one, as long as the halves stay balanced.
            here, there = self.refine(g, s, NOTHING, 4)[1], self.refine(g, mirrored(s), NOTHING, 6)[1]
            gain = self.costs(g, there) - self.costs(g, here)
            change = (np.cos(there[:, 1]) - np.cos(here[:, 1])) / len(s)
            mean = np.cos(here[:, 1]).mean()
            s = here.copy()
            for i in np.argsort(gain):
                if gain[i] + ((mean + change[i]) ** 2 - mean**2) / BALANCE**2 < 0:
                    s[i] = there[i]
                    mean += change[i]
        return g, s

    def rms(self, g, s):
        """Typical distance in pixels between each flight and the spark in the video."""
        return np.sqrt((self.miss(g, s) ** 2).sum(1) / self.seen.sum(1))

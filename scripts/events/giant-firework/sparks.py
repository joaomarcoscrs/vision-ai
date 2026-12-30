"""Draw the sparks as light added on top of a picture, with the brightness each one has in the footage."""

import cv2
import numpy as np

import film
import ground
import sources

SIZES = np.array([0.8, 1.1, 1.6, 2.4, 3.6, 5.5, 8.5, 13])  # blur in pixels
NEAR, FAR = np.array([0.10, 0.62, 1.0]), np.array([1.0, 0.36, 0.08])
SMOULDER = 0.8  # seconds a spark leaves behind it
linear = lambda x: np.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


class Light:
    """Collects points of light, then blurs each to its size."""

    def __init__(self):
        self.sums = np.zeros((len(SIZES), film.H * film.W, 3), "f4")

    def add(self, pixels, colour, sigma):
        """Points with a colour that is their total energy."""
        x, y = pixels[..., 0].ravel(), pixels[..., 1].ravel()
        colour = np.broadcast_to(colour, pixels.shape[:-1] + (3,)).reshape(-1, 3)
        kind = np.abs(np.log(np.broadcast_to(sigma, pixels.shape[:-1]).ravel()[:, None] / SIZES)).argmin(1)
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        good = (i >= 0) & (j >= 0) & (i < film.W - 1) & (j < film.H - 1) & (colour.max(1) > 0)
        x, y, i, j, colour, kind = (v[good] for v in (x - i, y - j, i, j, colour, kind))
        for k in np.unique(kind):
            m = kind == k
            for dx, dy, weight in ((0, 0, (1 - x) * (1 - y)), (1, 0, x * (1 - y)), (0, 1, (1 - x) * y), (1, 1, x * y)):
                at = (j[m] + dy) * film.W + i[m] + dx
                for c in range(3):
                    self.sums[k, :, c] += np.bincount(at, weight[m] * colour[m, c], film.W * film.H)

    def line(self, pixels, colour, sigma, visible=True):
        """Lines through pixels (n, m, 2). The colour is the brightness at their centre."""
        step = np.linalg.norm(np.diff(pixels, axis=1), axis=-1)
        length = np.concatenate([step[:, :1], (step[:, 1:] + step[:, :-1]) / 2, step[:, -1:]], 1)
        length = np.minimum(np.maximum(length, 0.05), 60) * visible
        self.add(pixels, colour * (length * sigma * 2.5)[..., None], sigma)

    def image(self, glow=1.0):
        total = np.zeros((film.H, film.W, 3), "f4")
        for size, s in zip(SIZES, self.sums):
            if s.any():
                total += cv2.GaussianBlur(s.reshape(film.H, film.W, 3), (0, 0), float(size))
        small = cv2.resize(total, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        halo = 0.10 * cv2.GaussianBlur(small, (0, 0), 2.5) + 0.07 * cv2.GaussianBlur(small, (0, 0), 9)
        halo += 0.06 * cv2.GaussianBlur(small, (0, 0), 32)
        return total + glow * cv2.resize(halo, (film.W, film.H), interpolation=cv2.INTER_LINEAR)


def brightness(scene):
    """From the footage: light of each spark over time, their shared colour, and how lit the sky is."""
    first, last = 588, 782
    view = (np.zeros(3), scene.camera(0)[1], scene.focal, sources.WIDTH / 2, sources.HEIGHT / 2)
    ages = (np.arange(first, last) - film.FLASH) / sources.FPS
    where = film.look(scene.at(ages), view)[0].astype("f4")
    light, colour, sky = [], [], []
    for k, image in enumerate(sources.frames(first, last)):
        lit = linear(image.astype("f4") / 255)
        near, around = cv2.blur(lit, (5, 5)), cv2.blur(lit, (25, 25))
        grab = lambda im: cv2.remap(im, where[:, k, 0], where[:, k, 1], cv2.INTER_LINEAR).reshape(-1, 3)
        extra = np.maximum(grab(near) - 0.8 * grab(around), 0)
        light.append(extra.max(-1))
        colour.append(np.median(grab(near), 0))
        sky.append(np.median(lit[40:420, 420:560].reshape(-1, 3), 0))  # empty sky to the left of the burst
    light = cv2.blur(np.array(light, "f4"), (1, 3))
    colour = np.array(colour)
    return dict(ages=ages, light=light, colour=colour / colour.max(1, keepdims=True), sky=np.array(sky))


def sampled(table, key, t):
    return np.array([np.interp(t, table["ages"], c) for c in table[key].T]).T


def burst(layer, scene, table, view, t, power=1.0, mirrored=False):
    """The firework t seconds after it opened."""
    if t <= 0:
        return
    back = np.linspace(0, 1, 14)
    points = scene.at(np.maximum(t - SMOULDER * (1 - back), 0))
    if mirrored:
        points = points * [1, -1, 1] + [0, 2 * ground.RIVER_BED, 0]
    pixels, ahead = film.look(points, view)
    fine = np.linspace(0, 13, 53)
    pixels = np.stack([[np.interp(fine, np.arange(14), p) for p in pixels[..., c]] for c in range(2)], -1)
    ahead = np.stack([np.interp(fine, np.arange(14), a) for a in ahead])
    visible = ahead > 15
    sigma = np.clip(view[2] * 1.15 / np.maximum(ahead, 15), 0.8, 13)
    now = np.interp(t, table["ages"], np.arange(len(table["ages"])))
    each = table["light"][int(now)] * (1 - now % 1) + table["light"][min(int(now) + 1, len(table["light"]) - 1)] * (now % 1)
    each = np.clip(each * 5, 0.0, 2.6) * (1 + 1.5 * np.exp(-t * 2))
    tail = np.linspace(0, 1, 53) ** 1.8
    colour = sampled(table, "colour", t) ** 1.3
    layer.line(pixels, power * each[:, None, None] * tail[None, :, None] * colour, sigma, visible)


def flights(layer, scene, view, t, power, start=0.02):
    """The whole path of every spark so far, blue when it flies towards the camera and orange when away."""
    if t <= start or power <= 0:
        return
    u = np.linspace(0, 1, 60)
    pixels, ahead = film.look(scene.at(start + (t - start) * u**1.8), view)
    seen = np.where((ahead > 15)[..., None], np.clip(pixels, -200, film.H + 200), np.nan)
    longest = np.nanmax(np.linalg.norm(np.diff(seen, axis=1), axis=-1), initial=1)
    n = int(np.clip(59 * longest / 1.5, 472, 5900))  # close enough to look like a line
    fine = np.linspace(0, 59, n)
    pixels = np.stack([[np.interp(fine, np.arange(60), p) for p in pixels[..., c]] for c in range(2)], -1)
    ahead = np.stack([np.interp(fine, np.arange(60), a) for a in ahead])
    side = film.smooth(scene.towards * 1.1 + 0.5)[:, None]
    colour = (NEAR * side + FAR * (1 - side))[:, None, :] * (0.25 + 0.75 * np.linspace(0, 1, n) ** 2)[None, :, None]
    layer.line(pixels, power * colour, np.full(ahead.shape, 0.8), ahead > 15)


def shell(layer, scene, view, share, power=1.0):
    """The rising shell and the last part of its trail."""
    if not 0 < share < 1:
        return
    pixels, ahead = film.look(scene.shell(np.linspace(max(share - 0.10, 0), share, 120)), view)
    colour = np.array([1.0, 0.62, 0.25]) * (np.linspace(0, 1, 120)[:, None] ** 2) * power
    layer.line(pixels[None], colour[None], np.full((1, 120), 1.4), ahead[None] > 0)
    layer.add(pixels[-1:], np.array([[1.0, 0.8, 0.5]]) * 60 * power, np.array([2.4]))

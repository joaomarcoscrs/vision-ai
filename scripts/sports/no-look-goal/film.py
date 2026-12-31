"""The edit: what he could see, labels and captions over the 3D pictures."""

import json
import os
import subprocess
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from follow import paint
from measure import at, bodies, head, measure, smooth
from pitch import GOAL, project
from story import END, FPS, OVAL, PER_DEGREE, PLAY, REWIND, STILL, STOP, STRIP, SWEEP, SWEPT, A, B, C, D, ease, moment, source

HERE = Path(__file__).parent
CACHE = HERE / "outputs" / "cache"
W, H = 1080, 1350
WHITE, GREY, AMBER, CYAN = (245, 247, 250), (176, 187, 200), (255, 197, 66), (112, 216, 255)
NIGHT = (17, 11, 7)
TEAMS = ((255, 190, 96), (190, 160, 145), (96, 96, 255))  # points of each team, blue first
UP, DOWN = 62, 68  # degrees of his view above and below the way his head points
fade = lambda t, a, b, d=0.3: ease((t - a) / d) * (1 - ease((t - b + d) / d))


@cache
def font(name, size):
    return ImageFont.truetype(
        str(HERE / "assets" / f"{dict(b='Lato-Bold', r='Lato-Regular', m='IBMPlexMono-Regular')[name]}.ttf"), size
    )


@cache
def heads():
    return smooth(measure())


@cache
def labels():
    return {k: v for p in CACHE.glob("labels_*.json") for k, v in json.loads(p.read_text()).items()}


class Canvas:
    def __init__(self, picture):
        self.im = Image.fromarray(picture[..., ::-1]).convert("RGBA")

    def layer(self, paint, alpha=1.0):
        if alpha < 0.004:
            return
        sheet = Image.new("RGBA", self.im.size, (0, 0, 0, 0))
        paint(ImageDraw.Draw(sheet))
        if alpha < 1:
            sheet.putalpha(sheet.getchannel("A").point(lambda v: int(v * alpha)))
        self.im.alpha_composite(sheet)

    def text(self, x, y, words, name="b", size=48, colour=WHITE, alpha=1.0, anchor="ms", halo=5):
        f = font(name, size)
        self.layer(
            lambda d: d.text(
                (x, y), words, font=f, fill=(4, 8, 14, 190), anchor=anchor, stroke_width=halo, stroke_fill=(4, 8, 14, 150)
            ),
            alpha,
        )
        self.layer(lambda d: d.text((x, y), words, font=f, fill=(*colour, 255), anchor=anchor), alpha)

    def line(self, points, colour, width, alpha=1.0):
        q = [tuple(map(float, p)) for p in points]
        self.layer(lambda d: d.line(q, fill=(*colour, 255), width=width, joint="curve"), alpha)

    def done(self):
        return np.asarray(self.im.convert("RGB"))[..., ::-1]


def shade(picture, top):
    """Darken the top so captions stay readable."""
    y = np.linspace(0, 1, picture.shape[0])[:, None, None]
    k = 1 - top * np.clip(1 - y / 0.24, 0, 1) ** 1.3
    return (picture * k).astype("u1")


@cache
def oval(opened):
    """Mask of his field of view and how far each pixel is from straight ahead, in degrees."""
    y, x = np.mgrid[0:H, 0:W].astype("f4")
    dx, dy = (x - OVAL[0]) / PER_DEGREE, (y - OVAL[1]) / PER_DEGREE
    r = (np.abs(dx / 106.0) ** 2.3 + np.abs(dy / np.where(dy < 0, UP, DOWN) / opened) ** 2.3) ** (1 / 2.3)
    return np.clip((1 - r) * 90, 0, 1)[..., None], np.hypot(dx, dy)


def outline(opened):
    a = np.linspace(0, 2 * np.pi, 361)
    p = lambda v: np.sign(v) * np.abs(v) ** (2 / 2.3)
    return np.stack(
        [
            OVAL[0] + 105.3 * PER_DEGREE * p(np.cos(a)),
            OVAL[1] + opened * PER_DEGREE * np.where(np.sin(a) < 0, UP, DOWN) * p(np.sin(a)) * 0.995,
        ],
        1,
    )


def seen(direction, axes):
    """Where a direction in the stadium lands in the picture of his view."""
    v = axes @ (np.asarray(direction, float) / np.linalg.norm(direction))
    off = np.degrees(np.arccos(np.clip(v[2], -1, 1))) * PER_DEGREE
    return np.array(OVAL) + off * v[:2] / max(np.hypot(*v[:2]), 1e-9)


def lids(t):
    """His view opens like a pair of eyelids."""
    return max(ease((t - C) / 0.45), 0.004)


def through_his_eyes(k, t):
    square = cv2.imread(str(CACHE / f"eyes_{source(k):04d}.png"))
    top = int(OVAL[1] - W / 2)
    view = np.zeros((H, W, 3), "u1")
    a, b = max(top, 0), min(top + W, H)
    view[a:b] = square[a - top : b - top]
    mask, off = oval(lids(t))
    soft, wide = cv2.GaussianBlur(view, (0, 0), 3.0), cv2.GaussianBlur(view, (0, 0), 7.0)
    m1, m2 = np.clip((off - 22) / 38, 0, 1)[..., None], np.clip((off - 60) / 45, 0, 1)[..., None]
    view = (view * (1 - m1) + soft * m1) * (1 - m2) + wide * m2
    base = np.full((H, W, 3), NIGHT, "f4")
    out = base * (1 - mask) + view * mask * 1.3
    strip = cv2.imread(str(CACHE / f"strip_{source(k):04d}.png")).astype("f4")
    x = ease((t - C - 0.4) / 0.35)
    out[H - STRIP :] = strip * x + base[H - STRIP :] * (1 - x)
    out[H - STRIP - 2 : H - STRIP] = np.array((70, 52, 36)) * x + np.array(NIGHT) * (1 - x)
    return np.clip(out, 0, 255).astype("u1")


def eye_labels(c, t, alpha):
    f = moment(t)
    e, axes = head(heads(), f)
    angle = float(at(heads()["right"], heads()["frames"], f)[0])
    c.line(outline(lids(t)), CYAN, 4, 0.9)
    yaw, goal = np.arctan2(axes[2][1], axes[2][0]), np.arctan2(-e[1], -e[0])
    turn = (goal - yaw + np.pi) % (2 * np.pi) - np.pi
    lift = np.arcsin((GOAL[0, 2] - e[2]) / np.linalg.norm(GOAL[0] - e))
    way = lambda a, up=lift: seen((np.cos(a) * np.cos(up), np.sin(a) * np.cos(up), np.sin(up)), axes)
    edge = [way(yaw + turn * s, 0.16) for s in np.linspace(0, 1, 40)]
    c.line([way(yaw, x) for x in np.linspace(-0.05, 0.24, 8)], WHITE, 4, alpha * 0.9)
    c.line(edge, AMBER, 5, alpha)
    x, y = edge[-1]
    c.layer(lambda d: d.polygon([(x - 2, y + 22), (x - 13, y + 2), (x + 9, y + 2)], fill=(*AMBER, 255)), alpha)
    c.text(x + 16, y + 12, "goal", "b", 38, AMBER, alpha, "ls")
    middle = way(yaw + turn * 0.5, 0.16)
    c.text(middle[0] - 8, middle[1] - 22, f"{angle:.0f}°", "b", 66, AMBER, alpha)
    s = way(yaw, 0.24)
    c.text(s[0] - 14, s[1] + 6, "straight ahead", "r", 36, WHITE, alpha * 0.85, "rs")


@cache
def saved():
    return dict(np.load(HERE / "data" / "measurement.npz")), bodies()


def points(frame, where, colour, size):
    """Square dots."""
    x, y = np.round(where).astype(int).T
    for j in range(size * size):
        a, b = x + j % size, y + j // size
        ok = (a >= 0) & (a < W) & (b >= 0) & (b < H)
        frame[b[ok], a[ok]] = np.asarray(colour)[ok] if np.ndim(colour) == 2 else colour


def found(f):
    """What came out of the TV picture at source frame f, drawn where it was found: people, lines, ball and head."""
    d, people = saved()
    frame, i = np.full((H, W, 3), NIGHT, "u1"), int(f)
    centre, view = d["centre"], d["views"][i] * (1 - f + i) + d["views"][i + 1] * (f - i)
    for line in paint().values():
        points(frame, project(line, centre, view), (235, 235, 235), 5)
    away = lambda p: np.linalg.norm(at(p["v"], p["frames"], f).mean(0) - centre)
    for p in sorted((p for p in people.values() if p["frames"][0] <= f <= p["frames"][-1]), key=away, reverse=True):
        v, tri = at(p["v"], p["frames"], f), p["faces"]
        flat, n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), np.zeros_like(v)
        for c in range(3):
            np.add.at(n, tri[:, c], flat)
        toward = (n * (centre - v)).sum(1) / (np.linalg.norm(n, axis=1) * np.linalg.norm(centre - v, axis=1) + 1e-9)
        near, where = toward > 0.02, project(v, centre, view)
        for one in np.round(where[tri[near[tri].any(1)]]).astype("i4"):  # hide what stands behind
            cv2.fillConvexPoly(frame, one, NIGHT)
        points(frame, where[near], np.array(TEAMS[p["team"]]) * (0.35 + 0.65 * toward[near, None]), 3)
    c = Canvas(frame)
    a, b, x, y = at(d["boxes"], d["frames"], f)
    n = 0.16 * (x - a)
    for u, v, du, dv in ((a, b, n, n), (x, b, -n, n), (a, y, n, -n), (x, y, -n, -n)):
        c.line([(u + du, v), (u, v), (u, v + dv)], CYAN, 4)
    if np.isfinite(d["ball"][[i, i + 1], 0]).all():
        ball = d["ball"][i] * (1 - f + i) + d["ball"][i + 1] * (f - i)
        (u, v), m = project([*ball[:2], 0.11], centre, view)[0], 0.17 * view[3] / np.linalg.norm(centre - [*ball[:2], 0])
        c.layer(lambda z: z.ellipse((u - m, v - m, u + m, v + m), outline=(*CYAN, 255), width=4))
    e, axes = head(heads(), f)
    way = project([e + axes[2] * r for r in (0.12, 1.1)], centre, view)
    c.line(way, WHITE, 6)
    c.layer(lambda z: z.ellipse((*(way[1] - 9), *(way[1] + 9)), fill=(*WHITE, 255)))
    return c.done()


def picture(k):
    t = k / FPS
    if C <= t < D:
        frame = through_his_eyes(k, t)
    else:
        frame = cv2.imread(str(CACHE / f"main_{source(k):04d}.png"))
        if t < SWEPT:  # what the models found becomes the scene, from left to right
            x = round((W + 12) * ease((t - SWEEP) / (SWEPT - SWEEP)))
            frame[:, x:] = found(moment(t))[:, x:]
            frame[:, max(x - 6, 0) : max(min(x, W), 0)] = CYAN[::-1]
        frame = shade(frame, 0.8 if t < C else 0.6)
        if t < C:  # the light goes out as we enter his head
            dark = ease((t - C + 0.3) / 0.27)
            frame = (frame * (1 - dark) + np.array(NIGHT) * dark).astype("u1")
    c = Canvas(frame)
    q = labels().get(f"main_{k:04d}") or {}
    still = f"{float(at(heads()['right'], heads()['frames'], STILL)[0]):.0f}°"

    a = 1 - ease((t - A - 0.1) / 0.35)
    c.text(540, 118, "Could Messi see the goal?", "b", 80, WHITE, a)
    c.text(540, 180, "The camera doesn't show it until he shoots.", "r", 42, GREY, a)
    c.text(540, 1300, "What the models found in the TV picture", "r", 42, CYAN, 1 - ease((t - SWEPT + 0.2) / 0.3))

    a = fade(t, A + 0.55, A + 3.0)
    c.text(540, 118, "The same moment in 3D,", "b", 62, WHITE, a)
    c.text(540, 188, "recovered from that one camera", "b", 62, WHITE, a)
    a = fade(t, A + 3.1, B + 0.35)
    c.text(540, 118, "The goal was in his field of view,", "b", 60, WHITE, a)
    c.text(540, 188, f"{still} to his right", "b", 60, AMBER, a)
    if q:
        n = fade(t, A + 3.0, B + 0.2)
        if q.get("inside"):
            c.text(max(q["inside"][0], 185), q["inside"][1], "his field of view", "b", 42, CYAN, n)
        if q.get("ahead"):
            c.text(q["ahead"][0], q["ahead"][1] - 14, "facing", "r", 40, WHITE, n)
        n = fade(t, A + 3.7, B + 0.2)
        if q.get("angle"):
            c.text(q["angle"][0] + 4, q["angle"][1] + 4, still, "b", 58, AMBER, n)
        if q.get("goal"):
            c.text(q["goal"][0], q["goal"][1] - 22, "goal", "b", 40, AMBER, n)
        c.text(540, 1306, "Only the players that camera could see are shown", "r", 36, GREY, fade(t, A + 1.0, B + 0.2) * 0.9)

    if t >= C:
        n = ease((t - C - 0.45) / 0.3) * (t < D)
        if t < D:
            eye_labels(c, t, n)
        c.text(540, 98, "What was in front of him", "b", 62, WHITE, fade(t, C + 0.2, STOP + 0.15))
        c.text(540, 98, f"Still in view, {still} to his right", "b", 62, WHITE, fade(t, STOP + 0.15, D + 0.01, 0.2))
        c.text(540, 156, "going by his head, not his eyes", "r", 40, CYAN, fade(t, C + 0.2, REWIND + 0.15, 0.2))
        c.text(540, 156, "rewind", "m", 38, AMBER, fade(t, REWIND + 0.15, PLAY - 0.1, 0.15))
        c.text(540, 156, "from the moment he gets past the first defender", "r", 38, GREY, fade(t, PLAY - 0.1, STOP + 0.15))
        c.text(26, H - STRIP + 48, "same moment, from behind", "r", 36, GREY, n, "ls")
        c.text(540, H - 24, "This is where his head points, not his eyes.", "r", 40, WHITE, n)
        c.text(540, 118, "The goal stayed in his field of view.", "b", 60, WHITE, fade(t, D + 0.15, END + 1))
        c.text(540, 192, "It just wasn't where he was facing.", "b", 60, AMBER, ease((t - D - 1.7) / 0.35))
        c.text(
            540, 252, "estimated, from the first defender to just before the shot", "r", 38, GREY, ease((t - D - 1.7) / 0.35)
        )
    return c.done()


def piece(job):
    n, frames = job
    ff = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
    ]
    path = CACHE / f"piece_{n}.mkv"
    p = subprocess.Popen([*ff, "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast", str(path)], stdin=subprocess.PIPE)
    for k in frames:
        p.stdin.write(picture(k).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg could not write a part of the video")
    return path


def main():
    cv2.setNumThreads(1)
    n = min(6, os.cpu_count() or 2)
    parts = np.array_split(np.arange(int(END * FPS)), n * 2)
    with Pool(n) as pool:
        paths = pool.map(piece, enumerate(parts), chunksize=1)
    (CACHE / "pieces.txt").write_text("".join(f"file '{p.name}'\n" for p in paths))
    out = HERE / "outputs" / "no-look-goal.mp4"
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-i", str(CACHE / "pieces.txt"), "-c:v", "libx264", "-crf", "17", "-preset", "slow",
         "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(out)], check=True)  # fmt: skip
    for p in paths:
        p.unlink()
    print(out)


if __name__ == "__main__":
    main()

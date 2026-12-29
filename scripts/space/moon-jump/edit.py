"""The 2D layer: opening, labels, the measurement drawn on the TV clip, the final comparison."""

import json
import os
import shutil
import subprocess
from multiprocessing import get_context
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sources
import track

HERE = Path(__file__).parent
CACHE = HERE / "outputs" / "cache"
W, H, FPS = 1080, 1350, 30
OFF = 1.0
CUT0 = 13.6
CUT1 = 22.35  # CUT1 - 0.35 must fall on a whole frame, or 3D frames repeat
S1 = 12.9
END = CUT1 - 0.35 + 27.4 - S1 - OFF
LAB = {round(d["t"] * FPS): d for f in (CACHE / "frames").glob("labels_*.json") for d in json.loads(f.read_text())}
SOL = json.loads((CACHE / "solution.json").read_text())
G = SOL["gravity"]
LO, HI = SOL["gravity_range"]
F = {}


def font(n, s):
    k = (n, s)
    if k not in F:
        F[k] = ImageFont.truetype(
            str(HERE / "assets") + "/%s.ttf" % dict(b="Lato-Bold", r="Lato-Regular", m="IBMPlexMono-Regular")[n], s
        )
    return F[k]


WHITE, GREY, BLUE, AMBER, CYAN, ORANGE = (
    (245, 247, 250),
    (168, 178, 190),
    (96, 176, 255),
    (255, 190, 70),
    (110, 235, 255),
    (255, 140, 60),
)
sm = lambda x: float(np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1)))
win = lambda t, a, b, f=0.25: sm((t - a) / f) * (1 - sm((t - b + f) / f))


class Canvas:
    def __init__(s, bgr):
        s.im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")

    def draw(s, fn, a=1.0):
        if a <= 0.003:
            return
        L = Image.new("RGBA", s.im.size, (0, 0, 0, 0))
        fn(ImageDraw.Draw(L))
        if a < 1:
            L.putalpha(L.getchannel("A").point(lambda v: int(v * a)))
        s.im.alpha_composite(L)

    def text(s, x, y, t, n="b", z=48, c=WHITE, a=1.0, anchor="ls", halo=6):
        s.draw(
            lambda d: d.text(
                (x, y), t, font=font(n, z), fill=(*c, 255), anchor=anchor, stroke_width=halo, stroke_fill=(0, 0, 0, 150)
            ),
            a,
        )
        s.draw(lambda d: d.text((x, y), t, font=font(n, z), fill=(*c, 255), anchor=anchor), a)

    def bracket(s, p, q, label, side, a):
        """A measured length between two image points, with its size beside it"""

        def dr(d):
            for width, colour in ((9, (0, 0, 0, 170)), (5, (*AMBER, 255))):
                d.line([p, q], fill=colour, width=width)
                for X, Y in (p, q):
                    d.line([(X - 12, Y), (X + 12, Y)], fill=colour, width=width)

        s.draw(dr, a)
        middle = (p[1] + q[1]) / 2 + 14
        x, y, anchor = {
            "left": (p[0] - 22, middle, "rs"),
            "right": (p[0] + 22, middle, "ls"),
            "below": (q[0], q[1] + 48, "ms"),
        }[side]
        s.text(x, y, label, "b", 40, AMBER, a, anchor)

    def leader(s, p, q, c, a):
        s.draw(
            lambda d: (
                d.line([(p[0], p[1]), (q[0], q[1])], fill=(*c, 255), width=3),
                d.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=(*c, 255)),
            ),
            a,
        )

    def out(s):
        return cv2.cvtColor(np.array(s.im.convert("RGB")), cv2.COLOR_RGB2BGR)


TV = None


def tv(k):
    global TV
    if TV is None:
        TV = track.frames(sources.CLIP)
    f = TV[int(np.clip(round(k), 0, 259))][3:234, 14:338]
    return cv2.resize(f, (1080, 770), interpolation=cv2.INTER_CUBIC)


PH = None


def photo(x0, y0, w, h, W_, H_):
    global PH
    if PH is None:
        PH = cv2.imread(str(sources.PHOTO))
    A = np.array([[W_ / w, 0, -x0 * W_ / w], [0, H_ / h, -y0 * H_ / h]], float)
    return cv2.warpAffine(PH, A, (W_, H_), flags=cv2.INTER_AREA if w > W_ else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


V0 = SOL["takeoff_m_s"]
AIR = 2 * V0 / G
EAIR = 2 * V0 / 9.81
APEX = SOL["apex_s"]
TOFF = APEX - V0 / G
T1 = 2.35  # TV clip reaches the top of the jump here
K = 2369 / 1350.0
FULL = (40 * K, 0, 1080 * K, 2369.0)  # photo crop that equals the first 3D frame
SPLIT = (20.0, 470.0, 1920.0, 1920 * 580 / 1080.0)


def head(c, t, a, b, text):
    c.text(60, 138, text, "b", 60, WHITE, win(t, a, b))


PK = np.load(HERE / "data" / "track.npz")["points"]
AY = np.polyfit(np.arange(80, 113) / 29.97, PK[80:113, 1], 2)
FALL = SOL["fall_px_s2"]
PXM = SOL["px_per_m"]
BW, BH = (track.BOX[2] - track.BOX[0]) * 1080 / 324, (track.BOX[3] - track.BOX[1]) * 770 / 231
QUAD = np.array([(738, 497), (615, 502), (617, 587), (739, 583)], "f4")
HOLD = 1.9
SIZES = (  # published sizes, drawn between points of the TV frame at the top of the jump
    ("66 cm", (76, 39), (76, 85), "left"),  # main backpack box
    ("1.9 m", (145, 21.5), (145, 155), "right"),  # boots to the top of the backpack
    ("76 cm", (260, 39.5), (257, 82), "right"),  # flag
    ("1.95 m", (253, 39.5), (244.3, 181), "below"),  # pole above ground
)
TY = 205  # the TV picture inside the 3D view (seen from behind), and where the panel lands


def measure_shot(t):
    """The measurement itself, drawn on the real TV clip"""
    x = t - CUT0
    g = sm(x / 0.55)
    base = cv2.imread(str(CACHE / "frames" / ("%04d.png" % int(round((CUT0 - OFF) * FPS)))))
    im = (base * (1 - g) ** 1.5).astype("u1")
    held = min(x, 0.55 + HOLD)  # the frame stays still while the known sizes appear
    x -= max(0, held - 0.55)
    tt = 3.2 if x <= 0.55 else 3.2 - (x - 0.55) / 0.35 * 0.95 if x < 0.9 else min(4.3, 2.25 + (x - 0.9) * 0.6)
    k = tt * 29.97
    pic = tv(k)
    dst = np.array([(0, TY), (1080, TY), (1080, TY + 770), (0, TY + 770)], "f4")
    Hm = cv2.getPerspectiveTransform(np.array([(0, 0), (1080, 0), (1080, 770), (0, 770)], "f4"), QUAD * (1 - g) + dst * g)
    if g >= 1:
        im[TY : TY + 770] = pic
        shade = np.clip((np.arange(W) - 440) / 120.0, 0, 1)[None, :, None]  # room for the plot
        im[TY : TY + 770] = (im[TY : TY + 770] * (1 - 0.55 * sm((x - 0.9) / 0.3) * shade)).astype("u1")
    else:
        w = cv2.warpPerspective(pic, Hm, (W, H), flags=cv2.INTER_AREA)
        m = cv2.warpPerspective(np.full((770, 1080), 255, "u1"), Hm, (W, H))[..., None] / 255.0
        im = (im * (1 - m) + w * m).astype("u1")
    c = Canvas(im)
    al = sm((held - 0.4) / 0.15)
    c.text(60, 138, "How fast does he fall?", "b", 60, WHITE, al)
    px = lambda X: (X - 14) * 1080 / 324
    py = lambda Y: TY + (Y - 3) * 770 / 231
    gx = lambda T: 500 + (T - 2.35) * (1030 - 500) / 1.75
    gone = 1 - sm((x - 0.56) / 0.2)
    for i, (label, a_, b_, side) in enumerate(SIZES):
        c.bracket((px(a_[0]), py(a_[1])), (px(b_[0]), py(b_[1])), label, side, sm((held - 0.6 - 0.18 * i) / 0.2) * gone)
    c.text(60, 1160, "+ rover wheels in the photo, 82 cm", "r", 38, AMBER, sm((held - 1.32) / 0.2) * gone)
    a1 = sm((held - 0.6) / 0.2)
    c.text(60, 1040, "Scale at his distance", "r", 38, GREY, a1)
    c.text(60, 1108, "1 m = %d px" % round(PXM), "b", 62, WHITE, sm((held - 1.6) / 0.2))
    if x >= 0.9:
        a = sm((x - 0.9) / 0.25)
        kk = np.clip(k, 0, 259)
        bx = px(np.interp(kk, np.arange(260), np.convolve(np.pad(PK[:, 0], 3, "edge"), np.ones(7) / 7, "valid")))
        by = py(np.interp(kk, np.arange(260), PK[:, 1]))
        n = [j for j in range(71, min(int(k), 123) + 1)]

        def dr(d):
            d.rectangle([bx, by, bx + BW, by + BH], outline=(*CYAN, 255), width=5)
            if n and tt < 4.12:
                d.line([(bx + BW, by), (gx(tt), by)], fill=(*CYAN, 150), width=2)
            for j in n:
                X, Y = gx(j / 29.97), py(PK[j, 1])
                d.ellipse([X - 5, Y - 5, X + 5, Y + 5], fill=(*CYAN, 255))

        c.draw(dr, a)
        c.text(bx, by + BH + 42, "backpack", "r", 40, CYAN, a)
        f = sm((x - 3.75) / 0.5)
        if f > 0:
            T = np.linspace(2.51, 2.51 + 1.41 * f, 60)
            c.draw(
                lambda d: d.line([(gx(q), py(np.polyval(AY, q))) for q in T], fill=(255, 255, 255, 255), width=5, joint="curve")
            )
            v = V0 * PXM
            y0 = np.polyval(AY, TOFF)
            E_ = np.linspace(0, EAIR * min(1, f * 1.6), 30)
            c.draw(
                lambda d: d.line(
                    [(gx(TOFF + q), py(y0 - v * q + 0.5 * 9.81 * PXM * q * q)) for q in E_],
                    fill=(*ORANGE, 255),
                    width=6,
                    joint="curve",
                )
            )
            c.text(gx(TOFF) + 92, py(y0) + 6, "same take-off", "r", 36, ORANGE, f)
            c.text(gx(TOFF) + 92, py(y0) + 48, "speed on Earth", "r", 36, ORANGE, f)
        c.draw(lambda d: d.line([(gx(3.3), TY + 740), (gx(3.8), TY + 740)], fill=(255, 255, 255, 220), width=3), a)
        c.text(gx(3.3) - 14, TY + 750, "0.5 s", "r", 36, WHITE, a, "rs")
        a2 = sm((x - 3.95) / 0.3)
        c.text(560, 1040, "Vertical acceleration", "r", 38, GREY, a2)
        c.text(560, 1108, "%d px/s²" % round(FALL), "b", 62, WHITE, a2)
        a3 = sm((x - 4.35) / 0.3)
        c.text(60, 1262, "%d ÷ %d = %.1f m/s²" % (round(FALL), round(PXM), G), "b", 100, CYAN, a3)
    return c.out()


def frame(t):
    if t < CUT0:
        return shot(t)
    v = S1 + OFF + (t - CUT1 + 0.35)
    if t < CUT1 - 0.35:
        return measure_shot(t)
    if t < CUT1:
        m = sm((t - CUT1 + 0.35) / 0.35)
        return (measure_shot(t) * (1 - m) + shot(v) * m).astype("u1")
    return shot(v)


def shot(t):
    if t < 4.3 + 0.72:  # --- opening
        im = np.zeros((H, W, 3), "u1")
        k = (APEX - (T1 - min(t, T1))) * 29.97
        top = tv(k)
        g = sm((t - 4.3) / 0.7)
        if g <= 0:
            im[:770] = top
        else:
            im[:770] = (top * (1 - g)).astype("u1")
        if t >= T1:
            r = [a + (b - a) * g for a, b in zip(SPLIT, FULL)]
            y0 = int(round(770 * (1 - g)))
            h = H - y0
            r[3] = r[2] * h / 1080.0
            r[1] = SPLIT[1] * (1 - g)
            im[y0:] = photo(*r, W, h)
            fl = max(0, 1 - (t - T1) / 0.3)
            im[y0:] = np.clip(im[y0:].astype("f4") + fl * 235, 0, 255).astype("u1")
            if g <= 0:
                im[767:773] = (250, 250, 250)
        c = Canvas(im)
        a = 1 - sm((t - 4.2) / 0.25)
        if t < T1:
            q = 1 - sm((t - T1 + 0.2) / 0.2)
            c.text(60, 900, "How strong is gravity", z=84, a=q)
            c.text(60, 998, "in this jump?", z=84, a=q)
            c.text(60, 1086, "Apollo 16, April 1972. Real speed.", "r", 40, GREY, q)
        c.text(40, 740, "Camera 1: TV camera on the rover", "r", 36, AMBER, a)
        if t >= T1 + 0.1:
            c.text(40, 1310, "Camera 2: Charlie Duke's photo, same jump", "r", 36, BLUE, a * sm((t - T1 - 0.1) / 0.25))
        return c.out()
    s = t - OFF
    i = int(round(s * FPS))
    i = min(max(i, 99), 759)
    im = cv2.imread(str(CACHE / "frames" / ("%04d.png" % i)))
    L = LAB[i]
    if t < 5.3:
        g = 1 - sm((t - 5.02) / 0.28)
        im = (im * (1 - g) + photo(*FULL, W, H) * g).astype("u1")
    # --- last part: the 3D scene, then the real footage in the same place
    m = np.clip((s - 22.05) / 1.35, 0, 1)
    wx = None  # wipe from the 3D scene to the real footage, both showing the same instant
    if m > 0:
        kt = (5.15 + (s - 21.5)) * 29.97
        f = tv(kt)
        y0 = int(round(675 - 117 * 1080 / 324))
        wx = int(round(1080 * m))
        fa = np.clip(np.minimum(np.arange(770), np.arange(770)[::-1]) / 18.0, 0, 1)[:, None, None]
        im[y0 : y0 + 770, :wx] = (im[y0 : y0 + 770, :wx] * (1 - fa) + f[:, :wx] * fa).astype("u1")
        if m < 1:
            im[y0 - 20 : y0 + 790, max(0, wx - 3) : wx + 3] = (255, 255, 255)
    c = Canvas(im)
    head(c, t, 5.2, 8.0, "One photo becomes a 3D scene")
    head(c, t, 8.6, 13.7, "Where was the TV camera?")
    a = win(t, 8.8, 13.6)
    p = L["photo"]
    if a > 0:
        c.leader(p, (p[0] + 70, p[1] + 95), BLUE, a)
        c.text(p[0] + 82, p[1] + 118, "Duke's photo camera", "b", 36, BLUE, a)
    q = L["tvcam"]
    a = win(t, 9.7, 13.6)
    if a > 0:
        done = s >= 11.0
        lx, ly = 60, 330
        c.leader(q, (lx + 492, ly + 46), AMBER, a)
        c.text(lx, ly, "TV camera", "b", 40, AMBER, a)
        if done:
            c.text(lx, ly + 52, "estimated, about 2 m short", "r", 40, WHITE, a)
            c.text(lx, ly + 102, "of the real one (circle)", "r", 40, WHITE, a)
    if s > 11.0:
        a = win(t, 12.1, 13.6)
        r = L["gcta"]
        c.draw(lambda d: d.ellipse([r[0] - 26, r[1] - 26, r[0] + 26, r[1] + 26], outline=(255, 255, 255, 255), width=4), a)
    if 12.2 <= t < 13.6:
        c.text(60, 1285, "Found from 10 points seen by both cameras", "r", 38, GREY, win(t, 12.0, 13.6))
    head(c, t, 14.6, 20.0, "The jump at real scale")
    a = win(t, 14.7, 20.0)
    if a > 0:
        R = L["ruler"]
        for j in (0, 2, 4, 6):
            c.text(R[j][0] - 56, R[j][1] + 12, "%d" % (j * 10), "m", 36, WHITE, a, "rs", 4)
        c.text(R[6][0] - 20, R[6][1] - 34, "cm", "m", 36, WHITE, a, "rs", 4)
        L["young"]
        hmx = max(LAB[j]["h"] for j in range(414, i + 1)) if i >= 414 else 0
        L["bar"]
        air = np.clip((L["tv"] - TOFF), 0, AIR)
        ea = np.clip((L["tv"] - TOFF), 0, EAIR)
        c.text(60, 228, "Moon, measured", "b", 36, CYAN, a)
        c.text(60, 292, "%d cm high, %.1f s in the air" % (round(hmx * 100), air), "b", 62, CYAN, a)
        a2 = win(t, 14.9, 20.0)
        e = max(LAB[j]["he"] for j in range(414, i + 1)) if i >= 414 else 0
        c.text(60, 352, "Same take-off speed on Earth, simulated", "b", 36, ORANGE, a2)
        c.text(60, 416, "%d cm high, %.2f s in the air" % (round(e * 100), ea), "b", 62, ORANGE, a2)
        c.text(1020, 1300, "half speed", "r", 38, GREY, a, "rs")
    head(c, t, 20.6, 23.6, "The 3D scene from the TV camera")
    head(c, t, 23.7, END + 2, "The real TV footage")
    a = sm((t - 24.4) / 0.35)
    if a > 0:
        c.draw(lambda d: d.rectangle([0, 1086, W, H], fill=(8, 10, 13, 235)), a)
        for x, v, l, col in (
            (60, "%.1f" % G, "measured, m/s²", CYAN),
            (430, "1.62", "the Moon", WHITE),
            (760, "9.81", "Earth", ORANGE),
        ):
            c.text(x, 1206, v, "b", 104 if x == 60 else 84, col, a)
            c.text(x + 4, 1254, l, "r", 38, GREY, a)
        c.text(64, 1318, "%.1f to %.1f, depending on the object used for scale" % (LO, HI), "r", 44, GREY, a)
    return c.out()


def job(i):
    cv2.imwrite(str(CACHE / "edit" / ("%04d.jpg" % i)), frame(i / FPS), [1, 96])
    return i


def stills(seconds, folder):
    for t in seconds:
        path = folder / ("still-%05.2f.png" % t)
        cv2.imwrite(str(path), frame(t))
        print(path)


def video(path):
    cv2.setNumThreads(1)
    shutil.rmtree(CACHE / "edit", ignore_errors=True)
    (CACHE / "edit").mkdir()
    N = int(round(END * FPS))
    with get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2)) as p:
        list(p.imap_unordered(job, range(N), chunksize=8))
    colour = "scale=in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(CACHE / "edit" / "%04d.jpg"),
            "-vf",
            colour,
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "17",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-movflags",
            "+faststart",
            str(path),
        ],
        check=True,
    )

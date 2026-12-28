"""Software rasterization for the static pose and the floor diagram."""

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from geometry import V, f, floor, mask, outlines, CALL, INSIDE, CAPTION
from paths import DATA, ASSETS, OUT
from functools import lru_cache


@lru_cache(None)
def font(style, size):
    files = {
        "main": "Anton-Regular.ttf",
        "bold": "Lato-Bold.ttf",
        "text": "Lato-Regular.ttf",
        "mono": "IBMPlexMono-Regular.ttf",
    }
    return ImageFont.truetype(str(ASSETS / files[style]), size)


@lru_cache(None)
def texture():
    # Nearby lettering is illustrative. Only paint.json contributes to the call.
    return cv2.imread(str(DATA / "context.png"), cv2.IMREAD_GRAYSCALE)


BG = "#0a0e15"
FG = "#fafafa"
Y = "#ffca3a"
G = "#45ffa2"
C = "#69e6f9"
M = "#a3b0bf"
GR = "#334051"
PUR = "#6130aa"


def rgb(c):
    return tuple(bytes.fromhex(c[1:]))


def text(im, x, y, s, n, col=FG, style="mono", anchor="lm"):
    ImageDraw.Draw(im).text((x, y), s, font=font(style, n), fill=col, anchor=anchor)


def bar(im, x, y, w, h, c):
    ImageDraw.Draw(im).rectangle((x, y, x + w - 1, y + h - 1), fill=c)


def rule(im, x, y, u, v, col=GR, w=2):
    ImageDraw.Draw(im).line((x, y, u, v), fill=col, width=w)


def tag(im, x, y, t, col=FG, sz=18):
    w = int(font("mono", sz).getlength(t) + 30)
    bar(im, x, y, w, sz + 20, BG)
    text(im, x + 15, y + (sz + 20) // 2, t, sz, col)


def checkmark(im, x, y, r):
    dr = ImageDraw.Draw(im)
    dr.ellipse((x - r, y - r, x + r, y + r), fill=G)
    dr.line(
        [
            (x - 0.50 * r, y - 0.02 * r),
            (x - 0.13 * r, y + 0.36 * r),
            (x + 0.51 * r, y - 0.36 * r),
        ],
        fill=BG,
        width=max(3, round(r * 0.22)),
        joint="curve",
    )


def ease(v):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(v, 0, 1))


# Floor coordinates (X right, Y towards the camera). Both feet and paint share the same frame.
ctr = np.array([0.057, -0.18])


def projection(w, h, scale, center=ctr, tilt=0, yaw=0):
    c, s = np.cos(yaw), np.sin(yaw)
    ct, st = np.cos(tilt), np.sin(tilt)
    right = np.array([c, -s, 0])
    along = np.array([s, c, 0])
    up = np.array([0, 0, 1])
    mat = np.stack([right, along * ct - up * st, -along * st - up * ct])

    def screen(pts):
        p = np.atleast_2d(pts)
        if p.shape[1] == 2:
            p = np.column_stack((p, np.zeros(len(p))))
        return ((p - [*center, 0]) @ mat.T)[:, :2] * scale + [w / 2, h / 2]

    return screen, mat


def field():
    # Colorize just the registered S, preserving its measured outline.
    a = np.zeros((510, 408), np.uint8)
    for x, y in mask.astype(int):
        a[y, x] = 255
    return a


S = field()


def Hscreen(screen):
    corners = np.float32([[140, 380], [260, 380], [260, 430], [140, 430]])
    return cv2.getPerspectiveTransform(
        corners, np.float32(screen(floor(corners + 0.5)))
    )


@lru_cache(None)
def floorboards():
    rng = np.random.default_rng(15)
    z = np.zeros((1750, 1750), np.float32)
    for j in range(0, 1750, 62):
        pl = rng.normal(size=(62, 1750)).astype("f")
        pl = (
            cv2.GaussianBlur(pl, (71, 3), 12, 0.4) * 19
            + cv2.GaussianBlur(pl, (151, 9), 26, 1.0) * 22
            + rng.uniform(-6, 6)
        )
        pl[:2] -= 31
        pl[2] += 13
        for k in range(rng.integers(0, 550), 1750, 550):
            pl[:, k : k + 2] -= 24
            pl[:, k + 2 : k + 550] += rng.uniform(-5, 5)
        z[j : j + 62] = pl[: 1750 - j]
    return np.uint8(np.clip(z[:, :, None] + np.array([203, 157, 106]), 0, 255))


def coords(p):
    return np.int32(np.rint(p))


def floorview(
    w, h, sc, center=ctr, tilt=0.0, yaw=0.0, show=1, hit=1, grid=0.21, detail=False
):
    screen, mat = projection(w, h, sc, center, tilt, yaw)
    uv = np.float32([[0, 0], [1750, 0], [1750, 1750], [0, 1750]])
    warp = cv2.getPerspectiveTransform(uv, np.float32(screen((uv - 875) / 750 + ctr)))
    tex = cv2.warpPerspective(
        floorboards(), warp, (w, h), borderMode=cv2.BORDER_REFLECT
    )
    hom = Hscreen(screen)
    area = cv2.warpPerspective(texture(), hom, (w, h), flags=cv2.INTER_CUBIC)
    tex[area > 116] = np.uint8(tex[area > 116] * 0.2 + [64, 25, 105])
    raw = cv2.warpPerspective(S, hom, (w, h), flags=cv2.INTER_LINEAR)
    inside = (raw >= 120).astype("uint8") * 255
    contours = [
        q
        for q in cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if cv2.contourArea(q) > max(16, sc * sc * 0.00027)
    ]
    inside[:] = 0
    cv2.drawContours(inside, contours, -1, 255, cv2.FILLED)
    tex[inside > 0] = np.uint8(tex[inside > 0] * 0.12 + np.array([55, 13, 113]))
    cv2.drawContours(tex, contours, -1, rgb("#432074"), 2, cv2.LINE_AA)
    if grid:
        layer = tex.copy()
        for i in range(-12, 13):
            for k in [0, 1]:
                p = np.array([[0.1 * i, -1.5], [0.1 * i, 1.5]])[:, :: 1 - 2 * k]
                cv2.line(layer, *coords(screen(p)), (30, 32, 57), 1, cv2.LINE_AA)
        cv2.addWeighted(tex, 1 - grid, layer, grid, 0, dst=tex)
    if detail:
        return tex, screen, mat, inside
    footprint_mask = np.zeros((h, w), np.uint8)
    work = tex.copy()
    for j, p in enumerate(outlines):
        pts = coords(screen(p))
        if j:
            cv2.fillPoly(footprint_mask, [pts], 255)
        mx = np.zeros_like(footprint_mask)
        cv2.fillPoly(mx, [pts], 255)
        col = rgb("#12263b")
        work[mx > 0] = np.uint8(work[mx > 0] * 0.32 + np.array(col) * 0.68)
        cv2.polylines(work, [pts], True, rgb(BG), 8, cv2.LINE_AA)
        cv2.polylines(work, [pts], True, rgb(C), 4, cv2.LINE_AA)
    cross = (footprint_mask > 0) & (inside > 0)
    if hit and INSIDE:
        work[cross] = cv2.addWeighted(
            work, 1 - hit, np.full_like(work, rgb(G)), hit, 0
        )[cross]
        boundaries = cv2.findContours(
            np.uint8(cross), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        if hit > 0.55:
            cv2.drawContours(work, boundaries, -1, (14, 95, 69), 2, cv2.LINE_AA)
    tex = cv2.addWeighted(work, show, tex, 1 - show, 0)
    return (
        Image.fromarray(tex),
        screen,
        np.count_nonzero(cross),
        np.count_nonzero(footprint_mask),
    )


def scene(w, h):
    # A single, static oblique view of the full fitted mesh and the same ground plane.
    n = 2
    w *= n
    h *= n
    theta = 0.97
    rot = 0.58
    _, mat = projection(w, h, 1, ctr, theta, rot)
    # Actual viewport dimensions are determined from projected mesh extents.
    sv = V @ mat.T
    sc = min((w * 0.81) / np.ptp(sv[:, 0]), (h * 0.81) / np.ptp(sv[:, 1]))
    mid = (sv.min(0)[:2] + sv.max(0)[:2]) / 2
    center = np.linalg.solve(mat[:2, :2], mid)
    tex, screen, mat, inside = floorview(
        w, h, sc, center=center, tilt=theta, yaw=rot, detail=True
    )
    yy = np.arange(h)[:, None, None] / h
    opacity = 0.94 * ease((yy - 0.51) / 0.37)
    tex = np.uint8(tex * opacity + np.array([17, 25, 37]) * (1 - opacity))
    shadow = np.zeros((h, w), np.uint8)
    for foot in outlines:
        cv2.fillPoly(shadow, [coords(screen(foot))], 200)
    shadow = cv2.GaussianBlur(shadow, (75, 75), 15)
    tex = np.uint8(tex * (1 - shadow[:, :, None] / 380))
    right = np.zeros((h, w), np.uint8)
    cv2.fillPoly(right, [coords(screen(outlines[1]))], 255)
    if INSIDE:
        tex[(right > 0) & (inside > 0)] = rgb(G)
    pts = coords(screen(V))
    norm = trimesh.Trimesh(sv, f, process=False).face_normals
    lit = np.maximum(0, norm @ [-0.42, -0.76, -0.49])
    rim = (1 - abs(norm[:, 2])) ** 3
    glow = np.maximum(0, norm @ [0.86, -0.21, -0.38])
    colors = np.uint8(
        np.clip(
            [9, 46, 68]
            + lit[:, None] * [99, 163, 171]
            + glow[:, None] * [31, 109, 108]
            + rim[:, None] * [74, 101, 110],
            0,
            255,
        )
    )
    for i in np.argsort(sv[f, 2].mean(1))[::-1]:
        cv2.fillConvexPoly(tex, pts[f[i]], colors[i].tolist(), cv2.LINE_AA)
    pt = screen([0.212, -0.092])[0] / n
    im = Image.fromarray(tex).resize((w // n, h // n), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(im)
    x, y = pt
    dr.ellipse((x - 49, y - 24, x + 49, y + 24), outline=rgb(BG), width=7)
    dr.ellipse(
        (x - 48, y - 23, x + 48, y + 23), outline=rgb(G if INSIDE else Y), width=4
    )
    return im


def card():
    im = Image.new("RGB", (1600, 1080), BG)
    text(im, 55, 56, "COURT VISION", 35, Y, "main")
    text(im, 323, 57, "/   SHOT REVIEW", 20, M)
    text(im, 1545, 57, "AUSTIN REAVES    /    LAL  15", 21, FG, anchor="rm")
    rule(im, 54, 100, 1546, 100)
    text(im, 55, 167, "FROM THE LOGO?", 78, FG, "main")
    text(im, 1545, 161, "00:05   /   ESTIMATED GROUND PLANE", 22, M, anchor="rm")
    a = scene(610, 650)
    tag(a, 20, 20, "01   SAM 3D BODY")
    im.paste(a, (54, 237))
    b, screen, count, total = floorview(859, 650, 1075, center=np.array([0.04, -0.145]))
    tag(b, 20, 20, "02   OVERHEAD")
    for idx, lab in enumerate(["LEFT", "RIGHT"]):
        pos = screen(outlines[idx]).mean(0)
        x, y = pos.astype(int)
        if idx == 0:
            rule(b, x, y, x - 130, y, BG, 3)
            tag(b, x - 202, y - 19, lab, C)
        else:
            rule(b, x, y, x + 95, y - 150, BG, 4)
            tag(b, x + 88, y - 172, lab, C)
    im.paste(b, (687, 237))
    if INSIDE and not count:
        raise ValueError("The selected view missed the computed overlap.")
    bar(im, 54, 916, 1492, 3, GR)
    if INSIDE:
        checkmark(im, 96, 988, 40)
    text(im, 159 if INSIDE else 55, 990, CALL, 72, G if INSIDE else Y, "main")
    text(im, 438, 972, CAPTION, 36, FG, "bold")
    text(
        im,
        438,
        1023,
        "Green marks estimated overlap. Physical contact remains unconfirmed.",
        23,
        M,
        "text",
    )
    im.save(OUT / "var-still.png")

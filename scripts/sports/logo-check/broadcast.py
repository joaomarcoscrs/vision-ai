"""Full-screen floor analysis. Render it with uv run --frozen python run.py --replay."""

from functools import lru_cache
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from geometry import (
    V,
    CALL,
    INSIDE,
    angle,
    cam,
    contains,
    floor,
    foc,
    mask,
    outlines,
    reproject,
)
from graphics import (
    C,
    FG,
    G,
    Y,
    S,
    coords,
    floorboards,
    rgb,
    texture,
    font,
    checkmark,
    projection,
)

W, H, FPS = 1080, 1350, 30
FRAMES = 225
INK = "#080f1c"
AQUA = "#70f1ff"
GREY = "#c5cfda"
MID = np.array([0.038, -0.17, 0.0])
HITS = floor(mask + 0.5)[:, :2]
HITS = HITS[contains(HITS, np.float32(outlines[1]))]
FOCUS = np.r_[HITS.mean(0) if len(HITS) else outlines[1].mean(0), 0.0]
UV0 = reproject(MID[None])[0]
DIST = (MID - cam) @ np.array([0, -np.cos(angle), -np.sin(angle)])
BASE = foc * W / 408 / DIST


def ramp(a, b, t):
    q = min(1.0, max(0.0, (t - a) / (b - a)))
    return q * q * q * (10 + q * (-15 + 6 * q))


def mix(a, b, t):
    return a + (b - a) * t


POSE_YAW = 0.08
POSE_TILT = 1.12


@lru_cache(maxsize=1)
def pose_camera():
    """Shared orthographic framing for the still and the start of the floor move."""
    _, mat = projection(W, H, 1, tilt=POSE_TILT, yaw=POSE_YAW)
    verts = V @ mat.T
    scale = 822 / np.ptp(verts[:, 1])
    offset = np.array(
        [
            W / 2 - (verts[:, 0].min() + verts[:, 0].max()) * scale / 2,
            977 - verts[:, 1].max() * scale,
            0,
        ]
    )
    return mat, scale, offset


@lru_cache(maxsize=1)
def backdrop():
    y, x = np.mgrid[:H, :W].astype(np.float32)
    light = np.exp(-(((x - 520) / 500) ** 2) - ((y - 450) / 410) ** 2)
    wall = np.float32([7, 14, 26]) + light[:, :, None] * np.float32([11, 34, 50])
    strength = np.exp(-(((y - 905) / 205) ** 2) - ((x - W / 2) / 730) ** 2)
    strength *= np.clip((1100 - y) / 125, 0, 1)
    return wall, strength[:, :, None]


def view(t, source=False, *, from_pose=False):
    """Perspective camera around the fitted floor, starting at broadcast calibration."""
    move = ramp(0.35, 4.25, t)
    up = ramp(0.12, 2.10, t)
    detail = ramp(4.05, 5.67, t)
    anchor = mix(MID, FOCUS + [-0.050, -0.007, 0.0], detail)
    tilt = mix(angle if source else 0.51, np.pi / 2, move)
    yaw = -0.53 * math.sin(move * math.pi)
    if from_pose:
        up = ramp(0, 1.78, t)
        tilt = mix(np.pi / 2 - POSE_TILT, np.pi / 2, move)
        yaw += POSE_YAW * (1 - up)
    co, si = np.cos(yaw), np.sin(yaw)
    right = np.array([co, -si, 0])
    towards = np.array([si, co, 0])
    top = np.array([0, 0, 1])
    vertical = towards * np.sin(tilt) - top * np.cos(tilt)
    forward = -towards * np.cos(tilt) - top * np.sin(tilt)
    ax = np.stack([right, vertical, forward])
    # Ease from a perspective view into an orthographic measurement.
    k = (1 - move) / DIST
    base = BASE if source else 1390
    start = UV0 * (W / 408) if source else np.array([W * 0.5, 690.0])
    if from_pose:
        mat, base, offset = pose_camera()
        start = ((MID @ mat.T) * base + offset)[:2]
        k = 0
    scale = base * (1460 / base) ** up * (1760 / 1460) ** move * (2660 / 1760) ** detail
    center = mix(start, np.array([W * 0.5, 641.0]), up)
    center[1] -= 21 * detail

    def screen(pts):
        p = np.atleast_2d(pts)
        if p.shape[1] == 2:
            p = np.column_stack((p, np.zeros(len(p))))
        q = (p - anchor) @ ax.T
        offset = (UV0 - [204.0, 255.0]) * W / 408 if source else np.zeros(2)
        return center + (scale * q[:, :2] - offset * q[:, 2:] * k) / (1 + q[:, 2:] * k)

    return screen, tilt


@lru_cache(maxsize=1)
def court():
    """Bake the hardwood, registered ink and analysis grid in floor coordinates once."""
    size = 2800
    unit = 1350

    def uv(p):
        return (p[:, :2] - MID[:2]) * unit + size / 2

    boards = cv2.resize(floorboards(), (size, size), interpolation=cv2.INTER_CUBIC)
    boards = cv2.convertScaleAbs(boards, alpha=1.12, beta=-7)
    uv_img = np.float32([[140, 380], [260, 380], [260, 430], [140, 430]])
    hom = cv2.getPerspectiveTransform(uv_img, np.float32(uv(floor(uv_img + 0.5))))
    # The contextual lettering never enters the geometric overlap test.
    nearby = texture().copy()
    nearby[427:] = 0
    context = cv2.warpPerspective(nearby, hom, (size, size), flags=cv2.INTER_CUBIC)
    ink = cv2.warpPerspective(S, hom, (size, size), flags=cv2.INTER_CUBIC)
    # Suppress disconnected noise pixels beyond the local letter.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (ink >= 120).astype(np.uint8)
    )
    ink = np.uint8((stats[labels, cv2.CC_STAT_AREA] > 1150) & (labels != 0)) * 255
    field = cv2.GaussianBlur(np.maximum(ink, context), (13, 13), 2.3)
    paint = np.uint8(np.clip((field.astype(np.float32) - 108) / 38, 0, 1) * 235)
    # Precompute the cutout so that the outline and the green area stay registered at any zoom.
    foot = np.zeros_like(ink)
    cv2.fillPoly(foot, [coords(uv(outlines[1]))], 255, cv2.LINE_AA)
    green = cv2.bitwise_and(foot, ink)
    grid = np.zeros_like(ink)
    for i in range(-10, 11):
        x = int(size / 2 + unit * i / 10)
        cv2.line(grid, (x, 0), (x, size), 100, 1, cv2.LINE_AA)
        cv2.line(grid, (0, x), (size, x), 100, 1, cv2.LINE_AA)
        for j in range(-10, 11):
            y = int(size / 2 + unit * j / 10)
            cv2.line(grid, (x - 6, y), (x + 6, y), 255, 2, cv2.LINE_AA)
            cv2.line(grid, (x, y - 6), (x, y + 6), 255, 2, cv2.LINE_AA)
    corners = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    ground = (corners - size / 2) / unit + MID[:2]
    return boards, paint, green, grid, corners, ground


@lru_cache(maxsize=1)
def lighting():
    y, x = np.mgrid[:H, :W].astype(np.float32)
    radius = ((x / W - 0.5) * 1.53) ** 2 + ((y / H - 0.45) * 1.27) ** 2
    mult = np.clip(1.10 - radius * 0.48, 0.5, 1.06)
    shade = 1 - (1 - 0.87 * np.clip(1 - y / 290, 0, 1) ** 1.7) * (
        1 - 0.985 * np.clip((y - 868) / 395, 0, 1) ** 1.5
    )
    return mult[:, :, None], shade[:, :, None]


def tint(frame, alpha, color):
    if isinstance(color, str):
        color = rgb(color)
    return np.uint8(frame * (1 - alpha) + np.float32(color) * alpha)


def line(frame, a, b, c, w):
    cv2.line(frame, tuple(np.int32(a)), tuple(np.int32(b)), rgb(c), w, cv2.LINE_AA)


def draw_outline(frame, poly, amount, color, width):
    poly = np.vstack((poly, poly[0]))
    lens = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    lengths = np.r_[0, np.cumsum(lens)]
    end = lengths[-1] * min(1.0, max(0.0, amount))
    i = min(len(lens) - 1, np.searchsorted(lengths, end, side="right") - 1)
    tip = mix(poly[i], poly[i + 1], (end - lengths[i]) / max(1e-4, lens[i]))
    path = coords(np.vstack((poly[: i + 1], tip)))
    cv2.polylines(frame, [path], False, rgb(color), width, cv2.LINE_AA)


def paint_feet(scene, project, t, green, source):
    # A raised analytic outline drops to the floor along vertical guides.
    reveal = 1 if source else ramp(0.58, 1.40, t)
    lift = ramp(0.53, 1.47, t) if source else 1
    drop = ramp(1.46, 2.85, t)
    fill = ramp(1.16, 2.10, t)
    hit = ramp(5.30, 5.86, t) if INSIDE else 0
    if reveal <= 0:
        return scene
    mask2 = np.zeros((H, W), np.uint8)
    for poly in outlines:
        cv2.fillPoly(mask2, [coords(project(poly))], 255, cv2.LINE_AA)
    shaded = tint(
        scene, mask2[:, :, None].astype(np.float32) * (0.57 * fill / 255), INK
    )
    if hit:
        shaded = tint(
            shaded, green[:, :, None].astype(np.float32) * (0.94 * hit / 255), G
        )
    for poly in outlines:
        ground = project(poly)
        raised = project(
            np.column_stack([poly, np.full(len(poly), 0.112 * lift * (1 - drop))])
        )
        if drop < 1:
            draw_outline(shaded, ground, reveal, INK, 3)
            for a, b in zip(ground[::5], raised[::5]):
                if reveal > 0.66 and lift * (1 - drop) > 0.02:
                    line(shaded, a, b, INK, 3)
                    line(shaded, a, b, C, 1)
        draw_outline(shaded, raised, reveal, INK, 11)
        draw_outline(shaded, raised, reveal, AQUA, 5)
    return shaded


def label(im, s, x, y, size, style="mono", color=FG, anchor="lm"):
    ImageDraw.Draw(im).text(
        (x, y), s, anchor=anchor, font=font(style, size), fill=color
    )


def badge(im, x, y, s, accent=AQUA):
    w = int(font("mono", 23).getlength(s)) + 31
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((x, y, x + w, y + 46), radius=5, fill=INK)
    label(im, s, x + 15, y + 22, 23, color=accent)


def masthead(im):
    draw = ImageDraw.Draw(im)
    for i in range(3):
        x = 53 + i * 16
        draw.polygon([(x, 64), (x + 11, 64), (x + 2, 99), (x - 9, 99)], fill=Y)
    label(im, "COURT VISION", 115, 81, 37, "main")
    label(im, "LOGO CHECK    /    15", W - 52, 82, 24, anchor="rm")


def overlay(im, t, tilt, project):
    masthead(im)
    if 2.4 < t < 4.7:
        alpha = ramp(2.4, 2.85, t) * (1 - ramp(4.04, 4.7, t))
        hud = im.copy()
        for j, txt in enumerate(["L", "R"]):
            x, y = project(outlines[j]).mean(0)
            badge(hud, x - 23, y - 23, txt)
        im = Image.blend(im, hud, alpha)
    p = ramp(5.13, 5.63, t)
    if p:
        hud = im.copy()
        x, y = project(FOCUS)[0]
        anchor = np.array([x, y])
        corner = np.array([841.0, 233.0])
        np_im = np.array(hud)
        line(np_im, anchor, mix(anchor, corner, p), INK, 8)
        line(np_im, anchor, mix(anchor, corner, p), FG, 3)
        hud = Image.fromarray(np_im)
        d = ImageDraw.Draw(hud)
        d.ellipse((x - 12, y - 12, x + 12, y + 12), outline=INK, width=5, fill=FG)
        badge(hud, 814, 189, "RIGHT FOOT", FG)
        im = Image.blend(im, hud, p)
    d = ImageDraw.Draw(im)
    chip = "OVERHEAD" if tilt >= math.radians(89.6) else "FLOOR VIEW"
    label(im, chip, 52, 1049, 23, color=FG)
    label(im, f"{math.degrees(tilt):04.1f}°", W - 52, 1049, 24, color=FG, anchor="rm")
    d.rectangle([52, 1080, W - 52, 1082], fill="#65717b")
    d.rectangle(
        [52, 1079, 52 + (W - 104) * min(1, t / 5.6), 1083],
        fill=G if t >= 5.6 and INSIDE else Y,
    )
    stories = [
        (0.0, 2.35, "FROM THE LOGO?", "Estimate the floor from a single camera."),
        (
            2.35,
            5.45,
            "FOOT PROJECTION",
            "Compare the projected feet with the purple S.",
        ),
        (
            5.45,
            8.0,
            CALL,
            "Estimated overlap  /  Right foot"
            if INSIDE
            else "No estimated overlap  /  Right foot",
        ),
    ]
    for start, end, title, sub in stories:
        opacity = (ramp(start, start + 0.32, t) if start else 1) * (
            1 - ramp(end - 0.21, end, t)
        )
        if opacity <= 0:
            continue
        hud = im.copy()
        y = 1166 + int(18 * (1 - opacity))
        final = start == 5.45
        color = (G if INSIDE else Y) if final else FG
        if final and INSIDE:
            checkmark(hud, 99, y, 45)
        label(
            hud,
            title,
            175 if final and INSIDE else 50,
            y,
            103 if final else 93,
            "main",
            color,
        )
        label(hud, sub, 54, 1279, 33, "bold", GREY)
        im = Image.blend(im, hud, opacity)
    return im


def render(t, source=False, *, from_pose=False):
    project, tilt = view(t, source, from_pose=from_pose)
    boards, paint, hit, grid, corners, ground = court()
    transform = cv2.getPerspectiveTransform(corners, np.float32(project(ground)))
    tex = cv2.warpPerspective(boards, transform, (W, H), borderMode=cv2.BORDER_REFLECT)
    # Only wood can tile beyond the measured patch. Ink must never repeat.
    lettering = cv2.warpPerspective(paint, transform, (W, H))
    tex = tint(tex, lettering[:, :, None].astype(np.float32) / 255, (60, 23, 112))
    light, shade = lighting()
    scene = np.uint8(np.clip(tex * light, 0, 255))
    opacity = ramp(0.08, 0.92, t) * (1 - 0.72 * ramp(4.3, 5.3, t))
    if from_pose:
        opacity = 0.876 * (1 - 0.72 * ramp(4.3, 5.3, t))
    if opacity:
        lines = cv2.warpPerspective(grid, transform, (W, H))
        scene = tint(
            scene, lines[:, :, None].astype(np.float32) * (0.56 * opacity / 255), FG
        )
    green = cv2.warpPerspective(hit, transform, (W, H)) if t > 5.29 else None
    if from_pose:
        # Open the pool of light as the floor moves up. Keep the contours visible.
        scene = tint(scene, shade, INK)
        if t < 1.62:
            wall, strength = backdrop()
            initial = (
                wall * (1 - strength)
                + tint(tex, lines[:, :, None].astype(np.float32) / 520, (240, 255, 255))
                * strength
            )
            scene = tint(scene, 1 - ramp(0, 1.62, t), initial)
        return overlay(
            Image.fromarray(paint_feet(scene, project, t, green, True)),
            t,
            tilt,
            project,
        )
    scene = paint_feet(scene, project, t, green, source)
    if source:
        # The initial principal point puts the contact patch low in the shot.
        # Delay the lower third until the virtual camera has lifted it clear.
        shade = shade.copy()
        shade[750:] *= ramp(0.72, 1.32, t)
        # Fade the unobserved part of the court into a dark backdrop.
        fog = np.clip((900 - np.arange(H)) / 490, 0, 1)[:, None, None] * (
            1 - ramp(0.75, 2.30, t)
        )
        shade = 1 - (1 - shade) * (1 - fog)
    im = Image.fromarray(tint(scene, shade, INK))
    result = overlay(im.copy(), t, tilt, project)
    if source and t < 1.32:
        result.paste(
            Image.blend(
                im.crop((0, 1000, W, H)),
                result.crop((0, 1000, W, H)),
                ramp(0.72, 1.32, t),
            ),
            (0, 1000),
        )
    return result

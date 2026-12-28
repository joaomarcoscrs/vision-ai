"""Generate a silent diagram using bundled fonts and a CPU encoder."""

import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw
from graphics import (
    BG,
    FG,
    Y,
    M,
    C,
    G,
    GR,
    text,
    bar,
    rule,
    tag,
    ease,
    ctr,
    checkmark,
    floorview,
    coords,
)
from geometry import CALL, INSIDE, CAPTION, outlines, keys, world, L, R
from paths import OUT

W, H = 1080, 1350
w, h = 960, 714
ox, oy = 60, 305


def render(t):
    im = Image.new("RGB", (W, H), BG)
    text(im, 60, 68, "COURT VISION", 43, Y, "main")
    text(im, 1020, 68, "LAL 15    /    SHOT REVIEW", 25, M, anchor="rm")
    rule(im, 60, 122, 1020, 122)
    step = 0 if t < 2.25 else 1 if t < 4.92 else 2 if t < 7.35 else 3
    p = ease((t - 1.55) / 3.48)
    zoom = ease((t - 5.22) / 1.86)
    ok = ease((t - 7.23) / 0.37)
    hit = ease((t - 6.92) / 0.53)
    center = ctr + np.array([0.01, 0.042]) * p + np.array([0.102, 0.057]) * zoom
    tilt = 1.15 * (1 - p)
    yaw = -0.38 * np.sin(p * np.pi)
    sc = 1375 - 197 * p + 705 * zoom
    show = ease((t - 0.28) / 0.75)
    panel, pix, n, area = floorview(
        w, h, sc, center, tilt, yaw, ease((t - 3.28) / 0.78), hit, grid=0.31
    )
    # Start with a fixed diagram of the eight landmarks, then reveal the outlines.
    opacity = show * (1 - ease((t - 1.52) / 0.7))
    if opacity > 0:
        overlay = panel.copy()
        draw = ImageDraw.Draw(overlay)
        for idx in (L, R):
            k = pix(world(keys[idx]))
            for pos in k[1:]:
                draw.line([tuple(k[0]), tuple(pos)], fill=BG, width=10)
                draw.line([tuple(k[0]), tuple(pos)], fill=C, width=5)
            for x, y in k:
                draw.ellipse(
                    [x - 10, y - 10, x + 10, y + 10], fill=C, outline=BG, width=3
                )
        panel = Image.blend(panel, overlay, opacity)
    if t > 3.84 and t < 5.56:
        op = ease((t - 3.84) / 0.55) * (1 - ease((t - 5.12) / 0.44))
        tmp = panel.copy()
        for ix, name in enumerate(["L", "R"]):
            xp, yp = coords(pix(outlines[ix]).mean(0))
            tag(tmp, xp - 23, yp - 23, name, C, 25)
        panel = Image.blend(panel, tmp, op)
    if t > 7.2 and INSIDE:
        if n == 0:
            raise ValueError("No overlap in the review crop")
        ov = panel.copy()
        xp, yp = coords(pix([[0.213, -0.104]])[0])
        dest = (w - 183, 88)
        rule(ov, xp, yp, *dest, BG, 6)
        rule(ov, xp, yp, *dest, G, 3)
        ImageDraw.Draw(ov).ellipse(
            (xp - 12, yp - 12, xp + 12, yp + 12), fill=G, outline=BG, width=5
        )
        tag(ov, w - 226, 52, "RIGHT FOOT", G, 25)
        panel = Image.blend(panel, ov, ok)
    tag(
        panel,
        31,
        31,
        ["FOOT LANDMARKS", "FLOOR ESTIMATE", "OVERHEAD", "OVERHEAD"][step],
        FG,
        23,
    )
    im.paste(panel, (ox, oy))
    if step == 3:
        if INSIDE:
            checkmark(im, 117, 215, 50)
        text(im, 199 if INSIDE else 60, 215, CALL, 107, G if INSIDE else Y, "main")
        text(
            im,
            1020,
            218,
            "ESTIMATED OVERLAP" if INSIDE else "NO OVERLAP",
            25,
            G if INSIDE else Y,
            anchor="rm",
        )
    else:
        text(
            im,
            57,
            213,
            ["FROM THE LOGO?", "PROJECT THE FEET", "LOOK FROM ABOVE"][step],
            93,
            FG,
            "main",
        )
    for idx, (col, lab) in enumerate(
        [(C, "FOOT PROJECTION"), ("#a980f7", "LOGO"), (G, "OVERLAP")]
    ):
        pos = [60, 484, 780][idx]
        bar(im, pos, 1059, 23, 23, col)
        text(im, pos + 36, 1071, lab, 24)
    bar(im, 60, 1121, 960, 4, GR)
    bar(
        im,
        60,
        1121,
        max(1, round(960 * t / 10.97)),
        4,
        G if step == 3 and INSIDE else Y,
    )
    text(
        im,
        60,
        1174,
        [
            "Where was the right foot at takeoff?",
            "Fit a floor under the 3D pose.",
            "Does the right foot cross the S?",
            CAPTION,
        ][step],
        38,
        FG,
        "bold",
    )
    text(
        im,
        60,
        1231,
        [
            "SAM 3D Body estimates eight foot landmarks.",
            "Assume both feet share one ground plane.",
            "The purple paint comes from an earlier frame.",
            "A single view cannot confirm sole contact.",
        ][step],
        32,
        M,
        "text",
    )
    rule(im, 60, 1280, 1020, 1280)
    text(im, 60, 1314, "@joaomcrs", 23, M)
    text(im, 1020, 1314, "SOURCE  /  @NBA", 23, M, anchor="rm")
    return im


def encode():
    frames = imageio_ffmpeg.write_frames(
        str(OUT / "var-floor.mp4"),
        (W, H),
        fps=30,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        codec="libx264",
        quality=None,
        macro_block_size=1,
        output_params=["-crf", "15", "-threads", "4", "-movflags", "+faststart"],
    )
    frames.send(None)
    try:
        for j in range(330):
            frames.send(render(j / 30).tobytes())
    finally:
        frames.close()

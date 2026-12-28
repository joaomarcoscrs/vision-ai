"""Insert a floor review into a local, time-aligned 4:5 video without changing the original."""

from pathlib import Path
import tempfile

import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from broadcast import FPS, FRAMES, H, INK, W, badge, label, ramp, render, view
from geometry import outlines
from graphics import C, FG, Y, coords, rgb
from paths import OUT
from pose import pose

HOLD = 33
WIPE = 20
POSE = 42
MATCH = 14
# Keep the original 11.6-second insert and spend the remaining frames on the court move.
ADDED = round(11.6 * FPS)
FLOOR_FRAMES = ADDED - HOLD - 2 * WIPE - POSE


def encode(target, frames):
    """Finish writing and checking the temporary movie before replacing any prior render."""
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        temp = Path(tmp) / "replay.mp4"
        writer = ffmpeg.write_frames(
            str(temp),
            (W, H),
            fps=FPS,
            macro_block_size=1,
            codec="libx264",
            quality=None,
            output_params=["-crf", "16", "-threads", "4", "-movflags", "+faststart"],
        )
        writer.send(None)
        count = 0
        try:
            for frame in frames:
                writer.send(frame)
                count += 1
        finally:
            writer.close()
        if ffmpeg.count_frames_and_secs(str(temp))[0] != count:
            raise RuntimeError("Encoder did not produce all frames")
        temp.replace(target)
    print(f"Saved {target} ({count} frames, {count / FPS:.2f}s)")


def bracket(draw, box, color):
    x, y, u, v = box
    size = min(56, (u - x) * 0.27)
    for a, b, dx, dy in [(x, y, 1, 1), (u, y, -1, 1), (x, v, 1, -1), (u, v, -1, -1)]:
        pts = [(a + dx * size, b), (a, b), (a, b + dy * size)]
        draw.line(pts, fill=INK, width=10)
        draw.line(pts, fill=color, width=5)


def annotations(frozen, report):
    """Draw saved RF-DETR boxes only on the registered frame."""
    im = frozen.copy()
    d = ImageDraw.Draw(im)
    scale = W / 408
    person = np.float32(report["player_box"]) * scale
    bracket(d, person, C)
    x, y = person[:2]
    badge(im, x, y - 52, "PLAYER  /  15", C)
    if report["ball_box"]:
        ball = np.float32(report["ball_box"]) * scale
        bracket(d, ball, Y)
        badge(im, ball[2] + 16, ball[1] + 17, "BALL", Y)
    d.rounded_rectangle((47, H - 154, 445, H - 60), radius=6, fill=INK)
    label(im, "FOOT PLANT", 68, H - 108, 41, "main", FG)
    label(im, "RF-DETR", 414, H - 108, 24, color=C, anchor="rm")
    return im


def contact(im):
    image = im.copy()
    draw = ImageDraw.Draw(image)
    project, _ = view(0, source=True)
    for polygon in outlines:
        pts = [tuple(p) for p in coords(project(polygon))]
        draw.line(pts + [pts[0]], fill=INK, width=10, joint="curve")
        draw.line(pts + [pts[0]], fill=C, width=5, joint="curve")
    return image


def wipe(before, after, returning=False):
    """A shutter in the same slant as the Court Vision mark. Both plates stay fixed."""
    # Precompute the entire stripe with feathered edges, then translate the matte.
    y, x = np.ogrid[:H, :W]
    axis = x + np.rint(y * 9 / 35).astype(int)
    extent = axis.max()
    if returning:
        axis = extent - axis
    distance = np.arange(-extent - 240, extent + 241, dtype=np.float32)

    def edge(at, width):
        a = np.clip(0.5 + (distance - at) / width, 0, 1)
        return a * a * (3 - 2 * a)

    def stripe(a, b, soft):
        return edge(a, soft) - edge(b, soft)

    navy = stripe(-78, 87, 72)
    gold = stripe(41, 90, 36) * navy
    accent = stripe(-120, -107, 24) + stripe(-103, -95, 19)
    accent *= 1 - navy
    opacity = navy + accent
    colors = (
        (navy - gold)[:, None] * rgb(INK)
        + gold[:, None] * rgb(Y)
        + accent[:, None] * rgb(C)
    )
    colors = np.float32(colors)
    left, right = np.asarray(before), np.asarray(after)
    for i in range(1, WIPE + 1):
        u = i / (WIPE + 1)
        pos = round(-182 + (extent + 364) * (0.74 * u + 0.26 * u * u * (3 - 2 * u)))
        idx = axis - pos + extent + 240
        plate = np.where((axis < pos)[:, :, None], right, left)
        yield np.uint8(plate * (1 - opacity[idx, None]) + colors[idx]).tobytes()


def floor_match(still, floor, u):
    """Dissolve aligned stills, dipping the caption to ink between titles."""
    frame = Image.blend(still, floor, ramp(0, 1, u))
    # Do not show two titles at once. Leave the masthead in place.
    bounds = (0, 1024, W, H)
    caption = Image.new("RGB", (W, H - bounds[1]), INK)
    layer = still if u < 0.5 else floor
    amount = 1 - ramp(0, 0.48, u) if u < 0.5 else ramp(0.52, 1, u)
    frame.paste(Image.blend(caption, layer.crop(bounds), amount), bounds)
    return frame


def insert(frozen, report):
    boxes = annotations(frozen, report)
    marked = contact(boxes)
    for n in range(HOLD):
        frame = Image.blend(frozen, boxes, ramp(0, 9, n))
        yield Image.blend(frame, marked, ramp(13, 28, n)).tobytes()
    still = pose(report["ball_box"])
    yield from wipe(marked, still)
    held = still.tobytes()
    for _ in range(POSE):
        yield held
    for n in range(FLOOR_FRAMES):
        t = n * (FRAMES - 1) / ((FLOOR_FRAMES - 1) * FPS)
        panel = render(t, from_pose=True)
        if n < MATCH:
            panel = floor_match(still, panel, (n + 1) / (MATCH + 1))
        yield panel.tobytes()
    yield from wipe(panel, frozen, returning=True)


def read_video(path, at, report, masks=None):
    stream = ffmpeg.read_frames(
        str(path), output_params=["-vf", f"fps={FPS},scale={W}:{H}:flags=lanczos"]
    )
    try:
        meta = next(stream)
        w, h = meta["source_size"]
        if abs(w / h - W / H) > 0.005:
            raise ValueError("Use a 4:5 copy with the registered shot crop.")
        stop = round(at * FPS)
        if masks is not None:
            from tracks import overlay, load_masks

            if stop != 167:
                raise ValueError("These masks are registered to frame 167")
            rows = load_masks(masks)
        inserted = False
        count = 0
        for i, raw in enumerate(stream):
            count += 1
            if masks is not None:
                if i >= len(rows):
                    raise ValueError(
                        "Video is longer than the registered mask sequence"
                    )
                raw = overlay(Image.frombytes("RGB", (W, H), raw), rows, i).tobytes()
            yield raw
            if i == stop:
                yield from insert(Image.frombytes("RGB", (W, H), raw), report)
                inserted = True
        if masks is not None and count != len(rows):
            raise ValueError("Video is shorter than the registered mask sequence")
        if not inserted:
            raise ValueError("The selected time falls outside the input clip.")
    finally:
        stream.close()


def export(report, video=None, at=None, masks=None):
    if video is None:
        target = OUT / "logo-check-replay.mp4"
        frames = (render(n / FPS).tobytes() for n in range(FRAMES))
    else:
        target = OUT / ("logo-check-masks.mp4" if masks else "logo-check-edit.mp4")
        if video.resolve() == target.resolve():
            raise ValueError("The source and output paths must differ")
        frames = read_video(video.resolve(strict=True), at, report, masks)
    encode(target, frames)

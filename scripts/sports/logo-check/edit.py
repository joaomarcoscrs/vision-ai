"""Insert a floor review into a local, time-aligned 4:5 video without changing the original."""

from pathlib import Path
import tempfile

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from broadcast import FPS, FRAMES, H, INK, W, badge, label, ramp, render, view
from geometry import outlines
from graphics import C, FG, Y, coords
from paths import OUT

HOLD = 42
RETURN = 21
ADDED = HOLD + FRAMES + RETURN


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


def insert(frozen, report):
    boxes = annotations(frozen, report)
    marked = contact(boxes)
    for n in range(HOLD):
        frame = Image.blend(frozen, boxes, ramp(0, 9, n))
        yield Image.blend(frame, marked, ramp(13, 28, n)).tobytes()
    for n in range(FRAMES):
        t = n / FPS
        panel = render(t, source=True)
        if n < 24:
            # An upward wipe begins on the measured floor at the matching camera angle.
            center = (H + 260) - (H + 520) * ramp(0, 24, n)
            rows = np.clip((np.arange(H) - center + 240) / 480, 0, 1)
            rows = rows * rows * (3 - 2 * rows)
            matte = Image.fromarray(np.uint8(rows[:, None] * 255)).resize((W, H))
            panel = Image.composite(panel, marked, matte)
        yield panel.tobytes()
    for n in range(RETURN):
        # End exactly on the source frame. The next decoded frame resumes the play.
        progress = ramp(0, RETURN - 1, n)
        soft = Image.blend(panel, frozen, progress)
        a = np.asarray(soft)
        blur = np.sin(progress * np.pi)
        if blur > 0.001:
            a = cv2.GaussianBlur(a, (0, 0), 9 * blur)
        yield a.tobytes()


def read_video(path, at, report):
    stream = ffmpeg.read_frames(
        str(path), output_params=["-vf", f"fps={FPS},scale={W}:{H}:flags=lanczos"]
    )
    try:
        meta = next(stream)
        w, h = meta["source_size"]
        if abs(w / h - W / H) > 0.005:
            raise ValueError("Use a 4:5 copy with the registered shot crop.")
        stop = round(at * FPS)
        inserted = False
        for i, raw in enumerate(stream):
            yield raw
            if i == stop:
                yield from insert(Image.frombytes("RGB", (W, H), raw), report)
                inserted = True
        if not inserted:
            raise ValueError("The selected time falls outside the input clip.")
    finally:
        stream.close()


def export(report, video=None, at=None):
    if video is None:
        target = OUT / "logo-check-replay.mp4"
        frames = (render(n / FPS).tobytes() for n in range(FRAMES))
    else:
        target = OUT / "logo-check-edit.mp4"
        if video.resolve() == target.resolve():
            raise ValueError("The source and output paths must differ")
        frames = read_video(video.resolve(strict=True), at, report)
    encode(target, frames)

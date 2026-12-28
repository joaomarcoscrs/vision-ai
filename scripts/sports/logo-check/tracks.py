"""Select the featured players and ball in this specific edit, and draw their masks."""

import gzip
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw

from broadcast import W, INK, AQUA, ramp
from graphics import font, rgb, Y

from segment import SHOTS


def load_masks(path):
    rows = json.loads(gzip.decompress(path.read_bytes()))
    if len(rows) != 578:
        raise ValueError("Expected 578 rows of registered masks")
    return rows


def reticle(tile, pt, radius):
    for angle in range(0, 360, 90):
        for c, width in [(rgb(INK), 6), (rgb(Y), 3)]:
            cv2.ellipse(
                tile,
                pt,
                (radius, radius),
                0,
                angle - 25,
                angle + 25,
                c,
                width,
                cv2.LINE_AA,
            )


def silhouette(im, polygons, ball, weight):
    """Feather a filled instance contour in its local crop."""
    paths = [np.rint(np.asarray(p) * W / 864).astype(np.int32) for p in polygons]
    x, y, w, h = cv2.boundingRect(np.concatenate(paths))
    pad = 48
    x0, y0 = max(0, x - pad), max(0, y - pad)
    tile = im[y0 : y + h + pad, x0 : x + w + pad]
    mask = np.zeros(tile.shape[:2], np.uint8)
    for p in paths:
        cv2.fillPoly(mask, [p], 255, offset=(-x0, -y0))
    mask = cv2.GaussianBlur(mask, (0, 0), 2 if ball else 3.0)
    contours, _ = cv2.findContours(
        np.uint8(mask > 122), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    color = rgb(Y if ball else AQUA)
    painted = np.empty_like(tile)
    cv2.addWeighted(tile, 0.84, np.full_like(tile, color), 0.16, 0, dst=painted)
    painted[mask < 123] = tile[mask < 123]
    for c, width in [(rgb(INK), 6), (color, 3)]:
        cv2.drawContours(painted, contours, -1, c, width, cv2.LINE_AA)
    if ball:
        pt = (x + w // 2 - x0, y + h // 2 - y0)
        radius = round(max(w, h) / 2) + 14
        reticle(painted, pt, radius)
    cv2.addWeighted(painted, weight, tile, 1 - weight, 0, dst=tile)


def overlay(frame, rows, index):
    player, ball = rows[index]
    # Bridge isolated misses during flight with the reticle alone, never a made-up mask.
    bridge = (
        not ball and 174 < index < 217 and rows[index - 1][1] and rows[index + 1][1]
    )
    if not player and not ball and not bridge:
        return frame
    out = np.array(frame)
    if player:
        num, _, polygons = player
        start, end = next(
            (c[0][0], c[-1][0]) for _, c in SHOTS if c[0][0] <= index <= c[-1][0]
        )
        weight = ramp(start - 1, start + 5, index) * ramp(end + 1, end - 5, index)
        silhouette(out, polygons, False, weight)
    if ball:
        silhouette(out, ball[1], True, 1)
    elif bridge:
        boxes = [
            cv2.boundingRect(np.int32(np.vstack(rows[j][1][1])))
            for j in (index - 1, index + 1)
        ]
        x, y, w, h = np.mean(boxes, axis=0) * W / 864
        reticle(out, (round(x + w / 2), round(y + h / 2)), round(max(w, h) / 2) + 14)
    im = Image.fromarray(out)
    if player:
        hud = im.copy()
        d = ImageDraw.Draw(hud)
        name = "REAVES" if num == 15 else "PASSER"
        d.rounded_rectangle((42, 50, 244, 111), radius=7, fill=INK)
        d.rounded_rectangle((46, 54, 104, 107), radius=5, fill=AQUA)
        d.text((75, 79), str(num), fill=INK, font=font("main", 31), anchor="mm")
        d.text((120, 80), name, fill="white", font=font("main", 32), anchor="lm")
        im = Image.blend(im, hud, weight)
    return im

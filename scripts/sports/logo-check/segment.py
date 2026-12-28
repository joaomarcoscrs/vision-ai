"""Generate mask candidates for the registered play locally with Roboflow Inference."""

import gzip
import argparse
import json
from pathlib import Path
import cv2
import imageio_ffmpeg as ff
import numpy as np


# Editorial cues in a 144 x 180 proxy: frame, approximate player center, height.
# They disambiguate the players during cuts. Mask boundaries come from RF-DETR.
SHOTS = [
    (
        15,
        [
            (0, 13, 99, 74),
            (10, 39, 101, 72),
            (25, 61, 107, 76),
            (40, 71, 119, 109),
            (56, 78, 112, 135),
            (70, 63, 116, 125),
            (77, 28, 123, 91),
            (81, 15, 109, 51),
        ],
    ),
    (
        5,
        [
            (88, 132, 110, 61),
            (94, 108, 109, 61),
            (103, 106, 113, 80),
            (113, 89, 107, 107),
            (123, 91, 118, 119),
            (134, 83, 119, 120),
            (139, 104, 119, 120),
        ],
    ),
    (
        15,
        [
            (147, 17, 92, 60),
            (153, 55, 90, 76),
            (163, 66, 85, 105),
            (173, 78, 85, 152),
            (177, 79, 111, 130),
            (180, 60, 130, 98),
        ],
    ),
    (
        15,
        [
            (277, 98, 137, 84),
            (280, 112, 136, 86),
            (290, 105, 123, 116),
            (300, 101, 92, 173),
            (310, 75, 103, 150),
            (340, 78, 104, 150),
            (347, 72, 89, 179),
            (356, 69, 132, 96),
            (368, 55, 143, 72),
            (381, 48, 125, 100),
            (396, 46, 100, 155),
            (430, 47, 103, 130),
            (521, 49, 104, 120),
        ],
    ),
]


def select(i, detections):
    player, ball = None, None
    for number, cues in SHOTS:
        if not cues[0][0] <= i <= cues[-1][0]:
            continue
        times, *coords = np.array(cues).T
        target = np.array([np.interp(i, times, c) for c in coords])
        best = 1.0
        for cls, (x, y, r, b), conf, polys in detections:
            if cls:
                continue
            v = np.array([(x + r) / 12, (y + b) / 12, (b - y) / 6])
            cost = np.linalg.norm((v - target) / [39, 39, 67]) + 0.35 * (1 - conf)
            if cost < best:
                player = [number, conf, polys]
                best = cost
    if 89 <= i <= 134 or 144 <= i <= 217:
        choices = [
            (c, p)
            for cls, box, c, p in detections
            if cls == 36 and (i != 147 or box[0] < 400)
        ]
        if choices:
            ball = max(choices, key=lambda pair: pair[0])
    return [player, ball]


def save(rows, path):
    if len(rows) != 578:
        raise ValueError("Expected 578 frames in the original 30 fps timeline")
    payload = json.dumps(rows, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(payload, mtime=0))


def candidates(model, frame):
    d = model(frame, confidence=0.18)[0].to_supervision()
    result = []
    for cls, box, conf, mask in zip(d.class_id, d.xyxy, d.confidence, d.mask):
        if cls not in (0, 36) or (cls == 0 and (conf < 0.43 or box[3] - box[1] < 160)):
            continue
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        minimum = (
            30 if cls == 36 else max(150, max(map(cv2.contourArea, contours)) * 0.012)
        )
        polygons = [
            cv2.approxPolyDP(c, 1.6 if cls == 0 else 0.85, True)[:, 0].tolist()
            for c in contours
            if cv2.contourArea(c) >= minimum
        ]
        if polygons:
            result.append([int(cls), box.tolist(), round(float(conf), 4), polygons])
    return result


def infer_frame(model, frame, i):
    detections = candidates(model, frame)
    # Recover two hard-to-detect balls during the camera pan at higher resolution.
    if i in (183, 185):
        x, y, size = {183: (624, 66, 240), 185: (512, 78, 352)}[i]
        for cls, box, score, polys in candidates(
            model, frame[y : y + size, x : x + size]
        ):
            if cls == 36:
                detections.append(
                    [
                        cls,
                        (np.array(box) + [x, y, x, y]).tolist(),
                        score,
                        [(np.array(poly) + [x, y]).tolist() for poly in polys],
                    ]
                )
    return select(i, detections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.video.resolve() == args.output.resolve():
        parser.error("Use a separate output path")
    from inference_models import AutoModel

    model = AutoModel.from_pretrained(
        "rfdetr-seg-medium",
        backend="onnx",
        device="cpu",
        onnx_execution_providers=["CPUExecutionProvider"],
    )
    stream = ff.read_frames(
        str(args.video),
        pix_fmt="bgr24",
        output_params=["-vf", "fps=30,scale=864:1080:flags=lanczos"],
    )
    if next(stream)["source_size"] != (864, 1080):
        raise ValueError("Use the matching 864 x 1080 play.")
    rows = []
    for i, raw in enumerate(stream):
        frame = np.frombuffer(raw, np.uint8).reshape(1080, 864, 3)
        rows.append(infer_frame(model, frame, i))
        if i % 60 == 0:
            print("Frame", i)
    save(rows, args.output)
    print("Saved", args.output)


if __name__ == "__main__":
    main()

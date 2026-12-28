"""Rebuild the S mask from the two original, decoded RGB crops (408 x 510)."""

import argparse
import json
from pathlib import Path
import numpy as np
from paths import OUT


def strength(rgb):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    score = np.clip((192 - g) / 106, 0, 1) * np.clip((b - r + 23) / 62, 0, 1)
    result = np.zeros_like(score, dtype="float32")
    result[310:450, :269] = score[310:450, :269]
    return result.astype(float)


def sample(im, x, y):
    i, j = x.astype(int), y.astype(int)
    u, v = x - i, y - j
    return ((1 - u) * im[j, i] + u * im[j, i + 1]) * (1 - v) + (
        (1 - u) * im[j + 1, i] + u * im[j + 1, i + 1]
    ) * v


def register(ref, cur):
    # Three exposed patches away from the occluded S. Optimize a local
    # similarity transform about (120,352), coarse to fine.
    patches = [(35, 335, 106, 355), (35, 356, 214, 371), (94, 331, 132, 342)]
    xy = np.array(
        [
            (x, y)
            for x0, y0, x1, y1 in patches
            for y in range(y0, y1)
            for x in range(x0, x1)
        ]
    )
    x, y = xy.T
    scores = ref[y, x]

    def best(candidates, stride):
        u = x[::stride] - 120
        v = y[::stride] - 352

        def cost(params):
            dx, dy, s, k = params
            diff = scores[::stride] - sample(
                cur, 120 + dx + s * u - k * v, 352 + dy + s * v + k * u
            )
            return np.mean(diff**2)

        return min(candidates, key=cost)

    params = best(
        (
            (i, j, 0.96 + k * 0.02, 0)
            for i in range(-12, 15, 2)
            for j in range(56, 79, 2)
            for k in range(11)
        ),
        5,
    )
    offsets = np.indices((5, 5, 5, 5)).reshape(4, -1).T - 2
    for step in (1, 0.5, 0.25, 0.125):
        params = best(
            params + offsets * step * [1, 1, 0.01, 0.01], 3 if step >= 0.5 else 1
        )
    return params


def extract(reference, shot):
    ref = strength(reference)
    dx, dy, s, k = register(ref, strength(shot))
    y, x = np.mgrid[334:350, 166:224]
    # Include low-saturation purple serifs, suppress the adjacent letter.
    ref[y, x] = np.where(
        (x < 177) & (y < 343), 0, np.clip((189.0 - reference[y, x, 1]) / 103, 0, 1)
    )
    y, x = np.mgrid[345:448, 72:275]
    a, b = x - 120 - dx, y - 352 - dy
    u = 120 + (s * a + k * b) / (s * s + k * k)
    v = 352 + (s * b - k * a) / (s * s + k * k)
    keep = (u > 166) & (u < 224) & (v > 331) & (v < 352) & (sample(ref, u, v) >= 0.47)
    return np.column_stack((x[keep], y[keep])).tolist()


def read(file):
    return np.fromfile(file, dtype="uint8").reshape(510, 408, 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("shot", type=Path)
    args = parser.parse_args()
    mask = extract(read(args.reference), read(args.shot))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "paint.json").write_text(
        json.dumps({"mask": mask}, separators=(",", ":")) + "\n"
    )
    print(len(mask), "registered pixels")

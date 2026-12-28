"""Sensitivity check using low-vertex convex hulls as an approximation."""

import cv2
import numpy as np
from geometry import angle, basis, low, origin, mask, foc, v, feet, contains


def stress():
    hits = []
    for pitch in np.radians(np.arange(-4, 5)) + angle:
        m = basis(pitch)
        minY = low(pitch)
        for anchored in [minY.min(), minY.max()]:
            cc = -origin @ m.T - [0, 0, anchored]
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    rays = (
                        np.column_stack(
                            (
                                mask + 0.5 + [dx, dy] - [204, 255],
                                np.full(len(mask), foc),
                            )
                        )
                        @ m.T
                    )
                    pts = (cc + (-cc[2] / rays[:, 2:]) * rays)[:, :2]
                    P = v @ m.T
                    for band in [0.012, 0.05, 0.075]:
                        side = feet[1] & (P[:, 2] < minY[1] + band)
                        outline = cv2.convexHull(np.float32(P[side, :2])).reshape(-1, 2)
                        hits.append([band, int(contains(pts, outline).sum())])
    x = np.array(hits)
    for h in np.unique(x[:, 0]):
        vals = x[x[:, 0] == h, 1]
        print(
            "band",
            h,
            "samples",
            len(vals),
            "min",
            vals.min(),
            "max",
            vals.max(),
            "overlap cases",
            sum(vals > 0),
        )


if __name__ == "__main__":
    stress()

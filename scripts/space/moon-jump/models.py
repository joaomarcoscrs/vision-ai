# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4",
#   "addict",  # Depth Anything 3 imports it without declaring it
#   "rfdetr==1.14.2",
#   "torch==2.12.1",
# ]
#
# [tool.uv]
# # Only used by parts of Depth Anything 3 this demo never calls, and open3d clashes with torch on macOS.
# override-dependencies = ["open3d; python_version < '3'", "pycolmap; python_version < '3'", "xformers; python_version < '3'"]
# ///
"""Run the two neural networks again and replace data/depth.npz and data/masks.npz.

uv run --script models.py

Optional. The demo ships their saved outputs, so nothing else needs torch or model weights.
Weights are downloaded on first use: Depth Anything 3 Metric Large and RF-DETR Seg Medium.
"""

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import sources
import track

DATA = Path(__file__).parent / "data"
CROP = (480, 1480, 1000, 2000)  # rows and columns of the photo around Young


def depth(device):
    sys.modules.setdefault("pycolmap", types.ModuleType("pycolmap"))  # imported at the top, only used to export
    from depth_anything_3.api import DepthAnything3

    model = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE").to(device).eval()
    p = model.inference([str(sources.PHOTO)], process_res=1008, process_res_method="upper_bound_resize")
    d, sky = np.asarray(p.depth)[0].astype("f4"), np.asarray(p.sky)[0] > 0.5
    log_depth = np.round(np.log(np.clip(d, 1e-3, None)) * 4096).astype("i2")  # steps of 0.02%
    np.savez_compressed(DATA / "depth.npz", log_depth=log_depth, sky=np.packbits(sky), shape=d.shape)


def masks():
    from rfdetr import RFDETRSegMedium

    model = RFDETRSegMedium()

    def detect(bgr, threshold):
        return model.predict(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), threshold=threshold)

    def enlarge(frame):  # drop the black borders, three times larger
        return cv2.resize(frame[:, 14:338], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    y0, y1, x0, x1 = CROP
    photo = detect(cv2.imread(str(sources.PHOTO))[y0:y1, x0:x1], 0.3)
    images = track.frames(sources.CLIP)
    apex = detect(enlarge(images[track.APEX_FRAME]), 0.3)
    tall = np.argsort(-(apex.xyxy[:, 3] - apex.xyxy[:, 1]))
    people = [i for i in tall if apex.xyxy[i, 3] > 400]  # both astronauts stand on the ground, the backpack box does not
    young = min(people, key=lambda i: apex.xyxy[i, 0])
    duke = max(people, key=lambda i: apex.xyxy[i, 0])
    clip = []
    for image in images:
        d = detect(enlarge(image), 0.25)
        near = [i for i, b in enumerate(d.xyxy) if b[3] - b[1] > 300 and b[0] < 560]
        best = max(near, key=lambda i: d.confidence[i], default=None)
        clip.append(np.zeros((720, 972), bool) if best is None else d.mask[best])
    np.savez_compressed(
        DATA / "masks.npz",
        photo=np.packbits(photo.mask[0]),
        duke=np.packbits(apex.mask[duke]),
        young=np.packbits(apex.mask[young]),
        clip=np.packbits(np.array(clip), axis=-1),
        photo_conf=photo.confidence[:1],
        tv_conf=apex.confidence[[duke, young]],
    )


if __name__ == "__main__":
    sources.fetch()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    depth(device)
    masks()

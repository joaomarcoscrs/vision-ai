# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "rfdetr==1.14.3",
#   "mlx-vlm==0.7.2",
#   "ai-edge-litert==2.5.0",
#   "opencv-python-headless==5.1.0.95",
#   "scipy==1.18.1",
# ]
# ///
"""Run the three neural networks on local/clip.mp4. Apple silicon only, because of MLX.

    uv run --script models.py find      RF-DETR Seg Medium finds the people and the ball
    uv run --script models.py bodies    SAM 3D Body recovers each person in 3D
    uv run --script models.py heads     6DRepNet gives a second opinion on where Messi's head points

Optional. The demo ships their packed outputs. Weights are downloaded on first use.
"""

import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

from pitch import CX, CY

LOCAL = Path(__file__).parent / "local"
BODY = ("mlx-community/sam-3d-body-dinov3-bf16", "6d8a283b84c5569c088109589bdf938decf8ad48")
HEAD = ("litert-community/6DRepNet-HeadPose-LiteRT", "546840f03409c9acdc889795033b6e0c825f6eed")
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def pictures():
    video = cv2.VideoCapture(str(LOCAL / "clip.mp4"))
    while (r := video.read())[0]:
        yield r[1]


def weights(name, source, files=None):
    folder = LOCAL / "weights" / name
    if not folder.exists():
        from huggingface_hub import snapshot_download

        snapshot_download(source[0], revision=source[1], local_dir=folder, allow_patterns=files)
    return folder


def find():
    from PIL import Image
    from rfdetr import RFDETRSegMedium

    model, out = RFDETRSegMedium(), {}
    for i, p in enumerate(pictures()):
        d = model.predict(Image.fromarray(p[..., ::-1]), threshold=0.3)
        out.update({f"b{i}": d.xyxy.astype("f4"), f"c{i}": d.confidence.astype("f4"), f"k{i}": d.class_id})
    np.savez_compressed(LOCAL / "detections.npz", **out)


def place(r, focal):
    """The model's camera guess turned into metres from our camera, for our focal length."""
    s, x, y = np.array(r["pred_camera"], float) * [-1, 1, -1]
    b = np.array(r["bbox"], float)
    size = max(b[2] - b[0], b[3] - b[1]) * s
    return np.array([x + 2 * ((b[0] + b[2]) / 2 - CX) / size, y + 2 * ((b[1] + b[3]) / 2 - CY) / size, 2 * focal / size])


def bodies():
    from mlx_vlm.models.sam3d_body.generate import SAM3DPredictor
    from mlx_vlm.models.sam3d_body.overlay import load_faces
    from mlx_vlm.utils import load_model

    from pack import MERGE, TEAM

    folder = weights("sam-3d-body", BODY)
    net = load_model(folder, strict=False)
    model = SAM3DPredictor(net, net.config)
    np.save(LOCAL / "faces.npy", load_faces(str(folder)))
    boxes, views, people, out = (
        np.load(LOCAL / "detections.npz"),
        np.load(LOCAL / "camera.npz")["Q"],
        np.load(LOCAL / "people.npy"),
        {},
    )
    for i, p in enumerate(pictures()):
        for who, _, j in people[people[:, 1] == i].tolist():
            if MERGE.get(who, who) not in TEAM:
                continue
            f = views[i, 3]
            r = model.predict(
                p[..., ::-1].copy(),
                bbox=boxes[f"b{i}"][j].astype(float).tolist(),
                cam_int=np.array([[f, 0, CX], [0, f, CY], [0, 0, 1]], "f4"),
            )
            out[who, i] = dict(
                V=r["pred_vertices"].astype("f4"), J=r["pred_keypoints_3d"].astype("f4"), t=place(r, f).astype("f4")
            )
    (LOCAL / "bodies.pkl").write_bytes(pickle.dumps(out))


def heads():
    """Average nine crops and their mirror images. Directions are in camera axes: right, down, away."""
    from ai_edge_litert.interpreter import Interpreter

    from pack import MERGE, MESSI

    net = Interpreter(str(weights("6drepnet", HEAD, ["*.tflite"]) / "6drepnet.tflite"), num_threads=6)
    net.allocate_tensors()
    put, get = net.get_input_details()[0]["index"], net.get_output_details()[0]["index"]
    views, out = np.load(LOCAL / "camera.npz")["Q"], {}
    people = {i: r for (who, i), r in pickle.loads((LOCAL / "bodies.pkl").read_bytes()).items() if MERGE.get(who, who) == MESSI}

    def facing(face):
        net.set_tensor(put, (((face[..., ::-1] / 255.0) - MEAN) / STD).transpose(2, 0, 1)[None].astype("f4"))
        net.invoke()
        v = net.get_tensor(get)[0]
        x = v[:3] / np.linalg.norm(v[:3])
        z = np.cross(x, v[3:])
        z /= np.linalg.norm(z)
        y = np.cross(z, x)
        yaw, pitch = np.arctan2(-x[2], np.hypot(x[0], x[1])), np.arctan2(y[2], z[2])
        return np.array([-np.sin(yaw), -np.cos(yaw) * np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])

    for i, p in enumerate(pictures()):
        if i not in people:
            continue
        f, x = views[i, 3], people[i]["J"][1:5].astype(float).mean(0) + people[i]["t"]
        spot, metre, guesses = np.array([f * x[0] / x[2] + CX, f * x[1] / x[2] + CY]), f / x[2], []
        for size in (0.24, 0.28, 0.33):
            for tilt in (-10, 0, 10):
                m = cv2.getRotationMatrix2D(spot.tolist(), tilt, 224 / (size * metre))
                m[:, 2] += 112 - spot
                face = cv2.warpAffine(p, m, (224, 224), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                a = np.radians(tilt)
                back = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                guesses += [back @ facing(face), back @ (facing(cv2.flip(face, 1)) * [-1, 1, 1])]
        v = np.mean(guesses, 0)
        out[i] = v / np.linalg.norm(v)
    (LOCAL / "heads.pkl").write_bytes(pickle.dumps(out))


if __name__ == "__main__":
    dict(find=find, bodies=bodies, heads=heads)[sys.argv[1]]()

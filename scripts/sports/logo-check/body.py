"""Optional Apple Silicon worker. Keep MLX out of the CPU environment."""

import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
from mlx_vlm.models.sam3d_body.generate import SAM3DPredictor
from mlx_vlm.models.sam3d_body.overlay import load_faces
from mlx_vlm.utils import load_model
from paths import ROOT

WEIGHTS = ROOT / "local" / "weights"
REV = "6d8a283b84c5569c088109589bdf938decf8ad48"
SHA = "879c3b6bc28c450ffc3722746bf1251e6c6b9b009eb4daadf6977065fde6af47"


def get_weights():
    for name in [
        "model.safetensors",
        "model.safetensors.index.json",
        "config.json",
        "LICENSE",
        "LICENSE-APACHE",
    ]:
        if not (WEIGHTS / name).exists():
            hf_hub_download(
                repo_id="mlx-community/sam-3d-body-dinov3-bf16",
                filename=name,
                revision=REV,
                local_dir=WEIGHTS,
            )
    with (WEIGHTS / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Invalid checkpoint hash")


def run(frame, inputs):
    get_weights()
    model = load_model(WEIGHTS, strict=False)
    predictor = SAM3DPredictor(model, model.config)
    detections = json.loads((inputs / "detections.json").read_text())
    player = next(item for item in detections if item["id"] == 1)
    rgb = np.array(Image.open(frame).convert("RGB"))
    prediction = predictor.predict(rgb, bbox=player["box"])
    if not all(np.isfinite(a).all() for a in prediction.values()):
        raise ValueError("Invalid body prediction")
    np.savez_compressed(
        inputs / "pose.npz",
        **prediction,
        faces=load_faces(str(WEIGHTS)).astype(np.int32),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))

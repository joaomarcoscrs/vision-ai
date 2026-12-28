"""Run the local Roboflow Workflows graph with live or recorded predictions."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from uuid import uuid4
import cv2
import numpy as np
from paths import ROOT, DATA, OUT

os.environ["WORKFLOWS_PLUGINS"] = "logo_blocks"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local" / "mpl"))


def as_response(rows):
    result = []
    for row in rows:
        x, y, X, Y = row["box"]
        result.append(
            {
                "class": {1: "person", 37: "sports ball"}.get(row["id"], "other"),
                "class_id": row["id"],
                "confidence": row["confidence"],
                "x": (x + X) / 2,
                "y": (y + Y) / 2,
                "width": X - x,
                "height": Y - y,
                "detection_id": str(uuid4()),
            }
        )
    return {"image": {"width": 408, "height": 510}, "predictions": result}


class LocalDetector:
    """Minimal ModelsProvider adapter for the stock object detection block."""

    def __init__(self, replay):
        self.replay = replay
        self.model = None

    def add_model(self, model_id, **kwargs):
        if model_id != "rfdetr-base":
            raise ValueError(model_id)
        if not self.replay and self.model is None:
            from inference_models import AutoModel

            self.model = AutoModel.from_pretrained(
                model_id,
                backend="onnx",
                device="cpu",
                onnx_execution_providers=["CPUExecutionProvider"],
            )

    def run_object_detection(self, images, confidence, **kwargs):
        if self.replay:
            return [as_response(json.loads((DATA / "detections.json").read_text()))]
        results = []
        for item in images:
            det = self.model(item["value"], confidence=confidence)[0].to_supervision()
            rows = [
                dict(id=int(i), box=box.tolist(), confidence=float(c))
                for i, box, c in zip(det.class_id, det.xyxy, det.confidence)
            ]
            results.append(as_response(rows))
        return results


def diagram():
    """Static schematic of pose landmarks in the original image coordinates."""
    from geometry import keys, world, reproject

    canvas = np.full((510, 408, 3), (31, 21, 14), np.uint8)
    pts = np.rint(reproject(world(keys))).astype(int)
    for chain in [
        [0, 1, 3, 5, 7, 62],
        [0, 2, 4, 6, 8, 41],
        [5, 6, 10, 9, 5],
        [9, 11, 13, 15, 17, 16, 13],
        [10, 12, 14, 18, 20, 19, 14],
    ]:
        cv2.polylines(
            canvas, [pts[chain].astype("int32")], False, (190, 150, 90), 3, cv2.LINE_AA
        )
    for p in pts[[*range(21), 41, 62]]:
        cv2.circle(canvas, tuple(p), 4, (255, 235, 140), -1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "SAVED PREDICTIONS",
        (16, 482),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--frame",
        type=Path,
        help="Original 408 x 510 plant JPEG to rerun RF-DETR on CPU",
    )
    parser.add_argument(
        "--body", action="store_true", help="Also rerun SAM 3D Body on Apple Silicon"
    )
    parser.add_argument("--still", action="store_true")
    args = parser.parse_args()
    if args.body and not args.frame:
        parser.error("--body requires --frame")
    image = cv2.imread(str(args.frame)) if args.frame else diagram()
    if image is None or image.shape[:2] != (510, 408):
        parser.error("Expected the registered 408 x 510 frame")
    if args.frame:
        from hashlib import sha256

        if (
            sha256(args.frame.read_bytes()).hexdigest()
            != "9a661c10bf8d1a7d9d6e54278ddb3f15169bae6a3cea41057501144b21bb48c2"
        ):
            print(
                "Warning: different JPEG. This review assumes the same frame, crop and registered court."
            )
    out = OUT / "workflow"
    out.mkdir(exist_ok=True, parents=True)

    def review(targets):
        rows = [
            dict(id=int(i), box=box.tolist(), confidence=float(c))
            for i, box, c in zip(targets.class_id, targets.xyxy, targets.confidence)
        ]
        inputs = out / "inputs"
        inputs.mkdir(exist_ok=True)
        (inputs / "detections.json").write_text(json.dumps(rows, indent=2))
        for name in ["paint.json", "context.png"]:
            shutil.copyfile(DATA / name, inputs / name)
        if args.body:
            subprocess.run(
                [
                    str(ROOT / ".venv-body/bin/python"),
                    str(ROOT / "body.py"),
                    str(args.frame.resolve()),
                    str(inputs),
                ],
                check=True,
            )
        else:
            shutil.copyfile(DATA / "pose.npz", inputs / "pose.npz")
        # Use the exact same numeric stack for both entry points.
        renderer = (
            ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        subprocess.run(
            [str(renderer), str(ROOT / "run.py")] + (["--still"] if args.still else []),
            env=dict(
                os.environ, LOGO_CHECK_DATA=str(inputs), LOGO_CHECK_OUTPUT=str(out)
            ),
            check=True,
        )
        return json.loads((out / "result.json").read_text())

    from roboflow_workflows.core_steps.common.entities import StepExecutionMode
    from roboflow_workflows.execution_engine.core import ExecutionEngine

    engine = ExecutionEngine.init(
        workflow_definition=json.loads((ROOT / "workflow.json").read_text()),
        init_parameters={
            "workflows_core.model_manager": LocalDetector(replay=args.frame is None),
            "workflows_core.api_key": None,
            "workflows_core.step_execution_mode": StepExecutionMode.LOCAL,
            "logo_blocks.review_fn": review,
        },
    )
    try:
        result = engine.run(runtime_parameters={"image": image})[0]
        print("Workflow:", result["call"], result["hits"])
        if not cv2.imwrite(str(out / "targets.png"), result["image"].numpy_image):
            raise IOError("Could not save targets.png")
    finally:
        engine.close()


if __name__ == "__main__":
    main()

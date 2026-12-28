"""Render a single shot review locally from the saved model outputs."""

import argparse
import json
import numpy as np
from paths import OUT, DATA
from geometry import d, result
from graphics import card
from replay import encode
from page import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--still", action="store_true", help="Only write the report and PNG"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    report = result()
    detections = json.loads((DATA / "detections.json").read_text())
    person = max(
        (obj for obj in detections if obj["id"] == 1),
        key=lambda obj: obj["confidence"] * (obj["box"][3] - obj["box"][1]),
    )
    if not np.allclose(person["box"], d["bbox"]):
        raise ValueError("Saved pose and RF-DETR box do not match")
    report["player_box"] = person["box"]
    report["ball_box"] = max(
        (obj for obj in detections if obj["id"] == 37),
        key=lambda obj: obj["confidence"],
        default={},
    ).get("box")
    (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    card()
    if not args.still:
        encode()
        build()
    print("Saved to", OUT)


if __name__ == "__main__":
    main()

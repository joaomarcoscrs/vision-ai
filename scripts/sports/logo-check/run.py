"""Logo Check · run these commands from scripts/sports/logo-check with uv.

    uv run --frozen python run.py               # Open outputs/var-review.html
    uv run --frozen python run.py --replay      # Full-screen floor replay
    uv run --frozen python run.py --pose        # SAM 3D Body still
    uv run --frozen python run.py --video local/play.mp4 --at 5.566667 --masks

Masks require the untrimmed source and frame 167. For a different trim, omit
--masks and set --at to the matching foot plant in your 4:5 clip.
"""

import math
from pathlib import Path
import argparse
import json
import numpy as np
from paths import OUT, DATA
from geometry import d, result
from graphics import card
from replay import encode
from page import build


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay", action="store_true", help="Render outputs/logo-check-replay.mp4"
    )
    mode.add_argument(
        "--video",
        type=Path,
        help="Insert the replay into a matching local 4:5 clip (silent output)",
    )
    parser.add_argument(
        "--at", type=float, metavar="SECONDS", help="Foot plant time for --video"
    )
    mode.add_argument(
        "--still", action="store_true", help="Only write the report and PNG"
    )
    mode.add_argument(
        "--pose",
        action="store_true",
        help="Render outputs/shot-pose.png and shot-pose.glb",
    )
    parser.add_argument(
        "--masks",
        type=Path,
        nargs="?",
        const=DATA / "tracks.json.gz",
        help="Overlay RF-DETR Seg predictions on the untrimmed play (optional .json.gz path)",
    )
    args = parser.parse_args()
    if (args.video is None) != (args.at is None):
        parser.error("Specify --video and --at together")
    if args.at is not None and (not math.isfinite(args.at) or args.at < 0):
        parser.error("--at must be a finite timestamp in seconds, at least zero")
    if args.video is not None and not args.video.is_file():
        parser.error("The video file does not exist")
    if args.masks is not None and (
        args.video is None or not args.masks.is_file() or round(args.at * 30) != 167
    ):
        parser.error(
            "--masks requires the registered video, --at 5.566667 and a mask file"
        )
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
    if args.pose:
        from pose import export_scene, pose

        target = OUT / "shot-pose.png"
        pose(report["ball_box"]).save(target)
        export_scene(target.with_suffix(".glb"), report["ball_box"])
        print("Saved", target, "and", target.with_suffix(".glb"))
        return
    if args.video or args.replay:
        from edit import export

        export(report, args.video, args.at, args.masks)
        return
    card()
    if not args.still:
        encode()
        build()
    print("Saved to", OUT)


if __name__ == "__main__":
    main()

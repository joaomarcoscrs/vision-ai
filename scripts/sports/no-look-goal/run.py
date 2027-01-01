"""Measure where the goal was in his field of view and, if asked, render the video or start again from the clip."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2

import measure

HERE = Path(__file__).parent
CLIP = "473019214a80bd484826820b55d825b46c4bf784813d98809431ffb9676ef491"
SHAPE = (1080, 1348, 351)  # width, height and frames of the replay


def pixels(clip):
    """Every step from the footage to data/. Needs the clip, Apple silicon and --extra blender."""
    video = cv2.VideoCapture(str(clip))
    shape = [int(video.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
    shape = (*shape, sum(1 for _ in iter(video.grab, False)))  # the frames that decode, whatever the header says
    if shape != SHAPE:
        sys.exit(
            "The marks in follow.py need the replay at %d x %d with %d frames. This file has %d x %d and %d." % (*SHAPE, *shape)
        )
    if hashlib.sha256(clip.read_bytes()).hexdigest() != CLIP:
        print("This is not the exact file we used, so the player numbers in pack.py may not fit.")
    (HERE / "local").mkdir(exist_ok=True)
    if clip.resolve() != (HERE / "local" / "clip.mp4").resolve():
        shutil.copy(clip, HERE / "local" / "clip.mp4")
    model = ["uv", "run", "--script", "models.py"]
    for step in (
        [*model, "find"],
        [sys.executable, "follow.py"],
        [*model, "bodies"],
        [*model, "heads"],
        [sys.executable, "pack.py"],
    ):
        print("·", *step[-2:], flush=True)
        subprocess.run(step, cwd=HERE, check=True)


def video(jobs):
    out = HERE / "outputs"
    shutil.rmtree(out / "cache", ignore_errors=True)
    (out / "logs").mkdir(exist_ok=True)
    running = []
    for j in range(jobs):
        with (out / "logs" / f"render_{j}.log").open("w") as log:
            running.append(
                subprocess.Popen(
                    [sys.executable, "render.py", str(j), str(jobs)], cwd=HERE, stdout=log, stderr=subprocess.STDOUT
                )
            )
    if any([p.wait() for p in running]):
        sys.exit(f"Blender stopped early. See {out / 'logs'}")
    subprocess.run([sys.executable, "film.py"], cwd=HERE, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", action="store_true", help="render the MP4 with Blender")
    p.add_argument("--jobs", type=int, default=3, help="Blender processes to run side by side")
    p.add_argument("--pixels", type=Path, metavar="CLIP", help="run every model again on your own copy of the clip")
    a = p.parse_args()
    (HERE / "outputs").mkdir(exist_ok=True)
    if a.pixels:
        pixels(a.pixels)
    result = json.dumps(measure.summary(), indent=2)
    (HERE / "outputs" / "result.json").write_text(result + "\n")
    print(result)
    if a.video:
        video(a.jobs)


if __name__ == "__main__":
    main()

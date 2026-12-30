"""Measure a giant firework from one video with sound.

python run.py            recompute the numbers from data/ (offline, CPU, under a minute)
python run.py --pixels   download the video, follow the sparks and find the bangs again
python run.py --video    also render the firework in 3D and write the MP4 (needs the "blender" extra)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import measure
import sources

HERE = Path(__file__).parent
CACHE = HERE / "outputs" / "cache"
FINISHED = CACHE / "finished"  # written once every 3D frame is there


def render(solution, workers):
    try:
        import bpy  # noqa: F401
    except ImportError:
        raise SystemExit(
            "The 3D frames need Blender for Python. Add --extra blender, as in: uv run --frozen --extra blender python run.py --video"
        )
    import film
    import sparks

    FINISHED.unlink(missing_ok=True)
    (CACHE / "world").mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / "solution.npz", **solution)
    light = sparks.brightness(film.Scene(solution))
    np.savez(CACHE / "brightness.npz", **light)
    (CACHE / "sky.json").write_text(json.dumps(dict(ages=light["ages"].tolist(), sky=light["sky"].tolist())))
    np.save(CACHE / "footage.npy", sources.frames(*film.KEPT))
    print("Rendering with Blender")
    first, last = int(film.LIFT * film.FPS), int((film.WIPE + 0.8) * film.FPS) + 2
    command = [sys.executable, str(HERE / "scene.py")]
    jobs = [
        subprocess.Popen([*command, str(first + k), str(last), str(workers)], stdout=subprocess.DEVNULL) for k in range(workers)
    ]
    if any([job.wait() for job in jobs]):
        raise SystemExit("Blender stopped with an error, see above")
    FINISHED.touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pixels", action="store_true", help="download the video and measure from its pixels and sound")
    parser.add_argument("--video", action="store_true", help="render the firework in 3D and write the MP4")
    parser.add_argument("--still", type=float, nargs="+", metavar="S", help="write PNG frames at these seconds instead")
    parser.add_argument("--reuse", action="store_true", help="keep the 3D frames already rendered")
    parser.add_argument("--workers", type=int, default=4, help="Blender processes to run side by side")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    out = HERE / "outputs"
    CACHE.mkdir(parents=True, exist_ok=True)

    if args.pixels or args.video or args.still:
        sources.fetch()
    if args.pixels:
        data = measure.pixels()
    else:
        data = np.load(HERE / "data" / "tracks.npz")
    result, solution = measure.summarize(data)
    text = json.dumps(result, indent=2)
    (out / "result.json").write_text(text + "\n")
    print(text)

    if args.video or args.still:
        (CACHE / "result.json").write_text(text)
        if args.reuse and not FINISHED.exists():
            raise SystemExit("There is no finished 3D render to keep yet. Run it once without --reuse.")
        if not args.reuse:
            render(solution, args.workers)
        import edit

        if args.still:
            edit.stills(args.still, out)
        else:
            print("Editing")
            edit.video(out / "giant-firework.mp4")
            print(out / "giant-firework.mp4")


if __name__ == "__main__":
    main()

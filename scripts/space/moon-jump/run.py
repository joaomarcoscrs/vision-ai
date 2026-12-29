"""Measure gravity in John Young's 1972 jump salute.

python run.py            recompute the numbers from data/ (offline, CPU, seconds)
python run.py --pixels   download the photo and the TV clip, calibrate and track them again
python run.py --video    also render the jump in 3D and write the MP4 (needs the "blender" extra)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import geometry
import measure
import sources
import track

HERE = Path(__file__).parent
CACHE = HERE / "outputs" / "cache"
FINISHED = CACHE / "finished"  # written once every 3D frame is there
FIRST, LAST = 99, 760  # frames the 3D shots need


def scene_inputs(result, v, points):
    """Everything the 3D scene and the edit need, in one file."""
    s = geometry.unpack(v)
    pole, other = geometry.pole_points(s), geometry.other_points(s)
    apex = track.fall(points)[0]
    named = dict(zip(("fly", "rock", "bootR", "bootL"), other.tolist()))
    return dict(
        f1=geometry.FOCAL,
        pp=geometry.CENTRE.tolist(),
        f=float(s["f"]),
        aspect=float(s["aspect"]),
        r=s["r"].tolist(),
        C=s["C"].tolist(),
        top=pole[0].tolist(),
        base=pole[-1].tolist(),
        duke=s["feet"].tolist(),
        gravity=result["gravity"],
        gravity_range=result["gravity_range"],
        fall_px_s2=result["fall_px_s2"]["both"],
        px_per_m=result["rulers"]["all"]["px_per_m"],
        height_m=result["first_jump"]["height_m"],
        takeoff_m_s=result["first_jump"]["takeoff_m_s"],
        apex_s=float(apex["apex_s"]),
        apex_px=float(apex["apex_px"]),
        **named,
    )


def render_scene(result, solution, path, estimate, points, workers):
    try:
        import bpy  # noqa: F401
    except ImportError:
        raise SystemExit("The video needs Blender for Python. Run: uv run --frozen --extra blender python run.py --video")
    import scene

    CACHE.mkdir(parents=True, exist_ok=True)
    FINISHED.unlink(missing_ok=True)
    (CACHE / "solution.json").write_text(json.dumps(scene_inputs(result, solution, points), indent=1))
    steps = [np.r_[p[5:8], p[2:5], p[0]] for p in path]
    np.savez(CACHE / "camera_search.npz", path=np.array(steps), camera=estimate[5:8])
    print("Building the scene")
    scene.build(CACHE)
    print("Rendering with Blender")
    jobs = [
        subprocess.Popen(
            [sys.executable, str(HERE / "render.py"), str(FIRST + k), str(LAST), str(workers)], stdout=subprocess.DEVNULL
        )
        for k in range(workers)
    ]
    if any([job.wait() for job in jobs]):
        raise SystemExit("Blender stopped with an error, see above")
    FINISHED.touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pixels", action="store_true", help="download the sources and measure from the pixels")
    parser.add_argument("--video", action="store_true", help="render the jump in 3D and write the MP4")
    parser.add_argument("--still", type=float, nargs="+", metavar="S", help="write PNG frames at these seconds instead")
    parser.add_argument("--reuse", action="store_true", help="keep the 3D frames already rendered")
    parser.add_argument("--workers", type=int, default=4, help="Blender processes to run side by side")
    args = parser.parse_args()
    out = HERE / "outputs"
    out.mkdir(exist_ok=True)

    saved = np.load(HERE / "data" / "track.npz")
    points, spread, calibration = saved["points"], saved["spread"], None
    if args.pixels or args.video or args.still:
        sources.fetch()
    if args.pixels:
        import calibrate

        calibration = calibrate.calibrate(sources.PHOTO)
        geometry.FOCAL, geometry.CENTRE = calibration["focal_px"], np.array(calibration["centre_px"])
        images = track.frames(sources.CLIP)
        points, spread = track.track(images), track.spread(images)

    result, solution, path, estimate = measure.summarize(points, spread)
    if calibration:
        result["photo_calibration"] = calibration
    text = json.dumps(result, indent=2)
    (out / "result.json").write_text(text + "\n")
    print(text)

    if args.video or args.still:
        if args.reuse and not FINISHED.exists():
            raise SystemExit("There is no finished 3D render to keep yet. Run it once without --reuse.")
        if not args.reuse:
            render_scene(result, solution, path, estimate, points, args.workers)
        import edit

        if args.still:
            edit.stills(args.still, out)
        else:
            print("Editing")
            edit.video(out / "moon-jump.mp4")
            print(out / "moon-jump.mp4")


if __name__ == "__main__":
    main()

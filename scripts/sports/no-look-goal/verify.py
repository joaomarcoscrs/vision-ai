"""Check the measurement, an invented player with known answers and, if it exists, the MP4."""

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

import measure
from pitch import ground, project, rotation
from story import END, FPS

HERE = Path(__file__).parent
SPOT = {
    276: (683.0, 1141.8),
    279: (814.1, 1110.0),
    282: (931.6, 1078.4),
}  # the penalty spot, marked in frames after the shot and never used to find the camera
CHECKS = []


def check(name, ok, detail):
    CHECKS.append(bool(ok))
    print("ok  " if ok else "FAIL", name, "·", detail)


def invented(turned, tilted, leaned):
    """Point an invented head a known way off the goal, film it with the real camera and measure it back."""
    d = np.load(HERE / "data" / "measurement.npz")
    k, eyes = 100, np.array([19.0, 8.0, 1.5])
    yaw = np.arctan2(-eyes[1], -eyes[0]) + np.radians(turned)  # turned to his left, so the goal is to his right
    ahead = np.array([np.cos(yaw) * np.cos(tilted), np.sin(yaw) * np.cos(tilted), np.sin(tilted)])
    side = np.array([-np.sin(yaw), np.cos(yaw), 0])
    left = np.cos(leaned) * side + np.sin(leaned) * np.cross(ahead, side)
    keys = eyes + np.array([0.03 * left, -0.03 * left, -0.1 * ahead + 0.07 * left, -0.1 * ahead - 0.07 * left])
    view = rotation(*d["views"][d["frames"][k], :3])
    fake = {n: d[n].copy() for n in d.files}
    fake["keys"][k], fake["scale"][k], fake["second"][k] = (keys - d["centre"]) @ view.T, 1.0, view @ ahead
    m = measure.measure(fake)
    return m["right"][k, 0], m["right_second"][k, 0]


def main():
    r = measure.summary()
    start, end = r["start"], r["before_the_strike"]
    check(
        "goal at the start",
        22 <= start["goal_to_his_right"] <= 30,
        f"{start['goal_to_his_right']}° to his right, {start['second_model']}° with the second model",
    )
    check(
        "goal before the strike",
        67 <= end["goal_to_his_right"] <= 77,
        f"{end['goal_to_his_right']}° to his right, {end['second_model']}° with the second model",
    )
    check(
        "two models agree",
        r["models_typical_gap"] < 5 and r["models_90_percent_gap"] < 12,
        f"{r['models_typical_gap']}° typical gap, {r['models_90_percent_gap']}° or less in nine of ten frames",
    )
    room = measure.FIELD - r["largest_angle"]
    check(
        "both posts stay in his field of view",
        room > r["models_90_percent_gap"],
        f"{r['smallest_angle']}° to {r['largest_angle']}°, {room:.0f}° to spare",
    )

    d = np.load(HERE / "data" / "measurement.npz")
    miss = [np.hypot(*(ground([p], d["centre"], d["views"][f])[0][:2] - [11, 0])) for f, p in SPOT.items()]
    check("penalty spot", max(miss) < 0.6, f"found within {max(miss):.2f} m of where it is painted")
    for turned, tilted, leaned in ((30, -0.3, 0.1), (75, -0.1, -0.2), (-20, 0.2, 0.0)):
        a, b = invented(turned, tilted, leaned)
        check(
            f"invented head turned {turned}°",
            abs(a - turned) < 0.5 and abs(b - turned) < 0.5,
            f"measured {a:.1f}° and {b:.1f}°",
        )

    p, share = measure.bodies()[100], []
    for f in range(measure.FROM, measure.TO + 1, 4):
        u = project(p["v"][f - p["frames"][0]], d["centre"], d["views"][f])
        a, b = np.r_[u.min(0), u.max(0)], d["boxes"][f - d["frames"][0]]
        w = np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None).prod()
        share.append(w / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - w))
    check(
        "3D body lands on the detected player",
        np.median(share) > 0.85,
        f"{np.median(share):.0%} typical overlap of the two boxes, {min(share):.0%} at worst",
    )

    movie = HERE / "outputs" / "no-look-goal.mp4"
    if movie.exists():
        run = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(movie), "-map", "0:v", "-f", "null", "-"],
            capture_output=True,
            text=True,
        )
        size, frames = (
            re.search(r"yuv420p.*?(\d{3,4}x\d{3,4}).*?([\d.]+) fps", run.stderr),
            re.findall(r"frame=\s*(\d+)", run.stderr),
        )
        ok = run.returncode == 0 and size and size.groups() == ("1080x1350", "30") and int(frames[-1]) == int(END * FPS)
        check("video", ok, f"{size and ' '.join(size.groups())} fps, {frames and frames[-1]} frames, decodes to the end")
    if not all(CHECKS):
        raise SystemExit("Some checks failed")
    print(f"All {len(CHECKS)} checks passed.")


if __name__ == "__main__":
    main()

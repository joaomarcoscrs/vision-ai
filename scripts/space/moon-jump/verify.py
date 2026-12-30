"""Check the measurement, the camera estimate and, when they exist, the sources and the MP4."""

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

import geometry
import measure
import sources
import track

HERE = Path(__file__).parent
CHECKS = []


def check(name, ok, detail):
    CHECKS.append(ok)
    print("ok  " if ok else "FAIL", name, "·", detail)


saved = np.load(HERE / "data" / "track.npz")
points, spread = saved["points"], saved["spread"]
result, solution, _, _ = measure.summarize(points, spread)
low, high = result["gravity_range"]
first = result["first_jump"]

check("gravity", 1.70 <= result["gravity"] <= 1.75, f"{result['gravity']:.2f} m/s²")
check("every ruler is near the Moon and far from Earth", 1.5 < low and high < 1.9, f"{low:.2f} to {high:.2f}")
check("both jumps agree", abs(np.subtract(*spread.mean(0))) < 5, "{:.1f} and {:.1f} px/s²".format(*spread.mean(0)))
gap = abs(first["air_s"] - first["air_counted_s"])
check("time in the air", gap < 0.06, f"{first['air_s']:.2f} s from the fit, {first['air_counted_s']:.2f} s counting frames")

loose = result["rulers_without_duke"]
moved = max(abs(loose[k]["gravity"] - result["rulers"][k]["gravity"]) for k in ("flag", "pole", "suit", "backpack", "all"))
check("Duke's size does not decide the result", moved < 0.04, f"{loose['all']['gravity']:.2f} m/s² without it")

b = result["camera_check"]
check(
    "camera estimate without the rover, direction",
    b["camera_error_deg"] < 1,
    f"{b['camera_error_deg']:.2f}° from the TV camera in the photo",
)
check(
    "camera estimate without the rover, distance",
    1 < 14.4 - b["camera_distance_m"] < 3,
    f"{b['camera_distance_m']:.1f} m against 14.4 m, a known miss",
)
check(
    "camera estimate without the rover, one answer",
    b["starts_agreeing"] == b["starts"] >= 30,
    f"{b['starts_agreeing']} of {b['starts']} starts",
)

# A synthetic scene with a known answer: project it, forget the cameras, solve, compare.
truth = geometry.unpack(solution)
marks = geometry.tv_pixels(geometry.pole_points(truth), truth)
spots = geometry.tv_pixels(geometry.other_points(truth), truth)
pole = {k: (p, t) for (k, (p, _)), t in zip(geometry.POLE.items(), marks)}
other = {k: (p, t) for (k, (p, _)), t in zip(geometry.OTHER.items(), spots)}
args = (geometry.RULERS, True, pole, other)
found = geometry.least_squares(
    geometry.residuals, geometry.start(168, (-2.7, -0.5, 14), 7.4, 460), x_scale=geometry.SCALE, args=args
)
error = np.linalg.norm(found.x[5:8] - truth["C"])
check("synthetic cameras are recovered", error < 0.5, f"{error * 100:.0f} cm off")

# A synthetic fall with Earth's gravity must not come out as the Moon's.
t = np.arange(track.FRAMES) / track.FPS
for g in (measure.MOON, measure.EARTH):
    scale = result["rulers"]["all"]["px_per_m"]
    y = np.min([0.5 * g * scale * (t - top) ** 2 for top in (3.2, 6.35)], axis=0)
    noisy = y + np.random.default_rng(0).normal(0, 0.45, len(y))
    back = [jump["px_s2"] / scale for jump in track.fall(np.c_[y, noisy])]
    check(f"synthetic falls at {g} m/s²", max(abs(np.array(back) / g - 1)) < 0.03, "measured {:.2f} and {:.2f}".format(*back))

if sources.PHOTO.exists() and sources.CLIP.exists():
    hashes = all(sources.digest(sources.LOCAL / name) == expected for name, expected in sources.FILES.values())
    check("source files", hashes, "same hashes as when this was written")
    again = track.track(track.frames(sources.CLIP))
    drift = abs(again[:, :2] - points[:, :2]).max()
    check("track repeats from the pixels", drift < 0.01, f"largest difference {drift:.4f} px")

movie = HERE / "outputs" / "moon-jump.mp4"
if movie.exists():
    decode = [imageio_ffmpeg.get_ffmpeg_exe(), "-xerror", "-i", str(movie), "-f", "null", "-"]  # all of it, not just the header
    run = subprocess.run(decode, capture_output=True, text=True)
    count = re.findall(r"frame=\s*(\d+)", run.stderr)
    good = all(s in run.stderr for s in ("h264", "yuv420p", "1080x1350", "30 fps")) and "Audio" not in run.stderr
    check("video", good and run.returncode == 0 and count[-1:] == ["1065"], "H.264, 1080 × 1350, 30 fps, 1065 frames, silent")

print(f"{sum(CHECKS)} of {len(CHECKS)} checks passed")
raise SystemExit(0 if all(CHECKS) else 1)

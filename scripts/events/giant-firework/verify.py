"""Check the measurement, made-up fireworks with known answers and, when they exist, the source and the MP4."""

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

import burst
import camera
import film
import measure
import sources
import track

HERE = Path(__file__).parent
CHECKS = []


def check(name, ok, detail):
    CHECKS.append(bool(ok))
    print("ok  " if ok else "FAIL", name, "·", detail)


def made_up(job):
    """Film a firework we invented, forget everything but the paths and the camera, and measure it."""
    seed, distance, height, speed = job
    rng = np.random.default_rng(seed)
    n, frames = 180, track.LAST - track.FIRST
    g = np.array([876, 0.29, distance, height, speed, 6.0, 0.12, 0.02, 0.5, 3, -0.5, -0.5, -0.8, -0.01, -1.0])
    towards = rng.uniform(-1, 1, n)
    s = np.c_[rng.uniform(-np.pi, np.pi, n), np.arccos(towards), rng.normal(0, 0.08, n), rng.normal(0, 0.05, n)]
    times = (np.arange(frames) + track.FIRST - track.SHOTS[0][1] + 0.3) / sources.FPS
    paths = burst.project(burst.fly(g[None], s, times), g[None])
    paths += rng.normal(0, 0.4, (n, 1, 2)) + rng.normal(0, 0.6, paths.shape)
    start = burst.START.copy()
    start[:4] = g[:4]
    b = burst.Burst(paths, start)
    found, sparks = b.solve()
    at = np.array([measure.FADE])
    true, back = burst.fly(g[None], s, at)[:, 0], burst.fly(found[None], sparks, at)[:, 0]
    side = (np.cos(sparks[:, 1]) > 0) == (towards > 0)
    return measure.width(true), measure.width(back), side.mean(), np.median(np.linalg.norm(true - back, axis=1))


def heights_with_other_clocks(data):
    """The height must not hang on one bang: move each launch and burst bang in turn."""
    shells, found = measure.shells(data), []
    for k in range(3):
        for j in range(2):
            bangs = data["bangs"].copy()
            bangs[k, j] += 0.05  # a 50 ms mistake
            found.append(camera.solve(shells, bangs)[2][0, 2])
    return found


def main():
    data = np.load(HERE / "data" / "tracks.npz")
    result, _ = measure.summarize(data)
    low, high = result["width_range_m"]
    first = result["opened_at_m"][0]
    check("width", 620 <= result["width_m"] <= 660, f"{result['width_m']} m, {low} to {high} m")
    check("height", 420 <= first <= 460, f"{first} ± {2 * result['opened_at_sd_m'][0]} m above the launch")
    check("below the festival's 600 to 650 m, all three", max(result["opened_at_m"]) < 600, f"{result['opened_at_m']} m")
    quiet = result["opened_at_without_sound_m"]
    check("height without the sound", abs(quiet[0] - first) < 40, f"{quiet[0]} m from gravity and the drag of the shell")
    alone = result["width_from_sparks_alone_m"]
    check("width without the sound or the shells", abs(alone / result["width_m"] - 1) < 0.2, f"{alone} m")
    check("sparks follow the footage", result["median_miss_px"] < 1.2, f"{result['median_miss_px']} px typical miss")
    moved = np.ptp(heights_with_other_clocks(data))
    check("one bang heard 50 ms late", moved < 30, f"the height moves by up to {moved:.0f} m")

    jobs = [(1, 1115, 431, 215), (2, 900, 500, 180), (3, 1300, 380, 240)]
    with measure.workers() as pool:
        for job, (true, back, side, miss) in zip(jobs, pool.map(made_up, jobs)):
            good = abs(back / true - 1) < 0.05 and side > 0.88 and miss < 45
            words = f"{true:.0f} m wide, measured {back:.0f}. Right side for {side:.0%} of sparks, typically {miss:.0f} m off"
            check(f"made-up firework {job[0]}", good, words)

    if sources.CLIP.exists():
        check("source file", sources.digest(sources.CLIP) == sources.SHA256, "same hash as when this was written")
        again = measure.pixels()
        same = all(
            again[k].shape == data[k].shape and np.allclose(again[k], data[k], rtol=0, atol=0.01, equal_nan=True)
            for k in data.files
        )
        check("spark and shell paths repeat from the pixels", same, f"{len(again['paths'])} spark paths")
        check(
            "bangs repeat from the sound", np.abs(again["bangs"] - data["bangs"]).max() < 0.002, f"{again['bangs'].size} bangs"
        )

    movie = HERE / "outputs" / "giant-firework.mp4"
    if movie.exists():
        run = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-xerror", "-i", str(movie), "-f", "null", "-"], capture_output=True, text=True
        )  # decodes all of it, not just the header
        count = re.findall(r"frame=\s*(\d+)", run.stderr)
        good = all(s in run.stderr for s in ("h264", "yuv420p", "1080x1350", "30 fps", "Audio: aac"))
        check(
            "video",
            good and run.returncode == 0 and count[-1:] == [str(round(film.END * film.FPS))],
            "H.264, 1080 × 1350, 30 fps, with sound",
        )

    print(f"{sum(CHECKS)} of {len(CHECKS)} checks passed")
    raise SystemExit(0 if all(CHECKS) else 1)


if __name__ == "__main__":
    main()

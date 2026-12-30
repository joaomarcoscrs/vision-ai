"""From saved paths and bang times to metres."""

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

import burst
import camera
import sound
import sources
import track

FADE = 5.7  # seconds after the burst, when the sparks start to go out
# Focal length, tilt, distance and height to start from when nothing but the sparks is used
GUESSES = [(900, 0.3, 700, 300), (900, 0.3, 1100, 480), (900, 0.3, 1300, 550), (900, 0.3, 1600, 650), (900, 0.3, 2000, 800)]


def pixels():
    """Everything the measurement needs from the video: spark paths, the three shells and the six bangs."""
    return dict(track.track(), bangs=sound.bangs())


def shells(data):
    return [data[f"shell{k}"] for k in range(3)]


def workers():
    """Separate processes with two threads each. More threads only get in each other's way."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(name, "2")
    return ProcessPoolExecutor(mp_context=get_context("spawn"))


def solve_burst(job):
    """Shared numbers, sparks, how far each typically is from the video in pixels, and the total cost of the fit."""
    paths, view, spread = job
    start, limits = burst.START.copy(), burst.SPREAD.copy()
    start[:4] = view
    if spread is not None:
        limits[:4] = spread
    b = burst.Burst(paths, start, limits)
    g, s = b.solve()
    return g, s, b.rms(g, s), b.total(g, s, np.arange(len(g)))


def width(points):
    """Side to side, ignoring the last 1% of sparks at each end."""
    return float(np.ptp(np.percentile(points[..., 0], [1, 99])))


def size(solution, when=FADE):
    g, s, miss, _ = solution
    return width(burst.fly(g[None], s[miss < 3], np.array([when]))[:, 0])


def summarize(data, samples=8, few=160):
    p, covariance, shots = camera.solve(shells(data), data["bangs"])
    silent = camera.solve(shells(data), data["bangs"], trust_sound=0)[2]
    rng = np.random.default_rng(7)
    paths = data["paths"]
    some = paths[np.sort(rng.permutation(len(paths))[:few])]
    cameras = rng.multivariate_normal(p, covariance, samples)
    heights = np.array([camera.predict(q, shells(data))[1][:, 2] for q in rng.multivariate_normal(p, covariance, 400)])
    jobs = [(paths, camera.view(p), None)]
    jobs += [(some, camera.view(q), None) for q in cameras]
    jobs += [(some, guess, burst.FREE) for guess in GUESSES]  # the sparks alone, with gravity as the only ruler
    with workers() as pool:
        solutions = list(pool.map(solve_burst, jobs))
    main, sampled = solutions[0], solutions[1 : 1 + samples]
    alone = min(solutions[1 + samples :], key=lambda x: x[3])
    g, s, miss, _ = main
    good = miss < 3
    sizes = np.array([size(x) for x in sampled])
    low = burst.fly(g[None], s[good], np.array([FADE]))[:, 0, 1]
    first = track.SHOTS[0][1] - 0.5
    result = dict(
        width_m=round(size(main)),
        width_range_m=[round(float(v)) for v in (size(main) - 2 * sizes.std(), size(main) + 2 * sizes.std())],
        width_from_sparks_alone_m=round(size(alone)),
        opened_at_m=[round(float(v)) for v in shots[:, 2]],
        opened_at_sd_m=[round(float(v)) for v in heights.std(0)],
        opened_at_without_sound_m=[round(float(v)) for v in silent[:, 2]],
        distance_m=round(float(shots[0, 1])),
        bang_delay_s=round(float(data["bangs"][0, 1] - sources.seconds(first)), 2),
        height_99_percent_stay_above_m=round(float(g[3] - p[3] + np.percentile(low, 1))),
        sparks=int(good.sum()),
        median_miss_px=round(float(np.median(miss)), 2),
        flying_at_the_camera=round(float((np.cos(s[:, 1]) > 0).mean()), 2),
        focal_px=round(float(p[0])),
        tilt_deg=round(float(np.degrees(p[1])), 1),
    )
    return result, dict(shared=g, sparks=s[good], camera=p, shots=shots)

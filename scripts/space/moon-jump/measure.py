"""Turn the solved cameras and the backpack track into gravity, height and time."""

import numpy as np
from scipy.optimize import least_squares

import geometry as g
import track

MOON, EARTH = 1.62, 9.81
BOOTS = (186.7, 156.0)  # TV row of the lowest boot edge before the jump and at the top, from the RF-DETR masks
AIRBORNE = (76, 118)  # first and last frame with the boots off the ground, read by eye, ±1.5 frames


def rulers(px_s2, duke=True):
    """Gravity from one ruler at a time, then from all of them."""
    out, best = {}, None
    for use in [(name,) for name in g.RULERS] + [g.RULERS]:
        best, sd = g.solve(use, duke=duke)
        scale = g.pixels_per_metre(best.x)
        out["all" if len(use) > 1 else use[0]] = dict(
            px_per_m=scale, px_per_m_sd=sd, gravity=px_s2 / scale, gravity_sd=px_s2 / scale * sd / scale
        )
    return out, best.x


def camera_error(v):
    s = g.unpack(v)
    offset = np.linalg.norm(g.tv_camera_in_photo(s) - g.TV_IN_PHOTO)
    return float(np.degrees(np.arctan(offset / g.FOCAL)))


def camera_check(px_s2, starts=40, jitters=60):
    """Hide the rover, solve again and see where the TV camera lands."""
    use = tuple(n for n in g.RULERS if n != "rover")
    random = np.random.default_rng(3)
    ends = []
    for _ in range(starts):
        yaw, focal, distance = random.uniform(150, 215), random.uniform(250, 900), random.uniform(6, 9)
        v = g.start(yaw, (random.uniform(-8, 8), random.uniform(-4, 1), random.uniform(9, 22)), distance, focal)
        try:
            o = least_squares(g.residuals, v, x_scale=g.SCALE, args=(use, False))
        except (ValueError, np.linalg.LinAlgError):
            continue
        if o.x[7] > 0 and o.x[0] > 0:  # in front of the photo camera, with a positive focal length
            ends.append(o)
    costs = np.array([o.cost for o in ends])
    best = ends[int(costs.argmin())].x

    loose = least_squares(g.residuals, best, x_scale=g.SCALE, args=(use, False, g.POLE, g.OTHER, False)).x

    path = [g.start(200, (6, -3, 18), 7.2, 700)]
    least_squares(g.residuals, path[0], x_scale=g.SCALE, args=(use, False), callback=lambda x: path.append(np.array(x)))

    spread = []
    for _ in range(jitters):  # move every hand-matched point and solve again
        pole = {k: (p, np.add(t, random.normal(0, 1.2, 2))) for k, (p, t) in g.POLE.items()}
        other = {k: (p, np.add(t, random.normal(0, 2, 2))) for k, (p, t) in g.OTHER.items()}
        o = least_squares(g.residuals, best, x_scale=g.SCALE, args=(use, False, pole, other), max_nfev=30)
        spread.append((camera_error(o.x), o.x[7], px_s2 / g.pixels_per_metre(o.x)))
    spread = np.array(spread)
    summary = dict(
        starts_agreeing=int((costs < costs.min() + 0.01).sum()),
        starts=len(ends),
        camera_error_deg=camera_error(best),
        camera_distance_m=float(best[7]),
        rover_distance_m=g.ROVER_DISTANCE[0],
        camera_distance_without_duke_m=float(loose[7]),
        gravity=float(px_s2 / g.pixels_per_metre(best)),
        jitter_error_deg_90=float(np.percentile(spread[:, 0], 90)),
        jitter_distance_m=np.percentile(spread[:, 1], [5, 95]).tolist(),
        jitter_gravity=np.percentile(spread[:, 2], [5, 95]).tolist(),
    )
    return summary, np.array(path), best


def jump(gravity, px_per_m):
    height = (BOOTS[0] - BOOTS[1]) / px_per_m
    takeoff = np.sqrt(2 * gravity * height)
    return dict(
        height_m=height,
        takeoff_m_s=float(takeoff),
        air_s=float(2 * takeoff / gravity),
        air_counted_s=(AIRBORNE[1] - AIRBORNE[0]) / track.FPS,
        earth_height_m=float(takeoff**2 / 2 / EARTH),
        earth_air_s=float(2 * takeoff / EARTH),
    )


def summarize(points, spread):
    px_s2 = float(spread.mean())
    by_ruler, solution = rulers(px_s2)
    loose, _ = rulers(px_s2, duke=False)
    single = [by_ruler[n]["gravity"] for n in g.RULERS]
    check, path, estimate = camera_check(px_s2)
    s = g.unpack(solution)
    result = dict(
        gravity=by_ruler["all"]["gravity"],
        gravity_range=[min(single), max(single)],
        fall_px_s2=dict(both=px_s2, jumps=spread.mean(0).tolist(), sd=spread.std(0).tolist()),
        rulers=by_ruler,
        rulers_without_duke=loose,
        first_jump=jump(by_ruler["all"]["gravity"], by_ruler["all"]["px_per_m"]),
        tv_camera=dict(position_m=s["C"].tolist(), focal_px=float(s["f"]), young_distance_m=float(s["pack"])),
        camera_check=check,
    )
    return result, solution, path, estimate

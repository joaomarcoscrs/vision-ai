"""Where was the goal in Messi's field of view? Runs offline from the packed model outputs."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from pitch import GOAL, rotation

HERE = Path(__file__).parent
FROM, TO = 48, 240  # after the first dribble, up to six frames before he strikes the ball
FIELD = 107.0  # degrees the human field of view reaches to each side (Strasburger, 2020)


def measure(d=None):
    """Head axes, eyes and the angle to the goal in every frame. Angles are seen from above."""
    d = d or np.load(HERE / "data" / "measurement.npz")
    centre, views, frames = d["centre"], d["views"], d["frames"]
    turn = np.array([rotation(*views[i, :3]) for i in frames])
    keys = np.einsum("nkj,njl->nkl", d["keys"].astype(float), turn)  # camera axes to pitch axes
    keys = centre + d["scale"].astype(float)[:, None, None] * keys  # his feet on the ground
    eyes, ears = keys[:, :2].mean(1), keys[:, 2:].mean(1)
    left = keys[:, 2] - keys[:, 3]
    left /= np.linalg.norm(left, axis=1)[:, None]
    ahead = eyes - ears
    ahead -= left * (ahead * left).sum(1)[:, None]
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    second = np.einsum("nj,njl->nl", d["second"].astype(float), turn)
    course = lambda v: np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    to_goal = course(GOAL[None] - eyes[:, None])
    right = lambda v: (course(v)[:, None] - to_goal + 180) % 360 - 180  # positive: the goal is to his right
    return dict(frames=frames, eyes=eyes, ahead=ahead, left=left, second=second, right=right(ahead), right_second=right(second))


def smooth(m, sigma=3.0):
    """Steadier head axes, eyes and angles. The video smooths the whole run, summary() only the frames we quote."""
    s = lambda v, k=sigma: gaussian_filter1d(v, k, axis=0, mode="nearest")
    ahead, left = s(m["ahead"]), s(m["left"])
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    left -= ahead * (ahead * left).sum(1)[:, None]
    left /= np.linalg.norm(left, axis=1)[:, None]
    return dict(
        frames=m["frames"],
        eyes=s(m["eyes"], 1.0),
        ahead=ahead,
        left=left,
        right=s(m["right"]),
        right_second=s(m["right_second"]),
    )


def bodies():
    """The packed people: points in metres for each frame, triangles, body part of each point and team."""
    d, out = np.load(HERE / "data" / "bodies.npz"), {}
    for k in [n[:-5] for n in d.files if n.endswith("_team")]:
        start, step = d[f"{k}_start"].astype("i4"), d[f"{k}_step"].astype("i4").transpose(2, 0, 1)
        v = np.concatenate([start[None], start[None] + np.cumsum(step, 0)]) + d[f"{k}_origin"][:, None]
        out[int(k)] = dict(
            v=v / 500.0,
            frames=d[f"{k}_frames"].astype(int),
            team=int(d[f"{k}_team"]),
            part=d[f"{k}_part"],
            faces=d[f"{k}_faces"].astype(int),
        )
    return out


def at(v, frames, f):
    """A value at a fractional source frame."""
    i = np.clip(np.searchsorted(frames, f, side="right") - 1, 0, len(frames) - 2)
    a = np.clip((f - frames[i]) / (frames[i + 1] - frames[i]), 0, 1)
    return v[i] * (1 - a) + v[i + 1] * a


def head(m, f):
    """Eye position and the head's right, down and forward axes at source frame f."""
    eyes, ahead, left = (at(m[k], m["frames"], f) for k in ("eyes", "ahead", "left"))
    ahead, left = ahead / np.linalg.norm(ahead), left / np.linalg.norm(left)
    return eyes, np.stack([-left, -np.cross(ahead, left), ahead])


def summary():
    raw = measure()
    use = (raw["frames"] >= FROM) & (raw["frames"] <= TO)
    raw = {k: v[use] for k, v in raw.items()}  # cut first, so later frames cannot leak into the last angle
    m = smooth(raw)
    gap = raw["right"][:, 0] - raw["right_second"][:, 0]
    at = lambda f: int(np.flatnonzero(m["frames"] == f)[0])
    row = lambda f: {
        "frame": f, "goal_to_his_right": round(float(m["right"][at(f), 0]), 1), "second_model": round(float(m["right_second"][at(f), 0]), 1),
        "near_post": round(float(m["right"][at(f), 1]), 1), "far_post": round(float(m["right"][at(f), 2]), 1),
        "distance_m": round(float(np.linalg.norm(m["eyes"][at(f), :2])), 1),
    }  # fmt: skip
    return {
        "frames": [FROM, TO], "start": row(52), "before_the_strike": row(TO), "largest_angle": round(float(m["right"].max()), 1),
        "smallest_angle": round(float(m["right"].min()), 1), "field_of_view_each_side": FIELD,
        "models_median_gap": round(float(np.median(gap)), 1), "models_typical_gap": round(float(np.median(np.abs(gap))), 1),
        "models_90_percent_gap": round(float(np.percentile(np.abs(gap), 90)), 1),
    }  # fmt: skip


if __name__ == "__main__":
    (HERE / "outputs").mkdir(exist_ok=True)
    text = json.dumps(summary(), indent=2)
    (HERE / "outputs" / "result.json").write_text(text + "\n")
    print(text)

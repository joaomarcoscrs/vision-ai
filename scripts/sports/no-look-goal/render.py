"""The camera work. run.py starts several of these side by side: render.py <job> <of> [first last]."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import scene
from pitch import rotation
from scene import H, W, aim, build, eyes, field, head_at, look, pixel, pose, shoot
from story import END, FPS, STILL, STRIP, A, B, C, D, ease, mix, moment, source

HERE = Path(__file__).parent
OUT = HERE / "outputs" / "cache"
D_ = np.load(HERE / "data" / "measurement.npz")
CENTRE, VIEWS = D_["centre"], D_["views"]


def broadcast(f):
    i = int(np.clip(np.floor(f), 0, len(VIEWS) - 2))
    q = mix(VIEWS[i], VIEWS[i + 1], f - i)
    return CENTRE, rotation(*q[:3]), q[3], 540.0, 675.0


def around(t):
    """From the broadcast camera, around him and up, until the goal and his field of view are both in the picture."""
    e, _ = head_at(STILL)
    target = np.array([e[0], e[1], 0.75])
    p0, r0, f0, *_ = broadcast(STILL)
    d0 = p0 - target
    u, slow = ease((t - A) / 3.3), np.clip((t - A - 2.6) / 2.7, 0, 1)
    turn = mix(np.degrees(np.arctan2(d0[1], d0[0])), 44.0, u) + 7 * slow
    rise = mix(np.degrees(np.arcsin(d0[2] / np.linalg.norm(d0))), 33.0, u)
    far = np.exp(mix(np.log(np.linalg.norm(d0)), np.log(17.0), ease((t - A) / 2.6)))
    size = np.exp(mix(np.log(f0 / np.linalg.norm(d0)), np.log(66.0), u))
    a, b = np.radians(turn), np.radians(rise)
    p = target + far * np.array([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
    aimed = mix(target, np.array([9.5, 1.2, 0.3]), ease((t - A - 1.5) / 1.9))
    start = Rotation.from_matrix(look(target + d0, target)).inv() * Rotation.from_matrix(r0)
    left = Slerp([0, 1], Rotation.concatenate([start, Rotation.identity()]))(ease((t - A) / 1.6)).as_matrix()
    return p, look(p, aimed) @ left, size * far, mix(540.0, 610.0, u), mix(675.0, 720.0, u)


def dive(t):
    """Down to the back of his head, which ends up filling the picture."""
    p, r, f, cx, cy = around(B)
    e, axes = head_at(STILL)
    u = ease((t - B) / (C - B))
    behind = e - axes[2] * mix(2.6, 0.33, ease((u - 0.4) / 0.6)) + np.array([0, 0, 0.5]) * (1 - ease((u - 0.4) / 0.5))
    turn = Slerp([0, 1], Rotation.from_matrix([r, axes]))(ease(u * 1.1)).as_matrix()
    return mix(p, behind, ease(u * 1.35)), turn, np.exp(mix(np.log(f), np.log(900), u)), mix(cx, 540.0, u), mix(cy, 640.0, u)


def chase(t, f):
    """Behind him, then with the ball into the net."""
    ball = scene.at(scene.O["path"], np.arange(len(scene.O["path"])), max(f, 246))
    u = ease((f - 243) / 73)
    p = mix(np.array([24.2, 8.1, 2.15]), np.array([5.4, -0.9, 1.15]), u)
    target = mix(np.array([6.0, 1.6, 0.8]), np.array([-0.6, ball[1] * 0.62, 0.85]), u)
    return p, look(p, target), mix(1150, 900, u), 540.0, 700.0


def wanted(k):
    t = k / FPS
    if t < C:
        return ["main"]
    return ["main"] if t >= D else ["eyes", "strip"]


def draw(k, kind):
    """Render one picture of output frame k and return its label positions."""
    t = k / FPS
    f, s = moment(t), bpy.context.scene
    s.render.resolution_x, s.render.resolution_y = {"main": (W, H), "eyes": (W, W), "strip": (W, STRIP)}[kind]
    labels = {}
    for o in scene.O["lamps"]:  # they would sit behind the last caption
        o.hide_render = t >= D
    if kind == "eyes":
        field(f, 0, 0), pose(f, True), eyes(f, 214)
    elif kind == "strip":
        pose(f)
        e, _ = head_at(f)
        p = np.array([mix(e[0], 12.0, 0.45) + 2.0, e[1] + 11.5, 7.2])
        aim(p, look(p, np.array([mix(e[0], 7.0, 0.62), e[1] - 5.0, 0.0])), 640, 540, STRIP / 2 - 6)
        labels = {n: pixel(q) for n, q in field(f, radius=5.0).items()}
    else:
        pose(f)
        if t < A:
            aim(*broadcast(f)), field(f, 0, 0)
        elif t < C:
            aim(*(around(t) if t < B else dive(t)))
            q = field(f, ease((t - A - 2.5) / 0.7) * (t < C - 0.5), ease((t - A - 3.3) / 0.7) * (t < C - 0.5))
            labels = {n: pixel(p) for n, p in q.items()}
        else:
            aim(*chase(t, f)), field(f, 0, 0)
    return labels


def main():
    job, of = int(sys.argv[1]), int(sys.argv[2])
    first, last = (int(v) for v in sys.argv[3:5]) if len(sys.argv) > 4 else (0, int(END * FPS))
    OUT.mkdir(parents=True, exist_ok=True)
    build()
    todo = [(k, kind) for k in range(first, last) for kind in wanted(k) if source(k) == k][job::of]
    labels = {}
    for k, kind in todo:
        labels[f"{kind}_{k:04d}"] = draw(k, kind)
        shoot(OUT / f"{kind}_{k:04d}.png")
    (OUT / f"labels_{first:04d}_{job}.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    main()

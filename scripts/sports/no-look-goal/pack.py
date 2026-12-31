"""Reduce the model outputs in local/ to the small files the demo ships in data/."""

import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from pitch import project, rotation

HERE = Path(__file__).parent
LOCAL, DATA = HERE / "local", HERE / "data"
SIZE = np.array([1080, 1348])
MESSI = 100
# Numbers given by follow.py. Messi and one teammate change number after being covered.
MERGE = {1: MESSI, 3: MESSI, 6: MESSI, 7: 9}
TEAM = {MESSI: 0, 5: 1, 9: 1, 10: 1, 0: 2, 2: 2, 4: 2, 8: 2}  # 0 Messi, 1 teammates, 2 opponents
FIRST, LAST = 46, 258
UNTIL = {5: 146}  # he leaves the picture


def template(faces, vertices, ratio):
    """A lighter mesh whose points are a subset of the original ones."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("body")
    me.from_pydata(vertices.tolist(), [], faces.tolist())
    o = bpy.data.objects.new("body", me)
    bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    m = o.modifiers.new("less", "DECIMATE")
    m.ratio = ratio
    done = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    done.calc_loop_triangles()
    v = np.array([x.co for x in done.vertices])
    f = np.array([t.vertices for t in done.loop_triangles])
    pick = cKDTree(vertices).query(v)[1]
    f = pick[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    used, inverse = np.unique(f, return_inverse=True)
    return used, inverse.reshape(-1, 3)


def regions(v, k):
    """Label each point of the body by the nearest bone: 0 skin, 1 shirt, 2 shorts, 3 socks, 4 boots, 5 head."""
    bones = [
        (69, 0, 0.25, 1, 5), (3, 4, 0, 1, 5), (5, 6, 0, 1, 1), (69, "hip", 0, 1, 1), (5, 7, 0, 0.75, 1), (6, 8, 0, 0.75, 1),
        (5, 7, 0.75, 1, 0), (6, 8, 0.75, 1, 0), (7, 62, 0, 1, 0), (8, 41, 0, 1, 0), (9, 10, 0, 1, 2),
        (9, 11, 0, 0.72, 2), (10, 12, 0, 0.72, 2), (9, 11, 0.72, 1, 0), (10, 12, 0.72, 1, 0),
        (11, 13, 0.12, 0.9, 3), (12, 14, 0.12, 0.9, 3), (13, 15, 0, 1, 4), (14, 18, 0, 1, 4), (13, 17, 0, 1, 4), (14, 20, 0, 1, 4),
    ]  # fmt: skip
    at = lambda i: (k[9] + k[10]) / 2 if i == "hip" else k[i]
    best, label = np.full(len(v), np.inf), np.zeros(len(v), "i1")
    for a, b, s, e, name in bones:
        p, q = at(a) + s * (at(b) - at(a)), at(a) + e * (at(b) - at(a))
        t = np.clip((v - p) @ (q - p) / max((q - p) @ (q - p), 1e-9), 0, 1)
        d = np.linalg.norm(v - p - t[:, None] * (q - p), axis=1)
        label[d < best], best = name, np.minimum(d, best)
    return label


def steady(x, y, weight, width):
    """Local straight-line fit. It calms the distance to the camera without lagging behind a moving player."""
    out = np.empty(len(x))
    for n, c in enumerate(x):
        w = np.sqrt(np.exp(-0.5 * ((x - c) / width) ** 2) * weight)
        out[n] = np.linalg.lstsq(np.c_[np.ones(len(x)), x - c] * w[:, None], y * w, rcond=None)[0][0]
    return out


def main():
    cam = np.load(LOCAL / "camera.npz")
    views, centre = cam["Q"], cam["C"]
    raw = pickle.loads((LOCAL / "bodies.pkl").read_bytes())
    faces = np.load(LOCAL / "faces.npy")
    people = {}
    for (t, i), r in raw.items():
        people.setdefault(MERGE.get(t, t), {})[i] = r

    scene, size, ref = dict(first=FIRST, last=LAST), {}, people[MESSI][236]
    for ident, team in TEAM.items():
        f = [i for i in sorted(people[ident]) if FIRST <= i <= LAST]
        keep, scale, rough = [], [], []
        for i in f:
            r = people[ident][i]
            v = (r["V"] + r["t"]).astype(float) @ rotation(*views[i, :3])
            u = project(centre + v, centre, views[i])
            lo, hi = u.min(0), u.max(0)
            seen = np.prod(np.clip(np.minimum(hi, SIZE) - np.maximum(lo, 0), 0, None)) / np.prod(hi - lo)
            keep.append(seen > 0.45 and i < UNTIL.get(ident, LAST + 1))
            rough.append(-centre[2] / v[:, 2].min())
            scale.append(-centre[2] / v[:, 2].min() if hi[1] < SIZE[1] - 4 and seen > 0.6 else np.nan)
        f, scale, rough = np.array(f)[keep], np.array(scale)[keep], np.array(rough)[keep]
        if not len(f):
            continue
        weight = np.where(np.isfinite(scale), 1.0, 0.05)  # frames without visible feet count for little
        scale = np.where(np.isfinite(scale), scale, rough)
        model = np.array([people[ident][i]["t"][2] for i in f], float)
        scale = steady(f, model * scale, weight, 4 if ident == MESSI else 7) / model
        size[ident] = scale
        used, tri = template(faces, ref["V"].astype(float), 0.32 if ident == MESSI else 0.16)
        v = np.stack(
            [
                centre + s * ((people[ident][i]["V"][used] + people[ident][i]["t"]).astype(float) @ rotation(*views[i, :3]))
                for i, s in zip(f, scale)
            ]
        )
        for run in np.split(np.arange(len(f)), np.flatnonzero(np.diff(f) > 1) + 1):
            v[run] = gaussian_filter1d(v[run], 1.0 if ident == MESSI else 1.6, axis=0, mode="nearest")
        low = gaussian_filter1d(v[:, :, 2].min(1), 2.5, mode="nearest")
        v[:, :, 2] -= np.minimum(low, 0)[:, None]  # nobody sinks into the grass
        mm = np.round(v * 500).astype("i4")  # steps of 2 mm
        origin = mm[:, :1]
        rest = mm - origin
        scene.update({
            f"{ident}_team": team, f"{ident}_frames": f.astype("i2"), f"{ident}_faces": tri.astype("i2" if tri.max() < 32767 else "i4"),
            f"{ident}_origin": origin[:, 0], f"{ident}_start": rest[0].astype("i2"), f"{ident}_step": np.diff(rest, axis=0).astype("i2").transpose(1, 2, 0),
            f"{ident}_part": regions(ref["V"][used].astype(float), ref["J"].astype(float)),
        })  # fmt: skip
        print(
            ident,
            "team",
            team,
            "frames",
            f[0],
            f[-1],
            len(f),
            "points",
            len(used),
            "lowest",
            np.round(v[:, :, 2].min(1)[[0, len(f) // 2, -1]], 2),
        )
    head = pickle.loads((LOCAL / "heads.pkl").read_bytes())
    ball = np.load(LOCAL / "ball.npy")
    out = dict(views=views, centre=centre, ball=ball[:, :3].astype("f4"), first=FIRST, last=LAST)
    # What the measurement needs: eyes and ears, straight from the model, and the scale that puts his feet on the ground.
    frames = np.arange(FIRST, LAST + 1)
    keys, second = [], []
    for i in frames:
        r = people[MESSI][i]
        keys.append((r["J"][1:5] + r["t"]).astype(float))
        second.append(head[i])
    found = {(MERGE.get(who, who), i): j for who, i, j in np.load(LOCAL / "people.npy").tolist()}
    boxes = np.load(LOCAL / "detections.npz")
    out["boxes"] = np.array([boxes[f"b{i}"][found[MESSI, i]] for i in frames], "f4")  # to check the 3D body against the picture
    out.update(frames=frames, keys=np.array(keys, "f4"), scale=size[MESSI].astype("f4"), second=np.array(second, "f4"))
    np.savez_compressed(DATA / "measurement.npz", **out)
    np.savez_compressed(DATA / "bodies.npz", **scene)
    for p in DATA.glob("*.npz"):
        print(p.name, round(p.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()

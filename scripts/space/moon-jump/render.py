"""Render the 3D shots with Blender. run.py starts several of these side by side."""

import json
import sys
from pathlib import Path
import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view as wc
from mathutils import Vector
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Ro, Slerp
from blender import CACHE, LINES, S, W, WAVE, Z, aim, build, camera, flat, frustum, look, mesh, pose, reset, tube

HERE = Path(__file__).parent
SEARCH = np.load(CACHE / "camera_search.npz")
FPS = 30
T0 = 3.3
T1 = 26.5
KP = 1350 / 2369
KT = 1080 / 324
C = np.array(S["C"])
RTV = Ro.from_rotvec(S["r"]).as_matrix()
YC = np.array([0.9, -0.55, 7.9])  # middle of Young at the top of the jump
sm = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
K = [
    (3.3, (0, 0, 0), "photo", S["f1"] * KP, S["pp"][0] * KP - 40, S["pp"][1] * KP),
    (6.2, (0, 0, 0), "photo", S["f1"] * KP, S["pp"][0] * KP - 40, S["pp"][1] * KP),
    (8.6, (4.4, -4.7, -6.0), (-0.9, 0.1, 8.2), 1330, 625, 600),
    (12.4, (5.0, -4.5, -5.4), (-0.9, 0.1, 8.4), 1330, 640, 600),
    (14.0, (4.75, -0.75, 3.3), (1.15, -0.30, 8.0), 1420, 540, 800),
    (18.6, (5.35, -0.85, 4.2), (1.15, -0.30, 8.0), 1420, 540, 800),
    (20.2, (4.2, -1.9, 12.2), (0.6, -0.2, 6.4), 1480, 540, 670),
    (21.4, tuple(C), "tv", S["f"] * KT, (176 - 14) * KT, 675 + (120 - 118) * KT),
    (T1 + 1, tuple(C), "tv", S["f"] * KT, (176 - 14) * KT, 675 + (120 - 118) * KT),
]
tk = np.array([k[0] for k in K])
pos = PchipInterpolator(tk, np.array([k[1] for k in K], float))
intr = PchipInterpolator(tk, np.array([k[3:] for k in K], float))
rot = Slerp(
    tk,
    Ro.from_matrix([np.eye(3) if k[2] == "photo" else RTV if k[2] == "tv" else look(np.array(k[1], float), k[2]) for k in K]),
)


def ease(t):  # slow in and out inside each leg
    i = np.clip(np.searchsorted(tk, t, side="right") - 1, 0, len(tk) - 2)
    a, b = tk[i], tk[i + 1]
    x = (t - a) / (b - a)
    return a + (b - a) * (sm(x) if K[i][2] != K[i + 1][2] and b - a < 3.2 else x)


# the measured jump
p = np.load(HERE / "data" / "track.npz")["points"][:, 1]
p = np.convolve(np.pad(p, 2, "edge"), np.ones(5) / 5, "valid")
PXM = S["px_per_m"]
YTOP = S["apex_px"]
g_ = S["gravity"]
HJ = S["height_m"]
STANCE = HJ * PXM
V0 = S["takeoff_m_s"]


def height(tv):
    return float(np.clip(STANCE - (np.interp(tv * 29.97, np.arange(260), p) - YTOP), 0, None) / PXM)  # boots above the ground


TOFF = S["apex_s"] - V0 / g_


def earth(tv):
    x = tv - TOFF
    return max(0.0, V0 * x - 0.5 * 9.81 * x * x) if x > 0 else 0.0


def tvtime(t):  # which moment of the TV clip the 3D scene shows
    if t < 13.7:
        return 3.215
    if t < 18.7:
        return 1.95 + (t - 13.7) * 0.5  # half speed: first jump
    if t < 21.5:
        return 4.45
    return 5.15 + (t - 21.5) * 1.0  # real speed: second jump, seen from the TV camera


def main(times, names, labels):
    sc = reset()
    O = build()
    cam = camera(sc)
    f = O["height"]
    float(f([[0.9, 7.9]])[0])
    boots = 0.5 * (S["bootR"][1] + S["bootL"][1])

    def proj(P):
        q = wc(sc, cam, Vector(W(P)))
        return [q.x * 1080, (1 - q.y) * 1350, q.z]

    BL, AM, OR = (0.05, 0.45, 1.0), (1.0, 0.50, 0.04), (1.0, 0.22, 0.02)
    fa, fb, _ = frustum("photocam", S["f1"], 1.0, S["pp"][0], S["pp"][1], 2340, 2369, 1.5, BL, str(CACHE / "photo.png"))
    pose((fa, fb), np.zeros(3), np.eye(3))
    ta, tb, tm = frustum("tvcam", S["f"], S["aspect"], 162, 117, 324, 231, 2.3, AM, str(CACHE / "tv_096.png"))
    ti = [n for n in tm.node_tree.nodes if n.type == "TEX_IMAGE"][0]
    pts = [S[k] for k in ("top", "base", "fly", "rock", "bootR", "bootL")]
    r1 = [tube("a%d" % i, [[(0, 0, 0), q]], 0.009, flat("ra", BL, 0.9)) for i, q in enumerate(pts)]
    r2 = [tube("b%d" % i, [[SEARCH["camera"], q]], 0.009, flat("rb", AM, 0.9)) for i, q in enumerate(pts)]
    b = SEARCH["path"]
    PC = np.r_[b[:, :3], [C]]
    PR = Ro.from_rotvec(np.r_[b[:, 3:6], [S["r"]]])
    n = len(PC)
    kt = np.r_[np.linspace(0, 1, n - 1), 1.35]
    ps = PchipInterpolator(kt, PC)
    rs = Slerp(kt, PR)
    # ruler, bar, hologram
    right = np.array([0.755, 0, 0.655])
    base = np.array([0.9, 0, 7.9]) - right * 0.95
    float(f([[base[0], base[2]]])[0])
    G0 = boots + HJ
    ru = flat("ruler", (0.75, 0.9, 1.0), 1.0)
    ruler = [tube("ruler", [[(base[0], G0, base[2]), (base[0], G0 - 0.62, base[2])]], 0.013, ru)] + [
        tube(
            "tick%d" % i,
            [
                [
                    np.array([base[0], G0 - i * 0.1, base[2]]),
                    np.array([base[0], G0 - i * 0.1, base[2]]) - right * (0.12 if i % 5 else 0.2),
                ]
            ],
            0.010,
            ru,
        )
        for i in range(7)
    ]
    bar = tube(
        "bar",
        [[np.array([base[0], G0, base[2]]), np.array([base[0], G0, base[2]]) + right * 1.5]],
        0.013,
        flat("bar", (0.1, 0.85, 1.0), 1.2),
    )
    holo = []
    hm = flat("holo", OR, 0.55, 0.52)
    hv, hf, n0 = [], [], 0
    for n_ in ("front", "back", "pack"):
        hv.append(Z[n_ + "_v"])
        hf.append(Z[n_ + "_f"] + n0)
        n0 += len(hv[-1])
    hm.use_transparency_overlap = False
    o = mesh("holo", np.concatenate(hv), np.concatenate(hf))
    o.data.materials.append(hm)
    holo.append(o)
    shift = right * 1.28
    ebar = tube(
        "ebar",
        [[np.array([0.9, G0, 7.9]) + right * 0.75, np.array([0.9, G0, 7.9]) + right * 2.0]],
        0.013,
        flat("ebar", OR, 1.2),
    )
    LAB = []
    for t, name in zip(times, names):
        e = ease(t)
        x = intr(e)
        aim(cam, pos(e), rot(e).as_matrix(), *x)
        fr = np.exp(np.interp(t, [4.3, 6.0], np.log([1.2, 60]))) if t < 6.2 else 1e3
        li = np.interp(t, [4.3, 4.6, 6.6, 7.8], [0, 0.8, 0.8, 0])
        for k in WAVE:
            WAVE[k].default_value = (fr if t > 4.3 else -9) if t < 6.2 else 1e3
            LINES[k].default_value = li if k == "ground" else 0.0
        if t <= 4.3:
            for k in WAVE:
                WAVE[k].default_value = 1e3
        far = t > 21.0 or 20.0 < t
        O["tvground"].hide_render = bool(not far)
        O["rover"].hide_render = bool(t > 20.4)  # the TV camera sits on it, so it would cross the lens
        O["grid"].hide_render = bool(t < 6.2)
        for o in (O["duke"], O["dukeback"]):
            o.hide_render = bool(t < 6.9)
        s1 = sm((t - 6.9) / 0.6) * (1 - sm((t - 13.0) / 0.5))
        fa.hide_render = fb.hide_render = bool(s1 <= 0)
        if s1 > 0:
            pose((fa, fb), np.zeros(3), np.eye(3), s1)
        for i, o in enumerate(r1):
            gr = sm((t - 7.7 - 0.07 * i) / 0.6) * (1 - sm((t - 12.7) / 0.4))
            o.hide_render = bool(gr <= 0)
            o.data.bevel_factor_end = gr
        s2 = sm((t - 8.5) / 0.4) * (1 - sm((t - 12.9) / 0.4))
        ta.hide_render = tb.hide_render = bool(s2 <= 0)
        u = np.interp(t, [8.9, 11.0], [0, 1])
        cc, rr = ps(u), rs(u).as_matrix()
        if s2 > 0:
            pose((ta, tb), cc, rr, s2)
        for i, o in enumerate(r2):
            gr = sm((t - 11.1 - 0.05 * i) / 0.5) * (1 - sm((t - 12.7) / 0.4))
            o.hide_render = bool(gr <= 0)
            o.data.bevel_factor_end = gr
        tv = tvtime(t)
        h = height(tv) if t >= 13.7 else HJ + 0.0
        blend = sm((t - 13.1) / 0.6)
        h = h if t >= 13.7 else HJ * (1 - blend) + height(1.95) * blend
        for k in ("front", "back", "pack"):
            O[k].location = (0, 0, h - HJ)
        jump = 13.6 < t < 19.3
        for o in ruler + [bar]:
            o.hide_render = bool(not jump)
        bar.location = (0, 0, h)
        he = earth(tv)
        show = 13.9 < t < 19.3
        for o in holo:
            o.hide_render = bool(not show)
            o.location = Vector(W(shift)) + Vector((0, 0, he - HJ))
        ebar.hide_render = bool(not show)
        ebar.location = (0, 0, he)
        ti.image = bpy.data.images.load(
            str(CACHE) + "/tv_%03d.png" % int(np.clip(round(tv * 29.97), 0, 259)), check_existing=True
        )
        sc.render.filepath = name
        bpy.ops.render.render(write_still=True)
        LAB.append(
            dict(
                t=round(float(t), 4),
                h=h,
                he=he,
                tv=tv,
                u=float(u),
                photo=proj((0, 0, 0)),
                tvcam=proj(cc),
                young=proj((0.9, G0 - h - 2.0, 7.9)),
                earth=proj(np.array([0.9, G0 - he - 2.0, 7.9]) + shift),
                ruler=[proj((base[0], G0 - i * 0.1, base[2])) for i in range(7)],
                bar=proj(np.array([base[0], G0 - h, base[2]])),
                ebar=proj(np.array([0.9, G0 - he, 7.9]) + right * 2.0),
                gcta=proj(np.array([-2.75, -0.57, 14.1])),
                pts=[proj(q) for q in pts],
            )
        )
    json.dump(LAB, open(labels, "w"))


if __name__ == "__main__":
    # render.py start stop step
    first, stop, step = map(int, sys.argv[1:4])
    N = list(range(first, stop, step))
    (CACHE / "frames").mkdir(exist_ok=True)
    main(
        [i / FPS for i in N],
        [str(CACHE / "frames" / ("%04d.png" % i)) for i in N],
        CACHE / "frames" / ("labels_%04d.json" % first),
    )

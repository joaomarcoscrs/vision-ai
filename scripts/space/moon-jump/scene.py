"""Build the textured meshes of the 3D scene, in the photo camera's axes and in metres.

What comes from the pictures: depth of the ground, Young's front, the lander and the rover (Depth
Anything 3, tied to the solved camera geometry), the astronaut masks (RF-DETR) and every texture.
What is filled in by hand: object outlines, the hill crest, the ground hidden behind objects, Young's
closed back, a backpack box of published size and Duke as a rounded card.
"""

import json
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter
from scipy.spatial.transform import Rotation as R
import sources
import track

HERE = Path(__file__).parent
DATA = HERE / "data"


def build(CACHE):
    S = json.loads((CACHE / "solution.json").read_text())
    F1 = S["f1"]
    PP = np.array(S["pp"])
    C = np.array(S["C"])
    RT = R.from_rotvec(S["r"])
    src = cv2.imread(str(sources.PHOTO))
    HH, WW = src.shape[:2]
    DD = np.load(DATA / "depth.npz")
    H, W = DD["shape"]
    d = np.exp(DD["log_depth"] / 4096.0) * F1 * 1008 / 2369 / 300
    sky = np.unpackbits(DD["sky"], count=H * W).reshape(H, W) > 0
    MK = np.load(DATA / "masks.npz")
    photo_mask = np.unpackbits(MK["photo"]).reshape(1000, 1000) > 0
    duke_mask, young_mask = (np.unpackbits(MK[k_]).reshape(720, 972) > 0 for k_ in ("duke", "young"))
    q = WW / W
    v, u = np.mgrid[:H, :W]
    X = (u + 0.5) * q
    Y = (v + 0.5) * HH / H  # full-size photo pixels
    ray = np.stack([(X - PP[0]) / F1, (Y - PP[1]) / F1, np.ones_like(X)], -1)
    poly = lambda P: cv2.fillPoly(np.zeros((H, W), "u1"), [np.round(np.array(P) * [W / WW, H / HH]).astype("i4")], 1) > 0
    # --- depth: one monotone correction so the ground passes through the solved pole base and the rover wheels
    zmap = PchipInterpolator(
        np.log([0.5, 2.34, 6.49, 9.8, 13.2, 19.5, 34, 90]), np.log([0.56, 2.62, 7.26, 14.4, 20.5, 31, 56, 150])
    )
    Zr = np.exp(zmap(np.log(np.clip(d, 0.6, 85))))
    # --- masks
    man = np.zeros((HH, WW), "u1")
    man[480:1480, 1000:2000] = photo_mask
    man = cv2.resize(man, (W, H), interpolation=cv2.INTER_AREA) > 0
    pack = poly(
        [
            (1335, 980),
            (1335, 790),
            (1372, 760),
            (1372, 650),
            (1395, 625),
            (1443, 592),
            (1500, 630),
            (1500, 610),
            (1560, 640),
            (1570, 700),
            (1450, 960),
        ]
    ) & (d < 7.6)
    man = (man | pack) & (d < 8.6)
    n, L, st, _ = cv2.connectedComponentsWithStats(man.astype("u1"))
    man = L == 1 + st[1:, 4].argmax()
    flag = (
        poly([(764, 632), (1096, 612), (1100, 700), (1080, 760), (1075, 890), (1010, 898), (800, 914), (786, 912)])
        & (d < 9.5)
        & ~sky
    )
    pole = poly([(752, 632), (770, 632), (845, 1462), (826, 1462)])
    rover = poly(
        [
            (15, 1240),
            (20, 1200),
            (75, 1150),
            (95, 1110),
            (75, 1040),
            (90, 1010),
            (160, 990),
            (180, 1080),
            (232, 1080),
            (232, 1020),
            (250, 1020),
            (250, 1080),
            (300, 1085),
            (380, 1060),
            (385, 1020),
            (425, 1020),
            (420, 1080),
            (440, 1060),
            (437, 945),
            (462, 945),
            (465, 1060),
            (500, 1090),
            (480, 1150),
            (520, 1145),
            (600, 1160),
            (610, 1040),
            (655, 1040),
            (658, 960),
            (600, 940),
            (578, 915),
            (640, 905),
            (660, 905),
            (665, 855),
            (690, 855),
            (685, 905),
            (770, 915),
            (735, 940),
            (690, 955),
            (735, 1010),
            (730, 1040),
            (690, 1090),
            (690, 1140),
            (735, 1150),
            (740, 1170),
            (840, 1195),
            (745, 1205),
            (735, 1260),
            (690, 1290),
            (610, 1275),
            (580, 1310),
            (490, 1310),
            (440, 1270),
            (345, 1300),
            (260, 1310),
            (215, 1265),
            (190, 1310),
            (130, 1330),
            (70, 1320),
            (20, 1250),
        ]
    )
    hard = (
        poly(
            [
                (170, 1240),
                (20, 1230),
                (170, 930),
                (180, 860),
                (170, 700),
                (270, 430),
                (380, 330),
                (420, 330),
                (600, 420),
                (840, 360),
                (900, 420),
                (900, 900),
                (1130, 1195),
                (1080, 1195),
                (900, 950),
                (860, 1010),
                (930, 1130),
                (860, 1190),
                (700, 1260),
                (170, 1260),
            ]
        )
        & ~sky
        & (d > 9)
        & (d < 17)
    )
    uv_ = poly([(1240, 1010), (1330, 1010), (1330, 1180), (1240, 1180)]) & (d > 9) & (d < 16) & (Y < 1165)
    dil = lambda m, n: cv2.dilate(m.astype("u1"), np.ones((n, n))) > 0
    fg = dil(man, 9) | dil(flag | pole, 7) | dil(rover, 5) | dil(hard, 7)
    # --- background texture without the foreground (filled by hand rule: copy sideways, then inpaint)
    small = cv2.resize(src, (W, H), interpolation=cv2.INTER_AREA)
    bg = small.copy()
    CR = lambda x: np.interp(
        x, [0, 60, 330, 1130, 1300, 1650, 1900, 2100, 2339], [830, 826, 800, 788, 787, 800, 820, 848, 872]
    )  # hill crest in photo pixels, read by hand

    def borrow(x0, span, off):  # ground texture taken from the open plain on the right, aligned to the hill crest
        p = np.abs((X - x0 + span) % (2 * span) - span)
        xs = off + p
        t = np.clip((Y - CR(X)) / (1230 - CR(X)), 0, None)
        ys = np.where(Y < 1230, CR(xs) + t * (1230 - CR(xs)), Y)
        return cv2.remap(
            small,
            (xs / q - 0.5).astype("f4"),
            (ys * H / HH - 0.5).astype("f4"),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    mm = dil(man, 13)
    fill = borrow(1290, 400, 1690)
    bg[mm] = fill[mm]
    ero = lambda m, n: cv2.erode(m.astype("u1"), np.ones((n, n))) > 0
    clear = poly(
        [
            (0, 1175),
            (60, 1010),
            (165, 880),
            (150, 560),
            (260, 300),
            (850, 300),
            (850, 800),
            (930, 850),
            (1150, 1205),
            (1040, 1225),
            (905, 1165),
            (800, 1235),
            (0, 1235),
        ]
    ) & (Y > CR(X) - 40) | poly([(1232, 1000), (1336, 1000), (1336, 1182), (1232, 1182)])
    rest = (ero(rover, 7) | clear | dil(flag | pole, 7)) & ~mm
    f2 = borrow(0, 560, 1720)
    soft = (
        cv2.GaussianBlur(borrow(0, 560, 1720), (0, 0), 22) * 0.94 + (f2.astype("f4") - cv2.GaussianBlur(f2, (0, 0), 22)) * 0.45
    )
    soft = soft.clip(0, 255)  # plain grey: this ground was hidden from the photo
    wz = cv2.GaussianBlur((ero(rover, 7) | clear).astype("f4"), (0, 0), 2.5)[..., None]
    wz = np.where((ero(rover, 7) | clear)[..., None], np.minimum(1, wz * 1.6 - 0.3).clip(0, 1), 0)
    bg = np.where(rest[..., None], f2, bg)
    bg = (bg * (1 - wz) + soft * wz).astype("u1")
    tex_ = mm | rest
    BG = cv2.resize(bg, (WW, HH), interpolation=cv2.INTER_CUBIC)
    big = cv2.resize(cv2.GaussianBlur(dil(tex_, 3).astype("f4"), (5, 5), 0), (WW, HH))[..., None]
    BG = (BG * big + src * (1 - big)).astype("u1")
    cv2.imwrite(str(CACHE / "bg.png"), BG)
    cv2.imwrite(str(CACHE / "photo.png"), src)
    Zg = Zr.copy()
    bad = fg | sky | uv_ | clear
    for r in range(H):
        b = bad[r]
        ok = ~b
        if ok.sum() > 40:
            Zg[r, b] = 1 / np.interp(np.where(b)[0], np.where(ok)[0], 1 / Zr[r, ok])
    np.array([np.where(~sky[:, c] & ~fg[:, c])[0].min() if (~sky[:, c] & ~fg[:, c]).any() else H for c in range(W)])
    np.arange(W)
    ~dil(fg, 1)[430:470].any(0) & (X[0] > 1100)
    Zg = gaussian_filter(Zg, 1.2)
    line = CR(X[0])
    skyb = Y < line[None] + 3

    def grid(mask, Z, step=1, cut=0.035, uv=None):
        """triangles between valid neighbours; long depth jumps are cut"""
        P = (ray * Z[..., None])[::step, ::step]
        M = mask[::step, ::step]
        z = Z[::step, ::step]
        h, w = z.shape
        idx = -np.ones((h, w), "i4")
        idx[M] = np.arange(M.sum())
        a, b, c, e = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
        za = np.stack([z[:-1, :-1], z[:-1, 1:], z[1:, 1:], z[1:, :-1]])
        ok = (np.minimum.reduce([a, b, c, e]) >= 0) & ((za.max(0) - za.min(0)) / za.min(0) < cut * step)
        T = np.stack([a[ok], e[ok], c[ok], b[ok]], 1)
        t = np.stack([X / WW, 1 - Y / HH], -1)[::step, ::step][M] if uv is None else uv[::step, ::step][M]
        return P[M].astype("f4"), T.astype("i4"), t.astype("f4")

    out = {}

    def add(n, m):
        out[n + "_v"], out[n + "_f"], out[n + "_t"] = m

    add("ground", grid(~skyb, Zg, 1, 0.2))
    Zh = cv2.medianBlur(Zr.astype("f4"), 5)
    Zh = np.where(hard, 20 + 0.35 * (Zh - 20), Zh)
    add("lander", grid((hard & ~dil(rover, 3) & ~dil(flag | pole, 3)) | uv_, Zh, 1, 0.05))
    base = 14.55 - (X - 102) * 0.00088
    rel = cv2.medianBlur(d.astype("f4"), 5)
    med = gaussian_filter(np.where(rover, rel, 0), 30) / np.maximum(gaussian_filter(rover.astype(float), 30), 1e-3)
    far = poly([(215, 1200), (345, 1210), (345, 1300), (260, 1310), (215, 1265)]) | poly(
        [(605, 1180), (740, 1180), (735, 1260), (690, 1290), (605, 1275)]
    )
    Zv = base + np.clip((rel - med) * 0.6, -0.35, 0.35) + gaussian_filter(far.astype(float), 2) * 1.5
    add("rover", grid(rover & ~dil(pole, 3), Zv, 1, 0.2))
    # flag: ruled surface between the solved pole and the solved fly corner
    T, B, Fl = map(np.array, (S["top"], S["base"], S["fly"]))
    tt = np.clip((Y - 637) / (1459 - 637), 0, 1)
    zp = T[2] + (B[2] - T[2]) * tt
    xp = 761 + (834 - 761) * tt
    s = np.clip((X - xp) / (1094 - 761), 0, 1.05)
    cv2.GaussianBlur(cv2.cvtColor(small, 6).astype("f4"), (0, 0), 4)
    Zf = zp + (Fl[2] - T[2]) * s + 0.05 * np.sin(s * 9 + tt * 5) * s
    add("flag", grid(flag, Zf, 1, 0.2))
    # TV frame on the back
    FR = track.frames(sources.CLIP)
    for i_, f_ in enumerate(FR):
        cv2.imwrite(str(CACHE / ("tv_%03d.png" % i_)), f_[3:234, 14:338])

    def tvproj(P):
        k = RT.apply(P - C)
        return np.c_[S["f"] / S["aspect"] * k[:, 0] / k[:, 2] + 176, S["f"] * k[:, 1] / k[:, 2] + 120], k[:, 2]

    mk = (duke_mask, young_mask)
    UP = 6

    def clean(fr, mask3):  # keep the masked person, extend his colours outwards so edges never sample the sky
        big = cv2.resize(fr, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
        M = np.zeros((240 * 3, 352 * 3), "u1")
        M[:, 42 : 42 + 972] = mask3
        M = cv2.resize(M, (352 * UP, 240 * UP), interpolation=0) > 0
        M = cv2.erode(M.astype("u1"), np.ones((9, 9))) > 0
        i = edt(~M, return_distances=False, return_indices=True)
        o = big[i[0], i[1]]
        g = cv2.GaussianBlur(o, (0, 0), 1.2)
        return g

    av = np.mean([FR[k].astype("f4") for k in (95, 96, 97)], 0).astype("u1")
    yb = clean(av, mk[1])
    lab = cv2.cvtColor(yb, cv2.COLOR_BGR2LAB).astype("f4")
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 0.35
    lab[..., 0] = np.clip((lab[..., 0] - 30) * 1.12, 0, 250)
    cv2.imwrite(str(CACHE / "young_tv.png"), cv2.cvtColor(lab.clip(0, 255).astype("u1"), cv2.COLOR_LAB2BGR))
    # Young: front from the depth model, back closed by hand from his silhouette, on a finer grid
    x0, x1, y0, y1 = 1270, 1680, 570, 1310
    g = 1.25
    yy, xx = np.mgrid[y0:y1:g, x0:x1:g]
    mp = (xx / q - 0.5).astype("f4"), (yy * H / HH - 0.5).astype("f4")
    up = lambda a_: cv2.remap(a_.astype("f4"), *mp, cv2.INTER_LINEAR)
    full = np.zeros((HH, WW), "f4")
    full[480:1480, 1000:2000] = photo_mask
    cv2.fillPoly(
        full,
        [
            np.array(
                [
                    (1352, 955),
                    (1347, 790),
                    (1378, 760),
                    (1374, 655),
                    (1392, 628),
                    (1405, 622),
                    (1443, 592),
                    (1478, 622),
                    (1493, 610),
                    (1503, 628),
                    (1540, 628),
                    (1560, 650),
                    (1572, 745),
                    (1500, 960),
                ]
            )
        ],
        1,
    )
    Mf = gaussian_filter(cv2.remap(full, xx.astype("f4"), yy.astype("f4"), cv2.INTER_LINEAR), 3) > 0.5
    Lb = cv2.connectedComponentsWithStats(Mf.astype("u1"))
    Mf = Lb[1] == 1 + Lb[2][1:, 4].argmax()
    i0 = edt(~ero(man, 3), return_distances=False, return_indices=True)
    rel = gaussian_filter((d - 6.65)[i0[0], i0[1]], 1.5)
    rel = up(0.36 * np.tanh(rel * 1.17 / 0.36))
    rel = gaussian_filter(np.where(Mf, rel, 0), 2) / np.maximum(gaussian_filter(Mf.astype(float), 2), 1e-3)
    boots = 0.5 * (S["bootR"][2] + S["bootL"][2])
    zmid = boots - 0.12
    e_ = edt(Mf) * g / F1 * zmid
    rad = gaussian_filter(np.where(yy > 1010, 0.15, 0.24), 10)
    th = np.sqrt(np.clip(1 - (1 - np.clip(e_ / rad, 0, 1)) ** 2, 0, 1))
    th = np.where(Mf, gaussian_filter(th, 2.5), 0)
    pk = gaussian_filter(((xx > 1345) & (xx < 1570) & (yy > 600) & (yy < 965) & (edt(Mf) > 14)).astype(float), 6)
    deep = gaussian_filter(np.where(yy > 1010, 0.24, 0.32), 12) + pk * 0.02
    Fz = zmid + rel + (1 - th) * 0.12
    Bz = Fz + th * deep

    def surf(Zs):
        P = np.stack([(xx - PP[0]) / F1, (yy - PP[1]) / F1, np.ones_like(xx)], -1) * Zs[..., None]
        idx = -np.ones(Mf.shape, "i4")
        idx[Mf] = np.arange(Mf.sum())
        a_, b_, c__, e__ = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
        k = np.minimum.reduce([a_, b_, c__, e__]) >= 0
        return P[Mf].astype("f4"), np.stack([a_[k], e__[k], c__[k], b_[k]], 1)

    fv, ff = surf(Fz)
    bv, bf = surf(Bz)
    uvb = np.c_[(xx[Mf] - x0) / (x1 - x0), 1 - (yy[Mf] - y0) / (y1 - y0)].astype("f4")
    out["front_v"], out["front_f"], out["front_t"] = fv, ff, np.c_[xx[Mf] / WW, 1 - yy[Mf] / HH].astype("f4")
    out["back_v"], out["back_f"], out["back_t"] = bv, bf[:, ::-1], uvb
    inn = edt(full > 0.5) > 13
    i = edt(~inn[y0 - 20 : y1 + 20, x0 - 20 : x1 + 20], return_distances=False, return_indices=True)
    cr = src[y0 - 20 : y1 + 20, x0 - 20 : x1 + 20]
    cv2.imwrite(str(CACHE / "young_front.png"), cr[i[0], i[1]])
    out["front_t"] = np.c_[(xx[Mf] - x0 + 20 + 0.5) / cr.shape[1], 1 - (yy[Mf] - y0 + 20 + 0.5) / cr.shape[0]].astype("f4")

    # backpack: a hand-made rounded box with the published size (26 x 18 x 10 in, plus the oxygen pack on top), placed and painted from the TV frame
    def box(cx, cy, w, h, d_, zc, yaw, n=26, r=0.045):
        V = []
        Fc = []
        for ax, sg_ in ((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)):
            a_, b_ = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
            P = np.zeros((n, n, 3))
            P[..., ax] = sg_
            P[..., (ax + 1) % 3] = a_
            P[..., (ax + 2) % 3] = b_
            o0 = len(V) * n * n
            V.append(P.reshape(-1, 3))
            k = np.arange(n * n).reshape(n, n) + o0
            Q = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
            Fc.append(Q)
        V = np.concatenate(V) * [w / 2, h / 2, d_ / 2]
        core = np.clip(V, -np.array([w / 2, h / 2, d_ / 2]) + r, np.array([w / 2, h / 2, d_ / 2]) - r)
        e = V - core
        V = core + e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6) * r
        return V @ R.from_euler("y", yaw, degrees=True).as_matrix().T + [cx, cy, zc], np.concatenate(Fc)

    def tvpoint(x, y, z):
        r_ = RT.inv().apply([(x - 176) * S["aspect"] / S["f"], (y - 120) / S["f"], 1.0])
        return C + r_ * (z - C[2]) / r_[2]

    c1 = tvpoint(96.5, 62, zmid + 0.50)
    c2 = tvpoint(98.5, 29, zmid + 0.47)
    b1 = box(*c1[:2], 0.47, 0.66, 0.26, zmid + 0.50, -14)
    b2 = box(*c2[:2], 0.46, 0.27, 0.20, zmid + 0.47, -14)
    pv = np.r_[b1[0], b2[0]]
    pf = np.r_[b1[1], b2[1] + len(b1[0])]
    pp_, _ = tvproj(pv)
    out["pack_v"], out["pack_f"], out["pack_t"] = pv.astype("f4"), pf, np.c_[pp_[:, 0] / 352, 1 - pp_[:, 1] / 240].astype("f4")
    # back colours: the TV frame where the TV camera saw him, his own blurred suit colour elsewhere
    p, _ = tvproj(bv)
    tvim = cv2.imread(str(CACHE / "young_tv.png")).astype("f4")
    M3 = np.zeros((720, 1056), "f4")
    M3[:, 42:1014] = mk[1]
    M3 = cv2.GaussianBlur(cv2.erode(M3, np.ones((7, 7))), (0, 0), 4)
    PX = np.zeros(Mf.shape + (2,), "f4")
    PX[Mf] = p
    tvc = cv2.remap(tvim, PX[..., 0] * UP, PX[..., 1] * UP, cv2.INTER_LINEAR)
    wt = np.where(Mf, cv2.remap(M3, PX[..., 0] * 3, PX[..., 1] * 3, cv2.INTER_LINEAR), 0)[..., None]
    ph = cv2.remap(src, xx.astype("f4"), yy.astype("f4"), cv2.INTER_LINEAR).astype("f4")
    w2 = cv2.GaussianBlur(Mf.astype("f4"), (0, 0), 9)[..., None]
    suit = cv2.GaussianBlur(ph * Mf[..., None], (0, 0), 9) / np.maximum(w2, 1e-3)
    gsu = suit.mean(-1, keepdims=True)
    suit = (gsu * 0.85 + suit * 0.15) * np.where(yy > 1080, 0.9, 0.8)[..., None]
    tx = suit * (1 - wt) + tvc * wt
    i = edt(~Mf, return_distances=False, return_indices=True)
    tx = tx[i[0], i[1]]
    cv2.imwrite(
        str(CACHE / "young_back.png"), cv2.resize(tx.clip(0, 255).astype("u1"), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    )
    # TV-side ground and Duke
    med = np.median(FR[80:240], 0).astype("u1")
    dk = np.zeros((720, 1056), "u1")
    dk[:, 42:1014] = mk[0]
    dkb = clean(med, cv2.erode(mk[0].astype("u1"), np.ones((7, 7))) > 0)
    dkb = cv2.addWeighted(dkb, 0.45, cv2.cvtColor(cv2.cvtColor(dkb, 6), 8), 0.55, 0)
    cv2.imwrite(str(CACHE / "duke_tv.png"), dkb)
    sm3 = np.unpackbits(MK["clip"], axis=-1, count=972) > 0
    hole = np.zeros((720, 1056), "u1")
    hole[:, 42:1014] = mk[0] | (sm3[80:240].mean(0) > 0.02)
    hole = dil(hole, 31)
    hole[: 3 * 184, 3 * 241 : 3 * 257] = True
    t3 = cv2.resize(med, (1056, 720), interpolation=cv2.INTER_CUBIC).astype("f4")
    g3 = cv2.cvtColor(t3.astype("u1"), 6).astype("f4")
    xs_ = np.arange(1056)
    for r in range(3 * 86, 720):
        b_ = hole[r] > 0
        b_[: 3 * 17] = b_[3 * 335 :] = True
        k_ = ~b_
        g3[r, b_] = np.interp(xs_[b_], xs_[k_], cv2.GaussianBlur(g3[r : r + 1], (0, 0), 6)[0][k_])
    g3 += np.where(hole > 0, np.random.default_rng(1).normal(0, 5, g3.shape), 0)
    gd = g3[3 * 110 : 3 * 232, 3 * 20 : 3 * 330]
    ref = cv2.cvtColor(small, 6)[560:760, 300:900]
    gr = np.clip((g3 - gd.mean()) / gd.std() * ref.std() * 0.75 + ref.mean(), 0, 255)
    tone = np.array([1.03, 1.0, 0.95])
    cv2.imwrite(str(CACHE / "ground_tv.png"), np.clip(gr[..., None] * tone, 0, 255).astype("u1"))
    vs = np.arange(86, 233, 0.5)
    us = np.arange(18, 334, 0.5)
    dep = 1 / np.interp(
        vs, [89, 100, 115, 130, 140, 148, 155, 181, 187, 237], 1 / np.array([95, 75, 55, 40, 29, 19.5, 14.1, 6.55, 5.87, 3.05])
    )
    UU, VV = np.meshgrid(us, vs)
    ZZ = np.repeat(dep[:, None], len(us), 1)
    crest = np.interp(us, [16, 60, 120, 200, 250, 336], [103, 97, 94, 93, 91, 87.0])
    Q_ = np.stack([(UU - 176) * S["aspect"] / S["f"] * ZZ, (VV - 120) / S["f"] * ZZ, ZZ], -1)
    Pw = RT.inv().apply(Q_.reshape(-1, 3)) + C
    pz = Pw[:, 2]
    px = Pw[:, 0] / np.maximum(pz, 1e-3) * F1 + PP[0]
    py = Pw[:, 1] / np.maximum(pz, 1e-3) * F1 + PP[1]
    inside = (pz > 3.6) & (px > 220) & (px < WW - 220) & (py < HH - 330)
    over = (pz > 2.3) & (px > -60) & (px < WW + 60)
    Pw[:, 1] += np.where(over, 0.05, 0)
    ok = (VV > crest[None]).ravel() & ~inside
    idx = -np.ones(ok.size, "i4")
    idx[ok] = np.arange(ok.sum())
    idx = idx.reshape(UU.shape)
    a, b, c_, e = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    k = np.minimum.reduce([a, b, c_, e]) >= 0
    out["tvground_v"], out["tvground_f"], out["tvground_t"] = (
        Pw[ok].astype("f4"),
        np.stack([a[k], e[k], c_[k], b[k]], 1),
        np.c_[(UU.ravel()[ok] + 0.5) / 352, 1 - (VV.ravel()[ok] + 0.5) / 240].astype("f4"),
    )
    # Duke: a rounded card facing the TV camera
    DM = gaussian_filter(cv2.resize(dk.astype("f4"), None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR), 4)[::2, ::2]
    M = DM > 0.5
    feet = np.array(S["duke"])
    zc = RT.apply(feet - C)[2]
    r_ = 0.2
    th = np.sqrt(np.clip(1 - (1 - np.clip(edt(M) / 3 * zc / S["f"] / r_, 0, 1)) ** 2, 0, 1)) * r_
    th = np.where(M, gaussian_filter(th, 2), 0)
    VV2, UU2 = np.mgrid[: M.shape[0], : M.shape[1]] / 3.0
    idx = -np.ones(M.shape, "i4")
    idx[M] = np.arange(M.sum())
    a, b, c_, e = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    k = np.minimum.reduce([a, b, c_, e]) >= 0
    for n, sg_ in (("duke", -1), ("dukeback", 1)):
        z = zc + sg_ * th[M]
        P = np.stack([(UU2[M] - 176) * S["aspect"] / S["f"] * z, (VV2[M] - 120) / S["f"] * z, z], 1)
        f = np.stack([a[k], e[k], c_[k], b[k]], 1)
        out[n + "_v"], out[n + "_f"], out[n + "_t"] = (
            (RT.inv().apply(P) + C).astype("f4"),
            f,
            np.c_[UU2[M] / 352, 1 - VV2[M] / 240].astype("f4"),
        )
    # height model of the ground for the wire floor
    G = []
    sel = ~bad & ~skyb & (Zg < 30)
    G = (ray * Zg[..., None])[sel][::37]
    G = np.r_[G, Pw[ok & (Pw[:, 2] > -15) & (np.abs(Pw[:, 0]) < 14)][::9]]
    out["groundpts"] = G.astype("f4")
    sm = np.array(
        [
            [
                small[int(yy_ * H / HH), int((761 + (834 - 761) * (yy_ - 637) / 822) * W / WW)]
                for yy_ in np.linspace(645, 1455, 40)
            ]
        ]
    )[0]
    out["pole_rgb"] = sm[:, ::-1] / 255.0
    np.savez(CACHE / "scene.npz", **out)

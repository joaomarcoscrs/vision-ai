"""Recover the broadcast camera in every frame, then place the people and the ball on the pitch.

Needs local/clip.mp4 and local/detections.npz from models.py. Writes local/camera.npz, people.npy and ball.npy.
"""

from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.sparse import coo_matrix

from pitch import CX, CY, ground, project, rotation

LOCAL = Path(__file__).parent / "local"
W, H = 1080, 1348
PERSON, BALL = 1, 37  # COCO classes
MARKED = 340  # a frame where the goal is in the picture. These nine points were marked by hand
MARKS = [
    ((0, 34, 0), (-8, 318)), ((0, 20.16, 0), (150, 497)), ((0, 9.16, 0), (372, 714)), ((0, 3.66, 0), (492, 852)), ((0, -3.66, 0), (710, 1082)),
    ((0, -9.16, 0), (928, 1300)), ((0, 3.66, 2.44), (492, 432)), ((0, -3.66, 2.44), (710, 603)), ((0, 3.66, 1.22), (494, 645)),
]  # fmt: skip
STEP = [0.01, 0.01, 0.003, 200.0]  # typical changes of pan, tilt, roll and focal length
PAD = 40


def paint():
    """Points along the painted lines and the goal frame. Each line is followed at its middle."""
    s, a = np.linspace, np.linspace(-0.93, 0.93, 60)
    arc = np.stack([11 + 9.09 * np.cos(a), 9.09 * np.sin(a), 0 * a], 1)
    return {
        "touchline": s((-3, 33.94, 0), (60, 33.94, 0), 260), "area": s((16.44, -20, 0), (16.44, 20, 0), 200), "goal line": s((0.06, -30, 0), (0.06, 33.9, 0), 260),
        "area side": s((0.1, 20.1, 0), (16.4, 20.1, 0), 80), "small side": s((0.1, 9.1, 0), (5.4, 9.1, 0), 40), "small front": s((5.44, -9.1, 0), (5.44, 9.1, 0), 80),
        "small near": s((0.1, -9.1, 0), (5.4, -9.1, 0), 40), "arc": arc[arc[:, 0] > 16.5], "near post": s((0.06, -3.66, 0.1), (0.06, -3.66, 2.3), 40),
        "far post": s((0.06, 3.66, 0.1), (0.06, 3.66, 2.3), 40), "bar": s((0.06, -3.6, 2.44), (0.06, 3.6, 2.44), 60),
    }  # fmt: skip


def unit(v):
    return v / np.maximum(np.hypot(*v.T), 1e-6)[:, None]


def across(v):
    return np.stack([-v[:, 1], v[:, 0]], 1)


def find_lines(picture, people, centre, view, reach, rng):
    """Search across each predicted line for the bright ridge of paint. Returns (line, pitch point, pixel, normal)."""
    bright, found = cv2.GaussianBlur(picture.min(2).astype("f4"), (0, 0), 1.2), []
    for name, line in paint().items():
        if (((line - centre) @ rotation(*view[:3]).T)[:, 2] < 5).any():
            continue
        u = project(line, centre, view)
        normal, along = across(unit(np.gradient(u, axis=0))), np.r_[0, np.cumsum(np.hypot(*np.diff(u, axis=0).T))]
        probe = np.arange(0, along[-1], 14.0)
        pick = lambda v: np.stack([np.interp(probe, along, c) for c in v.T], 1)
        u, spot, normal = pick(u), pick(line), pick(normal)
        ok = (u[:, 0] > 6) & (u[:, 0] < W - 7) & (u[:, 1] > 6) & (u[:, 1] < H - 7)
        u, spot, normal = u[ok], spot[ok], normal[ok]
        if len(u) < 5:
            continue
        a = np.arange(-reach - PAD, reach + PAD + 1)
        p = (u[:, None] + a[None, :, None] * normal[:, None]).astype("f4")
        strip = cv2.remap(bright, p[..., 0], p[..., 1], 1, borderMode=cv2.BORDER_REPLICATE)
        hidden = cv2.remap(people, p[..., 0], p[..., 1], 0, borderValue=255)
        half = int(np.clip(0.036 * view[3] / np.linalg.norm(spot.mean(0) - centre), 3, 12))
        box = np.ones(2 * half + 1) / (2 * half + 1)
        for r in range(len(u)):
            level = np.convolve(strip[r], box, "same")
            score = (level - np.maximum(np.roll(level, 2 * half + 4), np.roll(level, -2 * half - 4)))[PAD:-PAD]
            j = int(score.argmax())
            if score[j] <= 22 or not 0 < j < len(score) - 1 or hidden[r, PAD + j - min(5, j) : PAD + j + 6].any():
                continue
            ridge = strip[r, PAD + j - half - 2 : PAD + j + half + 3]
            w = np.clip(ridge - np.percentile(ridge, 10), 0, None)
            shift = (w * np.arange(-half - 2, half + 3)[: len(ridge)]).sum() / max(w.sum(), 1e-6)
            found.append((name, spot[r], u[r] + (a[PAD + j] + shift) * normal[r], normal[r]))
    keep = []  # along one line the misses must follow a straight trend, or the ridge was something else
    for name in dict.fromkeys(o[0] for o in found):
        o = [x for x in found if x[0] == name]
        if len(o) < 6:
            continue
        miss, s, best = misses(o, centre, view), np.arange(len(o)) / len(o), None
        for _ in range(60):
            i, j = rng.choice(len(o), 2, False)
            if abs(s[i] - s[j]) < 0.15:
                continue
            slope = (miss[i] - miss[j]) / (s[i] - s[j])
            fits = np.abs(miss - miss[i] - slope * (s - s[i])) < 2.5
            best = fits if best is None or fits.sum() > best.sum() else best
        if best is not None and best.sum() >= max(6, 0.35 * len(o)):
            keep += [x for x, good in zip(o, best) if good]
    return keep


def misses(found, centre, view):
    if not found:
        return np.zeros(0)
    spot, pixel, normal = (np.array([o[k] for o in found]) for k in (1, 2, 3))
    return ((project(spot, centre, view) - pixel) * normal).sum(1)


def background(a, b, people_a, people_b):
    """Follow points of the still background from one frame to the next, ignoring people and the ball."""
    p = cv2.goodFeaturesToTrack(a, 900, 0.004, 9, mask=255 - people_a)
    if p is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    how = dict(winSize=(31, 31), maxLevel=5, criteria=(3, 40, 0.01))
    q, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **how)
    back, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **how)
    ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((back - p).reshape(-1, 2), axis=1) < 0.7)
    p, q = p.reshape(-1, 2)[ok], q.reshape(-1, 2)[ok]
    x = q.round().astype(int)
    ok = (x[:, 0] > 3) & (x[:, 0] < W - 4) & (x[:, 1] > 3) & (x[:, 1] < H - 4)
    p, q, x = p[ok], q[ok], x[ok]
    ok = people_b[x[:, 1], x[:, 0]] == 0
    p, q = p[ok], q[ok]
    if len(p) < 8:
        return p, q
    ok = cv2.findHomography(p, q, cv2.RANSAC, 2.0)[1]
    return (p[:0], q[:0]) if ok is None else (p[ok.ravel() == 1], q[ok.ravel() == 1])


def carry(p, before, after):
    """Move pixels from one view to another. The camera turns and zooms but stays in place."""
    d = (
        np.stack([(p[:, 0] - CX) / before[3], (p[:, 1] - CY) / before[3], np.ones(len(p))], 1)
        @ rotation(*before[:3])
        @ rotation(*after[:3]).T
    )
    return np.stack([after[3] * d[:, 0] / d[:, 2] + CX, after[3] * d[:, 1] / d[:, 2] + CY], 1)


def nudge(view, found, centre, previous):
    def cost(q):
        r = [misses(found, centre, q), [(q[2] - np.radians(0.2)) * 2000]]
        if previous is not None and len(previous[1]):
            r.append((carry(previous[1], previous[0], q) - previous[2]).ravel() * np.sqrt(60 / len(previous[1])))
        return np.concatenate(r)

    return least_squares(cost, view, x_scale=STEP, loss="soft_l1", f_scale=1.5).x


def first_view():
    spot, pixel = (np.array([m[k] for m in MARKS], float) for k in (0, 1))
    cost = lambda v: (project(spot, v[:3], [*v[3:6], v[6] * 1000]) - pixel).ravel()
    v = least_squares(cost, [-10, -45, 14, 0.2, 0.3, 0, 6], x_scale=[5, 5, 3, 0.1, 0.1, 0.02, 1], loss="soft_l1", f_scale=3).x
    return v[:3], np.r_[v[3:6], v[6] * 1000]


def follow(pictures, people):
    """Go outwards from the marked frame. The background predicts each view and the paint corrects it."""
    rng, grey, n = np.random.default_rng(0), [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in pictures], len(pictures)
    centre, start = first_view()
    views, found, moves = np.zeros((n, 4)), {}, {}
    for order in (range(MARKED, -1, -1), range(MARKED, n)):
        last, view = None, start
        for i in order:
            previous = None
            if last is not None:
                p, q = moves[last, i] = background(grey[last], grey[i], people[last], people[i])
                previous = (views[last], p, q)
                view = nudge(views[last], [], centre, previous) if len(p) >= 8 else 2 * views[last] - views[2 * last - i]
            for k in range(3):
                found[i] = find_lines(pictures[i], people[i], centre, view, (22 if last is None else 14) if k == 0 else 8, rng)
                view = nudge(view, found[i], centre, previous)
            views[i], last = view, i
    return centre, views, found, moves


def polish(centre, views, found, moves):
    """Solve every view and the one camera position together."""
    n, rng = len(views), np.random.default_rng(0)
    obs = [(i, *o) for i in range(n) for o in found[i]]
    frame, name = np.array([o[0] for o in obs]), np.array([o[1] for o in obs])
    spot, pixel, normal = (np.array([o[k] for o in obs]) for k in (2, 3, 4))
    a, b, p, q = [], [], [], []
    for (i, j), (x, y) in moves.items():
        if len(x) >= 8:
            s = rng.choice(len(x), min(40, len(x)), False)
            a, b, p, q = a + [i] * len(s), b + [j] * len(s), [*p, x[s]], [*q, y[s]]
    a, b, p, q = np.array(a), np.array(b), np.concatenate(p), np.concatenate(q)
    unpack = lambda v: v[4:].reshape(-1, 4) * [1, 1, 1, 1000]

    def errors(v):
        view = unpack(v)
        turn = np.stack([rotation(*w[:3]) for w in view])
        x = spot + (name == "touchline")[:, None] * [0, v[3], 0]  # pitches differ a little in width
        z = np.einsum("nij,nj->ni", turn[frame], x - v[:3])
        line = ((view[frame, 3][:, None] * z[:, :2] / z[:, 2:] + [CX, CY] - pixel) * normal).sum(1)
        d = np.concatenate([(p - [CX, CY]) / view[a, 3][:, None], np.ones((len(p), 1))], 1)
        e = np.einsum("nij,nj->ni", turn[b], np.einsum("nji,nj->ni", turn[a], d))
        return line, (view[b, 3][:, None] * e[:, :2] / e[:, 2:] + [CX, CY] - q).ravel()

    def cost(v):
        line, move = errors(v)
        roll = unpack(v)[:, 2]
        return np.concatenate([line, move * 0.5, (roll - roll.mean()) * 1500, [v[3] * 4]])

    rows, cols, nl, nm = [], [], len(spot), len(p)
    add = lambda r, c: (rows.append(r), cols.append(np.broadcast_to(c, np.shape(r))))
    for c in range(4):
        add(np.arange(nl), c), add(np.arange(nl), 4 + 4 * frame + c)
        for k in (0, 1):
            add(nl + 2 * np.arange(nm) + k, 4 + 4 * a + c), add(nl + 2 * np.arange(nm) + k, 4 + 4 * b + c)
    end = nl + 2 * nm
    add(end + np.arange(n), 4 + 4 * np.arange(n) + 2), add(np.array([end + n]), 3)
    r, c = np.concatenate(rows), np.concatenate(cols)
    pattern = coo_matrix((np.ones(len(r)), (r, c)), shape=(end + n + 1, 4 + 4 * n))
    start = np.r_[centre, 0, (views / [1, 1, 1, 1000]).ravel()]
    scale = np.r_[1, 1, 1, 0.1, np.tile([0.01, 0.01, 0.003, 0.2], n)]
    s = least_squares(cost, start, jac_sparsity=pattern, x_scale=scale, loss="soft_l1", max_nfev=25).x
    line, move = errors(s)
    print(
        f"camera at {s[:3].round(2)} m, lines miss by {np.median(np.abs(line)):.2f} px, background by {np.median(np.abs(move)):.2f} px"
    )
    return s[:3], unpack(s)


def overlap(a, b):
    w = np.clip(min(a[2], b[2]) - max(a[0], b[0]), 0, None) * np.clip(min(a[3], b[3]) - max(a[1], b[1]), 0, None)
    return w / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w)


def link(boxes, centre, views):
    """Join the detections into people. Rows are person, frame, detection."""
    alive, rows, new = {}, [], 0
    for i, (box, sure, kind) in enumerate(boxes):
        seen = []
        for j, b in enumerate(box):
            foot = ground([[(b[0] + b[2]) / 2, b[3]]], centre, views[i])[0]
            outside = b[3] < H - 8 and (foot[1] > 33.5 or foot[0] < -8)
            if kind[j] == PERSON and sure[j] >= 0.5 and b[3] - b[1] >= 60 and not outside:
                seen.append((j, b))
        ids, used = list(alive), set()
        moved = [carry(alive[t][0].reshape(2, 2), views[alive[t][1]], views[i]).ravel() for t in ids]
        if ids and seen:
            cost = np.array([[1 - overlap(m, b) for _, b in seen] for m in moved])
            for x, y in zip(*linear_sum_assignment(cost)):
                if cost[x, y] < 0.75:
                    alive[ids[x]] = (seen[y][1], i)
                    rows.append((ids[x], i, seen[y][0]))
                    used.add(y)
        for y in set(range(len(seen))) - used:
            alive[new] = (seen[y][1], i)
            rows.append((new, i, seen[y][0]))
            new += 1
        alive = {t: v for t, v in alive.items() if i - v[1] < 12}
    return np.array(rows)


def roll(boxes, centre, views):
    """The surest ball in each frame, on the grass: x, y, confidence, width and height in pixels."""
    out = np.full((len(boxes), 5), np.nan)
    for i, (box, sure, kind) in enumerate(boxes):
        k = np.flatnonzero(kind == BALL)
        if len(k):
            b = box[k[sure[k].argmax()]]
            out[i] = *ground([(b[:2] + b[2:]) / 2], centre, views[i], 0.11)[0][:2], sure[k].max(), b[2] - b[0], b[3] - b[1]
    return out


def main():
    video, pictures = cv2.VideoCapture(str(LOCAL / "clip.mp4")), []
    while (r := video.read())[0]:
        pictures.append(r[1])
    d = np.load(LOCAL / "detections.npz")
    boxes = [(d[f"b{i}"], d[f"c{i}"], d[f"k{i}"]) for i in range(len(pictures))]
    people = []
    for box, sure, kind in boxes:
        m = np.zeros((H, W), "u1")
        for b in box[np.isin(kind, (PERSON, BALL)) & (sure > 0.35)].astype(int):
            m[max(0, b[1] - 14) : b[3] + 14, max(0, b[0] - 14) : b[2] + 14] = 255
        people.append(m)
    centre, views = polish(*follow(pictures, people))
    np.savez(LOCAL / "camera.npz", Q=views, C=centre)
    np.save(LOCAL / "people.npy", link(boxes, centre, views))
    np.save(LOCAL / "ball.npy", roll(boxes, centre, views))


if __name__ == "__main__":
    main()

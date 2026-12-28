"""A single still of the fitted SAM 3D Body surface on the registered court."""

import cv2
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from broadcast import AQUA, GREY, H, INK, W, badge, court, label, masthead, tint
from geometry import B, V, cam, f, foc, keys, outlines, world
from graphics import coords, projection


def surface(points, faces, normals, canvas):
    """Interpolate depth and normals at covered pixels in bounded batches."""
    h, w = canvas.shape[:2]
    zbuf = np.full((h, w), np.inf, np.float32)
    triangles = np.float32(points[faces])
    lo = np.maximum(np.ceil(triangles[:, :, :2].min(1)).astype(int), 0)
    hi = np.minimum(np.floor(triangles[:, :, :2].max(1)).astype(int), [w - 1, h - 1])
    size = (hi - lo + 1).clip(min=0)
    area = size.prod(1)
    # Group by pixel count. Even a face covering a whole limb is processed once.
    buckets = np.ceil(np.log2(np.maximum(area, 1))).astype(int)
    for power in np.unique(buckets):
        ids = np.flatnonzero((buckets == power) & (area > 0))
        count = 2**power
        for k in range(0, len(ids), max(1, 250000 // count)):
            rows = ids[k : k + max(1, 250000 // count)]
            i, j = np.nonzero(np.arange(count) < area[rows, None])
            idx = rows[i]
            y, x = np.divmod(j, size[idx, 0])
            x += lo[idx, 0]
            y += lo[idx, 1]
            a, b, c = triangles[idx].transpose(1, 0, 2)
            u, v = b - a, c - a
            dx, dy = x - a[:, 0], y - a[:, 1]
            det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (dx * v[:, 1] - dy * v[:, 0]) / det
                t = (dy * u[:, 0] - dx * u[:, 1]) / det
            valid = (s >= 0) & (t >= 0) & (s + t <= 1)
            x, y = x[valid], y[valid]
            depth = np.float32(
                a[valid, 2] + s[valid] * u[valid, 2] + t[valid] * v[valid, 2]
            )
            np.minimum.at(zbuf, (y, x), depth)
            front = zbuf[y, x] == depth
            abc = normals[faces[idx[valid][front]]]
            s, t = s[valid][front, None], t[valid][front, None]
            canvas[y[front], x[front]] = (
                abc[:, 0] * (1 - s - t) + abc[:, 1] * s + abc[:, 2] * t
            )
    return zbuf


def ball_geometry(box):
    """Approximate a sphere along the RF-DETR center ray at hand depth."""
    u, v = np.array(box).reshape(2, 2).mean(0)
    hand_depth = np.mean((world(keys[21:63]) - cam) @ B[:, 2])
    ray = np.array([u - 204, v - 255, foc]) @ B.T / foc
    radius = (
        np.mean(np.diff(np.array(box).reshape(2, 2), axis=0)) * hand_depth / (2 * foc)
    )
    center = cam + ray * (hand_depth + radius * 0.61)
    return center, radius


def basketball(box, mat, scale, offset, depth, canvas):
    center, radius = ball_geometry(box)
    x, y, z = (center @ mat.T) * scale + offset
    r = scale * radius
    iy, ix = np.mgrid[
        max(0, int(y - r)) : min(len(canvas), int(y + r) + 1),
        max(0, int(x - r)) : min(canvas.shape[1], int(x + r) + 1),
    ]
    a, b = (ix - x) / r, (iy - y) / r
    q = 1 - a * a - b * b
    c = np.sqrt(q.clip(0, 1))
    show = (q >= 0) & (z - c * r < depth[iy, ix])
    # Rotate a pair of great circles and two curved channels into the view.
    g, h = 0.8 * a - 0.6 * b, 0.6 * a + 0.8 * b
    line = np.minimum.reduce(
        [
            abs(g * 0.96 + c * 0.28),
            abs(h * 0.94 - c * 0.34),
            abs(abs(g * 0.96 + c * 0.28) - 0.68 - 0.16 * h * h),
        ]
    )
    light = np.clip(-0.47 * a - 0.68 * b + 0.54 * c, 0, 1)
    grain = np.random.default_rng(15).normal(0, 5, q.shape)
    col = (
        [128, 41, 10]
        + light[:, :, None] * [127, 101, 39]
        + (light**18)[:, :, None] * [42, 60, 39]
        + grain[:, :, None]
    )
    col[line < 0.024] *= 0.19
    canvas[iy[show], ix[show]] = np.uint8(col[show].clip(0, 255))


def stage(screen):
    boards, paint, _, grid, corners, ground = court()
    transform = cv2.getPerspectiveTransform(corners, np.float32(screen(ground)))
    wood = cv2.warpPerspective(boards, transform, (W, H), borderMode=cv2.BORDER_REFLECT)
    ink = cv2.warpPerspective(paint, transform, (W, H))
    lines = cv2.warpPerspective(grid, transform, (W, H))
    wood = tint(wood, ink[:, :, None].astype(np.float32) / 255, (60, 23, 112))
    wood = tint(wood, lines[:, :, None].astype(np.float32) / 520, (240, 255, 255))
    shadow = np.zeros((H, W), np.uint8)
    for poly in outlines:
        cv2.fillPoly(shadow, [coords(screen(poly))], 255)
    near = cv2.GaussianBlur(shadow, (0, 0), 11)
    # Ground the figure with a wider soft cast shadow.
    cast = screen(V[:, :2] + V[:, 2:] * [0.49, -0.42])
    for tri in coords(cast)[f]:
        cv2.fillConvexPoly(shadow, tri, 255)
    far = cv2.GaussianBlur(cv2.resize(shadow, (W // 3, H // 3)), (0, 0), 10)
    wood = tint(
        wood, ((near / 335 + cv2.resize(far, (W, H)) / 760).clip(0, 1))[:, :, None], INK
    )
    y, x = np.mgrid[:H, :W].astype(np.float32)
    light = np.exp(-(((x - 520) / 500) ** 2) - ((y - 450) / 410) ** 2)
    wall = np.float32([7, 14, 26]) + light[:, :, None] * np.float32([11, 34, 50])
    strength = np.exp(-(((y - 905) / 205) ** 2) - ((x - W / 2) / 730) ** 2)
    strength *= np.clip((1100 - y) / 125, 0, 1)
    return np.uint8(wall * (1 - strength[:, :, None]) + wood * strength[:, :, None])


def pose(box, yaw=0.08, tilt=1.12):
    _, mat = projection(W, H, 1, tilt=tilt, yaw=yaw)
    verts = V @ mat.T
    scale = 822 / np.ptp(verts[:, 1])
    offset = np.array(
        [
            W / 2 - (verts[:, 0].min() + verts[:, 0].max()) * scale / 2,
            977 - verts[:, 1].max() * scale,
            0,
        ]
    )

    def screen(p):
        return (p @ mat[:2, :2].T) * scale + offset[:2]

    base = stage(screen)
    foot = screen(outlines[1])
    center = foot.mean(0)
    for color, width in [((7, 18, 34), 10), ((112, 241, 255), 5)]:
        cv2.polylines(
            base,
            [coords(center + (foot - center) * 1.28)],
            True,
            color,
            width,
            cv2.LINE_AA,
        )
    ss = 2
    canvas = cv2.resize(base, (W * ss, H * ss))
    normals = trimesh.Trimesh(verts, f, process=False).vertex_normals
    field = np.zeros_like(canvas, dtype=np.float32)
    depth = surface((verts * scale + offset) * ss, f, normals, field)
    mask = np.isfinite(depth)
    n = field[mask]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    key = (n @ [-0.56, -0.72, -0.41]).clip(0, 1)[:, None]
    edge = (n @ [0.92, -0.22, 0.31]).clip(0, 1)[:, None]
    sheen = (n @ [-0.34, -0.43, -0.836]).clip(0, 1)[:, None] ** 18
    rim = (1 - abs(n[:, 2:])) ** 3
    color = (
        [9, 39, 68]
        + key * [81, 149, 153]
        + edge * [36, 160, 184]
        + rim * [81, 124, 128]
        + sheen * [79, 64, 49]
    )
    canvas[mask] = np.uint8(color.clip(0, 255))
    if box is not None:
        basketball(box, mat, scale * ss, offset * ss, depth, canvas)
    im = Image.fromarray(canvas).resize((W, H), Image.Resampling.LANCZOS)
    masthead(im)
    d = ImageDraw.Draw(im)
    x, y = foot[foot[:, 0].argmax()]
    d.line([(x + 20, y), (x + 95, y), (847, 760)], fill=AQUA, width=3)
    d.ellipse((x + 14, y - 6, x + 26, y + 6), fill=AQUA)
    badge(im, 814, 715, "RIGHT FOOT")
    label(im, "SAM 3D BODY", 52, 1049, 23, color=AQUA)
    label(im, "POSE ESTIMATE", W - 52, 1049, 23, anchor="rm")
    d.rectangle([52, 1080, W - 52, 1082], fill="#65717b")
    label(im, "AUSTIN REAVES", 50, 1166, 93, "main")
    label(im, "Foot position just before takeoff", 54, 1279, 33, "bold", GREY)
    return im


def export_scene(path, box):
    """Store the still as a Y-up scene with separate body, ball and floor meshes."""
    scene = trimesh.Scene()
    body = trimesh.Trimesh(V[:, [0, 2, 1]], f, process=False)
    body.visual.vertex_colors = [55, 175, 207, 255]
    scene.add_geometry(body, geom_name="SAM 3D Body")
    if box is not None:
        center, radius = ball_geometry(box)
        sphere = trimesh.creation.icosphere(subdivisions=4, radius=radius)
        sphere.apply_translation(center[[0, 2, 1]])
        sphere.visual.vertex_colors = [242, 109, 26, 255]
        scene.add_geometry(sphere, geom_name="Ball estimate")
    boards, paint, _, _, corners, ground = court()
    tex = tint(boards, paint[:, :, None].astype(np.float32) / 255, (60, 23, 112))
    matrix = cv2.getPerspectiveTransform(np.float32(ground), corners)
    foot = cv2.perspectiveTransform(np.float32([outlines[1]]), matrix)[0]
    for color, width in [((7, 18, 34), 18), ((112, 241, 255), 10)]:
        cv2.polylines(
            tex,
            [coords(foot.mean(0) + (foot - foot.mean(0)) * 1.28)],
            True,
            color,
            width,
            cv2.LINE_AA,
        )
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(tex).resize(
            (1536, 1536), Image.Resampling.LANCZOS
        ),
        metallicFactor=0,
        roughnessFactor=0.85,
        doubleSided=True,
    )
    visual = trimesh.visual.TextureVisuals(
        uv=[[0, 1], [1, 1], [1, 0], [0, 0]], material=material
    )
    vertices = np.column_stack([ground[:, 0], np.zeros(4), ground[:, 1]])
    stage = trimesh.Trimesh(
        vertices, [[0, 2, 1], [0, 3, 2]], visual=visual, process=False
    )
    scene.add_geometry(stage, geom_name="Registered floor")
    path.write_bytes(scene.export(file_type="glb"))

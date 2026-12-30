"""The night around the firework in Blender: the real map, simple models of the bridge and the Eiffel Tower.

python scene.py FIRST LAST STEP renders every STEP-th film frame into outputs/cache/world.
"""

import json
import os
import sys
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Matrix

import film
import ground

CACHE = Path(__file__).parent / "outputs" / "cache"
WORLD = CACHE / "world"
NIGHT = (0.0012, 0.0018, 0.0040)
blender = lambda p: np.asarray(p, float)[..., [0, 2, 1]]  # Blender has z up


def material(name, colour, rough=0.9, glow=(0, 0, 0), metal=0.0):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Emission Color"].default_value = (*glow, 1)
    b.inputs["Emission Strength"].default_value = 1
    return m


def mesh(name, points, faces, stuff):
    data = bpy.data.meshes.new(name)
    data.from_pydata(blender(points).tolist(), [], [tuple(map(int, f)) for f in faces])
    data.materials.append(stuff)
    thing = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(thing)
    return thing


def bars(name, pieces, stuff):
    """Straight beams with a square section, from (start, end, width) rows."""
    points, faces = [], []
    for a, b, width in pieces:
        a, b = np.asarray(a, float), np.asarray(b, float)
        along = (b - a) / np.linalg.norm(b - a)
        side = np.cross(along, [0, 1, 0] if abs(along[1]) < 0.9 else [1, 0, 0])
        side *= width / 2 / np.linalg.norm(side)
        other = np.cross(along, side)
        n = len(points)
        points += [end + i * side + j * other for end in (a, b) for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        faces += [(n + k, n + (k + 1) % 4, n + 4 + (k + 1) % 4, n + 4 + k) for k in range(4)]
        faces += [(n + 3, n + 2, n + 1, n), (n + 4, n + 5, n + 6, n + 7)]
    return mesh(name, np.array(points), faces, stuff)


def land():
    """A square of ground with the river and the roads of the map, darker towards its edge."""
    water, roads = ground.texture()
    y, x = np.mgrid[-1 : 1 : ground.SIZE * 1j, -1 : 1 : ground.SIZE * 1j].astype("f4")
    fade = np.clip((1 - np.hypot(x, y)) / 0.45, 0, 1) ** 1.5
    picture = np.dstack([water, (roads * fade).astype("u1"), (255 * fade).astype("u1")])  # blue, green and red
    path = CACHE / "ground.png"
    own = CACHE / f"ground-{os.getpid()}.png"  # several processes make it, so swap it in whole
    cv2.imwrite(str(own), picture[::-1])
    own.replace(path)
    m = bpy.data.materials.new("land")
    nodes, links = m.node_tree.nodes, m.node_tree.links
    surface = nodes["Principled BSDF"]
    image = nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(str(path))
    image.image.colorspace_settings.name = "Non-Color"
    image.extension = "CLIP"
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(image.outputs[0], split.inputs[0])

    def mix(factor, a, b, kind="MIX"):
        n = nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", kind
        for slot, v in ((0, factor), (6, a), (7, b)):
            if isinstance(v, bpy.types.NodeSocket):
                links.new(v, n.inputs[slot])
            else:
                n.inputs[slot].default_value = v if slot == 0 else (*v, 1)
        return n.outputs[2]

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 160
    noise.inputs["Detail"].default_value = 6
    grass = mix(noise.outputs[0], (0.05, 0.065, 0.05), (0.13, 0.13, 0.10))
    colour = mix(split.outputs[2], grass, (0.004, 0.010, 0.018))
    links.new(mix(1.0, colour, split.outputs[0], "MULTIPLY"), surface.inputs["Base Color"])
    rough = nodes.new("ShaderNodeMapRange")
    rough.inputs["To Min"].default_value, rough.inputs["To Max"].default_value = 0.95, 0.42
    links.new(split.outputs[2], rough.inputs["Value"])
    links.new(rough.outputs[0], surface.inputs["Roughness"])
    links.new(mix(split.outputs[1], NIGHT, (0.95, 0.46, 0.14)), surface.inputs["Emission Color"])
    surface.inputs["Emission Strength"].default_value = 1.0
    h, (x0, z0) = ground.HALF, ground.MIDDLE
    thing = mesh(
        "land", [(x0 + i * h, ground.RIVER_BED, z0 + j * h) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [(0, 1, 2, 3)], m
    )
    uv = thing.data.uv_layers.new(name="uv")
    for corner, at in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        corner.uv = at


def buildings():
    points, faces = [], []
    for kind, p in ground.load():
        if kind < 100 or len(p) < 4:
            continue
        p = p[:-1]
        if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
            p = p[::-1]
        n, top, start = len(p), ground.RIVER_BED + 3.4 * (kind - 100) + 1, len(points)
        points += [(x, y, z) for y in (ground.RIVER_BED, top) for x, z in p]
        faces += [(start + k, start + (k + 1) % n, start + n + (k + 1) % n, start + n + k) for k in range(n)]
        faces.append(tuple(start + n + k for k in range(n)))
    mesh("buildings", np.array(points), faces, material("walls", (0.30, 0.29, 0.28), glow=(0.010, 0.007, 0.004)))


def bridge():
    """Chosei Bridge: 13 spans of steel lattice with twin peaks over the piers. The shape is simplified."""
    (a, b) = next(p for kind, p in ground.load() if kind == 3)
    along = (b - a) / np.linalg.norm(b - a)
    across = np.array([-along[1], along[0]])
    length, deck = np.linalg.norm(b - a), 1.0
    at = lambda s, w, y: (a[0] + along[0] * s + across[0] * w, y, a[1] + along[1] * s + across[1] * w)
    span, panels = length / 13, 13 * 8
    stations = np.linspace(0, length, panels + 1)
    pier = np.clip(np.round(stations / span), 1, 12) * span
    top = deck + 6.5 + np.interp(np.abs(stations - pier), [0, span / 8, span / 4, span / 2], [2.5, 6.5, 2, 0])
    pieces = []
    for w in (-3.8, 3.8):
        for k in range(panels):
            s, e = stations[k], stations[k + 1]
            pieces += [(at(s, w, deck), at(e, w, deck), 0.7), (at(s, w, top[k]), at(e, w, top[k + 1]), 0.6)]
            pieces.append((at(s, w, deck), at(s, w, top[k]), 0.35))
            pieces.append((at(s, w, deck), at(e, w, top[k + 1]), 0.35) if k % 2 else (at(s, w, top[k]), at(e, w, deck), 0.35))
    pieces += [(at(s, -3.8, y), at(s, 3.8, y), 0.3) for s, y in zip(stations, top)]
    pieces += [(at(s, 0, ground.RIVER_BED), at(s, 0, deck - 0.5), 3) for s in np.linspace(0, length, 14)]
    pieces += [(at(s, 0, deck - 0.8), at(s + length / 200, 0, deck - 0.8), 1.4) for s in np.arange(200) * length / 200]
    bars("bridge", pieces, material("steel", (0.35, 0.30, 0.20), 0.6, (0.055, 0.027, 0.006)))


def tower(foot):
    """A 330 m stand-in for the Eiffel Tower, made from its published widths and heights."""
    levels = np.array([(0, 62.5, 25), (28, 48, 20), (57, 34, 15), (86, 25, 11), (115, 18.5, 9), (150, 13, 8), (190, 9.5, 9.5)])
    corner = lambda h, half, sx, sz: np.array([foot[0] + sx * half, foot[1] + h, foot[2] + sz * half])
    pieces = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            for (h, w, leg), (h2, w2, leg2) in zip(levels[:-1], levels[1:]):
                low = [
                    corner(h, 1, 0, 0) + [sx * (w - i * leg), 0, sz * (w - j * leg)]
                    for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))
                ]
                up = [
                    corner(h2, 1, 0, 0) + [sx * (w2 - i * leg2), 0, sz * (w2 - j * leg2)]
                    for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))
                ]
                for k in range(4):
                    n = (k + 1) % 4
                    pieces += [(low[k], up[k], 2.2), (low[k], up[n], 1.1), (low[n], up[k], 1.1), (up[k], up[n], 1.1)]
    spire = np.array([(190, 9.5), (212, 7.8), (234, 6.4), (256, 5.4), (276, 4.8)])
    for (h, w), (h2, w2) in zip(spire[:-1], spire[1:]):
        for (i, j), (k, n) in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), ((1, -1), (1, 1), (-1, 1), (-1, -1))):
            pieces += [(corner(h, w, i, j), corner(h2, w2, i, j), 2.0), (corner(h, w, i, j), corner(h2, w2, k, n), 1.0)]
            pieces += [(corner(h, w, k, n), corner(h2, w2, i, j), 1.0), (corner(h2, w2, i, j), corner(h2, w2, k, n), 1.0)]
    slab = lambda h, half, thick: (corner(h, 0, 0, 0), corner(h + thick, 0, 0, 0), 2 * half)
    pieces += [slab(55, 36, 5), slab(113, 21, 4), slab(274, 8.5, 5), slab(279, 5, 12), slab(291, 3, 10), slab(301, 1.0, 29)]
    return bars("tower", pieces, material("iron", (0.55, 0.42, 0.30), 0.55, (0.050, 0.036, 0.024)))


class World:
    def __init__(self, scene, sky):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene, self.sky = scene, sky
        s = self.view = bpy.context.scene
        s.render.engine = "BLENDER_EEVEE"
        s.render.resolution_x, s.render.resolution_y = film.W, film.H
        s.view_settings.view_transform = "Standard"
        s.eevee.taa_render_samples = 12
        s.render.image_settings.file_format, s.render.image_settings.color_depth = "PNG", "16"
        s.world = bpy.data.worlds.new("night")
        s.world.node_tree.nodes["Background"].inputs[0].default_value = (*NIGHT, 1)
        land(), buildings(), bridge()
        self.tower = tower(scene.under + film.TOWER * [1, 0, 1])
        lamp = bpy.data.lights.new("firework", "POINT")
        lamp.shadow_soft_size = 60
        self.lamp = lamp
        light = bpy.data.objects.new("firework", lamp)
        light.location = blender(scene.middle)
        moon = bpy.data.lights.new("moon", "SUN")
        moon.energy, moon.color = 0.05, (0.6, 0.75, 1.0)
        above = bpy.data.objects.new("moon", moon)
        above.rotation_euler = (0.6, 0.3, 0)
        lens = bpy.data.cameras.new("camera")
        lens.sensor_fit, lens.sensor_height, lens.clip_start, lens.clip_end = "VERTICAL", 36, 1, 9000
        self.camera = bpy.data.objects.new("camera", lens)
        for thing in (light, above, self.camera):
            s.collection.objects.link(thing)
        s.camera = self.camera

    def render(self, t, path):
        place, rows, focal, cx, cy = self.scene.camera(t)
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = blender(rows[0]), -blender(rows[1]), -blender(rows[2]), blender(place)
        self.camera.matrix_world = Matrix(m.tolist())
        lens = self.camera.data
        lens.lens, lens.shift_x, lens.shift_y = focal * 36 / film.H, (film.W / 2 - cx) / film.H, (cy - film.H / 2) / film.H
        old = film.age(t)
        glow = np.array([np.interp(old, self.sky["ages"], c, left=0) for c in np.array(self.sky["sky"]).T])
        level = float(glow.max())
        self.lamp.color = tuple(glow / level) if level > 0 else (1, 1, 1)
        self.lamp.energy = 1.1e8 * level**0.6 if old > 0 else 0
        tall = film.tower_height(t)
        self.tower.hide_render = tall < 0.01
        self.tower.scale.z, self.tower.location.z = max(tall, 0.01), ground.RIVER_BED * (1 - tall)
        self.view.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)


def main(frames):
    solution, sky = np.load(CACHE / "solution.npz"), json.loads((CACHE / "sky.json").read_text())
    world = World(film.Scene(solution), sky)
    for k in frames:
        world.render(k / film.FPS, WORLD / f"{k:04d}.png")


if __name__ == "__main__":
    first, last, step = map(int, sys.argv[1:4])
    main(range(first, last, step))

"""Blender helpers for the 3D scene. World axes: x right, y away from the photo camera, z up."""

import json
import math
from pathlib import Path
import bpy
import numpy as np

CACHE = Path(__file__).parent / "outputs" / "cache"
S = json.loads((CACHE / "solution.json").read_text())
Z = np.load(CACHE / "scene.npz")
PITCH = -math.atan2(S["duke"][1] - 0.71, 14.4 + 0.3)  # level the line from Duke's boots to the rover wheels
c, s = math.cos(PITCH), math.sin(PITCH)
M = np.array([[1, 0, 0], [0, s, c], [0, -c, s]])  # photo camera frame -> world
W = lambda P: np.asarray(P, float) @ M.T


def reset(w=1080, h=1350):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.view_settings.view_transform = "Standard"
    sc.eevee.taa_render_samples = 8
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.compression = 15
    wd = bpy.data.worlds.new("w")
    sc.world = wd
    wd.use_nodes = True
    wd.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    return sc


def mesh(name, v, f, uv=None):
    me = bpy.data.meshes.new(name)
    n = len(f)
    k = f.shape[1]
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", W(v).astype("f4").ravel())
    me.loops.add(n * k)
    me.loops.foreach_set("vertex_index", f.astype("i4").ravel())
    me.polygons.add(n)
    me.polygons.foreach_set("loop_start", np.arange(0, n * k, k, dtype="i4"))
    me.polygons.foreach_set("loop_total", np.full(n, k, "i4"))
    if uv is not None:
        l = me.uv_layers.new(name="uv")
        l.data.foreach_set("uv", uv[f.ravel()].astype("f4").ravel())
    me.update(calc_edges=True)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


LINES = {}
WAVE = {}  # materials that take part in the scan reveal


def textured(name, img, gain=1.0, scan=True, colour=(0.10, 0.75, 1.0)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    N = t.nodes
    L = t.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    em = N.new("ShaderNodeEmission")
    tx = N.new("ShaderNodeTexImage")
    tx.image = bpy.data.images.load(img, check_existing=True)
    tx.extension = "EXTEND"
    L.new(em.outputs[0], out.inputs[0])
    g = N.new("ShaderNodeVectorMath")
    g.operation = "SCALE"
    g.inputs[3].default_value = gain
    L.new(tx.outputs[0], g.inputs[0])
    if not scan:
        L.new(g.outputs[0], em.inputs[0])
        return m

    def math_(op, a, b=None, cc=None):
        n = N.new("ShaderNodeMath")
        n.operation = op
        for i, x in enumerate((a, b, cc)):
            if x is None:
                continue
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            else:
                L.new(x, n.inputs[i])
        return n.outputs[0]

    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sep.inputs[0])
    depth = sep.outputs[1]
    front = N.new("ShaderNodeValue")
    front.outputs[0].default_value = 1e3
    WAVE[name] = front.outputs[0]  # distance already scanned
    d = math_("SUBTRACT", depth, front.outputs[0])
    inside = math_("LESS_THAN", d, 0.0)
    edge = math_("POWER", math_("MAXIMUM", math_("SUBTRACT", 1.0, math_("MULTIPLY", math_("ABSOLUTE", d), 1.6)), 0.0), 2.0)
    lv = N.new("ShaderNodeValue")
    lv.outputs[0].default_value = 0.0
    LINES[name] = lv.outputs[0]
    lines = math_("LESS_THAN", math_("FRACT", depth), math_("MULTIPLY", depth, 0.006))
    dim = N.new("ShaderNodeVectorMath")
    dim.operation = "SCALE"
    L.new(g.outputs[0], dim.inputs[0])
    L.new(inside, dim.inputs[3])
    cy = N.new("ShaderNodeVectorMath")
    cy.operation = "SCALE"
    cy.inputs[0].default_value = colour
    L.new(
        math_("ADD", math_("MULTIPLY", edge, 1.2), math_("MULTIPLY", math_("MULTIPLY", lines, inside), lv.outputs[0])),
        cy.inputs[3],
    )
    keep = N.new("ShaderNodeVectorMath")
    keep.operation = "ADD"
    L.new(dim.outputs[0], keep.inputs[0])
    L.new(cy.outputs[0], keep.inputs[1])
    raw = N.new("ShaderNodeVectorMath")
    raw.operation = "SCALE"
    L.new(g.outputs[0], raw.inputs[0])
    L.new(math_("SUBTRACT", 1.0, inside), raw.inputs[3])
    ad = N.new("ShaderNodeVectorMath")
    ad.operation = "ADD"
    L.new(keep.outputs[0], ad.inputs[0])
    L.new(raw.outputs[0], ad.inputs[1])
    L.new(ad.outputs[0], em.inputs[0])
    return m


def flat(name, rgb, strength=1.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    N = t.nodes
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    em = N.new("ShaderNodeEmission")
    em.inputs[0].default_value = (*rgb, 1)
    em.inputs[1].default_value = strength
    mx = N.new("ShaderNodeMixShader")
    tr = N.new("ShaderNodeBsdfTransparent")
    mx.inputs[0].default_value = alpha
    t.links.new(tr.outputs[0], mx.inputs[1])
    t.links.new(em.outputs[0], mx.inputs[2])
    t.links.new(mx.outputs[0], out.inputs[0])
    m.surface_render_method = "BLENDED" if alpha < 1 else "DITHERED"
    m["mix"] = 1
    return m


def tube(name, pts, r, mat):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 1
    cu.resolution_u = 1
    for P in pts:
        sp = cu.splines.new("POLY")
        P = W(P)
        sp.points.add(len(P) - 1)
        for i, p in enumerate(P):
            sp.points[i].co = (*p, 1)
    o = bpy.data.objects.new(name, cu)
    cu.materials.append(mat)
    bpy.context.scene.collection.objects.link(o)
    return o


def build():
    O = {}
    T = str(CACHE) + "/"
    for n, img, g in (
        ("ground", "bg.png", 1),
        ("lander", "photo.png", 1),
        ("rover", "photo.png", 1),
        ("flag", "photo.png", 1),
        ("front", "young_front.png", 1),
        ("pack", "young_tv.png", 1.0),
        ("back", "young_back.png", 1.0),
        ("tvground", "ground_tv.png", 1),
        ("duke", "duke_tv.png", 1),
        ("dukeback", "duke_tv.png", 0.28),
    ):
        o = mesh(n, Z[n + "_v"], Z[n + "_f"], Z[n + "_t"])
        o.data.materials.append(textured(n, T + img, g))
        O[n] = o
    P = np.linspace(S["top"], S["base"], 41)
    for i, rgb in enumerate(Z["pole_rgb"]):
        lin = np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        O["pole%d" % i] = tube("pole%d" % i, [P[i : i + 2]], 0.0127, flat("pm%d" % i, tuple(lin)))
    # floor grid, only visible where neither camera saw the ground
    from scipy.interpolate import RBFInterpolator

    G = Z["groundpts"]
    G = G[(np.abs(G[:, 0]) < 16) & (G[:, 2] > -14) & (G[:, 2] < 26)]
    G = np.r_[G[:: max(1, len(G) // 700)], [S["base"], S["duke"]]]
    f = RBFInterpolator(G[:, [0, 2]], G[:, 1], smoothing=2.0, kernel="thin_plate_spline", neighbors=80)
    gx = np.arange(-14, 14.01, 1.0)
    gz = np.arange(-12, 24.01, 1.0)
    fx = np.arange(-14, 14.01, 0.5)
    fz = np.arange(-12, 24.01, 0.5)
    L = []
    for x in gx:
        L.append(np.c_[np.full_like(fz, x), f(np.c_[np.full_like(fz, x), fz]) + 0.06, fz])
    for z in gz:
        L.append(np.c_[fx, f(np.c_[fx, np.full_like(fx, z)]) + 0.06, np.full_like(fx, z)])
    O["grid"] = tube("grid", L, 0.006, flat("grid", (0.07, 0.22, 0.30)))
    O["height"] = f
    return O


def camera(sc):
    cam = bpy.data.cameras.new("cam")
    o = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(o)
    sc.camera = o
    cam.sensor_fit = "VERTICAL"
    cam.sensor_height = 36
    cam.clip_start = 0.05
    cam.clip_end = 400
    return o


def aim(o, pos, Rcv, f, cx, cy, w=1080, h=1350):
    """pos in photo frame, Rcv: rows are the camera's x,y(down),z axes in the photo frame, f and centre in output pixels"""
    from mathutils import Matrix

    A = np.eye(4)
    R = np.asarray(Rcv) @ M.T
    A[:3, 0] = R[0]
    A[:3, 1] = -R[1]
    A[:3, 2] = -R[2]
    A[:3, 3] = W(pos)
    o.matrix_world = Matrix(A.tolist())
    o.data.lens = f * 36 / h
    o.data.shift_x = (w / 2 - cx) / h
    o.data.shift_y = (cy - h / 2) / h


def look(pos, at, roll=0):
    up = np.array([0, -math.cos(PITCH), math.sin(PITCH)])
    z = np.array(at, float) - pos
    z /= np.linalg.norm(z)
    x = np.cross(-up, z)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


def frustum(name, f, aspect, cx, cy, w, h, size, rgb, img):
    """camera pyramid in its own frame (x right, y down, z forward) plus the picture it took"""
    K = (
        np.array(
            [
                [(0 - cx) * aspect / f, (0 - cy) / f, 1],
                [(w - cx) * aspect / f, (0 - cy) / f, 1],
                [(w - cx) * aspect / f, (h - cy) / f, 1],
                [(0 - cx) * aspect / f, (h - cy) / f, 1],
            ]
        )
        * size
    )
    o = np.zeros(3)
    mat = flat(name, rgb, 1.0)
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.014
    for P in [[o, k] for k in K] + [[*K, K[0]]]:
        sp = cu.splines.new("POLY")
        sp.points.add(len(P) - 1)
        for i, p in enumerate(P):
            sp.points[i].co = (*p, 1)
    a = bpy.data.objects.new(name, cu)
    cu.materials.append(mat)
    bpy.context.scene.collection.objects.link(a)
    me = bpy.data.meshes.new(name + "p")
    me.from_pydata([tuple(k * 0.995) for k in K], [], [(0, 3, 2, 1)])
    l = me.uv_layers.new(name="uv")
    for i, uv in zip(range(4), [(0, 1), (0, 0), (1, 0), (1, 1)]):
        l.data[i].uv = uv
    b = bpy.data.objects.new(name + "p", me)
    m = textured(name + "p", img, 1.0, scan=False)
    me.materials.append(m)
    bpy.context.scene.collection.objects.link(b)
    return a, b, m


def pose(objs, C, Rcv, scale=1.0):
    from mathutils import Matrix

    A = np.eye(4)
    A[:3, :3] = (M @ np.asarray(Rcv).T) * scale
    A[:3, 3] = W(C)
    for o in objs:
        o.matrix_world = Matrix(A.tolist())

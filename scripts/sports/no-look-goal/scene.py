"""The 3D scene in Blender. Bodies, ball and camera come from the packed measurements; grass, stands and lights are scenery."""

from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from scipy.ndimage import gaussian_filter1d

from measure import FIELD, at, bodies, head, measure, smooth

HERE = Path(__file__).parent
W, H = 1080, 1350
AMBER, CYAN = (1.0, 0.56, 0.06), (0.05, 0.62, 1.0)
MESSI = 100
KIT = {  # skin, shirt, shorts, socks, boots, head
    0: [(0.5, 0.55, 0.62), (0.015, 0.3, 0.95), (0.01, 0.13, 0.5), (0.015, 0.3, 0.95), (0.02, 0.03, 0.05), (0.62, 0.68, 0.75)],
    1: [(0.27, 0.3, 0.35), (0.05, 0.1, 0.24), (0.03, 0.05, 0.13), (0.05, 0.1, 0.24), (0.02, 0.02, 0.03), (0.27, 0.3, 0.35)],
    2: [(0.33, 0.3, 0.31), (0.32, 0.045, 0.05), (0.06, 0.05, 0.06), (0.2, 0.03, 0.035), (0.02, 0.02, 0.03), (0.33, 0.3, 0.31)],
}  # fmt: skip
P = {}  # the people, by number
O = {}  # the objects we move or hide
VIEW = {}  # the current camera


def material(name, colour, emission=0.0, alpha=1.0, rough=0.6):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    if emission:
        out, glow = n["Material Output"], n.new("ShaderNodeEmission")
        glow.inputs[0].default_value, glow.inputs[1].default_value = (*colour, 1), emission
        if alpha < 1:
            mix, clear = n.new("ShaderNodeMixShader"), n.new("ShaderNodeBsdfTransparent")
            mix.inputs[0].default_value = alpha
            l.new(clear.outputs[0], mix.inputs[1]), l.new(glow.outputs[0], mix.inputs[2]), l.new(mix.outputs[0], out.inputs[0])
            m.surface_render_method = "BLENDED"
        else:
            l.new(glow.outputs[0], out.inputs[0])
    else:
        b = n["Principled BSDF"]
        b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (*colour, 1), rough
    return m


def mesh(name, v, f, mat=None, smooth_shade=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(v, float).tolist(), [], [list(map(int, q)) for q in f])
    if smooth_shade:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if mat:
        me.materials.append(mat)
    return o


def ribbon(points, width, z=0.02):
    """A flat strip along points on the ground."""
    p = np.asarray(points, float)[:, :2]
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.stack([-t[:, 1], t[:, 0]], 1) * width / 2
    v = np.concatenate([np.c_[p + n, np.full(len(p), z)], np.c_[p - n, np.full(len(p), z)]])
    k = len(p)
    return v, [(i, i + k, i + k + 1, i + 1) for i in range(k - 1)]


def tube(points, r, mat, name="tube"):
    c = bpy.data.curves.new(name, "CURVE")
    c.dimensions, c.bevel_depth, c.bevel_resolution = "3D", r, 3
    s = c.splines.new("POLY")
    s.points.add(len(points) - 1)
    for a, b in zip(s.points, points):
        a.co = (*b, 1)
    c.materials.append(mat)
    o = bpy.data.objects.new(name, c)
    bpy.context.scene.collection.objects.link(o)
    return o


def grass():
    m = bpy.data.materials.new("grass")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    geo, sep = n.new("ShaderNodeNewGeometry"), n.new("ShaderNodeSeparateXYZ")
    l.new(geo.outputs["Position"], sep.inputs[0])
    wave = n.new("ShaderNodeMath")
    wave.operation = "MULTIPLY"
    wave.inputs[1].default_value = 1 / 11
    l.new(sep.outputs[0], wave.inputs[0])
    frac = n.new("ShaderNodeMath")
    frac.operation = "FRACT"
    l.new(wave.outputs[0], frac.inputs[0])
    step = n.new("ShaderNodeValToRGB")
    step.color_ramp.elements[0].position, step.color_ramp.elements[1].position = 0.495, 0.505
    step.color_ramp.elements[0].color, step.color_ramp.elements[1].color = (0.012, 0.062, 0.028, 1), (0.019, 0.089, 0.037, 1)
    l.new(frac.outputs[0], step.inputs[0])
    noise = n.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 14, 6
    l.new(geo.outputs["Position"], noise.inputs["Vector"])
    ramp = n.new("ShaderNodeMapRange")
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = 0.72, 1.28
    l.new(noise.outputs[0], ramp.inputs[0])
    mul = n.new("ShaderNodeVectorMath")
    mul.operation = "SCALE"
    l.new(step.outputs[0], mul.inputs[0]), l.new(ramp.outputs[0], mul.inputs["Scale"])
    b = n["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.95
    b.inputs["Specular IOR Level"].default_value = 0.1
    l.new(mul.outputs[0], b.inputs["Base Color"])
    return m


def crowd():
    """Dim rows of points, so the stands read as stands and give the eye a horizon."""
    m = bpy.data.materials.new("crowd")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    geo, cell, ramp, glow = (
        n.new("ShaderNodeNewGeometry"),
        n.new("ShaderNodeTexVoronoi"),
        n.new("ShaderNodeValToRGB"),
        n.new("ShaderNodeEmission"),
    )
    cell.inputs["Scale"].default_value = 1.9
    l.new(geo.outputs["Position"], cell.inputs["Vector"])
    split = n.new("ShaderNodeSeparateColor")
    l.new(cell.outputs["Color"], split.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color, e[1].position, e[1].color = 0.25, (0.0025, 0.004, 0.009, 1), 1.0, (0.03, 0.042, 0.075, 1)
    dot = n.new("ShaderNodeMapRange")
    dot.inputs["From Min"].default_value, dot.inputs["From Max"].default_value = 0.62, 0.2
    l.new(cell.outputs["Distance"], dot.inputs[0])
    l.new(split.outputs[0], ramp.inputs[0]), l.new(ramp.outputs[0], glow.inputs[0]), l.new(dot.outputs[0], glow.inputs[1])
    l.new(glow.outputs[0], n["Material Output"].inputs[0])
    return m


def stands():
    x0, x1, y0, y1 = -14, 119, -58, 46
    rings = [(0, 1.2), (22, 13), (22, 16), (44, 32)]
    corner = lambda d, z: ((x0 - d, y0 - d, z), (x1 + d, y0 - d, z), (x1 + d, y1 + d, z), (x0 - d, y1 + d, z))
    v = [q for d, z in rings for q in corner(d, z)]
    f = [(r * 4 + i, r * 4 + (i + 1) % 4, r * 4 + 4 + (i + 1) % 4, r * 4 + 4 + i) for r in (0, 2) for i in range(4)]
    mesh("stands", v, f, crowd())
    band = material("band", (0.016, 0.03, 0.06), 0.55)
    mesh("band", v, [(4 + i, 4 + (i + 1) % 4, 8 + (i + 1) % 4, 8 + i) for i in range(4)], band)
    lamps = O["lamps"] = []
    lamp, q = material("lamp", (0.85, 0.93, 1.0), 5.0), corner(43, 34)
    for a, b in zip(q, q[1:] + q[:1]):
        for s in np.linspace(0.04, 0.96, 26):
            p = np.array(a) * (1 - s) + np.array(b) * s
            r = 0.55
            lamps.append(mesh("lamp", [p + r * np.array(k) for k in ((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (0, 0, 1), (0, 0, -1))],
                 [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (1, 0, 5), (2, 1, 5), (3, 2, 5), (0, 3, 5)], lamp))  # fmt: skip
    box = [(-6, -40), (111, -40), (111, 39), (-6, 39), (-6, -40)]
    dim = material("board", (0.012, 0.035, 0.085), 0.7)
    for (a, b), (c, d) in zip(box, box[1:]):
        mesh("board", [(a, b, 0), (c, d, 0), (c, d, 0.9), (a, b, 0.9)], [(0, 1, 2, 3)], dim)


def markings():
    white = material("paint", (0.78, 0.82, 0.8), rough=0.9)
    lines = [
        [(0, -34), (0, 34)], [(105, -34), (105, 34)], [(0, -34), (105, -34)], [(0, 34), (105, 34)], [(52.5, -34), (52.5, 34)],
        [(0, -20.16), (16.5, -20.16)], [(16.5, -20.16), (16.5, 20.16)], [(0, 20.16), (16.5, 20.16)],
        [(0, -9.16), (5.5, -9.16)], [(5.5, -9.16), (5.5, 9.16)], [(0, 9.16), (5.5, 9.16)],
    ]  # fmt: skip
    for q in lines:
        mesh("line", *ribbon(np.linspace(*map(np.array, q), 2), 0.12, 0.012), white)
    a = np.linspace(-0.9265, 0.9265, 40)
    mesh("arc", *ribbon(np.c_[11 + 9.15 * np.cos(a), 9.15 * np.sin(a)], 0.12, 0.012), white)
    a = np.linspace(0, 2 * np.pi, 80)
    mesh("circle", *ribbon(np.c_[52.5 + 9.15 * np.cos(a), 9.15 * np.sin(a)], 0.12, 0.012), white)
    a = np.linspace(0, 2 * np.pi, 20)[:-1]
    mesh("spot", np.c_[11 + 0.13 * np.cos(a), 0.13 * np.sin(a), np.full(19, 0.013)], [tuple(range(19))], white)


def goal():
    O["frame"] = tube(
        [(0, -3.66, 0), (0, -3.66, 2.44), (0, 3.66, 2.44), (0, 3.66, 0)], 0.075, material("goal", AMBER, 3.2), "goal"
    )
    net, lines = material("net", (0.75, 0.6, 0.4), 0.35, 0.55), []
    for y in np.arange(-3.66, 3.67, 0.366):
        lines.append([(0, y, 2.44), (-0.9, y, 2.44), (-2.0, y, 0)])
    for s in np.linspace(0, 1, 8):
        lines.append([(-0.9 - 1.1 * s, y, 2.44 * (1 - s)) for y in (-3.66, 3.66)])
    for y in (-3.66, 3.66):
        for s in np.linspace(0.12, 1, 7):
            lines.append([(0, y, 2.44 * (1 - s)), (-0.9 - 1.1 * s, y, 2.44 * (1 - s))])
    for q in lines:
        tube(q, 0.012, net, "net")


def sun(energy, turn, colour=(1, 1, 1), angle=0.03):
    d = bpy.data.lights.new("sun", "SUN")
    d.energy, d.color, d.angle = energy, colour, angle
    o = bpy.data.objects.new("sun", d)
    o.rotation_euler = turn
    bpy.context.scene.collection.objects.link(o)


def person(name, v, faces, colours, mat):
    o = mesh(name, v, faces, smooth_shade=True)
    kit = o.data.color_attributes.new("kit", "FLOAT_COLOR", "POINT")
    kit.data.foreach_set("color", np.c_[colours, np.ones(len(v))].astype("f4").ravel())
    o.data.materials.append(mat)
    return o


def people():
    m = material("kit", (1, 1, 1), rough=0.48)
    n = m.node_tree.nodes.new("ShaderNodeVertexColor")
    n.layer_name = "kit"
    m.node_tree.links.new(n.outputs[0], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    for k, p in bodies().items():
        colours, part, faces = np.array(KIT[p["team"]])[p["part"]], p["part"], p["faces"]
        P[k] = dict(o=person(f"person{k}", p["v"][0], faces, colours, m), v=p["v"], frames=p["frames"])
        if k == MESSI:  # the same body without its head, for the view from his eyes
            O["headless"] = person("headless", p["v"][0], faces[(part[faces] != 5).all(1)], colours, m)


def ball_path():
    """The detected ball on the pitch, assuming it rolls. Short gaps are filled in between."""
    b = np.load(HERE / "data" / "measurement.npz")["ball"]
    ok = np.flatnonzero(np.isfinite(b[:, 0]) & (b[:, 2] > 0.2))
    q = np.stack([np.interp(np.arange(len(b)), ok, b[ok, j]) for j in range(2)] + [np.full(len(b), 0.11)], 1)
    q[:246] = gaussian_filter1d(q[:246], 1.2, axis=0, mode="nearest")
    q[246:] = gaussian_filter1d(q[246:], 3.0, axis=0, mode="nearest")
    return q


def reset(w=W, h=H, samples=12):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    P.clear(), O.clear()
    s = bpy.context.scene
    s.render.engine = "BLENDER_EEVEE"
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.view_settings.view_transform = "Standard"
    s.eevee.taa_render_samples = samples
    s.render.image_settings.file_format, s.render.image_settings.compression = "PNG", 15
    s.world = bpy.data.worlds.new("sky")
    s.world.use_nodes = True
    n, l = s.world.node_tree.nodes, s.world.node_tree.links
    path, pick = n.new("ShaderNodeLightPath"), n.new("ShaderNodeMix")
    pick.data_type = "RGBA"
    pick.inputs[6].default_value, pick.inputs[7].default_value = (0.055, 0.08, 0.13, 1), (0.0025, 0.005, 0.012, 1)
    l.new(path.outputs["Is Camera Ray"], pick.inputs[0]), l.new(pick.outputs[2], n["Background"].inputs[0])
    c = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    s.collection.objects.link(c)
    s.camera = c
    c.data.sensor_fit, c.data.sensor_width = "HORIZONTAL", 36
    c.data.clip_start, c.data.clip_end = 0.05, 500
    return s


def build(**k):
    s = reset(**k)
    mesh("ground", [(-90, -130, 0), (200, -130, 0), (200, 120, 0), (-90, 120, 0)], [(0, 1, 2, 3)], grass())
    markings(), goal(), stands(), people(), overlays()
    sun(2.6, (0.75, 0.25, 0.4), (0.92, 0.96, 1.0))
    sun(1.5, (-0.8, -0.35, 0.2), (0.85, 0.92, 1.0))
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.11, segments=32, ring_count=16)
    O["ball"] = bpy.context.object
    bpy.ops.object.shade_smooth()
    O["ball"].data.materials.append(material("ball", (0.95, 0.96, 0.98), rough=0.35))
    O["path"], O["head"] = ball_path(), smooth(measure())
    return s


def overlays():
    for name, colour, glow, alpha in (
        ("wedge", CYAN, 0.9, 0.2),
        ("edge", CYAN, 1.3, 0.8),
        ("ahead", (0.75, 0.93, 1.0), 1.6, 0.95),
        ("toward", AMBER, 1.7, 0.95),
        ("arc", AMBER, 1.7, 0.95),
    ):
        O[name] = mesh(name, [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)], material("m_" + name, colour, glow, alpha))
        O[name].hide_render = True
        O[name].visible_shadow = False


def redraw(name, v, f):
    me, mat = O[name].data, O[name].data.materials[0]
    new = bpy.data.meshes.new(name)
    new.from_pydata(np.asarray(v, float).tolist(), [], [tuple(map(int, q)) for q in f])
    new.materials.append(mat)
    O[name].data = new
    bpy.data.meshes.remove(me)


def field(f, wedge=1.0, line=1.0, radius=7.0):
    """His field of view, the way his head points and the goal, drawn on the grass. Returns label points."""
    e, axes = head_at(f)
    goal_yaw, yaw = np.arctan2(-e[1], -e[0]), np.arctan2(axes[2][1], axes[2][0])
    foot, on = np.array([e[0], e[1]]), lambda a, r: np.c_[foot[0] + r * np.cos(a), foot[1] + r * np.sin(a)]
    show = lambda k, x: setattr(O[k], "hide_render", x < 0.01)
    show("wedge", wedge), show("edge", wedge), show("ahead", wedge), show("toward", line), show("arc", line)
    if wedge > 0.01:
        a = yaw + np.radians(FIELD) * wedge * np.linspace(-1, 1, 90)
        v = np.concatenate([[[*foot, 0.03]], np.c_[on(a, radius), np.full(90, 0.03)]])
        redraw("wedge", v, [(0, i, i + 1) for i in range(1, 90)])
        redraw("edge", *ribbon(np.concatenate([on(a[:1], 0.25), on(a, radius), on(a[-1:], 0.25)]), 0.05, 0.035))
        redraw("ahead", *ribbon(np.linspace(on(yaw, 0.3)[0], on(yaw, radius)[0], 2), 0.09, 0.04))
    if line > 0.01:
        far = np.hypot(*foot)
        redraw("toward", *ribbon(np.linspace(on(goal_yaw, 0.3)[0], on(goal_yaw, 0.3 + (far - 0.3) * line)[0], 2), 0.09, 0.045))
        redraw("arc", *ribbon(on(np.linspace(yaw, yaw + (goal_yaw - yaw + np.pi) % (2 * np.pi) - np.pi, 40), 2.6), 0.09, 0.045))
    middle = yaw + ((goal_yaw - yaw + np.pi) % (2 * np.pi) - np.pi) / 2
    return dict(
        ahead=(*on(yaw, radius)[0], 0.0),
        angle=(*on(middle, 3.9)[0], 0.0),
        goal=(0, 0, 2.44),
        inside=(*on(yaw + 0.62, 0.66 * radius)[0], 0.0),
        head=tuple(e),
    )


def pose(f, first_person=False):
    """Put everybody where they were at source frame f."""
    for k, p in P.items():
        inside = p["frames"][0] <= f <= p["frames"][-1] or k == MESSI
        p["o"].hide_render = not inside or (k == MESSI and first_person)
        if inside:
            v = at(p["v"], p["frames"], f).astype("f4").ravel()
            for o in [p["o"]] + ([O["headless"]] if k == MESSI else []):
                o.data.vertices.foreach_set("co", v)
                o.data.update()
    O["headless"].hide_render = not first_person
    O["ball"].location = at(O["path"], np.arange(len(O["path"])), f)


def aim(position, axes, focal, cx=W / 2, cy=H / 2):
    """Camera from its right, down and forward axes and a focal length in pixels."""
    s = bpy.context.scene
    c = s.camera
    c.data.type = "PERSP"
    c.matrix_world = Matrix(
        np.block([[np.stack([axes[0], -axes[1], -axes[2]], 1), np.array(position)[:, None]], [np.zeros((1, 3)), 1.0]]).tolist()
    )
    w, h = s.render.resolution_x, s.render.resolution_y
    c.data.lens = focal / w * 36
    c.data.shift_x, c.data.shift_y = (w / 2 - cx) / w, (cy - h / 2) / w
    VIEW.update(position=np.array(position, float), axes=np.array(axes), focal=focal, cx=cx, cy=cy)


def pixel(point):
    """Where a pitch point lands in the current picture, or None behind the camera."""
    p = VIEW["axes"] @ (np.array(point, float) - VIEW["position"])
    if p[2] < 0.1:
        return None
    return [float(VIEW["focal"] * p[0] / p[2] + VIEW["cx"]), float(VIEW["focal"] * p[1] / p[2] + VIEW["cy"])]


def look(position, target, roll=0.0):
    f = np.array(target, float) - position
    f /= np.linalg.norm(f)
    right = np.cross(f, (0, 0, 1.0))
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(f, right), f])


def head_at(f):
    return head(O["head"], f)


def eyes(f, degrees_wide):
    """The camera at his eyes, turned like his head, as an equidistant fisheye."""
    e, axes = head_at(f)
    aim(e, axes, 1000)
    c = bpy.context.scene.camera.data
    c.type, c.panorama_type = "PANO", "FISHEYE_EQUIDISTANT"
    c.fisheye_fov = np.radians(degrees_wide)
    c.shift_x = c.shift_y = 0


def shoot(path):
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)

"""Renders a character that throws a football, as a test for inference/scene_to_4d.py,
with what is true at every frame.

    python examples/throw/render.py OUTPUT [--steps 16] [--width 1920]

It needs Blender as a module (pip install bpy scipy), and downloads two free assets: a
character of Microsoft Rocketbox (MIT) and a throw of the CMU motion capture database.

Writes in OUTPUT: rgb/, person/ and ball/ (the video, and the masks of each: their
alpha), orbit_person/ and orbit_ball/ (each alone, frozen in the first frame, from all
around, for orbit/fit_splat.py), and truth.npz. With --steps, also steps/: that many moments
of each frame, for the blur of a shutter (see examples/blur).
"""

import argparse
import math
import os
import sys
import urllib.request

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motion

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output")
parser.add_argument("--steps", type=int, default=1, help="Moments of each frame")
parser.add_argument("--width", type=int, default=1280, help="Of the video, 16:9")
args = parser.parse_args()
STEPS = args.steps
OUT = os.path.abspath(args.output)
ROCKETBOX = (
    "https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/"
    "0943055db6ec570bcef9f2c8b41c9e5467c808f9/Assets/Avatars/Adults/Male_Adult_13/"
)
CMU = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/"
FILES = {"Male_Adult_13.fbx": ROCKETBOX + "Export/Male_Adult_13.fbx"}
for part in ("head", "body"):
    for kind in ("color", "normal"):
        name = f"m010_{part}_{kind}.tga"
        FILES[name] = ROCKETBOX + "Textures/" + name
FILES["throw.bvh"] = CMU + "079/79_91.bvh"
A = os.path.join(OUT, "assets", "")
os.makedirs(A, exist_ok=True)
for name, url in FILES.items():
    if not os.path.exists(A + name):
        urllib.request.urlretrieve(url, A + name)

bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
bpy.ops.import_scene.fbx(filepath=A + "Male_Adult_13.fbx")
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
mesh = [o for o in bpy.data.objects if o.type == "MESH"]
arm.animation_data_clear()
mw = np.array(arm.matrix_world)
sc = np.linalg.norm(mw[:3, 0])
Rw = mw[:3, :3] / sc
names = [b.name for b in arm.data.bones]
rest = np.array([np.array(b.matrix_local) for b in arm.data.bones])
bones = [
    (
        b.name,
        names.index(b.parent.name) if b.parent else -1,
        mw[:3, :3] @ rest[i][:3, 3] + mw[:3, 3],
        Rw @ rest[i][:3, :3],
    )
    for i, b in enumerate(arm.data.bones)
]
COUNT = 46
mo = motion.solve(
    bones,
    A + "throw.bvh",
    fps=30 * STEPS,
    before=32 * STEPS + STEPS // 2,
    count=COUNT * STEPS,
    steps=STEPS,
)
MIDDLE = np.arange(COUNT) * STEPS + STEPS // 2  # of each frame, among the moments
imw = np.linalg.inv(mw)


def pose(t):
    """The character and the ball at a moment."""
    M = np.tile(np.eye(4), (len(bones), 1, 1))
    for i, b in enumerate(bones):
        M[i, :3, :3] = Rw.T @ mo["D"][t, i] @ b[3]
        M[i, :3, 3] = (imw @ np.append(mo["H"][t, i], 1))[:3]
    for i, (n, p, _, _) in enumerate(bones):
        base = rest[i] if p < 0 else M[p] @ np.linalg.inv(rest[p]) @ rest[i]
        arm.pose.bones[n].matrix_basis = Matrix(np.linalg.inv(base) @ M[i])
    ball.matrix_world = (
        Matrix.Translation(Vector(mo["ball_center"][t]))
        @ Matrix(mo["ball_rotation"][t]).to_4x4()
    )
    bpy.context.view_layer.update()


img = lambda n, cs="sRGB": (
    lambda i: (setattr(i.colorspace_settings, "name", cs), i)[1]
)(bpy.data.images.load(A + n + ".tga", check_existing=True))
for m in mesh:
    for sl in m.material_slots:
        part = "head" if "head" in sl.material.name.lower() else "body"
        M = bpy.data.materials.new(part)
        M.use_nodes = True
        nt = M.node_tree
        b = nt.nodes["Principled BSDF"]
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img(f"m010_{part}_color")
        nt.links.new(t.outputs[0], b.inputs["Base Color"])
        if "opac" in sl.material.name.lower():
            nt.links.new(t.outputs[1], b.inputs["Alpha"])
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = img(f"m010_{part}_normal", "Non-Color")
        k = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(n.outputs[0], k.inputs["Color"])
        nt.links.new(k.outputs[0], b.inputs["Normal"])
        b.inputs["Roughness"].default_value = 0.55
        b.inputs["Specular IOR Level"].default_value = 0.3
        sl.material = M


# The football: a pointed ellipsoid along X, with white bands, seams, and laces on +Y.
def football(nu=128, nv=96):
    L, r = motion.BALL
    u = np.linspace(-1, 1, nu + 1)
    v = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    rad = r * (1 - np.abs(u) ** 2.1) ** 0.78
    V = []
    C = []
    for i, x in enumerate(u):
        for a in v:
            V.append((x * L, rad[i] * np.cos(a), rad[i] * np.sin(a)))
            d = np.angle(np.exp(1j * a))
            c = (0.3, 0.115, 0.045)
            seam = min(
                (abs(np.angle(np.exp(1j * (a - k * np.pi / 2)))) for k in range(4))
            )
            if seam < 0.03:
                c = (0.12, 0.05, 0.02)
            if 0.58 < abs(x) < 0.7 and abs(d) < 1.75:
                c = (0.85, 0.85, 0.82)
            if abs(x) < 0.36 and abs(d) < 0.055:
                c = (0.9, 0.9, 0.88)
            if abs(x) < 0.33 and abs(d) < 0.2 and (x * 24 % 2 < 0.8):
                c = (0.9, 0.9, 0.88)
            C.append((*c, 1))
    F = [
        (
            i * nv + j,
            i * nv + (j + 1) % nv,
            (i + 1) * nv + (j + 1) % nv,
            (i + 1) * nv + j,
        )
        for i in range(nu)
        for j in range(nv)
    ]
    me = bpy.data.meshes.new("ball")
    me.from_pydata(V, [], [f[::-1] for f in F])
    me.polygons.foreach_set("use_smooth", [True] * len(F))
    at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.array(C).ravel())
    o = bpy.data.objects.new("ball", me)
    S.collection.objects.link(o)
    M = bpy.data.materials.new("ball")
    M.use_nodes = True
    nt = M.node_tree
    b = nt.nodes["Principled BSDF"]
    a = nt.nodes.new("ShaderNodeVertexColor")
    a.layer_name = "Col"
    nt.links.new(a.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.6
    me.materials.append(M)
    return (o, np.array(V), np.array(C)[:, :3])


ball, ballV, ballC = football()
wd = bpy.data.worlds.new("w")
S.world = wd
wd.use_nodes = True
bg = wd.node_tree.nodes["Background"]
bg.inputs[0].default_value = (1, 0.97, 0.93, 1)
bg.inputs[1].default_value = 0.8


def light(p, e, s, to):
    l = bpy.data.lights.new("l", "AREA")
    l.energy = e
    l.size = s
    o = bpy.data.objects.new("l", l)
    S.collection.objects.link(o)
    o.location = p
    o.rotation_euler = (Vector(to) - Vector(p)).to_track_quat("-Z", "Y").to_euler()


cam = bpy.data.cameras.new("c")
co = bpy.data.objects.new("c", cam)
S.collection.objects.link(co)
S.camera = co
r = S.render
r.engine = "CYCLES"
S.cycles.use_denoising = True
S.view_settings.view_transform = "Standard"
r.film_transparent = True
r.image_settings.color_mode = "RGBA"
r.use_persistent_data = True
gpu = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        gpu.compute_device_type = kind
        gpu.get_devices()
    except TypeError:
        continue
    for device in gpu.devices:
        device.use = device.type == kind
    if any(device.use for device in gpu.devices):
        S.cycles.device = "GPU"
        S.cycles.denoising_use_gpu = True
        break


def look(p, to, fov):
    co.location = p
    co.rotation_euler = (Vector(to) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    cam.sensor_fit = "HORIZONTAL"
    cam.angle = fov


vd = mo["velocity"] * [1, 1, 0]
vd /= np.linalg.norm(vd)
side = np.array([vd[1], -vd[0], 0])
mid = mo["H"][MIDDLE[0], 0] + vd * 1.95
mid[2] = 1.12
az = math.radians(22)
w = side * math.cos(az) + vd * math.sin(az)
p = mid + w * 7.6 + [0, 0, 0.5]
FOV = math.radians(44)
W, HH = (args.width, args.width * 9 // 16)
light(mid + w * 5 + [0, 0, 3] - vd * 2, 380, 2, mid)
light(mid - side * 4 + [0, 0, 3], 160, 2, mid)
light(mid + side * 3 + vd * 4 + [0, 0, 2.5], 160, 2, mid)
look(p, mid, FOV)
bpy.context.view_layer.update()
f = W / 2 / math.tan(FOV / 2)
cw = np.array(co.matrix_world)
Rc = np.diag([1, -1, -1]) @ cw[:3, :3].T
view = np.eye(4)
view[:3, :3] = Rc
view[:3, 3] = -Rc @ cw[:3, 3]
KK = np.array([[f, 0, W / 2], [0, f, HH / 2], [0, 0, 1]])


def verts():
    """(V, 3) vertices of the character, as posed."""
    d = bpy.context.evaluated_depsgraph_get()
    out = []
    for m in mesh:
        e = m.evaluated_get(d)
        q = e.to_mesh()
        c = np.empty(3 * len(q.vertices))
        q.vertices.foreach_get("co", c)
        X = np.array(e.matrix_world)
        out.append(c.reshape(-1, 3) @ X[:3, :3].T + X[:3, 3])
        e.to_mesh_clear()
    return np.concatenate(out)


def render(folder, t, samples, hide=(), hold=()):
    """One picture, without some objects, or with holes where they hide the others."""
    for o in (*mesh, ball):
        o.hide_render = o in hide
        o.is_holdout = o in hold
    S.cycles.samples = samples
    r.filepath = os.path.join(OUT, folder, f"{t:03d}.png")
    bpy.ops.render.render(write_still=True)


# What is true: the character's vertices, the ball, the camera.
V = []
for t in MIDDLE:
    pose(t)
    V.append(verts())
np.savez_compressed(
    os.path.join(OUT, "truth.npz"),
    verts=np.array(V, "f4"),
    view=view,
    K=KK,
    ball_center=mo["ball_center"][MIDDLE],
    ball_rotation=mo["ball_rotation"][MIDDLE],
    ball_verts=ballV,
    hand=mo["hand"][MIDDLE],
    palm=mo["palm"][MIDDLE],
    release=mo["release"] // STEPS,
    joints=mo["H"][MIDDLE],
    joint_names=np.array(names),
)

# The video, and where each one is seen in it.
r.resolution_x, r.resolution_y = (W, HH)
for t in range(COUNT):
    pose(MIDDLE[t])
    render("rgb", t, 48)
    render("person", t, 8, hold=(ball,))
    render("ball", t, 8, hold=mesh)
if STEPS > 1:
    S.cycles.use_denoising = False  # their average has less noise
    for t in range(COUNT * STEPS):
        pose(t)
        render("steps", t, 12)
    S.cycles.use_denoising = True

# The orbits, clockwise from the side of the camera of the video.
r.resolution_x = r.resolution_y = 768
pose(MIDDLE[0])
start = p - mid
start = math.atan2(start[1], start[0])
lo, hi = V[0].min(axis=0), V[0].max(axis=0)
views = {
    "person": ((lo + hi) / 2, float((hi - lo).max()), 4, (ball,)),
    "ball": (mo["ball_center"][MIDDLE[0]], 2 * motion.BALL[0], 12, mesh),
}
for name, (middle, height, up, hide) in views.items():
    if name == "ball":  # it will turn: no light of one side on it
        bg.inputs[1].default_value = 1.0
        for o in bpy.data.objects:
            o.hide_render = o.type == "LIGHT" or o.hide_render
    fov, up = math.radians(33.4), math.radians(up)
    distance = height / 2 / 0.86 / math.tan(fov / 2)
    for i in range(73):
        a = start - 2 * math.pi * i / 72
        way = np.array(
            [math.cos(a) * math.cos(up), math.sin(a) * math.cos(up), math.sin(up)]
        )
        look(middle + distance * way, middle, fov)
        render(f"orbit_{name}", i, 48, hide=hide)
print("DONE")

"""Puts a recorded throw (BVH) on the skeleton of a character, and adds the ball: held in
the palm, then on a parabola, with a spin. Metres, Z up."""

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d


def load(f):
    L = open(f).read().split("\n")
    names = []
    par = []
    off = []
    ch = []
    st = []
    cur = None
    for n, l in enumerate(L):
        w = l.split()
        if not w:
            continue
        if w[0] in ("ROOT", "JOINT", "End"):
            names.append(w[1] if w[0] != "End" else names[-1] + "_end")
            par.append(st[-1] if st else -1)
            off.append(None)
            ch.append([])
            cur = len(names) - 1
        elif w[0] == "{":
            st.append(cur)
        elif w[0] == "}":
            st.pop()
        elif w[0] == "OFFSET":
            off[cur] = np.array(w[1:4], float)
        elif w[0] == "CHANNELS":
            ch[cur] = w[2:]
        elif w[0] == "Frames:":
            N = int(w[1])
        elif w[0] == "Frame":
            dt = float(w[2])
            M = np.array([x.split() for x in L[n + 1 : n + 1 + N]], float)
            break
    return (names, par, off, ch, dt, M)


def fk(names, par, off, ch, M):

    def R(a, d):
        c, s = (np.cos(np.radians(d)), np.sin(np.radians(d)))
        o, z = (np.ones_like(c), np.zeros_like(c))
        m = {
            "X": [o, z, z, z, c, -s, z, s, c],
            "Y": [c, z, s, z, o, z, -s, z, c],
            "Z": [c, -s, z, s, c, z, z, z, o],
        }[a]
        return np.stack(m, -1).reshape(-1, 3, 3)

    T = len(M)
    G = []
    P = []
    k = 0
    for i in range(len(names)):
        r = np.tile(np.eye(3), (T, 1, 1))
        t = np.tile(off[i], (T, 1)).astype(float)
        for c in ch[i]:
            v = M[:, k]
            k += 1
            if "position" in c:
                t[:, "XYZ".index(c[0])] = v + (
                    0 if par[i] < 0 else off[i]["XYZ".index(c[0])]
                )
            else:
                r = r @ R(c[0], v)
        if par[i] < 0:
            G.append(r)
            P.append(t)
        else:
            G.append(G[par[i]] @ r)
            P.append(P[par[i]] + np.einsum("tij,tj->ti", G[par[i]], t))
    return (np.stack(P, 1), np.stack(G, 1))


K = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
BALL = np.array([0.14, 0.085])


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def mini(a, b):
    a, b = (unit(a), unit(b))
    c = np.cross(a, b)
    n = np.linalg.norm(c)
    return (
        np.eye(3)
        if n < 1e-08
        else R.from_rotvec(c / n * np.arctan2(n, a @ b)).as_matrix()
    )


def frame(a, b):
    x = unit(a)
    z = unit(np.cross(a, b))
    return np.stack([x, np.cross(z, x), z], 1)


MAP = {
    "Pelvis": "Hips",
    "Spine": "Hips",
    "Spine1": "LowerBack",
    "Spine2": "Spine1",
    "Neck": "Neck1",
    "Head": "Head",
}
for s, S in (("L", "Left"), ("R", "Right")):
    MAP.update(
        {
            f"{s} Clavicle": S + "Shoulder",
            f"{s} UpperArm": S + "Arm",
            f"{s} Forearm": S + "ForeArm",
            f"{s} Hand": S + "Hand",
            f"{s} Thigh": S + "UpLeg",
            f"{s} Calf": S + "Leg",
            f"{s} Foot": S + "Foot",
            f"{s} Toe0": S + "ToeBase",
        }
    )
NEXT = {"UpperArm": "Forearm", "Forearm": "Hand", "Thigh": "Calf", "Calf": "Foot"}
SRC = {"UpperArm": "ForeArm", "Forearm": "Hand", "Thigh": "Leg", "Calf": "Foot"}


def solve(bones, capture, fps=30, before=32, count=46, speed=1.25, steps=1):
    """bones: [(name, parent index, head (3,), rotation (3,3))] at rest, in the scene frame.
    steps: samples for each frame of a video (fps, before and count are of the samples)."""
    N, p, o, c, dt, M = load(capture)
    P, G = fk(N, p, o, c, M)
    P = P @ K.T
    G = K @ G @ K.T
    ix = {n: i for i, n in enumerate(N)}
    B = {b[0].replace("Bip01 ", ""): i for i, b in enumerate(bones)}
    head = np.array([b[2] for b in bones])
    leg = head[B["L Thigh"], 2] - head[B["L Foot"], 2]
    src = P[0, ix["LeftUpLeg"], 2] - P[0, ix["LeftFoot"], 2]
    s = leg / src
    h = gaussian_filter1d(P[:, ix["RightHand"]] * s, 2, axis=0)
    v = np.gradient(h, dt, axis=0)
    sp = np.linalg.norm(v, axis=1)
    sp[:10] = 0
    rel = int(sp.argmax())
    up = np.degrees(np.arcsin(v[:, 2] / np.maximum(np.linalg.norm(v, axis=1), 1e-06)))
    rel = next((i for i in range(rel - 12, rel + 40) if up[i] < 28))
    t = rel + (np.arange(count) - before) / fps / dt
    t0 = np.floor(t).astype(int)
    w = (t - t0)[:, None]
    pos = (P[t0] * (1 - w[..., None]) + P[t0 + 1] * w[..., None]) * s
    g = np.stack(
        [
            (
                R.from_matrix(G[t0, i])
                * R.from_rotvec(
                    w
                    * (
                        R.from_matrix(G[t0, i]).inv() * R.from_matrix(G[t0 + 1, i])
                    ).as_rotvec()
                )
            ).as_matrix()
            for i in range(len(N))
        ],
        1,
    )
    C = {}
    for n, S in MAP.items():
        k = n.split(" ")[-1]
        C[n] = np.eye(3)
        side = n[:2]
        L = "Left" if side == "L " else "Right"
        if k in NEXT:
            C[n] = mini(
                head[B[side + NEXT[k]]] - head[B[n]], K @ np.array(o[ix[L + SRC[k]]])
            )
        if k == "Hand":
            a = frame(
                head[B[side + "Finger2"]] - head[B[n]],
                head[B[side + "Finger1"]] - head[B[side + "Finger4"]],
            )
            b = frame(
                K @ np.array([1.0 if L == "Left" else -1.0, 0, 0]),
                K @ np.array([0, 0, 1.0]),
            )
            C[n] = b @ a.T
    hr = head[B["R Hand"]]
    f = unit(head[B["R Finger2"]] - hr)
    r = head[B["R Finger1"]] - head[B["R Finger4"]]
    r = unit(r - r @ f * f)
    n = np.cross(r, f)
    hold = np.clip((before + 0.5 * steps - np.arange(count)) / (2.0 * steps), 0, 1)
    D = np.zeros((count, len(bones), 3, 3))
    H = np.zeros((count, len(bones), 3))
    for i, (name, par, x, _) in enumerate(bones):
        k = name.replace("Bip01 ", "")
        if k in MAP:
            D[:, i] = g[:, ix[MAP[k]]] @ C[k]
        elif k.startswith("R Finger"):
            j = k[8:]
            ang = 12 if len(j) == 1 else 32
            if j[0] == "0":
                ang = 10
            ax = np.cross(f, n)
            A = R.from_rotvec(
                np.radians(hold * ang + (1 - hold) * 6)[:, None] * ax
            ).as_matrix()
            D[:, i] = D[:, par] @ A
        elif par >= 0:
            D[:, i] = D[:, par]
        else:
            D[:, i] = np.eye(3)
        H[:, i] = (
            pos[:, ix["Hips"]] + (head[i] - head[B["Pelvis"]])
            if par < 0
            else H[:, par] + np.einsum("tij,j->ti", D[:, par], x - head[par])
        )
    ground = min(H[:, B["L Toe0"], 2].min(), H[:, B["R Toe0"], 2].min())
    H[:, :, 2] -= ground
    hand, Dh = (H[:, B["R Hand"]], D[:, B["R Hand"]])
    where = hr + 0.1 * f + (BALL[1] + 0.022) * n
    held = hand + np.einsum("tij,j->ti", Dh, where - hr)
    vb = (
        np.gradient(gaussian_filter1d(held, 0.7 * steps, axis=0), 1 / fps, axis=0)[before]
        * speed
    )
    axis = unit(vb)
    nn = Dh[before] @ n
    a = unit(axis - axis @ nn * nn * 0.6)
    spin = np.cross(a, [0, 0, 1.0])
    spin = unit(spin)
    Q = np.stack([a, np.cross(-spin, a) * 1.0, spin], 1)
    if np.linalg.det(Q) < 0:
        Q[:, 2] *= -1
    rot = np.einsum("tij,jk->tik", Dh @ Dh[before].T, Q)
    cen = held.copy()
    for i in range(before + 1, count):
        q = (i - before) / fps
        cen[i] = held[before] + vb * q - np.array([0, 0, 4.905]) * q * q
        d = mini(axis, vb - np.array([0, 0, 9.81]) * q)
        turn = R.from_rotvec(d @ a * (2 * np.pi * 4.5 * q)).as_matrix()
        rot[i] = turn @ d @ Q
    return dict(
        D=D,
        H=H,
        ball_center=cen,
        ball_rotation=rot,
        release=before,
        velocity=vb,
        hand=hand,
        palm=np.einsum("tij,j->ti", Dh, n),
        peak=sp.max(),
        src=rel,
    )

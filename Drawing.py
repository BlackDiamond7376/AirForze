"""Drawing AR: a hand-controlled physics sandbox.
Pinch empty space = draw          Pinch a shape = grab and move it
Two hands pinch one shape = resize and rotate
Open hand = push hanging shapes   Drop a shape on the bin = delete
Draw or drop a shape across another one = it hooks on and hangs
"""
import colorsys
import copy as copier
import json
import os
import queue
import random
import threading
import time
import urllib.request
import zipfile

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PHONE_URL = "http://YOUR_PHONE_IP:4747/video"  # IP shown in DroidCam
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
# Press N in the window to try the next camera, P for the phone address
CAMERA = 0
MIC = None  # microphone number (None = Windows default)
W, H = 1280, 720
GRAVITY = 2200
COLORS = [(255, 220, 0), (200, 60, 255), (90, 255, 90), (0, 160, 255), (80, 80, 255), (255, 255, 255), None]  # None = rainbow
sparks = []
HELP = ["Pinch empty space: draw    Pinch a shape: move    Both hands: resize + rotate",
        "Hand near / far: depth    Let go moving: throw    Point one finger: laser",
        "Say: magnet / repel / gravity / spin / solid / rope / hologram + ON or OFF",
        "Say: spin slow / normal / fast   black hole   lightning   clear",
        "Keys: O spin  1 2 3 speed  G gravity  M magnet  E repel  H hide  Q quit"]


def ink(color):
    if COLORS[color]:
        return COLORS[color]
    r, g, b = colorsys.hsv_to_rgb(time.time() * 0.25 % 1, 0.85, 1)
    return (int(b * 255), int(g * 255), int(r * 255))


def burst(pos, color, count=30):
    for _ in range(count):
        sparks.append([pos[0], pos[1], random.uniform(-9, 9), random.uniform(-11, 6), random.randint(12, 26), color])


def rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


VIEW = [0.0, 0.0]  # yaw, pitch of the 3D view
DEPTH = 1200.0


def view_matrix():
    yaw, pitch = VIEW
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    return rx @ ry


def view(points):
    """World points (x, y) or (x, y, z) to screen pixels."""
    p = np.atleast_2d(np.array(points, float))
    if p.shape[1] == 2:
        p = np.c_[p, np.zeros(len(p))]
    q = (p - (W / 2, H / 2, 0)) @ view_matrix().T
    return q[:, :2] * (DEPTH / np.maximum(DEPTH + q[:, 2], 200))[:, None] + (W / 2, H / 2)


def unview(screen):
    """Screen pixels back onto the flat drawing sheet, so hands still line up."""
    m = view_matrix()
    out = []
    for u in np.atleast_2d(screen) - (W / 2, H / 2):
        out.append(np.linalg.solve(DEPTH * m[:2, :2] - np.outer(u, m[2, :2]), u * DEPTH))
    return np.array(out) + (W / 2, H / 2)


def lift(screen, depth):
    """A point under your finger, at a given depth, as a real 3D world point."""
    q = np.r_[(np.array(screen) - (W / 2, H / 2)) * (DEPTH + depth) / DEPTH, depth]
    return q @ view_matrix() + (W / 2, H / 2, 0)


def draw_floor(frame, shapes):
    """Grid and shadows so you can see depth when the view is turned."""
    for x in range(0, W + 1, 160):
        cv2.line(frame, px((x, H - 10, -300)), px((x, H - 10, 500)), (150, 150, 150), 1, cv2.LINE_AA)
    for z in range(-300, 501, 100):
        cv2.line(frame, px((0, H - 10, z)), px((W, H - 10, z)), (150, 150, 150), 1, cv2.LINE_AA)
    for shape in shapes:
        shadow = shape.points3()
        shadow[:, 1] = H - 10
        cv2.polylines(frame, [view(shadow).astype(np.int32)], False, (40, 40, 40), 5, cv2.LINE_AA)


def px(point):
    return tuple(map(int, view(point)[0]))


SPIN = {"on": True, "speed": 0.5, "angle": 0.0}
SPEEDS = {"slow": 0.5, "normal": 1.2, "fast": 3.0}


class Shape:
    falls, safe, dies = False, 0, None  # used by the laser and lightning
    z, vz, drawn = 0.0, 0.0, False

    def __init__(self, points, color):
        self.phase = SPIN["angle"]  # so a new shape starts facing you
        points = np.array(points, float)
        self.relz = np.zeros(len(points))
        if points.shape[1] == 3:
            self.z = points[:, 2].mean()
            self.relz, points = points[:, 2] - self.z, points[:, :2]
        self.pos = points.mean(axis=0)
        self.rest = points - self.pos
        self.angle, self.spin, self.vel = 0.0, 0.0, np.zeros(2)
        self.color, self.width = color, 1.0
        self.parent, self.hook = None, 0  # shape it hangs from
        self.pinned, self.home = False, None

    def points(self):
        return self.pos + self.rest @ rot(self.angle).T

    def turn(self):
        return SPIN["angle"] - self.phase

    def points3(self):  # spins about its own upright axis
        p = self.points()
        x, a = p[:, 0] - self.pos[0], self.turn()
        return np.c_[self.pos[0] + x * np.cos(a) - self.relz * np.sin(a), p[:, 1],
                     self.z + x * np.sin(a) + self.relz * np.cos(a)]

    def gaps(self, p):  # measured on screen, so depth never stops you grabbing
        return np.linalg.norm(view(self.points3()) - view(p), axis=1)

    def distance(self, p):
        return self.gaps(p).min()

    def nearest(self, p):
        return int(self.gaps(p).argmin())

    def strokes(self):
        return [self.points3()]


class Solid(Shape):
    """A spinning 3D wireframe. It behaves like a ball in the physics."""
    def __init__(self, kind, center, color, radius=90):
        t = np.linspace(0, 2 * np.pi, 48)
        super().__init__(center + radius * np.c_[np.cos(t), np.sin(t)], color)
        if kind == "cube":
            v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
            paths = [[a, b] for a in v for b in v if a < b and sum(i != j for i, j in zip(a, b)) == 1]
            paths = np.array(paths, float) * 0.62
        elif kind == "pyramid":
            base = [(-1, .7, -1), (1, .7, -1), (1, .7, 1), (-1, .7, 1)]
            paths = [[base[i], base[(i + 1) % 4]] for i in range(4)] + [[b, (0, -1, 0)] for b in base]
            paths = np.array(paths, float) * 0.7
        else:  # sphere: rings of longitude and latitude
            paths = [np.c_[np.cos(t) * np.cos(a), np.sin(t), np.cos(t) * np.sin(a)] for a in np.arange(0, 3.1, np.pi / 4)]
            paths += [np.c_[np.cos(t) * c, np.full(48, y), np.sin(t) * c] for y, c in ((-.6, .8), (0, 1), (.6, .8))]
        self.paths = [np.array(p, float) for p in paths]
        if kind == "cube":
            corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
            self.faces = [np.insert(corners, axis, side, axis=1) * 0.62 for axis in range(3) for side in (-1, 1)]
        elif kind == "pyramid":
            b = np.array(base, float) * 0.7
            self.faces = [b] + [np.array([b[i], b[(i + 1) % 4], (0, -0.7, 0)]) for i in range(4)]
        else:
            def at(lat, lon):
                return (np.cos(lat) * np.cos(lon), np.sin(lat), np.cos(lat) * np.sin(lon))
            lats, lons = np.linspace(-np.pi / 2, np.pi / 2, 11), np.linspace(0, 2 * np.pi, 17)
            self.faces = [np.array([at(a, c), at(a, d), at(b, d), at(b, c)])
                          for a, b in zip(lats, lats[1:]) for c, d in zip(lons, lons[1:])]

    def strokes(self):
        radius = np.linalg.norm(self.rest, axis=1).mean()
        a = self.turn() + 0.7
        ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        rx = np.array([[1, 0, 0], [0, .9, -.436], [0, .436, .9]])
        out = []
        for path in self.paths:
            p = path @ ry.T @ rx.T
            out.append(np.c_[self.pos + p[:, :2] * radius @ rot(self.angle).T, self.z + p[:, 2] * radius])
        return out


def preset(name, center, color):
    """Ready-made shapes for voice commands."""
    if name in ("cube", "pyramid", "sphere"):
        return Solid(name, center, color)
    t = np.linspace(0, 2 * np.pi, 80)
    if name == "circle":
        p = np.c_[np.cos(t), np.sin(t)] * 80
    elif name == "heart":
        p = np.c_[16 * np.sin(t) ** 3, -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))] * 5.5
    elif name == "line":
        p = np.c_[np.linspace(-150, 150, 50), np.zeros(50)]
    else:  # square, triangle, star
        n = {"square": 4, "triangle": 3, "star": 10}[name]
        a = np.arange(n + 1) * 2 * np.pi / n - np.pi / (2 if name != "square" else 4)
        r = np.where(np.arange(n + 1) % 2, 42, 100) if name == "star" else np.full(n + 1, 100)
        corners = np.c_[np.cos(a) * r, np.sin(a) * r]
        k = np.linspace(0, n, n * 20 + 1)
        p = np.c_[np.interp(k, np.arange(n + 1), corners[:, 0]), np.interp(k, np.arange(n + 1), corners[:, 1])]
    return Shape(center + p, color)


# offline voice control
VOICE_NAME = "vosk-model-small-en-in-0.4"  # Indian English
SHAPES = ["circle", "square", "triangle", "star", "heart", "line", "cube", "pyramid", "sphere"]
COLOR_WORDS = ["blue", "pink", "green", "orange", "red", "white", "rainbow"]
KEY_WORDS = {"clear": "c", "clear it": "c", "undo": "z", "redo": "y", "black hole": "b", "lightning": "u",
             "cut ropes": "x", "save photo": "s", "help": "h", "next camera": "n", "front view": "0",
             "close program": "q"}
SWITCHES = ["magnet", "repel", "gravity", "zero gravity", "slow motion", "rope", "spin", "solid", "hologram"]
PHRASES = [f"{name} {state}" for name in SWITCHES for state in ("on", "off")] + [f"spin {v}" for v in SPEEDS]
heard = queue.Queue()


def listen():
    try:
        import sounddevice as sd
        import vosk
        folder = os.path.join(HERE, VOICE_NAME)
        if not os.path.isdir(folder):
            print("Downloading voice model (first run only)...")
            urllib.request.urlretrieve(f"https://alphacephei.com/vosk/models/{VOICE_NAME}.zip", folder + ".zip")
            zipfile.ZipFile(folder + ".zip").extractall(HERE)
        vosk.SetLogLevel(-1)
        words = SHAPES + COLOR_WORDS + list(KEY_WORDS) + PHRASES + ["bigger", "smaller", "delete", "pin", "explode", "rain"]
        rec = vosk.KaldiRecognizer(vosk.Model(folder), 16000, json.dumps(words + ["[unk]"]))
        audio = queue.Queue()
        with sd.RawInputStream(samplerate=16000, blocksize=2000, dtype="int16", channels=1, device=MIC,
                               callback=lambda data, *_: audio.put(bytes(data))):
            print("Voice ready. Say: circle, cube, clear...")
            while True:
                if rec.AcceptWaveform(audio.get()):
                    text = json.loads(rec.Result())["text"]
                    if text in words:
                        heard.put(text)
    except Exception as error:
        print("Voice control is off:", error)


def make_shape(raw, color):
    """Smooth a 3D finger path, space its points evenly and close near-loops."""
    raw = np.array(raw, float)
    for _ in range(2):
        if len(raw) > 4:
            raw[1:-1] = (raw[:-2] + raw[1:-1] * 2 + raw[2:]) / 4
    step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    length = step[-1]
    if length < 30:
        return None
    loop = np.linalg.norm(raw[0] - raw[-1]) < min(120, length * 0.2)
    if loop:
        step = np.r_[step, length + np.linalg.norm(raw[-1] - raw[0])]
        raw = np.vstack([raw, raw[0]])
    at = np.linspace(0, step[-1], max(int(step[-1] / 7), 8))
    path = np.c_[tuple(np.interp(at, step, raw[:, k]) for k in range(3))]
    if loop:  # snap round loops to a clean circle, keeping their tilt in depth
        middle = path[:, :2].mean(axis=0)
        radius = np.linalg.norm(path[:, :2] - middle, axis=1)
        if radius.std() < radius.mean() * 0.12:
            t = np.linspace(0, 2 * np.pi, len(path))
            ring = middle + radius.mean() * np.c_[np.cos(t), np.sin(t)]
            plane = np.linalg.lstsq(np.c_[path[:, :2], np.ones(len(path))], path[:, 2], rcond=None)[0]
            path = np.c_[ring, np.c_[ring, np.ones(len(ring))] @ plane]
    shape = Shape(path, color)
    shape.drawn = True
    return shape


def descends_from(shape, other):
    while shape is not None:
        if shape is other:
            return True
        shape = shape.parent
    return False


def try_hook(shape, shapes):
    """If the lines cross a higher shape, hang from it."""
    pts = shape.points()
    for other in shapes:
        if other is shape or other.pos[1] >= shape.pos[1] or descends_from(other, shape):
            continue
        gaps = np.linalg.norm(pts[:, None] - other.points()[None], axis=2)
        if gaps.min() < 12 and abs(shape.z - other.z) < 90:
            shape.parent = other
            shape.hook = int(pts[:, 1].argmin())  # its top point
            burst(pts[shape.hook], ink(shape.color))
            return


class Rope:
    def __init__(self, a, ia, b, ib, nail, length):
        self.a, self.ia, self.b, self.ib, self.nail, self.length = a, ia, b, ib, nail, length

    def ends(self):
        return self.a.points()[self.ia], self.nail if self.b is None else self.b.points()[self.ib]


def is_support(s, shapes, ropes):
    """Holds something up, so it stays put (and springs back if pushed)."""
    if s.parent is not None or any(r.b is s for r in ropes):
        return False
    return any(c.parent is s for c in shapes) or any(r.a is s and r.b is not None for r in ropes)


def inertia(s):
    return max((s.rest ** 2).sum(axis=1).mean(), 100)


def pull(s, index, target, share):
    """Move and turn a shape so that one of its points goes toward target."""
    r = rot(s.angle) @ s.rest[index]
    side = np.array((-r[1], r[0]))
    push = np.linalg.solve(np.eye(2) + np.outer(side, side) / inertia(s), target - (s.pos + r)) * share
    s.pos = s.pos + push
    s.angle += (side @ push) / inertia(s)


def physics(shapes, ropes, held, gravity_all, zero_g, dt):
    h = dt / 6
    if h <= 0:
        return
    for _ in range(6):
        moving = [s for s in shapes if s not in held and not s.pinned]
        before = {s: (s.pos.copy(), s.angle) for s in moving}
        for s in moving:
            roped = any(s is r.a or s is r.b for r in ropes)
            if is_support(s, shapes, ropes):
                if s.home is None:
                    s.home = s.pos.copy()
                s.vel = (s.vel + (s.home - s.pos) * 60 * h) * 0.96
                s.spin *= 0.97
            elif not zero_g and (gravity_all or s.parent is not None or roped or s.falls):
                s.vel = s.vel + (0, GRAVITY * h)
            else:
                s.vel, s.spin = s.vel * 0.995, s.spin * 0.995
            s.pos = s.pos + s.vel * h
            s.angle += s.spin * h
        for s in moving:
            if s.parent is not None:
                ring = s.parent.points()
                pull(s, s.hook, ring[ring[:, 1].argmax()] - (0, 14), 1)
        for r in ropes:
            p, q = r.ends()
            gap = np.linalg.norm(q - p)
            if gap <= r.length:
                continue
            fix = (q - p) / gap * (gap - r.length)
            a_free, b_free = r.a in moving, r.b in moving
            share = 0.5 if a_free and b_free else 1
            if a_free:
                pull(r.a, r.ia, p + fix * share, 1)
            if b_free:
                pull(r.b, r.ib, q - fix * share, 1)
        for s in moving:
            old_pos, old_angle = before[s]
            vel = (s.pos - old_pos) / h
            s.spin = (s.angle - old_angle) / h * 0.997
            pts = s.points()
            for axis, limit in ((0, W), (1, H)):  # bounce off all four edges
                over = min(pts[:, axis].min() - 5, 0) + max(pts[:, axis].max() - (limit - 5), 0)
                if over:
                    s.pos[axis] -= over
                    if vel[axis] * over > 0:
                        vel[axis] *= -0.45
                    vel[1 - axis] *= 0.98
                    s.spin *= 0.95
            speed = np.linalg.norm(vel)
            s.vel = vel * min(1, 3500 / max(speed, 1)) * 0.998


def paddle(shapes, held, now_hand, old_hand, dt):
    """An open hand is a solid paddle, checked along its whole path."""
    def samples(p):
        return np.vstack([p, (p + p[0]) / 2])
    cur, old = samples(now_hand), samples(old_hand)
    path = np.vstack([old + (cur - old) * t for t in (0, 0.25, 0.5, 0.75, 1)])
    swing = (cur - old).mean(axis=0) / max(dt, 0.01)
    for s in shapes:
        if s in held or s.pinned:
            continue
        pts = s.points()
        gaps = np.linalg.norm(pts[:, None] - path[None], axis=2)
        i, j = np.unravel_index(gaps.argmin(), gaps.shape)
        if gaps[i, j] > 30:
            continue
        away = s.pos - cur.mean(axis=0)
        away = away / max(np.linalg.norm(away), 1)
        kick = away * max((swing - s.vel) @ away, 0) * 1.3 + (swing - s.vel) * 0.3
        r = pts[i] - s.pos
        s.vel = s.vel + kick + away * 60
        s.spin += float(np.clip((r[0] * kick[1] - r[1] * kick[0]) / inertia(s) * 0.5, -6, 6))


def collide(shapes, ropes, held, gravity_all):
    for s in shapes:
        if s in held or s.pinned or s.parent is not None or is_support(s, shapes, ropes):
            continue
        if not gravity_all and np.linalg.norm(s.vel) < 120:
            continue  # resting shapes may overlap while gravity is off
        for other in shapes:
            if other is s or other.parent is s or abs(s.z - other.z) > 90:
                continue
            a, b = s.points(), other.points()
            gaps = np.linalg.norm(a[:, None] - b[None], axis=2)
            i, j = np.unravel_index(gaps.argmin(), gaps.shape)
            if gaps[i, j] < 20:
                away = a[i] - b[j]
                if np.linalg.norm(away) < 1:
                    away = s.pos - other.pos
                away = away / max(np.linalg.norm(away), 1e-6)
                s.pos = s.pos + away * (20 - gaps[i, j]) * 0.6
                into = min((s.vel - other.vel) @ away, 0)
                s.vel = s.vel - away * into * 0.8
                if not other.pinned and other not in held:
                    other.vel = other.vel + away * into * 0.6


def depth_of(s):
    d, p = 0, s.parent
    while p is not None:
        d, p = d + 1, p.parent
    return d


SOLID = [False]  # D key or say "solid" to switch


def closed(s):
    return len(s.rest) >= 8 and np.linalg.norm(s.rest[0] - s.rest[-1]) < 15


def is_solid(s):
    return isinstance(s, Solid) or (closed(s) and (SOLID[0] or not s.drawn))


def faces_of(s):
    """One solid body for a shape: a list of faces, each an array of 3D corners."""
    radius = np.linalg.norm(s.rest, axis=1).mean()
    a = -s.turn() - (0.7 if isinstance(s, Solid) else 0)
    spin = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    tilt = np.array([[1, 0, 0], [0, .92, -.39], [0, .39, .92]])
    if isinstance(s, Solid):
        faces = [f * radius for f in s.faces]
    else:  # give the drawn outline thickness
        outline = s.rest[:-1]
        depth = max(radius * 0.35, 18)
        front = np.c_[outline, s.relz[:-1] - depth]
        back = np.c_[outline, s.relz[:-1] + depth]
        faces = [np.array([front[i], front[i - 1], back[i - 1], back[i]]) for i in range(len(outline))]
        faces += [front, back]
    turn = rot(s.angle)
    out = []
    for f in faces:
        f = f @ spin.T @ tilt.T
        out.append(np.c_[s.pos + f[:, :2] @ turn.T, s.z + f[:, 2]])
    return out


HOLO = [True]  # A key or say "hologram on / off"
CYAN, WHITE = (255, 220, 60), (255, 255, 255)
BONES = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (0, 17, 18, 19, 20), (5, 9, 13, 17)]


def draw_holo(frame, shapes, held):
    """See-through faces with bright glowing edges."""
    glass, edges = frame.copy(), np.zeros_like(frame)
    for s in shapes:
        color, faces = ink(s.color), faces_of(s)
        line = tuple(int(c * (0.45 if len(faces) > 50 else 1)) for c in color)  # dim dense meshes
        for f in faces:
            pts = view(f).astype(np.int32)
            cv2.fillPoly(glass, [pts], color, cv2.LINE_AA)
            cv2.polylines(edges, [pts], True, line, 2 if s in held else 1, cv2.LINE_AA)
    frame = cv2.addWeighted(glass, 0.3, frame, 0.7, 0)
    glow = cv2.GaussianBlur(cv2.resize(edges, (W // 4, H // 4)), (0, 0), 3)
    frame = cv2.add(frame, cv2.resize(glow, (W, H)))
    return cv2.add(frame, edges)


def arcs(frame, center, radius, turn, color, parts=3, span=70, thick=2):
    for k in range(parts):
        cv2.ellipse(frame, center, (radius, radius), (turn + k * 360 / parts) % 360, 0, span, color, thick, cv2.LINE_AA)


def tag(frame, text, at, color=CYAN, size=0.5):
    cv2.putText(frame, text, (at[0] + 1, at[1] + 1), cv2.FONT_HERSHEY_PLAIN, size * 2, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, text, at, cv2.FONT_HERSHEY_PLAIN, size * 2, color, 1, cv2.LINE_AA)


def draw_hud(frame, match, hands, shapes, status, age):
    now = time.time()
    glow = np.zeros_like(frame)
    for i, p in match.items():
        q = view(p).astype(int)
        size = max(np.linalg.norm(q[0] - q[9]), 30)
        for bone in BONES:
            cv2.polylines(glow, [q[list(bone)]], False, CYAN, 2, cv2.LINE_AA)
        for t in (4, 8, 12, 16, 20):
            arcs(glow, tuple(map(int, q[t])), 9, now * 200, CYAN, 2, 100, 1)
        palm = tuple(map(int, (q[0] + q[9]) / 2))
        for radius, speed, parts, span in ((0.35, 90, 3, 80), (0.55, -140, 4, 45), (0.75, 60, 2, 110)):
            arcs(glow, palm, int(size * radius), now * speed, CYAN, parts, span)
        cv2.circle(glow, palm, int(size * (0.09 + 0.02 * np.sin(now * 6))), WHITE, -1, cv2.LINE_AA)
    soft = cv2.GaussianBlur(cv2.resize(glow, (W // 4, H // 4)), (0, 0), 3)
    frame = cv2.add(cv2.add(frame, cv2.resize(soft, (W, H)) * 2), glow)

    for hand in hands:  # target lock
        if hand["pos"] is None:
            continue
        near = hand["held"] or min(shapes, key=lambda o: o.distance(hand["pos"]), default=None)
        if near is None or (hand["held"] is None and near.distance(hand["pos"]) > 110):
            continue
        pts = view(near.points3())
        (x0, y0), (x1, y1) = pts.min(axis=0).astype(int) - 18, pts.max(axis=0).astype(int) + 18
        color = (60, 200, 255) if hand["held"] else CYAN
        for x, dx in ((x0, 22), (x1, -22)):
            for y, dy in ((y0, 22), (y1, -22)):
                cv2.line(frame, (int(x), int(y)), (int(x + dx), int(y)), color, 2, cv2.LINE_AA)
                cv2.line(frame, (int(x), int(y)), (int(x), int(y + dy)), color, 2, cv2.LINE_AA)
        tag(frame, "GRABBED" if hand["held"] else "TARGET LOCK", (int(x0), int(y0) - 8), color)
        tag(frame, f"DEPTH {near.z:+.0f}  SIZE {x1 - x0 - 36}", (int(x0), int(y1) + 20), color)

    for x, dx in ((12, 60), (W - 12, -60)):
        for y, dy in ((12, 60), (H - 12, -60)):
            cv2.line(frame, (x, y), (x + dx, y), CYAN, 2)
            cv2.line(frame, (x, y), (x, y + dy), CYAN, 2)
    for i, line in enumerate(status):
        tag(frame, line, (W - 270, 45 + i * 24))
    if age < 2.5:  # start-up animation
        for k in range(3):
            arcs(frame, (W // 2, H // 2), int(60 + 50 * k + age * 60), age * (150 - 110 * k), CYAN, 3, 80, 3)
        tag(frame, "SYSTEM ONLINE", (W // 2 - 105, H // 2 + 8), WHITE, 0.9)
    return frame


def draw_solids(frame, shapes, held):
    matrix, light = view_matrix(), np.array((-0.4, -0.6, -0.7))
    light = light / np.linalg.norm(light)
    faces = []
    for s in shapes:
        base = np.array(ink(s.color), float)
        for f in faces_of(s):
            q = (f - (W / 2, H / 2, 0)) @ matrix.T
            normal = np.cross(q[len(q) // 3] - q[0], q[2 * len(q) // 3] - q[0])
            shade = 0.3 + 0.7 * abs(normal @ light) / max(np.linalg.norm(normal), 1e-6)
            color = tuple(map(int, np.minimum(base * shade + (45 if s in held else 0), 255)))
            faces.append((q[:, 2].mean(), view(f).astype(np.int32), color, len(f) > 4))
    for _, points, color, cap in sorted(faces, key=lambda face: -face[0]):  # far first
        cv2.fillPoly(frame, [points], color, cv2.LINE_AA)
        if cap or len(points) == 4 and not cap:
            edge = tuple(min(c + 70, 255) for c in color) if cap else color
            cv2.polylines(frame, [points], True, edge, 1, cv2.LINE_AA)
    return frame


def draw_scene(frame, shapes, paths, held):
    glow = np.zeros((H // 4, W // 4, 3), np.uint8)
    pieces = [(p, ink(s.color), s in held, s.width) for s in shapes if not is_solid(s) for p in s.strokes()]
    pieces += [(np.array(p), ink(c), False, w) for p, c, w in paths]
    lines = []
    for path, color, lit, size in pieces:  # short parts, so near parts look thicker
        for i in range(0, len(path) - 1, 5):
            part = path[i:i + 8]
            depth = ((part - (W / 2, H / 2, 0)) @ view_matrix()[2]).mean()
            lines.append((depth, view(part).astype(np.int32), color, lit, size * DEPTH / max(DEPTH + depth, 300)))
    lines = [line[1:] for line in sorted(lines, key=lambda line: -line[0])]
    for pts, color, lit, size in lines:
        cv2.polylines(glow, [pts // 4], False, color, max(int((9 if lit else 5) * size), 1), cv2.LINE_AA)
    glow = cv2.resize(cv2.GaussianBlur(glow, (0, 0), 4), (W, H))
    frame = cv2.add(frame, cv2.add(glow, glow))
    for pts, color, _, size in lines:  # layered strokes give a round 3D tube
        for width, shade, shift in ((18, 0.4, 0), (13, 0.8, -1), (7, 1.0, -2)):
            c = tuple(int(v * shade) for v in color)
            edge = pts[1:-1] if shift == 0 and len(pts) > 3 else pts  # no seams
            cv2.polylines(frame, [edge + shift], False, c, max(int(width * size), 1), cv2.LINE_AA)
        cv2.polylines(frame, [pts - 3], False, (255, 255, 255), 2, cv2.LINE_AA)
    if True:
        frame = (draw_holo if HOLO[0] else draw_solids)(frame, [s for s in shapes if is_solid(s)], held)
    for p in sparks:
        p[0], p[1], p[3], p[4] = p[0] + p[2], p[1] + p[3], p[3] + 0.6, p[4] - 1
        cv2.circle(frame, px(p[:2]), max(p[4] // 6, 1), p[5], -1, cv2.LINE_AA)
    sparks[:] = [p for p in sparks if p[4] > 0]
    return frame


def remove_shape(s, shapes):
    shapes.remove(s)
    for child in shapes:
        if child.parent is s:
            child.parent = None


def add_piece(points, source, shapes, velocity, life=None):
    piece = Shape(points, source.color)
    piece.width, piece.vel, piece.falls = source.width, velocity, True
    piece.spin, piece.safe = random.uniform(-4, 4), time.time() + 0.5
    piece.dies = time.time() + life if life else source.dies
    shapes.append(piece)


def slice_shape(s, shapes, a, b):
    """Cut out the points the beam touches; what is left becomes separate pieces."""
    pts, pts3 = view(s.points3()), s.points3()
    a, b = view(a)[0], view(b)[0]
    line = b - a
    t = np.clip((pts - a) @ line / max(line @ line, 1), 0, 1)
    hit = np.linalg.norm(pts - (a + t[:, None] * line), axis=1) < 14
    if not hit.any() or time.time() < s.safe:
        return
    burst(pts[hit][0], (60, 60, 255), 12)
    remove_shape(s, shapes)
    if isinstance(s, Solid):
        shatter(s, shapes)
        return
    if np.linalg.norm(pts[0] - pts[-1]) < 15:  # closed loop: start it at a cut
        first = int(np.argmax(hit))
        pts, hit = np.roll(pts, -first, axis=0), np.roll(hit, -first)
        pts3 = np.roll(pts3, -first, axis=0)
    side = np.array((-line[1], line[0])) / max(np.linalg.norm(line), 1)
    edges = np.flatnonzero(np.diff(np.r_[True, hit, True].astype(int)))
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start >= 4:
            part = pts[start:end]
            away = side if (part.mean(axis=0) - a) @ side > 0 else -side
            add_piece(pts3[start:end], s, shapes, away * 250)


def shatter(s, shapes):
    for path in s.strokes()[:: 3 if isinstance(s, Solid) else 1]:
        flat = path
        for part in np.array_split(flat, 1 if isinstance(s, Solid) else 5):
            if len(part) >= 2:
                away = part[:, :2].mean(axis=0) - s.pos
                away = away / max(np.linalg.norm(away), 1)
                add_piece(part, s, shapes, away * random.uniform(300, 800) - (0, 300), life=2.5)


def jagged(a, b):
    t = np.linspace(0, 1, 14)[:, None]
    path = a + (b - a) * t
    path[1:-1] += np.random.uniform(-22, 22, (12, 2))
    return path


def strike(origin, shapes, fx):
    """Lightning jumps from the hand through up to five shapes."""
    targets, start = list(shapes), origin
    for _ in range(min(5, len(targets))):
        s = min(targets, key=lambda o: o.distance(start))
        targets.remove(s)
        fx["bolts"].append((start, s.pos.copy(), time.time() + 0.45))
        start = s.pos.copy()
        burst(s.pos, (255, 255, 200), 25)
        remove_shape(s, shapes)
        shatter(s, shapes)
        fx["flash"] = time.time() + 0.12


def powers(shapes, ropes, match, fx, held, gravity_all, dt):
    now = time.time()
    for s in [o for o in shapes if o.dies and now > o.dies]:
        remove_shape(s, shapes)
    fx["beams"], fx["palms"] = [], []
    for i, p in match.items():
        up, palm = fingers_up(p), p[9]
        pinch = np.linalg.norm(p[4] - p[8]) < 0.45 * np.linalg.norm(p[0] - p[9])
        pose = "none" if pinch else {(1, 1, 1, 1): "open", (0, 0, 0, 0): "fist",
                                     (1, 0, 0, 0): "laser"}.get(tuple(map(int, up)), "none")
        new_pose = pose != fx["pose"].get(i)
        fx["pose"][i] = pose
        if pose == "laser":
            direction = (p[8] - p[5]) / max(np.linalg.norm(p[8] - p[5]), 1)
            a, b = p[8], p[8] + direction * 450
            fx["beams"].append((a, b))
            for s in list(shapes):
                if s not in held:
                    slice_shape(s, shapes, a, b)
            for r in list(ropes):
                start, end = r.ends()
                rope_points = start + (end - start) * np.linspace(0, 1, 40)[:, None]
                line = b - a
                t = np.clip((rope_points - a) @ line / (line @ line), 0, 1)
                if np.linalg.norm(rope_points - (a + t[:, None] * line), axis=1).min() < 12:
                    ropes.remove(r)
        elif fx["force"] and pose == "open":
            fx["palms"].append(palm)
        elif fx["force"] == "magnet" and pose == "fist" and new_pose and len(match) == 1:
            for s in shapes:
                d = s.pos - palm
                if np.linalg.norm(d) < 300 and not s.pinned:
                    s.vel = d / max(np.linalg.norm(d), 1) * 2200
            burst(palm, (255, 255, 0), 50)

    hole = fx["hole"]
    pulls = [(palm, -1 if fx["force"] == "repel" else 1, 450) for palm in fx["palms"]]
    if hole and now < hole[1]:
        pulls = [(hole[0], 1, 2000)]
    for center, sign, reach in pulls:
        for s in shapes:
            d = center - s.pos
            dist = max(np.linalg.norm(d), 1)
            if s in held or s.pinned or dist > reach:
                continue
            s.parent, s.home, s.falls = None, None, False
            unit = d / dist
            swirl = np.array((-unit[1], unit[0]))
            strength = 2500 + 4000 * (1 - dist / reach)
            s.vel = s.vel * 0.93 + (unit * sign * strength + swirl * sign * 1500) * dt
            if gravity_all:
                s.vel = s.vel - (0, GRAVITY * dt)
    if hole and now >= hole[1]:  # the black hole bursts
        for s in shapes:
            angle = random.uniform(0, 2 * np.pi)
            s.vel = np.array((np.cos(angle), np.sin(angle))) * random.uniform(1200, 2500)
        burst(hole[0], (255, 120, 255), 200)
        fx["flash"], fx["hole"] = now + 0.15, None


def draw_powers(frame, fx):
    now = time.time()
    glow = np.zeros_like(frame)
    for a, b in fx["beams"]:
        cv2.line(glow, px(a), px(b), (0, 0, 255), 24, cv2.LINE_AA)
    fx["bolts"] = [bolt for bolt in fx["bolts"] if bolt[2] > now]
    paths = [view(jagged(a, b)).astype(np.int32) for a, b, _ in fx["bolts"]]
    cv2.polylines(glow, paths, False, (255, 120, 80), 16, cv2.LINE_AA)
    if fx["beams"] or paths:
        frame = cv2.add(frame, cv2.GaussianBlur(glow, (0, 0), 6))
    cv2.polylines(frame, paths, False, (255, 255, 255), 3, cv2.LINE_AA)
    for a, b in fx["beams"]:
        cv2.line(frame, px(a), px(b), (80, 80, 255), 7, cv2.LINE_AA)
        cv2.line(frame, px(a), px(b), (255, 255, 255), 2, cv2.LINE_AA)
    color = (80, 80, 255) if fx["force"] == "repel" else (255, 220, 0)
    for palm in fx["palms"]:
        for k in range(3):
            phase = (now * 1.5 + k / 3) % 1
            radius = int(30 + 150 * (phase if fx["force"] == "repel" else 1 - phase))
            cv2.circle(frame, px(palm), radius, color, 2, cv2.LINE_AA)
    if fx["hole"]:
        center = px(fx["hole"][0])
        for k in range(6):
            cv2.ellipse(frame, center, (55 + k * 14, 20 + k * 5), now * 200 + k * 30, 0, 260, (255, 80, 200), 2, cv2.LINE_AA)
        cv2.circle(frame, center, 45, (0, 0, 0), -1, cv2.LINE_AA)
    if now < fx["flash"]:
        frame = cv2.add(frame, (90, 90, 90, 0))
    return frame


def fingers_up(p):
    return [bool(np.linalg.norm(p[t] - p[0]) > np.linalg.norm(p[t - 2] - p[0]) * 1.1) for t in (8, 12, 16, 20)]


def open_camera(source):
    """Open it the plain way, with no backend or size settings (works with DroidCam)."""
    print("Opening camera", source, "...", flush=True)
    return cv2.VideoCapture(source)


def main():
    if not os.path.exists(MODEL):
        print("Downloading hand model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    source = CAMERA
    cam = open_camera(source)
    if not (cam.isOpened() and cam.read()[0]):
        print("Camera", source, "gave no video, trying the phone's Wi-Fi stream")
        cam.release()
        cam = open_camera(PHONE_URL)
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_hands=2)
    hands = [dict(pos=None, pinch=False, path=None, held=None, offset=None, lost=9, marks=None, peace=False, rope=None, d=0.0, trail=[]) for _ in range(2)]
    shapes, color, gravity_all, two = [], 0, False, None
    brush, show_help, undone, save_now = 1.0, False, [], False
    ropes, rope_mode, slow, zero_g = [], False, False, False
    threading.Thread(target=listen, daemon=True).start()
    said, said_at = "", 0
    turn_from, auto_spin, ref = None, False, None
    fx = dict(force=None, hole=None, flash=0, bolts=[], beams=[], palms=[], pose={})
    start = last = time.time()
    last_ms = -1

    with vision.HandLandmarker.create_from_options(options) as tracker:
        while True:
            ok, frame = cam.read()
            if not ok:
                frame = np.zeros((H, W, 3), np.uint8)
                cv2.putText(frame, "No video: press N or P", (400, 360),
                            cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 255), 1)
            # crop to the window's shape first, so nothing gets stretched
            fh, fw = frame.shape[:2]
            cw, ch = min(fw, fh * W // H), min(fh, fw * H // W)
            frame = frame[(fh - ch) // 2:(fh + ch) // 2, (fw - cw) // 2:(fw + cw) // 2]
            frame = cv2.resize(frame, (W, H))
            frame = cv2.flip(frame, 1) if ok else frame
            now = time.time()
            dt, last = min(now - last, 0.05), now
            last_ms = max(int((now - start) * 1000), last_ms + 1)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            seen = [np.array([(l.x * W, l.y * H) for l in lm])
                    for lm in tracker.detect_for_video(image, last_ms).hand_landmarks]

            seen = [unview(p) for p in seen]

            # match each detected hand to the nearest one from the last frame
            match = {}
            for p in seen:
                free = [i for i in range(2) if i not in match]
                i = min(free, key=lambda i: 1e9 if hands[i]["pos"] is None
                        else np.linalg.norm(p[8] - hands[i]["pos"]))
                match[i] = p

            released = []
            for i, hand in enumerate(hands):
                p = match.get(i)
                if p is None:
                    hand["lost"] += 1
                    if hand["lost"] < 6:  # ignore short tracking drop-outs
                        continue
                    pinch = False
                else:
                    hand["lost"] = 0
                    size = max(np.linalg.norm(p[0] - p[9]), 1)
                    pinch = np.linalg.norm(p[4] - p[8]) / size < (0.55 if hand["pinch"] else 0.3)
                    tip = (p[4] + p[8]) / 2 if pinch else p[8]
                    old = hand["pos"]
                    ease = 1 if old is None else float(np.clip(np.linalg.norm(tip - old) / 45, 0.25, 0.85))
                    hand["pos"] = tip if old is None else old + (tip - old) * ease
                    raw = view(p)  # hand size on screen tells how near it is
                    big = max(np.linalg.norm(raw[0] - raw[9]), np.linalg.norm(raw[5] - raw[17]) * 1.3, 1)
                    ref = ref or big
                    target_d = float(np.clip((ref / big - 1) * 600, -400, 600))
                    hand["d"] = target_d if old is None else hand["d"] * 0.7 + target_d * 0.3
                    up = fingers_up(p)
                    peace = not pinch and up == [True, True, False, False]
                    if peace and not hand["peace"]:
                        mid = (p[8] + p[12]) / 2
                        near = min(shapes, key=lambda s: s.distance(mid), default=None)
                        if near is not None and near.distance(mid) < 60:
                            copy = copier.copy(near)
                            copy.pos, copy.vel = near.pos + (70, -50), np.zeros(2)
                            copy.parent, copy.home, copy.pinned = None, None, False
                            shapes.append(copy)
                            burst(copy.pos, ink(copy.color))
                    hand["peace"], hand["marks"] = peace, p
                pos = hand["pos"]

                if pinch and not hand["pinch"]:  # pinch starts
                    near = min(shapes, key=lambda s: s.distance(pos), default=None)
                    screen = view(pos)[0]
                    if screen[1] < 90:
                        c = int((screen[0] - 30) // 70)
                        color = c if 0 <= c < len(COLORS) else color
                    elif rope_mode:
                        if near is not None and near.distance(pos) < 45:
                            hand["rope"] = (near, near.nearest(pos))
                    elif near is not None and near.distance(pos) < 45:
                        hand["held"], hand["offset"] = near, np.r_[near.pos, near.z] - lift(view(pos)[0], hand["d"])
                        hand["trail"], near.vz = [], 0.0
                        near.parent, near.home, near.spin = None, None, 0.0
                        near.vel = np.zeros(2)
                    else:
                        hand["path"] = [lift(view(pos)[0], hand["d"])]
                elif pinch:
                    if hand["path"] is not None:
                        point = lift(view(pos)[0], hand["d"])
                        if np.linalg.norm(point - hand["path"][-1]) > 3:
                            hand["path"].append(point)
                elif hand["pinch"]:  # pinch ends
                    if hand["path"] is not None:
                        shape = make_shape(hand["path"], color)
                        if shape:
                            shape.width = brush
                            undone.clear()
                            shapes.append(shape)
                            released.append(shape)
                    if hand["held"] is not None:
                        thrown, trail = hand["held"], hand["trail"]
                        if len(trail) > 1:  # speed over the last moment of the swing
                            move = (trail[-1][1] - trail[0][1]) / max(trail[-1][0] - trail[0][0], 0.02)
                            thrown.vel, thrown.vz = move[:2] * 1.2, move[2]
                        released.append(thrown)
                    if hand["rope"] is not None:
                        a_shape, ia = hand["rope"]
                        others = [o for o in shapes if o is not a_shape and o.distance(pos) < 45]
                        start_point = a_shape.points()[ia]
                        length = max(np.linalg.norm(pos - start_point), 40)
                        if others:
                            o = others[0]
                            ib = o.nearest(pos)
                            ropes.append(Rope(a_shape, ia, o, ib, None, max(np.linalg.norm(o.points()[ib] - start_point), 40)))
                        else:
                            ropes.append(Rope(a_shape, ia, None, 0, pos.copy(), length))
                    hand["path"], hand["held"], hand["rope"] = None, None, None
                hand["pinch"] = pinch
                if p is None:
                    hand["pos"], hand["marks"], hand["peace"] = None, None, False

            a, b = hands
            if a["held"] is not None and a["held"] is b["held"]:  # two-hand resize and rotate
                s, line, mid = a["held"], b["pos"] - a["pos"], (a["pos"] + b["pos"]) / 2
                length, angle = max(np.linalg.norm(line), 1), np.arctan2(line[1], line[0])
                if two:
                    grow = np.clip(length / two[0], 0.9, 1.1)
                    s.rest, s.relz = s.rest * grow, s.relz * grow
                    s.angle += (angle - two[1] + np.pi) % (2 * np.pi) - np.pi
                    s.pos = s.pos + (mid - two[2])
                two = (length, angle, mid)
                for hand in hands:
                    hand["offset"] = np.r_[s.pos, s.z] - lift(view(hand["pos"])[0], hand["d"])
                    hand["trail"] = []
            else:
                two = None
                for hand in hands:
                    if hand["held"] is not None:
                        s = hand["held"]
                        new = lift(view(hand["pos"])[0], hand["d"]) + hand["offset"]
                        s.pos, s.z, s.spin = new[:2], new[2], 0.0
                        s.vel, s.vz = np.zeros(2), 0.0
                        hand["trail"] = [t for t in hand["trail"] if now - t[0] < 0.18] + [(now, new)]

            held = [h["held"] for h in hands if h["held"] is not None]
            for s in released:
                if s in held or s not in shapes:
                    continue
                where = view(np.r_[s.pos, s.z])[0]
                if where[0] > W - 130 and where[1] > H - 130:
                    burst(s.pos, ink(s.color), 60)
                    shapes.remove(s)
                    for child in shapes:
                        if child.parent is s:
                            child.parent = None
                else:
                    s.home = None
                    if np.linalg.norm(np.r_[s.vel, s.vz]) < 160:  # still: stay or hook. Moving: throw
                        s.vel, s.vz = np.zeros(2), 0.0
                        try_hook(s, shapes)
            shapes.sort(key=depth_of)
            ropes = [r for r in ropes if r.a in shapes and (r.b is None or r.b in shapes)]
            step = dt * (0.25 if slow else 1)
            if SPIN["on"]:
                SPIN["angle"] += SPIN["speed"] * step
            powers(shapes, ropes, match, fx, held, gravity_all, step)
            physics(shapes, ropes, held, gravity_all, zero_g, step)
            collide(shapes, ropes, held, gravity_all)
            for o in shapes:  # depth movement
                if o in held or o.pinned:
                    continue
                o.z, o.vz = o.z + o.vz * step, o.vz * 0.97
                if not -350 <= o.z <= 600:
                    o.z, o.vz = float(np.clip(o.z, -350, 600)), -o.vz * 0.5
                if o.parent is not None:
                    o.z += (o.parent.z - o.z) * 0.15

            if auto_spin:
                VIEW[0], VIEW[1] = 0.8 * np.sin(time.time() * 0.8), 0.2
            VIEW[0], VIEW[1] = float(np.clip(VIEW[0], -1.1, 1.1)), float(np.clip(VIEW[1], -0.8, 0.8))
            if abs(VIEW[0]) + abs(VIEW[1]) > 0.05:
                draw_floor(frame, shapes)
            paths = [(h["path"], color, brush) for h in hands if h["path"] and len(h["path"]) > 1]
            frame = draw_scene(frame, shapes, paths, held)
            frame = draw_powers(frame, fx)
            for r in ropes:
                p = r.a.points3()[r.ia]
                q = np.r_[r.nail, 0] if r.b is None else r.b.points3()[r.ib]
                sag = max(r.length - np.linalg.norm(q - p), 0) * 0.6
                t = np.linspace(0, 1, 20)[:, None]
                curve = p + (q - p) * t + np.c_[np.zeros(20), np.sin(t[:, 0] * np.pi) * sag, np.zeros(20)]
                cv2.polylines(frame, [view(curve).astype(np.int32)], False, (190, 220, 240), 3, cv2.LINE_AA)
                if r.b is None:
                    cv2.circle(frame, px(q), 7, (255, 255, 255), -1, cv2.LINE_AA)
            for sh in shapes:
                if sh.pinned:
                    cv2.circle(frame, px(np.r_[sh.pos, sh.z]), 8, (255, 255, 255), -1, cv2.LINE_AA)
            for hand in hands:
                if hand["rope"] is not None and hand["pos"] is not None:
                    start_point = hand["rope"][0].points3()[hand["rope"][1]]
                    cv2.line(frame, px(start_point), px(hand["pos"]), (190, 220, 240), 2)
            for i, c in enumerate(COLORS):
                cv2.circle(frame, (65 + i * 70, 50), 24, ink(i), -1, cv2.LINE_AA)
                if i == color:
                    cv2.circle(frame, (65 + i * 70, 50), 31, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(frame, (W - 130, H - 130), (W - 15, H - 15), (80, 80, 255), 2)
            cv2.putText(frame, "BIN", (W - 100, H - 65), cv2.FONT_HERSHEY_DUPLEX, 1, (80, 80, 255), 1)
            for hand in hands:
                if hand["pos"] is not None:
                    near_far = DEPTH / (DEPTH + hand["d"])  # bigger ring = nearer
                    cv2.circle(frame, px(hand["pos"]), int((10 if hand["pinch"] else 16) * near_far ** 2),
                               ink(color), -1 if hand["pinch"] else 2, cv2.LINE_AA)
            if HOLO[0]:
                status = [f"OBJECTS  {len(shapes):02d}", f"POWER    {(fx['force'] or 'standby').upper()}",
                          f"GRAVITY  {'ON' if gravity_all else 'OFF'}", f"SPIN     {'ON' if SPIN['on'] else 'OFF'}"]
                frame = draw_hud(frame, match, hands, shapes, status, time.time() - start)
            if save_now:
                name = os.path.join(HERE, time.strftime("art_%H%M%S.png"))
                print("Saved" if cv2.imwrite(name, frame) else "Could not save", name)
                save_now = False
            lines = HELP if show_help else ["H for help"]
            def label(text, at):
                for c, t in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                    cv2.putText(frame, text, at, cv2.FONT_HERSHEY_DUPLEX, 0.55, c, t, cv2.LINE_AA)
            for i, line in enumerate(lines + [f"Gravity {'ON' if gravity_all else 'OFF'} | Brush {brush:.1f}{' | ROPE MODE' if rope_mode else ''}{' | SLOW' if slow else ''}{' | ZERO-G' if zero_g else ''}"]):
                label(line, (20, H - 25 * (len(lines) - i) - 15))
            if time.time() - said_at < 2:
                cv2.putText(frame, f'"{said}"', (W // 2 - 90, 120), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Drawing AR", frame)

            key = cv2.waitKey(1) & 0xFF
            if not heard.empty():
                said, said_at = heard.get(), time.time()
                spot = next((h["pos"].copy() for h in hands if h["pos"] is not None), None)
                target = None
                if spot is not None:
                    target = next((o for o in shapes if o.distance(spot) < 70), None)
                if target is None and shapes:
                    target = shapes[-1]
                if said in PHRASES:
                    name, state = said.rsplit(" ", 1)
                    on = state == "on"
                    if state in SPEEDS:
                        SPIN["on"], SPIN["speed"] = True, SPEEDS[state]
                    elif name == "spin":
                        SPIN["on"] = on
                    elif name in ("magnet", "repel"):
                        fx["force"] = name if on else (None if fx["force"] == name else fx["force"])
                    elif name == "gravity":
                        gravity_all = on
                    elif name == "zero gravity":
                        zero_g = on
                    elif name == "slow motion":
                        slow = on
                    elif name == "rope":
                        rope_mode = on
                    elif name == "hologram":
                        HOLO[0] = on
                    else:
                        SOLID[0] = on
                elif said in KEY_WORDS:
                    key = ord(KEY_WORDS[said])
                elif said in SHAPES:
                    at = spot if spot is not None else np.array((random.uniform(300, W - 300), H * 0.45))
                    new = preset(said, at, color)
                    new.width = brush
                    shapes.append(new)
                    burst(new.pos, ink(color))
                elif said in COLOR_WORDS:
                    color = COLOR_WORDS.index(said)
                elif said == "rain":
                    for _ in range(8):
                        drop = preset("circle", np.array((random.uniform(100, W - 100), random.uniform(80, 250))), random.randrange(6))
                        drop.rest = drop.rest * 0.4
                        shapes.append(drop)
                    gravity_all = True
                elif said == "explode":
                    for o in shapes:
                        o.parent, o.home, o.pinned = None, None, False
                        o.vel = np.array((random.uniform(-1800, 1800), random.uniform(-1800, 600)))
                        o.spin = random.uniform(-8, 8)
                        burst(o.pos, ink(o.color), 15)
                    ropes = []
                elif target is not None:
                    if said in ("bigger", "smaller"):
                        target.rest = target.rest * (1.3 if said == "bigger" else 0.77)
                    elif said == "pin":
                        target.pinned, target.vel, target.spin = not target.pinned, np.zeros(2), 0.0
                    elif said == "delete":
                        burst(target.pos, ink(target.color), 60)
                        shapes.remove(target)
                        undone.append(target)
                        for o in shapes:
                            o.parent = None if o.parent is target else o.parent
                        for h in hands:
                            h["held"] = None if h["held"] is target else h["held"]
            if key == ord("q"):
                break
            elif key in (ord("n"), ord("p")):
                cam.release()
                if key == ord("p"):
                    source = PHONE_URL
                else:
                    source = (source + 1) % 5 if isinstance(source, int) else 0
                cam = open_camera(source)
            elif key == ord("g"):
                gravity_all = not gravity_all
            elif key == ord("r"):
                rope_mode = not rope_mode
            elif key == ord("t"):
                slow = not slow
            elif key == ord("v"):
                zero_g = not zero_g
            elif key == ord("x"):
                ropes = []
            elif key == ord("f"):
                for hand in hands:
                    target = hand["held"]
                    if target is None and hand["pos"] is not None:
                        target = next((o for o in shapes if o.distance(hand["pos"]) < 60), None)
                    if target is not None:
                        target.pinned, target.vel, target.spin = not target.pinned, np.zeros(2), 0.0
            elif key in (ord("j"), ord("l"), ord("i"), ord("k")):
                auto_spin = False
                VIEW[0] += 0.3 * ((key == ord("l")) - (key == ord("j")))
                VIEW[1] += 0.25 * ((key == ord("i")) - (key == ord("k")))
            elif key == ord("o"):
                SPIN["on"] = not SPIN["on"]
            elif key in (ord("1"), ord("2"), ord("3")):
                SPIN["on"], SPIN["speed"] = True, list(SPEEDS.values())[key - ord("1")]
            elif key == ord("0"):
                auto_spin, VIEW[0], VIEW[1], ref = False, 0.0, 0.0, None
            elif key in (ord("m"), ord("e")):
                mode = "magnet" if key == ord("m") else "repel"
                fx["force"] = None if fx["force"] == mode else mode
            elif key == ord("b"):
                fx["hole"] = (unview((W / 2, H / 2))[0], time.time() + 4)
            elif key == ord("u"):
                origin = next((h["pos"] for h in hands if h["pos"] is not None), np.array((W / 2, 0.0)))
                strike(origin, shapes, fx)
            elif key == ord("d"):
                SOLID[0] = not SOLID[0]
            elif key == ord("a"):
                HOLO[0] = not HOLO[0]
            elif key == ord("h"):
                show_help = not show_help
            elif key == ord("s"):
                save_now = True
            elif key == ord("["):
                brush = max(brush - 0.2, 0.4)
            elif key == ord("]"):
                brush = min(brush + 0.2, 2.4)
            elif key == ord("y") and undone:
                shapes.append(undone.pop())
            elif key in (ord("z"), ord("c")) and shapes:
                gone = shapes[:] if key == ord("c") else [shapes[-1]]
                undone.extend(gone)
                shapes = [s for s in shapes if s not in gone]
                for s in shapes + gone:
                    s.parent = s.parent if s.parent in shapes else None
                for hand in hands:
                    hand["held"] = None

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

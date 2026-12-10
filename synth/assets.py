"""Procedural 3D models built from Blender primitives.

Every builder takes a random.Random and returns (root_empty, size_m), where size_m is the
object's largest dimension in metres. All parts are parented to the root so the caller can
move and rotate the whole object at once.

Drones (labeled): multirotors with 4, 6 or 8 arms, and small fixed-wing UAVs.
Distractors (never labeled): birds, airliners, small propeller planes, balloons, kites.
"""
import math

import bpy


# ---------------------------------------------------------------- helpers

def _material(name, color, rough=0.5, metal=0.0, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
    return mat


def _part(obj, parent, mat):
    obj.parent = parent
    if mat is not None:
        obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def _cube(parent, mat, loc, scale, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.scale = scale
    return _part(o, parent, mat)


def _cyl(parent, mat, loc, r, depth, rot=(0, 0, 0), verts=16):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth, location=loc, rotation=rot)
    return _part(bpy.context.active_object, parent, mat)


def _sphere(parent, mat, loc, scale, segments=16):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=segments // 2, radius=1, location=loc)
    o = bpy.context.active_object
    o.scale = scale
    return _part(o, parent, mat)


def _root(name):
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0, 0, 0))
    root = bpy.context.active_object
    root.name = name
    return root


def _jitter(rng, rgb, amount=0.08):
    return tuple(min(1.0, max(0.0, c + rng.uniform(-amount, amount))) for c in rgb)


DRONE_COLORS = [
    (0.02, 0.02, 0.02),  # black (most consumer drones)
    (0.12, 0.12, 0.13),  # dark grey
    (0.45, 0.46, 0.48),  # mid grey
    (0.85, 0.85, 0.85),  # white
    (0.75, 0.72, 0.65),  # off-white / beige
    (0.30, 0.33, 0.22),  # olive (military)
    (0.55, 0.10, 0.08),  # red accent
    (0.80, 0.45, 0.05),  # orange (DIY / racing)
]


# ---------------------------------------------------------------- drones

def build_multirotor(rng):
    """Quad/hexa/octo-copter with random proportions and colours."""
    root = _root("drone_multirotor")
    body_c = _jitter(rng, rng.choice(DRONE_COLORS))
    arm_c = body_c if rng.random() < 0.6 else _jitter(rng, rng.choice(DRONE_COLORS))
    body = _material("body", body_c, rough=rng.uniform(0.25, 0.7))
    arms = _material("arms", arm_c, rough=rng.uniform(0.3, 0.8))
    motor = _material("motor", (0.05, 0.05, 0.05), rough=0.3, metal=0.6)
    spin = rng.random() < 0.7  # spinning props look like a faint disc
    prop = _material("prop", _jitter(rng, (0.1, 0.1, 0.1), 0.1),
                     alpha=rng.uniform(0.08, 0.25) if spin else 1.0)

    n_arms = rng.choices([4, 6, 8], weights=[0.75, 0.18, 0.07])[0]
    arm_len = rng.uniform(0.12, 0.55) * (1.0 + 0.15 * (n_arms - 4) / 2)
    bw, bl, bh = rng.uniform(0.08, 0.25), rng.uniform(0.1, 0.35), rng.uniform(0.04, 0.12)
    _cube(root, body, (0, 0, 0), (bw, bl, bh))
    if rng.random() < 0.5:  # top shell / battery
        _sphere(root, body, (0, 0, bh * 0.5), (bw * 0.45, bl * 0.5, bh * 0.6))

    offset = math.pi / n_arms if (n_arms == 4 and rng.random() < 0.8) else 0.0  # X vs + frame
    prop_r = arm_len * rng.uniform(0.45, 0.75) * (0.8 if n_arms > 4 else 1.0)
    arm_r = arm_len * rng.uniform(0.03, 0.07)
    for i in range(n_arms):
        a = 2 * math.pi * i / n_arms + offset
        x, y = math.cos(a) * arm_len, math.sin(a) * arm_len
        _cyl(root, arms, (x / 2, y / 2, 0), arm_r, arm_len, rot=(0, math.pi / 2, a), verts=8)
        _cyl(root, motor, (x, y, arm_r * 1.5), arm_r * 1.6, arm_r * 3, verts=10)
        if spin:
            _cyl(root, prop, (x, y, arm_r * 3.2), prop_r, 0.004, verts=24)
        else:
            _cube(root, prop, (x, y, arm_r * 3.2), (prop_r * 2, prop_r * 0.12, 0.006),
                  rot=(0, 0, rng.uniform(0, math.pi)))

    if rng.random() < 0.55:  # landing skids
        h = rng.uniform(0.05, 0.15)
        for s in (-1, 1):
            _cyl(root, arms, (s * bw * 0.6, 0, -h / 2 - bh / 2), arm_r * 0.7, h, verts=6)
            _cyl(root, arms, (s * bw * 0.6, 0, -h - bh / 2), arm_r * 0.7, bl * 1.3,
                 rot=(math.pi / 2, 0, 0), verts=6)
    if rng.random() < 0.6:  # camera gimbal
        _sphere(root, motor, (0, bl * 0.35, -bh * 0.7), (bh * 0.4,) * 3, segments=10)

    size = 2 * (arm_len + prop_r)
    return root, size


def build_fixed_wing(rng):
    """Small fixed-wing UAV: fuselage, straight or swept wing, conventional/V/twin-boom tail."""
    root = _root("drone_fixedwing")
    col = _jitter(rng, rng.choice(DRONE_COLORS))
    m = _material("fw", col, rough=rng.uniform(0.3, 0.7))
    dark = _material("fw_dark", (0.05, 0.05, 0.05), rough=0.4)
    span = rng.uniform(0.8, 4.0)
    length = span * rng.uniform(0.45, 0.8)
    fr = length * rng.uniform(0.04, 0.07)
    _cyl(root, m, (0, 0, 0), fr, length, rot=(math.pi / 2, 0, 0), verts=12)
    _sphere(root, m, (0, length / 2, 0), (fr, fr * 2, fr), segments=12)
    chord = span * rng.uniform(0.1, 0.18)
    sweep = rng.uniform(0, 0.35)
    for s in (-1, 1):
        _cube(root, m, (s * span / 4, length * 0.08 - sweep * span / 8, fr * 0.3),
              (span / 2, chord, fr * 0.25), rot=(0, 0, s * sweep))
    tail = rng.choice(["conventional", "v", "boom"])
    ty = -length / 2 + chord * 0.4
    if tail == "conventional":
        _cube(root, m, (0, ty, fr * 0.3), (span * 0.35, chord * 0.7, fr * 0.2))
        _cube(root, m, (0, ty, fr * 1.6), (fr * 0.2, chord * 0.8, fr * 2.5))
    elif tail == "v":
        for s in (-1, 1):
            _cube(root, m, (s * span * 0.08, ty, fr * 1.2), (span * 0.2, chord * 0.7, fr * 0.2),
                  rot=(0, s * 0.6, 0))
    else:
        for s in (-1, 1):
            _cyl(root, m, (s * span * 0.15, -length * 0.15, fr * 0.3), fr * 0.4, length * 0.6,
                 rot=(math.pi / 2, 0, 0), verts=8)
        _cube(root, m, (0, -length * 0.45, fr * 0.3), (span * 0.32, chord * 0.6, fr * 0.2))
    # pusher or tractor prop
    py = length / 2 + fr if rng.random() < 0.5 else -length / 2 - fr
    _cyl(root, dark, (0, py, 0), span * 0.08, 0.004, rot=(math.pi / 2, 0, 0), verts=20)
    return root, span


DRONE_BUILDERS = [(build_multirotor, 0.8), (build_fixed_wing, 0.2)]


# ---------------------------------------------------------------- distractors

def build_bird(rng):
    root = _root("bird")
    col = rng.choice([(0.03, 0.03, 0.03), (0.25, 0.18, 0.1), (0.55, 0.5, 0.45), (0.9, 0.9, 0.88)])
    m = _material("bird", _jitter(rng, col, 0.05), rough=0.9)
    span = rng.uniform(0.25, 2.0)
    bl = span * rng.uniform(0.3, 0.45)
    _sphere(root, m, (0, 0, 0), (bl * 0.13, bl * 0.5, bl * 0.13))
    _sphere(root, m, (0, bl * 0.5, bl * 0.04), (bl * 0.09,) * 3, segments=10)
    _cube(root, m, (0, -bl * 0.5, 0), (bl * 0.25, bl * 0.25, 0.01), rot=(0, 0, math.pi / 4))  # tail
    flap = rng.uniform(-0.6, 0.9)  # wing pose: down-stroke .. up-stroke
    chord = span * rng.uniform(0.12, 0.2)
    for s in (-1, 1):
        w = _cube(root, m, (s * span / 4 * math.cos(flap), 0, span / 4 * math.sin(flap)),
                  (span / 2, chord, 0.01), rot=(0, -s * flap, 0))
        w.scale.y = chord  # taper is not worth modelling at these sizes
    return root, span


def build_airliner(rng):
    root = _root("airliner")
    m = _material("jet", _jitter(rng, rng.choice([(0.9, 0.9, 0.9), (0.75, 0.77, 0.8)]), 0.05),
                  rough=0.3, metal=0.3)
    length = rng.uniform(30, 70)
    r = length * 0.045
    _cyl(root, m, (0, 0, 0), r, length, rot=(math.pi / 2, 0, 0), verts=16)
    _sphere(root, m, (0, length / 2, 0), (r, r * 2.5, r), segments=12)
    span = length * rng.uniform(0.9, 1.1)
    for s in (-1, 1):
        _cube(root, m, (s * span / 4, -length * 0.02, -r * 0.4), (span / 2, length * 0.12, r * 0.15),
              rot=(0, 0, s * 0.5))
        _cyl(root, m, (s * span * 0.17, length * 0.04, -r * 1.1), r * 0.35, length * 0.08,
             rot=(math.pi / 2, 0, 0), verts=12)  # engines
        _cube(root, m, (s * length * 0.08, -length * 0.45, 0), (length * 0.18, length * 0.06, r * 0.1),
              rot=(0, 0, s * 0.5))
    _cube(root, m, (0, -length * 0.45, r * 1.5), (r * 0.15, length * 0.1, r * 2.5))
    return root, span


def build_light_plane(rng):
    root = _root("light_plane")
    m = _material("cessna", _jitter(rng, rng.choice([(0.9, 0.9, 0.9), (0.8, 0.1, 0.1), (0.9, 0.8, 0.2)])))
    span = rng.uniform(9, 12)
    length = span * 0.72
    r = length * 0.07
    _cyl(root, m, (0, 0, 0), r, length, rot=(math.pi / 2, 0, 0), verts=12)
    _cube(root, m, (0, length * 0.2, r * 1.1), (span, length * 0.17, r * 0.15))  # high wing
    _cube(root, m, (0, -length * 0.45, 0), (span * 0.35, length * 0.1, r * 0.1))
    _cube(root, m, (0, -length * 0.45, r * 1.2), (r * 0.1, length * 0.12, r * 2))
    return root, span


def build_balloon(rng):
    root = _root("balloon")
    col = (rng.random(), rng.random(), rng.random())
    m = _material("balloon", col, rough=0.2)
    d = rng.uniform(0.25, 0.5)
    _sphere(root, m, (0, 0, 0), (d / 2, d / 2, d * 0.6))
    return root, d * 1.2


def build_kite(rng):
    """Flat diamond kite: two thin triangular halves (3-vert cones) plus a short tail of small cubes."""
    root = _root("kite")
    col = tuple(min(1.0, 0.35 + 0.65 * c) for c in (rng.random(), rng.random(), rng.random()))
    m = _material("kite", _jitter(rng, col, 0.05), rough=0.5)
    w = rng.uniform(0.35, 1.1)            # horizontal diagonal
    h = w * rng.uniform(1.4, 2.0)         # vertical diagonal
    t = w * rng.uniform(0.015, 0.04)      # wing thickness
    f = rng.uniform(0.45, 0.55)           # fraction of the vertical spine in the top half
    hx = w / math.sqrt(3)                 # 3-vert cone base is equilateral: in-plane width sqrt(3)*r
    for sgn, hh in ((1.0, h * f), (-1.0, h * (1.0 - f))):
        bpy.ops.mesh.primitive_cone_add(vertices=3, radius1=1.0, radius2=0.0, depth=t,
                                        location=(0.0, 0.0, sgn * hh / 3),
                                        rotation=(sgn * math.pi / 2, 0.0, 0.0))
        o = bpy.context.active_object
        o.scale = (hx, hh / 1.5, 1.0)     # apex 1.5r from centroid, base edge sqrt(3)r wide
        _part(o, root, m)
    n = rng.randint(3, 5)
    ts = w * rng.uniform(0.05, 0.09)      # tail cube edge
    step = ts * rng.uniform(1.5, 2.5)
    sway = rng.uniform(-1.0, 1.0) * ts
    drop = h * (1.0 - f)
    for i in range(n):
        d = (i + 0.5) * step
        _cube(root, m, (sway * (i + 0.5) * 0.1, -d, -drop - 0.7 * d), (ts, ts, ts),
              rot=(0.0, 0.0, rng.uniform(-0.4, 0.4)))
    return root, max(h + n * step, w)


DISTRACTOR_BUILDERS = [(build_bird, 0.6), (build_airliner, 0.15), (build_light_plane, 0.15), (build_balloon, 0.1), (build_kite, 0.1)]

"""Render synthetic sky scenes with drones and distractors, with exact box labels.

Runs inside Blender:
    blender -b -P synth/render.py -- --out renders --count 500 --seed 0
or with the `bpy` pip module:
    python synth/render.py --out renders --count 500 --seed 0

For each scene it writes
    renders/000123.png   RGBA image: drones/birds/planes on a transparent background
    renders/000123.json  boxes (pixel x1,y1,x2,y2) for every drone and distractor + scene settings
`synth/compose.py` then puts a sky behind each render, adds camera effects and writes YOLO labels.
Rendering objects on a transparent background keeps the slow Blender step reusable: one render can
be composited onto many different skies.
"""
import argparse
import json
import math
import os
import random
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assets  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--start", type=int, default=0, help="first scene index (to split work across processes)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--engine", choices=["EEVEE", "CYCLES"], default="EEVEE")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--min-px", type=float, default=5, help="smallest drone size in pixels (longest side)")
    p.add_argument("--max-px", type=float, default=300)
    p.add_argument("--empty-frac", type=float, default=0.12,
                   help="share of scenes with no drone, only distractors (teaches 'bird is not a drone')")
    return p.parse_args(argv)


# ---------------------------------------------------------------- scene setup

def reset_scene(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = args.width, args.height, 100
    r.film_transparent = True
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    if args.engine == "CYCLES":
        r.engine = "CYCLES"
        scene.cycles.samples = args.samples
        scene.cycles.use_denoising = True
        try:  # use the GPU (Metal on a Mac) when there is one
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for backend in ("METAL", "OPTIX", "CUDA", "HIP"):
                try:
                    prefs.compute_device_type = backend
                    prefs.get_devices()
                    if any(d.type == backend for d in prefs.devices):
                        for d in prefs.devices:
                            d.use = True
                        scene.cycles.device = "GPU"
                        break
                except TypeError:
                    continue
        except Exception:
            pass
    else:
        r.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = args.samples
    scene.view_settings.view_transform = "AgX" if "AgX" in [
        i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    return scene


def setup_lighting(scene, rng):
    """Physical sky (clear, hazy, low sun) or flat overcast, plus a matching sun lamp."""
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    weather = rng.choices(["clear", "hazy", "golden", "overcast"], weights=[0.4, 0.2, 0.15, 0.25])[0]
    sun_elev = {"clear": rng.uniform(25, 75), "hazy": rng.uniform(15, 60),
                "golden": rng.uniform(2, 12), "overcast": rng.uniform(20, 60)}[weather]
    sun_rot = rng.uniform(0, 360)
    if weather == "overcast":
        g = rng.uniform(0.5, 1.0)
        bg.inputs["Color"].default_value = (g, g, g * 1.02, 1)
        bg.inputs["Strength"].default_value = rng.uniform(0.6, 1.4)
        sun_strength = rng.uniform(0.0, 0.8)
    else:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "MULTIPLE_SCATTERING" if "MULTIPLE_SCATTERING" in [
            i.identifier for i in sky.bl_rna.properties["sky_type"].enum_items] else "NISHITA"
        sky.sun_elevation = math.radians(sun_elev)
        sky.sun_rotation = math.radians(sun_rot)
        sky.air_density = rng.uniform(0.8, 2.0) if weather != "hazy" else rng.uniform(2, 6)
        sky.aerosol_density = rng.uniform(0.5, 2) if weather != "hazy" else rng.uniform(3, 8)
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = rng.uniform(0.15, 0.35)
        sun_strength = {"clear": rng.uniform(3, 6), "hazy": rng.uniform(1.5, 3.5), "golden": rng.uniform(1, 3)}[weather]

    bpy.ops.object.light_add(type="SUN")
    sun = bpy.context.active_object
    sun.data.energy = sun_strength
    sun.data.angle = math.radians(rng.uniform(0.5, 3) if weather != "overcast" else 20)
    if weather == "golden":
        sun.data.color = (1.0, rng.uniform(0.6, 0.8), rng.uniform(0.35, 0.55))
    sun.rotation_euler = Euler((math.radians(90 - sun_elev), 0, math.radians(sun_rot + 90)))
    return {"weather": weather, "sun_elevation_deg": round(sun_elev, 1), "sun_rotation_deg": round(sun_rot, 1)}


def setup_camera(scene, rng):
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_width = 36
    cam_data.lens = math.exp(rng.uniform(math.log(16), math.log(135)))  # wide .. telephoto
    cam_data.clip_end = 20000
    cam = bpy.data.objects.new("cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    elev = rng.uniform(-3, 65)  # degrees above the horizon: mostly looking up at the sky
    cam.rotation_euler = Euler((math.radians(90 + elev), math.radians(rng.gauss(0, 3)), rng.uniform(0, 2 * math.pi)))
    cam.location = (0, 0, 0)
    bpy.context.view_layer.update()
    return cam, {"focal_mm": round(cam_data.lens, 1), "elevation_deg": round(elev, 1)}


# ---------------------------------------------------------------- placement and labels

def focal_px(scene, cam):
    return cam.data.lens / cam.data.sensor_width * scene.render.resolution_x


def ray_through(scene, cam, u, v):
    """World direction of the ray through normalised image point (u, v), v=0 at top."""
    w, h = scene.render.resolution_x, scene.render.resolution_y
    f = focal_px(scene, cam)
    local = Vector(((u - 0.5) * w / f, (0.5 - v) * h / f, -1.0)).normalized()
    return (cam.matrix_world.to_3x3() @ local).normalized()


def place(scene, cam, root, size_m, target_px, rng, attitude_deg):
    dist = size_m * focal_px(scene, cam) / target_px
    u, v = rng.uniform(0.04, 0.96), rng.uniform(0.04, 0.96)
    root.location = cam.location + ray_through(scene, cam, u, v) * dist
    a = math.radians(attitude_deg)
    root.rotation_euler = Euler((rng.uniform(-a, a), rng.uniform(-a, a), rng.uniform(0, 2 * math.pi)))
    bpy.context.view_layer.update()
    return dist


def pixel_box(scene, cam, root):
    """Tight pixel box of all mesh vertices under root, clipped to the image. None if not visible."""
    w, h = scene.render.resolution_x, scene.render.resolution_y
    xs, ys = [], []
    for obj in root.children_recursive:
        if obj.type != "MESH":
            continue
        mw = obj.matrix_world
        for vert in obj.data.vertices:
            co = world_to_camera_view(scene, cam, mw @ vert.co)
            if co.z <= 0:
                return None
            xs.append(co.x * w)
            ys.append((1 - co.y) * h)
    if not xs:
        return None
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    full = (x2 - x1) * (y2 - y1)
    cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1 or full <= 0:
        return None
    if (cx2 - cx1) * (cy2 - cy1) / full < 0.6:  # mostly outside the frame: drop it
        return None
    return [round(cx1, 2), round(cy1, 2), round(cx2, 2), round(cy2, 2)]


def overlaps(a, b, pad=4):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def remove(root):
    for obj in list(root.children_recursive) + [root]:
        bpy.data.objects.remove(obj, do_unlink=True)


def weighted(rng, items):
    return rng.choices([f for f, _ in items], weights=[w for _, w in items])[0]


def log_uniform(rng, lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def build_scene(args, index):
    rng = random.Random(args.seed * 1_000_003 + index)
    scene = reset_scene(args)
    meta = {"index": index, "seed": args.seed, "width": args.width, "height": args.height}
    meta["lighting"] = setup_lighting(scene, rng)
    cam, meta["camera"] = setup_camera(scene, rng)

    objects = []
    n_drones = 0 if rng.random() < args.empty_frac else rng.choices([1, 2, 3], weights=[0.75, 0.18, 0.07])[0]
    n_distr = rng.choices([0, 1, 2, 3, 5], weights=[0.35, 0.3, 0.15, 0.1, 0.1])[0]
    if n_drones == 0:
        n_distr = max(1, n_distr)
    plan = [("drone", assets.DRONE_BUILDERS, 25)] * n_drones + [("distractor", assets.DISTRACTOR_BUILDERS, 40)] * n_distr
    for label, builders, attitude in plan:
        root, size_m = weighted(rng, builders)(rng)
        target = log_uniform(rng, args.min_px, args.max_px) * (1.3 if label == "distractor" else 1.0)
        for _ in range(12):  # retry until it is in frame and not overlapping anything already placed
            dist = place(scene, cam, root, size_m, target, rng, attitude)
            box = pixel_box(scene, cam, root)
            if box and not any(overlaps(box, o["box"]) for o in objects):
                objects.append({"class": label, "kind": root.name.split(".")[0], "box": box,
                                "distance_m": round(dist, 1), "size_m": round(size_m, 2)})
                break
        else:
            remove(root)
    meta["objects"] = objects
    return scene, meta


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    for i in range(args.start, args.start + args.count):
        stem = os.path.join(args.out, f"{i:06d}")
        if os.path.exists(stem + ".json"):
            continue  # resume after an interruption
        scene, meta = build_scene(args, i)
        scene.render.filepath = os.path.abspath(stem + ".png")
        bpy.ops.render.render(write_still=True)
        with open(stem + ".json", "w") as f:
            json.dump(meta, f, indent=1)
        n = sum(o["class"] == "drone" for o in meta["objects"])
        print(f"[drone-synth] {i:06d}: {n} drone(s), {len(meta['objects']) - n} distractor(s)", flush=True)


if __name__ == "__main__":
    main()

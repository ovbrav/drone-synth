"""Turn transparent Blender renders into a YOLO dataset.

    python -m synth.compose --renders renders --out dataset/synth --variants 2 \
        [--backgrounds path/to/drone-free/sky/photos]

For every render it makes `--variants` images. Each one:
  1. picks a background: a crop of a real drone-free photo (if --backgrounds is given, 70% of the time)
     or a procedurally generated sky (gradient + clouds + optional treeline/horizon);
  2. pastes the render on top, nudging object colours toward the background's brightness;
  3. adds camera effects: blur, downscale/upscale, sensor noise, colour cast, JPEG compression;
  4. writes images/<name>.jpg and labels/<name>.txt (YOLO: `0 cx cy w h`, normalised).
Only drones get labels. Birds, planes and balloons stay unlabeled, so they act as hard negatives.
Boxes are tightened to the visible pixels using the render's alpha channel.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


# ---------------------------------------------------------------- boxes

def tighten_box(alpha, box, thresh=24):
    """Shrink a projected box to the pixels whose alpha is above thresh. None if nothing is visible."""
    h, w = alpha.shape
    x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x2, y2 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    ys, xs = np.nonzero(alpha[y1:y2, x1:x2] > thresh)
    if len(xs) == 0:
        return None
    return [x1 + xs.min(), y1 + ys.min(), x1 + xs.max() + 1, y1 + ys.max() + 1]


def to_yolo(box, w, h, cls=0):
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


# ---------------------------------------------------------------- backgrounds

def _noise(rng, h, w, octaves=5, base=4):
    """Fractal value noise in [0, 1], made by summing upsampled random grids."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gh, gw = base * 2 ** o, int(base * 2 ** o * w / h) + 1
        grid = Image.fromarray((rng.random((gh, gw)) * 255).astype(np.uint8))
        out += amp * np.asarray(grid.resize((w, h), Image.BICUBIC), np.float32) / 255
        total += amp
        amp *= 0.5
    return out / total


SKY_PRESETS = {  # (zenith rgb, horizon rgb)
    "blue": ((60, 110, 190), (170, 200, 230)),
    "pale": ((120, 160, 210), (215, 225, 235)),
    "overcast": ((150, 155, 160), (200, 203, 207)),
    "dark_overcast": ((90, 95, 100), (140, 142, 145)),
    "sunset": ((70, 90, 150), (240, 170, 110)),
    "dusk": ((30, 40, 80), (160, 110, 110)),
}


def procedural_sky(rng, w, h, weather=None):
    """Sky gradient, optional clouds, optional dark horizon band (trees/buildings)."""
    preset = {"overcast": rng.choice(["overcast", "dark_overcast"]), "golden": rng.choice(["sunset", "dusk"])}.get(
        weather, rng.choice(["blue", "blue", "pale", "overcast", "sunset"]))
    top, bottom = (np.array(c, np.float32) for c in SKY_PRESETS[preset])
    top = top * rng.uniform(0.85, 1.15)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None] ** rng.uniform(0.6, 1.8)
    img = top * (1 - t) + bottom * t
    img = np.broadcast_to(img, (h, w, 3)).copy()

    cover = rng.uniform(0, 1)
    if preset.startswith(("overcast", "dark")) or cover > 0.3:
        n = _noise(rng, h, w, octaves=6, base=rng.choice([2, 3, 4]))
        thresh = 1 - cover * 0.9
        cloud = np.clip((n - thresh * 0.7) / 0.3, 0, 1)[..., None]
        shade = 0.75 + 0.35 * _noise(rng, h, w, 4, 3)[..., None]
        cloud_col = np.array([235, 235, 238], np.float32) * rng.uniform(0.6, 1.05) * shade
        img = img * (1 - cloud * 0.9) + cloud_col * cloud * 0.9

    if rng.random() < 0.3:  # treeline / rooftops along the bottom edge
        base_y = h * rng.uniform(0.8, 1.0)
        ridge = base_y - h * 0.08 * _noise(rng, 1, w, 5, 6)[0] * rng.uniform(0.5, 2)
        mask = (np.arange(h)[:, None] > ridge[None, :])[..., None]
        ground = np.array(rng.choice([(30, 40, 28), (45, 45, 48), (60, 55, 50)]), np.float32)
        img = np.where(mask, ground * rng.uniform(0.6, 1.2), img)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def photo_background(rng, path, w, h):
    img = Image.open(path).convert("RGB")
    scale = max(w / img.width, h / img.height) * rng.uniform(1.0, 1.5)
    img = img.resize((max(w, int(img.width * scale)), max(h, int(img.height * scale))), Image.BILINEAR)
    x, y = rng.integers(0, img.width - w + 1), rng.integers(0, img.height - h + 1)
    img = img.crop((x, y, x + w, y + h))
    return img.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else img


# ---------------------------------------------------------------- compositing and camera effects

def composite(rng, bg, fg):
    """Alpha-blend the render over the background, pulling object brightness toward the scene."""
    bg_a = np.asarray(bg, np.float32)
    fg_a = np.asarray(fg, np.float32)
    rgb, alpha = fg_a[..., :3], fg_a[..., 3:] / 255
    if alpha.max() > 0:
        bg_mean = bg_a.mean()
        rgb = rgb * rng.uniform(0.75, 1.1) + (bg_mean - 128) * rng.uniform(0.0, 0.25)
        # atmospheric haze: far objects take on the sky colour a little
        haze = rng.uniform(0, 0.12)
        rgb = rgb * (1 - haze) + bg_a * haze
    out = bg_a * (1 - alpha) + rgb * alpha
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def camera_effects(rng, img):
    w, h = img.size
    if rng.random() < 0.5:  # resolution loss: downscale then back up
        s = rng.uniform(0.4, 0.9)
        img = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    a = np.asarray(img, np.float32)
    a = a * rng.uniform(0.94, 1.06, size=3) * rng.uniform(0.85, 1.15) + rng.uniform(-10, 10)  # white balance and exposure
    if rng.random() < 0.7:
        a = a + rng.normal(0, rng.uniform(1, 7), a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return img, int(rng.integers(45, 96))  # JPEG quality


# ---------------------------------------------------------------- main

def compose_one(rng, png, meta, backgrounds, photo_frac=0.7):
    fg = Image.open(png).convert("RGBA")
    w, h = fg.size
    alpha = np.asarray(fg)[..., 3]
    if backgrounds and rng.random() < photo_frac:
        bg, bg_kind = photo_background(rng, backgrounds[rng.integers(len(backgrounds))], w, h), "photo"
    else:
        bg, bg_kind = procedural_sky(rng, w, h, meta.get("lighting", {}).get("weather")), "procedural"
    img, quality = camera_effects(rng, composite(rng, bg, fg))
    boxes = []
    for obj in meta["objects"]:
        if obj["class"] != "drone":
            continue
        b = tighten_box(alpha, obj["box"])
        if b and (b[2] - b[0]) >= 2 and (b[3] - b[1]) >= 2:
            boxes.append(b)
    return img, quality, boxes, bg_kind


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--renders", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--variants", type=int, default=2, help="background/effect variants per render")
    p.add_argument("--backgrounds", help="folder of drone-free photos to use as backgrounds")
    p.add_argument("--photo-frac", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    backgrounds = sorted(q for q in Path(args.backgrounds).rglob("*") if q.suffix.lower() in IMG_EXTS) \
        if args.backgrounds else []
    renders = sorted(Path(args.renders).glob("*.png"))
    stats = {"images": 0, "drones": 0, "empty": 0, "photo_bg": 0}
    index = []
    for png in renders:
        meta = json.loads(png.with_suffix(".json").read_text())
        for v in range(args.variants):
            rng = np.random.default_rng([args.seed, meta["index"], v])
            img, quality, boxes, bg_kind = compose_one(rng, png, meta, backgrounds, args.photo_frac)
            name = f"synth_{png.stem}_{v}"
            img.save(out / "images" / f"{name}.jpg", quality=quality)
            (out / "labels" / f"{name}.txt").write_text(
                "".join(to_yolo(b, img.width, img.height) + "\n" for b in boxes))
            stats["images"] += 1
            stats["drones"] += len(boxes)
            stats["empty"] += not boxes
            stats["photo_bg"] += bg_kind == "photo"
            index.append({"image": f"{name}.jpg", "render": png.name, "background": bg_kind,
                          "boxes_px": [[int(c) for c in b] for b in boxes]})
    (out / "index.json").write_text(json.dumps(index))
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()

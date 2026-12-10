"""Cut drone-free background crops out of real labeled photos.

    python scripts/extract_backgrounds.py ~/drone-detector/data/subset/train backgrounds/seraphim --max 3000

Real drone photos have real skies, clouds, haze, sensor noise and horizons. Any part of a photo that
lies outside every labeled drone box is a drone-free background we can paste synthetic drones onto.
Use TRAINING images only, never the test split, or the test set would leak into training.
"""
import argparse
import random
from pathlib import Path

from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_boxes(label_path, w, h, margin=0.03):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().split("\n"):
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            m = margin * max(w, h)
            boxes.append(((cx - bw / 2) * w - m, (cy - bh / 2) * h - m, (cx + bw / 2) * w + m, (cy + bh / 2) * h + m))
    return boxes


def free_crop(rng, w, h, boxes, min_frac=0.45, tries=30):
    """A random 16:9-ish crop that touches no box, or None."""
    for _ in range(tries):
        cw = int(w * rng.uniform(min_frac, 1.0))
        ch = min(h, int(cw * rng.uniform(0.5, 0.75)))
        if cw < 160 or ch < 90:
            return None
        x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
        if all(x + cw <= b[0] or b[2] <= x or y + ch <= b[1] or b[3] <= y for b in boxes):
            return (x, y, x + cw, y + ch)
    return None


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("split", help="folder with images/ and labels/ (a TRAINING split)")
    p.add_argument("out")
    p.add_argument("--max", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    split, out = Path(a.split), Path(a.out)
    if "test" in split.parts:
        raise SystemExit("refusing to cut backgrounds from a test split")
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    imgs = sorted(q for q in (split / "images").iterdir() if q.suffix.lower() in EXTS)
    rng.shuffle(imgs)
    n = 0
    for ip in imgs:
        if n >= a.max:
            break
        try:
            img = Image.open(ip).convert("RGB")
        except OSError:
            continue
        crop = free_crop(rng, img.width, img.height, read_boxes(split / "labels" / (ip.stem + ".txt"), *img.size))
        if crop:
            img.crop(crop).save(out / f"bg_{ip.stem}.jpg", quality=92)
            n += 1
    print(f"{n} background crops -> {out}")
    return n


if __name__ == "__main__":
    main()

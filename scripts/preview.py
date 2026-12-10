"""Draw the YOLO boxes on a sample of images and save one contact sheet, to check labels by eye.

    python scripts/preview.py dataset/synth --n 16 --out docs/preview.jpg
"""
import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def draw(img_path, label_path, color=(0, 255, 0)):
    img = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(img)
    w, h = img.size
    if label_path.exists():
        for line in label_path.read_text().split("\n"):
            if not line.strip():
                continue
            _, cx, cy, bw, bh = map(float, line.split())
            x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
            x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
            pad = 3  # draw just outside the box so tiny drones stay visible
            d.rectangle([x1 - pad, y1 - pad, x2 + pad, y2 + pad], outline=color, width=2)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--tile", type=int, default=480)
    p.add_argument("--out", default="preview.jpg")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    root = Path(a.dataset)
    imgs = sorted((root / "images").glob("*.jpg"))
    imgs = random.Random(a.seed).sample(imgs, min(a.n, len(imgs)))
    rows = (len(imgs) + a.cols - 1) // a.cols
    th = a.tile * 9 // 16
    sheet = Image.new("RGB", (a.cols * a.tile, rows * th), "white")
    for i, ip in enumerate(imgs):
        t = draw(ip, root / "labels" / (ip.stem + ".txt"))
        t.thumbnail((a.tile, th))
        sheet.paste(t, ((i % a.cols) * a.tile, (i // a.cols) * th))
    sheet.save(a.out, quality=90)
    print(a.out)


if __name__ == "__main__":
    main()

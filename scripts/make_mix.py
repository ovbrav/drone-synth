"""Build a YOLO data.yaml that mixes real training images with synthetic ones.

    python scripts/make_mix.py --real ~/drone-detector/data/subset --synth dataset/synth \
        --out mixes/full_plus_synth --synth-count 5000
    python scripts/make_mix.py --real ~/drone-detector/data/subset --out mixes/low_real --real-count 1000

The real validation and test splits are always used unchanged, so every model in the comparison is
picked and scored on the same real images. Synthetic images only ever go into training.
"""
import argparse
import random
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)


def is_background(img):
    lbl = img.parent.parent / "labels" / (img.stem + ".txt")
    return not lbl.exists() or not lbl.read_text().strip()


def build(real, out, synth=None, real_count=None, synth_count=None, seed=0):
    real, out = Path(real).expanduser().resolve(), Path(out)
    rng = random.Random(seed)
    train = images(real / "train" / "images")
    if real_count is not None:  # keep the drone / drone-free ratio when sub-sampling
        drones = [p for p in train if not is_background(p)]
        backs = [p for p in train if is_background(p)]
        k_back = round(real_count * len(backs) / max(1, len(train)))
        train = rng.sample(drones, min(len(drones), real_count - k_back)) + rng.sample(backs, min(len(backs), k_back))
    if real_count == 0:
        train = []
    syn = []
    if synth:
        syn = images(Path(synth).expanduser().resolve() / "images")
        if synth_count is not None:
            syn = rng.sample(syn, min(synth_count, len(syn)))
    out.mkdir(parents=True, exist_ok=True)
    lst = out / "train.txt"
    lst.write_text("".join(f"{p}\n" for p in sorted(train + syn)))
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {real}\ntrain: {lst.resolve()}\nval: val/images\ntest: test/images\nnames:\n  0: drone\n")
    info = {"real_train": len(train), "synthetic_train": len(syn), "yaml": str(yaml)}
    print(info)
    return info


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--real", required=True, help="drone-detector subset folder with train/ val/ test/")
    p.add_argument("--synth", help="compose.py output folder")
    p.add_argument("--out", required=True)
    p.add_argument("--real-count", type=int)
    p.add_argument("--synth-count", type=int)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    return build(a.real, a.out, a.synth, a.real_count, a.synth_count, a.seed)


if __name__ == "__main__":
    main()

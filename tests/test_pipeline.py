import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from synth import compose

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_render(tmp, w=320, h=180):
    """A render with one opaque 'drone' square at (100..120, 50..60) and one 'bird' elsewhere."""
    a = np.zeros((h, w, 4), np.uint8)
    a[50:60, 100:120] = (20, 20, 20, 255)
    a[120:130, 200:230] = (40, 30, 20, 255)
    png = tmp / "000000.png"
    Image.fromarray(a, "RGBA").save(png)
    meta = {"index": 0, "lighting": {"weather": "clear"}, "objects": [
        {"class": "drone", "box": [97.5, 47.2, 123.1, 62.9]},  # projected box is a bit loose
        {"class": "distractor", "box": [198, 118, 232, 132]},
    ]}
    png.with_suffix(".json").write_text(json.dumps(meta))
    return png, meta


def test_tighten_box_snaps_to_visible_pixels():
    alpha = np.zeros((100, 100), np.uint8)
    alpha[10:20, 30:45] = 255
    assert compose.tighten_box(alpha, [25.3, 5.1, 50.0, 30.0]) == [30, 10, 45, 20]
    assert compose.tighten_box(alpha, [60, 60, 80, 80]) is None


def test_to_yolo_is_normalised_center_format():
    assert compose.to_yolo([0, 0, 50, 20], 100, 40) == "0 0.250000 0.250000 0.500000 0.500000"


def test_compose_labels_only_drones(tmp_path):
    renders = tmp_path / "r"
    renders.mkdir()
    fake_render(renders)
    stats = compose.main(["--renders", str(renders), "--out", str(tmp_path / "ds"), "--variants", "3"])
    assert stats["images"] == 3 and stats["drones"] == 3
    labels = sorted((tmp_path / "ds" / "labels").glob("*.txt"))
    for lbl in labels:
        lines = lbl.read_text().strip().split("\n")
        assert len(lines) == 1  # the bird is not labeled
        _, cx, cy, bw, bh = map(float, lines[0].split())
        assert abs(cx * 320 - 110) < 0.01 and abs(cy * 180 - 55) < 0.01
        assert abs(bw * 320 - 20) < 0.01 and abs(bh * 180 - 10) < 0.01
    img = Image.open(next((tmp_path / "ds" / "images").glob("*.jpg")))
    assert img.size == (320, 180)


def test_compose_is_deterministic(tmp_path):
    renders = tmp_path / "r"
    renders.mkdir()
    png, meta = fake_render(renders)
    a = compose.compose_one(np.random.default_rng([0, 0, 0]), png, meta, [])
    b = compose.compose_one(np.random.default_rng([0, 0, 0]), png, meta, [])
    assert np.array_equal(np.asarray(a[0]), np.asarray(b[0]))


def test_invisible_drone_is_erased_and_unlabeled(tmp_path):
    a = np.zeros((90, 160, 4), np.uint8)
    a[40:42, 50:52] = (128, 128, 128, 40)  # 2x2 px, nearly transparent: invisible after effects
    a[20:40, 100:130] = (0, 0, 0, 255)     # big black drone: clearly visible
    png = tmp_path / "000000.png"
    Image.fromarray(a, "RGBA").save(png)
    meta = {"index": 0, "objects": [{"class": "drone", "box": [49, 39, 53, 43]},
                                    {"class": "drone", "box": [99, 19, 131, 41]}]}
    img, _, boxes, _, erased = compose.compose_one(np.random.default_rng(1), png, meta, [])
    assert erased == 1 and boxes == [[100, 20, 130, 40]]
    _, _, boxes0, _, erased0 = compose.compose_one(np.random.default_rng(1), png, meta, [], visible_min=0)
    assert erased0 == 0 and len(boxes0) == 2


def test_photo_backgrounds_are_used(tmp_path):
    bgdir = tmp_path / "bg"
    bgdir.mkdir()
    Image.new("RGB", (200, 100), (10, 200, 10)).save(bgdir / "green.jpg")
    renders = tmp_path / "r"
    renders.mkdir()
    fake_render(renders)
    stats = compose.main(["--renders", str(renders), "--out", str(tmp_path / "ds"), "--variants", "4",
                          "--backgrounds", str(bgdir), "--photo-frac", "1.0"])
    assert stats["photo_bg"] == 4


def test_free_crop_avoids_boxes():
    eb = load_script("extract_backgrounds")
    rng = random.Random(0)
    boxes = eb.read_boxes(Path("/nonexistent"), 640, 360)
    assert boxes == []
    box = (300, 150, 340, 190)
    for _ in range(50):
        c = eb.free_crop(rng, 640, 360, [box], min_frac=0.3)
        if c:
            assert c[2] <= box[0] or box[2] <= c[0] or c[3] <= box[1] or box[3] <= c[1]


def test_extract_refuses_test_split(tmp_path):
    eb = load_script("extract_backgrounds")
    with pytest.raises(SystemExit):
        eb.main([str(tmp_path / "test"), str(tmp_path / "out")])


def make_real(tmp):
    for split in ("train", "val", "test"):
        (tmp / split / "images").mkdir(parents=True)
        (tmp / split / "labels").mkdir(parents=True)
    for i in range(20):
        Image.new("RGB", (8, 8)).save(tmp / "train" / "images" / f"d{i}.jpg")
        (tmp / "train" / "labels" / f"d{i}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    for i in range(5):
        Image.new("RGB", (8, 8)).save(tmp / "train" / "images" / f"n{i}.jpg")
        (tmp / "train" / "labels" / f"n{i}.txt").write_text("")
    return tmp


def test_make_mix(tmp_path):
    mm = load_script("make_mix")
    real = make_real(tmp_path / "real")
    syn = tmp_path / "syn" / "images"
    syn.mkdir(parents=True)
    for i in range(7):
        Image.new("RGB", (8, 8)).save(syn / f"s{i}.jpg")
    info = mm.build(real, tmp_path / "mix", synth=tmp_path / "syn", real_count=10, synth_count=4)
    assert info == {"real_train": 10, "synthetic_train": 4, "yaml": str(tmp_path / "mix" / "data.yaml")}
    lines = (tmp_path / "mix" / "train.txt").read_text().split()
    assert sum("/n" in Path(l).name[:2] or Path(l).name.startswith("n") for l in lines) == 2  # ratio kept
    yaml = (tmp_path / "mix" / "data.yaml").read_text()
    assert "val: val/images" in yaml and "test: test/images" in yaml
    assert mm.build(real, tmp_path / "m0", synth=tmp_path / "syn", real_count=0)["real_train"] == 0


def test_summarize(tmp_path):
    sm = load_script("summarize")
    m = {"ultralytics": {"mAP50": 0.9, "mAP50-95": 0.6},
         "at_threshold": {"0.25": {"precision": 0.95, "recall": 0.9, "recall_by_size": {"small": 0.88}}},
         "negatives": {"false_alarm_rate": {"0.25": 0.2, "0.5": 0.1},
                       "by_category": {"airplane": {"false_alarm_rate": 0.3}, "bird": {"false_alarm_rate": 0.15}}}}
    (tmp_path / "full_synth").mkdir()
    (tmp_path / "full_synth" / "metrics.json").write_text(json.dumps(m))
    rows = sm.load(tmp_path, [])
    assert rows[0]["small_recall"] == 0.88
    assert "88.0%" in sm.to_markdown(rows)


@pytest.mark.skipif(importlib.util.find_spec("bpy") is None, reason="needs Blender's bpy module")
def test_render_smoke(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "synth" / "render.py"), "--out", str(tmp_path), "--count", "2",
                    "--width", "160", "--height", "90", "--engine", "CYCLES", "--samples", "2"], check=True)
    meta = json.loads((tmp_path / "000000.json").read_text())
    assert (tmp_path / "000000.png").exists()
    for o in meta["objects"]:
        x1, y1, x2, y2 = o["box"]
        assert 0 <= x1 < x2 <= 160 and 0 <= y1 < y2 <= 90

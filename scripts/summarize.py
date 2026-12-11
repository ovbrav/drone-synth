"""Collect results/<model>/metrics.json files into one comparison table.

    python scripts/summarize.py results --baseline v2=~/drone-detector/results_v2/metrics.json --out results/summary.md
"""
import argparse
import json
from pathlib import Path

ORDER = ["v2", "synth_only", "synth_only_v2", "low_real", "low_real_synth", "low_real_synth_v2", "full_cont", "full_synth",
         "full_synth_v2"]
LABELS = {
    "v2": "v2 (shipped)",
    "synth_only": "Synthetic only (0 real)",
    "low_real": "1,000 real",
    "low_real_synth": "1,000 real + 5,000 synthetic",
    "full_cont": "v2 + 10 more epochs (control)",
    "full_synth": "v2 + 10 epochs with synthetic",
    "synth_only_v2": "Synthetic only (kites + label fix)",
    "low_real_synth_v2": "1,000 real + 5,000 synthetic (kites + label fix)",
    "full_synth_v2": "v2 + 10 epochs with synthetic (kites + label fix)",
}


def pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def row(name, m):
    a = m["at_threshold"]["0.25"]
    neg = m.get("negatives") or {}
    fa = neg.get("false_alarm_rate", {})
    cat = neg.get("by_category", {})
    return {
        "model": LABELS.get(name, name),
        "precision": a["precision"], "recall": a["recall"],
        "small_recall": a["recall_by_size"]["small"],
        "mAP50": m["ultralytics"]["mAP50"], "mAP50-95": m["ultralytics"]["mAP50-95"],
        "fa_025": fa.get("0.25"), "fa_05": fa.get("0.5"),
        "fa_airplane": cat.get("airplane", {}).get("false_alarm_rate"),
        "fa_bird": cat.get("bird", {}).get("false_alarm_rate"),
    }


def load(results, baselines):
    found = {}
    for b in baselines:
        name, path = b.split("=", 1)
        found[name] = json.loads(Path(path).expanduser().read_text())
    for p in sorted(Path(results).glob("*/metrics.json")):
        found[p.parent.name] = json.loads(p.read_text())
    names = [n for n in ORDER if n in found] + sorted(n for n in found if n not in ORDER)
    return [row(n, found[n]) for n in names]


def to_markdown(rows):
    head = ("| Model | Precision | Recall | Small-drone recall | mAP50 | mAP50-95 | False alarms @0.25 "
            "| @0.5 | Airplanes | Birds |\n|---|---|---|---|---|---|---|---|---|---|\n")
    body = "".join(
        f"| {r['model']} | {pct(r['precision'])} | {pct(r['recall'])} | {pct(r['small_recall'])} | {pct(r['mAP50'])} "
        f"| {pct(r['mAP50-95'])} | {pct(r['fa_025'])} | {pct(r['fa_05'])} | {pct(r['fa_airplane'])} | {pct(r['fa_bird'])} |\n"
        for r in rows)
    note = ("\nAll scores on the same real held-out test set (Seraphim test split) and the same 1,050 drone-free "
            "COCO photos; precision/recall at confidence 0.25. Synthetic images are only ever used for training.\n")
    return head + body + note


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("results")
    p.add_argument("--baseline", action="append", default=[], help="name=path/to/metrics.json")
    p.add_argument("--out")
    a = p.parse_args(argv)
    rows = load(a.results, a.baseline)
    md = to_markdown(rows)
    if a.out:
        Path(a.out).write_text(md)
        Path(a.out).with_suffix(".json").write_text(json.dumps(rows, indent=1))
    print(md)
    return rows


if __name__ == "__main__":
    main()

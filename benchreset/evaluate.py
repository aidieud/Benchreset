"""Evaluate diff predictions vs ground truth on the synthetic set.

Ground-truth diff = diff(reference GT, scene GT).
Predicted diff    = diff(reference GT, model inventory).
Metrics: precision/recall for missing, extra, misplaced (item-name level).
With MockAdapter these numbers measure the pipeline, NOT VisionPsy2.
"""
from __future__ import annotations

import json
from pathlib import Path

from .dataset import CATALOG
from .diff import diff_inventories
from .model_adapter import MockAdapter


def _names(entries):
    return {e["name"] for e in entries}


def evaluate(data_dir="data", adapter=None):
    data = Path(data_dir)
    manifest = json.loads((data / "manifest.json").read_text())
    adapter = adapter or MockAdapter(data / "recorded")
    ref_gt = manifest["scenes"]["reference"]["items"]
    rows, totals = [], {}
    for scene, gt in manifest["scenes"].items():
        if scene == "reference":
            continue
        truth = diff_inventories(ref_gt, gt["items"])
        inv = adapter.analyze(data / "scenes" / f"{scene}.png", CATALOG)
        pred = diff_inventories(ref_gt, inv.items)
        row = {"scene": scene, "model": inv.model,
               "raw_answer": inv.raw_answer, "predicted": pred["summary"],
               "truth": truth["summary"]}
        for kind in ("missing", "extra", "misplaced"):
            t, p = _names(truth[kind]), _names(pred[kind])
            tp, fp, fn = len(t & p), len(p - t), len(t - p)
            row[kind] = {"tp": tp, "fp": fp, "fn": fn}
            agg = totals.setdefault(kind, {"tp": 0, "fp": 0, "fn": 0})
            for k in agg:
                agg[k] += row[kind][k]
        rows.append(row)
    metrics = {}
    for kind, a in totals.items():
        precision = a["tp"] / (a["tp"] + a["fp"]) if a["tp"] + a["fp"] else 1.0
        recall = a["tp"] / (a["tp"] + a["fn"]) if a["tp"] + a["fn"] else 1.0
        metrics[kind] = {**a, "precision": round(precision, 3),
                         "recall": round(recall, 3)}
    return {"adapter": adapter.name, "scenes": rows, "metrics": metrics}


if __name__ == "__main__":
    import sys
    result = evaluate(sys.argv[1] if len(sys.argv) > 1 else "data")
    print(json.dumps(result, indent=2))
    Path("data/results_mock.json").write_text(json.dumps(result, indent=2))

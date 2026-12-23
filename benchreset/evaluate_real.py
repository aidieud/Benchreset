"""Evaluate a real-model run (data/results_real.json) vs ground truth.

Same metric definition as evaluate.py: ground-truth diff =
diff(reference GT, scene GT); predicted diff = diff(reference GT,
model inventory); precision/recall at item-name level (name sets per
scene, so duplicate names in one scene count once). The reference
scene itself is reported as a sanity check but excluded from the
aggregate metrics, matching evaluate.py.
"""
from __future__ import annotations

import json
from pathlib import Path

from .diff import diff_inventories


def _names(entries):
    return {e["name"] for e in entries}


def evaluate_real(data_dir="data"):
    data = Path(data_dir)
    manifest = json.loads((data / "manifest.json").read_text())
    real = json.loads((data / "results_real.json").read_text())
    ref_gt = manifest["scenes"]["reference"]["items"]
    rows, totals = [], {}
    for scene, gt in manifest["scenes"].items():
        run = real[scene]
        truth = diff_inventories(ref_gt, gt["items"])
        pred = diff_inventories(ref_gt, run["items"])
        row = {"scene": scene, "model": run["model"],
               "latency_ms": run["latency_ms"],
               "raw_answer": run["raw_answer"],
               "predicted": pred, "truth_summary": truth["summary"]}
        if scene != "reference":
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
    lat = [r["latency_ms"] for r in rows]
    return {"source": "data/results_real.json", "scenes": rows,
            "metrics": metrics,
            "latency_ms": {"mean": round(sum(lat) / len(lat), 1),
                           "min": min(lat), "max": max(lat)}}


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    result = evaluate_real(data_dir)
    for r in result["scenes"]:
        s = r["predicted"]["summary"]
        print(f"{r['scene']:26s} latency={r['latency_ms']:8.1f}ms "
              f"matched={s['matched']} misplaced={s['misplaced']} "
              f"missing={s['missing']} extra={s['extra']} "
              f"uncertain={s['uncertain']}")
    print(json.dumps({"metrics": result["metrics"],
                      "latency_ms": result["latency_ms"]}, indent=2))
    Path(data_dir, "results_real_analysis.json").write_text(
        json.dumps(result, indent=2))

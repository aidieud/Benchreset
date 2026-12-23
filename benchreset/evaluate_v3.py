"""Evaluate v3 run; compare v1/v2/v3 with the same metric definition.

V3 items parsed strictly 6/6 scenes (empty_zones removed, 256-token cap
restored), so no salvage needed; v2 still uses salvaged items.
"""
from __future__ import annotations
import json
from pathlib import Path
from .evaluate_v2 import evaluate_file

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    results = {
        "v1": evaluate_file(data_dir, "results_real.json"),
        "v2_salvaged": evaluate_file(data_dir, "results_real_v2.json", salvage=True),
        "v3": evaluate_file(data_dir, "results_real_v3.json"),
    }
    for label, res in results.items():
        print(label)
        for r in res["scenes"]:
            s = r["predicted"]["summary"]
            print(f"  {r['scene']:26s} lat={r['latency_ms']:8.1f} matched={s['matched']} "
                  f"misplaced={s['misplaced']} missing={s['missing']} extra={s['extra']} "
                  f"uncertain={s['uncertain']} items={[i['name'] for i in r['items_used']]}")
        print(" ", json.dumps({"metrics": res["metrics"],
                                "item_accuracy": res["item_accuracy"],
                                "latency_ms": res["latency_ms"]}))
    Path(data_dir, "results_real_v3_analysis.json").write_text(
        json.dumps(results, indent=2))

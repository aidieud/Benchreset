"""Evaluate v2 run with salvage parser; compare against v1 analysis.

Same metric definition as evaluate_real.py. V2 items are salvaged from
raw_answer (strict parser returned [] in 3/6 scenes); salvaged items are
recorded in the output so the recovery is auditable.
"""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from .diff import diff_inventories
from .salvage import salvage_items

def _names(e): return {x["name"] for x in e}

def evaluate_file(data_dir, filename, salvage=False):
    data = Path(data_dir)
    manifest = json.loads((data/"manifest.json").read_text())
    run_data = json.loads((data/filename).read_text())
    ref_gt = manifest["scenes"]["reference"]["items"]
    rows, totals = [], {}
    correct = total_gt = 0
    for scene, gt in manifest["scenes"].items():
        run = run_data[scene]
        items = salvage_items(run["raw_answer"]) if salvage else run["items"]
        truth = diff_inventories(ref_gt, gt["items"])
        pred = diff_inventories(ref_gt, items)
        if scene != "reference":
            gt_pairs = Counter((i["name"], i["zone"]) for i in gt["items"])
            pred_pairs = Counter((i["name"], i["zone"]) for i in items)
            correct += sum((gt_pairs & pred_pairs).values())
            total_gt += sum(gt_pairs.values())
            for kind in ("missing","extra","misplaced"):
                t,p = _names(truth[kind]), _names(pred[kind])
                tp,fp,fn = len(t&p), len(p-t), len(t-p)
                agg = totals.setdefault(kind, {"tp":0,"fp":0,"fn":0})
                agg["tp"]+=tp; agg["fp"]+=fp; agg["fn"]+=fn
        rows.append({"scene":scene,"latency_ms":run["latency_ms"],
                     "strict_items":run["items"],"items_used":items,
                     "predicted":pred,"truth_summary":truth["summary"]})
    metrics={}
    for kind,a in totals.items():
        metrics[kind]={**a,
          "precision":round(a["tp"]/(a["tp"]+a["fp"]),3) if a["tp"]+a["fp"] else 1.0,
          "recall":round(a["tp"]/(a["tp"]+a["fn"]),3) if a["tp"]+a["fn"] else 1.0}
    lat=[r["latency_ms"] for r in rows]
    return {"source":f"data/{filename}","salvaged":salvage,"scenes":rows,
            "metrics":metrics,
            "item_accuracy":{"correct":correct,"total":total_gt,
                             "rate":round(correct/total_gt,3) if total_gt else None},
            "latency_ms":{"mean":round(sum(lat)/len(lat),1),"min":min(lat),"max":max(lat)}}

if __name__=="__main__":
    import sys
    data_dir=sys.argv[1] if len(sys.argv)>1 else "data"
    v1=evaluate_file(data_dir,"results_real.json")
    v2=evaluate_file(data_dir,"results_real_v2.json",salvage=True)
    for label,res in (("v1",v1),("v2-salvaged",v2)):
        print(label)
        for r in res["scenes"]:
            s=r["predicted"]["summary"]
            print(f"  {r['scene']:26s} lat={r['latency_ms']:8.1f} matched={s['matched']} misplaced={s['misplaced']} missing={s['missing']} extra={s['extra']} uncertain={s['uncertain']} items={[i['name'] for i in r['items_used']]}")
        print(" ",json.dumps({"metrics":res["metrics"],"item_accuracy":res["item_accuracy"],"latency_ms":res["latency_ms"]}))
    Path(data_dir,"results_real_v2_analysis.json").write_text(json.dumps(
        {"v2_salvaged":v2,"v1_recomputed":v1},indent=2))

"""Deterministic inventory diff. No model code in here — this is the verifier.

Given a reference inventory (what should be on the bench) and a current
inventory (what the model saw), classify every item as:
  matched    present in the expected zone
  misplaced  present, but in a different zone than reference
  missing    in reference, not seen now
  extra      seen now, not in reference
  uncertain  seen with confidence below threshold -> user must confirm

Corrections: the user can confirm/reject uncertain items and mark missing
items as actually present (model missed them) etc. apply_corrections()
returns a final report that keeps the original model answer next to the
corrected result, as the hackathon RESULTS.md requires.

Rename suggestions: a missing item and an extra/uncertain item in the same
zone usually mean the model misnamed one tool (real runs: pliers->scissors,
wrench->key, multimeter->utility knife), which otherwise manufactures a
false missing+extra pair. diff_inventories() pairs those up one-to-one in
'rename_suggestions' so the UI can ask one question — "same tool, misnamed?"
— and a single confirm_rename correction clears both sides. Suggestions
never change the buckets by themselves; only the human confirms.
"""
from __future__ import annotations

from collections import Counter, defaultdict

UNCERTAIN_THRESHOLD = 0.65


def _norm(name):
    return " ".join(str(name).strip().lower().replace("_", " ").split())


def diff_inventories(reference_items, current_items,
                     uncertain_threshold=UNCERTAIN_THRESHOLD):
    """reference_items / current_items: iterables of DetectedItem-like objects
    or dicts with name/zone[/confidence]. Returns a plain dict report."""
    def as_tuple(it):
        if isinstance(it, dict):
            return _norm(it["name"]), it["zone"], float(it.get("confidence", 1.0))
        return _norm(it.name), it.zone, float(getattr(it, "confidence", 1.0))

    ref = [as_tuple(i) for i in reference_items]
    cur = [as_tuple(i) for i in current_items]

    ref_by_name = defaultdict(list)
    for name, zone, _ in ref:
        ref_by_name[name].append(zone)
    cur_by_name = defaultdict(list)
    for name, zone, conf in cur:
        cur_by_name[name].append((zone, conf))

    matched, misplaced, missing, extra, uncertain = [], [], [], [], []

    for name in sorted(set(ref_by_name) | set(cur_by_name)):
        ref_zones = list(ref_by_name.get(name, []))
        cur_entries = list(cur_by_name.get(name, []))

        # exact zone matches first
        remaining_cur = []
        for zone, conf in cur_entries:
            if zone in ref_zones:
                ref_zones.remove(zone)
                entry = {"name": name, "zone": zone, "confidence": conf}
                (uncertain if conf < uncertain_threshold else matched).append(
                    {**entry, "status": "uncertain" if conf < uncertain_threshold
                     else "matched"})
            else:
                remaining_cur.append((zone, conf))

        # leftover current items pair with leftover reference zones = misplaced
        for zone, conf in remaining_cur:
            if ref_zones:
                expected = ref_zones.pop(0)
                entry = {"name": name, "zone": zone, "expected_zone": expected,
                         "confidence": conf, "status": "misplaced"}
                (uncertain if conf < uncertain_threshold else misplaced).append(entry)
            else:
                entry = {"name": name, "zone": zone, "confidence": conf,
                         "status": "extra"}
                (uncertain if conf < uncertain_threshold else extra).append(entry)

        for zone in ref_zones:
            missing.append({"name": name, "zone": zone, "status": "missing"})

    # Same-zone missing + extra/uncertain = likely one misnamed tool.
    # Pair greedily one-to-one, most confident sighting first.
    seen_candidates = sorted(
        [e for e in extra] + [e for e in uncertain if e["status"] == "extra"],
        key=lambda e: -e["confidence"])
    rename_suggestions, paired_seen = [], set()
    for miss in missing:
        for seen in seen_candidates:
            if id(seen) in paired_seen or seen["zone"] != miss["zone"]:
                continue
            paired_seen.add(id(seen))
            rename_suggestions.append({
                "missing_name": miss["name"], "seen_name": seen["name"],
                "zone": miss["zone"], "confidence": seen["confidence"],
                "action": "confirm_rename",
                "question": (f"Model saw '{seen['name']}' in {miss['zone']} "
                             f"where '{miss['name']}' should be — same tool, "
                             f"misnamed?"),
            })
            break

    ok = not (missing or extra or misplaced or uncertain)
    return {
        "ok": ok,
        "matched": matched,
        "misplaced": misplaced,
        "missing": missing,
        "extra": extra,
        "uncertain": uncertain,
        "rename_suggestions": rename_suggestions,
        "summary": {
            "matched": len(matched), "misplaced": len(misplaced),
            "missing": len(missing), "extra": len(extra),
            "uncertain": len(uncertain),
        },
    }


def apply_corrections(report, corrections):
    """corrections: list of dicts {name, action, zone?} where action is one of
      confirm_present  item really is there (clears missing/uncertain)
      confirm_absent   item really is gone (clears uncertain/extra doubt)
      confirm_zone     misplaced item accepted in its current zone
      confirm_rename   {name: missing_name, seen_name}: the extra/uncertain
                       item seen_name in the same zone IS the missing item,
                       misnamed by the model; clears both sides at once
    Returns final report with original buckets preserved under 'original'
    and a 'corrections' log marking every human change.
    """
    import copy
    final = copy.deepcopy(report)
    final["original"] = {k: copy.deepcopy(report[k]) for k in
                         ("matched", "misplaced", "missing", "extra", "uncertain")}
    log = []
    for corr in corrections:
        name, action = _norm(corr["name"]), corr["action"]
        if action == "confirm_rename":
            seen_name = _norm(corr.get("seen_name", ""))
            miss = next((e for e in final["missing"] if e["name"] == name),
                        None)
            seen = seen_bucket = None
            for bucket in ("extra", "uncertain"):
                seen = next((e for e in final[bucket]
                             if e["name"] == seen_name
                             and miss is not None
                             and e["zone"] == miss["zone"]), None)
                if seen is not None:
                    seen_bucket = bucket
                    break
            if miss is None or seen is None:
                log.append({**corr, "applied": False,
                            "reason": "rename pair not in report"})
                continue
            final["missing"].remove(miss)
            final[seen_bucket].remove(seen)
            final["matched"].append({
                "name": name, "zone": miss["zone"],
                "confidence": seen["confidence"], "status": "matched",
                "corrected": True, "corrected_from": seen_name})
            log.append({**corr, "applied": True,
                        "from_status": "missing+extra"})
            continue
        moved = None
        for bucket in ("missing", "uncertain", "extra", "misplaced"):
            for entry in list(final[bucket]):
                if entry["name"] == name:
                    final[bucket].remove(entry)
                    moved = entry
                    break
            if moved:
                break
        if moved is None:
            log.append({**corr, "applied": False, "reason": "item not in report"})
            continue
        if action == "confirm_present":
            final["matched"].append({**moved, "status": "matched",
                                      "corrected": True})
        elif action == "confirm_absent":
            if moved["status"] in ("extra", "uncertain"):
                final["extra"].append({**moved, "status": "extra",
                                        "corrected": True})
            else:
                final["missing"].append({**moved, "status": "missing",
                                          "corrected": True})
        elif action == "confirm_zone":
            final["matched"].append({**moved, "status": "matched",
                                      "corrected": True})
        else:
            log.append({**corr, "applied": False, "reason": "unknown action"})
            continue
        log.append({**corr, "applied": True,
                    "from_status": moved["status"]})
    final["corrections"] = log
    still_missing = {(e["name"], e["zone"]) for e in final["missing"]}
    final["rename_suggestions"] = [
        s for s in final.get("rename_suggestions", [])
        if (s["missing_name"], s["zone"]) in still_missing]
    final["summary"] = {k: len(final[k]) for k in
                        ("matched", "misplaced", "missing", "extra", "uncertain")}
    final["ok"] = not (final["missing"] or final["extra"]
                       or final["misplaced"] or final["uncertain"])
    return final

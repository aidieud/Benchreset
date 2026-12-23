import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchreset.diff import apply_corrections, diff_inventories

REF = [{"name": "screwdriver", "zone": "top-left"},
       {"name": "hammer", "zone": "top-center"},
       {"name": "wrench", "zone": "top-right"}]


def cur(*items):
    return [{"name": n, "zone": z, "confidence": c} for n, z, c in items]


class TestDiff(unittest.TestCase):
    def test_clean_match(self):
        r = diff_inventories(REF, cur(("screwdriver", "top-left", .9),
                                      ("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9)))
        self.assertTrue(r["ok"])
        self.assertEqual(r["summary"]["matched"], 3)

    def test_missing(self):
        r = diff_inventories(REF, cur(("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9)))
        self.assertEqual([e["name"] for e in r["missing"]], ["screwdriver"])
        self.assertFalse(r["ok"])

    def test_extra(self):
        r = diff_inventories(REF, cur(("screwdriver", "top-left", .9),
                                      ("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9),
                                      ("scissors", "top-left", .9)))
        self.assertEqual([e["name"] for e in r["extra"]], ["scissors"])

    def test_misplaced_swap(self):
        r = diff_inventories(REF, cur(("screwdriver", "top-left", .9),
                                      ("hammer", "top-right", .9),
                                      ("wrench", "top-center", .9)))
        self.assertEqual({e["name"] for e in r["misplaced"]},
                         {"hammer", "wrench"})
        self.assertEqual(r["summary"]["missing"], 0)

    def test_uncertain_low_confidence(self):
        r = diff_inventories(REF, cur(("screwdriver", "top-left", .5),
                                      ("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9)))
        self.assertEqual([e["name"] for e in r["uncertain"]], ["screwdriver"])
        self.assertFalse(r["ok"])

    def test_duplicate_items_counted(self):
        ref = REF + [{"name": "screwdriver", "zone": "bottom-left"}]
        r = diff_inventories(ref, cur(("screwdriver", "top-left", .9),
                                      ("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9)))
        self.assertEqual(len(r["missing"]), 1)
        self.assertEqual(r["missing"][0]["zone"], "bottom-left")

    def test_name_normalization(self):
        r = diff_inventories(REF, cur((" ScrewDriver ", "top-left", .9),
                                      ("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9)))
        self.assertTrue(r["ok"])

    def test_correction_confirm_present_clears_missing(self):
        r = diff_inventories(REF, cur(("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9)))
        final = apply_corrections(
            r, [{"name": "screwdriver", "action": "confirm_present"}])
        self.assertTrue(final["ok"])
        self.assertEqual(len(final["original"]["missing"]), 1)  # original kept
        self.assertTrue(final["corrections"][0]["applied"])
        self.assertEqual(final["corrections"][0]["from_status"], "missing")

    def test_rename_suggestion_same_zone_missing_extra(self):
        # Real v1 failure: pliers seen as scissors in the pliers' own zone.
        ref = REF + [{"name": "pliers", "zone": "bottom-left"}]
        r = diff_inventories(ref, cur(("screwdriver", "top-left", .9),
                                      ("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9),
                                      ("scissors", "bottom-left", .9)))
        self.assertEqual(len(r["rename_suggestions"]), 1)
        s = r["rename_suggestions"][0]
        self.assertEqual((s["missing_name"], s["seen_name"], s["zone"]),
                         ("pliers", "scissors", "bottom-left"))
        # Suggestion alone changes nothing until the human confirms.
        self.assertEqual(len(r["missing"]), 1)
        self.assertEqual(len(r["extra"]), 1)

    def test_no_rename_suggestion_across_zones(self):
        r = diff_inventories(REF, cur(("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9),
                                      ("scissors", "bottom-left", .9)))
        self.assertEqual(r["rename_suggestions"], [])

    def test_rename_suggestion_low_confidence_seen_item(self):
        # Real v3 failure: multimeter -> utility knife at conf 0.3 (uncertain).
        ref = REF + [{"name": "multimeter", "zone": "bottom-right"}]
        r = diff_inventories(ref, cur(("screwdriver", "top-left", .9),
                                      ("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9),
                                      ("utility knife", "bottom-right", .3)))
        self.assertEqual(len(r["rename_suggestions"]), 1)
        self.assertEqual(r["rename_suggestions"][0]["seen_name"],
                         "utility knife")

    def test_confirm_rename_clears_both_sides(self):
        ref = REF + [{"name": "pliers", "zone": "bottom-left"}]
        r = diff_inventories(ref, cur(("screwdriver", "top-left", .9),
                                      ("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9),
                                      ("scissors", "bottom-left", .9)))
        final = apply_corrections(r, [{"name": "pliers",
                                       "action": "confirm_rename",
                                       "seen_name": "scissors"}])
        self.assertTrue(final["ok"])
        self.assertEqual(final["rename_suggestions"], [])
        self.assertEqual(len(final["original"]["missing"]), 1)
        self.assertEqual(len(final["original"]["extra"]), 1)
        fixed = [e for e in final["matched"] if e["name"] == "pliers"][0]
        self.assertEqual(fixed["corrected_from"], "scissors")
        self.assertTrue(final["corrections"][0]["applied"])

    def test_confirm_rename_unknown_pair_logged(self):
        r = diff_inventories(REF, cur(("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9)))
        final = apply_corrections(r, [{"name": "screwdriver",
                                       "action": "confirm_rename",
                                       "seen_name": "scissors"}])
        self.assertFalse(final["corrections"][0]["applied"])
        self.assertEqual(len(final["missing"]), 1)  # untouched

    def test_correction_unknown_item_logged(self):
        r = diff_inventories(REF, cur(("hammer", "top-center", .9),
                                      ("wrench", "top-right", .9)))
        final = apply_corrections(
            r, [{"name": "drill", "action": "confirm_present"}])
        self.assertFalse(final["corrections"][0]["applied"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

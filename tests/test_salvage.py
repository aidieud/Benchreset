import unittest
from benchreset.salvage import salvage_items, parse_items

TRUNCATED = '''{"items": [
 {"name": "screwdriver", "zone": "top-left", "confidence": 0.3},
 {"name": "utility knife", "zone": "empty_zones", "confidence": 0.3},
 {"name": "multimeter", "zone": "bottom-right", "confidence": 0.3},
 {"name": "scissors", "zone": "bottom-left",'''

class SalvageTest(unittest.TestCase):
    def test_truncated_and_invalid_zone(self):
        items = salvage_items(TRUNCATED)
        self.assertEqual([i["name"] for i in items], ["screwdriver", "multimeter"])
    def test_dedupe_first_wins(self):
        raw = ('{"name":"Hammer","zone":"top-center","confidence":0.8}'
               '{"name":"hammer","zone":"top-center","confidence":0.3}')
        items = salvage_items(raw)
        self.assertEqual(len(items), 1); self.assertEqual(items[0]["confidence"], 0.8)
    def test_same_name_different_zone_kept(self):
        raw = ('{"name":"scissors","zone":"top-left","confidence":0.8}'
               '{"name":"scissors","zone":"bottom-left","confidence":0.7}')
        self.assertEqual(len(salvage_items(raw)), 2)
    def test_empty_and_garbage(self):
        self.assertEqual(salvage_items(""), []); self.assertEqual(salvage_items("no json"), [])
    def test_parse_strict_then_salvage(self):
        good = '{"items":[{"name":"hammer","zone":"top-center","confidence":0.8}],"empty_zones":[]}'
        self.assertEqual(len(parse_items(good)), 1)
        self.assertEqual(len(parse_items(TRUNCATED)), 2)

if __name__ == "__main__":
    unittest.main()

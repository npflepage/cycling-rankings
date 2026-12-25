"""Checks on the merge step and on every file in data/."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from merge_results import dumps, duplicates, merge  # noqa: E402


def race(rid, date="2020-05-01", order="ABCDEF"):
    return {"id": rid, "name": rid, "date": date, "category": "one_day",
            "results": [[i + 1, r] for i, r in enumerate(order)]}


class Merge(unittest.TestCase):
    def test_same_race_is_never_added_twice(self):
        races, report = merge([race("a")], [race("a"), race("a")], 2020)
        self.assertEqual(len(races), 1)
        self.assertEqual((report["added"], report["updated"]), ([], []))

    def test_same_race_under_a_new_id_is_not_added(self):
        races, report = merge([race("a")], [race("renamed")], 2020)
        self.assertEqual([r["id"] for r in races], ["a"])
        self.assertEqual(len(report["renamed"]), 1)

    def test_corrected_results_replace_the_old_ones(self):
        races, report = merge([race("a")], [race("a", order="BACDEF")], 2020)
        self.assertEqual(len(races), 1)
        self.assertEqual(races[0]["results"][0], [1, "B"])
        self.assertEqual(report["updated"], ["a"])

    def test_full_results_replace_partial_ones_and_never_the_reverse(self):
        top = {**race("a", order="ABCDE"), "partial": True}
        races, report = merge([top], [race("a", order="ABCDEFGH")], 2020)
        self.assertEqual((len(races), len(races[0]["results"])), (1, 8))
        self.assertNotIn("partial", races[0])
        races, report = merge([top], [race("other_id", order="ABCDEFGH")], 2020)
        self.assertEqual([r["id"] for r in races], ["other_id"])
        races, report = merge([race("a", order="ABCDEFGH")], [top], 2020)
        self.assertEqual(len(races[0]["results"]), 8)
        self.assertEqual(report["updated"], [])

    def test_new_race_is_added(self):
        races, report = merge([race("a")], [race("b", "2020-06-01")], 2020)
        self.assertEqual(report["added"], ["b"])
        self.assertEqual(duplicates(races), [])

    def test_empty_and_misdated_races_are_left_out(self):
        races, report = merge([race("a")], [race("b", order=""), race("c", "2019-01-01")], 2020)
        self.assertEqual(len(races), 1)
        self.assertEqual(len(report["skipped"]), 1)


class DataFiles(unittest.TestCase):
    def test_no_duplicates_and_right_year(self):
        files = sorted((ROOT / "data").glob("*.json"))
        self.assertTrue(files)
        for f in files:
            with self.subTest(f.name):
                data = json.loads(f.read_text(encoding="utf-8"))
                races = data["races"]
                self.assertEqual(str(data["year"]), f.stem)
                self.assertEqual(duplicates(races), [])
                for r in races:
                    if r.get("date"):
                        self.assertTrue(r["date"].startswith(f.stem), r["id"])

    def test_writing_a_file_keeps_its_layout(self):
        raw = (ROOT / "data" / "2026.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        self.assertEqual(dumps(data["year"], data["races"]).strip(), raw.strip())


if __name__ == "__main__":
    unittest.main()

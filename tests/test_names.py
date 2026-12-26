"""Checks on model/rider_names.json and on how it is applied."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))

from export_for_web import RIDER_NAMES, apply_rider_names  # noqa: E402

NAMES = {"renamed": {"Mcnulty B": "McNulty B"},
         "by_year": {"Peron A": {"Peron A": [1995, 2006], "Peron A (from 2010)": [2010]}},
         "by_result": {"1999-05-01 x": {"2": "Peron A", "7": None}}}


def one(date, *results):
    races = [{"id": "x", "date": date, "results": [list(r) for r in results]}]
    return races, apply_rider_names(races, NAMES)


class Apply(unittest.TestCase):
    def test_spelling_is_corrected(self):
        races, _ = one("2024-01-01", (1, "Mcnulty B"), (2, "Other"))
        self.assertEqual(races[0]["results"], [[1, "McNulty B"], [2, "Other"]])

    def test_namesakes_are_told_apart_by_season(self):
        self.assertEqual(one("1995-01-01", (3, "Peron A"))[0][0]["results"], [[3, "Peron A"]])
        self.assertEqual(one("2010-01-01", (3, "Peron A"))[0][0]["results"], [[3, "Peron A (from 2010)"]])

    def test_race_beats_season_and_unknown_riders_are_left_out(self):
        races, _ = one("1999-05-01", (2, "Peron A"), (7, "Peron A"))
        self.assertEqual(races[0]["results"], [[2, "Peron A"]])

    def test_a_season_not_covered_is_reported(self):
        races, guessed = one("2011-01-01", (1, "Peron A"))
        self.assertEqual(races[0]["results"], [[1, "Peron A (from 2010)"]])
        self.assertEqual(len(guessed), 1)


class RealFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names = json.loads(RIDER_NAMES.read_text(encoding="utf-8"))
        cls.races = [r for f in sorted((ROOT / "data").glob("*.json"))
                     for r in json.loads(f.read_text(encoding="utf-8"))["races"]
                     if r.get("date") and r.get("results")]
        cls.before = [len(r["results"]) for r in cls.races]
        cls.guessed = apply_rider_names(cls.races, cls.names)

    def test_only_results_of_unknown_riders_disappear(self):
        left_out = sum(v is None for rows in self.names["by_result"].values() for v in rows.values())
        self.assertEqual(sum(self.before) - sum(len(r["results"]) for r in self.races), left_out)

    def test_nobody_finishes_a_race_twice(self):
        # PCS lists two teams twice in this team time trial.
        known = {"tirreno_adriatico_2018_s1_ttt"}
        twice = {r["id"] for r in self.races
                 if max(Counter(n for _, n in r["results"]).values(), default=0) > 1}
        self.assertEqual(twice - known, set())

    def test_no_corrected_name_is_still_in_use(self):
        used = {n for r in self.races for _, n in r["results"]}
        self.assertEqual(used & (set(self.names["renamed"]) - set(self.names["renamed"].values())), set())

    def test_every_season_is_covered(self):
        self.assertEqual(self.guessed, [], "run scripts/rider_names.py")


if __name__ == "__main__":
    unittest.main()

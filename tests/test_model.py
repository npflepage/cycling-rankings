"""Checks on the ratings export. Run with: uv run python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))

import export_for_web as ex  # noqa: E402


def race(date, order, name="Race", points=80, **extra):
    return {"id": f"{name}/{date}", "date": date, "name": name, "type": "sprint",
            "category": "one_day", "points": points,
            "results": [[i + 1, r] for i, r in enumerate(order)], **extra}


def engine(races):
    eng = ex.BTEngine()
    for i, r in enumerate(races):
        eng.process_race({**r, "idx": i})
    return eng


class MissingPoints(unittest.TestCase):
    def test_nearest_edition_is_used(self):
        races = [race("1998-07-01", "AB", "Tour GC", 500),
                 race("2004-07-01", "AB", "Tour GC", None),
                 race("2007-07-01", "AB", "Tour GC", 400),
                 race("2004-03-01", "AB", "Other", 10)]
        ex.fill_missing_points(races)
        self.assertEqual(races[1]["points"], 400)
        self.assertTrue(races[1]["points_estimated"])
        self.assertNotIn("points_estimated", races[0])

    def test_falls_back_to_the_median_of_its_kind(self):
        races = [race("2004-01-01", "AB", "X", 10), race("2004-01-02", "AB", "Y", 30),
                 race("2004-01-03", "AB", "Z", 50), race("2004-01-04", "AB", "New", None)]
        ex.fill_missing_points(races)
        self.assertEqual(races[3]["points"], 30)


class Tracks(unittest.TestCase):
    def test_team_time_trials_stay_out_of_the_tt_ranking(self):
        itt = race("2020-01-01", "AB", type="TT", is_ttt=False)
        ttt = race("2020-01-01", "AB", type="TT", is_ttt=True)
        self.assertTrue(ex.BT_TRACKS["TT"](itt))
        self.assertFalse(ex.BT_TRACKS["TT"](ttt))


class Rankings(unittest.TestCase):
    def test_retired_riders_leave_the_ranking_but_keep_their_peak(self):
        early = [race(f"2000-0{m}-01", ["Star", "B", "C"]) for m in range(1, 7)]
        late  = [race(f"2005-0{m}-01", ["B", "C"]) for m in range(1, 4)]
        tops, hof = ex.rank_history(engine(early + late), min_races=2)
        self.assertEqual(tops[5]["top"][0][0], "Star")
        self.assertNotIn("Star", [r[0] for r in tops[-1]["top"]])
        self.assertNotIn("Star", [r[0] for r in tops[-1]["safe"]])
        self.assertIn("Star", [r["name"] for r in hof["normal"]["goat"]])

    def test_a_reign_ends_when_the_next_one_starts(self):
        reigns = ex.merge_reigns([("2000-01-01", None), ("2000-01-02", "A"),
                                  ("2000-01-05", "A"), ("2000-01-12", "B")])
        self.assertEqual([(r["name"], r["days"]) for r in reigns], [("A", 10), ("B", 0)])

    def test_winning_raises_a_rating(self):
        eng = engine([race("2000-01-01", ["A", "B"])])
        self.assertGreater(eng.ratings["A"].mu, ex.MU_INIT)
        self.assertLess(eng.ratings["B"].mu, ex.MU_INIT)


if __name__ == "__main__":
    unittest.main()

"""Checks on the Wikipedia importer, without network access."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from import_wikipedia import Names, build, clean, ranked_table, stale  # noqa: E402

RIDERS = ["Ann One", "Bob Two", "Cy Three", "Di Four", "Ed Five"]


def block(title, riders):
    rows = "".join("{{cyclingresult|%d|[[%s]]|BEL|{{UCI team code|X|2026}}|+ 0\"}}\n" % (i, r)
                   for i, r in enumerate(riders, 1))
    return "{{cyclingresult start|title=%s}}\n%s{{cyclingresult end}}\n" % (title, rows)


def route(*stages):
    return "{|\n" + "".join(
        "|-\n! scope=\"row\" | [[#Stage %s|%s]]\n| 1%s August\n| {{convert|10|km}}\n| %s\n" % (n, n, d, kind)
        for d, (n, kind) in enumerate(stages)) + "|}\n"


class StageRace(unittest.TestCase):
    ENTRY = {"page": "P", "name": "Tour X", "stage_points": 30, "points": 150}

    def run_build(self, text):
        races, notes = build(self.ENTRY, 2026, {"P": ("url", text)})
        return {r["id"]: r for r in races}, notes

    def test_final_standing_is_not_the_one_after_the_prologue(self):
        races, _ = self.run_build(
            route(("P", "[[Individual time trial]]"), ("1", "Flat stage"))
            + block("Prologue Result", RIDERS)
            + block("General classification after the Prologue", RIDERS)
            + block("Stage 1 Result", RIDERS[::-1])
            + block("General classification after Stage 1", RIDERS[::-1])
            + block("Final mountains classification", RIDERS))
        self.assertEqual(races["tour_x_2026_gc"]["results"][0], [1, "Ed Five"])
        self.assertEqual(races["tour_x_2026_s0"]["type"], "TT")
        self.assertEqual(races["tour_x_2026_s1"]["date"], "2026-08-11")
        self.assertTrue(all(r["partial"] and r["source"] for r in races.values()))

    def test_section_heading_wins_over_a_mistyped_title(self):
        races, _ = self.run_build(
            route(("1", "Flat stage"), ("2", "Flat stage"))
            + "=== Stage 1 ===\n" + block("Stage 1 Result", RIDERS)
            + "=== Stage 2 ===\n" + block("Stage 1 Result", RIDERS[::-1]))
        self.assertEqual(races["tour_x_2026_s2"]["results"][0], [1, "Ed Five"])

    def test_an_unfinished_race_gets_no_overall_result(self):
        races, notes = self.run_build(
            route(("1", "Flat stage"), ("2", "Hilly stage"))
            + block("Stage 1 Result", RIDERS)
            + block("General classification after Stage 1", RIDERS))
        self.assertEqual(list(races), ["tour_x_2026_s1"])
        self.assertIn("no final general classification", notes)


class Parsing(unittest.TestCase):
    def test_championship_table_with_race_numbers(self):
        rows = "".join("|-\n| %s || %d || [[%s]] || BEL\n" % (p, 40 + i, r) for i, (p, r) in enumerate(
            zip(["{{gold1}}", "{{silver2}}", "{{bronze3}}", "4", "5"], RIDERS)))
        self.assertEqual(ranked_table("\n{| class=\"wikitable\"\n! Rank\n" + rows + "|}\n"),
                         [[i, r] for i, r in enumerate(RIDERS, 1)])

    def test_lists_with_a_gap_are_refused(self):
        self.assertEqual(clean([[1, "A"], [2, "B"], [4, "D"], [5, "E"], [6, "F"], [7, "G"]]), [])

    def test_names_match_whatever_the_order_and_accents(self):
        names = Names([{"results": [[1, "Pogačar Tadej"], [2, "O'Connor Ben"], [3, "Skjelmose Mattias"]]}],
                      {"Matt S": "Skjelmose Mattias"})
        self.assertEqual(names.find("Tadej Pogacar"), "Pogačar Tadej")
        self.assertEqual(names.find("Ben O’Connor"), "O'Connor Ben")
        self.assertEqual(names.find("Matt S"), "Skjelmose Mattias")
        self.assertIsNone(names.find("Ben Unknown"))

    def test_page_copied_from_last_year_is_noticed(self):
        rows = [[i, r] for i, r in enumerate(RIDERS + ["Flo Six"], 1)]
        self.assertEqual(stale({"date": "2026-09-01", "results": rows},
                               [{"id": "old", "date": "2025-09-01", "results": rows}]), "old")


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""
Merge one season scraped by PCS_scraper into data/<year>.json.

    python scripts/merge_results.py ../PCS_scraper/2026.json data/2026.json
    python scripts/merge_results.py ... --dry-run      # only show what would change

Nothing is ever added twice. A scraped race counts as one we already have when
either
  * its id is the same, or
  * it is the same day, the same category and the same first five riders
    (PCS sometimes renames a race mid-season, which changes its id).

A race we have gets the scraped results if ours are missing or different.
Races only in data/ are kept. The file is not touched if a check fails.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path


def dumps(year, races):
    """Same layout as the scraper writes, so diffs stay readable."""
    enc = lambda v: json.dumps(v, ensure_ascii=False)
    out = ["{", f'  "year": {enc(year)},', '  "races": [']
    for i, race in enumerate(races):
        out.append("    {")
        out += [f"      {enc(k)}: {enc(v)}," for k, v in race.items() if k != "results"]
        out.append('      "results": [')
        rows = race.get("results", [])
        out += [f"        {enc(r)}" + ("," if j < len(rows) - 1 else "")
                for j, r in enumerate(rows)]
        out += ["      ]", "    }" + ("," if i < len(races) - 1 else "")]
    return "\n".join(out + ["  ]", "}"])


def fingerprint(race):
    top = tuple(name for _, name in race.get("results", [])[:5])
    return (race.get("date"), race.get("category"), top) if len(top) == 5 else None


def problems(race, year):
    out = []
    if not race.get("date"):
        out.append("no date")
    elif not race["date"].startswith(str(year)):
        out.append(f"dated {race['date']}")
    elif race["date"] > date.today().isoformat():
        out.append("in the future")
    if race["results"][0][0] != 1:
        out.append("no winner")
    return out


def merge(current, scraped, year):
    """→ (merged races, {"added": [...], "updated": [...], "renamed": [...],
    "skipped": [...]})"""
    races  = list(current)
    by_id  = {r["id"]: i for i, r in enumerate(races)}
    by_fp  = {fingerprint(r): i for i, r in enumerate(races) if fingerprint(r)}
    report = {"added": [], "updated": [], "renamed": [], "skipped": []}

    for new in scraped:
        if not new.get("results"):
            continue
        bad = problems(new, year)
        if bad:
            report["skipped"].append(f"{new['id']} ({', '.join(bad)})")
            continue
        if new["id"] in by_id:
            i = by_id[new["id"]]
            if new.get("partial") and races[i].get("results") and not races[i].get("partial"):
                continue
            if races[i].get("results") != new["results"]:
                races[i] = new
                report["updated"].append(new["id"])
        elif fingerprint(new) in by_fp:
            i = by_fp[fingerprint(new)]
            if races[i].get("partial") and not new.get("partial"):
                races[i] = new
                report["updated"].append(new["id"])
                by_id[new["id"]] = i
                continue
            report["renamed"].append(f"{new['id']} = {races[i]['id']}")
            continue
        else:
            i = len(races)
            races.append(new)
            report["added"].append(new["id"])
        by_id[new["id"]] = i
        if fingerprint(new):
            by_fp[fingerprint(new)] = i
    return races, report


def duplicates(races):
    seen, out = set(), []
    for r in races:
        for key in (("id", r["id"]), ("results", fingerprint(r))):
            if key[1] is None:
                continue
            if key in seen:
                out.append(r["id"])
            seen.add(key)
    return out


def main():
    p = argparse.ArgumentParser(description="Merge scraped results without duplicates.")
    p.add_argument("scraped", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    scraped = json.loads(args.scraped.read_text(encoding="utf-8"))
    target  = (json.loads(args.target.read_text(encoding="utf-8"))
               if args.target.exists() else {"year": scraped["year"], "races": []})
    if scraped["year"] != target["year"]:
        sys.exit(f"Year mismatch: {scraped['year']} vs {target['year']}")

    races, report = merge(target["races"], scraped["races"], target["year"])
    dup = duplicates(races)
    if dup:
        sys.exit(f"Nothing written: duplicate races found: {', '.join(dup)}")

    for label, items in report.items():
        print(f"{label:8s} {len(items)}")
        for item in items:
            print(f"    {item}")
    print(f"races    {len(target['races'])} → {len(races)}, "
          f"latest {max(r['date'] for r in races if r['date'])}")

    if args.dry_run:
        print("Dry run: nothing written.")
    elif report["added"] or report["updated"]:
        tmp = args.target.with_suffix(".json.tmp")
        tmp.write_text(dumps(target["year"], races), encoding="utf-8")
        tmp.replace(args.target)
        print(f"Wrote {args.target}")
    else:
        print("Already up to date.")


if __name__ == "__main__":
    main()

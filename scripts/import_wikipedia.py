"""Fill gaps in a season with top-10 results from Wikipedia.

Wikipedia offers an official API and an open licence (CC BY-SA 4.0), so its
results may be read by a program and reused with credit. It usually lists only
the first 10 finishers, so every race added here is marked "partial": true and
links the exact page version it came from. When full results are merged later
(scripts/merge_results.py), they replace the partial ones.

    uv run python scripts/import_wikipedia.py scripts/wikipedia_2026.json --out /tmp/wiki.json
    uv run python scripts/merge_results.py /tmp/wiki.json data/2026.json

The season file lists the races to read: Wikipedia page, name used in data/,
race weight and type. Nothing is written while a rider name is unresolved: add
it to "aliases" in the season file.
"""
import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from merge_results import dumps

ROOT = Path(__file__).resolve().parent.parent
API  = "https://en.wikipedia.org/w/api.php"
AGENT = "cycling-rankings/1.0 (non-commercial ratings project)"

STAGE_TYPES = {"flat": "sprint", "hilly": "punch", "medium-mountain": "mountain",
               "mountain": "mountain", "high-mountain": "mountain",
               "individual time trial": "TT", "team time trial": "TTT"}


# ── reading pages ───────────────────────────────────────────────────────────
def fetch(titles):
    """{title: (page url at this exact version, wikitext)}"""
    out = {}
    for i in range(0, len(titles), 20):
        chunk = titles[i:i + 20]
        body = urllib.parse.urlencode({
            "action": "query", "format": "json", "formatversion": 2, "maxlag": 5,
            "redirects": 1, "prop": "revisions", "rvslots": "main",
            "rvprop": "ids|content", "titles": "|".join(chunk)}).encode()
        req = urllib.request.Request(API, data=body, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(req, timeout=60) as res:
            q = json.load(res)["query"]
        moved = {m["from"]: m["to"] for k in ("normalized", "redirects") for m in q.get(k, [])}
        pages = {p["title"]: p for p in q["pages"] if "revisions" in p}
        for title in chunk:
            real = title
            while real in moved:
                real = moved[real]
            if real in pages:
                rev = pages[real]["revisions"][0]
                out[title] = (f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}",
                              rev["slots"]["main"]["content"])
        time.sleep(1)
    return out


def _rider(text):
    m = re.search(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", text)
    if m:
        # A link such as [[:fr:Name|Name]] or [[Name (cyclist)|Name]]
        return (m.group(2) or m.group(1)).split("(")[0].strip()
    m = re.search(r"\{\{(?:ill|interlanguage link)\|([^|}]+)", text, re.I)
    if m:
        return m.group(1).split("(")[0].strip()
    plain = re.sub(r"\{\{.*?\}\}|<[^>]*>|'''?", "", text).strip()
    return plain if len(plain.split()) >= 2 and re.fullmatch(r"[^\d|=]+", plain) else None


def _split(row):
    """Split a template's arguments on | outside [[ ]] and {{ }}."""
    parts, depth, cur = [], 0, ""
    i = 0
    while i < len(row):
        two = row[i:i + 2]
        if two in ("[[", "{{"):
            depth += 1; cur += two; i += 2
        elif two in ("]]", "}}"):
            depth -= 1; cur += two; i += 2
        elif row[i] == "|" and depth == 0:
            parts.append(cur); cur = ""; i += 1
        else:
            cur += row[i]; i += 1
    return parts + [cur]


def result_blocks(text):
    """[(title, [[place, rider], ...])] for each {{cyclingresult}} list."""
    text = re.sub(r"<!--.*?-->|<ref[^>/]*/>|<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    # One list row per line, even where an editor put two on the same line.
    text = re.sub(r"(?<!\n)(\{\{\s*cycling ?result\s*\|)", r"\n\1", text, flags=re.I)
    blocks, section = [], None
    for line in text.split("\n"):
        line = line.strip()
        m = re.match(r"=+\s*(?:Stage (\d+)\b)?", line)
        if m:
            section = m.group(1)
            continue
        m = re.search(r"\{\{\s*cycling ?result start(.*)", line, re.I)
        if m:
            t = re.search(r"title\s*=\s*(.*?)(?:\}\}|$)", m.group(1))
            title = t.group(1).strip() if t else ""
            if section:        # trust the section heading over a mistyped list title
                title = re.sub(r"^Stage \d+(?= Result)", f"Stage {section}", title, flags=re.I)
            blocks.append((title, []))
            continue
        m = re.match(r"\{\{\s*cycling ?result\s*\|(.*)\}\}\s*$", line, re.I)
        if m and blocks:
            args = _split(m.group(1))
            place = re.sub(r"\D", "", args[0])
            if place and len(args) > 1:
                blocks[-1][1].append([int(place), _rider(args[1])])
    return blocks


def ranked_table(text):
    """Championship pages: a table whose rows start with a place or medal."""
    text = re.sub(r"<!--.*?-->|<ref[^>/]*/>|<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    medal = {"gold1": 1, "gold01": 1, "silver2": 2, "silver02": 2, "bronze3": 3, "bronze03": 3}
    best = []
    for table in re.split(r"\n\{\|", text)[1:]:
        rows = []
        for row in re.split(r"\n\|-", table.split("\n|}")[0])[1:]:
            cells = [c.strip() for c in re.split(r"\|\||\n[|!]", "\n" + row.strip()) if c.strip()]
            if len(cells) < 2:
                continue
            m = re.search(r"\{\{\s*(\w+)\s*\}\}", cells[0])
            place = medal.get(m.group(1).lower()) if m else None
            if place is None and re.fullmatch(r"\d+", cells[0]):
                place = int(cells[0])
            # Some tables have a race number between place and rider.
            rider = next((_rider(c) for c in cells[1:3] if "[[" in c), None) or _rider(cells[1])
            if place and rider:
                rows.append([place, rider])
        if len(rows) > len(best):
            best = rows
    return best


def stage_table(text, year):
    """{stage number: (iso date, km, type)} from the route table."""
    out = {}
    text = re.sub(r"<!--.*?-->|<ref[^>/]*/>|<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    for row in re.split(r"\n\|-", text):
        num  = re.match(r"[^\n]*\n!\s*(?:[^|\n]*\|)?\s*(?:\[\[[^\]|]*\|(\d+|P)\]\]|(\d+|P)\s*(?:\n|$))", row)
        day  = re.search(r"\|\s*(\d{1,2}) (January|February|March|April|May|June|July|August|September|October)\b", row)
        kind = re.search(r"(flat|hilly|medium[- ]mountain|high[- ]mountain|mountain) stage"
                         r"|(individual|team) time trial", row, re.I)
        if not (num and day and kind):
            continue
        n   = num.group(1) or num.group(2)
        km  = re.search(r"\{\{convert\|([\d.]+)", row, re.I)
        out[0 if n == "P" else int(n)] = (
            datetime.strptime(f"{day.group(1)} {day.group(2)} {year}", "%d %B %Y").date().isoformat(),
            float(km.group(1)) if km else None,
            STAGE_TYPES[(kind.group(1) or kind.group(0)).lower().replace(" mountain", "-mountain")
                        if kind.group(1) else kind.group(0).lower()],
        )
    return out


def clean(rows):
    """Finishers in order 1, 2, 3 ...; stops where the count breaks (a tie, or
    riders who did not finish). [] if it breaks before 10th place."""
    out = []
    for place, rider in rows:
        if place != len(out) + 1 or not rider:
            break
        out.append([place, rider])
    return out if len(out) >= 10 or (len(out) >= 5 and len(out) == len(rows)) else []


# ── rider names ─────────────────────────────────────────────────────────────
def fold(s):
    s = s.translate(str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D",
                                   "ß": "ss", "æ": "ae", "Æ": "AE", "’": "'", "ð": "d", "þ": "th"}))
    s = unicodedata.normalize("NFD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def tokens(name):
    return frozenset(t for t in re.split(r"[\s\-'.]+", fold(name)) if t)


class Names:
    """Match "First Last" to the "Last First" names already in data/."""

    def __init__(self, races, aliases=None):
        self.known = defaultdict(int)
        for r in races:
            for _, name in r["results"]:
                self.known[name] += 1
        self.by_tokens = defaultdict(list)
        self.by_token  = defaultdict(set)
        for name in self.known:
            self.by_tokens[tokens(name)].append(name)
            for t in tokens(name):
                self.by_token[t].add(name)
        self.aliases = aliases or {}

    def find(self, wiki_name):
        if wiki_name in self.aliases:
            return self.aliases[wiki_name]
        want = tokens(wiki_name)
        same = self.by_tokens.get(want)
        if same:
            return max(same, key=self.known.get)
        # One name has an extra part ("Jhonatan Narváez" / "Narváez Jhonatan Manuel").
        near = {n for t in want for n in self.by_token.get(t, ())
                if len(want & tokens(n)) >= 2 and (want <= tokens(n) or tokens(n) <= want)}
        return near.pop() if len(near) == 1 else None

    def hints(self, wiki_name):
        want = tokens(wiki_name)
        near = {n for t in want if len(t) > 2 for n in self.by_token.get(t, ())}
        return sorted(near, key=lambda n: (-len(want & tokens(n)), -self.known[n]))[:4]


# ── building races ──────────────────────────────────────────────────────────
def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build(entry, year, pages):
    """→ (races with Wikipedia rider names, [notes])"""
    titles = [entry["page"], *entry.get("more", [])]
    missing = [t for t in titles if t not in pages]
    if missing:
        return [], [f"page not found: {t}" for t in missing]
    base, races, notes = slug(entry["name"]), [], []

    def add(suffix, label, date, category, points, kind, results, url, km=None):
        races.append({"id": f"{base}_{year}{suffix}", "name": entry["name"] + label,
                      "date": date, "category": category, "points": points, "type": kind,
                      **({"distance_km": km} if km else {}),
                      "partial": True, "source": url, "results": results})

    if "stage_points" not in entry:
        url, text = pages[entry["page"]]
        blocks = [clean(b) for _, b in result_blocks(text)]
        rows = next((b for b in blocks if b), []) or clean(ranked_table(text))
        if rows:
            add("", "", entry["date"], "classic", entry["points"], entry["type"], rows, url)
        else:
            notes.append("no usable result")
        return races, notes

    route = stage_table(pages[entry["page"]][1], year)
    if not route:
        return [], ["route table not understood"]
    gc = (-1, [], None)
    seen = set()
    for title in titles:
        url, text = pages[title]
        for label, rows in result_blocks(text):
            m = re.match(r"(?:(Prologue)|Stage (\d+))\b(?!.*classification)", label, re.I)
            if m:
                n = 0 if m.group(1) else int(m.group(2))
                if n in seen or n not in route:
                    continue
                date, km, kind = route[n]
                rows = clean(rows)
                if kind == "TTT" or not rows:
                    notes.append(f"stage {n}: {'team time trial' if kind == 'TTT' else 'no usable result'}, left out")
                    continue
                seen.add(n)
                add(f"_s{n}", " Prologue" if n == 0 else f" Stage {n}", date, "stage",
                    entry["stage_points"], kind, rows, url, km)
            elif re.search(r"general classification", label, re.I) and clean(rows):
                after = re.search(r"after (?:the )?(?:stage (\d+)|prologue)", label, re.I)
                rank  = int(after.group(1) or 0) if after else 999 if "final" in label.lower() else -1
                if rank > gc[0]:
                    gc = (rank, clean(rows), url)
    last = max(route)
    if gc[0] in (last, 999):
        add("_gc", " GC", route[last][0], "GC", entry["points"], "GC", gc[1], gc[2])
    else:
        notes.append("no final general classification")
    absent = sorted(set(route) - seen)
    if absent:
        notes.append(f"stages without a result: {absent}")
    return races, notes


def stale(race, known):
    """An existing race of another date with nearly the same top 10: the page
    was probably copied from an earlier edition and not updated yet."""
    top = {tuple(x) for x in race["results"][:10]}
    for r in known:
        if r["date"] != race["date"] and len(top & {tuple(x) for x in r["results"][:10]}) >= 6:
            return r["id"]
    return None


def load_races(years):
    out = []
    for y in years:
        f = ROOT / "data" / f"{y}.json"
        if f.exists():
            out += json.loads(f.read_text(encoding="utf-8"))["races"]
    return out


def main():
    p = argparse.ArgumentParser(description="Read top-10 results from Wikipedia.")
    p.add_argument("season", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    season  = json.loads(args.season.read_text(encoding="utf-8"))
    year    = season["year"]
    pages   = fetch([t for e in season["races"] for t in (e["page"], *e.get("more", []))])
    known   = load_races(range(year - 3, year + 1))
    names   = Names(known, season.get("aliases"))
    races, unknown = [], defaultdict(list)
    for entry in season["races"]:
        got, notes = build(entry, year, pages)
        print(f"{entry['name']}: {len(got)} result list(s)" + "".join(f"\n    {n}" for n in notes))
        for race in got:
            for row in race["results"]:
                name = names.find(row[1])
                if name is None:
                    unknown[row[1]].append(race["name"])
                row[1] = name or row[1]
        races += got
    if unknown:
        print(f"\n{len(unknown)} rider name(s) to resolve in \"aliases\":")
        for name, where in unknown.items():
            print(f"    {name} ({where[0]}, {len(where)}x) similar: {names.hints(name)}")
        sys.exit("Nothing written.")
    doubled = [r["id"] for r in races if len({n for _, n in r["results"]}) < len(r["results"])]
    if doubled:
        sys.exit(f"Nothing written: a rider is listed twice in {', '.join(doubled)}")
    old = [f"{r['id']} looks like {stale(r, known)}" for r in races if stale(r, known)]
    if old:
        sys.exit("Nothing written: outdated page?\n    " + "\n    ".join(old))
    races.sort(key=lambda r: (r["date"], r["category"] == "GC"))
    args.out.write_text(dumps(year, races), encoding="utf-8")
    print(f"\nWrote {len(races)} result lists to {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Work out who is who, and write model/rider_names.json.

    ../PCS_scraper/.venv/bin/python scripts/rider_names.py ../PCS_scraper/pcs_cache

data/ only holds names, so one rider can appear under two spellings and two
riders under one name. The pages saved by the scraper link every rider to a
personal page, and that link is the only thing used to tell riders apart:

  * two names are joined only if they lead to the same personal page
    (or are listed in SAME_PERSON below, with the reason);
  * one name is separated only if it leads to different personal pages.

Similar names are never joined because they look alike: brothers, fathers and
sons stay apart. data/ is not changed; the export applies the file when it
loads the races, so a new download cannot undo it. Nothing is downloaded here.

Of riders who share a name, the one with most results keeps it. The others get
the season of their first result in data/, e.g. "Peron Andrea (from 2010)".
"""

import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from html import unescape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from import_wikipedia import fold  # noqa: E402

OUT = ROOT / "model" / "rider_names.json"

# Two personal pages, one rider. The first is kept.
SAME_PERSON = [
    # Same birth year and country, one ends in 2009 and the other starts in 2011.
    ("miguel-angel-rubiano", "miguel-angel-rubiano-chavez"),
    # Same birth year, never in the same race, family name and given name swapped.
    ("enkhtaivan-bolor-erdene", "bolor-erdene-enkhtaivan"),
    # Not proven either way: left together, as they were.
    ("juan-jose-martinez-diaz", "juan-jose-martinez"),
    ("david-vazquez", "david-vazquez2"),
    ("jose-maria-lopez-cano", "jose-maria-lopez"),
    ("pedro-san-jose", "pedro-san-jose1"),
]
ALIAS = {b: a for a, b in SAME_PERSON}

# Shared names in a season with no saved page, such as one taken from Wikipedia.
# Check the rider's team or country, then add for example:
#     ("Torres Pablo", 2027): "pablo-torres-arias",
BY_HAND = {}

LINK  = re.compile(r'<a[^>]*href="/?rider/([^"/?#]+)"[^>]*>(.*?)</a>', re.S)
UPPER = re.compile(r'<span class="uppercase">(.*?)</span>', re.S)


def _text(html):
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html))).strip()


def squeeze(name):
    return re.sub(r"\s+", " ", name).strip()


def page_year(path):
    m = re.search(r"_((?:1[89]|20)\d\d)_", Path(path).name)
    return int(m.group(1)) if m else None


def read_links(paths):
    """→ [(path, {(personal page, name as the scraper would write it)})]"""
    from pcs_html_parsers import _title
    out = []
    for path in paths:
        found = set()
        for slug, inner in LINK.findall(Path(path).read_text("utf-8", "ignore")):
            name = _text(inner)
            if not name:
                continue
            found.add((slug, name))
            m = UPPER.search(inner)
            if m:       # team time trials write the family name differently
                family = _text(m.group(1))
                given  = name.replace(family, "").strip()
                found.add((slug, " ".join([*map(_title, family.split()), given]).strip()))
        out.append((path, found))
    return out


def read_rows(path):
    """The scraper's own reading of a page → [[rank, name, personal page]]"""
    import pcs_html_parsers as P
    if not hasattr(P, "_plain_name"):
        P._plain_name = P._rider_name

        def with_slug(read):
            def wrapped(cell):
                a = cell.find("a", href=re.compile(r"^/?rider/"))
                name = read(cell)
                return f"{name}\0{a['href'].split('rider/')[1].split('/')[0]}" if name and a else name
            return wrapped
        P._rider_name_ttt = with_slug(P._rider_name_ttt)
        P._rider_name = with_slug(P._rider_name)
    url = re.sub(r"__\w+\.html$", "", Path(path).name).replace("_", "/")
    race = P.parse_race_html(Path(path).read_text("utf-8", "ignore"), "https://" + url)
    return path, [[k, *(n.split("\0")[:2] + [None])[:2]] for k, n in race.get("results", [])]


def main():
    cache = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(cache.parent))
    races = [r for f in sorted((ROOT / "data").glob("*.json"))
             for r in json.loads(f.read_text("utf-8"))["races"] if r.get("date") and r.get("results")]
    count, years = Counter(), defaultdict(set)
    for r in races:
        for _, n in r["results"]:
            count[n] += 1
            years[n].add(int(r["date"][:4]))

    files = sorted(str(p) for p in cache.glob("www.procyclingstats.com_race_*.html"))
    with ProcessPoolExecutor(6) as pool:
        pages = [x for part in pool.map(read_links, [files[i:i + 100] for i in range(0, len(files), 100)])
                 for x in part]

    who     = defaultdict(lambda: defaultdict(set))     # name → year → personal pages
    on_page = defaultdict(set)                          # personal page → saved pages
    names   = defaultdict(set)                          # personal page → names
    for path, found in pages:
        for slug, name in found:
            if name in count:
                who[name][page_year(path)].add(slug)
                on_page[slug].add(path)
                names[slug].add(name)

    # A personal page seen only next to its namesake is not a rider: PCS filed
    # someone's result under the wrong name. Nobody gets that result.
    unknown = {s for s in on_page for n in names[s] for t in set().union(*who[n].values())
               if t != s and on_page[s] <= on_page[t] and len(on_page[s]) < len(on_page[t])
               and re.fullmatch(r".*?-?\d+", s)}

    # Names that lead to two riders in one season: settle them result by result.
    unclear = {(n, y) for n in who for y in years[n] if len({ALIAS.get(s, s) for s in who[n][y]}) > 1}
    todo = [p for p, found in pages if any((n, page_year(p)) in unclear for _, n in found)]
    # A list, because a last stage can hold the same ranking as the final standings.
    index = defaultdict(list)
    for r in races:
        index[r["date"][:4], json.dumps(r["results"], ensure_ascii=False)].append(r)
    by_result = defaultdict(dict)
    with ProcessPoolExecutor(6) as pool:
        for path, rows in pool.map(read_rows, todo, chunksize=4):
            key = (str(page_year(path)), json.dumps([x[:2] for x in rows], ensure_ascii=False))
            for r in index.get(key, []):
                for k, n, slug in rows:
                    if (n, page_year(path)) in unclear and slug:
                        by_result[f"{r['date']} {r['id']}"][k, n] = slug

    # Who is each result?
    owner, open_cases = defaultdict(lambda: defaultdict(set)), []   # name → year → riders
    total, first = Counter(), {}
    spelling = defaultdict(Counter)
    for r in races:
        y = int(r["date"][:4])
        for k, n in r["results"]:
            if (n, y) in unclear:
                slug = by_result.get(f"{r['date']} {r['id']}", {}).get((k, n)) or BY_HAND.get((n, y))
                if slug is None:
                    open_cases.append((r["date"], r["id"], k, n, sorted(who[n][y])))
                    continue
            else:
                here = {BY_HAND[n, y]} if (n, y) in BY_HAND else who[n].get(y) or set().union(*who[n].values()) or who[squeeze(n)].get(y) or {"?" + n}
                here = {ALIAS.get(s, s) for s in here}
                if len(here) > 1:
                    open_cases.append((r["date"], r["id"], k, n, sorted(here)))
                    continue
                slug = min(here)
            if slug in unknown:
                continue
            slug = ALIAS.get(slug, slug)
            owner[n][y].add(slug)
            total[slug] += 1
            first[slug] = min(first.get(slug, 9999), y)
            spelling[slug][squeeze(n)] += 1
    if open_cases:
        print(f"{len(open_cases)} results could not be settled:")
        for c in open_cases:
            print("  ", *c)
        sys.exit("Nothing written. Settle these in BY_HAND, at the top of this script.")

    # One name per rider, and one rider per name.
    label, groups = {}, defaultdict(list)
    for slug, c in spelling.items():
        label[slug] = max(sorted(c), key=c.get)
        groups[fold(label[slug])].append(slug)
    for slugs in groups.values():
        slugs.sort(key=lambda s: (-total[s], s))
        for s in slugs[1:]:
            label[s] += f" (from {first[s]})"
    twice = [n for n, k in Counter(label.values()).items() if k > 1]
    if twice:
        sys.exit(f"Nothing written: two riders would share a name: {twice}")

    renamed, by_year = {}, {}
    for n in sorted(count):
        found = defaultdict(list)
        for y in sorted(owner[n]):
            if (n, y) not in unclear:
                for s in owner[n][y]:
                    found[label[s]].append(y)
        everyone = {label[s] for riders in owner[n].values() for s in riders}
        mixed = any((n, y) in unclear for y in years[n])
        if everyone == {n} and not mixed:
            continue
        if len(everyone) == 1 and not mixed:
            renamed[n] = everyone.pop()
        else:
            by_year[n] = dict(sorted(found.items()))
    rows = {race: {str(k): None if s in unknown else label[ALIAS.get(s, s)]
                   for (k, n), s in sorted(v.items())}
            for race, v in sorted(by_result.items())}
    # A team shares one rank in a team time trial, so the rank must be enough.
    assert all(len(v) == len(rows[race]) for race, v in by_result.items())

    enc = lambda v: json.dumps(v, ensure_ascii=False)
    part = lambda d: "{\n" + ",\n".join(f"    {enc(k)}: {enc(v)}" for k, v in d.items()) + "\n  }"
    OUT.write_text("{\n" + ",\n".join(f'  "{k}": {part(v)}' for k, v in
                   (("renamed", renamed), ("by_year", by_year), ("by_result", rows))) + "\n}\n", "utf-8")

    shared = [[label[s] for s in g] for g in groups.values() if len(g) > 1]
    print("results of unknown riders:", ", ".join(sorted(unknown)))
    print(f"{len(renamed)} names replaced, {len(shared)} names shared by {sum(map(len, shared))} riders, "
          f"{sum(v is None for r in rows.values() for v in r.values())} results of unknown riders left out")
    print(f"riders {len(count)} → {len(total)}")


if __name__ == "__main__":
    main()

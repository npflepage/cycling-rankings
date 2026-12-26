# BT Cycling

Ratings for professional road cyclists, built from race results since 1946 and
published as a static website: overall and in eight disciplines, for any date.

The model is explained in plain words on the site itself, in
[docs/model.html](docs/model.html).

## Everyday use

You need [uv](https://docs.astral.sh/uv/) and, for publishing, the AWS CLI.

| Task | Command |
|---|---|
| Add new results for a season | `./scripts/update.sh 2026` |
| Rebuild the ratings (about 2 minutes) | `uv run python model/export_for_web.py` |
| Look at the site locally | `uv run python -m http.server 8000 --directory docs` |
| Run the checks | `uv run python -m unittest discover -s tests` |
| Rebuild and upload the data | `./scripts/deploy.sh` |

`update.sh` expects the scraper in `../PCS_scraper`; set `PCS_SCRAPER_DIR` if it
is elsewhere. It downloads only what is new, then merges into `data/<year>.json`.
A race already present, even under a new id, is never added twice, and corrected
results replace the old ones.

PCS refuses automated downloads at times (error 403). Do not retry in a loop.
Wikipedia can fill the gap: it has an open licence and an official API.

```bash
uv run python scripts/import_wikipedia.py scripts/wikipedia_2026.json --out /tmp/wiki.json
uv run python scripts/merge_results.py /tmp/wiki.json data/2026.json
../PCS_scraper/.venv/bin/python scripts/rider_names.py ../PCS_scraper/pcs_cache
```

It mostly lists the top 10 only, so those races are marked `"partial": true` and
link their source page. Full results merged later replace them. All races after
26 July 2026 were added this way. Wikipedia text is CC BY-SA 4.0: keep the
credit in the site footer.

`model/rider_names.json` says who is who: which spellings are the same rider, and
which names are shared by several. `scripts/rider_names.py` builds it from the
personal page each rider links to on the pages saved by the scraper. It never
joins names just because they look alike. If it cannot tell which rider a new
result belongs to, it stops and lists it: settle it in `BY_HAND`. `data/` keeps the names as downloaded,
and the export applies the file.

`deploy.sh` uploads the data to Cloudflare R2. It needs `.env.r2`: copy
`.env.r2.template` and fill it in. The pages in `docs/` go live when they are
pushed to `main`. When both changed, deploy the data first.

## Layout

```
data/<year>.json            race results, one file per season
model/export_for_web.py     rates every race and writes the site's data
model/rider_names.json      who is who, built by scripts/rider_names.py
scripts/                    update.sh, merge_results.py, import_wikipedia.py, rider_names.py, deploy.sh
tests/                      checks on the model, the merge and the data files
docs/                       the website, no build step
  index.html                landing page
  rankings.html             top 10 at any date
  riders.html               rider profiles and career charts
  compare.html              head-to-head chances
  all-time.html             highest peaks and reigns at number one
  model.html                how the model works
  assets/                   shared styles and scripts
  outputs/v2/               generated data, not in git
```

## Generated data

Pages load only the files they need. On localhost they read `docs/outputs/v2/`,
elsewhere the R2 bucket (`DATA` in `docs/assets/common.js`).

| File | Content |
|---|---|
| `home.json` | current top 10s, model settings, data version |
| `riders.json` | rider index; the row number is the rider id |
| `races.json` | race index; the row number is the race id |
| `riders/<n>.json` | full histories, 32 riders per file |
| `top/<track>.json` | weekly top 10 |
| `hof/<track>.json` | all-time peaks and reigns at number one |

Every request except `home.json` carries `?v=<generated_at>`, so browsers can
keep files for good and still switch to new data at once.

## Rules worth knowing

- **Ranked riders** raced in the discipline in the previous 365 days
  (`ACTIVE_DAYS_FOR_NO1`) and have at least 2 races in it. All-time peaks are
  not limited this way.
- **Race weight** is the winner's PCS points divided by 80 (`K_ANCHOR`).
- **Missing points:** PCS shows none when a winner was later disqualified. The
  export then uses the nearest edition of the same race, or the median for that
  kind of race.
- **Team time trials** count in the overall rating but not in the time trial one.
- **Races without results** are ignored.

| Setting | Value |
|---|---:|
| `MU_INIT`, `SIGMA_INIT` | 25, 25/3 |
| `BETA` | 25/6 |
| `TAU_BASE` | 25/1875 |
| `TAU_PER_DAY` | 0.02 |
| `WINDOW_SIZE` | 16 |
| Display scale | 1500 + 60 × (μ − 25) |

Chance that A finishes ahead of B: `Φ((μA − μB) / sqrt(2β² + σA² + σB²))`.

The cross-discipline composite score is still in the code
(`compute_composite_history_both`) but is not used.

## Known limits

- Results before 1990 usually list only the first 10 to 25 riders. Bad days are
  missing, which flatters older ratings.
- Riders are matched by name, so two riders with the same name share one career.
- Half-stages (3a, 3b), common before 1990, are not in the data.

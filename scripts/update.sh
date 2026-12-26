#!/usr/bin/env bash
# Bring one season up to date: download new results, merge them into data/
# without duplicates, match rider names, then run the checks. Publishing is a separate step
# (scripts/deploy.sh).
#
#   ./scripts/update.sh          # current year
#   ./scripts/update.sh 2026
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRAPER_DIR="${PCS_SCRAPER_DIR:-$ROOT_DIR/../PCS_scraper}"
YEAR="${1:-$(date +%Y)}"

echo "==> Downloading new $YEAR results ..."
(cd "$SCRAPER_DIR" && .venv/bin/python pcs_scraper.py --year "$YEAR" --out "$YEAR.json" --refresh)

cd "$ROOT_DIR"
echo "==> Merging into data/$YEAR.json ..."
uv run python scripts/merge_results.py "$SCRAPER_DIR/$YEAR.json" "data/$YEAR.json"

echo "==> Matching rider names (about 80 seconds) ..."
"$SCRAPER_DIR/.venv/bin/python" scripts/rider_names.py "$SCRAPER_DIR/pcs_cache"

echo "==> Checking ..."
uv run python -m unittest discover -s tests -q
echo "==> Done. Run ./scripts/deploy.sh to rebuild and publish."

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="$ROOT_DIR/.env.r2"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Error: $ENV_FILE not found."
  echo "Copy .env.r2.template to .env.r2 and fill in your credentials."
  exit 1
fi

# Load R2 credentials (skip comments/blank lines, handle CRLF and = in values)
while IFS= read -r line || [[ -n "$line" ]]; do
  line="${line//$'\r'/}"                   # strip Windows carriage returns
  [[ "$line" =~ ^[[:space:]]*# ]] && continue
  [[ -z "${line// }" ]] && continue
  key="${line%%=*}"
  value="${line#*=}"
  export "$key=$value"
done < "$ENV_FILE"

# Validate required vars
for var in R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY CF_ACCOUNT_ID R2_BUCKET_NAME; do
  if [[ -z "${!var:-}" ]]; then
    echo "Error: $var is not set in $ENV_FILE"
    exit 1
  fi
done

cd "$ROOT_DIR"

echo "==> Checking..."
uv run python -m unittest discover -s tests -q

echo "==> Running model export (about 2 minutes)..."
uv run python model/export_for_web.py

# R2 serves files as they are stored, so store them compressed. Everything goes
# under v2/: files written by older versions of the site are left alone.
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp -R docs/outputs/v2 "$STAGE/v2"
find "$STAGE/v2" -name '*.json' -exec gzip -9 -n {} +
find "$STAGE/v2" -name '*.json.gz' -exec sh -c 'for f; do mv "$f" "${f%.gz}"; done' _ {} +

r2() {
  AWS_ACCESS_KEY_ID="$R2_ACCESS_KEY_ID" \
  AWS_SECRET_ACCESS_KEY="$R2_SECRET_ACCESS_KEY" \
  AWS_DEFAULT_REGION=auto \
  AWS_ENDPOINT_URL="https://${CF_ACCOUNT_ID}.r2.cloudflarestorage.com" \
    aws s3 "$@" --content-type application/json --content-encoding gzip --no-progress
}

echo "==> Uploading to Cloudflare R2..."
# home.json names the data version, so it goes last: visitors only switch to
# the new version once every other file is in place.
r2 sync "$STAGE/v2/" "s3://${R2_BUCKET_NAME}/v2/" --exclude home.json \
  --cache-control "public, max-age=31536000, immutable"
r2 cp "$STAGE/v2/home.json" "s3://${R2_BUCKET_NAME}/v2/home.json" \
  --cache-control "public, max-age=300"

echo "==> Data is live. Commit and push docs/ if the pages changed too."

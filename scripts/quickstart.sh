#!/usr/bin/env bash
# Run the README quickstart on small catalogues with an installed xmatcher.
# Usage: quickstart.sh BIN_DIRECTORY   (the environment's bin/, not this checkout)
set -euo pipefail

bin="$(cd "$1" && pwd)"
export PATH="$bin:$PATH"
unset PYTHONPATH
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

python - <<'PY'
import polars as pl

n = 200
ra = [150.0 + 0.01 * i for i in range(n)]
dec = [2.0] * n
pl.DataFrame({"id": range(n), "ra": ra, "dec": dec}).write_parquet("optical.parquet")
# Every second source has a counterpart 0.36 arcsec north.
pl.DataFrame({"wid": range(100), "ra": ra[::2], "dec": [2.0001] * 100}).write_csv("infrared.csv")
PY

xmatcher match optical.parquet infrared.csv --match-radius-arcsec 1.5 -o matched.parquet
xmatcher match optical.parquet infrared.csv --match-radius-arcsec 1.5 -o matched.parquet --plan
xmatcher list
xmatcher convert matched.parquet matched.fits

python - <<'PY'
import polars as pl

from xmatcher import CrossMatch

cm = CrossMatch()
matches = cm.crossmatch("optical.parquet", "infrared.csv", radius_arcsec=1.5)
print(matches.select("id", "wid", "sep_arcsec"))
assert matches.height == 100, matches
assert matches.equals(pl.read_parquet("matched.parquet"))
PY
test -s matched.fits

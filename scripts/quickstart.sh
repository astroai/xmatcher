#!/usr/bin/env bash
# Run the README quickstart, as written, with an installed xmatcher.
# Usage: quickstart.sh BIN_DIRECTORY   (the environment's bin/, not this checkout)
set -euo pipefail

readme="$(cd "$(dirname "$0")/.." && pwd)/README.md"
bin="$(cd "$1" && pwd)"
export PATH="$bin:$PATH"
unset PYTHONPATH
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

# The code blocks between "## Quickstart" and the first remote catalogue.
python - "$readme" <<'PY'
import pathlib
import re
import sys

text = pathlib.Path(sys.argv[1]).read_text()
local = text.split("## Quickstart", 1)[1].split("### Against Gaia", 1)[0]
blocks = re.findall(r"```(python|bash)\n(.*?)```", local, re.S)
assert len(blocks) >= 4, blocks
with open("quickstart", "w") as script:
    script.write("set -euxo pipefail\n")
    for language, code in blocks:
        script.write(code if language == "bash" else f"python - <<'EOF'\n{code}EOF\n")
PY
bash quickstart

xmatcher match optical.parquet infrared.csv --radius-arcsec 1.5 -o matched.parquet --plan
xmatcher list
python - <<'PY'
import polars as pl

matched = pl.read_parquet("matched.parquet")
assert matched.height == 100, matched
assert matched["sep_arcsec"].is_between(0.35, 0.37).all(), matched
PY
test -s matched.fits

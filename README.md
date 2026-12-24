# xmatcher

[![PyPI version](https://img.shields.io/pypi/v/xmatcher.svg?color=blue)](https://pypi.org/project/xmatcher/)
[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/astroai/xmatcher/actions/workflows/ci.yml/badge.svg)](https://github.com/astroai/xmatcher/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/astroai/xmatcher/blob/main/LICENSE)

`xmatcher` cross-matches astronomical catalogues: local files, remote archives
and HATS trees, from two catalogues on a laptop to full-sky multi-survey unions
on a Ray cluster. Candidate search uses
[torchsky](https://github.com/astroai/torchsky)'s exact declination-zone index;
tables are Polars and Arrow throughout.

- **Inputs.** Parquet, CSV/TSV, FITS and HATS trees on disk; named catalogues
  served by TAP and VizieR (`gaia`, `ps1`, `allwise`, ...); HATS trees over
  HTTPS, S3 and Hugging Face, mirrored into a local cache.
- **Match methods.** A fixed radius, per-source errors, error ellipses,
  Sutherland & Saunders likelihood ratios with magnitude or colour terms, N-way
  Bayesian association, machine-learned scores, and Friends-of-Friends groups.
- **Selection.** The best counterpart of each source, every counterpart, a
  one-to-one assignment (`unique`), or only mutual best pairs (`mutual`, as
  STILTS `find=best`).
- **Epochs.** Positions can be propagated to a common epoch with proper
  motions before matching, or compared pair by pair at each observation's own
  date, with the annual parallax for a survey observed from the Earth (2MASS
  against Gaia).
- **Outputs.** Inner, outer, left, right and anti joins, written to Parquet,
  CSV, FITS or a HATS tree.
- **Scale.** In-memory matching on one machine, disk spilling when memory is
  short, and Ray engines for full-sky unions (`ray-union`) and Gaia-anchored
  master catalogues (`ray-anchor`).
- **Conversion.** `xmatcher convert` streams catalogues between FITS,
  Parquet, HATS and CSV in any direction.
- **HATS checks.** `xmatcher qa-hats` checks a HATS catalogue's structure,
  coordinates, identifiers, astrometry and photometry in bounded memory.

## Installation

```bash
pip install xmatcher            # core: local matching, conversion, TAP
pip install "xmatcher[all]"     # plus HATS, Ray, VizieR/CDS and ML backends
```

Python 3.12 or later. torchsky ships wheels for Linux x86_64 and macOS 14+ on
Apple silicon. See the
[installation guide](https://github.com/astroai/xmatcher/blob/main/docs/install.md)
for the optional extras, the Pixi developer environment and platform notes.

## Quickstart

Two small catalogues to try it on:

```python
import polars as pl

ra = [150.0 + 0.01 * i for i in range(200)]
pl.DataFrame({"id": range(200), "ra": ra, "dec": [2.0] * 200}).write_parquet("optical.parquet")
# Every second source again, 0.36 arcsec to the north.
pl.DataFrame({"wid": range(100), "ra": ra[::2], "dec": [2.0001] * 100}).write_csv("infrared.csv")
```

### Command line

Match them within 1.5″, keeping the best counterpart of each optical source,
then check the result:

```bash
xmatcher match optical.parquet infrared.csv --radius-arcsec 1.5 -o matched.parquet
xmatcher qa-match matched.parquet --radius-arcsec 1.5
```

The first match after an installation can take a minute, while Python compiles
PyTorch; later ones start in seconds.

Each output row holds the columns of both sources (a name both catalogues use
gets a `_2` suffix for the second) and their separation in `sep_arcsec`. The
coordinate columns are found by their usual names; `--ra-column-1 RAJ2000`
names one yourself. Add `--plan` to see what a match would read and write
without running it, and convert a result with:

```bash
xmatcher convert matched.parquet matched.fits
```

### Python

```python
from xmatcher import CrossMatch

cm = CrossMatch()
matches = cm.crossmatch("optical.parquet", "infrared.csv", radius_arcsec=1.5)
print(matches.select("id", "wid", "sep_arcsec"))
```

A catalogue can also be a Polars, pandas or Astropy table. The options have the
names of the command line's, with underscores: `--keep-rows all-from-1` is
`keep_rows="all-from-1"`. `help(CrossMatch.crossmatch)` lists them.

### Against Gaia and other surveys

A remote catalogue goes by its name (`xmatcher list` shows them all). xmatcher
downloads the rows around your sources, and nothing else:

```bash
xmatcher match targets.csv gaia_esa --radius-arcsec 1 --keep-rows all-from-1 -o targets_gaia.parquet
```

`gaia_esa` is Gaia DR3 from the ESA archive. `gaia` is the same catalogue from the
CDS in Strasbourg, which has been partly offline since November 2026 and may not
answer.

### Positional errors and proper motions

A file does not say which columns hold its errors and proper motions, or when
it was observed. Name them, for the first catalogue with options in `-1` and for
the second in `-2`. Here a survey of 2000.0, with errors in arcseconds, meets a
Gaia DR3 table on disk, whose positions are those of 2016.0 and whose errors are
in milliarcseconds:

```bash
xmatcher match survey.csv gaia_dr3.parquet --radius-arcsec 2 \
    --target-epoch 2000.0 --epoch-1 2000.0 \
    --epoch-2 2016.0 --pm-ra-column-2 pmra --pm-dec-column-2 pmdec \
    --match-method error-ellipse \
    --ra-err-column-1 e_ra --dec-err-column-1 e_dec --pos-err-units-1 arcsec \
    --ra-err-column-2 ra_error --dec-err-column-2 dec_error --pos-err-units-2 mas \
    -o survey_gaia.parquet
```

Each Gaia source is moved to 2000.0, and a pair is kept when its offset is
within 3 times its combined errors and 2 arcsec. A catalogue used by name, such
as `gaia`, needs no `-2` option: its entry declares them.

## What do you want to do?

| Task | Options |
|---|---|
| Keep every source of my list, matched or not | `--keep-rows all-from-1` |
| Find the sources with no counterpart | `--keep-rows unmatched-1` |
| See every candidate, not only the best | `--matches all` |
| Use each counterpart at most once | `--matches unique` |
| Match positions of 2000.0 with `gaia`, proper motions included | `--target-epoch 2000.0 --epoch-1 2000.0`; for a file, name its motions as above |
| Use each source's positional errors | `--match-method scaled-positional-errors --ra-err-column-1 e_ra --dec-err-column-1 e_dec ...` |
| Tell crowded candidates apart by magnitude | `--match-method likelihood-ratio --lr-magnitude-column mag --ra-err-column-1 e_ra ...` |
| Know how likely each match is a chance one | `--diagnostics` |
| Match by identifier | `--id-join --id-column-1 source_id --id-column-2 source_id` |
| Merge surveys and keep every source | `xmatcher match a b c --union` |
| Join full-sky catalogues on a cluster | `--engine ray-union`, `--engine ray-anchor` |

Matching by errors or by magnitude needs the positional errors of both
catalogues: their columns, or one value per catalogue
(`--default-pos-error-arcsec-1 0.2`). The
[user guide](https://github.com/astroai/xmatcher/blob/main/docs/usage.md)
explains each task.

## Engines

| Engine | Where it runs | Use it for |
|---|---|---|
| `auto` (default) | One machine | `fast` |
| `fast` | In memory, one machine | Most pairwise matches |
| `torchsky` | In memory, one machine | torchsky's `crossmatch_sky` directly (`angular-separation` and `scaled-positional-errors` only) |
| `astropy`, `stilts` | One machine | Astropy's or STILTS's own matching, as reference engines |
| `ray` | Ray cluster | Pairwise matches spread over a cluster's CPUs (both inputs must fit in the driver's memory) |
| `ray-union` | Ray cluster, HATS inputs | Full outer join of many surveys |
| `ray-anchor` | Ray cluster, HATS inputs | One row per anchor source (normally Gaia) with each survey's best counterpart |

The [user guide](https://github.com/astroai/xmatcher/blob/main/docs/usage.md)
explains how to choose between them.

## Documentation

| Guide | Contents |
|---|---|
| [Installation](https://github.com/astroai/xmatcher/blob/main/docs/install.md) | pip, extras, Pixi environment, platforms |
| [User guide](https://github.com/astroai/xmatcher/blob/main/docs/usage.md) | Formats, remote archives, mirroring, matcher cookbook, joins, execution paths |
| [CLI reference](https://github.com/astroai/xmatcher/blob/main/docs/cli.md) | Every subcommand and option |
| [Python API](https://github.com/astroai/xmatcher/blob/main/docs/api.md) | `CrossMatch`, request objects, I/O helpers, exceptions |
| [Algorithms](https://github.com/astroai/xmatcher/blob/main/docs/algorithms.md) | Geometry, error models, likelihood ratios, Bayesian and N-way association, Friends-of-Friends |
| [Catalogue naming](https://github.com/astroai/xmatcher/blob/main/docs/naming.md) | Catalogue names, aliases and explicit identifiers |
| [HATS sources](https://github.com/astroai/xmatcher/blob/main/docs/hats-sources.md) | Registry lookups, verified remote trees, mirroring |
| [Gaia-anchored masters](https://github.com/astroai/xmatcher/blob/main/docs/ray-anchor.md) | The `ray-anchor` engine and its output schema |
| [Running on a Ray cluster](https://github.com/astroai/xmatcher/blob/main/docs/ray-cluster.md) | Joining a Ray cluster, the token, worker software, preflight checks, task pacing |
| [Documentation index](https://github.com/astroai/xmatcher/blob/main/docs/README.md) | All guides, data contracts and release notes |

## Contributing

See
[CONTRIBUTING.md](https://github.com/astroai/xmatcher/blob/main/CONTRIBUTING.md)
for the development environment, tests and pull-request conventions. Changes
are listed in the
[changelog](https://github.com/astroai/xmatcher/blob/main/CHANGELOG.md).

## License

MIT. See [LICENSE](https://github.com/astroai/xmatcher/blob/main/LICENSE).

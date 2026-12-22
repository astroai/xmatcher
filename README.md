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
- **Matchers.** Fixed radius (`angular-separation`), per-source errors (`scaled-positional-errors`), error
  ellipses (`error-ellipse`), Sutherland & Saunders likelihood ratios with
  magnitude or colour terms (`likelihood-ratio`), N-way Bayesian association, machine-learned
  scores (`ml`, `xgb`), and Friends-of-Friends grouping.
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
Apple silicon. See the [installation guide](https://github.com/astroai/xmatcher/blob/main/docs/install.md) for the optional
extras, the Pixi developer environment and platform notes.

## Quickstart

### Command line

Match two local catalogues within 1.5″, keeping the best counterpart:

```bash
xmatcher match optical.parquet infrared.csv --radius-arcsec 1.5 -o matched.parquet
```

Each output row holds both sources' columns (clashing names from the second
catalogue get a `_2` suffix) and their separation in `sep_arcsec`.

Match a target list against Gaia DR3 and keep every target. xmatcher fetches
the Gaia rows around your targets over TAP, in a few cones when the targets
are spread over the sky.

```bash
xmatcher match targets.csv gaia --radius-arcsec 1.0 \
  --keep-rows all-from-1 -o targets_gaia.parquet
```

Add `--plan` to see what the match would read and write (the resolved
sources, the route, the columns and the output schema) without running it.

List the named catalogues, and convert a result to FITS:

```bash
xmatcher list
xmatcher convert matched.parquet matched.fits
```

### Python

```python
from xmatcher import CrossMatch

cm = CrossMatch()
matches = cm.crossmatch("optical.parquet", "infrared.csv", radius_arcsec=1.5)
print(matches.select("id", "wid", "sep_arcsec"))
```

`crossmatch` returns a Polars DataFrame. The same call takes `match_method=`,
`engine=`, `keep_rows=`, `target_epoch=` and the other options of the command
line; see the [API reference](https://github.com/astroai/xmatcher/blob/main/docs/api.md).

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

The [user guide](https://github.com/astroai/xmatcher/blob/main/docs/usage.md) explains how to choose between them.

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
| [Running on a Ray cluster](https://github.com/astroai/xmatcher/blob/main/docs/ray-cluster.md) | Joining a CANFAR or other Ray cluster, the token, worker software, preflight checks, task pacing |
| [Documentation index](https://github.com/astroai/xmatcher/blob/main/docs/README.md) | All guides, data contracts and release notes |

## Contributing

See [CONTRIBUTING.md](https://github.com/astroai/xmatcher/blob/main/CONTRIBUTING.md) for the development environment, tests
and pull-request conventions. Changes are listed in the
[changelog](https://github.com/astroai/xmatcher/blob/main/CHANGELOG.md).

## License

MIT. See [LICENSE](https://github.com/astroai/xmatcher/blob/main/LICENSE).

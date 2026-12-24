# Installation

`xmatcher` needs Python 3.12 or later. Its core dependencies are installed
automatically:

| Package | Used for |
|---|---|
| [torchsky](https://github.com/astroai/torchsky) (>=0.7.0, with PyTorch) | Candidate search (exact declination-zone index), association statistics, epoch propagation, HEALPix |
| [torchfits](https://github.com/astroai/torchfits) (>=1.3.3) | FITS table reading and streaming FITS output |
| Polars, PyArrow | In-memory and streamed tables, Parquet and HATS I/O |
| Astropy, PyVO | Coordinate frames and units, TAP queries |
| NumPy, SciPy, PyYAML | Numerics, spatial indexing and catalogue configuration |
| cdshealpix | The HEALPix rule of HATS: every HATS writer, repair and QA check |

An installed torchsky older than 0.7.0 is refused with an upgrade message.

## pip

```bash
pip install xmatcher
```

With every optional backend:

```bash
pip install "xmatcher[all]"
```

On Linux, PyPI's PyTorch is the CUDA build, with more than 2 GB of NVIDIA
packages. xmatcher matches on the CPU, so unless something else needs the GPU
build, install the CPU one first; `xmatcher` then keeps it:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install xmatcher
```

With [uv](https://docs.astral.sh/uv/), one command does the same:

```bash
uv pip install --torch-backend cpu xmatcher
```

From a source checkout:

```bash
git clone https://github.com/astroai/xmatcher.git
cd xmatcher
pip install -e ".[all]"
```

## Optional extras

Install only the backends you use:

| Extra | Packages | Enables |
|---|---|---|
| `cds` | `astroquery` | CDS VizieR queries and the CDS XMatch service |
| `hats` | `hats` | The `hats` reader check in `qa-hats` (`lsdb` is checked too when installed; without them those checks are skipped). Reading, writing and mirroring HATS trees and `xmatcher convert` need no extra |
| `ray` | `ray` | The Ray engines: pixel-batch matching, `ray-union`, `ray-anchor` |
| `hats-ray` | `hats`, `ray` | `hats` and `ray` together |
| `ml` | `scikit-learn>=1.4`, `xgboost>=2`, `joblib` | The `ml` (scikit-learn) and `xgb` (XGBoost) matchers |
| `all` | All of the above | Everything |

Local matching (`fast`), file conversion and remote TAP queries need no
extra.

A `vos:` (VOSpace) cache or output root needs the python `vos` client
(`pip install vos`); it is not an extra.

## Developer environment (Pixi)

The repository ships a locked [Pixi](https://pixi.sh) environment with Python
3.13, conda-forge CPU PyTorch, HATS, Ray, CDS support, scikit-learn and CPU
XGBoost (for `match_method="ml"` and `"xgb"`). With pip, the `ml` extra adds the
machine-learning matchers.

```bash
git clone https://github.com/astroai/xmatcher.git
cd xmatcher
pixi install        # resolves from the checked-in pixi.lock
pixi run ci-local   # ruff, format check, mypy, then the offline test suite
```

[CONTRIBUTING.md](../CONTRIBUTING.md) covers the git hooks, test selection and
release checks.

## Platform notes

- torchsky publishes wheels for Linux x86_64 and macOS 14 or later on Apple
  silicon, the platforms xmatcher is tested on. Elsewhere pip builds it from
  source, which needs a C++ compiler.
- In a conda or Pixi environment, take PyTorch from conda-forge (the Pixi
  environment does). The PyPI PyTorch wheel bundles its own OpenMP runtime,
  which aborts the process on macOS when another OpenMP runtime is loaded.
- On shared or NFS-mounted systems, set `PYTHONNOUSERSITE=1` and unset
  `PYTHONPATH` so packages in your user site-packages do not shadow the
  environment's.
- Shared catalogue reuse uses `XMATCHER_COMMUNITY_ROOTS` /
  `cache.community_roots` and optional `local_paths` on catalogue entries
  (see [usage](usage.md#community-trees-used-in-place)).
- `xmatcher doctor` compares your `~/.config/xmatcher/xmatcher.yaml` against
  the bundled catalogue registry and reports drift.

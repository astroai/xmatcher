# Pull requests of the retired personal repository (2026)

From August to December 2026 the personal copy of xmatcher was a standalone
private repository instead of a fork of `astroai/xmatcher`. Three pull
requests were merged there; their commits are all in `main`, and their
features are in `CHANGELOG.md` (0.7.0 and 0.7.3) and the release notes in this
directory. Their descriptions are kept here because no `astroai/xmatcher`
pull request carries the same text. Links to agent sessions are removed.

## #1: xmatcher 0.7.0: torchsky engine, FITS/Parquet/HATS converter, release audit

Merged 2026-11-22: `release/robust-0.7` (`f187ba440`) into `main` as `c3c0be7c1`.

#### xmatcher 0.7.0

This branch is the 0.7.0 release candidate. The version is 0.7.0 and the
release notes are in `docs/archive/release-0.7.0.md`.

**Unblocked: torchsky 0.6.0 is on PyPI.** xmatcher now requires
`torchsky>=0.6.0` and `torchfits>=1.3.3` (c9c47dc). The Pixi environment
installs both abi3 wheels from PyPI next to conda-forge CPU PyTorch 2.14.1; the
fork git pin, the C++ build tools and `no-build-isolation` are gone.

Checked at c9c47dc (macOS arm64):
- `pixi run ci-local` (ruff, format, mypy, then the non-slow suite): 1130 passed, 45 skipped.
- `uv build` then `scripts/check_release.py --tag v0.7.0`: 37 wheel files and 150 source files verified. Wheel metadata requires `torchsky>=0.6.0` and `torchfits>=1.3.3`.

What changed since the audit below:

- **Round-2 audit branches merged.** These were the ray-union linear I/O,
  association integrity, mirror locks and streaming, CLI/IO, and matcher-frame
  branches. The round-1 branches were already in.
- **torchsky is the engine**, as a core dependency:
  - `fast` and `zone` take their candidates from torchsky's exact zone index;
  - Ray pixel tasks and `ray-anchor` use it as well;
  - epoch propagation and HATS coverings are torchsky-only, with Astropy as
    the test oracle;
  - `matcher="lr"` runs on `torchsky.catalogs.associate`.
- **New `xmatcher convert`**, between FITS, Parquet, HATS and CSV in both
  directions, streaming:
  - HATS outputs pass `hats` strict validation;
  - 5M rows round-trip exactly.
- **Not ported yet.** N-way photometric priors, the Bayes/KDE scoring and the
  ML/AUF scorers keep their current statistics, applied to torchsky candidates.

---

> **Reviewing:** this repo's `main` is 94 commits behind `astroai/xmatcher` main, so the PR also lists those upstream commits. The audit itself is the 46 commits after `a361451` (astroai main): `git log a361451..release/robust-0.7`.

Release audit before handing `xmatcher` to collaborators. Five parallel audits (HATS format, remote acquisition, Ray engines, core matching science, install/CLI/packaging) plus integration work. **Every fix has a regression test that fails without it.** Base: `astroai/xmatcher` main (a361451).

#### Blockers fixed

| Area | Defect |
|---|---|
| ray-union | The full outer join **silently dropped rows**: in an A–B–C chain where B was folded into A, C vanished (several rows per 60 in random 3–4 catalogue fields). Old resume chunks are invalidated (`plan_version` 4). |
| fof_match | int64 IDs above 2**53 (**Gaia `source_id`**) were cast to float64 and corrupted. Columns of catalogues first seen after bundle 100 were dropped. Suffixed names could overwrite columns. RA was averaged linearly across 0/360. |
| HATS output | Every tree xmatcher writes (`ray-union`, `ray-anchor`, `project-hats`, `-o *.hats`, TAP mirrors) **failed `hats` strict validation**. `_metadata` held only a schema, so pyarrow read 0 rows from it, and `dataset/` held non-Parquet files. All writers now share one spec-conformant writer. |
| sync | Trees listed only by `partition_info.csv` (**LSDB Gaia DR3, ~712 GiB**; PS1 otmo) were **re-downloaded in full on every sync**. |
| sync | `hats:gaia_dr3` no longer resolved, because LSDB collection roots are now landing pages. Resolution now reads `collection.properties` on HTTP too. |
| CI | The next `v*` tag build would fail: release notes moved to `docs/archive/`. |

#### Major fixes

- **LR matcher** used the Rayleigh radial PDF instead of the 2-D Gaussian surface density, so a coincident counterpart scored *below* one 1.2″ away.
- **skyellipse near the poles**: the exact tangent-plane offset with rotated covariances is now used on all engines, including ray-union. A 0.72″ pair across the pole was rejected.
- **Radius ceiling**: `radius_arcsec` now bounds skyellipse (fast/zone/astropy/ray) and both error matchers in ray-union, which treated it as a *floor*.
- **ray-union** ignored `hats_col_ra/dec`, so it failed on PS1 `raMean` and ZTF `objra`.
- **Local HATS collections** (LSDB/HF downloads) were rejected. A **synced remote tree** couldn't be matched without pasting the cache path.
- **sync**: truncated S3/HF downloads were accepted as complete. Interrupted syncs lost all progress, and half-finished re-syncs were served. Trailing `/` mirrored a tree twice. An empty registry answer wiped the cached snapshot. S3 5xx responses were not retried.
- **ray-anchor**: null/NaN anchor proper motion counted as stationary (`pm_warn=False`). Resume reused stale partitions after an epoch change.
- **ray-union**: resume threw away every finished chunk when the user raised `--chunk-memory-gb` as the memory guard advises.
- **Ray**: every engine attached to *any* Ray cluster on the host and died with it. Engines now join `RAY_ADDRESS` or start a private cluster.
- **CLI**: `--union` was an inner join. Invalid `-r`, `--max-error`, region and similar flags crashed with tracebacks instead of usage errors.
- **STILTS**: `sep_arcsec` came back all null when coordinate names differed only in case.
- **sdist**: shipped tests for unshipped scripts and missed the pre-push hook.
- **preflight-push**: failed on macOS.

The full list is in `CHANGELOG.md` → `[Unreleased]`.

#### Public torchsky (>= 0.5.0)

Every torchsky path was skipped in CI before. Nothing installed torchsky, and the docs said it wasn't on PyPI.

- **Install and CI**:
  - New `xmatcher[torchsky]` extra (`torchsky>=0.5.0`), also part of `[all]`.
  - New pixi `torchsky` environment, using conda-forge `cpu_generic` PyTorch. The PyPI torch wheel bundles its own libomp, which **aborts the process on macOS** (OMP #15) inside a conda environment, and pulls the CUDA toolkit on Linux.
  - A CI job runs the full offline gate in that environment, and the release jobs require it.
- **Version floor**: all torchsky use goes through `xmatcher._torchsky`. An older, unversioned or broken torchsky now raises a clear error. Before, torchsky 0.4 imported fine and then crashed mid-match, and a broken install silently switched propagation to Astropy.
- **Verified against public 0.5.0**, comparing with Astropy, brute force or the default engines, never with torchsky itself:

  | What | Result |
  |---|---|
  | `engine="torchsky"` vs `search_around_sky` (plain sky, RA wrap, both poles; `best` and `all`) | Same pairs |
  | skyerr, torchsky vs `fast` | Identical |
  | Galactic-frame inputs, torchsky vs `fast` | Identical |
  | Propagation, torchsky vs Astropy (66 years, up to Barnard's-star motion) | Proper motion only < 0.05 mas; full space motion < 0.2 mas |
  | Motion Jacobian vs Astropy finite differences | Agrees in the local east/north basis xmatcher's Gaia-style covariances use |
  | HEALPix cover | Complete (sampled) |
  | Pruned HATS match | Equals brute force (2,592 left pixels pruned to 193) |

- **CANFAR runner**:
  - It unpacked a torchsky 0.4.0 tarball and wrote **stub `torchfits` modules**. It now installs `xmatcher[torchsky,cds]` from PyPI with CPU torch.
  - Its suite called `healpix.neighbors`, which is `get_all_neighbours` in 0.5.0. All 14 torchsky algorithm blocks now run against 0.5.0.
- **Lock**:
  - Python is pinned to 3.13 again; the open `>=3.13` bound re-solves to 3.15, which Ray doesn't support.
  - macOS 14+ is now required, because torchfits ships no older macOS wheels.
  - The lock is refreshed on both platforms alike: polars 2.1, numpy 2.5, pyarrow 26, ray 2.60, hats 0.11.2. pip users already get these versions under the current floors.

#### Behaviour changes collaborators should know

1. `radius_arcsec` is the hard ceiling for `skyellipse` (as for `skyerr`). Users relying on the default 1″ with large ellipses get fewer matches.
2. `fof_match`: non-float columns take the first member's value with their dtype; RA/Dec use a unit-vector mean.
3. `--union` without `--join` is a full outer join again.
4. Remote TAP self-join and CDS XMatch return `sep_arcsec` and `_2` suffixes, like the local engines.
5. Collection roots follow `hats_primary_table_url`, so TNS/VSX roots track the newest dated tree.
6. Ray needs `RAY_ADDRESS` to join an existing cluster (CANFAR already sets it).
7. `pyproject.toml` keeps the lower bounds; `pixi.toml` is unpinned and `pixi.lock` is unchanged.

#### Verification

- `pixi run --frozen ci-local`: **1003 passed, 0 failed** (default env) and `pixi run -e torchsky --frozen ci-local`: **1037 passed, 0 failed** with no torchsky-related skips (macOS arm64); preflight green in both.
- A fresh venv running `pip install "xmatcher[torchsky]"` from the built wheel resolves torchsky 0.5.0 and runs `engine="torchsky"`.
- Live, against `data.lsdb.io`:
  - `xmatcher sync hats:https://data.lsdb.io/hats/tns` resolved the collection to `2026-11-18`. The re-sync skipped 16/16 files.
  - The mirror is `hats` strict-valid, with 213,398 rows.
  - `xmatcher match targets.parquet hats:…/tns -o match.hats` matched 200/200 targets, and the output is strict-valid.
  - `--union --engine ray-union` gave 200 `1+2` plus 213,198 `2` rows (every input row accounted for), and the output is strict-valid.
- HATS margin logic vs brute force (poles, RA 0/360, mixed partition orders): 48,076/48,076 pairs, 0 duplicates.
- Sky engines vs astropy `search_around_sky`; N-way Bayes factors vs Budavári & Szalay closed forms.

#### Not fixed (minor, tracked for follow-up)

All of these are fixed in 0.8.0 (checked on 2026-12-27).

- `find="best"` tie-breaking with exact duplicate positions differs between engines.
- `nway_match` truncation keeps tuples in neighbour order, not by score.
- ray-anchor:
  - with `--target-epoch`, propagated positions can sit in a neighbouring pixel's partition;
  - the candidate cone has no proper-motion halo;
  - `n_within` and `sep_second` can disagree exactly at the radius boundary.
- STILTS skyerr can choose its best match among pairs up to 2R before the R filter (not verified, since STILTS is not installed here).
- `assert_headroom` on a `vos:` cache root; `Retry-After` HTTP dates; the `hf://…@revision` suffix; no lock against concurrent syncs of one tree; free-space floor checked once rather than against remaining bytes.
- `is_hats_dir` gives false positives on any Parquet dataset with `_metadata`, and still accepts legacy hipscat `catalog_info.json`.

#### Not verified

- CDS on-the-fly HATS (`vizcat.cds.unistra.fr` resets connections from the audit machine). HTTP integrity now rests on each GET's own `Content-Length`, so CDS listing sizes are not trusted.
- VOSpace live, a Linux run of this branch (the CI jobs, including torchsky, run on the astroai PR), GPU/MPS torchsky devices (CPU only), Python 3.14.

## #2: feat(match): one-to-one matching, pairwise epochs and annual parallax

Merged 2026-12-10: `claude/find-unique` (`f68487cd5`) into `main` as `ab9be18ca`.

#### Summary

This PR adds two one-to-one pairwise selections. It then adds four follow-ups from matching Gaia DR4 against 2MASS (observed 1997–2001) and Euclid (2024–2025) on CANFAR.

##### One-to-one matching

Both selections work on every engine (fast, zone, astropy, torchsky, ray, stilts), every pairwise matcher and join type, and with `filter_expr`. They also work on the partitioned native HATS path, serial and on Ray, where the pairs of all pixels are reduced in one pass.

- `find="unique"` (CLI `--matches unique`): a greedy one-to-one assignment, best-ranked pairs first, so each source of either catalogue appears at most once.
- `find="mutual"` (CLI `--matches mutual`): only the pairs that are the best match of both their sources. This is the selection STILTS `tmatch2 find=best` (TOPCAT's symmetric best match) makes.

##### Each pair at its own epoch, annual parallax, rows without motion (f68487c)

- **`pairwise_epochs=True`** (CLI `--pairwise-epochs`). It compares the catalogue with proper motions with each row of the other catalogue at that row's own epoch, instead of moving both to one `target_epoch`.
  - Candidates are searched around a reference epoch. Each row's radius is widened by how far it can move over the other catalogue's dates, and then every pair is tested at its own date.
  - It supports `matcher="sky"`, every `find` mode and join type, and every in-memory engine, for two catalogues.
- **Annual parallax.** A catalogue declared `observer="earth"` is compared with the moving star's direction from the Earth on each row's date (ERFA `epv00`).
- **`epoch_unit`** (`"jyear"`, `"jd"` or `"mjd"`) says what an epoch column holds.
  - The registry's `twomass_psc_hats` entry (2MASS from LSDB) now reads each row's Julian Date (`jdate`) and declares `observer: earth`. VizieR's `twomass_psc` is unchanged: VizieR could not be reached to confirm the name of its date column.
  - A catalogue without motion columns is still at the target epoch when its nominal epoch is, so 2MASS at J2000.0 matches as before.
- **Rows without motion.** Some rows of a catalogue with proper-motion columns have no motion (Gaia DR4's acceleration solutions, some orbit solutions, two-parameter sources).
  - These rows used to stay at their catalogue position silently. Now their count is logged.
  - `pm_prior` gives them the drift prior, so target-epoch `skyerr` no longer rejects the whole catalogue.
  - `fill_missing_motion()` copies motions from a companion table, such as DR4's non-single-star solutions.
- **Docs:** chain matches through a third catalogue with `find="mutual"`.

#### Commits

- 32ca270 feat(match): add find="unique", a one-to-one pairwise match
- ad24980 fix(match): find="unique" on STILTS and the HATS pixel path
- e799e30 test: keep RAY_AUTH_TOKEN_PATH from leaking between tests
- 2dc2db9 feat(match): add find="mutual", the STILTS find=best selection
- 4ac83e0 test: give the worker a Python no CI job runs in the skew check
- f68487c feat(match): pairwise epochs, annual parallax and rows without motion

e799e30 and 4ac83e0 fix two test bugs:

- On `main`, the 18 Ray tests in `tests/test_matchers.py` that share a module-scoped cluster error with `InvalidAuthToken`, because `RAY_AUTH_TOKEN_PATH` leaks from one test into the next.
- `test_mismatches_name_python_source_and_libraries` gave the Ray worker Python 3.12 and expected a mismatch with the driver. That failed on the Python 3.12 CI job; the worker now reports 2.7.

#### Semantics

- `best` (unchanged): each primary keeps its best counterpart, and one counterpart may serve several primaries.
- `unique`: greedy in rank order, ordered by the rank `best` uses, then separation, then right row, then left row. A source whose best counterpart went to a better pair takes its best free one.
- `mutual`: the first round of that assignment, the pairs that are the best of both their rows, so `mutual` is a subset of `unique`.
- Both selections are rejected for the N-way association and for bounded-memory matching.
- `pairwise_epochs`:
  - The catalogue with proper motions and barycentric positions moves; when both qualify, the left one does. The other needs epochs and stays where it was observed.
  - The output keeps catalogue positions, and `sep_arcsec` is the separation at each pair's date.
  - It excludes `target_epoch` and `pm_prior`.
  - It is rejected by the bounded-memory path, `crossmatch_multi`, `union_match` and the `ray-*` multi-catalogue engines. `engine="stilts"` falls back to `fast`.
  - A row without motion stays at its catalogue position, and the run logs how many such rows there are.

#### Testing

GitHub CI on 4ac83e0 passed on Python 3.12, 3.13 and 3.14. The runs below were on CANFAR, in the locked pixi environment, on the tree of f68487c.

- Gate: `ruff check`, `ruff format --check`, `mypy` and `compileall`, then `pytest -m 'not slow and not bench'`: 1,414 passed, 52 skipped (34 slow or benchmark tests deselected).
- The slow suite passes (11 tests), as do the STILTS-backed and pairwise-epoch tests (125 tests in `tests/test_find_unique.py` and `tests/test_pairwise_epochs.py`, with real STILTS).
- `tests/test_pairwise_epochs.py` covers:
  - epoch units, and the annual parallax against an independent astropy geometry (within 5 µas);
  - pairwise recovery where one target epoch fails, the role swap, 6D motion, every `find` mode, engine parity, join types and validation;
  - the missing-motion reports, the drift prior on rows without motion, `fill_missing_motion`, and 2MASS at J2000.0 under target-epoch `skyerr`.
- Real data: Gaia DR4 and the 2MASS PSC from the HATS catalogues on CANFAR, in the two 1.5° fields of the earlier time-lag study.
  - The truth moves Gaia with astropy `apply_space_motion` to each 2MASS row's own date. It then takes the mutual nearest within 1".

| Gaia x 2MASS at 1" | south | north |
|---|---|---|
| truth pairs | 34,159 | 24,696 |
| one `target_epoch=2000.0` (the nominal 2MASS epoch) | 34,140 (18 wrong, 1 missed) | 24,688 (7 wrong, 1 missed) |
| `pairwise_epochs`, barycentric, `best` or `mutual` | 34,159 | 24,696 |
| `pairwise_epochs` seen from the Earth (the registry's 2MASS), on fast, torchsky, zone and astropy | 34,154 | 24,694 |
| target-epoch `skyerr` 3σ with `pm_prior` on every DR4 row (rejected before this change) | 33,882 (10 wrong, 267 missed) | 24,506 (5 wrong, 185 missed) |

- **The Earth view.** It differs from the barycentric truth on 7 rows, and all of them are ties:
  - In six rows, two DR4 sources (mostly a `gaia_source_environment` duplicate) sit within 4 mas of the same separation.
  - In the seventh, the truth pair moves from 0.99973" to 1.00016", across the radius.
- **The four engines** return identical pairs.
- **Fastest stars.** Separation of each star from its 2MASS row, barycentric → from the Earth:

| star | barycentric | from the Earth |
|---|---|---|
| Proxima Centauri | 0.72" | 0.04" |
| Kapteyn's star | 0.28" | 0.04" |
| van Maanen 2 | 0.19" | 0.01" |
| Lalande 21185 | 0.63" | 0.28" |
| Barnard's star | 0.23" | 0.16" |
| Struve 2398 | 0.38" | 0.09" |

  Struve 2398 has no motion in `gaia_source`; it moves 2.3"/yr once `fill_missing_motion` copies its motion from the NSS acceleration table.
- **DR4 rows without motion.**
  - A target-epoch match now warns, for example "4081 of 92451 rows have no proper motion" in the south field.
  - `fill_missing_motion` from `dr4_nss_acceleration_astro` and `dr4_nss_two_body_orbit` fills 618 such rows (south) and 504 (north).
  - The median separation of the filled rows from their 2MASS rows falls from 0.149" to 0.064" (south) and from 0.214" to 0.089" (north).
- **Registry.** The LSDB 2MASS tree has `jdate`.

## #3: chore(release): xmatcher 0.7.3

Merged 2026-12-11: `claude/find-unique` (`61bc9fd56`) into `main` as `ce4cdf195`.

Release pull request for xmatcher 0.7.3: the review fixes for the matching
changes merged in sfabbro/xmatcher#2, the missing documentation, and the release
metadata.

#### Changes

**fix(match): reject implausible epochs and date undated pairwise rows**

- Epochs outside 1000–3000 as Julian years are an error that names the unit to
  set (`epoch_unit="jd"` or `"mjd"`) or says to null placeholders such as 0 or
  −999, in memory and on the bounded-memory path. Before, a Julian Date column
  read as Julian years propagated rows by millions of years without a message.
- Naming a registered catalogue's own epoch column (`epoch_column_2="jdate"` on
  `twomass_psc_hats`) keeps the registry's `epoch_unit`; it used to reset it to
  `jyear`.
- With `pairwise_epochs`, rows of the dated catalogue without a date are matched
  at its catalogue `epoch` (and counted in the log) instead of failing the match.
- A target-epoch match logs that `observer="earth"` applies only with
  `pairwise_epochs`; the missing-motion warning recommends `pm_prior` only for
  `skyerr` and `skyellipse`; `fill_missing_motion` ignores companion rows
  without a key in its duplicate check.
- Tests for each case in `tests/test_pairwise_epochs.py`.

**docs**: `xmatcher qa-hats` and `sync --output-dir` in the CLI reference,
`qa_hats` and the HATS repair functions in the API reference, the Gaia DR4
entries in the HATS sources page, and the new matching features in the README.

**chore(release)**: version 0.7.3, the dated CHANGELOG section (which gains the
qa-hats, HATS repair, Gaia DR4 and `sync --output-dir` entries it lacked) and
`docs/archive/release-0.7.3.md`.

#### Testing

On CANFAR, from `main` with these commits:

- `pixi run preflight-push` and the offline suite without STILTS, as in CI;
- the STILTS-backed tests of `find="unique"`/`"mutual"` and pairwise epochs;
- the slow large-crossmatch tests;
- `uv build`, `scripts/check_release.py --dist dist --tag v0.7.3`, and a smoke
  test of the installed wheel;
- the real-data checks: Gaia DR4 against 2MASS at each 2MASS row's own Julian
  date (with and without annual parallax, `find` best and mutual, engines fast,
  torchsky and zone), the fastest stars, DR4 rows without motion filled from
  the NSS tables, and the `twomass_psc_hats` and `twomass_psc` registry entries.

After merging, this `main` goes to astroai/xmatcher as `release/0.7.3`,
through a release pull request there, and `v0.7.3` is tagged on astroai's
merge commit: PyPI publishes xmatcher from astroai/xmatcher. Nothing is tagged
here.

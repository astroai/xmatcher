# xmatcher 0.8.0

This release cleans up the interface and fixes what four full audits found. The
Python keywords and the command-line options now have the same names and take
the same values, an option that has no effect is an error, and a match either
does what was asked or says what is missing.

It breaks code written for 0.7: see [Upgrading](#upgrading-from-07).

## Results to compute again

- **Ray matches of 0.7.** `ray-union`, `ray-anchor` and `engine="ray"` missed
  counterparts just across the corner of a HEALPix cell, and wrote their sources
  as unmatched. Few sources are affected, and nothing in the output marks them.
- **CatWISE2020 at another epoch.** `catwise_2020` and `catwise2020_hats` read
  proper motions in arcsec/yr as mas/yr, so a match at a `target_epoch`, or with
  `pairwise_epochs`, hardly moved their stars. They no longer have motions.
- **`pairwise_epochs` with DES DR2, DELVE, VHS DR5, GALEX or UKIDSS.** Their
  epoch was given as 2000.0, the equinox, and moving stars were lost.
- **Fast stars of 19 surveys, at a `target_epoch` or with `pairwise_epochs`.**
  Their epochs were guesses, up to 6.1 years off (J-PAS; UHS DR3, SkyMapper DR4
  and HSC PDR3 by about 3 years). They are now measured from the
  motion of Gaia DR4 stars in every field; the changelog lists the surveys. One
  epoch stands for a whole survey, and fields differ from it by 0.2 to 3 years
  (Legacy Survey: 2016.0 for every source in Gaia).
- **HATS results written over an earlier one on VOSpace.** `-o vos:….hats` kept
  the partitions that only the earlier result had, so its rows stayed.

## Matching

- `xmatcher match --plan` shows the resolved inputs, the engine, the columns
  each input reads and the planned output, without matching.
- `--diagnostics` (`diagnostics=True`) adds to each pair how many candidates
  were in reach, the separation of the runner-up, how many sources share the
  counterpart, and the probability of a chance match.
  `xmatcher qa-match FILE` summarises and checks a result.
- `xmatcher match --nway` runs the Bayesian association of three or more
  catalogues, until now only in Python, and works in crowded fields.
- `epoch_candidates` finds every reference source with proper motion that
  comes within the radius of a measurement during its own epoch, or during the
  window it was taken in.
- The scoring methods were rebuilt. `auf` measures the background around every
  source, `macauff` and `prior_columns` no longer ignore a large magnitude
  difference, and `ml` and `xgb` never score a pair with a model that saw its
  label.
- `likelihood-ratio` writes `log_lr`, the natural logarithm of the ratio (the
  `lr` column overflowed), and fits the fraction of sources with a
  counterpart unless you give it.
- The probabilities of `likelihood-ratio` and of the N-way association are exact
  where sources compete for the same counterparts. They were approximate, by a
  few per cent on average in a crowded field and much more for some sources
  ([details](https://github.com/astroai/xmatcher/blob/v0.8.0/docs/algorithms.md#a-sutherland--saunders-1992-likelihood-ratio-match_methodlikelihood-ratio)).

## Remote catalogues

- A sparse target list downloads up to 32 small cones around groups of its
  sources, four at a time, not one region enclosing them all.
- An archive that is down is reported within about half a minute, with the
  other archives that have the catalogue: `gaia_esa` and `gaia_noirlab` for
  `gaia`, `twomass.psc` for `twomass`. A match used to wait in silence.
- Archive requests time out, retry and wait as the service asks. A truncated
  answer is an error, never a short table.
- A mirror is published only when it holds every row. `sync --max-rows` sets
  the largest TAP table to mirror (1,000,000 rows by default), checked before
  anything is downloaded.
- Credentials are sent only to the host of the service they belong to.

## Files and HATS

- FITS files keep their nulls, array columns and dates, and their units in a
  Parquet copy. A file with several tables is refused with their list:
  `convert --hdu` picks one.
- `.fits.gz`, `.csv.gz` and `.tsv.gz` files are read. Identifiers with leading
  zeros in a CSV file stay as they are written.
- A HATS tree with missing or damaged files is an error naming them. They were
  left out of the result without a word.
- HATS trees are written for the HATS v1.0 standard and open in hats 0.12 and
  later.
- `qa-hats` checks a whole tree and reports every finding, with `--json` for
  scripts, and no longer fails valid catalogues.

## Large matches

- The bounded-memory path counts its candidate pairs before matching, stops
  when they do not fit on the disk, reports its progress and resumes an
  interrupted match from `scratch_dir`.
- An interrupted `ray-union` run resumes when the same command is run again.
- `ray-union` and `ray-anchor` size each task from the real row counts, check
  the cluster before any download, and keep the catalogue positions in their
  output at any `target_epoch`.

## Installation

- `torchsky` 0.7.0 or later is required.
- `polars` 1.41.1 or later is required; 0.7.3 accepted versions with which
  every match failed.
- `cdshealpix` is a core dependency. The `ml` extra no longer installs
  LightGBM.
- The Ray extras accept any Ray from 2.61.0, not only that version. To join a
  cluster, install its Ray version.
- The package ships its type annotations (`py.typed`).

## Known limits

- N-way associations and likelihood ratios run in memory. For catalogues larger
  than that, use a positional method with `memory_budget_bytes` or `ray-union`.
- The CDS in Strasbourg has been partly offline since November 2026. Until it is
  back, `gaia` and the other catalogues served from VizieR stop with an error that
  names another archive where there is one: `gaia_esa` or `gaia_noirlab` for `gaia`.

## Upgrading from 0.7

### Options

| 0.7 Python | 0.7 command line | 0.8 (`--with-dashes` on the command line) |
|---|---|---|
| `matcher` | `--matcher` | `match_method` |
| `find` | `--find` | `matches` |
| `join_type` | `--join` | `keep_rows` |
| `max_error` | `--max-error` | `max_normalized_offset` |
| `radius_arcsec` | `--radius`, `--match-radius-arcsec` | `radius_arcsec` |
| `filter_expr` | `--filter-expr` | `post_match_filter` |
| `extra_distance_cols` | `--extra-distance-cols` | `extra_distance_columns` |
| `prior_columns` | `--priors` | `prior_columns` |
| `ra`, `dec`, `radius_deg` | `--ra`, `--dec`, `--radius-deg` | `cone_ra_deg`, `cone_dec_deg`, `cone_radius_deg` |
| `lr_color_column` | `--lr-color-column` | `lr_primary_magnitude_column` |
| `lr_q` | `--lr-q` | `lr_counterpart_fraction` |
| `macauff_flux_columns` | `--macauff-flux-cols` | `macauff_magnitude_columns` |
| `ml_color_columns` | `--ml-color-cols` | `ml_color_columns` |
| `pm_prior_magnitude_column` | `--pm-prior-mag-col` | `pm_prior_magnitude_column` |
| `max_tuples_per_source` | `--max-tuples` | `max_combinations_per_source` |
| `hats_threshold` | `--hats-threshold` | `hats_split_rows` |
| `chunk_memory_gb` | `--chunk-memory-gb` | `chunk_memory_gib` |
| `min_free_gb` | `--min-free-gb` | `min_free_gib` |
| `synclimit` | `--synclimit` | `rate_limit_rps` |
| `threads` | | `sync_workers` |

On the command line, a setting of one catalogue is `--KEY-N VALUE` for any
catalogue `N` (`--ra-column-3 RAdeg`). It replaces `--ra1`, `--id2`, `--side`,
`--side1`, `--side2` and `--catalogue-option`. Abbreviated options are
refused.

`qa-hats` and `convert` spell their options with `-column` and `-columns`, not
`-col` and `-cols`. `sync --threads`, `sync --rate-limit` and
`convert --hats-max-rows` are `--workers`, `--rate-limit-rps` and
`--hats-split-rows`.

### Values

| Option | 0.7 Python | 0.8 |
|---|---|---|
| `match_method` | `sky` | `angular-separation` |
| | `skyerr` | `scaled-positional-errors` |
| | `skyellipse` | `error-ellipse` |
| | `lr` | `likelihood-ratio` |
| `keep_rows` | `1and2` | `matched` |
| | `1or2` | `all-sources` |
| | `all1`, `all2` | `all-from-1`, `all-from-2` |
| | `1not2`, `2not1` | `unmatched-1`, `unmatched-2` |

### Behaviour

- An option that the chosen method, engine, input or output does not use is an
  error, and so is an unknown keyword. An output that is one of the inputs is
  refused. `fallback_policy` is gone: nothing is replaced by
  another method or engine.
- `lazy=` is gone. A match returns a `DataFrame`, or `None` when it writes
  `output_file`; scan that file with `polars` for a lazy result.
- `engine="auto"` is the in-memory engine on every machine. STILTS runs only
  with `engine="stilts"`. The `zone` engine and `batch_size` are gone.
- Resolving catalogues is the work of `CatalogueResolver`, which a
  `CrossMatch` holds as `cm.catalogues`:
  `cm.catalogues.resolve_source("gaia")`.
- `project_hats(sync=False)` is `project_hats(no_sync=True)`, and the columns
  must include the positions.
- Exit statuses are 0 success, 1 failure, 2 usage error and 130 interrupted.

### Moved or removed

- The release functions, such as `write_candidate_release`, are in
  `xmatcher.releases`. Their manifests have schema v2, and release IDs come
  from the content: verify a release made with 0.7 with 0.7.
- The HATS repair functions are no longer in the package: they maintain the
  CANFAR trees and live in the repository, in `scripts/canfar`.
- `FrameLike`, `is_hats_dir` and `QAConfig` are no longer exported.
- The Ray engines no longer look for a CANFAR cluster. Without `RAY_ADDRESS`
  they run on this machine. On CANFAR, set
  `RAY_ADDRESS=ray://<head ip>:10001`; canfar-lab records the head's `ip` in
  `~/.canfar/lab/ray/clusters/<name>/head.json`.
- `XMATCHER_VIZIER_*` is `XMATCHER_CDS_*`, `XMATCHER_GAIA_ARCHIVE_*` is
  `XMATCHER_ESA_GAIA_*`, and `XMATCHER_MIN_FREE_GB` is
  `XMATCHER_MIN_FREE_GIB`.

### Local copies

- TAP mirrors made with 0.7 are downloaded again on their next sync, and local
  files converted for the HATS engines are converted again.
- Interrupted `ray-union` runs of 0.7 start over.

# Changelog

All notable changes to `xmatcher` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Breaking

- The credentials variables `XMATCHER_VIZIER_*` and `XMATCHER_GAIA_ARCHIVE_*`
  are gone: use `XMATCHER_CDS_*` and `XMATCHER_ESA_GAIA_*`.
- `sync_catalogue` and `ensure_mirrored` take `max_rows` instead of
  `estimated_size`; the hidden limit of 750,000 rows, met only after
  downloading that many, is gone. TAP mirrors made before 0.8 are fetched again
  on their next sync.

### Added

- `xmatcher qa-hats TREE` prints each layer's verdict and every finding, or
  the whole report with `--json`; `--output-dir` (`qa_hats(output_dir=)`) is
  optional. It checks a collection's primary catalogue, `dataset/_metadata`
  and `_common_metadata`, and names the missing partitions.
- `.fits.gz` and `.csv.gz` (`.tsv.gz`) files are read by every command. A `.gz`
  output is refused; it was written uncompressed under that name.
- `xmatcher.io_utils.check_output(path, schema=None)`: whether a result can be
  written to a path, before the work starts.
- `xmatcher sync --max-rows N` (`sync_catalogue(max_rows=)`): the largest TAP
  table to mirror, 1,000,000 rows by default. The table is counted first and
  refused with its size before any row is downloaded.
- `epoch_candidates`: every reference source of a HATS catalogue with proper
  motions that comes within the radius of each measurement during its own
  epoch, or during the window it was taken in when the epoch is only bounded.
  The closest approach over the window is exact (closed form for linear motion
  on the sphere) and returned with the largest separation and its epoch, so a
  match that holds at every epoch of the window can be told from one that
  depends on when the measurement was taken. Only the partitions within reach
  of the measurements are read, each once, without a margin cache; a fast
  star is found in whichever partition it sits at the reference epoch. The
  closed form is `xmatcher.epoch_window.closest_approach`.
- `diagnostics=True` (CLI `--diagnostics`) adds `n_within`,
  `second_sep_arcsec`, `shared_right_count` and `chance_match_prob` to each
  pair, counted over every admitted candidate before `matches` keeps the best or
  one-to-one pairs. Two-catalogue in-memory matches only.
- `xmatcher qa-match FILE` (`xmatcher.match_qa.summarize_match`) summarises a
  match result (`.parquet`, `.csv`, `.fits` or `.hats`: pairs, the fraction
  of the kept sources with a counterpart, separation median/p95/max, and the
  crowded, shared-counterpart and likely-chance fractions with diagnostics)
  and checks it: separations finite and within `-r`/`--radius-arcsec`,
  diagnostics in range (FAIL), no pair at all or crowding above 10% of pairs
  (WARN). `--json`; exit 1 on FAIL.
- `xmatcher match --nway` runs the full Bayesian $N$-way association
  (`nway_match`) with `--prior-columns`, the `likelihood-ratio` options and
  `--max-combinations-per-source`; other match options are an error.
- `columns_1`/`columns_2` (`--columns-1`/`--columns-2`) project local inputs
  too, keeping the columns the match reads; an unknown name is an error.
  HATS inputs reject them.
- A local catalogue matched against a remote TAP/CDS one downloads up to 32
  cones around groups of its sources when they cover less than half of one
  enclosing cone, each remote row kept once: a sparse all-sky target list no
  longer downloads the whole sky.
- Remote `scaled-positional-errors`, `error-ellipse`, `target_epoch` and `pairwise_epochs` matches
  derive their download region: `radius_arcsec` caps every matcher, and epoch
  matches widen it by 10.4″/yr (the largest known proper motion) over the
  epochs compared, plus 0.8″ of parallax with `pairwise_epochs`. A remote that
  dates each row is taken at its declared epoch and the downloaded rows are
  checked.
- The bounded-memory path reports its progress per zone and, with
  `scratch_dir`, checkpoints the partitioned inputs and each matched zone, so
  rerunning an interrupted match resumes it.
- `CrossMatch.close()` and context-manager use release archive sessions;
  `AuthConfig.close()` likewise.
- `export_hats(overwrite=...)` and `export-hats --overwrite`; `discover` and
  `search --json`; `xmatcher help [COMMAND]`; `list --hats --refresh`;
  `describe` accepts `vizier:`, `tap:` and `hats:` identifiers.
- `epoch_candidates` reads epochs in `jd`/`mjd` (`epoch_unit`) and rejects
  invalid positions.
- The Pixi environment includes scikit-learn and CPU XGBoost, so CI runs the
  `ml` and `xgb` matchers on their real classifiers.
- `scripts/bench_engines.py` (`pixi run bench`) times identity,
  displaced-counterpart, crowded and `scaled-positional-errors` workloads on the chosen engines,
  checking every run against the true pairs or `fast`'s, plus wide tables and
  the CLI end to end; it writes JSON and compares against a baseline. CI keeps
  each `pixi run bench-smoke` result.
- `qa_hats(column_kinds=...)` names what a column
  holds (`mag`, `flux`, `phot_error`, `phot_ivar`, `pos_error_mas`,
  `pos_error_arcsec`, `pos_error_deg`, `pos_ivar_deg2`, `ignore`), and
  `qa_hats(gaia_checks=GaiaChecks(...))` sets the Gaia proper-motion-sign and
  colour-locus thresholds and apertures.
- `convert(..., epoch=)` records `hats_coordinate_epoch` in a HATS output;
  without it a HATS source's declared epoch is kept. A conflicting, non-finite
  or JD epoch, or an epoch with a non-HATS output, is refused before writing.
- `Storage.parquet_footers` and `Storage.parquet_row_count`: on `vos:` roots,
  schemas and row counts read only the Parquet footer (HTTP range requests).
- `xmatcher match --plan` prints the resolved inputs, engine and route, the
  columns each input reads, rows, size and bytes to read, and the planned
  output schema, then exits without matching (`CrossMatch.match_route` names
  the route). `--summary-json FILE` (`-` for stdout) records a run: inputs,
  engine, output, rows, pairs, matched fraction, separation percentiles and
  checks, wall seconds and warnings. `-q/--quiet`, `--no-clobber`, and the
  elapsed time in the summary line.
- `scripts/bench_releases.py` times observation, candidate and association
  release building on synthetic data, with peak memory per step.
- `xmatcher.capabilities`: one table of what each execution path honours
  (in-memory engines, the bounded-memory path, HATS-native, `ray-union`,
  `ray-anchor`, the sequential, FoF and N-way paths, server-side CDS XMatch
  and TAP joins). Every engine gate reads it; a gap raises, falls back under
  `fallback_policy`, or reroutes to a general path (logged), as the path
  declares. `docs/api.md` lists the table.
- HATS-native matching runs as pixel tasks for mixed-order trees,
  `scaled-positional-errors`/`error-ellipse`, every join type (right-only rows added from row
  identities), `matches="unique"`/`"mutual"` with outer joins, and target
  epochs (each pixel's margin grows by the measured motion halos). Results
  equal the global match's; rows come per pixel, then right-only rows.
- Bounded-memory matches write `.hats` outputs through the streaming
  converter, and estimate their candidate pairs before matching (stats
  `estimated_candidate_rows`, `estimated_candidate_bytes`).
- One per-catalogue option syntax for any number of catalogues: `--KEY-N
  VALUE` is the keyword `KEY_N` (`--ra-column-3 RAdeg`).
- `xmatcher match --help` shows the common options; `--help-all` (also
  `xmatcher --help-all`) shows every option.
- `convert --epoch JYEAR`, `qa-hats --column-kind COL=KIND` and the
  `qa-hats --gaia-*` thresholds (one flag per `GaiaChecks` field).
- `ray-union` reads `task_memory_scale` (`--task-memory-scale`), as
  `ray-anchor` does.

### Fixed

- `qa-hats` reports a tree with a damaged file (unreadable, truncated, or
  without a column of the others) and checks the other files; it stopped with
  a traceback and no report.
- `qa-hats` no longer fails valid catalogues: empty ones, margin caches,
  collections, epochs from 1900 on (was 1990), positional errors above 10″
  and a repeated column that only looks like an identifier.
- `qa-hats`: a column named like an epoch (`mjd`) no longer overrides
  `--epoch` or `hats_coordinate_epoch` in the proper-motion sign check, which
  then reported `flipped_pm_sign_detected`; `--sample-parts` no longer reports
  the duplicate check as exact; placeholders are recognised before the unit
  is converted; one null `_healpix_29` counts as one mismatch.
- **Breaking:** a column name that is not in the files (`--phot-columns`,
  `--err-columns`, `--column-kind`, `--id-columns`, `--epoch-column`, `--ra-column`,
  `--dec-column`) and a `--gaia-ref` that is not a complete HATS catalogue are
  usage errors of `qa-hats` (exit 2); most were ignored.
- A local HATS tree with missing partitions or files is an error naming them
  (match, `scan_hats`, `export-hats`, `convert`, `epoch_candidates`); they
  were left out of the result without a word. The partition list is
  `partition_info`, else `dataset/_metadata`.
- Local HATS trees whose partitions have another `hats_npix_suffix` than
  `.parquet` or `/` are read (`.snappy.parquet`, `.parq`), `Npix=` entries
  that cannot be read as partitions are reported, and hidden files such as
  macOS `._part0.parquet` no longer stop a match.
- The CANFAR repair scripts never delete or replace what exists unless told
  to: a staging directory must be new (or `overwrite=True`,
  `--overwrite-staging`) and is left as it was when a rebuild fails, a backup
  path must not exist, and permissions change only with `chmod_public=True`
  and never in a dry run.
- HATS deduplication keeps rows whose identifier is null, NaN or blank; it
  dropped all but one of them. `rows_without_id` counts them.
- The string-photometry repair refuses text its cast would lose (`"<21.5"`,
  `"9.7"` in an integer column) unless `null_text` lists it; it stored nulls.
- The surgical HATS repair checks every schema, index and backup before its
  first write, finishes an interrupted run's metadata on the next run, and no
  longer takes a file's schema from an old backup, which could drop columns.
- An unreadable Parquet file, a missing input of `scan_frame` and a FITS table
  with two columns of one name raise `InputError` instead of a library error.
- `hats:<name>` refuses a registry short name that several catalogues share,
  listing them, instead of taking the first.
- `project-hats` of an HTTP tree works without `dataset/_common_metadata`, joins
  the files of an `Npix=N/` directory (each replaced the one before), and
  refuses a tree whose partitions hold other than its declared rows. Column
  names with spaces no longer fail it after every partition was written.
- `convert` of a directory of Parquet files keeps the columns that only some
  files have and the keys of a hive layout (`survey=ps1/`); they were dropped
  without a word. Files whose column types cannot be combined are an error.
- A FITS table is read from whichever HDU holds it. A file with several tables
  is refused with their list, instead of reading the first: name one with
  `convert --hdu`.
- `xmatcher sync` uses the archive's credentials, as the other commands do, and
  credentials are sent only to the host of the service they belong to: a TAP
  service could direct them to another host, or to plain `http`. VizieR's TAP
  service is reached over `https`. The credentials variables are documented.
- `xmatcher sync` over HTTP fetches the files of `Npix=N/` directory partitions
  (`hats_npix_suffix=/`); it stored the server's HTML index of the directory
  as the partition. A remote tree whose partitions hold fewer rows than its
  `hats_nrows` is refused with the number missing, and the previous copy kept.
- S3 and Hugging Face downloads cut off part-way are requested again, and a
  truncated S3 listing without a next page is an error.
- Dates, times and categoricals are written to FITS and CSV as strings, and a
  column the output format cannot hold is refused by name.
- `convert --overwrite` no longer deletes a directory that holds files other
  than a catalogue's; `convert` expands `~`; a `.hats` output is not refused
  because the macOS Finder left a `.DS_Store` in it.
- FITS output opens in Astropy with its nulls when an unsigned or `int8` column
  holds nulls: such a column is stored in a wider signed type. Integer arrays
  with a null element no longer lose digits above 2**53, null arrays and
  one-element arrays are written, and `TDIM` shapes are kept.
- FITS output with more than 999 columns, or a column name FITS cannot hold, is
  refused; the file was unreadable, or the error a traceback.
- Array columns of TAP results and of FITS tables read by Astropy are kept as
  fixed-size arrays, and FITS string arrays are read element by element: they
  were dropped, or joined into one string. Complex columns are named in a
  warning.
- A failed TAP job reports the service's own message, not only `ERROR`.
- `xmatcher sync` of a TAP table works on services that accept only ADQL 2.0,
  such as the ESA Gaia archive: pages use `TOP` and continue after the last key
  instead of `LIMIT`/`OFFSET`. CADC tables are found, and the `cadc` endpoint
  is the archive's current one.
- A TAP mirror is published only when it holds as many rows as the table: a
  service that returns short pages, a damaged stored page, rows inserted
  between stored pages and an emptied table left a short or stale mirror marked
  complete. A damaged page is fetched again, and an interrupted first sync
  continues where it stopped.
- A TAP mirror follows changes of the entry's `default_columns`, `id_column`,
  coordinate columns and epoch.
- A local file matched through `ray-union` or `ray-anchor` is converted again
  when its content, coordinate columns, epoch or id column change, and files
  of the same name in different directories no longer share one cached copy:
  the old rows were matched silently.
- `qa-hats` no longer takes columns whose names start with a band letter
  and `m` for magnitudes: VizieR's element reference columns (`r_Mg1`,
  `r_Mn1`, `r_Mo1` in Gaia-ESO) failed layer 5 as text magnitudes. A band
  letter and `m` or `mag` must now end the name or a part of it (`j_m`,
  `Gmag`, `j_m_ext`, `Vmag1`).
- `qa-hats` layer 5 no longer warns on inverse variances of 0, the usual
  "no measurement" (SDSS, DESI, Legacy Surveys): only a negative ivar is
  invalid. Each error/ivar column reports `zero_count`; errors must still be
  positive.
- Scoring matchers:
  - `match_method="auf"` estimates the background from the secondary's density in
    an annulus around every primary and fits the counterpart fraction per
    separation bin as non-increasing: a dense field scored its true pairs
    ~1e-5, and a field without counterparts now scores near 0 instead of
    `1/(1+sep)`.
  - `match_method="macauff"` and `prior_columns` add magnitude-difference log
    likelihood ratios in log space: a 15-mag mismatch kept a probability ≈ 1
    (both likelihoods were floored to 1e-300), and the `prior_columns` KDE
    ignored the difference and raised on a null magnitude. A missing value
    gives no evidence.
  - `match_method="ml"`/`"xgb"`: a missing photometric value is a missing feature
    with an indicator, not a perfect match; scores are out-of-fold (5 folds of
    primaries), never from a model that saw the pair's own label; features are
    no longer rescaled per run.
  - `match_method="likelihood-ratio"` runs no engine search, whose pairs it discarded.
- STILTS `scaled-positional-errors` with `matches="best"` reduces STILTS's admitted pairs locally
  and no longer loses an in-radius match to an out-of-radius one.
- Every column a match reads (errors, covariances, epochs, proper motions,
  `prior_columns`, `extra_distance_columns`, the scoring matchers' columns) must
  exist: a missing one is an `InputError` naming it, under either fallback
  policy, instead of no matches or a silently degraded score.
- Pairwise epochs: a moving-catalogue row with a null epoch takes the
  catalogue epoch (logged) or fails, instead of staying at its reference
  position. `closest_approach` returned a wrong largest separation for a
  source more than 90° away.
- Non-finite or negative positional errors are an error naming the
  catalogue, instead of a NaN search radius.
- `pm_prior` requires `target_epoch`, and `pm_prior_magnitude_column`
  requires `pm_prior`; both used to be ignored.
- An explicit `endpoint` wins over the one guessed from a source name; `~`
  expands in local paths; `tap:<endpoint>/<table>` resolves configured
  archives and their credentials; `fof_match` rejects `matches` other than
  `"all"`; `--fof` with `--union` is a usage error.
- TAP and VizieR requests time out (30 s connect, 300 s read), retry on 429,
  502, 503, 504 and dropped connections with `Retry-After` or exponential
  backoff plus jitter, and give up on one query after 6 hours; a result
  truncated at `MAXREC` is an error instead of a short table. Archive
  sessions time out.
- A remote HATS input without a local copy names `xmatcher sync` and
  `--engine ray-union`.
- HATS integrity:
  - One HEALPix rule (cdshealpix) for every HATS writer, repair and QA check;
    `convert` and `qa-hats` disagreed at cell vertices such as (0°, 0°).
  - Every HATS writer records `hats_version=v1.0`, the real catalogue name
    and `hats_coordinate_epoch` (still reading `hats_epoch`) through one
    properties builder, and removes stale `properties`/`partition_info` files.
  - `repair-hats` refuses a staging directory that is, contains or lies
    inside the source (it could delete the source), refuses read-only roots,
    cleans sentinels only in magnitude columns and never casts name, id or
    unit columns, reads the whole tree, deduplicates in bounded memory (and
    across all the files of one partition in surgical mode), repairs a null
    `_healpix_29`, and keeps the partition index's format.
  - `qa-hats` fails layer 1 on a hats/lsdb reader error, checks every
    partition-index field (`Dir`, `Nfiles`, `count`, `file_size`,
    `file_loc`), audits every photometric column (no 24-column cap), warns
    when its duplicate checks sample, reports exact schema-mismatch counts,
    runs a real 60″ cone search (report key `cone_search`) and checks ACLs on
    every sampled partition.
  - `adopt hats` reads `vos:`, `s3://` and `hf://` trees and refuses
    half-synced local ones; `project-hats` validates columns before writing
    its resume state and checks resumed partitions' schemas, and refuses a
    plain file; `export-hats` refuses non-HATS input and existing outputs.
- `convert` keeps the old output until the new one is complete, writes FITS
  `TNULL` only for integer columns with nulls and with a value the column
  does not use, and validates its numeric options in the library too.
- Storage: VOSpace failures are errors (only a missing node is absence) and
  uploads are atomic; S3 child readers keep the endpoint and truncated
  listings raise; Hugging Face `HEAD` requests stay `HEAD` through redirects
  and pagination stays on the endpoint; mirror page hashes are streamed.
- CLI: out-of-range numeric options are usage errors (exit 2); `doctor`
  compares the merged configuration; `adopt` and `discover` resolve endpoints
  like `search` and use the archive's credentials; `search` queries each
  service once, concurrently, and names failed endpoints; `sync --output-dir`
  checks only the output directory; zsh completion includes every command.
- Observation releases derive `release_id` from the manifest content,
  candidate releases verify their invariants and `sha256:` checksums, hex
  digests are strict, an inverse variance of 0 is a missing measurement, and
  release writers publish under a lock a crashed writer cannot leave behind.
- The HATS registry snapshot survives read-only community roots and
  discards malformed snapshots.
- `from xmatcher import qa_hats` always returns the function.
- `ray-union` no longer reads every partition on the driver for
  `scaled-positional-errors`/`error-ellipse` (the radius caps every pair). With `target_epoch`
  it measures each partition's largest move as Ray tasks and widens only that
  partition's candidate cone, so one fast or corrupt row cannot widen every
  chunk.
- `ray-union` reads around each partition as far as that partition's own cell
  reaches. The largest cell of any input set the reach of every chunk, so one
  coarse partition made each task read most of the sky, or exceed
  `--task-rows` whatever the tiling.
- `ray-union` and `ray-anchor` size each task from its row counts and column
  types instead of a fixed 64/96 bytes per row. Each task reserves a 2 GiB
  worker baseline plus its estimate, never clamped to a node, and a run whose
  largest task no worker or canfar-lab pool can hold stops before any task is
  submitted. A dense `ray-union` output block is split instead of failing.
- `ray-anchor` counts the anchor rows plus the largest survey against
  `--task-rows`, and its `--chunk-memory-gib` guard uses the column types.
- `ray-union` and `ray-anchor` check coordinates after epoch propagation: a
  non-finite anchor position stops the run; a survey row is dropped and
  counted.
- `ray-anchor` allocates output column names from one namespace, so an anchor
  column named like a survey column or a `<survey>_…` metadata column no
  longer duplicates it (the later one gets `_x`); a null or repeated anchor id
  stops the task.
- `ray-union` and `ray-anchor` check the cluster (Ray installed, cluster
  alive, token present) before mirroring, and join it and run the preflight
  before planning. `ray-union` without Ray names the `ray` extra.
- Ray drivers cancel their pending tasks when they fail. A malformed
  canfar-lab `cluster.json` or a failing stall diagnosis no longer ends a run,
  and `RAY_AUTH_TOKEN_PATH` is restored after connecting.
- HATS-native Ray matching preflights its input trees and sends each pixel
  task only the shards of a local right catalogue within its margin.
- `qa-hats` checks the access mode of every path of the tree, whatever
  `--sample-parts` says, and reports the exact count (`acl.n_violations`).
- The `qa-hats` Gaia colour locus moves Gaia to each row's epoch, keeps a star
  with one missing proper-motion component static, and no longer cuts bands
  or Gaia rows.
- `project-hats` over HTTP(S) reads the source properties before writing its
  resume state, and a resume refuses a remote tree whose partitions changed.
- `epoch_candidates` counts the reference rows without proper motion (either
  component null or NaN), keeps them static as documented, and warns once
  with the total.
- The release and PyPI jobs run only in `astroai/xmatcher`: a `v*` tag pushed
  to a fork no longer publishes a GitHub release or tries PyPI.
- A multi-catalogue chain with a scoring matcher (`auf`, `macauff`, and the
  `log_lr`, `reliability`, `ml_score`, `xgb_score` and diagnostics columns)
  no longer fails with a duplicate column at the third catalogue: like
  `sep_arcsec` and `p_match`, each pair column holds the latest step's value.
- An empty `auf`, `macauff`, `ml` or `xgb` match keeps its score column.
- `convert` reports invalid option values as `OptionError` (CLI exit 2).
- A catalogue dated row by row without motion, projected with `columns_N`
  and matched at a `target_epoch`, failed with a missing epoch column.
- A dense field could fill the disk or exceed the memory budget of a
  bounded-memory match unannounced: candidates beyond the free disk are an
  error, and beyond the budget a warning (an error under
  `fallback_policy="error"`).
- The bounded-memory path sizes its batches from the candidate pairs it counts
  instead of the product of both row counts, and reads only the sky zones
  within the radius: a sparse 20,000 × 20,000 match ran 1,600 batches, now 1.
  Batches count rows at their size in memory, not compressed on disk.
- A bounded-memory match with a `.hats` output deleted the files of an
  existing directory of that name; like every writer, it now refuses a directory
  that holds anything but a HATS tree.
- `polars>=1.41.1` is required: every match failed with the 1.40 that
  `xmatcher` allowed. CI now installs the wheel with its oldest allowed and its
  newest dependencies and runs the README quickstart
  (`scripts/quickstart.sh`).
- A published release directory has the permissions of the umask, so a group
  can read it (it was private to its writer), and its Parquet files are flushed
  to disk before it appears.
- Release writers check the provenance, metadata and mappings of every source
  before they start: a date in the provenance failed after all the matching.
  `radius_arcsec=3` and `3.0` give the same `release_id`.
- `verify_observation_release` and `verify_candidate_release` reject repeated or
  null IDs, impossible coordinates, unsorted candidate tables, missing or extra
  columns, wrong separations and photometry of unknown sources, and name what is
  wrong with a malformed manifest instead of raising `KeyError` or `TypeError`.
  An observation release with an impossible coordinate is not written, and a NaN
  coordinate counts as missing.
- `write_candidate_release` defaults to a 1 GiB `memory_budget_bytes` (it was
  64 MiB), and a failed release no longer promises a resume from work it
  deleted.
- A `.hats` match output records the first catalogue's epoch as
  `hats_coordinate_epoch`, also at a `target_epoch`: it keeps the catalogue
  positions.
- `match --nway` fits each catalogue's completeness by EM, as `nway_match`
  does, unless `--lr-counterpart-fraction` is given. The option defaulted to
  0.8, so the CLI always fixed it. A pairwise likelihood-ratio match still
  defaults to 0.8.
- A local HATS tree given as a path takes its position columns
  (`hats_col_ra`/`hats_col_dec`) and coordinate epoch (`hats_coordinate_epoch`)
  from its `hats.properties` when they are not given. Its epoch was ignored,
  so a dated tree matched at another `target_epoch` was taken to be at that
  epoch without a word; now a tree without motion columns warns, as any dated
  catalogue does. A declared epoch that is not a Julian year (`B1950`) is an
  error until `epoch_<n>` is given.
- `ray-union` and `ray-anchor` size their tasks from every partition's real
  row count, read from its Parquet footers on `vos:` roots as on local ones;
  they assumed `--hats-split-rows` rows for a partition whose footer they did
  not read. A footer that cannot be read is now an error naming the file,
  and an unlisted partition is checked from its footer, never read whole.
- A `ray-anchor` tree's `_metadata` and `_common_metadata` no longer carry one
  partition's dropped-row counts and writer record as if they described the
  tree; each partition keeps its own.
- `ray-union` and `ray-anchor` accept relative input and output paths on a
  cluster whose workers run in another directory: the driver resolves them.
- `ray-union` and `ray-anchor` report a missing coordinate, error or motion
  column, or `scaled-positional-errors`/`error-ellipse` without positional errors, before mirroring
  any input and without creating the output directory, naming the catalogue and
  the option. It was a traceback from the conversion or from a worker.
- `ray-union` with `pm_prior_magnitude_column` ignored the magnitude of every
  catalogue but the first when both had a column of that name. A name no
  catalogue has is an error.
- `RAY_ADDRESS=host:port` with nothing listening there fails within 10 s with
  the address and what to set. Ray retried it for minutes without a word.
- **Breaking:** `ray-anchor` and `ray-union` with a `target_epoch` keep every
  input column as catalogued. `ray-anchor` adds the anchor's position at the
  target epoch as `ra_epoch` and `dec_epoch`, and its tree declares the
  anchor's own epoch: it used to overwrite the anchor's coordinates, which left
  rows in the wrong HATS partition with a stale `_healpix_29`. `ray-union` has
  the moved position in `_union_ra` and `_union_dec`, and no longer records the
  first catalogue's epoch for catalogues of different epochs.
- `ray-union` tiles the rows outside the first catalogue's partitions by row
  count, up to a million rows each. It used the first catalogue's deepest order,
  so a small deep catalogue matched with a full-sky one wrote almost one file
  per row.
- `ray-union` keeps input columns named `_hub` and `_out`.
- `ray-anchor` at a `target_epoch` far from a catalogue's epoch no longer stops
  at the fastest stars: a source may move 12 arcsec a year, at least 300. The
  error for a larger move names no option that cannot be set.
- A `ray-union` or `ray-anchor` task that no worker can hold is reported with
  advice that can help: on machines smaller than the 2 GiB worker allowance,
  splitting the inputs is no longer suggested.
- `ray-union` and `ray-anchor` refuse an output named as a single file
  (`out.parquet`, `out.fits`) instead of making a directory of that name, and
  one that is an existing file.

### Changed

- `xmatcher.matchers` (2,290 lines, was 4,460) keeps `MatchSpec`, the
  pairwise engines and their filters. The epoch alignment (`align_to_epoch`
  and the columns it adds) is `xmatcher.alignment`; the `likelihood-ratio`, `ml`/`xgb`,
  `auf` and `macauff` scorers and the `prior_columns` Bayesian qualification
  are `xmatcher.scoring`; unit vectors, the exact cone search and per-row
  positional uncertainties are `xmatcher.positions`; the N-way association
  (`nway_associate`, `build_nway_frame`, `NWAY_BEST_COLUMN`,
  `NWAY_P_ANY_COLUMN`) is `xmatcher.nway`. Nothing is re-exported from
  `matchers`.
- **Breaking:** catalogue configuration and input resolution moved out of
  `CrossMatch` into `xmatcher.resolver.CatalogueResolver` (exported as
  `xmatcher.CatalogueResolver`); a `CrossMatch` holds one as `cm.catalogues`.
  `resolve_source`, `source_from_table_id`, `resolve_name`,
  `get_catalogue_config`, `find_catalogue_by_access_id`, `suggest`, `config`,
  `config_file`, `catalogues_config`, `archives_config`, `aliases_config`,
  `default_endpoint` and `auth_config` are the resolver's, with no aliases on
  `CrossMatch`: write `CatalogueResolver().resolve_source(...)` or
  `cm.catalogues.resolve_source(...)`. The registry's `cache:` block is
  `CatalogueResolver.cache_config()`. `CrossMatch(config_file=..., endpoint=...)`
  is unchanged, and `CrossMatch.close()` closes its resolver's sessions. The
  `sync`, `list`, `describe`, `discover`, `search`, `adopt`, `project-hats`,
  `export-hats`, `completion` and `doctor` commands load only a resolver.
- `docs/install.md` shows how to install the CPU build of PyTorch on Linux,
  where pip takes the CUDA one with more than 2 GB of NVIDIA packages.
- The package ships `py.typed`, so type checkers read its annotations. The
  source archive leaves out `docs/archive`, and the README's links also work on
  PyPI.
- `check_release.py --tag` requires `xmatcher.__version__`, a dated changelog
  section of that version and an empty `[Unreleased]`; it passed without them.
- **Breaking:** the release modules are the subpackage `xmatcher.releases`:
  `xmatcher.releases.observations`, `.candidates`, `.association` and
  `.release_io` (they were `xmatcher.observations` and so on). Their eleven
  names, such as `write_candidate_release` and `source_inventory`, are no
  longer exported from `xmatcher`: import them from their module.
  [docs/releases.md](docs/releases.md) says what each publishes.
- The release modules raise `ReleaseError` for invalid data or an invalid
  release, `ReleaseExistsError` for a path that exists and `OptionError` for a
  bad argument. All are `CrossMatchError`s, as `docs/api.md` promises for every
  xmatcher error; they raised a bare `ValueError` or `FileExistsError`, and
  both still catch them.
- **Breaking:** the release schemas are `xmatch.observations.release.v2` and
  `xmatch.candidates.release.v2` (0.7.3 wrote v1 of both). Readers of a v1
  manifest need these changes:
  - `write_observation_release` takes no `release_id`: like a candidate
    release's, it is derived from the content. Both use a content digest of
    each table, `xmatch.table.v1:<hex>`, defined in
    [docs/releases.md](docs/releases.md#release-identity), so the same inputs
    give the same ID with every Polars version, whatever the input files are
    called.
  - Observation sources have `<kind>_content` and no longer `name` or
    `<kind>_schema`; candidate `files` entries have `content`. Checksums are
    spelled `sha256:<hex>`.
  - Candidate manifests have no `score_semantics`. Separations are outside the
    ID; without a `target_epoch`, verification recomputes them.
- HATS works with hats 0.12 and later: the `hats`, `hats-ray` and `all`
  extras and the Pixi environment require `hats>=0.12`, with no upper bound.
  The HATS writer (`ray-union`, `ray-anchor`, `write_hats`, mirrored
  conversions) names the root properties file `hats.properties`, the HATS
  v1.0 name and the only one hats 0.12 reads. xmatcher's own readers still
  accept a legacy `properties`. Local conversions are cached as layout 4
  (`local4-`), so trees from earlier releases are converted again.
- **Breaking:** `engine="auto"` is the in-memory `fast` engine on every
  machine; STILTS runs only when asked for (`engine="stilts"`).
- **Breaking:** `match_method="likelihood-ratio"` and $N$-way association write `log_lr`
  (natural log of the likelihood ratio) instead of `likelihood-ratio`, which overflowed to
  `inf`; `likelihood-ratio` needs positional errors or `default_pos_error_arcsec` on both
  catalogues (it assumed 0.5″).
- **Breaking:** `match_method="ml"` needs scikit-learn ≥ 1.4 and `"xgb"` XGBoost
  ≥ 2, with no substitute model, and both require `ml_color_columns`; with
  fewer than 10 primaries the score is null (an error under
  `fallback_policy="error"`). Model files are versioned (matcher, features,
  radius, xmatcher version), written atomically, and refused for another
  matcher or feature list.
- **Breaking:** `extra_distance_columns` is rejected with the scoring matchers
  (`likelihood-ratio`, `ml`, `xgb`, `auf`, `macauff`), which rank by their score.
- **Breaking:** `MatchRequest.from_params` rejects unknown keywords
  (`UnknownOptionError`, also a `TypeError`); invalid option values raise
  `OptionError` (also a `ValueError`). Both are `CrossMatchError`s.
- **Breaking:** the HATS QA module is `xmatcher.hats_qa` (the function is
  still `xmatcher.qa_hats`); its cone report key is `cone_search`.
- cdshealpix is a core dependency (it was in the `hats`, `hats-ray`, `ray`
  and `all` extras); `engine="ray"` no longer falls back without it.
- A bounded-memory match interrupted with `scratch_dir` keeps its work there
  for a resume instead of deleting it.
- `ray-union` tasks search with torchsky's sky index instead of SciPy
  `cKDTree`, run one per worker process (`max_calls=1`), and record wall
  time, peak memory and pool sizes under `task_stats` in `resume.state`; the
  run's summary (rows by `_src_cats`, matched rows, ambiguous centre rows) is
  under `qa`. Older union runs restart instead of resuming.
- **Breaking:** `ray-union` writes one row per source and combination of its
  counterparts, the rows of `union_match(..., matches="all")`. It also wrote
  every partial combination: a source seen once in each of 6 surveys took 31
  rows (`1+2`, `1+3`, `1+2+3`, …), now 1.
- **Breaking:** `ray-union` of three or more catalogues writes one separation
  per later catalogue (`sep_arcsec_2`, `sep_arcsec_3`, …), as the in-memory
  union does, in place of the closest one. A separation is null, not NaN, where
  the row has no member of the catalogue.
- `ray-union` and `ray-anchor` planning reads Parquet footers concurrently and
  computes cell geometry once per order.
- Union, anchor and HATS-native Ray tasks limit PyTorch to one thread, and
  the `ray` engine splits pixels with more than 200k left rows into several
  tasks.
- **Breaking:** `qa_hats(err_cols=...)` (`--err-columns`) names photometric
  error columns only; positional errors come from the RA/Dec error pairs or a
  positional `column_kinds` entry.
- **Breaking:** the staged repairs (`repair_string_photometry_tree`,
  `deduplicate_hats_tree`) write only `hats.properties`, no legacy
  `properties` copy.
- One HATS metadata writer, `hats_properties.write_hats_metadata`, writes the
  properties, partition info and Parquet metadata of every tree (`ray-union`,
  `ray-anchor`, repair, `convert`, mirrors); it refuses duplicate or missing
  partitions, footer row-count mismatches and mixed schemas.
- **Breaking:** the CLI is the package `xmatcher.cli` (`xmatcher.cli.match`,
  `.catalogues`, `.hats`, `.doctor`, `.plan`, `.completion`).
- **Breaking:** exit statuses are 0 success, 1 failure, 2 usage error and
  130 interrupted; `qa-hats`, `qa-match` and `doctor` exit 0 on pass or warn,
  1 on fail and 2 when they cannot run. A configuration that cannot be
  loaded, a `qa-match` input that is not a match result, and library
  `OptionError`/`UnknownOptionError` now exit 2 (they exited 1).
- `discover` on an unconfigured public endpoint uses the credentials `adopt`
  uses.
- **Breaking:** option combinations no path runs raise `OptionError` (CLI
  exit 2) instead of `CrossMatchError` (exit 1): capability gaps, `nway` with
  `post_match_filter`, the `ray-anchor`/`ray-union` output checks,
  `anchor_partitions` without `ray-anchor`, a `union_match` join other than a
  full outer join, and `columns_N` on HATS inputs.
- **Breaking:** one epoch alignment (`xmatcher.alignment.align_to_epoch`) for every
  path, so every engine moves the same rows the same way. A dated catalogue
  without motion away from the target epoch keeps its positions with a
  warning (an error under `fallback_policy="error"`, or for `scaled-positional-errors`); rows
  without their own epoch take the catalogue's; a catalogue that declares
  neither an epoch nor motion is taken to be at the target epoch.
- **Breaking:** `union_match` no longer runs `ray-anchor`; use
  `anchor_match`.
- **Breaking:** `ray_union_match`, `ray_anchor_match`, `build_union_plan`
  and `build_anchor_plan` take no `hats_split_rows`: partition sizes come from
  the input trees, and row counts from their footers. The Ray sizing errors
  name re-tiling the input (`convert --hats-split-rows`) instead of a match
  option that had no effect on them.
- The bounded-memory path accepts `pm_prior` and astrometric-covariance
  `scaled-positional-errors`; a memory budget on HATS or remote inputs follows
  `fallback_policy`; `likelihood-ratio` with three or more catalogues at a `target_epoch`
  runs the aligned N-way association; `match --plan` reports the same
  `ray-union` and N-way routes the match takes.
- `qa-hats` moves Gaia positions and converts epochs with the matcher's
  functions (`propagate_proper_motion`, `epoch_to_jyear`), so its checks
  validate the positions a match uses.
- Observation releases hash each source ID once, read each source once, and
  check inventory uniqueness with hash-partitioned Arrow spill files instead
  of SQLite: a 3-band release of 1M rows takes about 8 s instead of 16 s.
  Candidate releases write each source inventory once.
- Association components are built from Polars columns with
  `scipy.sparse.csgraph.connected_components` instead of a Python
  union-find: at 1M edges, construction takes about 4 s instead of 16 s and
  a delta release 8 s instead of 24 s. Component, delta and equivalence IDs
  and release bytes are unchanged (pinned by `tests/test_release_pins.py`).
  Member uniqueness and the one-to-one equivalence checks run in bounded
  memory (spill files past 2M keys).

### Removed

- **Breaking:** the HATS repair functions (`repair_string_photometry_tree`,
  `deduplicate_hats_tree`, `fix_acl_public`, `upgrade_hats_metadata_additive`,
  `repair_partitions_surgical`, `verify_and_swap_staged_tree`) are no longer
  part of the package: they maintain the shared CANFAR trees and live in
  `scripts/canfar/repair_hats.py`, beside the script that runs them.
- **Breaking:** `xmatcher.QAConfig` is no longer exported (`qa_hats` takes the
  same settings as arguments); `xmatcher.GaiaChecks` is.
- The `zone` engine and the `batch_size` option.
- `nway_match(chunk_size=...)`, which was ignored.
- `xmatcher.bayes.compute_nway_bayes_factor`, `compute_nway_p_match` and the
  KDE helpers (the $N$-way association is `nway_match`).
- `astro_utils.sky_extent_from_frame`.
- LightGBM from the `ml` extra.
- The `vos` command-line backend of `vos:` roots: vostools installs no `vos`
  command, so only the python `vos` client (`pip install vos`) was ever used.
- `matchers._apply_proper_motion`, `_apply_pm_drift_prior`,
  `_missing_motion` and `_stilts_unsupported`, `out_of_core._align_epoch` and
  `_has_errors`: `align_to_epoch` and the capability table replace them.
- **Breaking:** the other CLI spellings: `--radius`, `--match_method`,
  `--max-error`, `--join` (and its values, including `all`), `--matches`,
  `--filter-expr`, `--ra1`/`--dec1`/`--ra2`/`--dec2`/`--id1`/`--id2`,
  `--side N`, `--side1`/`--side2`, `--catalogue-option N KEY=VALUE`,
  `--ra`/`--dec`/`--radius-deg`, `--lr-color-column`, `--lr-q`,
  `--macauff-flux-cols`, `--max-tuples`, the `--lr-magnitude-column A,B`
  list, `--hats-threshold` (match, sync, project-hats), convert
  `--hats-max-rows`, `--min-free-gb`, sync `--threads` and
  `--rate-limit-rps`; and abbreviated long options. `docs/cli.md` lists the
  one spelling of each.

## [0.7.3] — 2026-12-11

### Added

- `find="unique"` (CLI `--matches unique`): a one-to-one pairwise match. The
  admitted pairs are taken in the order `find="best"` ranks them, and a pair
  is kept only when neither source is already taken, so a source of the second
  catalogue is no longer the counterpart of several primaries. A primary whose
  best counterpart went to a better pair takes its best free one, so the result
  holds every `find="mutual"` pair and those fallbacks. Works with every
  pairwise matcher and engine and gives the same pairs on each
  (`engine="stilts"` supplies the admitted pairs); the partitioned native HATS
  path assigns once over all pixels. The $N$-way association, `ray-union`,
  `ray-anchor` and the bounded-memory path reject it, the $N$-way association
  before it starts.
- `find="mutual"` (CLI `--matches mutual`): only the pairs that are the best
  match of both their sources, as STILTS `tmatch2 find=best` (TOPCAT's
  symmetric best match) keeps them. A source whose best counterpart prefers
  another source stays unmatched, so it is a subset of `find="unique"`. Same
  ranks, engines, HATS pixel path and restrictions as `find="unique"`.
- `pairwise_epochs=True` (CLI `--pairwise-epochs`): instead of moving both
  catalogues to one `target_epoch`, the catalogue with proper motions is
  compared with each row of the other at that row's own epoch, so a
  single-epoch survey observed over several years (2MASS, 1997-2001) is
  matched where each star was on the night it was observed. Candidates are
  searched around a reference epoch with each row's radius widened by how far
  it can move, then every pair is tested at its own epoch. `matcher="sky"`,
  every `find` mode and in-memory engine; two catalogues only. Rows of the
  dated catalogue without a date take its catalogue `epoch`.
- Annual parallax: a catalogue declared `observer="earth"` (positions seen
  from the Earth on the night of observation) is compared, in pairwise-epoch
  matching, with the moving star's direction from the Earth on that date
  (ERFA `epv00` ephemeris). A nearby star otherwise stays off by up to its
  parallax, 0.77" for Proxima Centauri. It applies only with `pairwise_epochs`.
- `epoch_unit` (`"jyear"`, `"jd"` or `"mjd"`) says what a catalogue's
  `epoch_column` holds; JD and MJD columns are converted to Julian years
  everywhere epochs are read. Per-side keyword `epoch_unit_<n>`, YAML
  `epoch_unit`, CLI `--catalogue-option N epoch_unit=jd`.
- The registry's `twomass_psc_hats` entry (2MASS from LSDB) dates each row
  (`jdate`, a Julian Date) and declares `observer: earth`, and keeps `jdate` in
  its default projection; naming `epoch_column="jdate"` keeps the unit. A
  target-epoch match still takes a catalogue without motion columns at its nominal epoch (2MASS at J2000.0
  is unchanged); `pm_prior` now counts each 2MASS row's drift from its own
  date.
- `fill_missing_motion(frame, companion)` copies proper motions (and
  parallax) from a companion table into the rows that lack them, for example
  from Gaia DR4's non-single-star tables into `gaia_source`, where sources
  with an acceleration solution have no motion.
- `xmatcher qa-hats` (and `xmatcher.qa_hats`, `QAConfig`) checks a local HATS
  v0 or v1.0 catalogue in bounded memory, in six layers: structure,
  coordinates and HEALPix indices, identifier uniqueness, astrometry and
  epochs, photometry, and usability and access permissions. It writes
  `qa_report.json` and `QA_REPORT.md` with a PASS, WARN or FAIL verdict per
  layer and exits 1 on a failure. See the [CLI reference](docs/cli.md#xmatcher-qa-hats).
- `xmatcher.repair_hats` repairs HATS trees by staging and verifying them:
  string-typed photometry rebuilt as numbers (J-PLUS, J-PAS), identifier
  deduplication, additive public permissions, additive HATS v1.0
  `hats.properties` metadata, in-place rewrites of only the partitions with a
  wrong `_healpix_29` or duplicate identifiers, and a swap of a staged tree
  into place only after `qa_hats` passes. `scripts/canfar/repair_upstream_hats.py`
  applies them to the shared CANFAR trees, as a dry run by default.
- Registry entries for Gaia DR4 on LSDB (HATS v1.0, J2017.5): `gaia_dr4`
  (`gaia_source`, with `ref_epoch`, motions and errors), `gaia_dr4_all_source`,
  `gaia_dr4_xp`, `gaia_dr4_rvs` and `gaia_dr4_dr3_neighbourhood`.
- `xmatcher sync --output-dir DIR` mirrors one remote HATS catalogue straight
  into `DIR`, with `.part` downloads and resume, and HATS v1.0 trees
  (`hats.properties`) are mirrored and resumed like v0 ones.
- The Ray engines (`ray`, `ray-union`, `ray-anchor`, and the Ray path of the
  native HATS matcher) join the CANFAR Ray cluster that canfar-lab manages when
  `RAY_ADDRESS` is unset. They read the head from `CANFAR_RAY_JOBS_ADDRESS` or
  the active cluster's `~/.canfar/lab/ray/clusters/<name>/head.json` and
  connect with Ray Client on port 10001. A cluster whose manager heartbeat is
  stale is reported as stopped. See [Running on a Ray cluster](docs/ray-cluster.md).
- The Ray token file is passed to Ray explicitly (`RAY_AUTH_TOKEN_PATH`,
  default `~/.ray/auth_token`). A missing token stops the run before
  connecting. A refused token, or a cluster that runs another Ray or Python,
  is reported as such.
- The driver's `xmatcher` package ships to every node as a Ray `py_modules`
  package. `XMATCHER_RAY_RUNTIME_ENV` (JSON, or `@file`) gives the Ray
  runtime_env that provides the other libraries (`py_executable`, `uv`,
  `pip`, ...) when the worker image does not.
- A preflight on every worker node refuses a worker whose Python minor
  version, xmatcher source or library versions differ from the driver's, and
  an input or output directory that the workers and the driver do not share.
  Every task repeats the software check, so workers added by the autoscaler
  are checked too.
- Ray engines keep at most `XMATCHER_RAY_MAX_IN_FLIGHT` (default 64) tasks
  submitted and unfinished. When no task finishes for
  `XMATCHER_RAY_STALL_SECONDS` (default 900), the driver logs whether the
  tasks are infeasible, waiting for the autoscaler, or just long. When the
  canfar-lab autoscaler keeps failing to start a worker, it quotes the
  autoscaler's last launch error. Nothing is cancelled.
- `ray-union` and `ray-anchor` record the writing xmatcher (version, source
  digest, Ray version) in `resume.state`, and `ray-anchor` also records it in
  partition footers (`xmatcher_writer`). Resuming an output from another
  xmatcher source logs a warning.

### Changed

- Epochs outside 1000-3000 as Julian years are an error wherever epochs are
  read: they come from a Julian Date or MJD column without `epoch_unit` (the
  error names the unit to set) or from placeholders for unknown epochs (`0`,
  `-999`), and used to move rows by millennia.
- Rows of a catalogue with proper-motion columns that have no motion are no
  longer moved to the target epoch silently: their count is logged, as a
  warning, or as information when `pm_prior` covers them.
- `pm_prior` also gives the drift uncertainty to those rows (it used to apply
  only to catalogues without proper-motion columns). Target-epoch `skyerr`
  with `pm_prior` now keeps such rows at their catalogue position with the
  drift in their errors instead of rejecting the whole catalogue; without
  `pm_prior` the error says how many rows lack motion and how to supply it.
- Ray is pinned to `ray[default]==2.61.0`, the version of the CANFAR cluster
  images, in the Pixi environment and the `ray`, `hats-ray` and `all` extras.
- A Ray cluster named by `RAY_ADDRESS` that cannot be joined (unreachable,
  Ray version mismatch, authentication) is an error for every Ray engine,
  whatever `--fallback-policy` says. `warn` now only lets a run continue on one
  machine when a private local cluster cannot start.
- HATS readers prefer `hats.properties` (HATS v1.0) to a legacy `properties`
  file when a tree carries both.
- A local HATS tree whose `sync.json` lacks `fetched_at` (a `sync --output-dir`
  that did not finish) is refused by every reader, with a message to rerun the
  sync.
- `sync --output-dir` refuses a directory that holds another catalogue's (or
  another release's) mirror unless `--force` is given.
- `ray-anchor` resume fingerprints include the motion halo, so outputs started
  by an earlier version are recomputed.
- Ray union tasks reserve `--chunk-memory-gb` of Ray memory, capped like
  `ray-anchor` reservations. Both caps now count only nodes with CPUs, so a
  head started with `--num-cpus=0` no longer sets them.
- A `vos:` union output is staged under the cache root, where Ray workers can
  write it, and the staging copy is removed after the upload.

### Fixed

- `ray-union` trees record the target epoch in `hats_epoch` when positions were
  propagated, instead of the hub catalogue's epoch.
- `ray-anchor` fails when an anchor partition has no output the driver can see,
  or when an output holds a different number of rows than its anchor partition,
  instead of publishing a smaller (or empty) catalogue.
- `ray-union` assembly fails if the output holds a different number of rows than
  its chunks.
- Ray writers flush every file before renaming it into place, and resume checks
  each finished file's Parquet footer rather than its existence, so a node crash
  cannot leave a truncated resume point.
- `ray-union` and `ray-anchor` hold an exclusive lock on their output directory,
  and remove temporary files a killed run left behind.
- A failed `ray.init` shuts down the half-started cluster.
- `ray-anchor` keeps each partition's dropped survey-row counts in its Parquet
  footer, so `xmatcher_invalid_survey_rows` stays complete after a crash, and a
  resumed run no longer reschedules empty anchor partitions.
- `ray-anchor` `pm_warn` uses the epochs the positions are at after
  propagation, and the anchor's partition inventory is validated like a union
  input's.
- Remote `ray-anchor` survey reads decode only the planned columns.
- Remote union inputs with empty placeholder partitions outside the declared
  inventory are accepted, as local ones are.
- Sync resume adopts an unrecorded partition when the listing gives its byte
  size, or, for a size-less listing, only when the interrupted sync was fetching
  the same tree generation (now recorded in `sync.json`). A crash followed by an
  upstream update no longer records an older release's partition as current.
- The source archive ships `scripts/canfar/`, which `tests/test_repair_hats.py`
  needs.
- `_metadata` and `_common_metadata` are written atomically.

## [0.7.2] — 2026-12-01

### Changed

- The package requires Python 3.12 or later (was 3.13) and supports Python
  3.14. The `py312` and `py314` Pixi environments and CI jobs run the release
  gate on Python 3.12 and 3.14; the default environment stays on Python 3.13.
- The `hats`, `hats-ray` and `all` extras require hats below 0.12. hats 0.12
  reads only a `hats.properties` file, so it cannot open catalogues that carry
  `properties`, as xmatcher's writer and earlier hats releases produce them.

### Fixed

- HATS inputs respect ID joins and per-catalogue astrometric overrides. Empty and
  spatially disjoint inner matches keep their column schemas. RING inputs use
  the global HATS path when paired with a flat table.
- Local HATS unions use the sequential path by default. Sequential unions
  require a full-outer row selection, and proper motions are applied once per
  source in a positional chain. Sequential ID joins use each catalogue's key.
- Pairwise and spill matching preserve right-side measurement columns when
  a column name already contains the join suffix.
- Replacing a local HATS output replaces its partition tree, including old
  pixels that the new result does not cover.
- Ray unions validate input partitions (footer row counts against `hats_nrows`
  for local trees, the partition inventory for remote ones), fail if the
  combination cap would omit an eligible detection, and compute the output
  HEALPix index from the joined position. Resumed Ray runs and local projections
  detect changes to individual input Parquet files (local files by size and
  modification time, remote files by content hash).

### Performance

- Native HATS pixel tasks share the right-hand input or partition index and
  read the sample schema from its footer.
- Ray union writes chunks and assembles HATS partitions in bounded batches.
  Secondary-only tasks reuse candidate trees and checkpoint zero-row results.

### Removed

- Site-specific ops scripts and docs for shared-platform sessions (env helpers,
  Ray job wrappers, smoke/headless runners, scaling report). Community HATS
  reuse is configured only via `XMATCHER_COMMUNITY_ROOTS` / `local_paths`; the
  library no longer hard-codes a site release root.

## [0.7.1] — 2026-11-25

### Added

- Astronomy-oriented CLI aliases for the match radius, counterpart method,
  match and output-row selection, catalogue settings and remote cone search.
  The help names the units of positional and photometric options and groups
  storage controls below the science options. Existing option spellings are
  also accepted.
- Observation mappings now support nJy, calibrated linear native units,
  variance and inverse variance, numeric missing sentinels, and per-band
  characters in native status flags.

- `ray-anchor`: `--anchor-partitions ORDER/PIX,…` (`anchor_partitions=`)
  restricts a run to a subset of anchor partitions (pilots); the output
  `properties` name the subset (`xmatcher_anchor_partitions`). Each task
  records wall time, peak RSS and per-survey candidate partitions, rows read,
  invalid rows, matched rows and read/match seconds (`task_stats` in
  `resume.state`, one `-v` log line per task). Ray tasks run with
  `max_calls=1`, and partition row estimates are read lazily for the
  partitions a plan selects instead of every partition of every input.
- `ray-anchor`: each Ray task reserves `memory` from a per-task peak estimate
  (`--task-memory-scale`, default 1.0, capped at 90% of the largest node; `0`
  disables), reads its partition files with `--read-threads` (default 8)
  threads in partition order, and skips epoch propagation for surveys
  without proper-motion metadata (no copies of their coordinates). Task stats
  record `memory_estimate_gib`.

- Read-only community roots (`cache.community_roots` or
  `XMATCHER_COMMUNITY_ROOTS`). A remote HATS catalogue whose
  `access_identifier` and version directory match a `sync.json` record under a
  community root is read there in place, keeping the
  catalogue entry's metadata, after verification (properties, partition index,
  complete sync record, pinned `hats_nrows`/`obs_collection`/coordinate
  columns); otherwise the writable cache is used. The record index is cached
  under `<cache>/registry/community_index.json` with a TTL and an mtime
  signature. `xmatcher sync` reports such catalogues as served in place.
- Catalogue keys `local_paths` (equivalent read-only copies without a sync
  record, same verification), `hats_nrows` and `obs_collection` (pins). An
  unset environment variable in `access_identifier` falls back to the first
  `local_paths` entry.
- Bundled entries for the community trees without an alias:
  `sdss_dr16_photoprimary`, `ps1_otmo`, `vhs_dr7`, `ls_dr11_sweep`,
  `des_y6_gold`, `delve_dr3_gold`, `uhs_dr3`, `ukidss_dr11_las`,
  `ukidss_dr11_gcs`, `viking_dr5`, `vvvx_dr1`, `vmc_dr7`, `galex_guvcat_ais`,
  `splus_dr4_dual`, `jplus_dr3`, `jpas_e2dr` (string-typed magnitudes, marked
  unusable as is), `pristine_dr2`, `catwise2020_catalog`,
  `hsc_pdr3_forced_{g,r,i,z,y}` and `euclid_dr1_mer_wide`, each with
  `default_columns` and the column contract read from the tree.
  `gaia_lsdb_hats`, `allwise_hats`, `skymapper_dr4_hats` and `gaia_xp_hats`
  list their community copies in `local_paths`.
- `xmatcher adopt hats <path-or-url>` drafts a catalogue entry from a HATS
  tree's properties and schema (`--dry-run` prints it with `# unverified:`
  notes).
- `xmatcher.ReadOnlyRootError`: every write path (sync, replication, registry
  snapshot, community index, `assert_headroom`, storage writes, ray-union /
  ray-anchor / project-hats outputs) refuses a path inside a configured
  read-only community root.

### Changed

- `cache.replica_roots` names the writable replica roots; `cache.roots` keeps
  working with the same meaning. A cache or replica root inside a read-only
  root is a configuration error.
- `ray-anchor` sizes each anchor partition's candidate cone from that
  partition alone (its centre-to-boundary radius + match radius + a motion
  halo of 600″ when `target_epoch` is set) and selects survey partitions by
  overlap with their own cells. Previously the cone was 2 × (radius + the
  largest partition diagonal of any input), so one order-0 survey partition
  made every task read the whole sky and planning abort at the default
  `--task-rows`. The resume fingerprint is unchanged.
- `ray-anchor` drops survey rows with non-finite coordinates or `|dec| > 90`
  instead of aborting, and records the count per survey as
  `xmatcher_invalid_survey_rows` in the output `properties` (per partition in
  `resume.state`). Invalid anchor rows still abort.
- Storage defaults are the same on every platform. Mirrors go into
  `~/.cache/xmatcher` unless a cache root is configured. Bare output paths
  are relative to the working directory unless `XMATCHER_OUTPUT_ROOT` is set.
  Shared catalogue reuse uses configured `community_roots` / `local_paths`.

### Removed

- The `zone` extra. It only installed `cdshealpix`, which `engine="zone"` no
  longer uses (it runs on torchsky's zone index since 0.7.0). Install
  `xmatcher[hats]` or `xmatcher[ray]` when you need `cdshealpix`; pip ignores
  the unknown extra in an old `xmatcher[zone]` command with a warning.
- Removed a machine-specific test launcher and moved remaining verification
  outputs to scratch or writable project storage.

### Fixed

- The source distribution includes the workflow and release notes read by
  its release checks.
- HATS partitions stored as `Npix=N/` directories of files (Euclid DR1 MER)
  get their footer row counts summed instead of falling back to the
  `hats_threshold` placeholder.
- `allwise_hats` no longer wires `pmra`/`pmdec` as motion columns (they stay
  in the projection): the AllWISE motion fit is not astrometry, and
  `--target-epoch` propagation by it moved a source by 1630" in the
  Gaia-master pilot (the halo check aborted the run).
- `twomass_psc_hats` named the declination column `dec`; the LSDB tree (and
  its community copy) calls it `decl`.
- `skymapper_dr4_hats` positional errors (`e_raj2000`/`e_dej2000`) are in mas,
  not arcsec.
- HATS trees written by xmatcher (TAP mirrors, local conversions) put every
  row of a frame below the partition threshold into order-0 pixel 0, whatever
  its position. Rows now start from the twelve order-0 base cells, so each
  partition holds only the rows it covers. TAP mirrors built with the old
  layout are rebuilt from their cached pages on the next sync, and local
  conversions are redone (new `local2-` cache directory).
- An in-memory union (`--union`, `join_type="1or2"`/`"all2"`/`"2not1"`,
  `crossmatch_multi`, `union_match`) written to `.hats` failed when a source
  appeared only in a later catalogue, whose first-catalogue position is null.
  The HATS output now carries `_union_ra`/`_union_dec`, the first non-null
  position per row (as `ray-union` writes), and is partitioned on them.
  `write_frame` takes the other catalogues' columns as `fallback_positions`.
  Inner and left joins keep their schema, an existing `_union_ra`/`_union_dec`
  is kept, and a local HATS input's position columns come from its
  properties instead of defaulting to `ra`/`dec`.
- `crossmatch_multi` and `union_match` with a HATS first catalogue and a later
  HATS catalogue matched the later one against catalogue 1 re-read from disk,
  not against the accumulated result, and failed; `_src_cats` also read the
  wrong position columns for a HATS first catalogue.
- `engine="auto"` with STILTS installed sent requests STILTS cannot run
  (`lr`, `ml`, `xgb`, `auf`, `macauff`, `skyellipse`, target-epoch `skyerr`,
  extra distance columns, priors, probabilistic scoring, `filter_expr`) to
  STILTS, which then warned or, under `fallback_policy="error"`, raised. `auto`
  now chooses `fast` for them; an explicit `engine="stilts"` still refuses.
- `engine="astropy"` ignored `extra_distance_cols`; it now ranks candidates
  by them as `fast` does.
- Stale messages: the Ray engine's cdshealpix fallback named scipy's cKDTree
  (it runs `fast`), the `zone` engine logged "HEALPix pixellated", the
  `--batch-size` help described pixel batches no engine uses, and the
  `MatchSpec` comments for `batch_size` and `filter_expr` were out of date.

### Documentation

- The README is a short front page (overview, installation, quickstart,
  engines, guide index); installation moves to `docs/install.md`.
- Every guide and reference page was checked against the 0.7.0 code and
  corrected: engine selection (`auto` prefers STILTS when installed), likelihood
  ratio reliability, `skyellipse` offsets, epoch propagation, the Bayesian
  `p_match` width, `radius_arcsec` as a ceiling for every matcher, name
  resolution order, `ray-anchor` column names, and `api.md` signatures and
  association record fields. `xmatcher.convert.convert` is now documented.
- Formulas live in `docs/algorithms.md` only; repeated tables and explanations
  elsewhere point to it, to `docs/hats-sources.md` or to the CLI and API
  references.

## [0.7.0] — 2026-11-22

The `v0.7.0` tag is the GitHub release. See the
[release notes](docs/archive/release-0.7.0.md).

torchsky becomes xmatcher's matching engine, a converter between FITS,
Parquet, HATS and CSV is added, and a release audit of correctness, HATS
conformance, remote acquisition, the Ray engines and the collaborator install
path is folded in. Every audit fix below has a regression test that fails
without it. Requires torchsky 0.6.0 (released first).

### Added

- `xmatcher export-hats` and `xmatcher.export_hats` / `xmatcher.scan_hats`:
  flatten a local or synced HATS tree to a single `.parquet` or `.fits` file.
  Parquet uses a Polars scan over Npix partitions and a streaming sink; FITS
  is streamed by the `convert` writer. `_healpix_29` is dropped unless
  `--keep-healpix29` / `keep_healpix29=True`.
- `xmatcher convert` / `xmatcher.convert.convert`: converts catalogues between
  FITS, Parquet, HATS and CSV in every direction, streaming in bounded memory.
  - HATS outputs take three passes (count per cell, spill to partitions,
    sorted write). They carry `_healpix_29`, pass `hats` strict validation
    and read as plain Parquet datasets.
  - FITS outputs are standard binary tables written in one pass: `TZERO` for
    unsigned and `int8` columns, repeat counts for vectors, and `TNULL` for
    integer nulls.
  - Reading a HATS tree streams its partitions in (order, pixel) order.
- N-way association with photometric terms (torchsky `associate_many`):
  - `matcher="lr"` with three or more catalogues (`crossmatch_multi`, CLI
    `xmatcher match A B C --matcher lr`) is one N-way association instead of
    a chain of pairwise matches against an accumulated position (which failed
    with a duplicate `lr` column). Each primary row's hypotheses combine one
    gated counterpart or none per catalogue; `lr_q` is every secondary's
    completeness. `find="best"` (default) keeps each primary's MAP
    hypothesis, `join_type="all1"` adds primaries without one; other join
    types, `filter_expr`, `extra_distance_cols`, `prior_columns` and
    `probabilistic` are rejected.
  - Photometric terms as for two catalogues: `lr_magnitude_column` for every
    secondary, or per catalogue `lr_magnitude_column_<n>` (CLI: a
    comma-separated `--lr-magnitude-column W1mag,Jmag`, or
    `--side N lr_magnitude_column=COL`). New `lr_color_column` (CLI
    `--lr-color-column`) makes the term the colour secondary − primary
    (e.g. W1 − G), for two or more catalogues.
  - On an injected three-catalogue field (one background source per gate),
    magnitude or colour terms raise the fraction of correct MAP triples by
    over 8 points (tested), the direction of torchsky's own result.
  - New CLI option `--side N KEY=VALUE` sets per-catalogue overrides for any
    catalogue, not only 1 and 2.
- Output columns of N-way results (`nway_match`, and `matcher="lr"` with
  three or more catalogues), after every catalogue's columns (absent members
  null): `sep_arcsec_<k>` (separation of catalogue `k`'s member from the
  primary), `p_match` / `reliability` (the hypothesis posterior), `lr`
  (likelihood ratio against "no counterpart", the pairwise `lr` with two
  catalogues), `p_any` (the primary has any counterpart) and `nway_best`
  (the primary's MAP hypothesis).

### Changed (behaviour)

- **torchsky (>=0.6.0) and torchfits (>=1.3.3) are core dependencies.**
  - The `torchsky` and `torchfits` extras are gone. The default Pixi
    environment carries the torchsky wheel from PyPI with conda-forge CPU
    PyTorch, and CI runs every torchsky path there.
  - Python 3.11 support (proposed for this release) is dropped: torchsky
    requires Python 3.12 or later.
  - An installed torchsky older than 0.6.0 is refused with an upgrade
    message.
- `engine="fast"` (the default in-memory engine) finds candidates with
  torchsky's exact zone index (`SkyIndex`, `match_within`, `match_nearest`)
  instead of scipy's cKDTree. Separations are exact great-circle arcs, ties
  go to the lowest right row by construction, and the matcher filters and
  rankings are unchanged; every engine-parity test passes as before.
- `engine="zone"` runs the same exact torchsky search as `fast`: torchsky's
  declination-zone index is the HEALPix-shard algorithm it approximated, so it
  no longer needs `cdshealpix` and never falls back. The Ray pixel tasks and
  `ray-anchor` (best, second nearest and `n_within` under one inclusive radius
  rule) find candidates with torchsky as well; no local engine uses scipy's
  cKDTree.
- Proper-motion and space-motion propagation, and HATS margin and pruning
  coverings, use torchsky only. The Astropy and cdshealpix fallbacks for a
  missing torchsky are gone; Astropy remains the tests' oracle (agreement to
  0.05 mas for proper motion near the poles and 0.2 mas for Barnard's star).
- `nway_match` is computed by `torchsky.catalogs.associate_many` (nway-style)
  instead of the cartesian product of candidates scored with an isotropic
  Budavári & Szalay factor under equal prior odds:
  - Rows are every hypothesis with at least one counterpart, partial ones
    included (one catalogue absent), not only full N-tuples; `find="best"`
    keeps the MAP hypothesis. `p_match` is the hypothesis posterior over all
    of the primary's hypotheses ("no counterpart" included), with
    completeness (`lr_q`, or fitted by EM) and background density.
  - Full position covariances (error correlation, propagated epoch
    covariance) replace the isotropic effective sigma.
  - `prior_columns` become pair-colour likelihood ratios learnt by EM
    instead of the midpoint-KDE heuristic.
  - `max_tuples_per_source` is the exact-enumeration budget: larger
    primaries are enumerated best-first with a certified bound on the
    omitted posterior mass instead of being truncated. `chunk_size` is
    ignored and `engine="ray"` runs in process (with a warning).
  - Every catalogue needs positional errors, also when nothing matches.
- `matcher="lr"` is computed by `torchsky.catalogs.associate`. The likelihood
  ratio is the same Sutherland & Saunders form, now with these changes:
  - q(m) is learnt by EM from the posteriors, not by background subtraction.
  - `reliability` is the Bayesian posterior `Q LR / ((1 - Q) + Q ΣLR)`, with
    `lr_q` as the prior completeness. The old formula `LR / (ΣLR + 1 - Q)`
    normalised q(m) to 1 instead of Q.
  - Candidates pass a χ² gate (p = 1e-4) as well as the `radius_arcsec` ceiling.
  - In crowded fields a right row is the counterpart of at most one left row.
- The dev environment is pinned to Python 3.13 again and the lock refreshed on
  both platforms (polars 2.1, numpy 2.5, pyarrow 26, ray 2.60, hats 0.11.2);
  macOS 14+ is required, as torchfits publishes no older macOS wheels.

- `radius_arcsec` is the hard separation ceiling for `skyellipse` on every
  engine (fast, zone, astropy, ray, ray-union), as it already was for
  `skyerr`; positional errors can only narrow a match. `ray-union` previously
  used the radius as a floor for both error matchers.
- Ray engines join `RAY_ADDRESS` when it is set and otherwise start a private
  local cluster; they no longer attach to whatever cluster another process
  on the host started.
- `fof_match` keeps each non-float column's first value with its original
  dtype (integer IDs are no longer averaged), averages float columns
  ignoring NaN, and averages RA/Dec as unit vectors.
- HATS collection roots (remote and local downloads) resolve to the tree
  named by `hats_primary_table_url`; time-versioned collections (TNS, VSX)
  follow their newest tree.
- Server-side TAP self-joins and CDS XMatch return the shared schema
  (`sep_arcsec`, `_2` suffix on right-hand collisions).

### Fixed

#### Science correctness

- `ray-union` (full outer join) silently dropped rows whose only lower-
  catalogue mate had already been folded into an earlier row (an A–B–C chain
  lost C). Resume chunks from earlier versions are not reused.
- `fof_match` cast int64 IDs above 2**53 (Gaia `source_id`) to float64, dropped
  columns of catalogues first seen after the 100th bundle, let a suffixed
  name overwrite an existing column, and averaged RA linearly across 0/360.
- The likelihood-ratio matcher (`matcher="lr"`) used the Rayleigh radial PDF
  instead of the 2-D Gaussian surface density, so a coincident counterpart
  scored below one 1.2" away.
- `skyellipse` offsets near the poles: the offset is now the exact
  great-circle separation on the pair's tangent plane with both covariances
  rotated onto it (all engines, including ray-union).
- `ray-anchor` flagged null/NaN anchor proper motion as stationary
  (`pm_warn=False`) over any baseline.
- The out-of-core spill path ranked capped `skyerr` candidates differently
  from the in-memory engines.
- Resume: `ray-anchor` reused stale partitions after a survey epoch or a
  same-row-count partition changed; `ray-union` discarded every finished
  chunk when only `--chunk-memory-gb`, `--task-rows` or `--hats-threshold`
  was raised (as its own memory guard advises).

#### HATS

- Every tree xmatcher writes (`ray-union`, `ray-anchor`, `project-hats`,
  `.hats` output, TAP mirrors) now passes `hats` strict validation:
  `dataset/_metadata` lists every partition footer (it held only a schema,
  so pyarrow read 0 rows from it), `dataset/` holds only Parquet, and
  partitions share one schema.
- `project-hats` of a tree with `Npix=N/` directories produced paths `hats`
  could not open, and kept `hats_col_healpix` after dropping that column.
- `ray-union` ignored `hats_col_ra`/`hats_col_dec`, failing on trees such as
  PS1 (`raMean`) or ZTF (`objra`).
- A local HATS collection (LSDB or Hugging Face download) was rejected.
- `hats:gaia_dr3` no longer resolved: LSDB collection roots are now landing
  pages, so HTTP resolution reads `collection.properties` first.

#### Remote acquisition (`xmatcher sync`)

- Trees listed only by `partition_info.csv` (LSDB Gaia DR3, ~712 GiB; PS1
  otmo) were re-downloaded in full on every sync.
- Truncated S3 and Hugging Face downloads were accepted as complete.
- An interrupted sync lost all progress, and a half-finished re-sync was
  served as complete; progress is now checkpointed and incomplete mirrors
  are refused.
- `hats:<tree>/` and `hats:<tree>` were mirrored twice.
- An empty or failed IVOA registry refresh replaced the cached snapshot.
- S3 500/502/504 responses were not retried.
- `fresh_after` read UTC timestamps as local time; `ensure_mirrored` did not
  forward `--min-free-gb`.

#### CLI, packaging and CI

- `--union` was an inner join (unmatched rows dropped); `--join` now defaults
  per operation (`1and2` for matches, `1or2` with `--union`).
- Invalid `-r`, `--max-error`, `--lr-q`, `--batch-size`, region values and
  partial `--ra/--dec/--radius-deg` regions are usage errors (exit 2)
  instead of tracebacks or being silently ignored.
- The STILTS engine returned a null `sep_arcsec` when coordinate names
  differed only in case.
- The tag build would have failed: release notes are attached from
  `docs/archive/`, and `check_release.py --tag` requires them.
- The source archive shipped tests for unshipped scripts and missed the
  pre-push hook; the hook now runs `pixi run --frozen preflight-push` and
  requires pixi.
- `preflight-push` failed on macOS (`os.getxattr` in a platform-only script).

#### Torchsky

- Two epoch-refusal tests passed only because torchsky was absent; with it
  installed they exposed wrong expectations (fixed) rather than code defects.
- HATS pruning (torchsky path) swallowed every exception; it now filters
  non-finite coordinates and lets real errors surface, and no longer makes
  PyTorch warn about read-only arrays.
- The platform torchsky runner installed a torchsky 0.4.0 tarball and stub
  `torchfits` modules; it now installs `xmatcher[cds]` (torchsky is a core
  dependency) with CPU PyTorch. Its suite called `healpix.neighbors`, which
  torchsky 0.5.0 renamed `get_all_neighbours`.

## [0.6.0] — 2026-10-22

The `v0.6.0` tag is the GitHub release. See the
[release notes](docs/archive/release-0.6.0.md).

### Added

- `engine="ray-anchor"` (`CrossMatch.anchor_match`, CLI
  `--engine ray-anchor`): a Gaia-anchored master HATS catalogue with one row
  per anchor source and the best counterpart from every survey. Output adds
  per-survey `sep_arcsec`, `sep_second`, `n_within`, `crowded`, `pm_warn`, and
  `quality` fields, preserves all anchor rows, and resumes per anchor
  partition. Currently supports `matcher="sky"`; see
  [docs/ray-anchor.md](docs/ray-anchor.md).
- `xmatcher project-hats` and `xmatcher.hats_project.project_hats`: write a
  narrow HATS tree with selected columns while preserving the partition layout
  and row counts. HTTPS trees are streamed partition by partition (up to eight
  `?columns=` names per request on CDS), so a wide catalogue is not mirrored
  in full first. `--resume` completes an interrupted projection from its
  `project.state` fingerprint and skips finished partitions.
- Pinned HATS catalogue aliases for products not in the IVOA registry:
  `gaia_hats`, `sdss_hats` (CDS `sdss_dr16`), `catwise_hats`, `vhs_hats`,
  `ps1_hats`, `galex_hats`, `splus_hats`, plus local product aliases
  `uhs_hats`, `splus5_hats`, `xp_hats`, and `dp2` driven by environment
  variables. `gaia_lsdb_hats` pins the 153-column LSDB Gaia DR3 tree as the
  compact anchor source.
- `scripts/validate_anchor_output.py` streams a master and reports row counts,
  null/duplicate IDs, and per-survey ambiguity coverage.
- `docs/ray-anchor.md` documents the schema, epoch/PM policy, projection, and
  local-product setup.
- Explicit catalogue identifiers: `vizier:<id>`, `tap:<endpoint>/<table>`, and
  `hats:<url>`, documented in [docs/naming.md](docs/naming.md). Configured
  tables resolve before any TAP_SCHEMA probe.
- Repeatable `--side1` / `--side2 KEY=VALUE` CLI overrides, so `skyerr`,
  `skyellipse`, target-epoch, and probabilistic matching work on plain local
  files without editing `xmatcher.yaml`.
- `--fallback-policy {warn,error}` on the CLI, matching
  `MatchSpec.fallback_policy`.
- `xmatcher list --aliases` prints alias-to-catalogue mappings, and
  `xmatcher describe` shows the alias used and the catalogue's release.
- `docs/naming.md` and `docs/README.md`.
- Headless session runners exercised the scenario matrix (aliases, explicit
  identifiers, matchers, multi/union/fof, discovery, HATS, Ray) against live
  TAP services.
- `hats:<short_name>` resolves through the IVOA HATS registry instead of
  failing as an unimplemented namespace. The lookup is cached for seven days
  under `<cache>/registry/hats_registry.json`, reused when the registry is
  unreachable, refuses ambiguous prefixes by listing them, and names any
  registration it cannot read instead of substituting a different copy.
  HTTPS, VOSpace, `s3://` and `hf://` trees all resolve. `xmatcher list --hats`
  prints the live inventory.
- Anonymous `s3://` HATS support: S3 trees are listed with one paginated
  ListObjectsV2 walk (object sizes included) and streamed over HTTPS, so the
  STScI/IRSA/MAST cloud catalogues (`hats:gaia_dr3_stsci`,
  `hats:euclid_q1_ipac`, the Pan-STARRS and ZTF DR23 copies) mirror like
  HTTPS trees. Read-only, with no `boto3` or credential chain;
  `XMATCHER_S3_ENDPOINT` selects an S3-compatible endpoint. `s3://` collection
  roots descend through `collection.properties` to their primary table, and
  CSV partition tables without `file_loc`/`Nfiles` are resolved by deriving
  pixel paths — including `Npix=N/part*.parquet` pixel directories.
- Anonymous Hugging Face HATS support: `hf://datasets/<owner>/<name>` trees are
  read through the Hub's public API — one `Link`-cursor tree walk with file
  sizes, and `/resolve` downloads — so the 41 `mmu_*` Multimodal Universe and
  community HATS datasets (`hats:mmu_jwst_gds`, `hats:mmu_gaia_gaia`,
  `hats:tevcat_hats`) mirror like HTTPS trees. Read-only, with no
  `huggingface_hub` dependency, token or repository clone;
  `XMATCHER_HF_ENDPOINT` selects a Hub-compatible endpoint. Every registry
  entry is now readable by the mirror.
- `docs/hats-sources.md` lists the verified public HATS trees (LSDB, IRSA,
  MAST) with row counts, sizes, the collection-root form, and access notes.
- `tests/test_catalogue_live.py`: opt-in (`XMATCHER_LIVE=1`) check that every
  bundled `access_identifier` is a real table and that its declared RA/Dec,
  error, motion and `default_columns` exist in the live `TAP_SCHEMA` — the
  guard for the `galex` (`II/335` vs `II/335/galex_ais`) class of drift.
- Platform scenarios for engine-independent `skyerr` pair sets, join-type
  composition (`1and2`/`1or2`/`all1`/`all2`/anti joins, `find=all`), RA = 0/360
  seam handling, a distributed union checked against the sequential oracle, and
  a live HATS source check (registry name, collection descent, mirror, match).

### Fixed

- `project-hats` copied a source `properties` file verbatim, so a projection
  that dropped the coordinate columns still advertised `hats_col_ra`/
  `hats_col_dec`; the keys are now removed when their column is not in the
  projection. It also refused to write into an existing non-empty output, kept
  zero-row source partitions so the layout really is preserved, and made
  `--no-sync` on a remote source name the missing mirror instead of reporting
  “no HATS partitions”.
- `ray-anchor` wrote `hats_epoch=J2000` for any target epoch other than 2016.0;
  the requested epoch (or the anchor epoch when none is requested) is recorded.
  An anchor with no resolvable identifier is now an error instead of a master
  tree without `source_id`.
- LSDB/IRSA HATS trees could not be mirrored over HTTP: their Apache-style
  listings start with a `/parent/dir/` row, which the walker descended into,
  404'd, and then declared the whole catalogue incomplete. Absolute and
  external hrefs are now ignored by the listing and by both walkers.
- A HATS *collection* root (`https://data.lsdb.io/hats/gaia_dr3/`) resolves to
  its single primary tree, skipping HEALPix margin caches (`*_5arcs`,
  `*_10arcs`) and id indexes (`*_index`). A collection holding several real
  catalogues is left alone and reported, instead of guessing.
- `match` with a remote HATS catalogue raised `HATS path does not exist:
  https:/…` (the URL collapsed into a path). It now says to run `xmatcher sync`
  or use `engine='ray-union'`, which mirrors on demand.
- `engine='ray-union'` checks the rows a block will *emit* against
  `--chunk-memory-gb` before materialising them: a field much denser than the
  search radius used to consume the worker's memory and die (the pool guard
  only ever measured input rows). The error names the chunk, the row count and
  the knobs that fix it.
- CLI: an input `OSError` (missing directory, permission denied, unreadable
  parquet) is reported as `Error: …` instead of `Unexpected error` with a
  traceback, and a bare `xmatcher` prints a usage synopsis.
- `engine='stilts'` with `matcher='skyerr'` now caps each per-row error at
  `radius_arcsec / max_error`. STILTS bins and ranks candidates in its
  error-normalised space, so a corrupted error (some PS1 rows declare ~1000
  arcsec) made a far-away counterpart win `best`, only to be dropped by the
  radius filter — the live GAIA × PS1 cone returned 10 rows where the other
  engines returned 34. Capping keeps every pair inside the radius reachable and
  makes `skyerr` pair sets engine-independent again.
- `xmatcher match --help` preserves the example block and description layout;
  defaults are only shown when meaningful.
- Documented `--join` (the previous `--join-type` spelling in the user guide was
  not a real flag), association writer argument names, and the `mirror` exports.
- Output paths that cannot be created now raise an actionable `InputError`
  instead of logging a traceback.
- Removed the unsupported S3 storage-connector claim from the README.
- `galex` resolved to the VizieR catalogue parent `II/335`; it now names the
  `II/335/galex_ais` table.
- The GALEX primary key and two flux columns were misspelled (`obijd`,
  `Ffux`, `Nfux`), so every GALEX TAP query failed in the service. They are now
  `objid`, `Fflux`, and `Nflux`.
- Pre-computed pair tables (`nsc_x_gaia`, `des_x_gaia`, `decals_x_gaia`,
  `allwise_x_gaia`, `ukidss_x_gaia`) declare `default_pos_error_arcsec: 0.75`;
  without per-pair errors, positional-error matching treated them as having no
  uncertainty.
- The CDS Gaia DR3 correlation column is `RADEcor`, not `RADECor`, so
  `--matcher skyerr` against `gaia` failed in the TAP service.
- `--side1` / `--side2` overrides such as `ra_column=ra` collided with the
  dedicated `--ra-column-1` flags (`TypeError: dict() got multiple values`);
  side overrides now apply last and win.
- Re-matching an earlier output that already carries `ra_2` (for example a
  HATS directory) raised `DuplicateError`; colliding right-hand columns now
  take the next free suffix (`ra_2_2`).
- `xmatcher search` retries a lowercased name filter when the server-side TAP
  `LIKE` match finds nothing, so `search unWISE` finds `unwise_dr1` tables.
- `skyerr` ignored `radius_arcsec`: one corrupted per-row error (PS1 DR1 has
  `e_RAJ2000` values of hundreds of arcseconds) widened the acceptance circle
  to arcminutes. The radius is now an upper bound in every engine, and only
  the N-sigma test can narrow it.
- Alias resolution follows alias chains, so a user overlay written before a
  catalogue rename keeps working. Alias cycles and aliases that shadow a
  catalogue name are now `ConfigError`s instead of silent misresolution.

### Changed

- Catalogue keys now follow `<survey>[_<release>][_<product>][_<provider>]`:
  `gaia_cds` → `gaia_dr3_cds`, `des` → `des_dr2`, `nsc` → `nsc_dr2`,
  `ps1` → `ps1_dr1`, `twomass` → `twomass_psc`, `unwise` → `unwise_dr1`,
  `catwise` → `catwise_2020`, `desils` → `legacy_dr10`,
  `decals_objects` → `decals_dr10_object`, `galex` → `galex_ais`,
  `vhs` → `vhs_dr5`, `gaia_noao` → `gaia_noirlab`, `ukidss` → `ukidss_las`,
  `erosita` → `erosita_erass1`, and `xmm` → `xmm_dr13`. Every former key stays
  as an alias, and short names (`gaia`, `des`, `ps1`, …) are unchanged. `decals`
  still resolves to the tractor table. Mirrors sync into a new cache directory
  named after the canonical key; see [docs/naming.md](docs/naming.md).
- The 2MASS entry's `release` is now `allsky` (the PSC all-sky release) rather
  than the product token `psc`.

## [0.5.1] — 2026-10-08

Published on PyPI as `xmatcher`. The `v0.5.1` tag is the GitHub release.

### Changed

- **Breaking package and command rename**: Python imports and the CLI move from
  `xmatch` to `xmatcher`.
- **Breaking configuration rename**: the bundled and user configuration file
  becomes `xmatcher.yaml`; environment variables move from the `XMATCH_` prefix
  to `XMATCHER_`.
- **Changed local paths**: the default cache moves to `~/.cache/xmatcher`, and
  the documented shared output root used project storage.
- The persisted `xmatch.*` association schema identifiers remain unchanged.

### Fixed

- FITS writes preserve explicit masks, including the distinction between empty
  strings and nulls. Reads fall back to Astropy when the fast reader could conceal masked
  values. CDS XMatch now uses a collision-free local row key, preserving input
  columns with the previous internal key name.
- Catalogue names resolve case-insensitively to their configured spelling;
  configurations with names that differ only by case are rejected. CLI table
  discovery and schema queries use configured archive authentication, and
  invalid CLI configuration is reported as a command error.
- HTTP HATS mirroring distinguishes complete listings from failed lookups,
  includes partition metadata, and removes stale cached files only after a
  successful refresh. A stale file that cannot be removed fails the sync and
  keeps its manifest entry, so the next sync retries the removal.
- Astrometric error floors and drift inflation preserve measured cross
  covariance for ellipse matching, and singular covariance pairs are rejected.
  Astropy uses the shared ellipse filter; separation-based matcher fallbacks
  retain every candidate for `find="all"`.
- Post-match filters apply the same row selection to matcher scores and respect
  the requested right-column suffix. Candidate normalization checks pair
  endpoint namespaces against the inventory, rejects contradictory target
  namespace evidence, and allows an explicitly named empty target population.
  Candidate-release setup failures also clean up their lock so publication can
  be retried.
- HTTP HATS refreshes publish metadata after successful data transfers and use
  a one-byte range probe when HEAD is unsupported. HTML listing fallback retains
  CSV partition metadata and empty-catalogue schemas. VOS replica replacement
  preserves nested paths and existing files when backup reads fail. TAP row
  limits include short final pages.
- Native HATS reads and distributed unions retain the schema of valid empty
  catalogues while rejecting missing partitions from nonempty catalogues.
  Ray scaling validation requires the observed worker count to match the
  requested count.

## [0.5.0] — 2026-10-07

Available from the public [GitHub release at tag `v0.5.0`](https://github.com/astroai/xmatch/releases/tag/v0.5.0).
No PyPI package is published because another project owns the `xmatch` name.

### Added

- **Source-Preserving Observation & Candidate Releases** (`observations.py`, `candidates.py`):
  - Publish source inventories with normalized photometry and property-evidence ledgers in immutable, checksummed Parquet releases (`write_observation_release`, `verify_observation_release`).
  - Publish scoped sparse candidate-pair releases (`write_candidate_release`, `verify_candidate_release`) and normalize caller-supplied per-target hypothesis weights with an explicit no-match alternative (`normalize_candidate_hypotheses`).
- **Versioned Association Contract** (`association.py`):
  - Deterministic `xmatch.association.v1` pair records, atomic release directories, component sidecar releases (`xmatch.association.component.release.v1`), component delta classifications (`created`, `continued`, `merged`, `split`, `retired`), and bijective member equivalence crosswalks.
- **HATS Mirroring & Distributed Full-Sky Union** (`mirror.py`, `ray_union.py`, `storage.py`):
  - `xmatch sync` CLI command and `sync_catalogue` / `ensure_mirrored` APIs to mirror remote TAP and HATS catalogues (over HTTP or `vos:`) into a local HATS cache with keyset paging, token-bucket rate limiting, endpoint failover, and resumable checkpoints.
  - `engine="ray-union"`: distributed $N$-survey full-outer join over mirrored HATS inputs on Ray, producing partitioned HATS trees (`Norder=*/Dir=*/Npix=*.parquet`) with chunk-level resume state.
  - `ray_engine.py`: parallel HEALPix pixel-batch cone crossmatching (`engine="ray"`).
- **Astrometric Kinematics & Probabilistic Matchers** (`matchers.py`, `out_of_core.py`, `bayes.py`):
  - Six-dimensional epoch propagation (`target_epoch`) and 5-parameter astrometric covariance transport through motion Jacobians for both `skyellipse` and `skyerr` (eager and out-of-core spill paths).
  - Wilson (2023)-inspired proper-motion drift uncertainty model (`pm_prior=True`) with per-row error quadrature inflation and optional magnitude refinement.
  - Sutherland & Saunders (1992) Likelihood Ratio (`matcher="lr"`), Random Forest (`matcher="ml"`), XGBoost/LightGBM (`matcher="xgb"`), lightweight AUF-inspired empirical separation/background scoring (`matcher="auf"`), and a flux-augmented heuristic (`matcher="macauff"`); the latter two are not full reproductions of the published methods.
  - Multi-condition SQL post-filtering (`MatchSpec.filter_expr`), feature-weighted ranking of spatial candidates (`MatchSpec.extra_distance_cols`), and HEALPix pixel-group batching (`MatchSpec.batch_size`; this is not a general process-memory bound).
- **Formats & Catalogues** (`io_utils.py`, `xmatch.yaml`):
  - Native streaming `.tsv` and `.tab` reads and writes via Polars.
  - Added NOIRLab Data Lab catalogues (`nsc`, `des`, `decals`, `smash`, `unwise`, `allwise_dl`, and pre-computed `*_x_gaia` crossmatch tables) and COSMOS (`cosmos-web`, `zcosmos`).
  - Terminal progress indicator for remote TAP and VizieR downloads.

### Fixed

- Distributed HATS union now keeps output partitions spatially coherent across mixed input orders and RING/NESTED layouts, and reports non-null union routing coordinates. Tuple caps select the lowest-separation results from the complete candidate product; planner scans account for declared positional uncertainty and epoch motion.
- Friends-of-Friends matching searches cross-catalogue secondary links while retaining the primary-anchored component output policy.
- Probabilistic scores require declared positional errors or explicit error floors; the documentation states the equal-prior and isotropic-score assumptions. Remote `skyerr`, `skyellipse`, and `target_epoch` queries require an explicit search cone when service-side uncertainty or motion margins cannot be bounded.
- Invalid `filter_expr` SQL and missing, nonnumeric, or nonfinite declared ranking features now raise `CrossMatchError` instead of silently retaining rows or dropping/imputing features.
- ML synthetic negative sampling uses a local fixed seed, making repeated inputs reproducible without advancing the caller's NumPy random state.
- STILTS per-primary `find="best"` now uses `best1`, avoiding the symmetric one-to-one selection performed by STILTS `best`.
- An unreachable explicit Ray address no longer silently starts a local cluster under strict fallback policy, and the caller's address setting is preserved. Memory and storage budgets documented in GiB now use binary GiB.

### Changed

- Updated the Python requirement to $\ge 3.13$ and modernized type annotations to PEP 585 / PEP 604 built-ins. The lockfile targets Python 3.13. A targeted Python 3.14.8 / Polars 2 compatibility run passed 206 tests and skipped 24; it was not the complete release gate on that stack.
- Streamlined core runtime dependencies to `numpy`, `polars`, `pyarrow`, `astropy`, `scipy`, `pyyaml`, and `pyvo`, with direct PyArrow/NumPy `Table`/`MaskedColumn` conversions and optional `xmatch[cds]` extra for `astroquery`.
- Consolidated HATS reading and writing on the native HATS engine (`hats` + `cdshealpix`). Ray-union uses compressed interval planning and measured per-source halos for adaptive/mixed-order and RING inputs and uncertainty- or epoch-adjusted searches; it may scan additional partitions. The pairwise `hats_native` fast path remains fixed-radius, uniform-order NESTED and globally materializes other layouts or error/epoch-adjusted inputs.
- Removed the unusable `torchsky` package extra because that distribution is not published on PyPI. The tensor engine requires a separately installed compatible Torchsky checkout; the documented integration was tested with the sibling 0.4 development source installed editable and Torchfits 1.0.0 from PyPI.

---

## [0.4.0] — 2026-06-15

### Added

- Typed request API (`MatchRequest`, `SideOverrides`, `CrossMatch.crossmatch_request`).
- Multi-catalogue sequential crossmatching (`CrossMatch.crossmatch_multi`) and CLI support for $N \ge 3$ catalogues.
- Remote archive discovery module (`xmatch.discovery`) and CLI subcommands (`search`, `discover`, `adopt`, `list`, `describe`).
- Lazy bounding-cone estimation (`astro_utils.sky_extent_from_frame`) and streaming Parquet/CSV output sinks (`io_utils.write_frame`).

### Changed

- Switched Astropy–Polars table conversions (`astropy_table_to_polars`, `polars_to_astropy`) to Apache Arrow column buffers.
- Quoted ADQL identifiers in remote TAP queries to handle reserved words and special characters safely.

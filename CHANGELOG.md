# Changelog

All notable changes to `xmatcher` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.8.1] — 2026-12-27

The [release note](docs/archive/release-0.8.1.md) lists the results to compute again.

### Breaking

- An unknown setting in `xmatcher.yaml` is an error that names the file and the closest
  known setting, in a catalogue entry, in its `sync` block, in `stilts_config` and at the
  top level, as in `cache` already. A misspelt `ra_err_column` was ignored, and the match
  then ran without those errors.
- So is a value of the wrong kind (`epoch: J2016`, `also_at: gaia_esa` for a list), and
  an unknown `pos_err_units`. They failed much later, or were misread.

### Changed

- `torchfits >= 1.4.1` is required: earlier versions drop the characters of a FITS string
  that are not ASCII.

### Added

- [Configuration file](docs/configuration.md): every setting of `xmatcher.yaml`.

### Fixed

- Scores that measure the background around each source were wrong for a remote catalogue
  matched to scattered targets: only the match radius around each target was downloaded, so
  the field looked empty and chance pairs scored as counterparts. This concerns
  `chance_match_prob`, `auf_prob`, `macauff_prob`, `ml_score`, `xgb_score`, `reliability`,
  `p_match` with `prior_columns`, and the scores of `nway_match`. The download now covers
  the field each score reads.
- A HATS tree lost the units its columns declare: positional errors in mas were read as
  arcsec and proper motions in arcsec/yr as mas/yr, where the FITS file it was converted
  from matched correctly or was refused. `export-hats`, `project-hats` and `adopt` keep them
  too, and `convert` keeps those of the FITS tables that Astropy reads (mask columns, arrays
  of strings).
- Two remote catalogues matched over a cone (`cone_radius_deg`) were cut at the same circle:
  a source at its edge lost a counterpart just outside, and counted as unmatched.
- A local catalogue with right ascensions from -180 to 180 could not be matched to a remote
  one (`RA values outside [0, 360]`); between local catalogues it always could.
- `union_match` with `engine="ray-union"` lost sources, and listed others twice, where a pair
  lies exactly at the radius, as many do between positions rounded to 0.1 arcsec. The two
  partitions of such a pair could judge it differently.
- A column that some partitions of a HATS tree lack was filled from the other catalogue: where
  a partition of catalogue 1 had no `mag`, its rows got the `mag` of catalogue 2. The Ray
  engines dropped a column that the first partition lacks, and failed at the end where the
  number types of the partitions differ.
- `epoch_candidates` lost most candidates of a RING-ordered tree.
- HATS inputs ignored the STILTS settings of `CrossMatch`.
- The Ray engines and `project-hats` refused trees that other matches read: a partition listed
  with no rows and no file, a stray `Npix=0.parquet.bak`, hidden files.
- `ray-anchor` failed after the match on decimal and nanosecond columns, and the
  `_common_metadata` of every tree gave nanosecond times as microseconds.
- A misspelt `pm_prior_magnitude_column` was ignored in a bounded-memory match.
- `union_match` set the position correlation of rows without a measured error to 0, in the
  result and in the caller's own table.
- `scaled-positional-errors` ranked a counterpart at the same position last when neither source
  has a positional error (0): the best match was one further away.
- `match_method="macauff"` ignored the magnitudes where no unrelated source lies near any
  primary: `auf_prob` was exactly 1, and a pair 6 magnitudes apart kept a probability of 1.
- `fof_match` cut the mean position of a group to whole degrees where a catalogue holds
  integer coordinates, and rewrote the right ascension of a single member (-10 as 350).
- `nway_match` stopped with an error of torchsky on a position correlation of exactly 1 or
  -1, which `error-ellipse` accepts.
- `qa-hats` missed the placeholders 99.9 and 999.9 in single-precision columns, as
  magnitudes mostly are; took VizieR's `e_gmag` for a magnitude, not an error; and passed a
  `hats_coordinate_epoch` no match accepts (`J20160`), default columns that do not exist, a
  wrong `hats_npix_suffix`, and an `--epoch-column` without values.
- `qa-hats` failed good trees with text columns named after a magnitude (VizieR's `l_Vmag`,
  `q_Vmag`, `r_Vmag`): text counts as photometry when it reads as decimal numbers.
- `qa-match` gave a wrong `matched_fraction` for `--union` and for `--keep-rows all-sources`
  written as `.hats`, and exit status 1 with a traceback, not 2, for a file whose rows
  cannot be read.
- `construct_association_components` did not expand `~`.
- `--summary-json` of an ID join, `--fof` or `--nway` reported, and judged, the separations
  of an earlier match when an input holds a `sep_arcsec` column. With `XMATCHER_OUTPUT_ROOT`
  set it could replace the output of the match itself.
- `--plan` refused `--hats-split-rows` for a `.hats` output, and did not name the
  `_healpix_29` column of a bounded-memory one.
- Options without an effect are errors: `--lr-magnitude-column-1`, and those that
  `MatchRequest.from_params` accepted and dropped (`cache_root`, `retries`, ...).
- A declared unit that astropy does not know (`MAS`, `radians`) is reported. It was ignored.
- CSV columns with plus signs on whole numbers (`+1.5, +2`) or with `Inf` were read as text.
- A CSV file with a quotation mark inside a field (`5" lens`) is refused with its line number;
  the error said only `CSV malformed`.
- An ID join with a table without rows failed on the type of its empty ID column.
- A `.hats` output that keeps unmatched rows is refused before the match, not after it, when
  some have no position.
- `XMATCHER_COMMUNITY_INDEX_TTL` with a value that is not a number is an error. The default was
  used.
- A CSV output whose first column is named `#...` is refused: no reader takes it.
- `adopt` removed the comments of `xmatcher.yaml`, and replaced a link to it with a copy.
- `engine="ray"` failed on pandas, astropy and other in-memory tables with a `.hats` output.
- FITS strings that are not ASCII (`Sérsic`), which `convert` and `match` write, could not be
  read, or lost those characters. A FITS table with an astropy `SkyCoord` or `Time` column
  could not be read either.
- `project-hats`, `sync_catalogue` and `ensure_mirrored` ignored `root` and `community_roots`
  of the `cache:` block of `xmatcher.yaml`, and a community root written with `~` or a
  variable was never searched.
- A replica root that cannot be reached (a disk that is not mounted) stopped the match of
  any catalogue without a mirror.
- `project-hats` of a local tree was refused when the cache disk, which it does not use, had
  less than 10 GiB free, and stopped at a hidden `._*.parquet` file (macOS) in a partition.
- `sync --output-dir '$DATA/x'` made a folder named `$DATA`, and a `vos:` cache root one
  named `vos:`.
- `cache.rate_limit_rps: 0`, no limit, was taken for the default of 1 by a match that
  mirrors catalogues first. `xmatcher sync` was right.
- The `java_opts` and `tmpdir` of STILTS were ignored unless its command was `java`: with
  `stilts` on the `PATH`, or the one inside TOPCAT, `-Xmx4G` did nothing. `tmpdir` now
  also holds the tables written for STILTS.
- A block of `xmatcher.yaml` with nothing in it, such as `catalogue_aliases:` above lines
  commented out, stopped every command with a traceback or an error.
- `XMATCHER_MIN_FREE_GIB` with something other than a number is an error that says so.

### Removed

- Settings of the bundled `xmatcher.yaml` that nothing read: `has_crossmatch_service`,
  `crossmatch_service_name`, `crossmatch_input_methods`, `service_priority`,
  `adql_features` and `column_selection_supported` of the archives,
  `default_floor_error_arcsec` of `stilts_config`, and `ukidss_id_column` and
  `gaia_id_column` of `ukidss_x_gaia`.

## [0.8.0] — 2026-12-24

The [release note](docs/archive/release-0.8.0.md) has the highlights and tables
of every renamed option and value.

### Breaking

Interface:

- One name for each option: a command-line option is the Python keyword with
  dashes, and takes the same values. `matcher` is `match_method`, `find` is
  `matches`, `join_type` is `keep_rows`, and so on.
- The match methods are `angular-separation`, `scaled-positional-errors`,
  `error-ellipse`, `likelihood-ratio`, `ml`, `xgb`, `auf` and `macauff`, and
  the kept rows `matched`, `all-sources`, `all-from-1`, `all-from-2`,
  `unmatched-1` and `unmatched-2`, in Python too.
- An option that the chosen method, engine, command, output or input does not
  read is an `OptionError` (exit status 2). Many were ignored: a region
  (`cone_ra_deg`, …) given with local files only matched every row.
- An output that is one of the inputs is refused, and so is a `--summary-json`
  file that is an input or the output. They were overwritten.
- `fallback_policy` is gone. A match never replaces the method or engine you
  asked for: what cannot run is an error that says what is missing.
- `lazy=` is gone. A match returns a `DataFrame`, or `None` when it writes
  `output_file`.
- `CatalogueResolver` (`cm.catalogues` of a `CrossMatch`) resolves names and
  holds the configuration: `resolve_source`, `source_from_table_id`,
  `get_catalogue_config`, `suggest`, `config` and the like are no longer
  methods of `CrossMatch`.
- `union_match` does not run `ray-anchor`: use `anchor_match`. With
  `engine="ray"` it runs `ray-union` only when `matches="all"`, the rows that
  engine writes; otherwise it keeps the best match, as on the other engines.
- The CLI has one spelling of each option, and refuses abbreviated ones. A
  setting of catalogue `N` is `--KEY-N VALUE`, for any number of catalogues.
- Exit statuses are 0 success, 1 failure, 2 usage error, 130 interrupted and
  141 when the reader of the output has gone. `qa-hats`, `qa-match` and
  `doctor` exit 0 on a pass or a warning and 1 on a failure.

Results:

- Input columns keep their values at a `target_epoch`: the output has the
  catalogue positions, not the moved ones. `ray-anchor` adds the anchor's
  position at that epoch as `ra_epoch` and `dec_epoch`, and `ray-union` has it
  in `_union_ra` and `_union_dec`.
- A match of three or more catalogues has one separation per later catalogue
  (`sep_arcsec_2`, `sep_arcsec_3`, …), in memory and on Ray. `sep_arcsec` was
  that of the last step, or of the closest counterpart.
- `ray-union` writes one row per source and combination of its counterparts,
  as the in-memory union does. It also wrote every partial combination: a
  source seen in 6 surveys took 31 rows.
- `likelihood-ratio` and the N-way association write `log_lr`, the natural
  logarithm of the ratio, in place of `lr`, which overflowed to `inf`. They
  need positional errors, or `default_pos_error_arcsec`, for both catalogues
  (0.5″ was assumed), and fit the counterpart fraction unless it is given
  (0.8 was assumed).
- `macauff_magnitude_columns` (it was `macauff_flux_columns`) reads magnitudes,
  as it always did, and refuses columns that hold fluxes.
- An ID join keeps the order of the first catalogue, and one identifier column
  with the first catalogue's name.
- `engine="auto"` is the in-memory `fast` engine on every machine. STILTS runs
  only with `engine="stilts"`.
- `ml` needs scikit-learn 1.4 and `xgb` XGBoost 2, with no substitute model,
  and both need `ml_color_columns`. Model files of earlier versions are
  refused.

Data and configuration:

- A FITS file with several tables is refused with their list. `convert --hdu`
  picks one.
- `project_hats` takes `no_sync` in place of `sync`, and the columns must
  include the positions.
- `sync_catalogue` and `ensure_mirrored` take `max_rows` in place of
  `estimated_size`. TAP mirrors made before 0.8 are fetched again on their next
  sync.
- `XMATCHER_VIZIER_*` is `XMATCHER_CDS_*`, `XMATCHER_GAIA_ARCHIVE_*` is
  `XMATCHER_ESA_GAIA_*`, and `XMATCHER_MIN_FREE_GB` is
  `XMATCHER_MIN_FREE_GIB`. The configuration has no `cache.roots`.

- The Ray engines join the cluster that `RAY_ADDRESS` names, else a private one
  on this machine. They no longer look for a CANFAR cluster, in
  `CANFAR_RAY_JOBS_ADDRESS` or in canfar-lab's files under `~/.canfar`.
- On a remote Ray cluster, a task larger than every running worker is a warning
  and not an error: the cluster may still start a bigger worker.

Releases (`xmatcher.releases`):

- The release modules are the subpackage `xmatcher.releases`, and their
  functions are no longer exported from `xmatcher`.
- The schemas are `xmatch.observations.release.v2` and
  `xmatch.candidates.release.v2`. `write_observation_release` takes no
  `release_id`: both releases derive it from a digest of each table's content
  ([docs/releases.md](docs/releases.md#release-identity)), so the same inputs
  give the same ID with every Polars version.
- Invalid data raise `ReleaseError`, and an existing path
  `ReleaseExistsError`. Both are `CrossMatchError`s.

### Added

- pandas, Astropy, PyArrow and NumPy tables, dictionaries of columns and
  `SkyCoord` objects are catalogues. The units their columns declare are read,
  and a radius can be a `Quantity`.
- `xmatcher match --plan` prints the inputs, engine, columns to read and output
  schema without matching. `--summary-json FILE` records a run, `--quiet`
  silences it and `--no-clobber` keeps an existing output.
- `--diagnostics` (`diagnostics=True`) adds `n_within`, `second_sep_arcsec`,
  `shared_right_count` and `chance_match_prob` to each pair.
- `xmatcher qa-match FILE` summarises and checks a match result.
- `xmatcher match --nway` runs the Bayesian N-way association. It ranks every
  combination of counterparts, also in crowded fields, where it failed with
  "math range error". A field with more combinations than memory holds is an
  error before the association starts, naming the most crowded source.
- `epoch_candidates` finds the reference sources with proper motion that come
  within the radius of each measurement at its own epoch, or during the window
  it was taken in.
- `require_motion` (`--require-motion`) refuses a catalogue or row that cannot
  be moved to the `target_epoch`.
- A local catalogue matched with a remote one downloads up to 32 cones around
  groups of its sources, four at a time, when that is less than half of one
  enclosing cone.
- Remote matches with positional errors, a `target_epoch` or `pairwise_epochs`
  work out the region to download.
- The bounded-memory path reports its progress, resumes an interrupted match
  from `scratch_dir`, and accepts `pm_prior` and astrometric covariances.
- HATS catalogues are matched by pixel whatever their orders, with positional
  errors, every choice of `keep_rows` and `matches`, and target epochs.
- `columns_N` selects the columns of every catalogue, local files included.
- `UnknownCatalogueError`, an `InputError`, is raised for a name that is no file,
  HATS directory or known catalogue. Only that error suggests similar names.
- `xmatcher project-hats --overwrite`, `export-hats --overwrite`,
  `sync --max-rows`, `convert --epoch` and `--hdu`, `list --refresh`,
  `discover --json`, `search --json` and `--timeout`, `match --force-sync` and
  `--sync-workers`, `xmatcher help COMMAND` and `--help-all`.
- `qa-hats` prints a report, or JSON with `--json`, and `--output-dir` is
  optional. `--column-kind` says what a column holds, and the `--gaia-*`
  options set the thresholds of the Gaia checks.
- `.fits.gz`, `.csv.gz` and `.tsv.gz` files are read by every command.
- `ray-union` reads `task_memory_scale`, as `ray-anchor` does.
- `CrossMatch` is a context manager that closes its archive sessions.
- The package ships its type annotations (`py.typed`), and method signatures
  list every option with its default.

### Changed

- `torchsky>=0.7.0` is required.
- `polars>=1.41.1` is required: every match failed with older versions that
  0.7.3 allowed. `cdshealpix` is a core dependency, and the `hats` extra needs
  hats 0.12 or later.
- The `ray`, `hats-ray` and `all` extras accept any Ray from 2.61.0. They
  required exactly the version of one cluster.
- HATS trees are written with a `hats.properties` file, the HATS v1.0 name.
  Trees with the older `properties` are still read.
- Usage errors name the option or command that was probably meant, in the words
  of the command line. A missing column is named with the closest ones.
- `xmatcher match --help` shows the common options, and `--help-all` all of
  them.
- A dated catalogue without proper motion that is matched at another
  `target_epoch` keeps its positions, with a warning.
- `auf`, `macauff`, `ml`, `xgb` and `prior_columns` compute their scores anew:
  - `auf` measures the background around every source. A dense field scored its
    true pairs about 1e-5.
  - `macauff` and `prior_columns` no longer ignore a large magnitude
    difference, and a missing value gives no evidence.
  - `ml` and `xgb` never score a pair with a model that saw its label.
- `ray-union` and `ray-anchor` size their tasks from the real row counts and
  column types, and check the cluster, the columns and the output before
  mirroring anything. A task no worker can hold stops the run at the start.
- `ray-union` tiles the rows outside the first catalogue by row count, and
  reads around each partition only as far as its own cell reaches.
- Observation releases are written twice as fast, association components four
  times.
- `docs/install.md` shows how to install the CPU build of PyTorch on Linux.

### Fixed

Matching:

- The probabilities of `likelihood-ratio` and of the N-way association are exact
  where sources compete for the same counterparts. They were off by up to 0.4
  in a crowded field of two catalogues, and by more with four.
- A pair whose computed separation equals `radius_arcsec` is always found. About half of such
  pairs were lost to rounding.
- A result matched again, or a chain, kept the separation and scores of an
  earlier step on rows without a new counterpart.
- STILTS with positional errors lost the unmatched rows of an outer join, and
  pairs within the radius.
- `post_match_filter` reads the separation, the scores and the columns of every
  catalogue of a chain, and also applies to ID joins.
- A union with positional errors compares each source with its own errors. It
  used those of the first catalogue.
- A union with a remote catalogue downloads around the sources of every local
  one, not only the first.
- A source without a position is unmatched, with a warning. It stopped the
  match.
- A null positional error takes `default_pos_error_arcsec`. A negative or
  infinite one is an error naming the catalogue.
- A missing-magnitude code such as −999 no longer ruins a likelihood ratio.
- With `pairwise_epochs`, a row without an epoch takes the catalogue's, and a
  half-measured proper motion moves nothing.
- The `astropy` engine compared `float32` coordinates in single precision.
- With three or more catalogues, `post_match_filter` keeps the unmatched rows
  that `keep_rows` asks for, and `extra_distance_columns` works in a union.
- A catalogue whose errors are only in its astrometric covariance can be matched
  at a `target_epoch`, and a radial velocity needs no uncertainty there.
- The bounded-memory path runs the STILTS command, Java options and temporary
  directory given to `CrossMatch`.
- Every column a match reads must exist, and a missing one is named. The match
  returned nothing, or a poorer score.
- The bounded-memory path ran thousands of batches for sparse catalogues, and
  could fill the disk. It counts its pairs first, and stops when they do not
  fit.
- `likelihood-ratio` and the N-way association gave probability 0 to a
  counterpart across a HEALPix cell border from its source in a sparse
  catalogue, and the N-way `best` match dropped it.
- With `scaled-positional-errors`, duplicates at the same position tie, and the
  first row is taken: rounding preferred the one with the largest error. Sources
  at the same position match when every positional error is 0.
- An ID join matched the missing identifiers (NaN) of one catalogue with those
  of the other. Unsigned identifiers above 2⁶³ − 1 can be joined.
- A `post_match_filter` that names a missing column, and a match probability
  (`probabilistic`, `prior_columns`) without positional errors, are errors also
  when no pair is found. The result was empty.
- `fill_missing_motion` could copy the motion of another star, or double a row,
  when the identifiers of the two catalogues had unlike types.
- The magnitude codes of a missing value (99, −999) no longer set the size of the
  drift that `pm_prior` allows for.

Files:

- FITS output keeps nulls in unsigned and `int8` columns, integers above 2⁵³ in
  arrays, null arrays, and shapes. Dates and categories are written as text. A
  column that a format cannot hold is refused by name, before the match.
- Array columns of FITS tables and TAP results are read. They were dropped.
- A table in any HDU of a FITS file is found.
- Every column and hive key of a Parquet directory is read.
- CSV types are read from the whole file, and the usual spellings of a missing
  value are nulls. Integers with leading zeros (`00123`) stay strings, spaces
  around values are ignored, and a comment line below the header is refused. A
  file separated by semicolons is an error that says so.
- An undefined logical value of a FITS table is null. It was false.
- `convert` checks the units of the positions of a HATS output, and a Parquet
  file made from a FITS table keeps the units of its columns, which a match
  checks.
- `convert` and `match` never delete or replace a directory that holds anything
  but a catalogue, and keep the old output until the new one is complete.
- An output path through a directory that does not exist yet (`new/../a.csv`)
  replaced an input, or an existing file without `--overwrite`.
- `convert`, `export-hats`, `project-hats` and matches refuse an output they cannot
  write, such as `s3://…`. They wrote to a local directory of that name.
- A HATS tree written to `vos:` replaces the one that stands there. The
  partitions that only the old one had stayed among the new ones. A container
  with other files is refused, as a local directory is.
- A `vos:` output without the `vos` package is an error before the match, not
  after it.
- CSV output refuses durations by name. `convert` wrote them as bare numbers.
- Files and directories whose name holds brackets (`tile[1].parquet`) are read
  under that name.
- The width of a FITS string column follows its values, not the width the table
  had in an earlier FITS file.

HATS:

- A local tree with missing, damaged or truncated partitions is an error naming
  them. Missing ones were left out of the result.
- A match written to a `.hats` output kept the `_healpix_29` index of its input,
  so other readers could not find its rows. Right ascensions are written in
  [0, 360).
- `convert` computed the index and partition of a 32-bit right ascension outside
  [0, 360) from the value before it was brought into that range.
- Trees whose partitions differ in their columns, or in the types of their
  numbers, can be matched at a `target_epoch`. `convert` refuses such a tree and
  names the file.
- Trees whose partitions are directories or have another suffix than `.parquet`
  are read, locally and over HTTP.
- A local tree's position columns and epoch come from its `hats.properties`.
- An empty catalogue matched with a local file lost the rows of the file.
- A local file converted for the HATS engines is converted again when it
  changes. The old rows were matched.
- `qa-hats` reports a damaged file and goes on, and no longer fails empty
  trees, margin caches, collections, early epochs, large positional errors and
  inverse variances of 0. It checks every photometric column and every path's
  permissions, and says when a check only samples.
- `project-hats` handles trees without `_common_metadata`, partitions of
  several files and column names with spaces, and does not resume over a source
  that changed.

Remote catalogues:

- Requests time out, and are repeated after a dropped connection or a busy
  answer. A truncated result is an error.
- An archive that is down is an `ArchiveUnreachableError` within about half a
  minute, which names the other archives that have the catalogue: `gaia_esa`
  and `gaia_noirlab` for `gaia`, `twomass.psc` for `twomass`. A match waited for
  minutes in silence.
- A mirror is published only when it holds every row of its source.
- `catwise_2020` and `catwise2020_hats` declared proper motions in arcsec/yr as
  mas/yr, so that at a `target_epoch` or with `pairwise_epochs` their stars hardly
  moved. The two have no motion columns until xmatcher reads that unit.
- `sdss`, `sdss_dr16_hats`, `twomass_psc` and `ps1_dr1` give each row its own
  date. DES DR2, DELVE, VHS DR5, GALEX and UKIDSS have their approximate epoch in
  place of 2000.0, the equinox, with which `pairwise_epochs` lost moving stars.
- The epochs of 19 surveys were guesses, and entries of one survey disagreed.
  The farthest off were J-PAS (6.1 years), UHS DR3 (3.6), SkyMapper DR4 (3.2) and
  HSC PDR3 (2.7). They are now measured from the motion of Gaia DR4 stars in every
  field of AllWISE, DELVE DR3, DES Y6, Euclid DR1, HSC PDR3, J-PAS, J-PLUS DR3,
  Pan-STARRS DR2, SDSS, SkyMapper DR4, S-PLUS DR4, UHS DR3, UKIDSS LAS and GCS,
  VHS DR7, VIKING DR5, VMC DR7 and VVVX DR1; Legacy Survey DR11 lists its Gaia
  sources at 2016.0. The fields of a survey differ from its one epoch by 0.2 to
  3 years; `xmatcher.yaml` gives the spread.
- A table named by its identifier (`vizier:II/349/ps1`) has its positional errors
  read in the unit the archive declares, and proper motions in another unit than
  mas/yr are refused.
- A mirror holds the error, motion and epoch columns of its catalogue, not only
  its `default_columns`, and keeps no partition the source no longer has.
- Two catalogues that are each other's `fallback:` ended in a `RecursionError`.
- A mirror completed from a fallback server is accepted, and one sorted by other
  position columns than those of the match is not searched, which lost rows.
- Two syncs of different tables under one catalogue name deleted each other's
  pages, and two runs that converted the same file could publish a part of it.
- `--cache-root` replaces the default cache root, and `--min-free-gib 0` turns
  the check off. The default root was used as well, and 0 was read as 10.
- A mirrored `s3://` or `hf://` tree is matched when its server cannot be
  reached.
- VizieR tables with a dot in their name can be queried.
- The password of a TAP address is not shown in logs, messages or directory
  names.
- A CDS X-Match of a table that has its own `angDist`, `ra` or `dec` column lost
  that column, or returned it as the separation.
- `sync` works with services that accept only ADQL 2.0, such as the ESA Gaia
  archive, and with CADC.
- Credentials are sent only to the host of the service they belong to, over
  `https`. `sync` uses them, as the other commands do.
- A failed TAP job reports the service's own message.
- A table is no longer reported as absent when the archive was only busy, and
  its columns are found with one query in place of three or four.
- `hats:NAME` refuses a name that several catalogues share, listing them.

Ray:

- `ray-union`, `ray-anchor` and `engine="ray"` lost pairs whose two sources lie
  on either side of the corner of a HEALPix cell, and reported the sources as
  unmatched. Results of 0.7.0 to 0.7.3 can lack such pairs: run them again.
- A `vos:` output of `ray-union` copied everything in its VOSpace container to the
  cache and back. Only the output is copied, partitions of an earlier output are
  removed, and a failed run is continued by the same command.
- `--retries` does not repeat a run that failed on a wrong option or input.
- `ray-anchor`: `pm_warn` of a source without proper motion compares the epoch of
  the survey with that of the anchor, where the source stays.
- An interrupted or finished `ray-union` run can be resumed or repeated through
  every method: `union_match` and `--union` refused its output directory.
- `ray-anchor` accepts a survey without rows, whose columns are then null.
- `ray-union` says how many sources have more combinations of counterparts than
  `max_combinations_per_source`.
- Relative paths work on a cluster whose workers run elsewhere.
- `RAY_ADDRESS` pointing at nothing fails within 10 s. It hung for minutes.
- `ray-anchor` at a `target_epoch` far from a catalogue's no longer stops at
  the fastest stars.
- `ray-union` ignored the `pm_prior_magnitude_column` of every catalogue but
  the first when both had that name.
- `no_sync` with local files that are not HATS trees converts them. It failed
  with "no HATS partitions".
- A failed run cancels its pending tasks.

Releases:

- `verify_observation_release` and `verify_candidate_release` check the
  contents of the tables, not only their checksums.
- Release writers check every source before any work, and publish directories
  with the usual permissions.
- Coordinates and motions declared in a unit that a match does not read are
  refused, as are dates mapped to a number. They were stored as they were.
- `verify_observation_release` checks the photometry and evidence rows of each
  source.
- `normalize_candidate_hypotheses` dropped sources without a namespace. It
  refuses them.

### Removed

- The catalogue `decals_dr10_object` (aliases `decals_objects`,
  `ls_dr10_objects` and `decals_noao`): Data Lab no longer has its table. Use
  `decals`, which has the photometry of the same objects.
- The `zone` engine and `batch_size`.
- The HATS repair functions, now in `scripts/canfar/repair_hats.py`: they
  maintain the shared CANFAR trees.
- `FrameLike`, `is_hats_dir` and `QAConfig` from the top-level package
  (`GaiaChecks` is new there).
- `nway_match(chunk_size=)`, which was ignored, and the N-way and KDE helpers of
  `xmatcher.bayes`.
- The attributes `last_ray_union_plan` and `last_ray_anchor_plan` of
  `CrossMatch`.
- LightGBM from the `ml` extra, and the `vos` command as a way to reach VOSpace:
  the Python `vos` client is used.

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

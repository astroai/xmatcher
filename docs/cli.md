# xmatcher command-line reference

The `xmatcher` CLI cross-matches astronomical catalogues held in local files,
remote TAP/VizieR services and partitioned HATS trees, and manages the local
HATS cache. Every subcommand prints its own options with
`xmatcher COMMAND --help`; `xmatcher match --help` lists the common options
and `xmatcher match --help-all` every option (`xmatcher --help-all` prints the
full help of every command). This page follows that output.

---

## Command syntax

```bash
xmatcher [GLOBAL_OPTIONS] COMMAND [COMMAND_OPTIONS] [ARGUMENTS...]
```

When the first positional argument is not a subcommand name, `xmatcher` runs
`xmatcher match`:

```bash
# These two invocations are identical:
xmatcher a.parquet b.csv -r 1.5
xmatcher match a.parquet b.csv -r 1.5
```

---

## Global options

Every subcommand accepts these options, before or after the subcommand name
(except `--config`, as noted). A numeric option outside its range (a zero
worker count, a negative rate limit, ...) is a usage error: the command names
the option and exits with status 2.

| Option | Default | Description |
|---|---|---|
| `-h`, `--help` | | Show help and exit. |
| `-v`, `--verbose` | `0` | Increase log verbosity (`-v` for INFO, `-vv` for DEBUG). |
| `--config CONFIG_FILE` | bundled, with `~/.config/xmatcher/xmatcher.yaml` and `./xmatcher.yaml` merged over it | Path to a custom `xmatcher.yaml`, used alone. `convert`, `qa-hats` and `qa-match` do not read the catalogue configuration and reject `--config`. |
| `--no-color` | | Disable ANSI colour output. Colour is also off when `NO_COLOR` or `XMATCHER_NO_COLOR` is set, or when the output is not a terminal. |
| `--version` | | Print the version and exit. |

---

## Exit status

| Status | Meaning |
|---|---|
| `0` | Success. |
| `1` | The operation failed: a catalogue could not be resolved, read or matched, a download failed, an output exists and is refused, or (for `search` and `discover`) nothing was found. |
| `2` | Usage error: an unknown option, an invalid value or option combination (including those the library rejects as `OptionError`), or a configuration that cannot be loaded. |
| `130` | Interrupted (Ctrl-C). |
| `141` | The reader of standard output went away, as in `xmatcher ... \| head`. |

The check commands use the same convention: `qa-hats`, `qa-match` and
`doctor` exit `0` when the check passes (or warns), `1` when it fails, and
`2` when it cannot run.

---

## Subcommands

| Command | Purpose |
|---|---|
| [`match`](#xmatcher-match) | Cross-match catalogues (files, HATS directories, configured names, or explicit identifiers). |
| [`list`](#xmatcher-list) | List configured catalogues, aliases, and registered HATS catalogues. |
| [`describe`](#xmatcher-describe) | Show columns, access information and defaults for a catalogue. |
| [`discover`](#xmatcher-discover) | Browse tables and inspect schemas on a remote TAP endpoint. |
| [`search`](#xmatcher-search) | Search every known TAP endpoint for table names matching a substring. |
| [`adopt`](#xmatcher-adopt) | Probe a remote TAP table, or draft from a HATS tree, and append an entry to `~/.config/xmatcher/xmatcher.yaml`. |
| [`sync`](#xmatcher-sync) | Mirror remote TAP or HATS catalogues into the local HATS cache. |
| [`project-hats`](#xmatcher-project-hats) | Write a narrower HATS tree retaining only specified columns. |
| [`export-hats`](#xmatcher-export-hats) | Flatten a configured, synced or local HATS catalogue to one `.parquet` or `.fits` file. |
| [`qa-hats`](#xmatcher-qa-hats) | Check a local HATS catalogue in bounded memory and write a PASS/WARN/FAIL report. |
| [`qa-match`](#xmatcher-qa-match) | Summarise and check a pairwise match result (separations, matched fraction, ambiguity). |
| [`convert`](#xmatcher-convert) | Convert a local catalogue between FITS, Parquet, HATS and CSV, in any direction. |
| [`completion`](#xmatcher-completion) | Emit a shell completion script for `bash`, `zsh`, or `fish`. |
| [`doctor`](#xmatcher-doctor) | Compare the active configuration with the bundled baseline and report drift. |
| `help` | Print the top-level help, or one command's help (`xmatcher help sync`). |

---

## `xmatcher match`

Matches two or more catalogues by sky position (fixed radius, positional
errors or error ellipses), with optional proper-motion epoch propagation,
likelihood ratios, Bayesian scores or machine-learning classifiers, or by
identifier columns.

### Synopsis

```bash
xmatcher match CATALOGUE1 CATALOGUE2 [CATALOGUE ...] [options]
```

`xmatcher match --help` shows the common options; `--help-all` shows them all.

### Positional arguments

- `catalogues`: two or more catalogue specifications:
  - Local files: `.parquet`, `.csv`, `.tsv`, `.tab`, `.fits`, `.fit`, `.fts`;
    CSV and FITS files may be gzip-compressed (`.csv.gz`, `.tsv.gz`, `.fits.gz`).
  - HATS directories: path to a local HATS tree or collection.
  - Configured catalogue names or aliases, matched case-insensitively: `gaia`,
    `allwise`, `twomass`, `des_dr2`, `ps1`, etc. (`xmatcher list --aliases`).
  - Explicit identifiers: `vizier:<id>` (e.g. `vizier:II/349/ps1`),
    `tap:<endpoint>/<table>` (e.g. `tap:noirlab/nsc_dr2.object`), or
    `hats:<url-or-registry-name>` (`https://...`, `vos:...`, `s3://...`,
    `hf://datasets/...`, or a registry name; see [HATS sources](hats-sources.md)).

### Sky coordinates and match radius

| Option | Default | Description |
|---|---|---|
| `-r ARCSEC`, `--radius-arcsec ARCSEC` | `1.0` | Maximum angular separation between counterparts, in (0, 648000] arcseconds. |

The coordinate columns of each catalogue are inferred, or named with
`--ra-column-N` and `--dec-column-N` (see [catalogue options](#catalogue-options)).

### Counterpart criteria

| Option | Default | Description |
|---|---|---|
| `--match-method METHOD` | `angular-separation` | Methods include `angular-separation`, `scaled-positional-errors`, `error-ellipse`, `likelihood-ratio`, `ml`, `xgb`, `auf` and `macauff`. |
| `--max-normalized-offset N` | `3.0` | Dimensionless threshold. With scaled positional errors it multiplies the sum of the two radial positional errors. With error ellipses it bounds the Mahalanobis distance. The angular radius applies to both. |

### Match selection and output catalogue

| Option | Default | Description |
|---|---|---|
| `--matches best\|all\|unique\|mutual` | `best` for pairwise matching, `all` for `ray-union` | Keep the best-ranked eligible match per source of catalogue 1, all eligible matches, a one-to-one assignment (`unique`) in which each source of either catalogue appears at most once, or only the pairs that are the best match of both their sources (`mutual`, as STILTS `find=best`). The method determines the ranking. |
| `--post-match-filter SQL` | none | SQL condition applied to selected matches. A rejected best match leaves the primary source without a retained counterpart. With three or more catalogues, only with `--keep-rows matched`. |
| `--extra-distance-columns COLUMN:WEIGHT,...` | none | Rank eligible pairs using sky position and weighted column differences (e.g. `g:0.5,bp_rp:0.3`). Not with `--keep-rows all-sources` or `--union` of three or more catalogues. |
| `--keep-rows ROWS` | `matched` (`all-sources` with `--union`) | Select output rows after match selection. See the table below. |
| `--union` | off | Include unmatched sources from all inputs. Use `--keep-rows all-sources` if you set row selection explicitly. |
| `--fof` | off | Group sources linked by chains of matches (Friends-of-Friends). Retain groups containing a source from catalogue 1. Only `--matches all`. `--fof`, `--union` and `--nway` exclude each other (a usage error). |
| `--nway` | off | Bayesian N-way association (`nway_match`): one row per counterpart hypothesis of each catalogue-1 source with `p_match`, `log_lr`, `p_any` and `nway_best` (`--matches best` keeps each source's best). Reads `--prior-columns`, `--lr-magnitude-column` (or `--lr-magnitude-column-N`), `--lr-primary-magnitude-column` and `--lr-counterpart-fraction`; other match options are an error. |
| `--diagnostics` | off | Add each pair's ambiguity columns, counted over every admitted candidate: `n_within`, `second_sep_arcsec`, `shared_right_count` and `chance_match_prob` (see [algorithms §4](algorithms.md#4-score-columns)). Two catalogues, in-memory engines. |
| `-o FILE`, `--output FILE` | CSV on stdout | Output path (`.parquet`, `.csv`, `.fits`, `.hats`). An existing file is overwritten unless `--no-clobber` is given. |

| `--keep-rows` | Python `keep_rows` | Rows retained |
|---|---|---|
| `matched` | `matched` | Matched rows only. |
| `all-sources` | `all-sources` | Matched rows and unmatched sources from both catalogues. |
| `all-from-1` | `all-from-1` | Every row from catalogue 1, with counterpart fields where available. |
| `all-from-2` | `all-from-2` | Every row from catalogue 2, with counterpart fields where available. |
| `unmatched-1` | `unmatched-1` | Rows from catalogue 1 without a retained match. |
| `unmatched-2` | `unmatched-2` | Rows from catalogue 2 without a retained match. |

`ray-anchor` uses its fixed output layout of one row per source in the
first catalogue. See its [engine limits](ray-anchor.md#limits).

### Proper motion and coordinate epoch

| Option | Default | Description |
|---|---|---|
| `--target-epoch JYEAR` | none | Propagate positions with available motion measurements to this Julian-year epoch, for example `2016.0`. |
| `--require-motion` | off | Fail when a row cannot be moved to `--target-epoch` because it has no proper motion or no epoch. By default it keeps its catalogue position, with a warning. |
| `--pairwise-epochs` | off | Instead of one target epoch, compare each pair at the epoch of its row in the catalogue without proper motions (for example 2MASS `jdate`), adding the annual parallax when that catalogue was observed from the Earth (`observer=earth`). Matcher `angular-separation`, two catalogues. |
| `--pm-prior` | off | Add estimated drift uncertainty for sources lacking measured proper motions (Wilson 2023), including rows of a catalogue with proper motions whose motion is missing. Requires `--target-epoch`. |
| `--pm-prior-magnitude-column COL` | none | Magnitude column used to refine the proper-motion drift dispersion. Requires `--pm-prior`. |

### Match by source identifier

| Option | Default | Description |
|---|---|---|
| `--id-join` | off | Match rows with equal source identifiers, named by `--id-column-1` and `--id-column-2` (or the catalogues' configured `id_column`). |

### Remote cone search

Supply `--cone-ra-deg`, `--cone-dec-deg` and `--cone-radius-deg` together
to select the region to retrieve from a remote catalogue.

| Option | Description |
|---|---|
| `--cone-ra-deg DEG` | Right ascension of the search centre, in degrees. |
| `--cone-dec-deg DEG` | Declination of the search centre, in degrees. |
| `--cone-radius-deg DEG` | Angular radius of the remote search region, in degrees. |
| `--endpoint NAME_OR_URL` | TAP endpoint for ad-hoc table IDs, as a configured name or URL. |

With no remote table among the catalogues these options are refused: they select what is
downloaded, not which rows of a local file or HATS tree are matched.

### Catalogue options

A setting of catalogue `N` (1, 2, 3, ...) is the flag `--KEY-N VALUE` (or
`--KEY-N=VALUE`): the Python keyword `KEY_N` with dashes. `--ra-column-3 RAdeg`
is `ra_column_3="RAdeg"`, and the same syntax serves any number of catalogues.
A flag for a catalogue that was not given (`--epoch-3` with two inputs) is a
usage error.

| `KEY` | Value |
|---|---|
| `ra-column`, `dec-column` | Coordinate columns (default: inferred). |
| `id-column` | Identifier column, for `--id-join` and `ray-anchor`. |
| `frame` | Declared coordinate frame (default `icrs`); the catalogues of one match must declare the same frame. |
| `ra-err-column`, `dec-err-column`, `corr-column` | Positional uncertainty columns and their correlation. The RA uncertainty is the east component on the tangent plane (it includes the cosine of declination). |
| `pos-err-units` | Unit of the uncertainty columns: `arcsec` (default), `mas`, `arcmin` or `deg`. |
| `default-pos-error-arcsec` | Uncertainty for rows without one. |
| `epoch` | Coordinate epoch, in Julian years. |
| `epoch-column`, `epoch-unit` | Per-row epoch column and what it holds (`jyear`, `jd` or `mjd`). |
| `observer` | `barycentric`, or `earth` for positions seen from the Earth at each row's epoch (they carry the annual parallax). |
| `pm-ra-column`, `pm-dec-column`, `parallax-column`, `radial-velocity-column` | Motion columns for epoch propagation (east component for RA). |
| `columns` | Comma-separated columns to read and keep. The columns the match reads are always kept; an unknown name is an error. Not yet supported for HATS inputs. |
| `lr-magnitude-column` | Magnitude column of secondary catalogue `N` for likelihood-ratio matching and `--nway`. |

```bash
xmatcher match xray.fits optical.parquet --match-method scaled-positional-errors \
    --ra-err-column-1 ra_err --dec-err-column-1 dec_err --pos-err-units-1 arcsec \
    --ra-err-column-2 e_RAJ2000 --dec-err-column-2 e_DEJ2000 --pos-err-units-2 arcsec
```

### Bayesian match probabilities

| Option | Default | Description |
|---|---|---|
| `--probabilistic` | off | Add a Bayesian match probability (`p_match`) to selected pairs. Both catalogues need positional uncertainties. |
| `--prior-columns COLS` | empty | Shared magnitude columns whose differences enter `p_match`, for example `g,r`. |

### Photometry and likelihood ratios

| Option | Default | Description |
|---|---|---|
| `--lr-magnitude-column COL` | none | Magnitude column of every comparison catalogue for likelihood-ratio matching; `--lr-magnitude-column-N COL` names catalogue `N`'s. With `--match-method likelihood-ratio` and three or more inputs this runs one [N-way association](api.md#nway_match). Likelihood ratios need positional errors (or `--default-pos-error-arcsec-N`) on every catalogue. |
| `--lr-primary-magnitude-column COL` | none | Use comparison magnitude minus primary magnitude as the likelihood-ratio photometric term (e.g. supply `G` for W1 − G). |
| `--lr-counterpart-fraction FRACTION` | fitted | Prior fraction of primary sources expected to have a counterpart in a comparison catalogue (0–1). Without it the fraction is fitted by maximum likelihood, for each catalogue. |
| `--ml-color-columns COLS` | none | Photometry columns for `ml` or `xgb` (required by both). |
| `--ml-model-path PATH` | none | Random Forest model file: loaded when it exists, else written after training. An existing file must be an xmatcher model for the same matcher and feature list, or the match fails; a new one is written atomically with its matcher, features, radius and version. A pickle: use only files you trust. |
| `--xgb-model-path PATH` | none | As `--ml-model-path`, for the XGBoost model. |
| `--macauff-magnitude-columns COLS` | none | Shared magnitude columns for `macauff` photometric likelihoods. The default scatter is 0.1 mag when magnitude errors are unavailable. |

### Execution engine

| Option | Default | Description |
|---|---|---|
| `--engine ENGINE` | `auto` | `auto` is `fast`, the in-memory spherical search; it never selects STILTS. `torchsky` runs a direct angular or scaled-error search. `astropy` and `stilts` use their respective matchers. `ray` distributes pair matching, `ray-union` keeps sources across all inputs, and [`ray-anchor`](ray-anchor.md) emits one row per source in the first catalogue. |

### HATS output and local memory

| Option | Default | Description |
|---|---|---|
| `--hats-split-rows INT` | `100000` | Row count above which HATS writers subdivide a HEALPix cell: HATS outputs of the in-memory and bounded-memory paths, and TAP tables mirrored to HATS. `ray-union`/`ray-anchor` tasks follow the input trees' partitions (re-tile an input with `xmatcher convert --hats-split-rows`). |
| `--memory-budget-bytes INT` | none | Memory budget for two local CSV or Parquet catalogues. Above this size the match uses temporary files. With HATS or remote inputs, or three or more catalogues, it is an error. |
| `--scratch-dir PATH` | system temp | Parent directory for memory-limited matching. Its work there is checkpointed: rerunning an interrupted command resumes it. |
| `--partition-order ORDER` | `auto` | Sky partition order for memory-limited matching, from 0 to 12 or `auto`. |

### Distributed HATS matching

These options apply to `--engine ray-union` and `--engine ray-anchor`, except
where the table says otherwise.

| Option | Default | Description |
|---|---|---|
| `--no-sync` | off | Do not mirror remote inputs; require existing cached HATS copies. Local files are still converted to HATS. |
| `--force-sync` | off | Mirror the remote inputs again, whatever the cache holds. |
| `--sync-workers COUNT` | `8` | Parallel downloads while mirroring. |
| `--rate-limit-rps FLOAT` | `cache.rate_limit_rps`, else `1.0` | Requests/sec rate limit when mirroring remote catalogues. |
| `--cache-root PATH` | `XMATCHER_CACHE_ROOT`, then `cache.root`, then `~/.cache/xmatcher` | Durable cache root for mirrored HATS catalogues. |
| `--task-rows INT` | `2000000` | Target rows per Ray chunk task. |
| `--max-combinations-per-source INT` | `10000` | Maximum counterpart combinations per source with `ray-union`. |
| `--chunk-memory-gib FLOAT` | `8.0` | Largest estimated task memory in GiB (input pools and one output block, from the column types). |
| `--anchor-id-name COL` | `source_id` | Output name of the anchor catalogue's ID column (`ray-anchor` only). |
| `--anchor-partitions ORDER/PIX,…` | all | Process only these anchor HATS partitions, e.g. a pilot (`ray-anchor` only); `hats.properties` names the subset as `xmatcher_anchor_partitions`. |
| `--read-threads INT` | `8` | Partition files read concurrently within one task (`ray-anchor` only). |
| `--task-memory-scale FLOAT` | `1.0` | Reserve this multiple of each task's estimated peak memory as Ray `memory` (`ray-union` and `ray-anchor`); a largest reservation that no running worker can hold stops a run on this machine, and is a warning on a remote cluster; `0` schedules by CPU only. |
| `--retries INT` | `0` | Driver-level retries after a backoff; mirror gaps refill incrementally and finished chunks are skipped (`ray-union` only). |
| `--fresh-after DAYS` | always probe | Skip the mirror change-probe for copies fully synced within this many days. |
| `--min-free-gib FLOAT` | `10.0` | Fail fast when the cache root or output filesystem has less free space than this many GiB. `XMATCHER_MIN_FREE_GIB`, or `cache.min_free_gib` in the configuration, sets another default; 0 turns the check off. |

### Run control

| Option | Default | Description |
|---|---|---|
| `--plan` | off | Resolve the inputs as the match would and print what it would read and write, without matching or downloading. A run that would be refused before it reads any rows (an output of unknown format, a remote catalogue without a region, a missing ID column) is refused here with the same message and status. |
| `--summary-json FILE` | none | Write a JSON record of the run (or of the `--plan`) to `FILE`; `-` writes it to stdout, which needs `-o` or `--plan` (the matched rows go to stdout otherwise). `FILE` cannot be an input or the output, and its directory must exist. |
| `-q`, `--quiet` | off | Print no progress and no summary line. Errors and warnings still print. |
| `--no-clobber` | off | Refuse to replace an existing output: exit 1 before matching. |
| `--help-all` | | Print the help with every option and exit. |

The summary line on stderr gives the rows and the elapsed time: `812 rows
written to out.parquet in 2.4 s.` or, for CSV on stdout, `812 rows in 2.4 s.`

`--plan` reports the match method (`operation`), the engine and the route
(`local`, `spill`, `hats-native`, `cds-xmatch`, `tap-self-join`, `download` for
a pairwise match; `sequential`, `fof`, `nway`, `ray-union` or `ray-anchor`
otherwise). For each input it reports the resolved source (kind, location,
coordinate and id columns, frame, epoch), the columns the match reads and their
role, the kept columns, the row count (from Parquet, FITS or HATS metadata; a
CSV is counted) and the file size with the projected bytes read. It also
reports the output path, format, whether it exists (`null` for a `vos:` output,
which is not looked up) and the output schema. The schema comes from running
the same match on empty copies of the local inputs, so it is the schema the run
writes. It is `null`, with `columns_note` giving the reason, for remote or HATS
inputs and for the distributed engines.

```bash
xmatcher match targets.csv gaia -r 1 -o out.parquet --plan
xmatcher match a.parquet b.csv -o out.parquet --plan --summary-json - | jq .output.columns
```

The run record of `--summary-json` has `status`, `operation`, `inputs`,
`engine`, `output`, `rows`, `pairs`, `matched_fraction`, the median, 95th
percentile and largest separation with the checks of
[`qa-match`](#xmatcher-qa-match) (`qa_status`), `wall_seconds`, and
`warnings` (the warnings logged during the run). A result without separations
(an id join, Friends-of-Friends bundles, N-way hypotheses) reports `rows` only.

---

## `xmatcher list`

Lists every catalogue in the active configuration. Names and aliases are
matched case-insensitively by every command, and explicit identifiers
(`vizier:<id>`, `tap:<endpoint>/<table>`, `hats:<url>`) need no configuration
entry.

```bash
xmatcher list [--aliases] [--hats [--refresh]]
```

### Options

| Option | Description |
|---|---|
| `--aliases` | Also print alias → catalogue mappings. |
| `--hats` | List the HATS catalogues registered in the IVOA registry. A snapshot is cached for 7 days and used when the registry cannot be reached (see [HATS sources](hats-sources.md)). |
| `--refresh` | With `--hats`, query the registry now instead of using the cached snapshot. |

---

## `xmatcher describe`

Prints columns, coordinate conventions, access method and defaults for a
configured catalogue name or alias, or for an explicit `vizier:<id>`,
`tap:<endpoint>/<table>` or `hats:<url-or-name>` identifier. An identifier is
resolved exactly as `xmatcher match` resolves it: a table that a configured
entry already covers is described as that entry; any other is described from
what resolution learns (a TAP table's schema, a HATS tree's location) without
being saved.

```bash
xmatcher describe <name-or-identifier>
```

### Example

```bash
xmatcher describe gaia
xmatcher describe nsc
xmatcher describe vizier:II/349/ps1
xmatcher describe tap:noirlab/nsc_dr2.object
```

---

## `xmatcher discover`

Lists the tables on a remote TAP endpoint, or dumps the schema of one table.

```bash
xmatcher discover <endpoint> [--schema TABLE] [--json]
```

### Arguments & options

- `endpoint`: short name (`vizier`, `noirlab`, `gaia`, `cadc`), a configured
  archive name (e.g. `noao_datalab`, or `archive/service`), or a full TAP
  endpoint URL. The credentials of the archive serving the endpoint are used.
- `--schema TABLE`: print column names, types and descriptions for one table,
  and a suggested `xmatcher.yaml` snippet.
- `--json`: print the table list (or, with `--schema`, the columns, the
  guessed coordinate columns and the suggested entry) as JSON on stdout.

---

## `xmatcher search`

Searches every known TAP endpoint for tables whose name contains a substring.
The endpoints are the public short names and the configured archives, each
URL once, queried concurrently with the configured archive's credentials.
An endpoint that fails or does not answer within `--timeout` is reported by
name; the command exits with status 1 when no table matched.

```bash
xmatcher search [pattern] [--json] [--timeout SECONDS]
```

`pattern` defaults to `*` (all tables).

| Option | Default | Description |
|---|---|---|
| `--json` | off | Print each endpoint's matching tables, or its error, as JSON on stdout. |
| `--timeout SECONDS` | `30` | Give up on an endpoint after this many seconds. |

### Example

```bash
xmatcher search gaia
xmatcher search des --json --timeout 10
```

---

## `xmatcher adopt`

Probes a remote TAP table, or reads a HATS tree's metadata, and appends a
catalogue entry to `~/.config/xmatcher/xmatcher.yaml`, which is merged over
the bundled configuration.

```bash
xmatcher adopt <endpoint> <table> [--name NAME] [--alias ALIAS] [--dry-run]
xmatcher adopt hats <path-or-url> [--name NAME] [--alias ALIAS] [--dry-run]
```

- `endpoint`: short name (`vizier`, `noirlab`, `gaia`, `cadc`), a configured
  archive name, a full TAP URL, or `hats`. The table is probed with the
  serving archive's credentials. An endpoint that no configured archive
  serves gets a new archive block in the user configuration (named after the
  public short name, else `tap_<host>`).
- `table`: table id (e.g. `II/349/ps1` or `ls_dr10.tractor`); with `hats`, a
  local tree path or a remote HATS tree (`http(s)://`, `vos:`, `s3://` or
  `hf://`).

With `hats`, the entry is drafted from the tree's `properties` (coordinate,
id and epoch columns, `hats_nrows`, `obs_collection`) and, for a local tree,
its `dataset/_common_metadata` schema (motion, parallax and positional-error
columns). A local tree with a sync record gets the upstream URL as
`access_identifier` and the path in `local_paths`; otherwise the path is the
`access_identifier`; a local tree whose sync record shows an unfinished
re-sync is refused. Fields that metadata cannot confirm (units, epochs) are
printed as `# unverified:` lines. Nothing is written to the tree.

### Options

| Option | Default | Description |
|---|---|---|
| `--name NAME` | derived from the table id | Catalogue key to write. |
| `--alias ALIAS` | none | Short alias pointing at the new catalogue. |
| `--dry-run` | off | Print the YAML snippet without writing the user configuration. |

---

## `xmatcher sync`

Mirrors remote catalogues (TAP tables, or HATS trees over HTTP(S), `vos:`,
`s3://` or `hf://`) into the durable cache root as HATS. Later runs re-sync
incrementally.

```bash
xmatcher sync <catalogues...> [options]
```

`catalogues` are configured names or aliases, explicit `vizier:<id>` /
`tap:<endpoint>/<table>` identifiers, or `hats:` identifiers (URLs or registry
names). The command exits with status 1 if any file or page failed. A
catalogue served in place by a verified read-only community copy or
`local_paths` entry is reported as such and not downloaded; a cache or
replica root inside a read-only root is refused.

### Options

| Option | Default | Description |
|---|---|---|
| `--rate-limit-rps FLOAT` | catalogue `sync.rate_limit_rps`, else `cache.rate_limit_rps`, else `1.0` | Requests/sec per remote host; `0` disables throttling. |
| `--force` | off | Refetch every file or page, ignoring the incremental manifest. |
| `--cache-root PATH` | as for `match` | Durable cache root for mirrored HATS catalogues. |
| `-o DIR`, `--output-dir DIR` | none | Mirror one remote HATS catalogue straight into `DIR` as a flat HATS tree, downloading to `.part` files and resuming cleanly. The cache, replica and community roots are not used (`--cache-root` is a usage error), and the free-space check applies to `DIR`. `DIR` may not hold another catalogue's or release's mirror unless `--force` is given, and readers refuse it until a sync has finished (`sync.json` records `fetched_at`). |
| `--workers INT` | `8` | Parallel download workers. |
| `--hats-split-rows INT` | `100000` | Subdivide a HEALPix cell above this row count when a TAP table is converted to HATS. A table already mirrored keeps its partitions unless `--force` fetches it again. |
| `--max-rows N` | `1000000` | Refuse a TAP table with more rows than this, before downloading any. A larger limit is remembered for later syncs of the same table. |
| `--fresh-after DAYS` | always probe | Skip the change-probe for copies fully synced within this many days. |
| `--min-free-gib FLOAT` | `10.0` | Fail fast when the cache root (or `--output-dir`) has less free space than this many GiB. `XMATCHER_MIN_FREE_GIB`, or `cache.min_free_gib` in the configuration, sets another default; 0 turns the check off. |

---

## `xmatcher project-hats`

Writes a narrower HATS tree that keeps only the requested columns. The
partition layout and row counts, including zero-row partitions, are
preserved. The output must not overlap the input.

```bash
xmatcher project-hats <source> <output> --columns <col1,col2,...> [options]
```

`source` is a configured name or alias, a HATS URL, or a local HATS directory;
`output` is the destination HATS directory. A plain local file (Parquet, FITS,
CSV) is refused: convert it with
[`xmatcher convert`](#xmatcher-convert) (`--columns` selects columns there too).

### Options

| Option | Default | Description |
|---|---|---|
| `--columns COLS` | required | Comma-separated columns to retain. |
| `--no-sync` | off | Do not mirror a remote source; require an existing cached copy. |
| `--resume` | off | Resume an interrupted projection; requires a matching `project.state`. |
| `--overwrite` | off | Replace an existing HATS output, once the source and the columns are checked. |
| `--cache-root PATH` | as for `match` | Durable cache root for mirrored HATS catalogues. |
| `--hats-split-rows INT` | `100000` | Subdivide a HEALPix cell above this row count when a TAP source is mirrored to HATS. |
| `--rate-limit-rps FLOAT` | `1.0` | Requests/sec when projecting an HTTPS HATS tree directly; `0` disables throttling. |

---

## `xmatcher export-hats`

Flattens one HATS catalogue into a single Parquet or FITS file. Use it for a
catalogue known to the configuration or the cache:

- a local HATS directory (with a `properties` file; a plain Parquet file or
  directory is refused);
- a configured HATS name or alias, or a `hats:` identifier. A remote tree must
  already be mirrored by `xmatcher sync` under the default cache root
  (`$XMATCHER_CACHE_ROOT` or its fallback); `export-hats` does not download
  and has no `--cache-root` option.

A tree with no data partitions exports as an empty file with its schema only
when its properties declare `hats_nrows=0`; otherwise its data is missing and
the command fails.

Parquet output is a Polars scan over the Npix partitions written by a
streaming sink. FITS output (`.fits`, `.fit` or `.fts`) is written in one
bounded-memory pass by the same writer as [`xmatcher convert`](#xmatcher-convert).
The `_healpix_29` index column is dropped unless `--keep-healpix29` is given
(with `--columns`, it is kept only if listed). An existing output is refused
unless `--overwrite` is given; it is then replaced only once the new file is
complete. Keep survey-scale catalogues partitioned (HATS) when a single file
is not required.

```bash
xmatcher export-hats <source> <output.parquet|output.fits> [--columns col1,col2,...] [--keep-healpix29] [--overwrite]
```

```bash
xmatcher export-hats ./gaia_core.hats gaia_core.parquet
xmatcher export-hats ./gaia_core.hats gaia_core.fits --columns Source,RA_ICRS,DE_ICRS --overwrite
```

### Options

| Option | Default | Description |
|---|---|---|
| `--columns COLS` | all | Comma-separated columns to retain. |
| `--keep-healpix29` | off | Keep the HATS `_healpix_29` index column. |
| `--overwrite` | off | Replace an existing output. |

---

## `xmatcher qa-hats`

Checks a local HATS v0 or v1.0 catalogue (or the primary catalogue of a local
collection) in bounded memory and prints the verdict of six layers, PASS, WARN
or FAIL, with every finding. `--output-dir` also writes the full report, as
`qa_report.json` and `QA_REPORT.md`; `--json` prints it instead.

1. Structure: `hats.properties` or `properties`, NESTED ordering, and the
   partition index (`partition_info.parquet` or `.csv`) against the Parquet
   files: the same partitions, and each row's `Dir`, `Nfiles`, `count`,
   `file_size` and `file_loc` matching the files. When a tree has more than
   one index, they must agree, and `dataset/_metadata` must list the same
   partitions and rows. Also one schema across all files (with the
   exact number of files that differ), photometry stored as text (columns
   named after a magnitude or flux whose text reads as decimal numbers), the
   columns of `hats_cols_default` and the suffix of `hats_npix_suffix`,
   the row count against `hats_nrows`, and whether polars, xmatcher, `hats`
   and `lsdb` can open the tree. A reader error fails the layer; only a legacy
   tree with no `hats.properties`, which `hats` 0.12 and later cannot open,
   is skipped. A file that is unreadable or lacks a column of the others is
   reported here and left out of the layers below, which check the rest.
2. Coordinates and HEALPix: finite RA/Dec in range, `_healpix_29` against
   `cdshealpix`, rows outside their partition (allowed in a margin cache),
   and the footprint.
3. Identifiers: the key (`--id-columns`, else `hats_cols_survey_id`) is non-null
   and unique within and across partitions. A column that only looks like an
   identifier (`object_id`, ...) is a warning when it repeats. Above 4 million
   rows the check across partitions samples the identifiers, and
   `--sample-parts` leaves partitions out; the layer warns in both cases.
4. Astrometry and epochs: epochs outside 1900 to 2100 (a declared one is then
   not used), an epoch column without values, and placeholder values,
   positional error quantiles (from RA/Dec error column pairs, or the columns
   given a positional `--column-kind`), positive-definite covariances and,
   with `--gaia-ref`, the sign of high proper motions. The positions are dated
   by `--epoch-column`, else `--epoch`, else `hats_coordinate_epoch`, else a
   column named like an epoch (`mjd`, `ref_epoch`, ...), whose failure is only
   a warning. The format of the epoch column is detected from the first real
   values, never from placeholders.
5. Photometry: finite fractions, quantiles and placeholder values for every
   band, and, with `--gaia-ref`, a bright-star colour check.
6. Usability: a 60-arcsecond cone search through the partition index (the
   partitions the cone overlaps, neighbours included, must return the row at
   its centre), a column projection and, with `--expect-acl`, the POSIX
   world-access policy of every directory and file of the tree.

Layer 1 reads every partition; `--sample-parts` limits the row-level layers
to a deterministic sample. The exit status is `0` for PASS or WARN, `1` when
any layer fails, and `2` when the check cannot run: a directory that is not a
HATS catalogue, a `--gaia-ref` that is not one or is incomplete, a read-only
output directory, or an invalid option, such as a column name that is not in
the files. The same
checks run from Python as `xmatcher.qa_hats` (see the
[API](api.md#hats-quality-checks)).

```bash
xmatcher qa-hats <hats_dir> [options]
```

```bash
xmatcher qa-hats ./survey.hats
xmatcher qa-hats /arc/projects/hats/gaia/dr4 --output-dir ./qa/gaia_dr4 --expect-acl public
xmatcher qa-hats /arc/projects/hats/ps1/otmo --output-dir ./qa/ps1 \
    --id-columns objID --epoch-column epochMean --epoch-format mjd \
    --gaia-ref /arc/projects/hats/gaia/dr4 --sample-parts 64 --ps1-ndet-audit
```

### Options

| Option | Default | Description |
|---|---|---|
| `-o DIR`, `--output-dir DIR` | none | Also write `qa_report.json` and `QA_REPORT.md` to this directory. |
| `--json` | off | Print the full report as JSON on stdout. |
| `--id-columns COLS` | `hats_cols_survey_id` | Comma-separated identifier column(s) for the layer 3 uniqueness check. |
| `--phot-columns COLS` | by name | Comma-separated photometric columns for the layer 1 type and layer 5 checks. |
| `--err-columns COLS` | by name | Comma-separated photometric error or inverse-variance columns for layer 5. Positional errors come from RA/Dec error column pairs or a positional `--column-kind`. |
| `--column-kind COL=KIND` | by name | What column `COL` holds, overriding its name, `--phot-columns` and `--err-columns`; repeatable. `KIND` is `mag` or `flux` (photometry), `phot_error` or `phot_ivar` (photometric error or inverse variance), `pos_error_mas`, `pos_error_arcsec`, `pos_error_deg` or `pos_ivar_deg2` (positional error in that unit, or inverse variance in 1/deg²), or `ignore` (no photometric or positional check). |
| `--epoch JYEAR` | `hats_coordinate_epoch` | The catalogue's coordinate epoch in Julian years. |
| `--epoch-column COL` | none | Column with the epoch of each row's position. |
| `--epoch-format jyear\|mjd\|jd` | detected | What `--epoch-column` holds. |
| `--gaia-ref GAIA_HATS` | none | A local Gaia HATS catalogue for the proper-motion sign and colour checks. |
| `--sample-parts N` | all | Check N partitions, chosen deterministically, in layers 2 to 6. |
| `--expect-acl public\|private` | none | Require world read access (`public`: `o+rX`) or none (`private`: `o-rwx`). |
| `--ps1-ndet-audit` | off | Tabulate Pan-STARRS `nDetections`/`nStackDetections` against finite photometry. |
| `--ra-column COL`, `--dec-column COL` | `hats_col_ra`, `hats_col_dec` | Coordinate columns. |

### Gaia reference checks

The thresholds of the `--gaia-ref` checks, which they need. Each option is a
field of `xmatcher.GaiaChecks` with a `gaia-` prefix and dashes:
`--gaia-pm-min-mas-yr` sets `pm_min_mas_yr`.

| Option | Default | Description |
|---|---|---|
| `--gaia-pm-min-mas-yr MAS_YR` | `50` | Layer 4 proper-motion sign check: Gaia stars moving faster than this. |
| `--gaia-pm-radius-arcsec ARCSEC` | `1.5` | Match radius of the sign check. |
| `--gaia-pm-unknown-epoch-radius-arcsec ARCSEC` | `5` | Match radius of the sign check when the catalogue's epoch is unknown. |
| `--gaia-locus-radius-arcsec ARCSEC` | `1` | Layer 5 colour locus: match radius. |
| `--gaia-locus-g-min MAG`, `--gaia-locus-g-max MAG` | `15`, `18` | Layer 5 colour locus: Gaia stars with G between these. |
| `--gaia-locus-max-abs-median MAG` | `10` | Warn on a band whose \|band − G\| median exceeds this. |
| `--gaia-locus-max-mad MAG` | `5` | Warn on a band whose band − G MAD exceeds this. |
| `--gaia-max-matches N` | `50000` | Stop each check after this many matched stars. |

---

## `xmatcher qa-match`

```bash
xmatcher match a.parquet b.parquet -r 1.5 --diagnostics -o matches.parquet
xmatcher qa-match matches.parquet -r 1.5
xmatcher qa-match matches.parquet --json > summary.json
```

Reads any result with a `sep_arcsec` column (`.parquet`, `.csv`, `.fits` or
`.hats`) and reports `rows`, `pairs` (rows with a separation), and the median,
95th percentile and largest separation. When the join kept unmatched sources,
`matched_fraction` is the fraction of that catalogue's sources (the first
catalogue's, for `--keep-rows all-sources`) that have a counterpart, each
counted once; a result with matched pairs only cannot tell, and has none. For a
match run with `--diagnostics` it adds `crowded_fraction` (pairs whose source
had several candidates), `shared_counterpart_fraction` (pairs whose counterpart
several sources admitted), `likely_chance_fraction` (`chance_match_prob` above
0.05) and the median `chance_match_prob`. A statistic that is not finite is
`null` in the `--json` report.

| Check | FAIL or WARN when |
|---|---|
| `pairs` | WARN: the result holds no matched pair. |
| `separations` | FAIL: a separation is negative or not finite. |
| `radius` (with `-r`) | FAIL: a separation exceeds the radius. |
| `diagnostics` | FAIL: a pair lacks its diagnostics or has one out of range. |
| `crowding` | WARN: more than 10% of pairs had several candidates; position alone identifies counterparts poorly there (use `--match-method likelihood-ratio` or `--extra-distance-columns`). |

The exit status is 0 for PASS or WARN, 1 for FAIL, and 2 when the check
cannot run (an unreadable file, or a result without `sep_arcsec`).

| Option | Default | Description |
|---|---|---|
| `-r ARCSEC`, `--radius-arcsec ARCSEC` | none | Check every separation against the match radius. |
| `--json` | off | Print the summary as JSON on stdout. |

---

## `xmatcher convert`

Converts a catalogue between FITS, Parquet, HATS and CSV, in any direction,
between local paths. It does not resolve configured names or `hats:`
identifiers and does not read `xmatcher.yaml`; use
[`xmatcher export-hats`](#xmatcher-export-hats) to flatten a configured or
synced HATS catalogue.

The format comes from each path: `.fits`/`.fit`/`.fts`, `.parquet` (or a
directory of Parquet files), `.hats` (or any HATS directory as input), and
`.csv`/`.tsv`. Rows stream in batches, so memory stays bounded whatever the
catalogue size. An existing output is refused unless `--overwrite` is given;
the source is read and the new output written in full before the old one is
replaced, so a failed conversion leaves the old output in place. An output
inside the directory of Parquet files it is made from, and an input inside the
directory to replace, are refused.

```bash
xmatcher convert <source> <output> [options]
```

```bash
xmatcher convert gaia_field.fits gaia_field.hats
xmatcher convert gaia_field.hats gaia_field.parquet --columns source_id,ra,dec
xmatcher convert survey.parquet survey.hats --ra-column RA_ICRS --dec-column DE_ICRS
xmatcher convert survey.hats survey.fits --overwrite
```

### Options

| Option | Default | Description |
|---|---|---|
| `--columns COLS` | all | Comma-separated columns to keep, in this order. |
| `--hdu HDU` | the only table | FITS table HDU (number or EXTNAME), needed when the file holds several tables. |
| `--ra-column COL`, `--dec-column COL` | auto | Position columns of a HATS output. Defaults to the source's HATS position columns, else the single matching common name (`ra`, `RA_ICRS`, ...); an ambiguous or missing match is an error. |
| `--hats-split-rows INT` | `1000000` | Subdivide a HEALPix cell above this row count, up to `--hats-max-order`. |
| `--hats-max-order INT` | `10` | Deepest HEALPix order of a HATS output (0 to 29). |
| `--keep-healpix29` | off | Keep a HATS input's `_healpix_29` column. |
| `--batch-rows INT` | `262144` | Rows per streamed batch. |
| `--epoch JYEAR` | the HATS source's | Coordinate epoch of the positions, a Julian year, recorded as `hats_coordinate_epoch` in a HATS output. Without it a HATS source's declared epoch is kept and other sources record none. An epoch with another output format, one that differs from a HATS source's declared epoch (`convert` does not move positions), or a value outside the Julian years 1000–3000 (such as a Julian Date) is an error (exit 2). |
| `--overwrite` | off | Replace an existing output. |

### Behaviour

- **HATS output.** Writing a HATS tree takes three passes over the input:
  1. count rows per HEALPix cell at `--hats-max-order`;
  2. split cells holding more than `--hats-split-rows` rows, and spill each
     batch's rows to their partition;
  3. write each partition sorted by `_healpix_29` (added as a column),
     followed by the metadata.

  The tree passes `hats` strict validation and also reads as a plain Parquet
  dataset. Every row needs a finite position, stored as a number.
- **Reading a HATS tree.** Partitions are read in (order, pixel) order, from
  `Npix=N.parquet` files or `Npix=N/` directories of Parquet files. The
  `_healpix_29` column is dropped unless `--keep-healpix29` is given. A
  partition that lacks columns of the first one, has others, or stores a
  column in a wider floating type is an error.
- **Reading a Parquet directory.** The columns are those of every file: a
  column a file lacks is null for its rows, a column stored in different
  numeric types takes the wider, and the keys of a hive layout
  (`survey=ps1/part0.parquet`) are columns too.
- **Reading FITS.** The file's only table is read, whatever HDU it is in; a
  file with several tables needs `--hdu` (`match` refuses it and lists them).
  Torchfits streams the table; `TNULL` integers become
  nulls. A table Astropy wrote with serialized masks (`<name>.mask` columns),
  one with arrays of strings, or one Torchfits cannot read, is read by Astropy
  instead, whole, with a warning. Complex columns are left out with a warning.
  NaN floats and blank strings are kept as they are stored.
- **Reading CSV.** The columns come from the header, so a header-only file
  converts to an empty table with its columns.
- **FITS output.** The output is a standard binary table, written in one
  streaming pass:
  - Unsigned and `int8` integers use `TZERO`. With nulls they are stored in
    the next wider signed type (`uint64` in `int64`), because readers do not
    combine `TNULL` with `TZERO`; a `uint64` column that holds nulls and
    values above 9223372036854775807 is refused.
  - Fixed-size arrays become repeat counts, with `TDIM` when the source FITS
    gives one. A null array is written as an array of nulls.
  - Dates, times and categoricals are written as strings (ISO 8601, times with
    a zone in UTC), in CSV output too.
  - More than 999 columns, a column name that is not 1 to 68 ASCII characters,
    and types FITS lacks (lists of varying length, structs) are refused.
  - Integer nulls use `TNULL`, written only for a column that holds nulls.
    Its value is the type's minimum, or its maximum when the minimum is a
    real value, so no value reads back as null. A column with nulls that
    uses both extremes is refused: fill its nulls or cast it first.
  - Float nulls become NaN, because FITS has no other float null.
  - String nulls are written blank: a binary table has no string null.
  - String widths come from the `TFORM` of a FITS source. Other widths, and
    the integer null values, take one extra pass over the string and integer
    columns.

---

## `xmatcher completion`

Emits a shell completion script for commands, their options, catalogue names
and files.
Catalogue names and TAP endpoints are read from the active `xmatcher.yaml`
when the script is generated; if it cannot be loaded, a short built-in list
is used.

```bash
xmatcher completion {bash,zsh,fish}
```

### Shell installation

```bash
# Bash, current shell only:
eval "$(xmatcher completion bash)"

# Bash, loaded at login:
mkdir -p ~/.local/share/bash-completion/completions
xmatcher completion bash > ~/.local/share/bash-completion/completions/xmatcher

# Zsh (a directory on $fpath):
mkdir -p "${ZDOTDIR:-$HOME}/.zsh/completions"
xmatcher completion zsh > "${ZDOTDIR:-$HOME}/.zsh/completions/_xmatcher"

# Fish:
mkdir -p ~/.config/fish/completions
xmatcher completion fish > ~/.config/fish/completions/xmatcher.fish
```

---

## `xmatcher doctor`

Compares the active configuration with the bundled baseline and reports
three kinds of drift: outdated fields (an entry present in both differs in a
structural field such as `ra_column`), entries missing from the user
configuration, and user-only entries.

Without `--config`, the active configuration is the bundled baseline with the
user overlay (`~/.config/xmatcher/xmatcher.yaml`) and a project
`./xmatcher.yaml` merged over it, as every command loads it. The merged view
is compared, so an overlay that lists one catalogue does not make the others
"missing"; the entries it adds are reported as overlay additions, and the
overlays used are listed (`config_overlays` in JSON). With no overlay, the
report says there is no user config. With `--config FILE`, that file is the
whole configuration and is compared alone.

```bash
xmatcher doctor [--config FILE] [--strict] [--quiet] [--json]
```

Exit status: `0` when no outdated field is found, `1` on drift (any drift
with `--strict`), `2` when a configuration cannot be loaded.

### Options

| Option | Default | Description |
|---|---|---|
| `--strict` | off | Exit 1 on any drift, including missing-in-user and user-only entries. |
| `--quiet` | off | Print only a one-line summary. |
| `--json` | off | Print the drift report as JSON on stdout. |

---

## Common CLI recipes

### 1. Simple local pairwise match

```bash
xmatcher match cat1.parquet cat2.csv -r 1.5 -o matched.parquet
```

### 2. Match against remote Gaia DR3

`gaia` resolves to the CDS VizieR Gaia DR3 entry. The remote service is
queried for the local sources' sky area only; the full table is not
downloaded:

```bash
xmatcher match my_targets.csv gaia --radius-arcsec 1.0 \
    --matches best --keep-rows all-from-1 -o targets_gaia.parquet
```

### 3. Astrometric error ellipse match (Mahalanobis distance)

```bash
xmatcher match xray.fits optical.parquet \
    --match-method error-ellipse \
    --max-normalized-offset 3.0 \
    --ra-err-column-1 e_RA --dec-err-column-1 e_DE --pos-err-units-1 arcsec \
    --ra-err-column-2 ra_error --dec-err-column-2 dec_error --pos-err-units-2 mas
```

### 4. Proper motion propagation & Wilson PM prior

The drift prior applies to a catalogue with a known epoch but no proper-motion
columns, and only error-aware matchers use it, so both sides declare errors:

```bash
xmatcher match historical_catalog.csv gaia_field.parquet \
    --match-method scaled-positional-errors \
    --target-epoch 2016.0 \
    --pm-prior \
    -r 2.0 \
    --epoch-1 1995.0 --ra-err-column-1 ra_err --dec-err-column-1 dec_err --pos-err-units-1 arcsec \
    --epoch-2 2016.0 --pm-ra-column-2 pmra --pm-dec-column-2 pmdec \
    --ra-err-column-2 ra_error --dec-err-column-2 dec_error --pos-err-units-2 mas \
    -o propagated_matches.parquet
```

A remote input is downloaded around the local sources, widened for epoch
propagation by the largest possible motion
([usage](usage.md#matching-against-a-remote-tap-catalogue)); `--cone-ra-deg`,
`--cone-dec-deg` and `--cone-radius-deg` choose the region instead.

### 5. Distributed multi-survey outer join (Ray union)

Full-sky inputs are best given as HATS catalogues; they are mirrored on demand:

```bash
xmatcher match gaia_lsdb_hats twomass_hats wise_hats \
    --union \
    --engine ray-union \
    -r 2.0 \
    -o /data/hats/master_union.hats
```

### 6. Gaia master anchor catalogue

Keeps one row per Gaia source and attaches the closest counterpart from each
auxiliary survey (see [ray-anchor](ray-anchor.md)):

```bash
xmatcher match gaia_hats ps1_hats sdss_hats \
    --engine ray-anchor \
    -r 1.5 \
    --target-epoch 2016.0 \
    -o /data/hats/gaia_master.hats
```

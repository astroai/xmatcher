# xmatcher Python API reference

This page covers the public API of xmatcher 0.8.0, including the names in
`xmatcher.__all__`, plus the modules named in their own sections below
(`xmatcher.convert`, `xmatcher.mirror`, `xmatcher.releases`). Any other
module or name is internal.

xmatcher needs Python 3.12 or later. `torchsky>=0.7.0` (sky indexing and
association statistics) and `torchfits>=1.3.3` (FITS tables) are core
dependencies, together with Polars, PyArrow, NumPy, SciPy, Astropy, PyVO and
PyYAML and cdshealpix. Ray, hats, astroquery and the ML packages are extras.

`import xmatcher` is lazy: each public name is imported on first access.

---

## `CrossMatch`

`CrossMatch` resolves its inputs through its
[`CatalogueResolver`](#catalogueresolver) (`cm.catalogues`), checks that they
declare compatible coordinate frames, and dispatches requests to the matching
engines. It does not transform coordinates between frames.

```python
from xmatcher import CrossMatch

cm = CrossMatch()  # bundled xmatcher.yaml plus the user overlay
```

```python
CrossMatch(
    config_file: str | Path | None = None,
    *,
    stilts_cmd_base: str | None = None,
    java_opts: str | None = None,
    tmpdir: str | None = None,
    endpoint: str | None = None,
)
```

- `config_file`, `endpoint`: passed to the `CatalogueResolver` it builds as
  `cm.catalogues`.
- `stilts_cmd_base`, `java_opts`, `tmpdir`: STILTS command, JVM options and
  scratch directory; default to the `stilts_config` block of the registry.

`cm.close()` closes the archive sessions' pooled connections;
`with CrossMatch() as cm:` closes them on exit.

### Methods

| Method | Purpose |
|---|---|
| [`crossmatch_request(req)`](#crossmatch_request) | Typed pairwise entry point taking a `MatchRequest`. |
| [`crossmatch(...)`](#crossmatch) | Pairwise match with keyword parameters. |
| [`crossmatch_multi(...)`](#crossmatch_multi) | Chain of pairwise matches over $N \ge 2$ catalogues; with `match_method="likelihood-ratio"` and $N \ge 3$, one $N$-way association. |
| [`union_match(...)`](#union_match) | Full-outer-join union catalogue (in memory, or distributed to HATS). |
| [`anchor_match(...)`](#anchor_match) | One row per anchor source with the best counterpart per survey (HATS output). |
| [`nway_match(...)`](#nway_match) | Simultaneous Bayesian $N$-way association (torchsky `associate_many`). |
| [`fof_match(...)`](#fof_match) | Friends-of-friends bundles over all cross-catalogue edges. |

### Keyword parameters

`crossmatch`, `crossmatch_multi`, `union_match`, `anchor_match`, `nway_match`
and `fof_match` take matching options as `**params`:

- every `MatchSpec` field (`radius_arcsec`, `match_method`, `matches`, ...);
- the `MatchRequest` options `engine`, `id_join`, `cone_ra_deg`, `cone_dec_deg`,
  `cone_radius_deg`, `memory_budget_bytes`, `scratch_dir`, `partition_order`,
  plus `endpoint` and `hats_split_rows`;
- per-catalogue overrides as `<key>_<n>`, where `<key>` is a field of
  `SideOverrides` other than `endpoint`, or `lr_magnitude_column`, and `n` is
  the 1-based catalogue position (`ra_column_1`, `columns_3`); `n` may not
  exceed the number of catalogues;
- options of the distributed `ray-union` and `ray-anchor` routes (`no_sync`,
  `force_sync`, `rate_limit_rps`, `sync_workers`, `task_rows`, `cache_root`,
  `max_combinations_per_source`, `chunk_memory_gib`, `anchor_id_name`,
  `anchor_partitions`, `read_threads`, `task_memory_scale`, `retries`,
  `fresh_after`, `min_free_gib`).

Any other keyword raises `TypeError` with close-match suggestions, so a
misspelling (`radius=5`) does not silently run with the default.

---

### `crossmatch_request`

```python
def crossmatch_request(
    self,
    req: MatchRequest,
    *,
    hats_split_rows: int = 100_000,
    progress_cb: Callable[[str], None] | None = None,
) -> pl.DataFrame | None
```

- `req`: the request. Field validation happens when `MatchRequest` and
  `MatchSpec` are constructed; source metadata and engine support are checked
  at run time.
- `hats_split_rows`: maximum rows per HEALPix pixel when `req.output_file` is a
  `.hats` tree.
- `progress_cb`: called with progress messages.

Returns a `pl.DataFrame`, or `None` when `req.output_file` is set and the result
is written there.

```python
from xmatcher import CrossMatch, MatchRequest, MatchSpec

request = MatchRequest(
    cat1="cat_a.parquet",
    cat2="cat_b.parquet",
    spec=MatchSpec(radius_arcsec=1.5, match_method="angular-separation", matches="best"),
)
result = CrossMatch().crossmatch_request(request)
```

---

### `crossmatch`

```python
def crossmatch(
    self,
    catalogue_1: FrameInput,
    catalogue_2: FrameInput,
    output_file: str | Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
    **params: Any,
) -> pl.DataFrame | None
```

`FrameInput` is a path or a name, or a table: a Polars, pandas, Astropy or
PyArrow table, a NumPy structured array, a dictionary of columns, or a
`SkyCoord`. Builds a `MatchRequest` from the arguments and runs it. There is no `spec=` parameter;
pass a `MatchSpec` through `crossmatch_request`.

- `catalogue_1`, `catalogue_2`: a table as above, a local file (`.parquet`,
  `.csv`, `.tsv`, `.tab`, `.fits`, `.fit`, `.fts`; text and FITS files also with
  `.gz`), a local HATS directory, a configured catalogue name or alias (`"gaia"`,
  `"des"`), a remote HATS URI, or an explicit `vizier:<id>` /
  `tap:<endpoint>/<table>` / `hats:<url-or-name>` identifier. See
  [naming.md](naming.md) for the resolution order.
- `output_file`: destination file or tree; the format follows the suffix
  (see `write_frame`). Writing may stream, but the match itself is in memory
  unless the spill path below applies.
- `**params`: see [Keyword parameters](#keyword-parameters). The main ones:
  - `radius_arcsec` (`float`): search radius in arcseconds.
  - `match_method` (`str`): `"angular-separation"`,
    `"scaled-positional-errors"`, `"error-ellipse"`, `"likelihood-ratio"`,
    `"ml"`, `"xgb"`, `"auf"`, `"macauff"`.
  - `engine` (`str`): `"auto"`, `"stilts"`, `"astropy"`, `"fast"`,
    `"torchsky"`, `"ray"`, `"ray-union"`, `"ray-anchor"`. See
    [Execution engines](#execution-engines).
  - `keep_rows` (`str`): `"matched"` (inner), `"all-from-1"` (left), `"all-from-2"`
    (right), `"all-sources"` (full outer), `"unmatched-1"` (left anti),
    `"unmatched-2"` (right anti).
  - `matches` (`str`): `"best"` (nearest or top-ranked counterpart per primary
    row), `"all"` (every pair within the criterion), `"unique"` (one-to-one:
    best-ranked pairs first, each row of either catalogue used at most once)
    or `"mutual"` (only pairs that are the best of both their rows, as STILTS
    `find=best`).
  - `cone_ra_deg`, `cone_dec_deg`, `cone_radius_deg`: cone for remote downloads.

When `memory_budget_bytes` is set and both inputs are local CSV/Parquet
files, a pairwise match whose projected inputs exceed the budget runs on the
bounded-memory spill path (partitioned by sky zone under `scratch_dir`) and
writes `output_file` (`.parquet`, `.csv` or `.hats`) directly. It estimates
its candidate pairs first: more than the free disk is an error, more than
the budget a warning; see the
[user guide](usage.md#pairwise-spill-matching-on-one-machine). A budget with
HATS or remote inputs is an `OptionError`.

---

### `crossmatch_multi`

```python
def crossmatch_multi(
    self,
    catalogues: list[FrameInput],
    output_file: str | Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
    **params: Any,
) -> pl.DataFrame | None
```

Chains pairwise matches: catalogue 1 is matched with catalogue 2, and the
accumulated result with each later catalogue in turn. Each step matches on
catalogue 1's position; rows without one (full-outer joins) use the first
available later catalogue's position. Colliding column names from catalogue
`k` get the suffix `_k` (`_2`, `_3`, ...). At least two catalogues are
required.

With `match_method="likelihood-ratio"` and three or more catalogues (and not
via `union_match`), the call is one $N$-way association instead of a chain; see
[`nway_match`](#nway_match).

```python
# Three-way inner match: local Parquet, local CSV and remote Gaia in a cone
result = cm.crossmatch_multi(
    ["my_sources.parquet", "wise_cutout.csv", "gaia_esa"],
    cone_ra_deg=279.23,
    cone_dec_deg=38.78,
    cone_radius_deg=0.01,
    radius_arcsec=1.5,
)
```

---

### `union_match`

```python
def union_match(
    self,
    catalogues: list[FrameInput],
    output_file: str | Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
    **params: Any,
) -> pl.DataFrame | None
```

Builds a union catalogue with full outer joins (`keep_rows="all-sources"`).
Rows found in one catalogue only keep their own coordinates and columns; the
other catalogues' columns are null. The `_src_cats` column lists the
contributing catalogues (`"1+2+3"`).

- With `engine="auto"`, no cone (`cone_ra_deg`, `cone_dec_deg`,
  `cone_radius_deg`), and every input remote, the call routes to
  `engine="ray-union"` and writes a full-sky HATS tree. An `output_file` is
  then required; without one the call raises `OptionError`.
- `engine="ray-union"` supports `angular-separation`,
  `scaled-positional-errors` and `error-ellipse`, full-outer join types only,
  and HATS output only. It rejects regions, filters, ID joins, probabilistic
  scores and extra distance columns. Interval planning handles mixed-order and
  RING inputs. With `target_epoch`, planning also reads the columns that move
  the sources, and a partition's search widens by the largest move in it.
  Positional errors never widen it: `radius_arcsec` bounds every pair.
- `engine="ray"` with a full-outer join, `matches="all"`, a `.hats` or `vos:`
  output, an `angular-separation`/`scaled-positional-errors`/`error-ellipse` matcher, and
  compatible inputs and options is also routed to `ray-union`. Otherwise
  `engine="ray"` distributes only the pairwise candidate search; inputs are
  materialized and the result is collected on the coordinator.
- A pairwise match of a HATS left input runs partition by partition, with mixed
  partition orders and `target_epoch` too. RING trees and requests that need
  whole-catalogue statistics materialize both catalogues
  ([user guide](usage.md#hats-native-matching)).
- HATS union outputs carry non-null `_union_ra` and `_union_dec` routing
  coordinates taken from the lowest-indexed catalogue in each row (at
  `target_epoch` when one is given); the tree
  metadata declares NESTED ordering and these columns as the spatial
  coordinates. In-memory unions (`crossmatch` with an outer or right join,
  `crossmatch_multi`, `union_match`) written to `.hats` do the same, with the
  catalogues' own positions also when `target_epoch` is given.
- Valid zero-row HATS inputs keep their advertised schema. The first nonempty
  input supplies the output tiling without changing catalogue order or column
  suffixes; if every input is empty, the result is a readable zero-row HATS
  catalogue.
- With `memory_budget_bytes`, a two-catalogue union of local CSV/Parquet
  files may use the spill path; more than two catalogues raises
  `OptionError`.

---

### `anchor_match`

```python
def anchor_match(
    self,
    catalogues: list[FrameInput],
    output_file: str | Path | None = None,
    *,
    progress_cb: Callable[[str], None] | None = None,
    **params: Any,
) -> None
```

Runs `engine="ray-anchor"`: one row per anchor source with the best
counterpart from each survey. Unlike `union_match`, sources found only in a
survey do not create rows.

- The first catalogue is the anchor; every later catalogue is a survey. An
  output HATS path is required.
- The output keeps the anchor's selected columns (its schema, or its
  `default_columns`) with their catalogue values. With `target_epoch`, sources
  are matched at that epoch and the anchor's position there is added as
  `ra_epoch` and `dec_epoch`. The anchor ID column is
  renamed to `source_id` by default (`anchor_id_name`, CLI
  `--anchor-id-name`); an anchor without a usable identifier is rejected.
- Per survey, the output adds `<survey>_sep_arcsec`, `<survey>_sep_second`,
  `<survey>_n_within`, `<survey>_crowded`, `<survey>_pm_warn` and
  `<survey>_quality`.
- Only `match_method="angular-separation"` and `matches="best"` are supported.
  ID joins, filters, probabilistic scores, `prior_columns`, `pm_prior`,
  regions, extra distance columns, `columns_1`/`columns_2`,
  `memory_budget_bytes` and a `vos:` output raise `OptionError`. The output
  is always a left join from the anchor: `keep_rows` can only be
  `"all-from-1"`.
- `pm_warn` flags anchor motion over the anchor-survey epoch baseline.
- The run is resumable per anchor partition; a changed plan fingerprint
  removes the old dataset instead of mixing plans. See
  [ray-anchor.md](ray-anchor.md).

---

### `nway_match`

```python
def nway_match(
    self,
    catalogues: list[FrameInput],
    output_file: str | Path | None = None,
    *,
    radius_arcsec: float = 1.0,
    prior_columns: list[str] | None = None,
    hats_split_rows: int = 100_000,
    progress_cb: Callable[[str], None] | None = None,
    **params: Any,
) -> pl.DataFrame | None
```

Simultaneous Bayesian association of two or more catalogues with
`torchsky.catalogs.associate_many` (Budavári & Szalay 2008 with full
covariances, per-catalogue completeness, background density and photometric
likelihood ratios). Catalogue 1 is the primary.

Inputs are resolved and materialized (remote TAP inputs are downloaded,
remote HATS trees loaded in full), optionally propagated to `target_epoch`,
and associated in process. For each primary row, every combination of one
gated counterpart or none per other catalogue is a hypothesis; posteriors are
normalized over all of them, and a secondary row is the counterpart of at most
one primary. Every catalogue needs positional covariances (declared errors
and correlations, propagated epoch covariances, or an explicit
per-catalogue error floor), used in full. Candidates pass a $\chi^2_2$ gate
($p = 10^{-4}$) and the `radius_arcsec` ceiling.

- Every hypothesis is enumerated, at about 1 kB each. When the computer's
  memory cannot hold them, the call stops before the association and names the
  most crowded source.
- `hats_split_rows`: maximum rows per HEALPix pixel for `.hats` output.
- `engine`: `"auto"` or `"fast"`; the association runs in process, and any
  other engine is an `OptionError`.

Photometric terms are learnt by EM, as for `match_method="likelihood-ratio"`:
`lr_magnitude_column` (every secondary) or `lr_magnitude_column_<n>` (catalogue
`n`) adds a magnitude likelihood ratio; `lr_primary_magnitude_column` (a
primary column) turns it into the colour secondary − primary; each
`prior_columns` entry, which must exist in every catalogue, adds the colour
`secondary[col] - primary[col]`. `lr_counterpart_fraction` fixes every
secondary's completeness (default: fitted). `matches="all"` (the default here)
returns every hypothesis with at least one counterpart; `matches="best"`
returns each primary's maximum a posteriori (MAP) hypothesis. See
[algorithms §6C](algorithms.md#6-probabilistic--bayesian-matchers).

Any other keyword set to a non-default value (`match_method`, `keep_rows`,
`post_match_filter`, `extra_distance_columns`, `probabilistic`, `columns_<n>`, Ray
options, ...) raises `OptionError`: N-way association does not use it.
On the CLI: `xmatcher match CAT1 CAT2 CAT3 --nway [--prior-columns COLS]`.

**Output columns**, after every catalogue's columns (suffixed `_2`, `_3`, ...
on collision; null for absent members):

| Column | Meaning |
|---|---|
| `sep_arcsec_<k>` | Separation of catalogue `k`'s member from the primary, arcsec. |
| `p_match` | Posterior probability of the hypothesis. |
| `log_lr` | Natural log of the likelihood ratio of the hypothesis against "no counterpart", completeness priors divided out (the pairwise `match_method="likelihood-ratio"` value for two catalogues). |
| `p_any` | Probability that the primary has any counterpart. |
| `nway_best` | The hypothesis is the primary's MAP hypothesis. |

**`crossmatch_multi(..., match_method="likelihood-ratio")` with three or more
catalogues** runs the same association with these differences:

- a magnitude column (`lr_magnitude_column` or `lr_magnitude_column_<n>`) is
  required for every secondary;
- the posterior column is `reliability` instead of `p_match`; `sep_arcsec_<k>`,
  `log_lr`, `p_any` and `nway_best` are as above;
- `matches` defaults to `"best"`;
- `keep_rows="matched"` (default) keeps primaries with a counterpart,
  `"all-from-1"` adds primaries without one; other join types, `post_match_filter`,
  `extra_distance_columns`, `prior_columns`, `probabilistic`, `diagnostics` and
  `columns_<n>` raise `OptionError`.

---

### `fof_match`

```python
def fof_match(
    self,
    catalogues: list[FrameInput],
    output_file: str | Path | None = None,
    *,
    radius_arcsec: float = 1.0,
    hats_split_rows: int = 100_000,
    progress_cb: Callable[[str], None] | None = None,
    **params: Any,
) -> pl.DataFrame | None
```

Friends-of-friends grouping: finds the cross-catalogue edges for every pair of
catalogues (`matches="all"`), then takes connected components of the edge graph
(`scipy.sparse.csgraph.connected_components`). Edges come from the `fast`
engine with the matcher's filter; `engine="ray"` distributes edge discovery,
but input frames and components are still assembled on the coordinator.

Only components containing a source from the first catalogue are emitted;
isolated first-catalogue sources are kept, secondary-only components are
dropped. First-catalogue columns come from the bundle's first primary row
unchanged. For other catalogues, float columns are NaN-ignoring means, RA/Dec
a unit-vector mean, and every other column (integer IDs, strings) the first
member's value with its dtype kept. See
[usage §7](usage.md#7-friends-of-friends-output-policy).

**Output columns** (first):

| Column | Meaning |
|---|---|
| `bundle_id` | Integer label of the connected component, ordered by its first primary row. |
| `n_cats` | Number of distinct catalogues in the bundle. |
| `_src_cats` | Membership string, e.g. `"1+2+3"`. |

---

## `CatalogueResolver`

`CatalogueResolver` (defined in `xmatcher.resolver`) loads and validates the
catalogue registry and turns what a user names into a `CatalogueSource`. It
also holds the archives' authenticated sessions. Use one directly when only
resolution is needed; a `CrossMatch` holds one as `cm.catalogues`.

```python
from xmatcher import CatalogueResolver

with CatalogueResolver() as resolver:  # bundled xmatcher.yaml plus the overlays
    source = resolver.resolve_source("gaia")
```

```python
CatalogueResolver(config_file: str | Path | None = None, *, endpoint: str | None = None)
```

- `config_file`: a YAML file to use instead of the bundled registry and its
  overlays. A missing file raises `ConfigError`.
- `endpoint`: default TAP endpoint for bare table ids that do not name one.

The registry is validated on load: an alias that shadows a catalogue key,
two aliases that differ only by case, an alias cycle, or an alias chain that
does not end at a catalogue key raises `ConfigError`. `close()` closes the
archive sessions' pooled connections.

| Member | Purpose |
|---|---|
| `resolve_source(value, overrides=None)` | Build a `CatalogueSource` from a frame, path, configured name or alias, remote HATS URI, or `vizier:` / `tap:` / `hats:` identifier. `overrides` is a dict of `SideOverrides` keys. A local HATS tree takes its position columns and coordinate epoch from its `hats.properties` where `overrides` leaves them unset. |
| `source_from_table_id(table_id, *, endpoint, overrides=None)` | Describe a TAP or VizieR table from its TAP_SCHEMA, without writing it to the registry. |
| `resolve_name(name)` | Canonical catalogue key for a name or alias (case-insensitive, follows alias chains). Unknown names are returned lower-cased. |
| `get_catalogue_config(name)` | Registry entry for a name or alias merged with its archive service settings. Raises `CrossMatchError` for an unknown catalogue, archive or service. |
| `find_catalogue_by_access_id(table_id)` | The catalogue key whose `access_identifier` or `table_name` is `table_id`, or `None`. |
| `suggest(name, *, n=3, cutoff=0.4)` | Catalogue or alias names close to `name`, for "did you mean" hints. |
| `cache_config()` | The registry's `cache:` block. |
| `config`, `config_file` | The loaded registry and the file it came from (the last overlay applied, or the explicit file). |
| `catalogues_config`, `archives_config`, `aliases_config` | Its `catalogues:`, `archives:` and `catalogue_aliases:` blocks. |
| `auth_config` | The archives' authenticated sessions (`get_auth_session(archive)`). |

---

## Request objects

### `MatchRequest`

`xmatcher.MatchRequest` (defined in `xmatcher.request`): one pairwise request.

| Field | Type | Default | Description |
|---|---|---|---|
| `cat1`, `cat2` | `FrameInput` | required | Input catalogues (see `crossmatch`). |
| `spec` | `MatchSpec` | `MatchSpec()` | Matching criteria. |
| `output_file` | `str \| Path \| None` | `None` | Write the result here and return `None`. |
| `memory_budget_bytes` | `int \| None` | `None` | Use the spill path for local CSV/Parquet inputs whose projected size exceeds this budget. |
| `scratch_dir` | `str \| Path \| None` | `None` | Parent directory for spill partitions; a spill there is checkpointed and resumes when the same request is rerun. |
| `partition_order` | `str \| int` | `"auto"` | Sky-zone order of the spill path. |
| `engine` | `str` | `"auto"` | Engine name (see [Execution engines](#execution-engines)). |
| `id_join` | `bool` | `False` | Relational join on ID columns instead of a positional match. A null or NaN ID matches nothing. Leave `engine` at `"auto"`: naming another is an error. |
| `id_column_1`, `id_column_2` | `str \| None` | `None` | ID columns for `id_join`. |
| `side1`, `side2` | `SideOverrides` | `SideOverrides()` | Per-side column and astrometry overrides. |
| `cone_ra_deg`, `cone_dec_deg`, `cone_radius_deg` | `float \| None` | `None` | Cone for remote TAP/CDS downloads; give all three or none. Without one, the region is derived from the local catalogue, the radius and the motions. Required when both inputs are remote (except the same-service TAP join used for `angular-separation`, `matches="all"`, `keep_rows="matched"`), and for an epoch match with a remote catalogue whose epoch is not declared; see the [user guide](usage.md#matching-against-a-remote-tap-catalogue). |
| `probabilistic` | `bool` | `False` | Add positional `p_match` scoring. Both catalogues need declared positional errors or an explicit `default_pos_error_arcsec`. Not valid with `id_join`. |

Invalid field values raise `ValueError` at construction.

### `MatchSpec`

`xmatcher.MatchSpec` (defined in `xmatcher.matchers`): the matching criteria.
Invalid values (unknown `match_method`, `keep_rows` or `matches`,
non-finite or out-of-range numbers) raise `ValueError` at construction.

| Field | Type | Default | Description |
|---|---|---|---|
| `radius_arcsec` | `float` | `1.0` | Search radius for `angular-separation`, and an upper bound on the pair separation for every other matcher; in $(0, 648000]$. |
| `match_method` | `str` | `"angular-separation"` | `"angular-separation"`, `"scaled-positional-errors"`, `"error-ellipse"`, `"likelihood-ratio"`, `"ml"`, `"xgb"`, `"auf"`, `"macauff"`. |
| `max_normalized_offset` | `float` | `3.0` | $N$-$\sigma$ cap for `scaled-positional-errors`; cap on the Mahalanobis distance for `error-ellipse` ($d_{\text{M}}^2 \le$ `max_normalized_offset`²). |
| `lr_magnitude_column` | `str \| None` | `None` | Secondary magnitude column for `match_method="likelihood-ratio"` (required there); `lr_magnitude_column_<n>` names catalogue `n`'s column in $N$-way matches. |
| `lr_primary_magnitude_column` | `str \| None` | `None` | Primary magnitude column; the LR photometric term becomes the colour secondary magnitude − this column (e.g. W1 − G). |
| `lr_counterpart_fraction` | `float \| None` | `None` | Completeness $Q$ of the secondary catalogue, in $[0, 1]$; `None` fits it by EM. |
| `ml_color_columns` | `list[str]` | `[]` | Magnitude/colour features of `ml` and `xgb`, which require them; a missing value is a missing feature, not a perfect match. |
| `ml_model_path` | `str \| None` | `None` | Random Forest model file: loaded when it exists (it must be an xmatcher model for the same features), else written atomically after training. A pickle: load only files you trust. |
| `xgb_model_path` | `str \| None` | `None` | As `ml_model_path`, for the XGBoost model. |
| `macauff_magnitude_columns` | `list[str]` | `[]` | Magnitude columns of `macauff`, each holding the same band in both catalogues (`<column>_err` gives its errors). |
| `keep_rows` | `str` | `"matched"` | `"matched"`, `"all-sources"`, `"all-from-1"`, `"all-from-2"`, `"unmatched-1"`, `"unmatched-2"`. |
| `matches` | `str` | `"best"` | `"best"`, `"all"`, `"unique"` (one-to-one) or `"mutual"` (mutual best pairs); see [algorithms §3](algorithms.md#one-to-one-matching-matchesunique-matchesmutual). The $N$-way association, `ray-union`, `ray-anchor` and the bounded-memory path take neither `"unique"` nor `"mutual"`. |
| `prior_columns` | `list[str]` | `[]` | Nonempty: Bayesian `p_match` scoring with a magnitude-difference likelihood ratio per column. Columns must exist in both catalogues and hold the same quantity; a pair missing a value gets no evidence from it. |
| `probabilistic` | `bool` | `False` | Positional `p_match` scoring (also settable on `MatchRequest`). |
| `target_epoch` | `float \| None` | `None` | Julian-year epoch for proper-motion propagation. |
| `pairwise_epochs` | `bool` | `False` | Compare each pair at the epoch of its row in the catalogue without proper motions, adding the annual parallax when that catalogue's `observer` is `"earth"`; see [algorithms §5C](algorithms.md#c-pairwise-epochs-and-annual-parallax-pairwise_epochstrue). `match_method="angular-separation"` only; excludes `target_epoch`, `pm_prior` and `extra_distance_columns`. Two-catalogue in-memory matches only (`crossmatch`, `crossmatch_request`). |
| `pm_prior` | `bool` | `False` | Assumed proper-motion drift uncertainty model inspired by Wilson (2023), for catalogues without proper-motion columns and for rows whose motion is missing. |
| `pm_prior_magnitude_column` | `str \| None` | `None` | Magnitude column for the Wilson (2023) distance-proxy scaling. |
| `post_match_filter` | `str \| None` | `None` | Polars SQL `WHERE` clause applied after scoring and `matches` selection; a rejected best match is not replaced. With three or more catalogues it filters the finished rows, and only with `keep_rows="matched"`. Uses input column names with the result suffixes. Malformed expressions and unknown columns raise `CrossMatchError`. |
| `extra_distance_columns` | `dict[str, float]` | `{}` | Columns and nonnegative weights for $N$-dimensional `matches="best"` ranking. Columns must exist on both sides with finite numeric values, or `CrossMatchError` is raised. |
| `diagnostics` | `bool` | `False` | Add `n_within`, `second_sep_arcsec`, `shared_right_count` and `chance_match_prob` to each pair, counted over every admitted candidate ([algorithms §4](algorithms.md#4-score-columns)). Two-catalogue in-memory matches only (`crossmatch`, `crossmatch_request`). |
| `require_motion` | `bool` | `False` | Fail when a row cannot be moved to `target_epoch` (no proper motion or no epoch), instead of matching it at its catalogue position with a warning. |

Result columns: every positional match of two catalogues adds `sep_arcsec`
(great-circle separation); one of three or more adds `sep_arcsec_<k>` for each
later catalogue `k`. Scoring adds `p_match` (`probabilistic` or `prior_columns`),
`log_lr` and `reliability` (`likelihood-ratio`), `ml_score` (`ml`), `xgb_score`
(`xgb`), `auf_prob` (`auf`) or `macauff_prob` (`macauff`); `diagnostics=True`
adds `n_within`, `second_sep_arcsec`, `shared_right_count` and
`chance_match_prob`, which `xmatcher.match_qa.summarize_match(result, *,
radius_arcsec=None)` (CLI `xmatcher qa-match`) summarises and checks.
Right-side columns that collide with left-side names get the suffix `_2`.

### `SideOverrides`

`xmatcher.SideOverrides` (defined in `xmatcher.request`): per-side overrides.
Every field defaults to `None`, meaning the registry entry or auto-detection
decides.

| Field | Type | Description |
|---|---|---|
| `ra_column`, `dec_column`, `id_column` | `str \| None` | Coordinate and identifier columns. |
| `ra_err_column`, `dec_err_column` | `str \| None` | Per-axis positional uncertainty columns. |
| `corr_column` | `str \| None` | RA/Dec uncertainty correlation column. |
| `astrometric_covariance_columns` | `dict[str, str] \| None` | Astrometric covariance column mapping for epoch propagation. |
| `pos_err_units` | `str \| None` | Unit of the error columns: `"arcsec"`, `"mas"`, `"arcmin"` or `"deg"`. Default: the unit the columns declare, else the registry entry's, else `"arcsec"`. |
| `default_pos_error_arcsec` | `float \| None` | Positional error to assume when no error column exists. |
| `epoch`, `epoch_column` | `float \| None`, `str \| None` | Reference epoch, as a constant (Julian year) or a column. |
| `epoch_unit` | `str \| None` | What `epoch_column` holds: `"jyear"` (default), `"jd"` or `"mjd"`. |
| `observer` | `str \| None` | `"barycentric"` (default) or `"earth"`: positions seen from the Earth at each row's epoch, which `pairwise_epochs` corrects for annual parallax. |
| `pm_ra_column`, `pm_dec_column`, `parallax_column`, `radial_velocity_column` | `str \| None` | Astrometry columns for epoch propagation. |
| `columns` | `list[str] \| None` | Columns to read and return (a list or a comma-separated string). The columns the match reads (coordinates, the errors, epochs and motions it uses, scoring columns) are always kept; names absent from the input raise `InputError`. Applied lazily to local and downloaded inputs; not yet to HATS inputs, where it raises `OptionError`. |
| `endpoint` | `str \| None` | TAP endpoint for a bare table id. |
| `frame` | `str \| None` | Declared coordinate frame (registry default `"icrs"`). |

On the CLI, each scalar setting of catalogue `N` is the flag `--KEY-N VALUE`,
the keyword `KEY_N` with dashes (`--pos-err-units-2 mas`, `--columns-1 ra,dec,g`); `--endpoint` names a TAP
endpoint.
Supply `astrometric_covariance_columns` through Python or YAML.

### `CatalogueSource`

`xmatcher.CatalogueSource` (defined in `xmatcher.sources`) is the resolved
input that `CatalogueResolver.resolve_source` returns and that `project_hats`,
`export_hats`, `scan_hats` and the observation functions accept; every match
method takes one as a catalogue too. It carries `name`, `is_local`, the column
and astrometry fields of `SideOverrides` (with `pos_err_units="arcsec"`,
`frame="icrs"`, `epoch_unit="jyear"` and `observer="barycentric"` as defaults),
the access fields `access_method`, `archive`, `access_identifier`, `tap_url`
and `default_columns`, a local `path`, and release metadata. Build one with
`CatalogueResolver.resolve_source` rather than directly.

---

## Execution engines

Matching criteria (`match_method`) and candidate search (`engine`) are separate
choices. Every pairwise engine returns the same schema and, with
`matches="best"`, keeps the lowest right row index among equally good
counterparts.

| Engine | Candidate search | Execution | Supported matchers and limits |
|---|---|---|---|
| `auto` | Same as `fast` | Same as `fast` | The default. Never selects STILTS, so results do not depend on what is installed. |
| `fast` | torchsky `SkyIndex` (`match_within`, `match_nearest`): exact declination-zone index | In process; both sides materialized as CPU tensors; torch intra-op threads | All matchers; `extra_distance_columns` ranking. |
| `torchsky` | `torchsky.catalogs.crossmatch_sky` | In process | `angular-separation` and `scaled-positional-errors` only; `extra_distance_columns` or another matcher raises `OptionError`. |
| `astropy` | Astropy `match_to_catalog_sky` (`angular-separation`, `matches="best"`) or `search_around_sky` | In process | All pairwise matchers but `likelihood-ratio`, which raises `OptionError`; `extra_distance_columns` ranking as `fast`. |
| `stilts` | STILTS `tmatch2` | Java subprocess; needs a working `stilts` command | Explicit reference engine. `angular-separation` and `scaled-positional-errors`. Other matchers, `pairwise_epochs` and `extra_distance_columns` raise `OptionError`; a failed STILTS run is an error. |
| `ray` | Depth-5 HEALPix pixel batches (cdshealpix); each Ray task queries a torchsky `SkyIndex` over its pixel's neighbours | Ray tasks; inputs materialized and results collected on the coordinator | All pairwise matchers but `likelihood-ratio`, which raises `OptionError`, and `extra_distance_columns`. An error when Ray is missing or no cluster can be started or joined; see [Running on a Ray cluster](ray-cluster.md). |
| `ray-union` | Mirrored HATS partitions; per-chunk neighbourhoods with torchsky's sky index | Ray tasks; HATS output | `angular-separation`, `scaled-positional-errors`, `error-ellipse`; full-outer joins only; handles mixed-order and RING inputs and `target_epoch` motion. |
| `ray-anchor` | Mirrored HATS partitions; per anchor partition a torchsky `SkyIndex` (`match_nearest` with `k=2`, `count_within`) | One Ray task per anchor partition; resumable; HATS output | `angular-separation` only; best counterpart per survey plus `sep_second`, `n_within`, `crowded`, `pm_warn`, `quality`. |

`engine="auto"` resolves as follows:

- Pairwise matches use `fast`; `auto` never selects STILTS.
- A local catalogue against a CDS X-Match source, or two TAP sources on the
  same service, is matched server-side when the request is
  `match_method="angular-separation"`, `matches="all"`, `keep_rows="matched"`
  with no ID join, cone, epoch, scoring, filter, extra distance columns,
  diagnostics or column projection (the `cds-server`/`tap-server` rows of the
  [capability table](#engine-capabilities)); any other request downloads the
  remote rows, logged at information level.
- The spill path (`memory_budget_bytes`) uses `fast`.
- `union_match` with all-remote inputs and no cone routes to `ray-union`
  (`capabilities.remote_union`), which keeps every counterpart; a warning says
  so when `matches` is not given. `engine="ray"` routes there too for a
  full-outer join with `matches="all"` of files written to a `.hats` or `vos:`
  output, when `ray-union` can run the request.

Paths outside the `engine` switch:

- `nway_match` and `crossmatch_multi(match_method="likelihood-ratio")` with
  $N \ge 3$ run torchsky `associate_many` in process.
- `ml` and `xgb` compute a local-density feature with torchsky's sky index
  on the secondary catalogue, after the engine's candidate search.

### Engine capabilities

`xmatcher.capabilities` is the one table of what each execution path
honours; every engine gate reads it. `capabilities.PATHS` maps a path name to
the request features it limits, each with the allowed values and the reason:

| Path | On a gap | Limits |
|---|---|---|
| `fast`, `torchsky` | — | none (`torchsky` checks its matchers itself) |
| `astropy`, `ray` | `OptionError` | no `match_method="likelihood-ratio"` |
| `stilts` | `OptionError` | `angular-separation`/`scaled-positional-errors` only; no `pairwise_epochs`, `extra_distance_columns` |
| `spill` (bounded memory) | `OptionError` | no ID join; joins `matched`/`all-sources`; `angular-separation`/`scaled-positional-errors`; `matches` `best`/`all`; no `pairwise_epochs`, priors, probabilistic scoring, `extra_distance_columns`, `post_match_filter`, diagnostics |
| `non-local` (HATS or remote inputs) | `OptionError` | no `memory_budget_bytes` |
| `hats-input` | `OptionError` | no `columns_N` |
| `hats-native` (pixel tasks) | reroute to one global match | `angular-separation`/`scaled-positional-errors`/`error-ellipse`; no priors, probabilistic scoring, `extra_distance_columns`, diagnostics, `pairwise_epochs` |
| `ray-union` | `OptionError` | no ID join; `angular-separation`/`scaled-positional-errors`/`error-ellipse`; `matches="all"`; joins `all-sources`; no `pairwise_epochs`, priors, probabilistic scoring, `extra_distance_columns`, `post_match_filter`, diagnostics, `columns_N`, region, `memory_budget_bytes` |
| `ray-anchor` | `OptionError` | no ID join; `angular-separation`; `matches="best"`; join `all-from-1`; no `pm_prior`, `pairwise_epochs`, priors, probabilistic scoring, `extra_distance_columns`, `post_match_filter`, diagnostics, `columns_N`, region, `memory_budget_bytes` |
| `sequential` (`crossmatch_multi`, `union_match`) | `OptionError` | joins `matched`/`all-from-1`/`unmatched-1`/`all-sources`; no `pairwise_epochs`, `memory_budget_bytes` (beyond a two-catalogue union); two catalogues given to `crossmatch_multi` are one `crossmatch`; with three or more catalogues no diagnostics, no `post_match_filter` unless the join is `matched`, no `extra_distance_columns` with `all-sources` |
| `lr-association` ($N \ge 3$, `match_method="likelihood-ratio"`) | `OptionError` | joins `matched`/`all-from-1`; no priors, probabilistic scoring, `extra_distance_columns`, `post_match_filter`, diagnostics, `columns_N` |
| `fof`, `nway` | `OptionError` | `fof`: `matches="all"`, `angular-separation`/`scaled-positional-errors`/`error-ellipse`; both: no `pairwise_epochs`, diagnostics |
| `cds-server`, `tap-server` | reroute to a download | `angular-separation`, `matches="all"`, `matched`; no ID join, epoch options, priors, scoring, extra columns, filter, diagnostics, `columns_N`, region |

A **reroute** gives an internal shortcut up for a general path that honours the
request in full; it is logged and never an error. The functions:

- `first_gap(path, features)`: the first feature `path` cannot honour (a
  `Gap` with its `message()`), or `None`;
- `require(path, features)`: raise `OptionError` on a gap;
- `require_read(path, params)`: raise `OptionError` when `params` sets an
  option that only other paths read;
- `spec_features(spec)` and `request_features(req)`: the features of a
  `MatchSpec` or `MatchRequest`;
- `remote_union(sources, params)`: whether `union_match` sends a full-sky
  union of remote surveys to `ray-union` (also used by `xmatcher match --plan`).

---

### Local search: torchsky zone index and Astropy

`fast` and `astropy` are alternative in-process candidate searches. Their
relative speed depends on catalogue sizes, candidate density and hardware;
measure on representative data with
[`scripts/bench_engines.py`](../scripts/bench_engines.py)
(`pixi run bench --help`): identity, displaced-counterpart, crowded and
`scaled-positional-errors` workloads, each run checked against the true pairs
or the `fast` engine's, plus wide-table and CLI timings, a choice of engines
(Ray starts only when chosen), and JSON results that a later run compares
against as a baseline. CI keeps each `pixi run bench-smoke` result as the
`bench-linux` artifact. The zone index, the search radius per matcher and the
`extra_distance_columns` ranking are described in
[algorithms §3](algorithms.md#3-candidate-search).

---

## I/O helpers

```python
from xmatcher import (
    scan_frame,
    write_frame,
    astropy_table_to_polars,
    polars_to_astropy,
)
from xmatcher.io_utils import FrameLike, check_output, is_hats_dir
```

| Name | Signature | Description |
|---|---|---|
| `scan_frame` | `(path: str \| Path) -> pl.LazyFrame` | Lazy scan of `.parquet`, `.csv`, `.tsv` and `.tab`. `.fits`/`.fit`/`.fts` files are read eagerly through `xmatcher.io_utils.read_fits_batches` (torchfits; Astropy for Astropy-serialized masks or a table torchfits rejects), with NaN floats and blank strings read as nulls as Astropy does, and returned as a lazy frame; a file with several tables is refused. Text and FITS files may be gzip-compressed (`.csv.gz`, `.tsv.gz`, `.fits.gz`). Other suffixes, including HATS directories, raise `InputError`; use `scan_hats` for HATS. |
| `check_output` | `(path: str \| Path, schema: pl.Schema \| None = None) -> None` | Raises `InputError` when `write_frame` could not write `path`: an unknown or `.gz` suffix, a destination it would not replace, or (with `schema`) a column the format cannot hold. Call it before a long computation; `write_frame` calls it first. In `xmatcher.io_utils`. |
| `write_frame` | `(frame: FrameLike, output_file: str \| Path, *, ra_column: str = "ra", dec_column: str = "dec", hats_split_rows: int = 100_000, fallback_positions: Sequence[tuple[str, str]] = (), epoch: float \| None = None) -> None` | Format by suffix. `.parquet` and `.csv` use Polars streaming sinks; `.tsv`/`.tab` are tab-separated; `.fits`/`.fit`/`.fts` are standard binary tables streamed by the `convert` writer (`TNULL` integer nulls, NaN float nulls, blank string nulls) from a staged Parquet copy. A single-file output goes to a temporary file beside it and is renamed into place, so an interrupted write leaves the previous file. `.hats` writes a HATS tree partitioned on `ra_column`/`dec_column` with at most `hats_split_rows` rows per pixel. With `fallback_positions` (other catalogues' `(ra, dec)` columns), a `.hats` output adds `_union_ra`/`_union_dec`, the first non-null position per row, and partitions on them. `epoch` is written to a `.hats` output as the epoch of its positions (`hats_coordinate_epoch`). A `vos:` output is staged locally and uploaded. |
| `astropy_table_to_polars` | `(table) -> pl.DataFrame` | Converts through Arrow/NumPy buffers. Array columns become `pl.Array` columns, byte-string columns decoded as UTF-8, masked values become nulls. |
| `polars_to_astropy` | `(frame: FrameLike) -> astropy.table.Table` | Collects a lazy frame; nullable columns become `MaskedColumn`. |

### `fill_missing_motion`

```python
from xmatcher import fill_missing_motion

def fill_missing_motion(
    frame: pl.DataFrame | pl.LazyFrame,
    companion: pl.DataFrame | pl.LazyFrame,  # one row per key
    *,
    key: str = "source_id",
    columns: Sequence[str] = ("pmra", "pmdec", "parallax"),
    flag: str | None = "motion_filled",  # None: no flag column
) -> pl.DataFrame | pl.LazyFrame  # as `frame`
```

Copies proper motions into the rows of `frame` that lack them. A row is filled
when its first two `columns` are null or not finite and the `companion` row
with the same `key` has finite values for both; all of `columns` then come
from the companion, cast to `frame`'s types. The companion uses the same
column names and reference epoch. Use it for Gaia DR4, where sources with an
acceleration solution (and some with an orbit) have no motion in
`gaia_source`; their motion is in `nss_acceleration_astro`,
`nss_two_body_orbit` and `all_source`. Raises `CrossMatchError` for a missing
column, a companion key on several rows, or an existing `flag` column.

### `epoch_candidates`

```python
from xmatcher import epoch_candidates

def epoch_candidates(
    measurements: pl.DataFrame,  # ICRS positions in degrees
    reference: str | Path,  # a local HATS tree
    *,
    radius: str | float,  # arcsec: a column name or one value
    epoch: str | tuple[str, str],  # a column of epochs, or of starts and ends
    max_pm_mas_yr: float | None = None,  # bound on the reference's proper motions
    ra: str = "ra",
    dec: str = "dec",
    columns: Sequence[str] | None = None,  # reference columns to return
    pm: tuple[str, str] | None = ("pmra", "pmdec"),  # None: a static reference
    reference_epoch: float | None = None,  # default: that of hats.properties
    epoch_unit: str = "jyear",  # or "jd", "mjd"
    workers: int = 1,
) -> pl.DataFrame
```

Every reference source that comes within `radius` of each measurement during
its epoch window, the measurement's epoch or the interval it was taken in (in
`epoch_unit`; epochs that are no plausible Julian year, such as a JD read as
`jyear`, are an error). The reference positions are at `reference_epoch` with
proper motions in the `pm` columns (mas/yr, the first including $\cos\delta$).
A row whose motion is missing (either component null or NaN) has no motion and
stays at its reference-epoch position; how many of the rows read have none is
logged once, as a warning. Only the partitions within reach are read, each once
([algorithms, 5D](algorithms.md#d-epoch-windows-against-a-hats-reference-epoch_candidates)).

One row per candidate, sorted by `row` and `rank`:

| Column | Meaning |
|---|---|
| `row` | The measurement's row number in `measurements` (from 0). |
| `sep_arcsec` | Closest approach over the window; at a known epoch, the separation then. |
| `sep_max_arcsec` | Largest separation over the window; `<= radius` means within it at every epoch. |
| `epoch_closest` | Julian year of the closest approach. |
| `rank` | 1 for the row's nearest candidate, then 2, ... |

The `columns` follow (default: the reference's `hats_cols_survey_id`). A
measurement without candidates, or without a finite position, has no row.
`max_pm_mas_yr` is required with `pm` and must hold for the whole reference
(Barnard's star moves 10393 mas/yr). `InputError` for a positioned row without
a finite window ($t_0 \le t_1$) or positive radius, a measurement or reference
row with a non-finite position or $|\delta| > 90°$, a reference partition with
a faster source, a reference without the requested columns or a coordinate
epoch, or `columns` that would shadow an output column. `workers` > 1 reads
partitions in that many processes.

```python
# Literature stars at unknown epochs, survey spectra at their dates, against DR4
meas = meas.with_columns(
    pl.coalesce("epoch", pl.lit(1990.0)).alias("t0"),
    pl.coalesce("epoch", pl.lit(2025.0)).alias("t1"),
)
cand = epoch_candidates(
    meas,
    "hats/gaia/dr4_all_source",
    radius="radius_arcsec",
    epoch=("t0", "t1"),
    max_pm_mas_yr=12000,  # above Barnard's star
    columns=["source_id", "phot_g_mean_mag", "in_gaia_source"],
    workers=8,
)
best = cand.filter(pl.col("rank") == 1)
```

### `xmatcher.convert.convert`

Streaming conversion between FITS, Parquet, HATS and CSV. Not re-exported
from `xmatcher`; import it from `xmatcher.convert`.

```python
from xmatcher.convert import ConvertReport, convert

def convert(
    src: str | Path,
    dst: str | Path,
    *,
    columns: Sequence[str] | None = None,
    hdu: int | str | None = None,
    ra_column: str | None = None,
    dec_column: str | None = None,
    hats_split_rows: int = 1_000_000,
    hats_max_order: int = 10,
    keep_healpix29: bool = False,
    batch_rows: int = 262_144,
    spill_rows: int = 4_000_000,
    overwrite: bool = False,
    epoch: float | None = None,
) -> ConvertReport
```

- Formats come from the paths: `.fits`, `.fit`, `.fts`; `.parquet` (a file,
  or as input a directory of Parquet files, with the columns of every file and
  the keys of a hive layout); `.csv`, `.tsv`, `.tab`; `.hats`, or as input any
  HATS directory. FITS and CSV inputs may be gzip-compressed (`.fits.gz`,
  `.csv.gz`); a `.gz` output is refused. Every pair works in both directions,
  with memory bounded by `batch_rows`.
- FITS is read by `xmatcher.io_utils.read_fits_batches`: torchfits streams
  it (`TNULL` integers become nulls), and Astropy reads it whole when Astropy
  serialized its masks or torchfits rejects it. It is written as one
  binary-table HDU in a single pass; `TNULL` is written only for an integer
  column with nulls, as a value the column does not use (a column with nulls
  that uses both extremes of its type raises `InputError`). String widths
  and integer null values take one extra pass over those columns.
- A HATS input is read from `Npix=N.parquet` files or `Npix=N/` directories; a
  partition whose columns differ from the first one's raises `InputError`.
  A CSV input takes its columns from the header, so a header-only file keeps
  them.
- A HATS output is written in three passes: count rows per HEALPix cell at
  `hats_max_order`, choose an adaptive tiling that splits cells holding more
  than `hats_split_rows` rows (spilling at most `spill_rows` buffered rows), and
  write each partition sorted by `_healpix_29` with spec-conformant metadata.
  `ra_column`/`dec_column` default to the source's HATS columns or one
  unambiguous common name.
- `epoch` (a Julian year, e.g. `2016.0`) is the coordinate epoch of the
  positions, recorded in the HATS output as `hats_coordinate_epoch`, which
  the engines, `epoch_candidates` and `qa_hats` read. Without it a HATS
  source's declared epoch is kept (one that is not a Julian year, such as
  `B1950`, is copied as written) and other sources record none. convert does
  not move positions: an `epoch` that differs from the epoch a HATS source
  declares, an `epoch` with a non-HATS output, and a value that is not a
  finite Julian year (a JD, say) raise an error before anything is written.
- `columns` selects and orders columns; `hdu` names the FITS table HDU
  (default: the file's only table).
- Reading a HATS tree drops `_healpix_29` unless `keep_healpix29=True`;
  writing one adds it. Row order follows the source, except that HATS output
  is ordered spatially.
- The output is written to a temporary path and renamed on success. An
  existing output raises `InputError` unless `overwrite=True`; it is then
  replaced only after the source has been read and the new output written,
  so a failed conversion leaves it in place. Overwriting the input itself is
  refused. A missing input or an unknown
  format also raises `InputError`.

`ConvertReport` is a dataclass with `src_format`, `dst_format` (each
`"fits"`, `"parquet"`, `"hats"` or `"csv"`), `rows`, `columns` (`list[str]`)
and `partitions` (HATS output partitions; `0` otherwise).

### `project_hats`

`xmatcher.project_hats` (defined in `xmatcher.hats_project`) writes a narrow
HATS tree with only the requested columns, preserving the partition layout
(including zero-row partitions) and row counts.

```python
def project_hats(
    source: CatalogueSource | str | Path,
    output: str | Path,
    columns: Sequence[str],
    *,
    cache_root: str | None = None,
    hats_split_rows: int = 100_000,
    no_sync: bool = False,
    rate_limit_rps: float = 1.0,
    resume: bool = False,
    overwrite: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]
```

- `source` is a local HATS tree, or the name, identifier or URL of a remote
  HATS or TAP catalogue. An
  HTTP(S) HATS tree is projected partition by partition without mirroring
  the full tree. Other remote sources are mirrored first; with `no_sync=True`
  a cached mirror must already exist.
- Unknown columns, an empty column list, and an output that overlaps its
  input raise `CrossMatchError` before anything is written. A non-empty
  output is rejected unless `overwrite=True`, which replaces a HATS tree, or
  `resume=True`, which requires a matching
  `project.state` fingerprint (the source, the columns, and every input
  partition file with its size or, for a local tree, its fingerprint) and
  reuses finished partitions.
- The output's properties keep the source's name, epoch and description,
  and a column key (`hats_col_ra`, `hats_cols_survey_id`, ...) only when its
  columns are selected. The columns must include the positions: a
  HATS catalogue without them cannot be opened or matched.
- Returns a dict with `rows`, `columns` and `partitions`.

### `export_hats` and `scan_hats`

`xmatcher.export_hats` and `xmatcher.scan_hats` (defined in
`xmatcher.hats_export`) flatten a local HATS tree to one `.parquet` or `.fits`
file, or return a lazy Polars scan over its partitions.

```python
def scan_hats(
    src: CatalogueSource | str | Path,
    *,
    columns: Sequence[str] | None = None,
) -> pl.LazyFrame

def export_hats(
    src: CatalogueSource | str | Path,
    output: str | Path,
    *,
    columns: Sequence[str] | None = None,
    keep_healpix29: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]
```

- The source must be a HATS tree (a `properties` file); anything else raises
  `CrossMatchError`. A tree without data partitions is an empty catalogue
  only when it declares `hats_nrows=0`.
- `scan_hats` pushes `columns` into the Parquet scan. Collecting the result
  may still need memory proportional to the selected data.
- `export_hats` writes Parquet through `write_frame`'s streaming sink and
  FITS through `xmatcher.convert.convert`. Other output suffixes raise
  `InputError`. An existing output raises `InputError` unless
  `overwrite=True`; it is replaced only once the new file is complete.
- Without `columns`, `_healpix_29` is dropped unless `keep_healpix29=True`;
  with `columns`, the list decides.
- Returns a dict with `rows`, `columns`, `partitions` and `output`.
- Remote HATS URIs must be mirrored first. Keep survey-scale trees
  partitioned when a single file is not required.

---

## HATS quality checks

`xmatcher.qa_hats` runs the checks of [`xmatcher qa-hats`](cli.md#xmatcher-qa-hats)
and returns the report, which it also writes to `output_dir` when given:

```python
def qa_hats(
    hats_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    id_columns: Sequence[str] | None = None,
    phot_columns: Sequence[str] | None = None,
    err_columns: Sequence[str] | None = None,
    epoch: float | None = None,
    epoch_column: str | None = None,
    epoch_format: str | None = None,  # "jyear", "mjd", "jd" or None to detect
    gaia_ref: str | Path | None = None,
    sample_parts: int | None = None,
    expect_acl: str | None = None,  # "public", "private" or None
    ps1_ndet_audit: bool = False,
    ra_column: str | None = None,
    dec_column: str | None = None,
    column_kinds: Mapping[str, str] | None = None,
    gaia_checks: GaiaChecks | None = None,
) -> dict[str, Any]
```

`report["overall_verdict"]` is `"PASS"`, `"WARN"` or `"FAIL"`, and the report
holds each layer's checks; `xmatcher.hats_qa.format_report(report)` is the text
the command prints. A column name that is not in the files raises `OptionError`,
and a path that is not a HATS catalogue `InputError`; damage inside the tree
is a finding of the report, never an exception.

- `err_columns` are photometric error or inverse-variance columns (layer 5).
  Positional errors (layer 4) are the first known RA/Dec error pair
  (`ra_error`/`dec_error`, `raMeanErr`/`decMeanErr`, ...) or the columns
  `column_kinds` gives a positional kind. `e_RA_ICRS`/`e_DE_ICRS`, in mas or
  arcsec depending on the VizieR catalogue, are summarised as stored.
- `column_kinds` maps a column to what it is, overriding name detection,
  `phot_columns` and `err_columns` for that column: `mag` or `flux` (photometry;
  a `mag` column is also in the Gaia colour locus), `phot_error` (must be
  positive), `phot_ivar` (0 is no measurement), `pos_error_mas`,
  `pos_error_arcsec`, `pos_error_deg`, `pos_ivar_deg2`, or `ignore`
  (`xmatcher.hats_qa.COLUMN_KINDS`). Another kind raises `OptionError`.
- `gaia_checks` (`xmatcher.GaiaChecks`, a frozen dataclass) holds the
  thresholds of the `gaia_ref` checks: `pm_min_mas_yr=50`,
  `pm_radius_arcsec=1.5`, `pm_unknown_epoch_radius_arcsec=5`,
  `locus_radius_arcsec=1`, `locus_g_min=15`, `locus_g_max=18`,
  `locus_max_abs_median=10` and `locus_max_mad=5` (magnitudes), and
  `max_matches=50_000` stars per check (the report says `capped` when it is
  reached). The colour locus moves each Gaia star to the epoch of the row it
  is compared with (the epoch column, else the catalogue's epoch); a star
  without proper motion stays where it is.
- `sample_parts` limits the row-level checks of layers 2 to 6, not the
  structure checks of layer 1 or the access check of layer 6, which walks
  every directory and file and reports the exact number of violations
  (`acl.n_violations`; the first 20 are listed).

---

## Mirroring and caching (`xmatcher.mirror`)

The mirror backs offline queries, `xmatcher sync`, and the `ray-union` and
`ray-anchor` routes.

```python
from xmatcher.mirror import TokenBucket, ensure_mirrored, sync_catalogue
from xmatcher.storage import open_storage
```

- `sync_catalogue(src, *, cache_root=None, ...) -> SyncStats` mirrors a
  `CatalogueSource`; `ensure_mirrored(src, ...) -> CatalogueSource` mirrors
  when needed and returns a source pointing at the local copy. A TAP table is
  counted first and refused above `max_rows` rows (default 1,000,000).
  `auth_session` holds the credentials of the source's archive
  (`CatalogueResolver().auth_config.get_auth_session(src.archive)`); they are
  sent to that archive's host only.
  `open_storage(root)` returns a storage backend for a POSIX path or a `vos:`
  URI. Its `parquet_footers(rel)`, `parquet_row_count(rel)` and
  `parquet_schema(rel)` read only the Parquet footers of a file or an
  `Npix=N/` partition: on `vos:` through HTTP range requests of the python
  `vos` client (one or two per file).
- **Cache root.** `XMATCHER_CACHE_ROOT`, then `cache.root`, then
  `~/.cache/xmatcher`. A catalogue is stored under
  `<cache>/<name>/<version>/`.
- **Cache roots.** `xmatcher.storage.all_cache_roots(cache_cfg)` returns the
  writable roots (primary, then `cache.replica_roots`).
  `community_roots(cache_cfg)` returns the read-only roots
  (`XMATCHER_COMMUNITY_ROOTS`, else `cache.community_roots`, else an empty
  list). `assert_writable(path, label)` raises `xmatcher.ReadOnlyRootError` (a
  `ConfigError`) for a path inside a read-only root;
  `LocalStorage`/`VOSpaceStorage` opened there read normally and refuse every
  write.
- **Read-only copies.** `ensure_mirrored`, `locate_mirrored` and
  `sync_catalogue` take `read_roots=` (default `community_roots()`) and first
  call `xmatcher.community.resolve_in_place(src, read_roots=..., cache_root=...)`,
  which returns `src` repointed at a verified community tree (matched by
  `sync.json` source URL and version) or `local_paths`
  copy, with `read_only_origin` set and the entry metadata kept, or `None`.
  `verify_tree(path, src)` is the check (properties, partition index, complete
  sync record, pinned `hats_nrows`/`obs_collection`/coordinate columns).
  `community_index(roots, cache_root=...)` lists the sync records, cached under
  the writable cache root. `draft_hats_entry(location, name=...)` backs
  `xmatcher adopt hats`.
- **Catalogue keys.** `local_paths` (list of equivalent read-only trees),
  `hats_nrows` and `obs_collection` (pins a copy must match) map to
  `CatalogueSource.local_paths`, `expected_hats_nrows` and
  `expected_obs_collection`. When `access_identifier` uses an unset
  environment variable, the first `local_paths` entry stands in for it.
- **Remote HATS.** Trees over HTTP(S), `vos:`, `s3://` or `hf://` are
  mirrored into the cache. The manifest records each file's size; a file whose
  advertised size is unchanged is skipped, so use `--force` to pick up
  upstream edits that keep the same size.
- **Anonymous S3.** `xmatcher.s3.S3Remote` uses ListObjectsV2 and plain
  GET/HEAD over HTTPS: a public bucket tree is listed (one paginated walk,
  sizes included) and staged without `boto3` or credentials. It is
  read-only, so mirrors go to the cache, never back to the bucket.
  `XMATCHER_S3_ENDPOINT` selects an S3-compatible endpoint (path-style URLs).
- **Anonymous Hugging Face.** `xmatcher.hf.HFRemote` walks the Hub tree API
  (`Link`-cursor pagination, sizes included) and streams
  `/resolve/<revision>/<path>` downloads, so an `hf://datasets/<owner>/<name>`
  tree mirrors without `huggingface_hub`, a token or a clone. It is
  read-only; a gated or private dataset is reported as denied.
  `XMATCHER_HF_ENDPOINT` selects a Hub-compatible endpoint.
- **TAP tables.** Downloaded in keyset pages with a resume manifest
  (`sync.json`); a stable, unique, non-null key is required. The mirror holds
  `default_columns` and every column that the entry names (errors, motions,
  epoch). Re-sync counts the rows of each stored key range (`COUNT(*)`) and
  fetches the ranges whose count changed; an edit that keeps the count needs
  `--force`.
- **Rate limiting.** `TokenBucket(rps, burst=10)` is a thread-safe per-host
  token bucket (`rps=0` disables it). Mirror HTTP requests retry 429, 502,
  503 and 504 responses, truncated bodies and transient network errors,
  waiting `Retry-After` (or 1 s) plus exponential backoff, capped at 60 s
  (a longer `Retry-After` is cut to the cap) and stretched by up to 10% at
  random so parallel workers do not retry together.

---

## Association contract & provenance graph (`xmatcher.releases.association`)

`xmatcher.releases.association` implements the content-addressed association
contract `xmatch.association.v1`: candidate associations, component graphs and
identity continuity between releases. The normative schema is in
[association-v1.md](association-v1.md).

```python
from xmatcher.releases.association import (
    AssociationComponent,
    AssociationComponentMember,
    AssociationDecision,
    AssociationMemberEquivalence,
    AssociationProvenance,
    AssociationRecord,
    ScoreSemantics,
    iter_association_release,
    verify_association_component_release,
    verify_association_release,
    write_association_component_release,
    write_association_member_equivalence_release,
    write_association_release,
)
```

### Data models

#### `AssociationRecord`

A frozen dataclass for one evaluated candidate pair. Construction validates
every field and raises `ReleaseError` on violations.

| Field | Meaning |
|---|---|
| `evidence_id`, `source_id`, `candidate_id` | Opaque, release-scoped identifiers. |
| `method`, `method_version` | The method that produced the record. |
| `separation_arcsec` | Non-negative great-circle separation after epoch propagation. |
| `evaluation_epoch_jyear` | Positive Julian-year epoch, or `None` together with the `epoch_unknown` flag. |
| `decision` | `AssociationDecision`: `candidate`, `selected` or `rejected`. |
| `score_name`, `score_value` | Score label and finite value. |
| `score_semantics` | `ScoreSemantics`: `ranking_score` (any finite value, not a probability), `assumed_prior_posterior` (in $[0, 1]$, uncalibrated), or `calibrated_probability` (in $[0, 1]$; requires `calibration_id`). |
| `calibration_id` | Required for `calibrated_probability`, otherwise `None`. |
| `flags` | Unique free-text flags, stored sorted. |
| `provenance` | `AssociationProvenance(input_release_ids, software_version, parameters_sha256)`. |

`association_id` is a derived property:
`xmatch.association.v1:<sha256>` over the schema version, `evidence_id`,
`source_id`, `candidate_id`, `method`, `method_version`,
`evaluation_epoch_jyear`, and the provenance fields.

#### `AssociationComponent` and `AssociationComponentMember`

Sidecar graph of multi-catalogue components.

- `AssociationComponent(association_release_id, members, parent_component_ids=())`:
  the members of one component and the parent-release components it
  continues, which records splits and merges across releases.
- `AssociationComponentMember(input_release_id, member_id)`: a source in one
  input catalogue release (for example `input_release_id="catalog:gaia_dr3:v1"`).
- `AssociationMemberEquivalence(parent_association_release_id,
  current_association_release_id, parent_member, current_member)`: maps a
  member between two association releases.

### Release files

```python
# 1. Write an association release (records ordered by association_id)
manifest = write_association_release(
    sorted_records,
    "releases/cosmos_v1",
    provenance=provenance,
)

# 2. Verify checksums and ordering; fails closed
verified_manifest = verify_association_release("releases/cosmos_v1")

# 3. Stream records with bounded memory
for record in iter_association_release("releases/cosmos_v1"):
    process(record)

# 4. Write the component graph sidecar
comp_manifest = write_association_component_release(
    components,
    association_release_directory="releases/cosmos_v1",
    directory="components/cosmos_v1",
)
```

The module also provides `load_*_manifest`, `iter_*` and `verify_*`
functions for component, component-delta and member-equivalence releases.

---

## Exceptions

`xmatcher` raises these public exceptions; all derive from `CrossMatchError`:

```text
CrossMatchError          (base class; matching and request errors)
├── ConfigError          (missing, malformed or invalid registry YAML)
│   └── ReadOnlyRootError (a write inside a read-only community root)
├── InputError           (unreadable or unsupported input or output)
│   ├── UnknownCatalogueError (no file, HATS directory or catalogue has this name)
│   └── ReleaseError     (an invalid release, or an invalid record or table for
│       │                 one; also a ValueError; in xmatcher.releases.release_io)
│       └── ReleaseExistsError (the release path exists; also a FileExistsError)
├── OptionError          (invalid MatchSpec/MatchRequest value, or an option
│                         combination no execution path runs; also a ValueError)
├── UnknownOptionError   (unknown **params keyword; also a TypeError)
├── TapError             (failed TAP query or job)
│   └── ArchiveUnreachableError (no connection to the archive's server; .host)
└── StiltsError          (STILTS subprocess failure or missing STILTS)
```

`CrossMatchError.source`, when set, holds the user-supplied identifier that
caused the error; `InputError(message, *, source=None)` sets it. One
`except CrossMatchError` catches every xmatcher error.

---

## Catalogue and model-training products

`xmatcher.releases.observations` supplies `source_inventory`,
`namespaced_source_id`, `normalize_photometry`, `normalize_property_evidence`,
`required_observation_columns`, `validate_source_inventory`,
`write_observation_release` and `verify_observation_release`.
`xmatcher.releases.candidates` supplies `write_candidate_release`,
`verify_candidate_release` and `normalize_candidate_hypotheses`. See
[Publishing releases](releases.md) for what these modules are for, and
[observation mappings](observations.md) and the
[catalogue-to-model pipeline](catalogue-pipeline.md) for contracts and
examples.

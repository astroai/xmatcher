# xmatcher user guide

Workflows for astronomical catalogue crossmatching with `xmatcher`: formats,
remote archives, local mirrors, matchers, joins and execution paths.
Install the package first ([install.md](install.md)); for a first run see the
[README quickstart](../README.md#quickstart). Reference material lives in the
[CLI Reference](cli.md), [Python API Reference](api.md) and
[Algorithms & Mathematics](algorithms.md).

---

## 1. Formats & storage

`xmatcher` reads Parquet and CSV lazily through Polars and FITS through
torchfits. Output can be written by a streaming sink, but the local match
engines collect coordinates and candidate pairs in memory; see
[§6](#6-choosing-an-execution-path) for the paths that bound memory.

```mermaid
flowchart LR
    subgraph Inputs
        A1[".parquet"]
        A2[".csv / .tsv"]
        A3[".fits / .fit / .fts"]
        A4["HATS Directory"]
        A5["TAP / ADQL"]
    end

    subgraph "Readers and Matching"
        B1["Format-specific readers"]
        B2["Match engines; memory behavior varies"]
    end

    subgraph Outputs
        C1[".parquet (Streaming Sink)"]
        C2[".csv / .tsv (Streaming Sink)"]
        C3[".fits (Streaming binary table)"]
        C4[".hats (Partitioned Tree)"]
        C5["vos: VOSpace Upload"]
    end

    A1 & A2 & A3 & A4 & A5 --> B1 --> B2 --> C1 & C2 & C3 & C4 & C5
```

### Supported formats for `xmatcher match`

| Format | Extension | Read | Write | Memory |
|---|---|---|---|---|
| **Parquet** | `.parquet` | `pl.scan_parquet` | Polars streaming sink | Scan and output can stream; matching materializes coordinates and pairs |
| **CSV** | `.csv` | `pl.scan_csv` | Polars streaming sink | As Parquet |
| **TSV / Tab** | `.tsv`, `.tab` | `pl.scan_csv(separator="\t")` | Polars sink | As Parquet |
| **FITS** | `.fits`, `.fit`, `.fts` (input also `.fits.gz`) | torchfits, with an Astropy fallback for Astropy-serialized masks or unsupported tables; NaN floats and blank strings read as nulls | Streaming binary table (the `convert` writer) | Read eager; write staged through Parquet, bounded |
| **HATS** | directory | Native HATS pixel reader | `write_hats()` / `ray_union` | Partitioned input; matching memory depends on engine and path |
| **VOSpace** | `vos:*` | Staged locally through the python `vos` client (`storage.py`); schemas and row counts read only the Parquet footer (HTTP range requests); a missing node reads as absent, while a denied or failed request is an error | Written locally, uploaded to a temporary node and renamed over the target | As the local format |
| **S3 (HATS)** | `s3://bucket/prefix` | Anonymous HTTPS listing/GET (`s3.py`) into the local mirror | Not a write target | Streamed transfer |
| **Hugging Face (HATS)** | `hf://datasets/owner/name` | Hub tree API listing + `/resolve` download (`hf.py`) into the local mirror | Not a write target | Streamed transfer |

How values are read, the same in a match and in `xmatcher convert`:

- **CSV and TSV**: a column's type is the narrowest that holds every value of
  the file, with or without plus signs. Integers written with leading zeros (`00123`) are identifiers and
  stay strings. In a file written with spaces after its separators, column
  names included (`id, ra, dec`), the spaces around the names and values are
  ignored; under a plain header they are part of the values. Comment lines that
  start with `#` are refused, above the header and below it: remove them first.
- **FITS**: an undefined logical value is null, not false.
- **Units**: a FITS table, an astropy table, and a Parquet file or HATS tree
  converted from one declare the units of their columns (the output of a match
  declares none: name its `pos_err_units` to match it again). Positional errors are read in the
  declared unit; a different `pos_err_units` wins, with a warning. Positions not
  in degrees, proper motions not in mas/yr, parallaxes not in mas and radial
  velocities not in km/s are refused. A unit that astropy does not know (`MAS`)
  is reported, and the column read in the unit a match expects.
- **HATS output**: right ascensions are written in [0, 360). A `_healpix_29`
  index column, which `convert` and a bounded-memory match add, is computed from
  the positions of the tree itself.

A remote HATS tree (HTTP(S), `vos:`, `s3://`, `hf://`) is matched from its
local mirror: run `xmatcher sync` first
([§3](#3-local-mirroring--offline-caching-xmatcher-sync)), or use
`engine="ray-union"` / `engine="ray-anchor"`, which mirror their inputs on
demand.

### Results and output files

```python
import polars as pl

from xmatcher import CrossMatch

cm = CrossMatch()

# Write the result through the output sink; returns None.
# The sink streams, but the match itself still runs in memory.
cm.crossmatch(
    "catalog_a.parquet",
    "reference_survey.parquet",
    output_file="out.parquet",
)

# Without output_file the result is a Polars DataFrame.
pairs = cm.crossmatch("catalog_a.parquet", "catalog_b.csv")
close = pairs.filter(pl.col("sep_arcsec") < 0.5).select("ra", "dec", "phot_g_mean_mag")
```

Every positional match of two catalogues carries a great-circle `sep_arcsec`
column; with three or more, `sep_arcsec_2`, `sep_arcsec_3`, … hold each later
catalogue's separation. Columns of the second catalogue that collide with the
first take a `_2` suffix.

A single-file output (`.parquet`, `.csv`, `.tsv`, FITS) is written to a
temporary file beside it and renamed into place, so an interrupted write leaves
the previous file, never a truncated one. An output whose format cannot hold
the result (a list column in CSV or FITS, more than 999 FITS columns) is
refused by name. Compressed inputs are read; outputs are not compressed. FITS
output is a standard binary table: integer nulls use `TNULL`, float nulls NaN,
and a null string is written blank, so it reads back as null like an empty
string. A `.hats` output records the epoch of its positions as
`hats_coordinate_epoch` in its `hats.properties`: the catalogue's own, also for
a match at `target_epoch`, except for `ray-union`, which writes
[the moved positions](#distributed-full-sky-union-ray-union).

### Converting and flattening catalogues

`xmatcher convert <source> <output>` converts between FITS, Parquet, HATS and
CSV in any direction; the output suffix names the format. Rows stream in Arrow
batches (`--batch-rows`, default 262,144), so memory stays bounded. FITS is
written by a streaming binary-table writer rather than Astropy; a HATS output
takes three passes over the input (count, tile, write), with the tiling set by
`--hats-split-rows` and `--hats-max-order`. Reading a HATS tree drops its
`_healpix_29` index column unless `--keep-healpix29` is given. With
`--overwrite`, an existing output is replaced only after the new one is
complete.

```bash
xmatcher convert gaia_field.fits gaia_field.hats
xmatcher convert survey.parquet survey.hats --ra-column RA_ICRS --dec-column DE_ICRS
xmatcher convert gaia_field.hats gaia_field.parquet --columns source_id,ra,dec
xmatcher convert survey.hats survey.fits --overwrite
```

To hand a HATS tree to tools that read only ordinary tables, flatten it with
`xmatcher export-hats <source> <out.parquet|out.fits>` (Python:
`xmatcher.export_hats`, or `xmatcher.scan_hats` for a lazy Polars scan).
Parquet export scans the Npix partitions lazily; FITS export goes through the
`convert` writer in one bounded-memory pass. `_healpix_29` is dropped unless
`--keep-healpix29` is given. The source must be a HATS tree, and an existing
output is refused unless `--overwrite` (`overwrite=True`) is given. A flat
file of a survey-scale tree is still large; keep the HATS layout when a single
file is not required.

---

## 2. Remote archives & discovery

`xmatcher` ships catalogue and endpoint configurations for several TAP
services. Availability, access policy, table schemas and service limits change;
check them with `xmatcher search` / `xmatcher describe` before large queries.

### Catalogue identifiers

Every catalogue position accepts a local file or HATS directory, a configured
name or alias (`gaia`, `ps1`; `xmatcher list --aliases` prints them all), or an
explicit identifier: `vizier:<id>` (`vizier:II/349/ps1`),
`tap:<endpoint>/<table>` (`tap:noirlab/nsc_dr2.object`) or `hats:<url-or-name>`
(`hats:two_mass`, `hats:s3://stpubdata/gaia/gaia_dr3/public/hats`). Explicit
prefixes are checked first and configured names before the filesystem, so a
local file named like a catalogue needs a path prefix (`./gaia`).
[naming.md](naming.md) gives the full resolution order and naming grammar;
[hats-sources.md](hats-sources.md) covers `hats:` lookups.

### Matching against a remote TAP catalogue

When one input is local and the other is a remote TAP or CDS catalogue,
`xmatcher` downloads the remote rows around the local sources and matches
locally. The region is one cone enclosing the local catalogue plus the match
radius; when that cone is wider than 1° and up to 32 cones around groups of
local sources cover less than half its area, each group is downloaded
separately, four at a time, and every remote row is kept once. A sparse all-sky
target list therefore does not download the whole sky. If the remote catalogue
has been mirrored with `xmatcher sync` and the mirror holds every requested
column, the cones are read from the mirror instead. A remote HATS catalogue
without a local copy is an error that names `xmatcher sync` and
`--engine ray-union`.

```bash
# Gaia DR3 within the footprint of my_sources.csv
xmatcher match my_sources.csv gaia -r 1.0 -o matches.parquet

# Explicit cone: 0.05 deg around Vega
xmatcher match gaia my_catalog.csv --cone-ra-deg 279.23 --cone-dec-deg 38.78 \
    --cone-radius-deg 0.05 -r 1.5
```

Two server-side routes skip the download: a local-vs-CDS match uses the CDS
XMatch service, and two remote tables on the same TAP endpoint are joined
there. Both apply only to `match_method="angular-separation"`, `matches="all"`,
inner joins (`matched`), automatic engine selection, and no explicit region, ID
join, post-filter, N-D feature, column projection, target epoch or
probabilistic/photometric scoring. Other requests download a region and match
locally.

The same-endpoint join returns each table's `default_columns`, or every column
its `TAP_SCHEMA` lists when it has none, like a local match. Every TAP and
VizieR request carries a timeout (15 s to connect, 300 s per read) and is
retried on HTTP 429, 502, 503 and 504 and on dropped connections, waiting
`Retry-After` (or 1 s) plus exponential backoff; one TAP query (submission,
job wait and download) is abandoned after 6 hours. An archive that accepts no
connection is tried twice; the error (`ArchiveUnreachableError`) then names
the other archives that have the catalogue. `gaia` is read from CDS VizieR,
`gaia_esa` from ESA and `gaia_noirlab` from NOIRLab: the same sources, under
each archive's own column names. A TAP result the service
truncated at its row limit (`MAXREC` overflow) is an error rather than a
silently short table: narrow the region, or mirror the table with
`xmatcher sync`, which pages through it.

The cones around the local sources reach `radius_arcsec` beyond them, which
also bounds `scaled-positional-errors` and `error-ellipse` pairs. A score that
compares the candidates with the field around them reads more of it: `auf`,
`macauff` and `--diagnostics` reach the outer edge of the annulus where they
count background sources, `ml` and `xgb` twice the radius, and scores that use
magnitudes or a likelihood ratio 7.2′ beyond the radius. With
`target_epoch` or `pairwise_epochs` they reach further, by how far a row can
move over the epochs compared: 10.4″/yr (Barnard's star, the largest known
proper motion) times the span between the target epoch and each catalogue's
epoch (the local catalogue's own row dates when it has them), for each
catalogue with proper motions, plus 0.8″ of parallax per catalogue with
`pairwise_epochs`. For Gaia DR3 matched at J2000, that is 166″. A remote
catalogue that dates each row (`epoch_column`) is taken to be at its declared
`epoch`, and the downloaded rows are checked: rows at other dates are an error,
since the region may then miss some.

An explicit cone (`cone_ra_deg`, `cone_dec_deg` and `cone_radius_deg`) replaces
these regions. When catalogue 1 is remote too, the cone selects its sources, and
the other remote catalogues are read as far beyond it as the match reaches, so
that a source at the edge keeps its counterpart; joins that keep the unmatched
rows of catalogue 2 read every catalogue over the cone itself. A cone is
required when:

- both inputs are remote and the server-side join does not apply (there is no
  local catalogue to derive a region from);
- an epoch match involves a remote catalogue that dates each row and declares
  no epoch, or a catalogue with proper motions and no epoch.

#### Archive credentials

Public tables need no account. For the tables of an account, set the archive's
user name and password in the environment; `match`, `sync`, `discover`,
`search` and `adopt` then send them (HTTP basic authentication) to that
archive's own TAP host and nowhere else:

| Archive | Variables |
|---|---|
| NOIRLab Astro Data Lab | `XMATCHER_NOAO_DATALAB_USER`, `XMATCHER_NOAO_DATALAB_PASSWORD` |
| CDS VizieR | `XMATCHER_CDS_USER`, `XMATCHER_CDS_PASSWORD` |
| ESA Gaia | `XMATCHER_ESA_GAIA_USER`, `XMATCHER_ESA_GAIA_PASSWORD` |
| CADC | `XMATCHER_CADC_USER`, `XMATCHER_CADC_PASSWORD` |

### Pre-computed crossmatch tables

NOIRLab Data Lab publishes pre-computed 1.5″ nearest-neighbour crossmatch
tables, configured as `nsc_x_gaia`, `des_x_gaia`, `decals_x_gaia`,
`allwise_x_gaia` and `ukidss_x_gaia`. Each row is one survey–Gaia pair
(`ra1`/`dec1`, `ra2`/`dec2`, `id1`, `id2`, `distance`). `xmatcher` treats such a
table as an ordinary TAP catalogue positioned at the survey coordinates
(`ra1`, `dec1`): matching your sources against it returns both the survey ID
and the Gaia `source_id` without downloading either full catalogue. The
products carry no per-pair errors; a 0.75″ default positional error is
configured.

```bash
xmatcher match nsc_x_gaia my_stars.csv --cone-ra-deg 279.2 --cone-dec-deg 38.8 \
    --cone-radius-deg 0.01 -r 1.5
```

### Discovering remote tables

```bash
# List configured catalogues (add --aliases for short-name mappings)
xmatcher list
xmatcher list --aliases

# List HATS catalogues registered in the IVOA registry (see hats-sources.md)
xmatcher list --hats

# Full metadata for one configured catalogue
xmatcher describe gaia

# Search every known TAP endpoint for table names containing a substring
xmatcher search rubin
xmatcher search unWISE

# Browse the tables of one endpoint (e.g. NOIRLab Data Lab)
xmatcher discover noirlab

# Column schema of one table, with a suggested YAML snippet
xmatcher discover noirlab --schema nsc_dr2.object

# Probe a table and append it to ~/.config/xmatcher/xmatcher.yaml, under a
# name that `xmatcher list --aliases` does not show yet
xmatcher adopt noirlab ls_dr9.tractor --name legacy_dr9
```

`xmatcher adopt --dry-run` prints the YAML snippet without writing it.
[Configuration file](configuration.md) describes every setting of an entry.

---

## 3. Local mirroring & offline caching (`xmatcher sync`)

`xmatcher sync` mirrors remote catalogues into a durable HATS cache. The cache
root is `--cache-root`, `XMATCHER_CACHE_ROOT`, `cache.root` in
`xmatcher.yaml`, or `~/.cache/xmatcher`, in that order. A bare match output
filename is relative to the working directory unless `XMATCHER_OUTPUT_ROOT`
is set. Configure shared catalogue roots with `XMATCHER_COMMUNITY_ROOTS`.

### Community trees used in place

A catalogue whose HATS tree already sits in a read-only *community root* is
read there in place. Set `XMATCHER_COMMUNITY_ROOTS` (a colon-separated list,
empty to disable) or `cache.community_roots` in `xmatcher.yaml` to enable
lookup in shared releases. xmatcher can find a copy in two ways.

- **Sync records.** A tree copied with xmatcher-style versioning carries a
  `sync.json` naming the upstream URL and version directory. When both match
  a remote HATS catalogue's `access_identifier`, that tree is used.
- **`local_paths`.** A catalogue entry can list equivalent copies without a
  sync record.

The copy must have `hats.properties` (or a legacy `properties`) and a partition
index, a complete sync record when it has one, and the `hats_nrows` /
`obs_collection` / coordinate columns the entry pins. If it passes, it is read
in place with the entry's metadata (epoch, motion, error and id columns,
`default_columns`); if not, the warning names the reason and xmatcher falls
back to the writable cache. `xmatcher sync` reports such catalogues as served
in place and downloads nothing. The index of sync records is cached in
`<cache>/registry/community_index.json` for a day
(`XMATCHER_COMMUNITY_INDEX_TTL` seconds), and a new survey or product directory
invalidates it early.

```yaml
cache:
  root: /data/catalogue-cache
  replica_roots: [/backup/catalogue-cache]
  community_roots: [/shared/hats-releases]
```

Nothing is ever written inside a configured community root: a cache root,
replica root, registry snapshot, index or output directory there raises
`ReadOnlyRootError` before anything is created. The bundled configuration has
entries for community trees with no other alias (`sdss_dr16_photoprimary`,
`ps1_otmo`, `vhs_dr7`, `ls_dr11_sweep`, `des_y6_gold`, ...); see
[HATS sources](hats-sources.md#community-hats-trees).
`xmatcher adopt hats <path-or-url> --name NAME` drafts an entry for another
tree from its properties and schema.

```bash
# Mirror three surveys from their HATS copies
xmatcher sync gaia_hats allwise_hats twomass_hats

# Mirror a TAP table (here from VizieR), up to --max-rows rows
xmatcher sync vizier:VII/118/ngc2000

# Re-sync: compares row counts (TAP) or advertised partition sizes (HATS)
xmatcher sync gaia_hats

# Refetch everything, ignoring the incremental manifest
xmatcher sync gaia_hats --force

# Mirror a catalogue the registry publishes only on S3 (anonymous read)
xmatcher sync hats:euclid_q1_ipac

# Mirror a catalogue the registry publishes on Hugging Face
xmatcher sync hats:mmu_cfa_seccsn
```

Other options: `--rate-limit-rps` (requests per second per host, default 1.0; 0
disables throttling), `--workers` (parallel download workers, default 8),
`--fresh-after DAYS` (skip the change probe for copies fully synced within that
many days), and `--min-free-gib` (fail early when the cache filesystem has less
free space; default 10 GiB, or `XMATCHER_MIN_FREE_GIB`).

What a mirror provides:

1. **Fewer remote queries.** Cone downloads for a mirrored TAP catalogue are
   served from the mirror when it holds every requested column, so repeated
   analyses avoid archive rate limits and outages.
2. **Partitioned local reads.** The mirror is a spatially partitioned HATS
   tree, so a cone reads only the partitions it overlaps.
3. **Distributed matching.** Mirrored HATS trees feed `engine="ray-union"` and
   `engine="ray-anchor"`; the cache path must be visible to the Ray workers.

A TAP table is counted before anything is downloaded, and refused above
`--max-rows` (default 1,000,000; a raised limit is remembered for that table).
`gaia`, `allwise`, `twomass` and most configured surveys name TAP tables of
hundreds of millions of rows: sync their HATS copies instead
(`xmatcher list --hats`). The table is read in pages ordered by its id column
(RA when it has none), which must be unique and non-null, and the mirror is
published only when it holds every counted row. An interrupted first sync
continues from the pages it stored. A re-sync counts the rows in each stored
page's key range and fetches the ranges whose count changed, so it misses edits
that keep the count: use `--force` after those. Remote HATS synchronization compares
advertised partition sizes with the mirror manifest; use `--force` to pick up
upstream edits that keep the same size.

`s3://` and `hf://` sources are read anonymously and always mirrored into the
local cache; see [hats-sources.md](hats-sources.md#s3-hosted-sources) for
access rules and the `XMATCHER_S3_ENDPOINT` / `XMATCHER_HF_ENDPOINT`
overrides.

---

## 4. Crossmatch algorithm cookbook

```python
from xmatcher import CrossMatch, MatchRequest, MatchSpec, SideOverrides

cm = CrossMatch()
```

`radius_arcsec` (CLI `-r`, default 1.0) is a hard ceiling on separation for
every matcher, including the error-scaled ones: `scaled-positional-errors` and
`error-ellipse` can only narrow it. Set it to the largest separation you are
willing to accept.

### Per-catalogue column and error settings

Small local files rarely carry the column metadata that `scaled-positional-errors`,
`error-ellipse` and probabilistic scoring need. In Python, pass a
`SideOverrides` for each catalogue, or the keyword `KEY_N` (`ra_err_column_2`).
On the CLI, the same keyword with dashes is the flag `--KEY-N VALUE` for any
input catalogue `N` (`--ra-err-column-2 e_RAJ2000`).

```bash
xmatcher match xray.fits optical.parquet --match-method scaled-positional-errors -r 5 \
  --ra-err-column-1 ra_err --dec-err-column-1 dec_err --pos-err-units-1 arcsec \
  --ra-err-column-2 e_RAJ2000 --dec-err-column-2 e_DEJ2000 --pos-err-units-2 arcsec
```

Accepted keys are `ra_column`, `dec_column`, `id_column`, `ra_err_column`,
`dec_err_column`, `corr_column`, `pos_err_units` (`arcsec`, `mas`, `arcmin` or
`deg`), `default_pos_error_arcsec`, `epoch`, `epoch_column`, `epoch_unit`
(`jyear`, `jd` or `mjd`), `observer` (`barycentric` or `earth`),
`pm_ra_column`, `pm_dec_column`, `parallax_column`, `radial_velocity_column`,
`frame`, `columns` (the columns to keep) and `lr_magnitude_column`, on the CLI
with dashes. They override YAML metadata and auto-detection for that
catalogue only. In the Python multi-catalogue methods (`crossmatch_multi`,
`union_match`, `fof_match`) the same keys are keyword arguments with a
catalogue suffix, e.g. `ra_err_column_3="e_ra"`.

### A match does what was asked, or fails

`xmatcher` never replaces the matcher or engine you asked for, and never
ignores an option: `scaled-positional-errors` without positional errors,
`engine="ray"` without Ray, `lr_magnitude_column` with
`match_method="angular-separation"` and `sync_workers` without a Ray engine are
all errors that say what is missing.

What each execution path honours is one table, `xmatcher.capabilities.PATHS`,
read by every engine gate. A gap does one of two things:

- **an error** when the request asked for that path: an option combination it
  does not run (`engine="ray-union"` with `matches="best"`, a bounded-memory
  match with `post_match_filter`, `columns_1` on a HATS input) is an `OptionError`,
  a usage error (CLI exit status 2);
- **a reroute** when an internal optimisation gives way to a general path
  that honours the request in full (a CDS XMatch or TAP self-join to a
  download, HATS-native pixel tasks to one global match): logged at
  information level, never an error.

### A. Simple positional matching (`match_method="angular-separation"`)

Fixed great-circle radius: $\text{sep} \le \theta_{\text{radius}}$.

```python
spec = MatchSpec(radius_arcsec=1.2, match_method="angular-separation", matches="best")
result = cm.crossmatch_request(MatchRequest(cat1="cat_a.parquet", cat2="cat_b.parquet", spec=spec))
```

`matches="best"` keeps the nearest counterpart per row of the first catalogue
(ties go to the lowest row index of the second), so one source of the second
catalogue can be the counterpart of several primaries; `matches="all"` keeps every
pair within the radius. `matches="unique"` makes a one-to-one assignment: the
best-ranked pairs are taken first and each source of either catalogue appears
at most once, so a primary whose nearest counterpart is taken by a better pair
gets its next candidate, or none. `matches="mutual"` keeps only the pairs that are
the best of both their sources, as STILTS `tmatch2 find=best` does: a subset of
`matches="unique"`
([algorithms §3](algorithms.md#one-to-one-matching-matchesunique-matchesmutual)).

### B. Per-row error radius (`match_method="scaled-positional-errors"`)

A pair is accepted when its separation is within `max_normalized_offset`
(default 3) times the sum of the two rows' radial errors, and within
`radius_arcsec`. `matches="best"` ranks by separation over that limit. Formulas
and error sources:
[algorithms §4B](algorithms.md#b-sigma-adaptive-matching-match_methodscaled-positional-errors).

```python
# Supply per-side columns/units, or configure equivalent metadata in xmatcher.yaml.
spec = MatchSpec(
    radius_arcsec=2.0,
    match_method="scaled-positional-errors",
    max_normalized_offset=3.0,
    matches="best",
)
req = MatchRequest(
    cat1="gaia_dr3.parquet",
    cat2="hst_sources.csv",
    spec=spec,
    side1=SideOverrides(ra_err_column="ra_error", dec_err_column="dec_error", pos_err_units="mas"),
    side2=SideOverrides(
        ra_err_column="ra_error", dec_err_column="dec_error", pos_err_units="arcsec"
    ),
)
result = cm.crossmatch_request(req)
```

### C. Error ellipses (`match_method="error-ellipse"`)

Uses each row's full 2-D positional covariance (with a declared RA/Dec
correlation column) and accepts a pair when its Mahalanobis distance is at most
`max_normalized_offset` and its separation within `radius_arcsec`; see
[algorithms §4C](algorithms.md#c-sky-ellipse--mahalanobis-distance-match_methoderror-ellipse).

```python
spec = MatchSpec(
    radius_arcsec=5.0, match_method="error-ellipse", max_normalized_offset=3.0, matches="best"
)
req = MatchRequest(
    cat1="chandra_xray.fits",
    cat2="vla_radio.parquet",
    spec=spec,
    side1=SideOverrides(
        ra_err_column="ra_err",
        dec_err_column="dec_err",
        corr_column="ra_dec_corr",
        pos_err_units="arcsec",
    ),
    side2=SideOverrides(
        ra_err_column="ra_err",
        dec_err_column="dec_err",
        corr_column="ra_dec_corr",
        pos_err_units="arcsec",
    ),
)
result = cm.crossmatch_request(req)
```

### D. Proper motions and target-epoch propagation (`target_epoch`)

Propagates coordinates of both catalogues to a common Julian-year epoch before
matching:

```python
spec = MatchSpec(
    radius_arcsec=1.0,
    target_epoch=2016.0,  # Julian-year epoch for both catalogues
)
req = MatchRequest(
    cat1="historical_survey_1995.csv",
    cat2="gaia_dr3.parquet",
    spec=spec,
    side1=SideOverrides(epoch=1995.0, pm_ra_column="pmra", pm_dec_column="pmdec"),
    side2=SideOverrides(epoch=2016.0, pm_ra_column="pmra", pm_dec_column="pmdec"),
)
result = cm.crossmatch_request(req)
```

The same match on the command line:

```bash
xmatcher match historical_survey_1995.csv gaia_dr3.parquet -r 1.0 --target-epoch 2016.0 \
    --epoch-1 1995.0 --pm-ra-column-1 pmra --pm-dec-column-1 pmdec \
    --epoch-2 2016.0 --pm-ra-column-2 pmra --pm-dec-column-2 pmdec -o matches.parquet
```

The entries of `gaia` and `gaia_dr4` declare their epoch and motions; a file
does not. When its motion columns are not named, even if they are called `pmra`
and `pmdec`, it is not moved: `xmatcher` warns, and the match misses fast stars.

To use positional errors as well, choose `error-ellipse`: it needs only the
error columns of §B and C. `scaled-positional-errors` at a target epoch is an
error unless every catalogue that moves declares its full five-parameter
covariance (`astrometric_covariance_columns`, in Python or YAML), as the entries
of `gaia_esa` and `gaia_noirlab` do.

Rows away from the target epoch need a known reference epoch (`epoch` or a
per-row `epoch_column`) and finite proper motions, unless the `pm_prior` model
below is enabled. Target-epoch propagation requires both catalogues in ICRS.
More generally, both inputs must declare the same coordinate frame:
`xmatcher` does not convert frames.

An `epoch_column` holds Julian years unless `epoch_unit` says otherwise:
`"jd"` for Julian Dates (2MASS `jdate`) or `"mjd"` for Modified Julian Dates
(`SideOverrides(epoch_column="mjd_obs", epoch_unit="mjd")`, CLI
`--epoch-column-2 mjd_obs --epoch-unit-2 mjd`). A catalogue-level
`epoch` is always a Julian year. Naming your own `epoch_column` for a
registered catalogue resets the unit to Julian years, unless it is the
registry's own column (`jdate` for `twomass_psc_hats` stays a Julian Date).
Epochs outside 1000–3000 as Julian years are an error, since they come from a
wrong unit (a Julian Date read as years) or from placeholders for unknown
epochs (`0`, `-999`), which should be null.

A local HATS tree takes its position columns and coordinate epoch from its
`hats.properties` (`hats_col_ra`, `hats_col_dec`, `hats_coordinate_epoch`)
unless they are given. A declared epoch that is not a Julian year (`B1950`)
is an error until `epoch_<n>` (CLI `--epoch-N`) is given.

#### Rows without proper motion

A catalogue with proper-motion columns can still lack a motion for some rows:
Gaia DR3 two-parameter sources, or, in Gaia DR4, every source with an
acceleration solution (`nss_acceleration_astro`) and some with a two-body
orbit. Such a row cannot be moved, so it is matched at its catalogue position;
`xmatcher` logs how many rows of each catalogue this affects, or refuses the
match with `require_motion=True` (CLI `--require-motion`). The same holds for a
dated catalogue without motion columns away from the target epoch, and for rows
with no epoch at all; a row without its own epoch takes the catalogue `epoch`,
and a catalogue declaring neither an epoch nor motion is taken to be at the
target epoch. Every engine applies these rules alike
([algorithms §5A](algorithms.md#a-epoch-propagation-target_epoch)). Two
remedies:

- `pm_prior=True` gives those rows the drift uncertainty of §E (with
  `scaled-positional-errors`, without it such rows are an error rather than
  silently stationary);
- `fill_missing_motion` copies the motion measured elsewhere into those rows
  before matching. For Gaia DR4 the non-single-star tables and `all_source`
  carry it:

```python
from xmatcher import fill_missing_motion

gaia = fill_missing_motion(gaia_source, nss_acceleration_astro)  # by source_id
gaia = fill_missing_motion(gaia, nss_two_body_orbit, flag="motion_filled_orbit")
```

A row is filled when its `pmra`/`pmdec` are missing and the companion row
with the same `source_id` has them; `pmra`, `pmdec` and `parallax` are then
all taken from the companion, and the `motion_filled` column marks the row.

#### Each pair at its own epoch (`pairwise_epochs`)

One `target_epoch` fits a catalogue observed at one time. A survey such as
2MASS observed each row on its own night (1997–2001), so a fast star moved
to a single nominal epoch can be arcseconds from where 2MASS saw it.
`pairwise_epochs=True` (CLI `--pairwise-epochs`) instead moves the catalogue
with proper motions to the date of each candidate row of the other catalogue
and measures the separation there. When the other catalogue was observed from
the Earth (`observer="earth"`), the moving star's annual parallax at that date
is added too: a nearby star is otherwise off by up to its parallax (768 mas
for Proxima Centauri).

```python
result = cm.crossmatch(
    "gaia_dr3_field.parquet",
    "twomass_field.parquet",
    radius_arcsec=1.0,
    pairwise_epochs=True,
    matches="mutual",
    epoch_1=2016.0,
    pm_ra_column_1="pmra",
    pm_dec_column_1="pmdec",
    parallax_column_1="parallax",
    radial_velocity_column_1="radial_velocity",
    epoch_column_2="jdate",  # each row's Julian Date
    epoch_unit_2="jd",
    observer_2="earth",  # positions seen from the Earth on that date
)
```

The registry's `twomass_psc_hats` entry (2MASS from LSDB) declares
`epoch_column="jdate"`, `epoch_unit="jd"` and `observer="earth"` already; for
VizieR's `twomass_psc`, or another survey, set them per catalogue.

In two Gaia DR4 × 2MASS test fields at 1″, pairwise epochs without the
parallax find all 34,159 and 24,696 pairs of a barycentric truth (Gaia moved to
each 2MASS row's date), where the nominal 2000.0 epoch gets 19 and 8 of them
wrong or misses them. With the annual parallax, 7 rows take another
counterpart, each a tie: two DR4 sources
within 4 mas of the same separation, or a pair crossing the 1″ radius. The
parallax brings Proxima from 0.72″ to 0.04″ of its 2MASS position.

The catalogue with proper motions and barycentric positions moves (the left one
when both qualify); the other needs epochs and stays where it was observed. Its
rows without a date are matched at its catalogue `epoch`, and logged; without a
catalogue `epoch` they are an error. `observer="earth"` matters only here: a
match at one `target_epoch` applies no parallax. The output keeps catalogue
positions, and `sep_arcsec` is the separation at each pair's date. Pairwise
epochs work with `match_method="angular-separation"`, every `matches` mode and
join type, and every in-memory engine (`fast`, `astropy`, `torchsky`, `ray`).
They exclude `target_epoch` and `pm_prior`, and are two-catalogue only: the
bounded-memory path, `crossmatch_multi`, `union_match` and the Ray
multi-catalogue engines reject them.

### E. Assumed proper-motion drift model (Wilson 2023-inspired)

For a catalogue that has a known epoch but no proper-motion columns, and for
the rows of a catalogue with proper motions whose motion is missing,
`pm_prior=True` (CLI `--pm-prior`, which requires `--target-epoch`) adds an
assumed drift uncertainty, in quadrature, to each row's positional error. The
dispersion depends on Galactic latitude and, with `pm_prior_magnitude_column`
(CLI `--pm-prior-magnitude-column`), on a magnitude used as a distance proxy;
the model is in
[algorithms §5B](algorithms.md#b-assumed-kinematic-drift-prior-pm_priortrue-wilson-2023).
Rows with measured proper motions are propagated as in D and left unchanged by
the prior. The drift enters error-aware matchers, so combine it with
`scaled-positional-errors` or `error-ellipse` and positional errors on both
sides:

```python
spec = MatchSpec(
    radius_arcsec=3.0,
    match_method="scaled-positional-errors",
    target_epoch=2016.0,
    pm_prior=True,
    pm_prior_magnitude_column="rmag",  # optional magnitude proxy, catalogue 1
)
req = MatchRequest(
    cat1="usno_b1.parquet",
    cat2="gaia_dr3.parquet",
    spec=spec,
    side1=SideOverrides(
        epoch_column="epoch", ra_err_column="e_ra", dec_err_column="e_dec", pos_err_units="mas"
    ),
    side2=SideOverrides(
        epoch=2016.0,
        pm_ra_column="pmra",
        pm_dec_column="pmdec",
        ra_err_column="ra_error",
        dec_err_column="dec_error",
        pos_err_units="mas",
    ),
)
result = cm.crossmatch_request(req)
```

This is a population model, not measured motion or a substitute for a
catalogue-specific uncertainty model. Generic TAP schema discovery does not
invent positional errors; configure errors or supply per-side error columns for
uncertainty-aware matching.

### F. Likelihood-ratio counterpart identification (`match_method="likelihood-ratio"`)

The Sutherland & Saunders (1992) method, for cross-identification between
surveys of different resolution (e.g. radio to optical), computed by torchsky
(`catalogs.associate`). The ratio combines a Gaussian offset density with the
second catalogue's magnitude distribution of counterparts against background,
learnt by EM. So is the fraction of the first catalogue's sources that have a
counterpart, unless `lr_counterpart_fraction` (CLI `--lr-counterpart-fraction`)
gives it. `lr_magnitude_column` (a column of the second catalogue) is required,
and both catalogues need positional errors or `default_pos_error_arcsec`.
Formulas, gate and defaults:
[algorithms §6A](algorithms.md#a-sutherland--saunders-1992-likelihood-ratio-match_methodlikelihood-ratio).

```python
spec = MatchSpec(
    radius_arcsec=2.5,
    match_method="likelihood-ratio",
    lr_magnitude_column="r_mag",
)
result = cm.crossmatch_request(
    MatchRequest(
        cat1="radio_catalog.csv",
        cat2="optical_catalog.parquet",
        spec=spec,
        side1=SideOverrides(default_pos_error_arcsec=1.5),
        side2=SideOverrides(default_pos_error_arcsec=0.2),
    )
)
# Adds 'log_lr' (natural log of the likelihood ratio) and 'reliability' (R, in [0, 1]);
# matches="best" keeps the highest-reliability counterpart per primary row.
```

`lr_primary_magnitude_column="g_mag"` (a column of the first catalogue) replaces the
magnitude term with the colour secondary − primary.

With three or more catalogues, `match_method="likelihood-ratio"` is one $N$-way
association (torchsky `associate_many`), not a chain of pairwise matches. Each
primary row's hypotheses combine one counterpart or none per catalogue, with a
magnitude term per secondary (`lr_magnitude_column`, or
`lr_magnitude_column_<n>` for catalogue `n`). Every catalogue needs positional
errors or an explicit `default_pos_error_arcsec`. Only `keep_rows="matched"`
and `"all-from-1"` are accepted, and `post_match_filter`,
`extra_distance_columns`, `prior_columns`, `diagnostics`, `columns_<n>` and
probabilistic scoring are rejected.

```python
result = cm.crossmatch_multi(
    ["gaia.parquet", "allwise.parquet", "twomass.parquet"],
    radius_arcsec=5.0,
    match_method="likelihood-ratio",
    lr_magnitude_column_2="W1mag",
    lr_magnitude_column_3="Jmag",
    lr_primary_magnitude_column="phot_g_mean_mag",  # W1 - G and J - G
    # every catalogue needs positional errors
    ra_err_column_1="ra_error",
    dec_err_column_1="dec_error",
    pos_err_units_1="mas",
    default_pos_error_arcsec_2=0.3,
    default_pos_error_arcsec_3=0.3,
)
# matches="best" (the default): one row per primary with at least one counterpart,
# its MAP hypothesis, with sep_arcsec_2, sep_arcsec_3, reliability, log_lr, p_any
# and nway_best; absent members are null. keep_rows="all-from-1" also keeps
# primaries without a counterpart; matches="all" keeps every hypothesis.
```

On the CLI, `--lr-magnitude-column` names the magnitude column of every
secondary, and `--lr-magnitude-column-N` that of catalogue `N` (e.g.
`--lr-magnitude-column-2 W1mag --lr-magnitude-column-3 Jmag`).

`nway_match` (CLI `--nway`) runs the same association as its own output: one
row per counterpart hypothesis with `p_match`, `log_lr`, `p_any` and
`nway_best` (`matches="all"` by default; `matches="best"` keeps each primary's
MAP hypothesis), one colour term secondary − primary per `prior_columns` entry
(CLI `--prior-columns`), and each catalogue's completeness fitted by EM unless
`lr_counterpart_fraction` (CLI `--lr-counterpart-fraction`) fixes it. Every
hypothesis is enumerated, at about 1 kB each; in a field too crowded for the
computer's memory the command stops at once and names the most crowded source.
Other match options are an error. See
[algorithms §6C](algorithms.md#c-simultaneous-n-way-association-nway_match-match_methodlikelihood-ratio-with-n-ge-3).

### G. Machine-learning classifiers (`match_method="ml"`, `match_method="xgb"`)

`ml` uses a scikit-learn random forest and `xgb` XGBoost; both need the `ml`
extra and `ml_color_columns`. Without a saved model, the classifier is trained
on the fly with nearest-neighbour pseudo-labels and every pair is scored
out-of-fold, by a model that did not see its label. The score is the
nearest-neighbour choice corrected by the `ml_color_columns` photometry; it
ranks candidates and is not a calibrated match probability. With fewer than 10
primaries with candidates there is nothing to train on, which is an error.
Features and training:
[algorithms §7](algorithms.md#7-machine-learning-matchers-match_methodml-match_methodxgb).

```python
spec = MatchSpec(
    radius_arcsec=2.0,
    match_method="xgb",
    ml_color_columns=["g", "r", "i"],
    xgb_model_path="trained_crossmatch_model.joblib",
)
result = cm.crossmatch_request(
    MatchRequest(cat1="survey_a.parquet", cat2="survey_b.parquet", spec=spec)
)
# Adds 'xgb_score' in [0, 1] ('ml_score' for match_method="ml")
```

`ml_model_path` / `xgb_model_path` (CLI `--ml-model-path`, `--xgb-model-path`):
if the file exists, the model is loaded and applied without retraining; it
must be an xmatcher model for the same matcher and features, or the match
fails. Otherwise a model trained on all pairs is written there atomically.
Model files are pickles, so load only files you trust.

### H. AUF-inspired empirical scores (`match_method="auf"`, `match_method="macauff"`)

`auf` estimates, per separation bin, the fraction of candidates that are
counterparts: the observed candidate count minus the background expected from
the secondary's density around the primaries, fitted non-increasing with
separation. `macauff` adds a magnitude-difference log likelihood ratio per
`macauff_magnitude_columns` column. They are inspired by, not reproductions of,
Wilson & Naylor's AUF and macauff. Details:
[algorithms §11](algorithms.md#11-empirical-separation-model-match_methodauf-match_methodmacauff).

```python
spec = MatchSpec(
    radius_arcsec=2.0,
    match_method="macauff",
    macauff_magnitude_columns=["g_mag", "r_mag"],
)
result = cm.crossmatch_request(
    MatchRequest(cat1="ground_based.parquet", cat2="space_telescope.parquet", spec=spec)
)
# Adds 'macauff_prob' in [0, 1] ('auf_prob' for match_method="auf")
```

### I. Bayesian pairwise qualification

Set `probabilistic=True` (CLI `--probabilistic`) for a positional-only
`p_match`, or set nonempty `prior_columns` (CLI `--prior-columns`) to add a
magnitude-difference likelihood ratio per column. Both inputs must provide
declared positional errors or explicit per-side error floors; every prior
column must be present in both catalogues and have the same physical meaning:

```python
spec = MatchSpec(radius_arcsec=1.5, prior_columns=["g_mag"])
request = MatchRequest(
    cat1="survey_a.parquet",
    cat2="survey_b.parquet",
    probabilistic=True,
    spec=spec,
    side1=SideOverrides(ra_err_column="ra_err", dec_err_column="dec_err", pos_err_units="arcsec"),
    side2=SideOverrides(ra_err_column="ra_err", dec_err_column="dec_err", pos_err_units="arcsec"),
)
scored = cm.crossmatch_request(request)
```

The score uses equal prior odds and an assumed uniform background inside the
search disc; it is not calibrated to population prevalence or local sky density.
See [Bayesian score assumptions](algorithms.md#6-probabilistic--bayesian-matchers).

### J. Post-filters and feature-weighted ranking

`post_match_filter` (CLI `--post-match-filter`) is a Polars SQL `WHERE` clause
evaluated on the matched pairs after selection; second-catalogue columns that
collide with the first carry the `_2` suffix. A `matches="best"` match rejected
by the filter is not replaced by the next candidate. With three or more
catalogues it filters the finished rows, so it needs `keep_rows="matched"`: for
another join, filter the result.

`extra_distance_columns` (CLI `--extra-distance-columns 'g:0.5,bp_rp:0.3'`) maps
columns to nonnegative weights. The columns are z-scored over both catalogues
and appended to the unit-sphere embedding; among candidates inside
`radius_arcsec`, the nearest in that combined space is chosen.

```python
spec = MatchSpec(
    radius_arcsec=2.0,
    extra_distance_columns={"g": 0.5, "bp_rp": 0.3},
    post_match_filter="abs(g - g_2) < 0.5",
)
```

### K. How likely is a chance match? (`diagnostics`)

`diagnostics=True` (CLI `--diagnostics`) adds four columns to each pair:
`n_within` (the candidates of its primary), `second_sep_arcsec` (the separation
of the nearest other candidate), `shared_right_count` (the primaries that admit
the same counterpart) and `chance_match_prob` (the probability that an unrelated
source lies this close, from the density around the primary).

```python
pairs = cm.crossmatch("survey_a.parquet", "survey_b.parquet", radius_arcsec=1.0, diagnostics=True)
clean = pairs.filter(
    (pl.col("n_within") == 1)
    & (pl.col("shared_right_count") == 1)
    & (pl.col("chance_match_prob") < 0.01)
)
```

`xmatcher qa-match pairs.parquet --radius-arcsec 1` summarises them for a
result file. They are for in-memory matches of two catalogues
([algorithms §4](algorithms.md#4-score-columns)).

---

## 5. Relational joins & multi-catalogue chains

### Join modes

| `keep_rows` (`--keep-rows`) | Rows of the result |
|---|---|
| `matched` | Only matched pairs (default). |
| `all-from-1` | Every row from catalogue 1, with counterpart fields where available. |
| `all-from-2` | Every row from catalogue 2, with counterpart fields where available. |
| `all-sources` | Matched rows and unmatched sources from both catalogues. |
| `unmatched-1` | Rows from catalogue 1 without a retained match. |
| `unmatched-2` | Rows from catalogue 2 without a retained match. |

```python
# Anti-join: new detections with no Gaia counterpart within 2″
transients = cm.crossmatch(
    "new_detections.parquet",
    "gaia",
    radius_arcsec=2.0,
    keep_rows="unmatched-1",
)
```

### Relational ID join (`id_join=True`)

A relational join on identifier columns (e.g. `source_id`, `objid`), with no
positional matching (CLI `--id-join --id-column-1 COL --id-column-2 COL`):

```python
result = cm.crossmatch(
    "photometry.parquet",
    "redshifts.csv",
    id_join=True,
    id_column_1="target_id",
    id_column_2="target_id",
)
```

This also works with local or mirrored HATS inputs. For a sequential ID join,
give each input its own key using `id_column_1`, `id_column_2`, `id_column_3`,
and so on. Each step joins on catalogue 1's key.

### Sequential multi-catalogue chains (`crossmatch_multi`)

`crossmatch_multi` matches catalogue 1 with 2, then the result with 3, and so
on, with one `MatchSpec` for every step. The first catalogue's coordinates are
the positional reference throughout, and colliding column names get `_2`, `_3`,
… suffixes. With the default inner join, a row survives only if it matches in
every catalogue. Remote catalogues are downloaded around the first catalogue's
sources, or over the cone when one is given. (`match_method="likelihood-ratio"`
with three or more catalogues is the N-way association of
[§4 F](#f-likelihood-ratio-counterpart-identification-match_methodlikelihood-ratio)
instead.)

```python
# Gaia × AllWISE × 2MASS × Pan-STARRS, inner joins
multi_match = cm.crossmatch_multi(
    ["gaia_dr3.parquet", "allwise.parquet", "twomass.parquet", "panstarrs.parquet"],
    radius_arcsec=1.5,
    keep_rows="matched",
)
```

Use `matches="mutual"` (or `"unique"`) when a chain bridges two catalogues
through a third. With the default `matches="best"`, each step lets several rows
share one counterpart: when a survey splits a star into two objects, the
bridged row gets both. Bridging 2MASS and Euclid through Gaia, where Euclid
splits about 5% of the stars, `best` at both steps left about 11% of the
2MASS rows with two Euclid objects; `mutual` matched all 24,147 rows of two
test fields correctly, including every star faster than 100 mas/yr.

### Union catalogues (`union_match`, `--union`)

`union_match` (CLI `--union`) runs the same chain with full outer joins at
every step, so every source of every catalogue appears in the output. A
`_src_cats` column records which catalogues contributed to each row
(`"1+2"`, `"1+2+3"`, `"3"`). `sep_arcsec_2`, `sep_arcsec_3`, … hold the
separation of each catalogue's member (a union of two has one, `sep_arcsec`).
This runs in memory; for full-sky unions use
[`ray-union`](#distributed-full-sky-union-ray-union). For three or more
inputs, sequential epoch alignment supports plain sky matching with measured
motion. Use Ray union for uncertainty-aware matching at a common epoch.
With two or more local HATS inputs, the default is the sequential path.

```bash
xmatcher match survey1.parquet survey2.csv survey3.fits --union -o master.hats
```

A row found only in a later catalogue has a null first-catalogue `ra`/`dec`.
A `.hats` output therefore gains `_union_ra` and `_union_dec`, the position of
the first catalogue present in each row (as `ray-union` writes), and is
partitioned on them. Parquet, CSV and FITS outputs keep the columns as
matched.

---

## 6. Choosing an execution path

Engine selection changes where candidate queries run; it does not by itself make
all inputs or outputs out-of-core.

### In-memory engines

`engine="auto"` (the default) is `fast`, torchsky's exact declination-zone
index, which supports every matcher. It never selects STILTS, so a request
gives the same result on every machine. The other in-memory engines
(`torchsky`, `astropy`, and `stilts` as an explicit reference engine) and their
limits are listed in the [engine table](api.md#execution-engines). All engines
produce the same schema and, for `matches="best"`, the same tie rule.

### Pairwise spill matching on one machine

For large local CSV or Parquet pairs, `--memory-budget-bytes` enables a
partitioned spill path when the projected input size (file size scaled by the
fraction of columns the match needs) exceeds the budget:

```bash
xmatcher match large_a.parquet large_b.parquet \
  --memory-budget-bytes 1073741824 --scratch-dir /scratch/xmatcher \
  --match-method angular-separation --keep-rows all-sources -o matches.parquet
```

The spill path supports:

- `angular-separation` and `scaled-positional-errors` (from error columns or
  the astrometric covariance), including `target_epoch` and the missing-motion
  prior (`pm_prior`);
- inner (`matched`) and full-outer (`all-sources`) joins, and two-catalogue
  `--union` output;
- local CSV/Parquet inputs and a `.csv`, `.parquet` or `.hats` output file
  (required). A `.hats` output is the Parquet result
  converted by the streaming HATS writer of `xmatcher convert`, with batches
  sized from the budget and at most `hats_split_rows` rows per partition;
  outer-join rows found only in catalogue 2 are placed by its position
  (`_union_ra`/`_union_dec`).

It rejects ID joins, `error-ellipse` and the scoring matchers, `matches="unique"`
and `"mutual"`, N-way matching, post-filters, Bayesian priors and
probabilistic scoring, extra-distance columns, per-pair epochs and
diagnostics (an `OptionError`). Convert FITS inputs to Parquet first
(`xmatcher convert`). Up to a quarter of the budget holds the rows of each
catalogue in memory at once, and the rest their pairs, counted before they are
built, so batches shrink in crowded fields only. The budget does not cover all
Python, Polars or OS memory, and scratch disk space is required. A budget
with HATS or remote inputs, or with three or more catalogues, is an
`OptionError`.
`--partition-order` (`auto`, or 0–12) sets the sky-zone partitioning. The
progress line names the zone being matched (`zone 12/40`).

Before any zone is matched, the spill estimates its candidate pairs: each
zone's rows are counted on a grid twice the search radius on a side (coarser
only where the counts would not fit the budget), so a dense field shows as
many pairs. Candidates that would not fit the free disk of the scratch or
output directory are an error. Candidates beyond the budget, which ordering
them into the output may hold in memory, are a warning: narrow the radius or
match with `matches="best"`. The
estimate is in `CrossMatch.last_spill_stats` (`estimated_candidate_rows`,
`estimated_candidate_bytes`).

With `--scratch-dir`, the work lives in `xmatcher-spill-<key>` there, where
the key names the inputs (path, size, modification time) and every match
setting. The partitioned inputs and each matched zone are checkpointed, so
rerunning an interrupted command resumes it; the directory is removed once
the output is written. A changed input or option starts afresh, leaving
the old directory to delete by hand. Without `--scratch-dir` the work goes to
a temporary directory and an interrupted match starts over.

### Ray pairwise matching

All Ray engines join a cluster the same way: the one `RAY_ADDRESS` names, else
a private local cluster. See [Running on a Ray cluster](ray-cluster.md) for the
address, the token, worker software, preflight checks and task pacing.

`engine="ray"` groups both inputs by HEALPix pixel (order 5) and runs one Ray
task per pixel group; a pixel with more than 200,000 left rows is split into
several tasks. The driver reads both inputs into frames and
assembles the final candidate result, so coordinator memory still grows with
the input and output. Use it when parallel candidate search is useful and the
coordinator can hold those data; it does not turn a flat-file match into an
out-of-core operation.

```python
from xmatcher import CrossMatch, MatchRequest, MatchSpec

request = MatchRequest(
    cat1="survey_a.parquet",
    cat2="survey_b.parquet",
    engine="ray",
    spec=MatchSpec(radius_arcsec=2.0, match_method="angular-separation", matches="all"),
)
matches = CrossMatch().crossmatch_request(request)
```

### HATS-native matching

When the left input is a HATS tree, the native HATS matcher runs one task per
left partition (serially, or as Ray tasks with `engine="ray"`). A task reads
its partition and the right rows that can match it: the right HATS partitions,
at any order, or the shards of a local right catalogue, that a cap around the
partition covers. The cap's radius is `radius_arcsec`, which also bounds every
`scaled-positional-errors` and `error-ellipse` pair, plus, with `target_epoch`,
the largest move of the partition's rows and of any right row: one streaming
pass over each HATS tree measures these motion halos (and reports rows that
cannot move, once); a local right catalogue is moved first and sharded by its
moved positions. Each task moves its rows to the target epoch and matches them
as the in-memory engines do, so the result has the global match's rows. Left
rows without a counterpart follow the pairs of their partition.

Every join type and `matches` mode runs as partition tasks: `unique` and
`mutual` reduce the pairs of every partition on the driver, and the outer
joins add the right rows that no task matched. Mixed partition orders are
supported. Requests that need whole-catalogue statistics (the scoring
matchers, priors, probabilistic scoring, extra-distance columns,
diagnostics) or per-pair epochs, a non-HATS left input and RING-ordered
trees run one global match of the materialised catalogues instead, which
needs O(N) memory; the reason is logged. For a non-HATS left input only the
right partitions in its reach are read, unless the join keeps unmatched right
rows. The driver also holds the result,
and a local right catalogue, in memory: HATS partitioning bounds the
matching work per task, not the whole run.

### Distributed full-sky union (`ray-union`)

`engine="ray-union"` mirrors its inputs to HATS and writes a full-sky
full-outer union to a HATS directory. It supports `angular-separation`,
`scaled-positional-errors`, and `error-ellipse`; it rejects region-limited
requests and unsupported filters, ID joins, scoring options, and extra columns.
Compressed interval planning handles mixed HATS orders and RING ordering.
`radius_arcsec` bounds every pair, whatever the positional errors.
With `target_epoch`, planning reads each moving partition's propagation columns
(as Ray tasks) to bound its largest move, which widens only that partition's
reach. Rows that cannot move follow the alignment rules of
[algorithms §5A](algorithms.md#a-epoch-propagation-target_epoch): they keep
their position with a warning (an error with `require_motion`, and for
`scaled-positional-errors` unless `pm_prior` is set). A row left non-finite by
propagation stops the run. Valid zero-row HATS inputs retain their advertised
schema. The first nonempty input supplies output tiling without changing
catalogue order or column suffixes; when every input is empty, the output is
still a readable zero-row HATS catalogue.

The output uses a coherent NESTED partition tree. Input columns keep their
catalogue values, and `_union_ra` / `_union_dec` hold the position each row was
matched at: that of its member in the lowest-numbered catalogue, moved to
`target_epoch` when one is given. They are never null and are the output tree's
declared spatial columns. `hats_coordinate_epoch` is their epoch: the target
epoch, or the catalogues' own when they all share one.
The output's order-29 index is computed from those routing coordinates. Any
input index is kept under a catalogue suffix.
The tree has the tiles of the first catalogue (the first with any rows). Rows
outside them fill the largest cells that hold at most a million rows each.
`_src_cats` records the contributing catalogues. `sep_arcsec_2`,
`sep_arcsec_3`, ... hold the separation of each later catalogue's member from
the position the row was matched at, null where the catalogue has none in the
row or holds that position itself; a union of two catalogues has one column,
`sep_arcsec`.

The rows are those of an in-memory `union_match(..., matches="all")`. A source is
one row, at its position in the first catalogue that holds it, with its
counterpart in each later catalogue; a catalogue's columns are null only when
it has no counterpart there. Where a catalogue has several sources within the
radius, the source has one row for each of them (for each combination, with
several such catalogues). The in-memory union keeps the best counterpart by
default (`matches="best"`), which `ray-union` does not offer: leave match
selection unset or use `--matches all`. If `--max-combinations-per-source`
would leave an eligible detection out of every row, the run fails and reports
the cap and the catalogue. Below that, a source with more combinations than the
cap keeps its closest ones, and the log says how many sources were capped.

```bash
xmatcher sync gaia_hats allwise_hats twomass_hats
xmatcher match gaia_hats allwise_hats twomass_hats \
  --union --engine ray-union \
  -o ./master_union.hats
```

Tasks are sized from each partition's Parquet footer row count and the column
types (on local and `vos:` roots); an unreadable footer is an error naming the
file. A partition too large for `--task-rows`/`--chunk-memory-gib` stops
planning: re-tile that input with `xmatcher convert --hats-split-rows`.

Inputs and the cluster are checked before anything is mirrored and before the
output directory is made. A column the match reads and a catalogue lacks is an
error naming the catalogue, the option and the columns it has. The columns of a
remote catalogue are checked once it is mirrored.

Tuning options: `--task-rows` (target rows per Ray chunk, default 2,000,000),
`--max-combinations-per-source` (counterpart combinations per source, default
10,000), `--chunk-memory-gib` (largest estimated task memory, from the column
types, default 8.0), `--retries` (driver-level reruns after a failure; finished
chunks are skipped), and `--no-sync` (require existing mirrors instead of
syncing). Each task reserves its estimate plus a 2 GiB worker baseline as Ray
`memory`, times `--task-memory-scale` (default 1.0; `0` reserves nothing). When
no running worker can hold the largest reservation, a run on this machine stops
before any task starts; on a remote cluster it logs a warning and goes on.
`resume.state` records per-task wall time and peak memory (`task_stats`) and a
final summary (`qa`: rows by `_src_cats`, matched rows, and how many sources
have several rows, `ambiguous_centre_rows`).

Ray workers write files, so a `vos:` output is built in the shared cache
(`.vos-staging`) and copied to VOSpace when it is complete. A failed run leaves
its finished chunks there, and the same command continues from them.

Resume state records the matching options and input partitions. A rerun with
the same fingerprint reuses completed chunks, including empty ones. Use a
different output directory to keep the previous result when inputs or matching
options change.

### Gaia-anchored master (`ray-anchor`)

`engine="ray-anchor"` keeps one row per source in the first catalogue (the
anchor) and attaches the best counterpart from every later catalogue. Use it
when Gaia is the master list and no Gaia source may be dropped. The output is
a HATS tree with the anchor's selected columns preserved, its position at
`--target-epoch` in `ra_epoch` and `dec_epoch` when one is given, and, for each
survey,
`<survey>_sep_arcsec`, `<survey>_sep_second`, `<survey>_n_within`,
`<survey>_crowded`, `<survey>_pm_warn`, and `<survey>_quality`.
`--anchor-id-name` renames the anchor's ID column (default `source_id`).

```bash
xmatcher match gaia_hats sdss_hats ps1_hats catwise_hats \
  --engine ray-anchor -r 1.5 --target-epoch 2016.0 \
  -o gaia_master.hats
```

Only `match_method="angular-separation"` and `matches="best"` are supported.
The engine rejects options it would otherwise ignore (ID joins, filters,
probabilistic scoring, regions, extra-distance columns). Use `ray-union` for
`scaled-positional-errors` or `error-ellipse`, or when secondary-only sources
must survive.

Narrow wide inputs first with `xmatcher project-hats <source> <out> --columns
…`; it writes a new HATS tree with the same partition layout and only the
requested columns, streaming an HTTPS tree without a full mirror. See
[ray-anchor.md](ray-anchor.md) for the full schema, epoch/PM policy,
projection workflow, and local-product aliases. To flatten the
resulting tree for other tools, see
[Converting and flattening catalogues](#converting-and-flattening-catalogues).

---

## 7. Friends-of-Friends output policy

`fof_match` (CLI `--fof`) searches cross-catalogue edges across all input
catalogue pairs (`matches="all"`; any other `matches` is an `OptionError`), then
forms connected components. An A–B and B–C chain
therefore places all three detections in one component even if A and C are
farther apart than the link radius. Output is primary-anchored: only
components containing a source from the first catalogue are emitted, and
secondary-only components are omitted. Isolated first-catalogue rows are
retained.

Each output row has a `bundle_id`, `n_cats` (the number of contributing
catalogues) and `_src_cats` (e.g. `"1+2+3"`), and carries the columns of the
first first-catalogue row in its bundle, unchanged. Columns from the other
catalogues are aggregated over the bundle's members from that catalogue:

- float columns: mean, ignoring NaN;
- the catalogue's RA/Dec pair: unit-vector mean, so bundles across RA=0/360
  and near the poles stay where they are; a single member keeps its values;
- every other column (integer IDs such as a Gaia `source_id`, strings,
  booleans): the first member's value, with its original dtype.

A column name that collides with one already in the output gets a `_<k>`
suffix (`k` is the catalogue's 1-based position), repeated until unique.
Inspect the source membership (`_src_cats`) before interpreting an aggregate
as one measurement.

---

## 8. Configuration health and shell completion

Run `xmatcher doctor` after editing `~/.config/xmatcher/xmatcher.yaml`: it
compares the active configuration with the bundled baseline and reports drift
(a renamed column, a moved table, a changed alias). `xmatcher completion
{bash,zsh,fish}` emits a shell completion script that includes the configured
catalogue names. Options, exit codes and installation paths are in the
[CLI reference](cli.md#xmatcher-doctor).

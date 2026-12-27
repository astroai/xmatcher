# Configuration file

`xmatcher.yaml` names catalogues, says where they are and which of their columns
hold what. xmatcher ships one with every catalogue that `xmatcher list` shows.
Write your own to add a catalogue, or to change a bundled one.

## Where it is read from

Three files are merged, each over the one before:

1. the bundled `xmatcher.yaml`;
2. `~/.config/xmatcher/xmatcher.yaml`, yours, which `xmatcher adopt` writes to;
3. `./xmatcher.yaml`, in the working directory.

A file needs only what it adds or changes. Mappings are merged key by key; any
other value, lists included, replaces the one before. With `--config FILE`
(`CrossMatch(config_file=...)`), that file is read alone, so it must have its own
`archives` and `catalogues`.

A setting that this page does not list, or a value of the wrong kind, is an error
that names the file; the settings of `archives` alone are not checked. `null` unsets a
bundled setting (`pm_ra_column: null`), and a block with nothing in it changes nothing.
`xmatcher doctor` shows how the merged configuration differs from the bundled one.

## An example

```yaml
catalogues:
  my_survey:
    description: "My survey, first release"
    archive: noao_datalab
    service_id: tap_service
    access_identifier: "my_schema.sources"
    ra_column: ra
    dec_column: dec
    id_column: source_id
    default_columns: [source_id, ra, dec, gmag]
    epoch: 2019.5
    ra_err_column: ra_err
    dec_err_column: dec_err
    pos_err_units: mas

catalogue_aliases:
  mine: my_survey
```

```bash
xmatcher describe mine
xmatcher match targets.fits mine -r 1 -o matched.parquet
```

`xmatcher adopt` drafts such an entry from a TAP table or a HATS tree.

## Top-level blocks

| Block | What it holds |
|---|---|
| `archives` | The services that entries name. Required. |
| `catalogues` | One entry for each catalogue, under its name. Required. |
| `catalogue_aliases` | Other names: `alias: catalogue`. An alias may name another alias. Case does not matter. See [Catalogue naming](naming.md). |
| `cache` | Where mirrored catalogues are kept. |
| `stilts_config` | How to run STILTS. |

## `catalogues`: where the data is

| Setting | What it is |
|---|---|
| `archive` | The archive, a key of `archives`. Required. |
| `service_id` | The service of that archive: `tap_service`, `hats_service`, or `xmatch_service` for the CDS X-Match service. Required. |
| `access_identifier` | The table (`"I/355/gaiadr3"`, `gaiadr3.gaia_source`), or the URL or path of a HATS tree. A path may use `~` and environment variables. Required. |
| `table_name` | The table as its archive writes it. A match given this name uses the entry. |
| `default_columns` | The columns a match reads and keeps when it is not told which. |
| `local_paths` | Read-only copies of a HATS tree on this machine, tried before the remote one. See [Community trees](usage.md#community-trees-used-in-place). |
| `hats_nrows`, `obs_collection` | The row count and collection name a HATS copy must declare to be used. |
| `fallback` | Copies with the same columns, tried in order when a sync cannot reach the first: catalogue names, or URLs of HATS trees. |
| `also_at` | Where other archives have the same release. Named in the error when this archive cannot be reached; never read. |
| `sync` | `rate_limit_rps`: requests per second to this catalogue's host during `xmatcher sync`, instead of `cache.rate_limit_rps`. |
| `description`, `release`, `estimated_size` | Shown by `xmatcher list` and `xmatcher describe`. |

## `catalogues`: what the columns are

These are also the options that `SideOverrides` and the `--KEY-N` flags set for one
match; see [Per-catalogue settings](usage.md#per-catalogue-column-and-error-settings).

| Setting | What it is |
|---|---|
| `ra_column`, `dec_column` | The position, in degrees. Required. |
| `id_column` | The source identifier. |
| `frame` | The frame of the positions. Default `icrs`. Nothing is converted: catalogues in different frames do not match, and moving positions to another date needs `icrs`. |
| `epoch` | The date of the positions, as a Julian year (`2016.0`). |
| `epoch_column`, `epoch_unit` | A column with the date of each row, and what it holds: `jyear` (default), `jd` or `mjd`. |
| `observer` | `earth` when positions are as seen from the Earth on their date, so that they carry the annual parallax. Default `barycentric`. |
| `pm_ra_column`, `pm_dec_column` | Proper motion in mas/yr; the first includes the cos(dec) factor. |
| `parallax_column`, `radial_velocity_column` | Parallax in mas, radial velocity in km/s. |
| `ra_err_column`, `dec_err_column` | One-sigma errors of the position. |
| `corr_column` | The correlation of the two errors. |
| `pos_err_units` | The unit of the errors: `arcsec` (default), `mas`, `arcmin` or `deg`. |
| `default_pos_error_arcsec` | The error, in arcseconds, of a row without a usable one, and of every row when there are no error columns. It is also the least error of a position moved with its full covariance. |
| `astrometric_covariance_columns` | The columns of the errors and correlations of the full astrometric solution, all of them. The bundled `gaia_esa` entry shows them. |
| `release_namespace`, `release_metadata`, `photometry`, `property_evidence` | What a published release needs. See [Source and measurement releases](observations.md). |

## `archives`

Each archive has a `description` and one mapping for each of its services, under the
name that entries give as `service_id`.

| Setting | What it is |
|---|---|
| `access_method` | `tap`, `hats` or `cds_xmatch`. |
| `access_url` | The address of a TAP service. |

User names and passwords do not belong here: they come from
[environment variables](usage.md#archive-credentials).

## `cache`

| Setting | What it is |
|---|---|
| `root` | The folder of mirrored catalogues. `--cache-root` and `XMATCHER_CACHE_ROOT` come first; the default is `~/.cache/xmatcher`. |
| `replica_roots` | Folders with further copies, which `xmatcher sync` also writes to. |
| `community_roots` | Shared folders to read in place and never write to. `XMATCHER_COMMUNITY_ROOTS` comes first. |
| `rate_limit_rps` | Requests per second to one host while mirroring. Default 1; 0 for no limit. |
| `min_free_gib` | The free space, in GiB, that a run must leave. `--min-free-gib` and `XMATCHER_MIN_FREE_GIB` come first; the default is 10. |

## `stilts_config`

Used with `engine="stilts"` only.

| Setting | What it is |
|---|---|
| `stilts_cmd_base` | The command, such as `java -jar /opt/stilts.jar`. By default, `stilts` on the `PATH`, the jar that `STILTS_JAR` names, or the `stilts` inside TOPCAT on a Mac. |
| `java_opts` | Options for Java, such as `-Xmx4G`. |
| `tmpdir` | An existing folder for the intermediate files. By default, the system's. |

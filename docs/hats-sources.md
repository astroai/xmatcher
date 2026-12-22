# HATS catalogue sources

HATS is a storage format, not a registry: a HATS catalogue is named by the URL
of its tree. Two discovery routes are available, and `xmatcher` supports both.

## Resolving a registry name

The IVOA registry publishes HATS services with a `short_name`. `xmatcher`
resolves those names, so the URL does not have to be pasted:

```bash
xmatcher list --hats                  # registered catalogues and their URLs
xmatcher sync hats:two_mass           # mirror the tree into the cache
```

Resolution rules:

- Case-insensitive exact `short_name` (or exact resource title) wins.
- A unique prefix is accepted (`hats:des_dr2`); an ambiguous one lists the
  candidates instead of guessing. Registry short names hold 16 characters:
  when different catalogues share one, the lookup lists their titles and URLs
  and takes the title (`hats:"Some Survey DR2"`) or a URL.
- The registry snapshot is cached under
  `<cache>/registry/hats_registry.json` for seven days and is reused when the
  registry is unreachable, so a name that resolved once keeps working offline.
- HTTP(S), VOSpace (`vos:`), `s3://` and `hf://datasets/…` registrations
  resolve; S3 and Hugging Face access is described under
  [S3-hosted sources](#s3-hosted-sources) and
  [Hugging Face-hosted sources](#hugging-face-hosted-sources).
- Anything else registered as an access URL is rejected with the URL named
  rather than substituted with a different copy.

`hats:<name>` produces the same `CatalogueSource` as `hats:<url>`; the resolved
URL is logged, and the mirror cache directory is named after the tree.

## Resolving a URL

`hats:<url>` accepts either a single HATS tree or a *collection root*, over
HTTPS, VOSpace, S3 or Hugging Face:

- A tree is used as given (it has `properties` / `hats.properties`).
- A collection root (LSDB publishes one per catalogue, e.g.
  `…/hats/gaia_dr3/`) resolves to the tree its `collection.properties` names
  in `hats_primary_table_url`, on every transport (HTTPS, S3, Hugging Face).
  `…/hats/gaia_dr3/` therefore resolves to `…/hats/gaia_dr3/gaia`. A primary
  given as an absolute URL or one that leaves the collection (`..`, `//`) is
  refused rather than followed.
- Without `collection.properties`, a collection is descended to its single
  primary tree, skipping the auxiliary trees beside it: HEALPix margin caches
  (`*_5arcs`, `*_10arcs`, `*_margin_10arcsec`) and id indexes
  (`*_source_id_index`, `*_index_object_id`). A collection holding several
  real catalogues is not guessed: pass one tree URL.
- Time-versioned collections (TNS, VSX) declare their newest dated tree as the
  primary, so the collection root follows it. The resolved tree is logged.
- A downloaded collection on local disk (an LSDB or Hugging Face download,
  with `collection.properties` beside the tree and its margin caches) resolves
  the same way, so `xmatcher match ./gaia_dr3 targets.parquet` uses
  `./gaia_dr3/gaia`.
- A local tree is read whole or not at all: when files of a partition that
  its index lists (`partition_info.parquet` or `.csv`, else
  `dataset/_metadata`) are missing, the command stops and names them.
  `xmatcher qa-hats` lists up to 20. Partitions are files or directories
  named `Npix=N` plus the `hats_npix_suffix` of its properties; hidden files
  (macOS `._*`) are ignored.
- A local tree given as a path takes `hats_col_ra`/`hats_col_dec` and its
  coordinate epoch (`hats_coordinate_epoch`, or `hats_epoch`) from
  `hats.properties` unless they are given. A dated tree without motion
  columns matched at another `target_epoch` keeps its positions with a
  warning; a declared epoch that is not a Julian year (`B1950`) is an error
  until `epoch_<n>` is given.

## Verified sources

All URLs below were resolved through the registry and read successfully on
2026-10-22 (HTTPS trees, anonymous S3 buckets, and public Hugging Face
datasets). Row counts are the catalogues' own `hats_nrows`; they change with
each upstream rebuild.

| Registry name | Catalogue | Resolved tree | Rows | Size |
|---|---|---|---:|---:|
| `gaia_dr3` | Gaia DR3 `gaia_source` | `https://data.lsdb.io/hats/gaia_dr3/gaia` | 1,812,731,847 | ~712 GiB |
| `two_mass` | 2MASS PSC | `https://data.lsdb.io/hats/two_mass/two_mass` | 470,992,970 | ~41 GiB |
| `allwise` | AllWISE | `https://data.lsdb.io/hats/wise/allwise/allwise` | 747,634,026 | ~246 GiB |
| `des_dr2` | DES DR2 | `https://data.lsdb.io/hats/des/des_dr2/des_dr2` | 662,428,385 | ~636 GiB |
| `des_y6_gold` | DES Y6 Gold | `https://data.lsdb.io/hats/des/des_y6_gold/des_y6_gold` | 691,483,608 | ~1.2 TiB |
| `desi_dr1_z_catal` | DESI DR1 redshift catalogue | `https://data.lsdb.io/hats/desi/desi_dr1_zcat/desi_dr1_zcat` | 28,425,963 | ~12 GiB |
| `euclid_q1` | Euclid Q1 merged objects | `https://data.lsdb.io/hats/euclid_q1/euclid_q1_merFinalCatalog` | 29,767,806 | ~22 GiB |
| `ztf_dr14_objects` | ZTF DR14 objects | `https://data.lsdb.io/hats/ztf_dr14/ztf_object` | — | — |
| `skymapper_dr4` | SkyMapper DR4 flat master (LIneA) | `https://linea.data.lsdb.io/hats/skymapper/catalog/sky_mapper_dr4` | 724,329,344 | ~96 GiB |
| `tic_v8_2` | TESS Input Catalogue v8.2 | `https://data.lsdb.io/hats/tess/tic/tic` | 1,727,981,580 | ~397 GiB |
| `vsx` | AAVSO VSX (dated collection) | `https://data.lsdb.io/hats/vsx/2026-10` | 10,304,730 | ~535 MiB |
| `tns` | Transient Name Server (dated collection) | `https://data.lsdb.io/hats/tns/<date>` | 210,788 | ~34 MiB |

The last two are refreshed on a rolling basis (TNS daily, VSX monthly), and
the publisher deletes superseded dated trees, so an old dated URL stops
resolving. Their collection roots always resolve to the newest tree. For a
reproducible run, keep the local mirror that `sync` wrote: its manifest
records the exact tree it came from.

`xmatcher list --hats` prints the live list. It currently holds 90 entries,
most of them small survey or model catalogues hosted on LSDB, plus the
Pan-STARRS and ZTF copies at MAST/IRSA and the 41 Multimodal Universe model
catalogues on Hugging Face (see below). Every registered entry is readable
here.

### CDS pinned HATS products

CDS also serves HATS on the fly. These products are not in the IVOA HATS
registry, so `xmatcher` pins the tree URL in `xmatcher.yaml`; use the aliases
or pass `hats:<url>` directly.

| Alias | Tree | Rows | Notes |
|---|---|---:|---|
| `gaia_hats` | `https://vizcat.cds.unistra.fr/hats/gaia_dr3/main` | 1,811,709,771 | Gaia DR3 core; no XP coefficients |
| `sdss_hats` | `https://vizcat.cds.unistra.fr/hats/sdss_dr16/main` | 1,231,051,050 | Static SDSS imaging photometry; DR20 adds no imaging |
| `catwise_hats` | `https://vizcat.cds.unistra.fr/hats/catwise2020/main` | 1,890,715,640 | CatWISE2020, including proper motions |
| `vhs_hats` | `https://vizcat.cds.unistra.fr/hats/vhs_dr5/main` | 1,374,207,485 | VHS DR5, per-band MJD |
| `ps1_hats` | `https://vizcat.cds.unistra.fr/hats/ps1_dr2/main` | 1,868,236,315 | PS1 DR2, 67 columns |
| `galex_hats` | `https://vizcat.cds.unistra.fr/hats/galex_gr67/main` | 82,992,086 | GALEX GR6/7 |
| `splus_hats` | `https://vizcat.cds.unistra.fr/hats/splus_dr4/main` | 27,235,968 | S-PLUS DR4 public HATS. The configured `splus_dr5_hats` (alias `splus5_hats`) is a local-tree placeholder only; DR5 is not public |

The anchor also has an LSDB-pinned catalogue entry, `gaia_lsdb_hats`
(aliases `gaia_lsdb`, `gaia_dr3_lsdb`;
`https://data.lsdb.io/hats/gaia_dr3/gaia`, 1,812,731,847 rows, 153 columns,
~712 GiB). It is the same tree as the registry's `gaia_dr3`, pinned so a run
cannot silently follow a registry change, and it is the preferred anchor for
[`ray-anchor`](ray-anchor.md) because the narrow schema needs less storage.

Local products, such as trees staged on shared storage, are addressed by catalogue
entries whose roots come from the environment:

| Name | Variable |
|---|---|
| `uhs_hats` | `XMATCHER_UHS_DR3_HATS` |
| `splus5_hats` | `XMATCHER_SPLUS_DR5_HATS` |
| `xp_hats` | `XMATCHER_GAIA_XP_HATS` |
| `dp2` | `XMATCHER_DP2_HATS` |
| `pristine_hats` | `XMATCHER_PRISTINE_DR2_HATS` |
| `hsc_hats` | `XMATCHER_HSC_PDR3_HATS` |
| `gaia_gspc_hats` | `XMATCHER_GAIA_GSPC_HATS` |

An unset variable fails resolution with an error naming the variable, instead
of falling back to another sky.

The CDS service supports row limits (`:n=`) and asks that large catalogues are
not bulk-harvested. The mirror's rate limit and incremental manifest apply.
`sdss_hats` is the photometry source for the Gaia-anchored workflow: SDSS
DR20 explicitly states that it contains no new or updated imaging data, and
the DR16 HATS carries the static `ugriz` PSF/model magnitudes and per-band
MJD epochs. See [ray-anchor.md](ray-anchor.md).

### S3-hosted sources

The STScI, IRSA and MAST cloud copies are registered as `s3://` prefixes. They
are public and answer anonymous `ListObjectsV2`/`GET` over plain HTTPS (no
credentials, no `boto3`), so a `sync` of the registry name mirrors them
exactly like an HTTPS tree. A bucket that requires signed or requester-pays
access is reported as denied rather than read as an empty catalogue.
`XMATCHER_S3_ENDPOINT` points the reader at an S3-compatible service
(path-style URLs). Each is a *collection*
root: the `collection.properties` file names the primary table
(`hats_primary_table_url`), which is the tree that gets synced.

| Registry name | Registered URL | Resolved tree | Rows |
|---|---|---|---:|
| `gaia_dr3_stsci` | `s3://stpubdata/gaia/gaia_dr3/public/hats` | `…/hats/gaia` | 1,812,731,847 |
| `pan_starrs1_obje` | `s3://stpubdata/panstarrs/ps1/public/hats/otmo` | `…/otmo/otmo` | 10,560,724,292 |
| `pan_starrs1_dete` | `s3://stpubdata/panstarrs/ps1/public/hats/detection` | `…/detection/detection` | 72,338,190,483 |
| `ztf_dr23_objects` | `s3://ipac-irsa-ztf/contributed/dr23/objects/hats` | `…/hats/ztf_dr23_objects-hats` | 7,568,652,529 |
| `ztf_dr23_lightcu` | `s3://ipac-irsa-ztf/contributed/dr23/lc/hats` | `…/hats/ztf_dr23_lc-hats` | 4,973,896,193 |
| `euclid_q1_ipac` | `s3://nasa-irsa-euclid-q1/contributed/q1/merged_objects/hats` | `…/hats/euclid_q1_merged_objects-hats` | 29,953,430 |

Sizes are large: the mirror's file list for the Euclid tree is 118 files (114
pixel parts) totalling **344.6 GiB**; the bucket itself holds 123 objects
(also skymaps, line counts and checksums, which are not mirrored). Gaia DR3 is
~712 GiB. Check the free-space floor (`XMATCHER_MIN_FREE_GIB`, default 10 GiB)
before syncing one of these.

Their `partition_info.csv` carries only `Norder,Dir,Npix,count` — no `file_loc`
and no `Nfiles` — and pixels are written as `Npix=N/part0.snappy.parquet`
directories. The mirror derives the partition path from the pixel numbers and
accepts a pixel directory as a partition, so both forms resolve without a
hand-written table.

### Hugging Face-hosted sources

The Multimodal Universe catalogues (`mmu_*`) and a few community HATS trees are
registered as `hf://datasets/<owner>/<name>`. A Hub dataset is a git
repository, so the reader uses its public API: one paginated tree listing for
names and sizes, and `/resolve/<revision>/<path>` for the bytes. No token, no
`huggingface_hub` dependency and no clone of a multi-gigabyte repository; the
mirror is written locally, never back into the Hub. A private or gated dataset
is reported as denied. `XMATCHER_HF_ENDPOINT` selects a Hub-compatible
endpoint.

Each dataset is a *collection* root (`collection.properties` at the top,
`hats_primary_table_url` naming the tree), exactly like the S3 copies, so the
same descent applies.

| Registry name | Registered dataset | Resolved tree | Rows |
|---|---|---|---:|
| `mmu_gaia_gaia` | `hf://datasets/UniverseTBD/mmu_gaia_gaia` | `mmu_gaia_gaia` | 122,302,572 |
| `mmu_legacysurvey` | `hf://datasets/hugging-science/mmu_legacysurvey_dr10_south_21` | `mmu_legacysurvey_dr10_south_21` | 123,185,970 |
| `mmu_euclid_q1` | `hf://datasets/hugging-science/mmu_euclid_q1` | `euclid` | 29,953,430 |
| `mmu_desi_edr_sv3` | `hf://datasets/UniverseTBD/mmu_desi_edr_sv3` | `mmu_desi_edr_sv3` | 1,126,441 |
| `mmu_jwst_gds` | `hf://datasets/UniverseTBD/mmu_jwst_gds` | `mmu_jwst_gds` | 17,494 |
| `mmu_btsbot` | `hf://datasets/UniverseTBD/mmu_btsbot` | `mmu_btsbot` | 818,214 |
| `galaxy_descripti` | `hf://datasets/Smith42/galaxy_descriptions_hats` | `galaxy_descriptions` | 275,613 |
| `tevcat_hats` | `hf://datasets/youyouli-astro/TeVCat_HATS` | `tevcat` | 363 |
| `mmu_cfa_seccsn` | `hf://datasets/UniverseTBD/mmu_cfa_seccsn` | `mmu_cfa_seccsn` | 64 |

On 2026-10-22 all 41 `hf://`-registered catalogues resolved live (name →
collection → tree → `properties`), and `hats:mmu_cfa_seccsn` was mirrored end
to end: 66 files, 362 KB, 64 rows read back. Sizes vary enormously —
`mmu_jwst_gds` alone is ~10 GiB — so check the free-space floor before syncing
a large model catalogue.

## Access and attribution

- LSDB's `data.lsdb.io` copies are public HTTP; no credentials.
- IRSA/STScI/MAST cloud data are public, without egress charges or
  credentials; `xmatcher` sends unsigned S3 requests only, and the mirror is
  written locally (never back into the bucket).
- Hugging Face datasets are read anonymously over HTTPS; `xmatcher` sends no
  token and writes its mirror to the local cache, not to the Hub.
- CDS also serves HATS on the fly at `https://vizcat.cds.unistra.fr/hats/`
  (experimental; supports `:n=` row limits, and asks that large catalogues are
  not bulk-harvested).
- No HATS catalogue carries a separate format licence: follow the source
  survey's citation, acknowledgement and data-use terms.

## Using a source

```bash
# Mirror a tree into the cache (incremental; safe to re-run).
xmatcher sync hats:https://data.lsdb.io/hats/tns

# Local match: once synced, the same identifier reads the local mirror.
# An interrupted or failed sync is refused rather than matched against.
xmatcher match targets.parquet hats:https://data.lsdb.io/hats/tns -r 1.0 -o out.parquet

# Distributed N-way union: remote HATS inputs are mirrored on demand.
xmatcher match hats:gaia_dr3 hats:two_mass --engine ray-union -r 2.0 -o union.hats
```

`match` with the in-memory engines needs a mirrored tree under the default
cache root, because a remote HATS catalogue cannot be zoned locally without
downloading it; the error names the `xmatcher sync` command to run and
`--engine ray-union`.
`ray-union` and `ray-anchor` mirror remote inputs themselves into
`--cache-root`, and with `--no-sync` they refuse to start without an existing
copy.

A live check of the whole path — registry lookup, collection descent, HTTP
walk, mirror — mirrors the small TNS tree and matches a synthetic source
against it.

To flatten a local tree into one table for STILTS or notebooks, use
[`export-hats`](cli.md#xmatcher-export-hats). It also accepts a configured
name or `hats:` identifier once `sync` has mirrored it under the default
cache root; it does not download.

```bash
xmatcher export-hats ./tns.hats tns.parquet
xmatcher export-hats ./tns.hats tns.fits --columns RA,DEC,Name
```

Parquet scans Npix partitions lazily and FITS streams in bounded memory.
Prefer keeping HATS for survey-scale catalogues.

## Community HATS trees

Community roots hold HATS trees laid out as `<survey>/<product>`. Trees
under configured `community_roots` are used in place and never synced,
replicated or written (see [the user guide](usage.md#community-trees-used-in-place)).
Enable shared-root lookup with `XMATCHER_COMMUNITY_ROOTS` or
`cache.community_roots`. The following bundled entries describe known
products; set `local_paths` or mount a community root to read them in place,
otherwise their `access_identifier` (HTTPS or `vos:`) is mirrored.

| Entry | Relative tree | Rows | Notes |
|---|---|---:|---|
| `twomass_psc_hats` (`twomass_hats`) | `2mass/psc` | 470,992,970 | LSDB HTTPS; sync record when present |
| `gaia_lsdb_hats` | `gaia/dr3` | 1,811,709,771 | LSDB HTTPS |
| `allwise_hats` | `allwise/catalog` | 747,634,026 | LSDB HTTPS |
| `skymapper_dr4_hats` | `skymapper/dr4` | 724,329,344 | LIneA HTTPS |
| `gaia_xp_hats` | `gaia/dr3_xp_continuous` | 219,197,643 | env / community |
| `sdss_dr16_photoprimary` | `sdss/photoprimary_dr13` | 469,050,917 | VOSpace identifier |
| `ps1_otmo` | `ps1/otmo` | 10,560,724,292 | VOSpace identifier |
| `vhs_dr7` | `vhs/dr7` | 1,496,104,720 | VOSpace identifier |
| `ls_dr11_sweep` | `legacysurvey/dr11` | 3,967,618,454 | VOSpace identifier |
| `des_y6_gold` | `des/y6_gold` | 691,483,608 | VOSpace identifier |
| `delve_dr3_gold` | `delve/dr3_gold` | 2,588,267,795 | VOSpace identifier |
| `uhs_dr3` | `uhs/dr3` | (not pinned: being rebuilt) | VOSpace identifier |
| `ukidss_dr11_las`, `ukidss_dr11_gcs` | `ukidss/dr11_las`, `ukidss/dr11_gcs` | 77,685,267; 64,835,919 | VOSpace identifier |
| `viking_dr5`, `vvvx_dr1`, `vmc_dr7` | `viking/dr5`, `vvvx/dr1`, `vmc/dr7` | 82,063,585; 886,574,093; 64,359,516 | VOSpace identifier |
| `galex_guvcat_ais` | `galex/guvcat_ais_gr67` | 82,992,062 | VOSpace identifier |
| `splus_dr4_dual` | `splus/dr4` | 80,155,547 | VOSpace identifier |
| `jplus_dr3`, `jpas_e2dr` | `jplus/dr3`, `jpas/e2dr` | 16,419,372; 4,804,561 | VOSpace; magnitudes as strings |
| `pristine_dr2` | `pristine/dr2` | 25,224,342 | VOSpace identifier |
| `catwise2020_catalog` | `catwise/2020` | 1,890,715,640 | VOSpace identifier |
| `hsc_pdr3_forced_{g,r,i,z,y}` | `hsc/pdr3/forced_*` | 731–784 M each | VOSpace identifier |
| `euclid_dr1_mer_wide` | `euclid/dr1/mer_catalogue_wide_survey/…-hats` | 888,152,165 | VOSpace identifier |
| `gaia_dr4` | `gaia/dr4` | 2,000,033,276 | LSDB HTTPS (HATS v1.0); see below |
| `gaia_dr4_all_source` | `gaia/dr4_all_source` | 2,793,009,568 | LSDB HTTPS (HATS v1.0) |
| `gaia_dr4_xp` | `gaia/dr4_xp_continuous` | 1,824,229,813 | LSDB HTTPS (HATS v1.0) |
| `gaia_dr4_rvs` | `gaia/dr4_rvs_mean_spectrum` | 250,022,127 | LSDB HTTPS (HATS v1.0) |
| `gaia_dr4_dr3_neighbourhood` | `gaia/dr4_dr3_neighbourhood` | 2,448,832,159 | LSDB HTTPS (HATS v1.0) |

These are different releases or products from the CDS aliases
(`sdss_dr16_hats`, `ps1_dr2_hats`, `vhs_dr5_hats`, ...), so they have their own
names; resolution never substitutes one for the other. The SDSS tree sits in a
`dr13` directory but its properties and build record say DR16 photoPrimary,
hence the name. Each entry pins `hats_nrows` and `obs_collection`, so a rebuilt
tree fails verification with a warning instead of matching silently. When a
configured community root is mounted and `local_paths` fail verification, the
run refuses to re-copy the same tree from VOSpace and asks for the entry to be
updated. Each entry's comments list the fields that metadata could not confirm.

### Gaia DR4

The Gaia DR4 entries read LSDB's HATS v1.0 trees (`hats.properties`). Their
positions are at J2017.5, and `gaia_dr4` (`gaia_source`, aliases `gaiadr4`,
`gaia_dr4_hats`, `gaia4_hats`, `gaia_dr4_lsdb`) also dates each row with
`ref_epoch` and declares its proper motions, parallax, radial velocity and
astrometric errors, so it moves to a `target_epoch` or matches with
`pairwise_epochs`. In `gaia_source` the sources with an acceleration solution,
and some with a two-body orbit, have no proper motion: copy it from the
non-single-star tables with
[`fill_missing_motion`](usage.md#rows-without-proper-motion) before matching
at another epoch. `gaia_dr4_all_source` is the superset with the fainter and
less reliable sources; `gaia_dr4_xp` (alias `gaia_dr4_xp_continuous`) and
`gaia_dr4_rvs` hold the mean spectra, and `gaia_dr4_dr3_neighbourhood` relates
DR4 sources to DR3.

## Metadata the mirror needs

`xmatcher` finds partitions from `dataset/partition_info.parquet` when it
exists, otherwise it walks the tree (HTTP listing, S3 object listing or Hub
tree API) and accepts `partition_info.csv`, `_common_metadata`, and the
per-pixel parquet files. Trees whose listing has no `properties` /
`hats_nrows` are rejected before any pixel is downloaded.

# Anchor-centric crossmatching (`ray-anchor`)

`engine="ray-anchor"` builds a master catalogue that is driven by one
**anchor** catalogue (such as Gaia DR3 or a primary target list). The output has
exactly one row per anchor source, including anchor sources with no counterpart.
Every auxiliary catalogue is matched independently against the anchor; auxiliary
surveys cannot create or remove an anchor row.

This is the workflow for "all measurements of every anchor source", not a
full-outer union. Use [`ray-union`](usage.md#distributed-full-sky-union-ray-union)
when the master must retain sources that are absent from the anchor as well.

## Quick start

```bash
xmatcher sync gaia_hats sdss_hats ps1_hats catwise_hats
xmatcher match gaia_hats sdss_hats ps1_hats catwise_hats \
  --engine ray-anchor \
  -r 1.5 \
  --target-epoch 2016.0 \
  -o gaia_master.hats
```

The first catalogue is the anchor. Every later catalogue is a survey. Remote
inputs (TAP tables or remote HATS trees) are mirrored into the HATS cache
(`--cache-root`) on demand; `--no-sync` requires an existing cached copy. An
output path (`-o`) is required and must be a local directory that does not
overlap any input.

For a large survey list, use a shell array (bash or zsh):

```bash
SURVEYS=(sdss_hats ps1_hats catwise_hats vhs_hats galex_hats splus_hats)
xmatcher match gaia_hats "${SURVEYS[@]}" --engine ray-anchor -r 1.5 \
  -o gaia_master.hats
```

## Output schema

The anchor's selected columns are preserved: its whole schema, or the
`default_columns` listed in its catalogue entry plus the configured position,
identifier, error and epoch/motion columns. The anchor ID column is
renamed to `source_id` by default (`--anchor-id-name` changes it). An anchor
whose schema has no column that can serve as an identifier is rejected, rather
than producing a master that cannot be keyed, and a task stops when an anchor
partition holds a null or repeated identifier. Each survey contributes:

| Column | Meaning |
|---|---|
| `<survey>_sep_arcsec` | Separation of the best counterpart, arcsec; null when unmatched |
| `<survey>_sep_second` | Separation of the second nearest counterpart inside the radius; null when fewer than two |
| `<survey>_n_within` | Number of survey sources inside the radius |
| `<survey>_crowded` | `n_within > 1` |
| `<survey>_pm_warn` | Proper-motion/epoch warning (see below) |
| `<survey>_quality` | `good`, `poor`, `ambiguous`, `pm_warn`, `ambiguous+pm_warn`, or `no_match` |

`<survey>` is the resolved catalogue name, lower-cased with every run of
non-alphanumeric characters replaced by `_` (a repeated name gets `_2`,
`_3`, ...). An alias resolves to its catalogue key first, so `sdss_hats`
produces the tag `sdss_dr16_hats` and `ps1_hats` produces `ps1_dr2_hats`.

Survey measurements keep their original names with a `_<survey>` suffix,
e.g. `objID_sdss_dr16_hats`, `upmag_sdss_dr16_hats`, `gmag_ps1_dr2_hats`.
All output names come from one namespace. The anchor ID and every
`<survey>_…` metadata column above keep their names. An anchor column, then a
survey column, that would repeat a name already taken gets an `_x` suffix:
an anchor column `a_sep_arcsec` becomes `a_sep_arcsec_x`, and the `ra` column
of survey `a` becomes `ra_a_x` when the anchor already has `ra_a`.
Only the columns listed in the catalogue's `default_columns` are carried by
default, plus the configured position, identifier, error and epoch/motion
columns; a HATS input passed without a configured projection carries its
full schema.

`quality` is policy, not a calibrated probability:

- `good`: exactly one candidate, best separation at most 80% of the radius,
  no PM warning.
- `poor`: exactly one candidate but the best separation is beyond 80% of the
  radius.
- `ambiguous`: more than one candidate inside the radius.
- `pm_warn`: the anchor's proper motion (or a long epoch baseline with no
  usable motion) is large enough to move it by more than half the radius.
- `ambiguous+pm_warn`: both conditions.
- `no_match`: no survey source inside the radius.

Labels are applied in that order: a crowded match with a PM warning is
`ambiguous+pm_warn`, and a single `poor` match that also has a PM warning is
reported as `pm_warn`. Use the individual boolean/count columns when a
consumer needs the conditions separately.

## Candidate search

For each anchor partition, the plan selects the survey partitions whose own
cells overlap a cone around the anchor cell's centre. The cone radius is that
anchor cell's centre-to-boundary radius plus the match radius plus a motion
halo (0 without `target_epoch`; see [below](#epochs-and-proper-motion)). The
cone depends only on the anchor partition, so a survey with order-0 partitions
no longer widens every task to the whole sky: at order 2 the cone is about 10°
plus the radius.

Survey rows with a non-finite coordinate or `|dec| > 90` are dropped before
matching instead of aborting the task; the count per survey is written to the
output `properties` as `xmatcher_invalid_survey_rows` (and per partition to
`resume.state`). Invalid anchor rows still abort, because every anchor row
must appear in the master.

Within those rows, the search uses
torchsky's exact zone index (`torchsky.catalogs.SkyIndex`): one query returns
the two nearest survey sources and the count inside the radius, under a single
inclusive rule (separation ≤ radius), with ties going to the lowest survey
row. `sep_arcsec`, `sep_second` and `n_within` therefore agree with each
other. Torchsky (`>=0.7.0`) is a core dependency of `xmatcher`.

## Epochs and proper motion

`--target-epoch` matches the anchor, and any survey row that has epoch and
proper-motion metadata, at the position its proper motion gives at that epoch.
Every input column keeps its catalogue value, so the master stays partitioned
and indexed on the anchor's published positions, and `hats_coordinate_epoch` in
`hats.properties` is the anchor's own epoch (left out when none is known). The
anchor's position at the target epoch is added as `ra_epoch` and `dec_epoch`
(with an `_x` suffix when the anchor already has such a column), and
`xmatcher_target_epoch` records the epoch. An anchor without motion metadata
gets no extra columns. Surveys without motion metadata stay
at their published coordinates; `pm_warn` still flags the anchor's motion over
the anchor-survey epoch baseline. A catalogue with proper motions but no epoch
cannot be moved either: a warning names it. For a
reproducible run, set `--target-epoch` to the anchor epoch (2016.0 for Gaia
DR3) and use `--require-motion`, which makes that warning an error, and stops the
run when an anchor away from the target epoch has no proper motions or when a
row of a moved catalogue has none.

Each anchor cone reads survey candidates out to the cell radius plus the match
radius plus, with `--target-epoch`, a motion halo. The halo lets the anchor and
a survey source each move by 300 arcsec, or by 12 arcsec (more than any known
star) for each year between the target epoch and the catalogue's, if that is
larger. If propagation moves a source further, the run stops with an error that
names the catalogue, rather than missing pairs the partition plan never read.
Coordinates are checked again after propagation: an anchor row left non-finite
stops the run, and a survey row is dropped and counted with the survey's other
invalid rows. This usually indicates wrong proper-motion columns or units.

`pm_warn` compares the epochs the positions are actually at: the target epoch
for a catalogue that was propagated, else its configured epoch (for the anchor,
the anchor epoch). It is false when either is unknown or they are equal, so an
anchor row propagated to `--target-epoch` alongside the survey raises no flag. A
row with a usable anchor proper motion is flagged when its drift over the
baseline exceeds half the radius. A row without usable motion (a null proper
motion, or an anchor with no proper-motion columns) stays at its published
position when the others are propagated: it is flagged when the years between
the anchor's own epoch and the survey's exceed five, rather than being treated
as stationary.

## Gaia XP sidecar

XP coefficients are deliberately **not** merged into the master row. They are
large arrays, and Gaia DR4 will provide XP for all sources; keeping XP in a
versioned sidecar avoids rewriting the master when the XP release changes.
Keep the sidecar keyed by Gaia `source_id`:

```bash
xmatcher project-hats xp_hats gaia_xp_dr3.hats \
  --columns source_id,bp_coefficients,bp_coefficient_errors,rp_coefficients,rp_coefficient_errors
```

If the XP product is stored as Parquet rather than HATS, point
`XMATCHER_GAIA_XP_HATS` at the HATS root produced by the conversion, then use
`xp_hats` as the sidecar name. Join the sidecar to the master on `source_id`
with `xmatcher match ... --id-join` or with Polars/Arrow. The CDS Gaia HATS
does **not** carry XP coefficients; only the ESA table or a staged local copy
does.

## HATS projection

Wide HATS trees (Gaia DR3 has 225 columns) can be narrowed before a run:

```bash
xmatcher project-hats gaia_hats gaia_core.hats \
  --columns Source,RA_ICRS,DE_ICRS,Plx,e_Plx,pmRA,e_pmRA,pmDE,e_pmDE,RUWE,Gmag,BPmag,RPmag,BP-RP

xmatcher project-hats sdss_hats sdss_phot.hats \
  --columns objID,RA_ICRS,DE_ICRS,upmag,gpmag,rpmag,ipmag,zpmag,uMJD,gMJD,rMJD,iMJD,zMJD
```

`project-hats` preserves the partition layout and row counts — including
zero-row partitions — writes a valid HATS `hats.properties`/`partition_info`, and
refuses output that overlaps its input or already contains a tree, unless
`--resume` is given. Resume requires the `project.state` fingerprint written
by the interrupted run (same source and columns), skips partitions that are
already on disk, and completes the metadata; a mismatched or missing state is
an error rather than a silently mixed tree. An HTTPS HATS tree is streamed
partition by partition without mirroring the wide tree first (CDS accepts up
to eight column names per `?columns=` request); other remote sources are
mirrored unless `--no-sync` is given, in which case a cached copy must already
exist. A multi-TB projection can be resumed with `--resume`;
the `project.state` fingerprint binds the source, columns, and layout, and
completed partitions are skipped. Coordinate keys (`hats_col_ra`/`hats_col_dec`)
are dropped from the output `properties` when the projection does not carry
those columns.

## Resume and scheduling

Each anchor partition is one output partition under
`<out>/dataset/Norder=…/Dir=…/Npix=…parquet`. A completed partition is skipped
on a rerun. The fingerprint in `<out>/resume.state` covers the inputs (roots,
partitions and input files), selected and output columns, radius, target and
anchor epochs, the epoch and proper-motion metadata, `--require-motion`, and
the anchor ID name; changing any of them into the same output directory wipes
the old dataset first. An output directory that already holds a dataset but no
valid `resume.state` is refused.

`--anchor-partitions ORDER/PIX[,ORDER/PIX…]` runs only those anchor partitions,
for example a pilot on one coarse and one fine Gaia partition
(`--anchor-partitions 2/69,6/42837`). The subset is part of the fingerprint
(a later full run into the same directory starts over) and the output
`properties` name it as `xmatcher_anchor_partitions`. An unknown partition is
an error. Row estimates (one Parquet footer per partition) are read only for
the partitions a plan selects, concurrently (2 × `--read-threads`).

Each task reports its wall time, peak resident memory and, per survey, the
candidate partitions, rows read, invalid rows dropped, matched anchor rows and
read/match seconds. The driver logs one line per task (`-v`) and keeps the
records under `task_stats` in `resume.state`, keyed by output partition. Under
Ray each task runs in a fresh worker process (`max_calls=1`), so the peak is
per task; on the serial path it is the running maximum of the process.

Each task also reserves Ray `memory` equal to its estimated peak times
`--task-memory-scale` (default 1.0; `0` schedules by CPU only), so the few
partitions with a large candidate survey are not packed onto one node. A
reservation is never lowered to fit a node: when no worker of the cluster can
hold the largest one, the run stops before it submits a task (see
[Running on a Ray cluster](ray-cluster.md#pacing)). The estimate is a 2 GiB
worker baseline, the output frame (anchor rows × the full output width) and the
largest single survey (its projected rows counted twice, since the per-file
frames and their concatenation can coexist, plus its sky index, and propagation
arrays when it moves); surveys are read and matched one at a time. Widths come
from the column types (strings count 16 bytes). On the Gaia-master pilots it
was ~1.1× the measured peak of the largest task (59.5 GiB: 289M Euclid DR1
candidate rows) and ~1.4× that of a many-survey HSC partition (19.6 GiB), so
reservations are conservative; `memory_estimate_gib` sits next to
`peak_rss_gib` in `task_stats`. Within a task, `--read-threads` (default 8)
partition files are read concurrently and concatenated in partition order. A
survey without proper-motion metadata is not propagated (it cannot move), so
`--target-epoch` costs nothing for it.

Before it plans, the driver joins the cluster named by `RAY_ADDRESS`, or else
the active CANFAR cluster, and otherwise starts a private local cluster; a
cluster it cannot join stops the run. It reuses a Ray session already initialised in
the same process. If Ray is not installed (it is in the `ray` and `hats-ray`
extras), the same partition loop runs serially. The cache and output must be
visible to every worker, and a preflight checks that, and the workers'
software, before the first task. [Running on a Ray cluster](ray-cluster.md)
covers discovery, the token, worker software and task pacing.

## Local HATS products

When `XMATCHER_COMMUNITY_ROOTS` (or `cache.community_roots`) points at a
shared HATS tree layout, verified trees are read in place (see
[HATS sources](hats-sources.md#community-hats-trees)); other remote inputs are
mirrored into the writable cache root. For example, in

```bash
xmatcher match gaia_lsdb_hats twomass_hats vhs_dr7 ps1_otmo \
  --engine ray-anchor -r 1.5 -o msa_master.hats
```

community copies are used when present and verified; otherwise each survey is
mirrored from its `access_identifier`. The entries' `default_columns` keep the
master narrow. The log names the copy used for each input.

The bundled configuration also exposes local HATS aliases via environment
variables (the full list is in
[HATS sources](hats-sources.md#cds-pinned-hats-products)). Point the variables
at HATS roots before resolving the alias:

```bash
export XMATCHER_UHS_DR3_HATS=/data/<group>/uhs_dr3/hats
export XMATCHER_SPLUS_DR5_HATS=/data/<group>/splus_dr5/hats
export XMATCHER_GAIA_XP_HATS=/data/<group>/gaia_xp/hats
export XMATCHER_DP2_HATS=/data/<group>/dp2/hats
```

Use `uhs_hats`, `splus5_hats`, `xp_hats`, and `dp2` as catalogue names.

## Published pinned HATS sources

The survey aliases used above (`gaia_hats`, `sdss_hats`, `ps1_hats`,
`catwise_hats`, `vhs_hats`, `galex_hats`, `splus_hats`) are pinned CDS HATS
trees that are not in the IVOA registry; their URLs, row counts and notes,
including why SDSS DR16 is the photometry source, are in
[HATS sources](hats-sources.md#cds-pinned-hats-products).

## Limits

- The anchor must have a usable identifier column (`id_column` in the catalogue
  entry, `--id-column-1`, or a recognised name such as `source_id`/`Source` in
  its HATS schema).
- The current engine supports `match_method="angular-separation"` and keeps the
  best counterpart per survey. Use `ray-union` for
  `scaled-positional-errors`/`error-ellipse`.
- The output always keeps every row from the first catalogue: leave
  `--keep-rows` unset or give `all-from-1`; any other value is an error.
- The engine rejects (exit 2) any `--match-method` but
  `angular-separation`, `--matches` other than `best`, `--keep-rows` other
  than `all-from-1`, `--id-join`, `--probabilistic`, `--prior-columns`,
  `--post-match-filter`, `--extra-distance-columns`, `--diagnostics`,
  `--pairwise-epochs`, `--columns-1`/`--columns-2`, `--memory-budget-bytes`,
  `--pm-prior`, and a region (`--cone-ra-deg`/`--cone-dec-deg`/`--cone-radius-deg`).
- The output is a local HATS directory; a `vos:` output is refused (copy
  the directory to VOSpace afterwards, e.g. with `vcp`).
- Planning stops with an actionable error when one anchor partition would
  hold more than `--task-rows` rows at once (its anchor rows plus the largest
  survey's candidates, since surveys are matched one at a time) or when its
  memory estimate without the worker baseline exceeds `--chunk-memory-gib`;
  raise the limits, or re-tile the input with smaller partitions
  (`xmatcher convert --hats-split-rows`). Row counts come from the Parquet
  footers, on local and `vos:` roots alike; a footer that cannot be read is
  an error.

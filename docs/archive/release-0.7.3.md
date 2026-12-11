# xmatcher 0.7.3

This release adds one-to-one match selection and matching at each
observation's own date, with the annual parallax of nearby stars. It also adds
tools that check and repair HATS trees and puts Gaia DR4 in the registry. The
Ray engines now run on the CANFAR Ray cluster.

## Matching

- `find="unique"` (CLI `--matches unique`) keeps each source of either
  catalogue in at most one pair: pairs are taken best first, and a source
  whose best counterpart is taken gets its best free one. `find="mutual"`
  keeps only the pairs that are the best of both their sources, as STILTS
  `find=best` and TOPCAT's symmetric best match do. To chain matches through
  a third catalogue, use `mutual`.
- `pairwise_epochs=True` (CLI `--pairwise-epochs`) compares the catalogue
  with proper motions with each row of the other at that row's own date,
  instead of moving both to one `target_epoch`. When the other catalogue was
  observed from the Earth (`observer="earth"`), the moving star's annual
  parallax on that date is included.
  - In two Gaia DR4 × 2MASS fields at 1″, it finds all 34,159 and 24,696
    reference pairs. Matching at the nominal 2MASS epoch, 2000.0, gets 19 and
    8 of them wrong or misses them.
  - With the parallax, Proxima Centauri lies 0.04″ from its 2MASS position
    instead of 0.72″.
- `epoch_unit` (`jyear`, `jd` or `mjd`) says what an epoch column holds. The
  registry's LSDB 2MASS entry (`twomass_psc_hats`) dates each row by its
  Julian Date (`jdate`) and is observed from the Earth.
- Rows of a catalogue with proper-motion columns that have no motion (Gaia
  DR4's acceleration solutions, for example) are counted and logged instead
  of silently staying where the catalogue put them.
  - `pm_prior` gives them the drift uncertainty, so target-epoch `skyerr` no
    longer rejects the whole catalogue.
  - `fill_missing_motion()` copies their motion from a companion table, such
    as DR4's non-single-star solutions.

## HATS

- `xmatcher qa-hats` checks a local HATS catalogue in bounded memory, in six
  layers from structure to photometry and access permissions. It writes a
  JSON and a Markdown report.
- `xmatcher.repair_hats` repairs trees by staging and verifying them: it
  rebuilds string-typed photometry as numbers, removes duplicate identifiers,
  adds HATS v1.0 metadata and public permissions, and rewrites only the
  partitions that need it.
- The registry has Gaia DR4 from LSDB (`gaia_dr4`, `gaia_dr4_all_source`,
  `gaia_dr4_xp`, `gaia_dr4_rvs`, `gaia_dr4_dr3_neighbourhood`).
  `xmatcher sync --output-dir` mirrors one HATS catalogue into a directory
  you choose.

## Ray

- The Ray engines join the CANFAR Ray cluster when `RAY_ADDRESS` is unset,
  ship the driver's `xmatcher` to the workers, and check each worker's
  Python, xmatcher and libraries before the first task.
- Ray union and anchor outputs are written durably and locked while a run
  writes them. A run refuses to publish when an output is missing rows.

## Upgrading

- The `ray`, `hats-ray` and `all` extras pin `ray[default]==2.61.0`, the
  version of the CANFAR cluster images.
- A Ray cluster named by `RAY_ADDRESS` that cannot be joined is an error for
  every Ray engine.
- Epochs outside 1000–3000 as Julian years are an error. They come from a
  Julian Date or MJD column without `epoch_unit`, or from placeholders such
  as `0` or `-999` for unknown epochs, which should be null.
- `ray-anchor` outputs started by an earlier version are recomputed, because
  the resume fingerprint now includes the motion halo.

See the [changelog](https://github.com/astroai/xmatcher/blob/v0.7.3/CHANGELOG.md)
for details.

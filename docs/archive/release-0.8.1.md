# xmatcher 0.8.1

This release fixes bugs, several of which gave wrong results without an error.
Upgrade from 0.8.0, and see whether you have [results to compute
again](#results-to-compute-again).

One change can stop a setup that worked: an unknown or misspelt setting in
`xmatcher.yaml` is now an error. See [Configuration files](#configuration-files).

## Results to compute again

- **Probabilities of remote matches to scattered targets.** Only the match radius
  around each target was downloaded, so the sky around it looked empty and chance
  pairs scored as counterparts. This concerns `chance_match_prob`, `auf_prob`,
  `macauff_prob`, `ml_score`, `xgb_score`, `reliability`, `p_match` with
  `prior_columns`, and the scores of `nway_match`.
- **HATS trees whose columns declare units.** The units were ignored: positional
  errors in mas were read as arcsec, and proper motions in arcsec/yr as mas/yr. Trees
  made with `convert` are good. What 0.8.0 wrote with `project-hats` or `export-hats`
  has lost its units: write it again. For positional errors, naming the
  `pos_err_units` in the match is enough.
  Check the `pos_err_units` of entries that `adopt` wrote: it did not see the declared unit.
- **HATS trees whose partitions have different columns.** Where a partition of
  catalogue 1 lacked a column, such as `mag`, its rows got the values of
  catalogue 2.
- **`ray-union` with rounded positions.** Where a pair lay exactly at the radius, as
  many do between positions rounded to 0.1 arcsec, sources were lost or listed twice.
- **`epoch_candidates` on a RING-ordered tree.** Most candidates were lost.
- **Two remote catalogues over a cone** (`cone_radius_deg`). Sources at the edge of
  the cone could lose their counterpart, and counted as unmatched.
- **`scaled-positional-errors` without errors.** Between two sources whose errors are
  0, a counterpart at the same position was ranked last, not first.
- **`macauff` on sparse fields.** Where no unrelated source lay near any primary, the
  magnitudes were ignored.
- **`fof_match` with integer coordinates.** The mean position of a group was cut to
  whole degrees.
- **A misspelt setting in `xmatcher.yaml`.** It was ignored: a match with a wrong
  `ra_err_column` ran without those errors. 0.8.1 names the setting.

The [changelog](https://github.com/astroai/xmatcher/blob/v0.8.1/CHANGELOG.md) describes
each of these, and the other fixes.

## Configuration files

- An unknown setting in `xmatcher.yaml` is an error that names the file and the
  closest known setting. So is a value of the wrong kind, and an unknown unit.
- The [configuration guide](https://github.com/astroai/xmatcher/blob/v0.8.1/docs/configuration.md)
  describes every setting.
- Settings that nothing read are gone from the bundled file. Delete
  `default_floor_error_arcsec`, `ukidss_id_column` and `gaia_id_column` from your own
  file if it has them: they are errors now.

## Files

- FITS strings that are not ASCII (`Sérsic`), and FITS tables with an astropy
  `SkyCoord` or `Time` column, can be read.
- CSV columns with plus signs on whole numbers or with `Inf` are read as numbers. A
  stray quotation mark is reported with its line number.
- The Ray engines and `project-hats` read trees with hidden files, listed partitions
  without rows, and partitions whose columns differ.
- `qa-hats` finds the placeholders 99.9 and 999.9 in single-precision columns, and no
  longer fails good trees over text columns such as VizieR's `l_Vmag`.

## Installation

- `torchfits` 1.4.1 or later is required.

## Known limits

- The CDS in Strasbourg has been partly offline since November 2026. Live queries to
  it were not tested for this release. `gaia_esa` and `gaia_noirlab` are the other
  archives for `gaia`.
- The columns of a match do not carry the units their inputs declare.

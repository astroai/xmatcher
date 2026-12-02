# xmatcher 0.7.2

This patch release fixes matching, output, and resume behavior in the existing
engines, lowers the required Python to 3.12 and supports Python 3.14.

## Python

- xmatcher installs on Python 3.12 or later (was 3.13), the floor of its
  torchsky dependency. CI runs the release gate on Python 3.12, 3.13 and 3.14.
- The HATS extras require hats below 0.12: hats 0.12 reads only
  `hats.properties` and cannot open catalogues written with `properties`.

## Matching

- ID joins use the declared identifier for each input, including HATS
  catalogues. HATS sky matches honor the supplied astrometric error columns
  and units, and empty matches retain their output schema.
- Local HATS unions run sequentially by default. `--union` requires
  full-outer row selection. A sequential positional join propagates each
  source's proper motion once.
- Pairwise matching and the spill engine preserve right-side columns whose
  names collide after suffixing.

## HATS output and resume

- A repeated write to a plain local HATS output replaces the whole partition
  tree. Distributed unions validate their source trees and route output using
  the joined coordinates.
- Ray union stops when the combination cap would drop an eligible source.
  Use a new output directory to retain results from a previous plan.
- Ray resume checks each local input Parquet file, including files inside
  grouped pixel directories. Local projections record the same freshness
  information. Start a fresh local projection if its resume state predates
  the per-file fingerprint.
- Native HATS tasks reuse input metadata and the shared right-hand payload.
  Ray union streams chunks during assembly and checkpoints zero-row tasks.

See the [changelog](https://github.com/astroai/xmatcher/blob/v0.7.2/CHANGELOG.md)
for details.

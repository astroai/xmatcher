# Publishing releases (advanced)

Matching catalogues needs nothing on this page. The `xmatcher.releases`
modules are for pipelines that publish their inputs, candidate pairs and
associations as checked, citable directories.

Each release is a directory with a `manifest.json`, checksummed data files and
a `release_id` derived from its content. A writer builds it in a temporary
directory beside the target, renames it into place once complete, and never
replaces an existing release. The names below are not exported from `xmatcher`
itself: import them from their module.

| Module | Publishes | Guide |
|---|---|---|
| `xmatcher.releases.observations` | The sources, photometry and property evidence of each input catalogue | [Source and measurement releases](observations.md) |
| `xmatcher.releases.candidates` | Every candidate pair between those catalogues, and every source without one | [Catalogue-to-model pipeline](catalogue-pipeline.md) |
| `xmatcher.releases.association` | Evaluated pairs, their connected components, and member identities across releases | [Association contract v1](association-v1.md) |

A typical pipeline writes one observation release, one candidate release that
names it in its `provenance`, and one association release of the scored pairs.

## Release identity

`release_id` is the schema name plus the SHA-256 of the manifest's canonical
JSON (sorted keys, no spaces, ASCII escapes), leaving out what does not
describe the content:

- `release_id` itself;
- the `sha256` of each Parquet file, which checks the bytes on disk but changes
  with the Parquet writer's version;
- in a candidate release, the `execution` statistics and the `sep_arcsec`
  column, whose last bits depend on the platform's trigonometry.

Each table is identified by a content digest instead, so the same inputs and
parameters give the same `release_id` with every Polars version. Verification
checks both. Without a `target_epoch` it also recomputes every separation of a
candidate release from the source positions, to within 1 µas; with one, the
catalogues' motions are not in the release, and separations are checked only
against the file checksum and the radius. Fluxes converted from magnitudes are
part of the content: another platform's `pow` may change their last bit.

### Content digest `xmatch.table.v1`

`xmatch.table.v1:<hex>` is one SHA-256 over these bytes:

1. The canonical JSON of `["xmatch.table.v1", rows, [[name, type], ...]]`, with
   the columns in file order. A type is `bool`, `int8` to `int64`, `uint8` to
   `uint64`, `float16`, `float32`, `float64`, `string`, `binary`, `date`,
   `null`, `["datetime", unit, zone or null]`, `["time", unit]`,
   `["duration", unit]`, `["decimal", precision, scale]`, `["list", type]` or
   `["struct", [[name, type], ...]]`. Categorical and enum columns are
   `string`; fixed-size lists are lists.
2. The rows in blocks of 65,536 (the last one shorter), whatever the file's row
   groups. Each block holds its columns in order, each as:
   - one byte per value: 1, or 0 for null;
   - the values, little-endian, with 0 in place of a null:
     - booleans as one byte; numbers, dates, times and durations as stored
       (dates as int32 days, times and durations as integers of their unit);
       decimals as 128-bit integers; -0.0 as 0.0, and every NaN as the quiet
       NaN with a zero payload and sign;
     - strings and binary as an int64 byte length per value, then all their
       bytes (UTF-8) in order;
     - lists as an int64 length per value, then their items, encoded by the same
       rules as one column;
     - structs as each field in turn, encoded by the same rules; the fields of a
       null struct are null.

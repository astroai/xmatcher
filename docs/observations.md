# Source and measurement releases

Part of [Publishing releases](releases.md).

`xmatcher.releases.observations` builds lazy, source-preserving measurement
tables. It records supplied conventions and upstream evidence; it does not
choose physical counterparts, adopt conflicting properties, or infer limits
from missing data.

Resolve inputs with `CatalogueResolver.resolve_source` (the registry and local
overrides). Each input needs an explicit `release_namespace` identifying its
upstream release and product, and a unique string/integer `id_column`. The
source identity is `source_id = "xmatch.source.v1:"` followed by the hex
SHA-256 of the canonical JSON `[release_namespace, "int" | "str", native_id]`,
so reordering or partitioning rows does not change it, and integer `17` and
string `"17"` are different native identifiers. Floats and anonymous row
numbers are not accepted as authoritative IDs.

```python
import polars as pl
from xmatcher import CatalogueResolver
from xmatcher.releases.observations import (
    normalize_photometry,
    normalize_property_evidence,
    source_inventory,
    verify_observation_release,
    write_observation_release,
)

source = CatalogueResolver().resolve_source(
    pl.DataFrame(
        {
            "id": [10, 11],
            "ra": [20.0, 21.0],
            "dec": [-5.0, -6.0],
            "g_flux": [-0.2, None],
            "g_error": [0.1, None],
            "spec_z": [0.3, None],
        }
    ),
    {
        "id_column": "id",
        "release_namespace": "my-survey:release-1:main-product",
        "release_metadata": {"citation": "Provide the actual upstream citation"},
        "photometry": [
            {
                "passband": "my-survey:g:curve-1",
                "value_column": "g_flux",
                "error_column": "g_error",
                "unit": "uJy",
                "method": "psf",
            }
        ],
        "property_evidence": [
            {
                "property": "redshift.spec",
                "value_column": "spec_z",
                "unit": "dimensionless",
                "category": "inferred_spectroscopy",
                "method": "my-spectroscopic-pipeline:v1",
            }
        ],
    },
)

inventory = source_inventory(source)  # LazyFrame
photometry = normalize_photometry(source)  # LazyFrame
evidence = normalize_property_evidence(source)  # LazyFrame
manifest = write_observation_release(
    "pilot-release",
    [source],
    provenance={
        "software_version": "record the actual version",
        "upstream_checksum": "record the actual acquired-input checksum",
    },
)
assert verify_observation_release("pilot-release") == manifest
```

The same metadata keys work in a catalogue entry of `xmatcher.yaml`; no second
registry is created. Existing catalogue entries without audited photometry
metadata continue to work for matching. They must receive explicit namespaces
and mappings before publication as observation releases. Default matching
column selections may omit these measurement fields. Use
`required_observation_columns(source)` to get the explicit acquisition
selection, including astrometry, motion/error metadata, and all mapped
measurement/evidence columns. Pass it to the acquisition backend before
publication. The helper does not change matching defaults or download data.

## Source inventory

`source_inventory(source)` returns `source_id`, `release_namespace`, string
`native_id`, `native_id_type`, `ra_deg`, `dec_deg`, `epoch_jyear`, and a
`native` struct containing every original column. All sources survive,
including sources without photometry and sources absent from other surveys.
Coordinates are read in degrees: a column that declares another unit (an astropy
table, a FITS or Parquet file) is refused, as it is in a match, and so are motion
columns in other units than a match reads. A missing or NaN coordinate is null in
`ra_deg`/`dec_deg`; an infinite one, or a declination beyond 90 degrees, stops the
release. Standard coordinate columns carry the original declared frame's
longitude and latitude; the inventory does not transform frames. The release
manifest records that frame. Consumers doing ICRS matching must transform or
reject other frames. The crossmatch orchestrator rejects unequal declared frames
before spatial matching or remote acquisition. Same-frame spherical matching is
allowed; target-epoch propagation requires ICRS. Relational ID joins do not
require a coordinate frame transform.

`epoch_jyear` comes only from declared astrometric reference-epoch metadata: the
row's own `epoch_column`, converted from its `epoch_unit`, or the catalogue's
`epoch` where the row has none. An epoch outside the Julian years 1000 to 3000,
such as an MJD without `epoch_unit="mjd"`, stops the release. An equinox such as
J2000 must not be used as an observation/reference epoch. Photometric times are
supplied separately in the measurement mapping.

`validate_source_inventory(parquet_path)` refuses null or repeated source
identities. It reads `source_id` in Arrow batches and checks up to two million
IDs in memory; a larger inventory is hash-partitioned into temporary spill
files beside the file, each checked on its own, so memory stays bounded. It
can also validate a projected candidate-input table containing `source_id`.

## Photometry mappings

Each mapping requires `passband`, `value_column`, and `unit`. Optional fields are:

| Fields | Meaning |
|---|---|
| `error_column`, `error_kind` | Native uncertainty and its representation. Supported kinds are `sigma` (default), `variance` and `inverse_variance`. |
| `method`, `calibration_id` | Upstream PSF/aperture/model convention and calibration reference |
| `passband_version`, `passband_uri` | Supplied filter-curve version and reference; no curve is downloaded |
| `zeropoint_jy` | Positive Vega zero-point flux density for this passband/convention, only with the unit `Vegamag` |
| `flux_scale_jy` | Positive Jy per native linear unit, requiring `calibration_id` |
| `status_column`, `status_values`, `status_char_index` | Explicit status mapping, with an optional zero-based index for a per-band character in the native code |
| `missing_values` | Explicit numeric missing-data sentinels, compared at the column's precision (`-99.99` is found in a Float32 column) |
| `quality_column` | Native quality code, retained without interpreting it |
| `observation_time_column` or `observation_time` | Native observation time as a number (dates are refused), requiring `time_format` and `time_scale` |
| `limit_sigma`, `limit_confidence`, `limit_convention` | Supplied limit semantics (`limit_sigma > 0`, `0 < limit_confidence < 1`); sigma and probability are never inferred from one another |

`method` is recorded as `measurement_method`, `"unknown"` when omitted. Each row's
`measurement_id` is `xmatch.photometry.v1:` plus the SHA-256 of its `source_id`
and the mapping; identical mappings in one source are rejected.

Supported flux-density units include `Jy`, `mJy`, `uJy`, `nJy` and `nanomaggy`. One
nanomaggy is represented as 3.631 microJy. `ABmag` uses the 3631 Jy zero-point
convention. `Vegamag` converts only when `zeropoint_jy` is supplied. Other native
units remain native-only unless a documented linear `flux_scale_jy` is
supplied. Integrated energy flux requires its own spectral model. The
complete raw values and dtypes remain in the source inventory.

Negative measured fluxes survive. Magnitude uncertainties produce separate
`flux_error_lower_jy` and `flux_error_upper_jy`, representing the transformed
native symmetric interval; `flux_error_jy` is null for magnitude inputs. Those
intervals are not a fitted noise distribution. Invalid native uncertainties
(`invalid_uncertainty`), unconverted units (`native_only`) and nonfinite
conversions (`conversion_nonfinite`) are flagged in `flags`, and invalid
normalized values remain null.
The ledger's `native_error` stores the standard deviation in native units.
Variance and positive inverse variance are transformed before applying the
flux conversion. An inverse variance of 0 is the usual "no measurement" (SDSS,
DESI, Legacy Surveys): the row's status is `missing`, with a null error and no
`invalid_uncertainty` flag. A negative inverse variance is invalid.
Magnitude interval endpoints are converted directly with the zero point in
logarithmic form to avoid intermediate overflow. A finite native uncertainty
whose converted bound is unrepresentable is flagged
`conversion_uncertainty_nonfinite`; nonpositive converted upper limits are
flagged `invalid_upper_limit` and retain their native value with `invalid` status.

Without a status column, a finite value means `measured`, null means `missing`,
and a nonfinite value means `invalid`. Explicit statuses are `measured`,
`upper_limit`, `missing`, `masked`, `outside_footprint`, `not_detected`,
`ambiguous`, and `invalid`. Unknown native codes become `invalid`, as does a
`measured` or `upper_limit` row whose value is null or nonfinite. Supplied
limits occupy `upper_limit_jy`, with `flux_jy` null; missing rows never become
limits. A status records upstream measurement semantics, not a calibrated
association decision.

Provider footprint, mask, sensitivity and shared-observation references can be
recorded in `release_metadata`, with their versions and citations. The ledger
does not query those maps or infer source-specific coverage from an absent
catalogue row. Image-based forced photometry requires a separate image pipeline.

## Property and type evidence

Each mapping requires `property`, `value_column`, `category`, and `method`.
Categories are `measured`, `inferred_spectroscopy`,
`inferred_photometry_astrometry`, `literature_assertion`, and `prediction`.
Prediction mappings additionally require `model_id`.

Optional fields are `error_column`, `unit`, `quality_column`, `reference_frame`,
`doppler_convention`, observation-time fields as above, `model_id`,
`input_features`, `association_id_column`, and `upstream_evidence_id_column`.
Values are retained as native strings with their dtype; nested arrays/structs
use JSON so posterior samples or distributions are not collapsed to a scalar
(NaN and infinity, which JSON lacks, become `null`; dates become ISO text).
Each row's `evidence_id` is `xmatch.property.evidence.v1:` plus the SHA-256 of
its `source_id` and the mapping; `input_features` is stored as
`input_features_json`.
The original native column remains in the source inventory.

Keep distinct property names for spectroscopic and photometric redshift,
epoch-specific and systemic radial velocity, native type, activity, morphology,
and subtype. Missing values remain unlabelled. The code neither maps native
classifications to a universal ontology nor averages conflicting evidence.
Unknown frames/conventions remain `unknown`; no redshift/velocity conversion
is performed. `input_features` documents known upstream inference inputs so a
training application can audit target leakage.

## Publication and verification

`write_observation_release` streams separate inventory, photometry and evidence
Parquet files for each namespace, which preserves heterogeneous native schemas.
Each source is read once to write its inventory: that pass hashes every source
ID and keeps it, with the mapped measurement columns, in a narrow scratch file
from which each photometry and evidence mapping is built, so a source ID is
hashed once however many mappings use it. Photometry rows are grouped by
mapping, in mapping order. The release directory holds:

```text
<release>/
  manifest.json                # schema_version "xmatch.observations.release.v2"
  source-0000/inventory.parquet
  source-0000/photometry.parquet
  source-0000/evidence.parquet
  source-0001/...              # one directory per input source, in input order
```

The manifest records the supplied provenance and, per source, the photometry
and evidence mappings as they are hashed into the record IDs (numbers as floats,
unset fields left out), `release_metadata`, frame/motion/error metadata, and each shard's
`<kind>_path`, `<kind>_count`, `<kind>_content` (its content digest) and
`<kind>_sha256` (the checksum of its bytes). Its `release_id` is derived from
all of that except the byte checksums: see
[Release identity](releases.md#release-identity). Identical inputs in the same
order with identical provenance give the same ID, whatever the input files are
called; any change to a shard's rows, a mapping or the provenance gives another.

Publication builds the release in a sibling temporary directory under an
exclusive `flock` on `.<name>.lock`, then renames it into place. Existing
releases are never overwritten, and a second local writer of the same path is
refused. Duplicate namespaces, native IDs or identical measurement mappings
fail before publication. The kernel releases the lock if a writer dies, so a
crashed writer blocks nothing; the next writer removes its temporary directory.

`verify_observation_release` checks the manifest schema version and fields;
each shard's path, checksum, exact columns, row count and content digest; and
the release ID. It then rejects a null or repeated source, measurement or
evidence ID, impossible coordinates, rows of another namespace, and photometry
or evidence that is not one row per mapping of each inventoried source. Every
failure is a `ReleaseError`. These checks establish
consistency with the local manifest; they do not authenticate the upstream
archive, validate survey calibration, or establish scientific association truth.

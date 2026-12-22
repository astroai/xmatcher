# Publishing releases (advanced)

Matching catalogues needs nothing on this page. The `xmatcher.releases`
modules are for pipelines that publish their inputs, candidate pairs and
associations as checked, citable directories.

Each release is a directory with a `manifest.json`, checksummed data files and
a `release_id` derived from its content. A writer builds it in a temporary
directory beside the target, verifies it, renames it into place, and never
replaces an existing release. The names below are not exported from `xmatcher`
itself: import them from their module.

| Module | Publishes | Guide |
|---|---|---|
| `xmatcher.releases.observations` | The sources, photometry and property evidence of each input catalogue | [Source and measurement releases](observations.md) |
| `xmatcher.releases.candidates` | Every candidate pair between those catalogues, and every source without one | [Catalogue-to-model pipeline](catalogue-pipeline.md) |
| `xmatcher.releases.association` | Evaluated pairs, their connected components, and member identities across releases | [Association contract v1](association-v1.md) |

A typical pipeline writes one observation release, one candidate release that
names it in its `provenance`, and one association release of the scored pairs.

#!/usr/bin/env python3
"""Stage-verify-swap upstream `/arc/projects/hats/` repairs for PENSUS v1.

Splits work into two conflict-free batches so live Phase 3 waves are never
interrupted:

* **Batch A** (safe to run while Phase 3 runs):
  1. ``jplus/dr3`` & ``jpas/e2dr`` — rebuild string-typed phot/morph columns
     into native numeric/list Parquet types (sentinels -> Parquet ``null``),
     run 6-layer ``xmatcher qa-hats`` on staging, and atomically swap.
  2. ``pristine/dr2`` — deterministic dedup on ``source_id`` (37,312 dups),
     verify via ``xmatcher qa-hats`` in staging, and atomically swap.
  3. Additive public ACL fixes (``chmod a+rX``) on ``clauds`` and
     ``euclid/dr1/*``.
  4. Zero-rewrite additive HATS v1.0 metadata upgrades: atomically write
     ``hats.properties`` (preserving legacy ``properties``) +
     ``hats_coordinate_epoch`` / ``hats_cols_survey_id`` on all public trees
     missing them, plus ``_common_metadata`` + ``_metadata`` on
     ``gaia/dr3_xp_continuous``.
* **Batch B** (run AFTER Euclid & SDSS Phase 3 waves finish):
  5. Surgical partition-only fixes (only rewrite the 1–5 affected parquet
     files, saving backups first): ``euclid/dr1/*`` (``_healpix_29`` bit
     recompute + ``deep_survey`` ``object_id`` dedup) and
     ``sdss/photoprimary_dr13`` (``id`` dedup).
* **Re-QA** (``--batch re-qa``):
  6. Run ``xmatcher qa-hats`` on all repaired trees plus the 11 remaining
     ``gaia/dr4_*`` tables.

Defaults to ``--dry-run`` unless ``--execute`` is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from repair_hats import (
    deduplicate_hats_tree,
    fix_acl_public,
    repair_partitions_surgical,
    repair_string_photometry_tree,
    upgrade_hats_metadata_additive,
    verify_and_swap_staged_tree,
)

from xmatcher.exceptions import CrossMatchError
from xmatcher.hats_qa import qa_hats

# Survey coordinate epochs, as in xmatcher.yaml where the registry has the survey, and native IDs.
SURVEY_METADATA_UPGRADES: dict[str, dict[str, Any]] = {
    # 10 legacy properties-only trees (write hats.properties without touching properties)
    "2mass/psc": {"epoch": 2000.0, "id_cols": ["designation"]},
    "allwise/catalog": {"epoch": 2010.5, "id_cols": ["source_id"]},
    "erosita/erass3": {"epoch": 2021.0},
    "gaia/dr3": {"epoch": 2016.0, "id_cols": ["source_id"]},
    "hsc/pdr3/forced_g": {"epoch": 2017.7, "id_cols": ["id"]},
    "hsc/pdr3/forced_r": {"epoch": 2017.7, "id_cols": ["id"]},
    "hsc/pdr3/forced_i": {"epoch": 2017.7, "id_cols": ["id"]},
    "hsc/pdr3/forced_z": {"epoch": 2017.7, "id_cols": ["id"]},
    "hsc/pdr3/forced_y": {"epoch": 2017.7, "id_cols": ["id"]},
    "skymapper/dr4": {"epoch": 2018.2, "id_cols": ["object_id"]},
    # Additional trees missing hats_coordinate_epoch and/or _common_metadata/_metadata
    "gaia/dr3_xp_continuous": {
        "epoch": 2016.0,
        "id_cols": ["source_id"],
        "generate_parquet_metadata": True,
    },
    "atlas/dr5": {"epoch": 2013.9},
    "clauds": {"epoch": 2015.9},
    "delve/dr3_gold": {"epoch": 2018.1, "id_cols": ["COADD_OBJECT_ID"]},
    "des/y6_gold": {"epoch": 2016.3, "id_cols": ["COADD_OBJECT_ID"]},
    "euclid/dr1/mer_catalogue_wide_survey/euclid_dr1_reformatted_catalogs_mer_catalogue_wide_survey-hats": {
        "epoch": 2024.8,
        "id_cols": ["object_id"],
    },
    "euclid/dr1/mer_catalogue_deep_survey/euclid_dr1_reformatted_catalogs_mer_catalogue_deep_survey-hats": {
        "epoch": 2024.8,
        "id_cols": ["object_id"],
    },
    "euclid/dr1/mer_catalogue_deep_survey_photometry/euclid_dr1_reformatted_catalogs_mer_catalogue_deep_survey_photometry-hats": {
        "epoch": 2024.8,
        "id_cols": ["object_id"],
    },
    "hsc/pdr3/forced_nb0387": {"epoch": 2017.3, "id_cols": ["id"]},
    "hsc/pdr3/forced_nb0816": {"epoch": 2017.3, "id_cols": ["id"]},
    "hsc/pdr3/forced_nb0921": {"epoch": 2017.3, "id_cols": ["id"]},
    "hsc/pdr3/forced_nb1010": {"epoch": 2017.2, "id_cols": ["id"]},
    "hubble/hsc_v4": {"epoch": 2004.4, "id_cols": ["MatchID"]},
    "kids/dr5": {"epoch": 2016.1},
    "legacysurvey/dr11": {"epoch": 2016.0, "id_cols": ["RELEASE", "BRICKID", "OBJID"]},
    "lotss/dr3": {"epoch": 2019.0, "id_cols": ["Source_Name"]},
    "sdss/photoprimary_dr13": {"epoch": 2004.5, "id_cols": ["id"]},
    "splus/dr4": {"epoch": 2019.2, "id_cols": ["id"]},
    "uhs/dr3": {"epoch": 2017.6, "id_cols": ["sourceid"]},
    "ukidss/dr11_las": {"epoch": 2009.2, "id_cols": ["sourceid"]},
    "ukidss/dr11_gcs": {"epoch": 2009.1, "id_cols": ["sourceid"]},
    "ukidss/dr11_dxs": {"epoch": 2009.8, "id_cols": ["sourceid"]},
    "ukidss/dr11_uds": {"epoch": 2010.5, "id_cols": ["sourceid"]},
    "vhs/dr7": {"epoch": 2014.6, "id_cols": ["sourceid"]},
    "video/dr6": {"epoch": 2014.0, "id_cols": ["sourceid"]},
    "viking/dr5": {"epoch": 2013.6, "id_cols": ["sourceid"]},
    "vmc/dr7": {"epoch": 2014.5, "id_cols": ["sourceid"]},
    "vvvx/dr1": {"epoch": 2017.4, "id_cols": ["sourceid"]},
}

ACL_PUBLIC_TARGETS: tuple[str, ...] = (
    "clauds",
    "euclid/dr1/mer_catalogue_wide_survey/euclid_dr1_reformatted_catalogs_mer_catalogue_wide_survey-hats",
    "euclid/dr1/mer_catalogue_deep_survey/euclid_dr1_reformatted_catalogs_mer_catalogue_deep_survey-hats",
    "euclid/dr1/mer_catalogue_deep_survey_photometry/euclid_dr1_reformatted_catalogs_mer_catalogue_deep_survey_photometry-hats",
)

STRING_REBUILD_TARGETS: dict[str, dict[str, Any]] = {
    "jplus/dr3": {
        "epoch": 2019.4,
        "id_cols": ["TILE_ID", "NUMBER"],
        "scalar_int_cols": ["TILE_ID", "NUMBER"],
        "scalar_float_cols": ["CLASS_STAR"],
        "list_int_cols": ["FLAGS", "MASK_FLAGS"],
        "list_float_cols": [
            "MAG_APER_3_0",
            "MAG_ERR_APER_3_0",
            "MAG_PSFCOR",
            "MAG_ERR_PSFCOR",
            "MAG_AUTO",
            "MAG_ERR_AUTO",
        ],
    },
    "jpas/e2dr": {
        "epoch": 2024.1,
        "id_cols": ["TILE_ID", "NUMBER"],
        "scalar_int_cols": ["TILE_ID", "NUMBER"],
        "scalar_float_cols": ["CLASS_STAR"],
        "list_int_cols": ["FLAGS", "MASK_FLAGS"],
        "list_float_cols": [
            "MAG_APER_3_0",
            "MAG_ERR_APER_3_0",
            "MAG_APER_COR_3_0",
            "MAG_ERR_APER_COR_3_0",
            "MAG_AUTO",
            "MAG_ERR_AUTO",
        ],
    },
}

DEDUP_REBUILD_TARGETS: dict[str, dict[str, Any]] = {
    "pristine/dr2": {"epoch": 2016.0, "id_cols": ["source_id"]},
}

SURGICAL_BATCH_B_TARGETS: dict[str, dict[str, Any]] = {
    "euclid/dr1/mer_catalogue_wide_survey/euclid_dr1_reformatted_catalogs_mer_catalogue_wide_survey-hats": {
        "recompute_hp29": True,
        "dedup_id_cols": None,
        "epoch": 2024.8,
    },
    "euclid/dr1/mer_catalogue_deep_survey/euclid_dr1_reformatted_catalogs_mer_catalogue_deep_survey-hats": {
        "recompute_hp29": True,
        "dedup_id_cols": ["object_id"],
        "epoch": 2024.8,
    },
    "euclid/dr1/mer_catalogue_deep_survey_photometry/euclid_dr1_reformatted_catalogs_mer_catalogue_deep_survey_photometry-hats": {
        "recompute_hp29": True,
        "dedup_id_cols": None,
        "epoch": 2024.8,
    },
    "sdss/photoprimary_dr13": {
        "recompute_hp29": False,
        "dedup_id_cols": ["id"],
        "epoch": 2004.5,
    },
}

REMAINING_GAIA_DR4_QA: tuple[str, ...] = (
    "gaia/dr4_xp_continuous",
    "gaia/dr4_all_source",
    "gaia/dr4_all_source_rvs",
    "gaia/dr4_rvs_mean_spectrum",
    "gaia/dr4_vari_summary",
    "gaia/dr4_vari_classifier_result",
    "gaia/dr4_nss_two_body_orbit",
    "gaia/dr4_nss_two_body_orbit_supp",
    "gaia/dr4_nss_acceleration_astro",
    "gaia/dr4_nss_non_linear_astro",
    "gaia/dr4_nss_non_linear_spectro",
    "gaia/dr4_nss_vim_fl",
    "gaia/dr4_nss_masses",
    "gaia/dr4_nss_multiple_orbits",
    "gaia/dr4_nss_multiplicity",
    "gaia/dr4_nss_resolved_pair",
    "gaia/dr4_optical_pair",
)


def _matches_only(rel: str, only: set[str] | None) -> bool:
    if not only:
        return True
    return any(rel == tok or rel.startswith(tok) or tok in rel for tok in only)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def run_batch_a(
    *,
    hats_root: Path,
    staging_root: Path,
    qa_root: Path,
    gaia_ref: Path | None,
    only: set[str] | None,
    execute: bool,
    allow_warn: bool,
    skip_rebuilds: bool = False,
    overwrite_staging: bool = False,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    # 1. String photometry numeric rebuilds (jplus/dr3, jpas/e2dr)
    if not skip_rebuilds:
        for rel, spec in STRING_REBUILD_TARGETS.items():
            if not _matches_only(rel, only):
                continue
            target = hats_root / rel
            if not target.is_dir():
                _log(f"SKIP missing {target}")
                continue
            staged = staging_root / rel
            qa_dir = qa_root / "staged" / rel
            _log(f"[Batch A] string-rebuild {rel} -> {staged} (execute={execute})")
            if not execute:
                results.append({"survey": rel, "step": "string_rebuild", "dry_run": True})
                continue
            try:
                build_res = repair_string_photometry_tree(
                    target,
                    staged,
                    epoch=spec["epoch"],
                    survey_id=spec["id_cols"],
                    scalar_int_cols=spec["scalar_int_cols"],
                    scalar_float_cols=spec["scalar_float_cols"],
                    list_int_cols=spec["list_int_cols"],
                    list_float_cols=spec["list_float_cols"],
                    overwrite=overwrite_staging,
                )
                swap_res = verify_and_swap_staged_tree(
                    staged,
                    target,
                    qa_output_dir=qa_dir,
                    gaia_ref=gaia_ref,
                    id_cols=spec["id_cols"],
                    epoch=spec["epoch"],
                    chmod_public=True,
                    allow_warn=allow_warn,
                    dry_run=False,
                )
                results.append({"survey": rel, "build": build_res, "swap": swap_res})
            except PermissionError as exc:
                _log(f"WARN [Batch A] string-rebuild {rel} permission denied: {exc}")
                results.append(
                    {
                        "survey": rel,
                        "step": "string_rebuild",
                        "status": "skipped_permission_denied",
                        "error": str(exc),
                    }
                )

        # 2. Deterministic dedup rebuild (pristine/dr2)
        for rel, spec in DEDUP_REBUILD_TARGETS.items():
            if not _matches_only(rel, only):
                continue
            target = hats_root / rel
            if not target.is_dir():
                _log(f"SKIP missing {target}")
                continue
            staged = staging_root / rel
            qa_dir = qa_root / "staged" / rel
            _log(f"[Batch A] dedup-rebuild {rel} -> {staged} (execute={execute})")
            if not execute:
                results.append({"survey": rel, "step": "dedup_rebuild", "dry_run": True})
                continue
            try:
                dedup_res = deduplicate_hats_tree(
                    target,
                    staged,
                    id_cols=spec["id_cols"],
                    epoch=spec["epoch"],
                    overwrite=overwrite_staging,
                )
                swap_res = verify_and_swap_staged_tree(
                    staged,
                    target,
                    qa_output_dir=qa_dir,
                    gaia_ref=gaia_ref,
                    id_cols=spec["id_cols"],
                    epoch=spec["epoch"],
                    chmod_public=True,
                    allow_warn=allow_warn,
                    dry_run=False,
                )
                results.append({"survey": rel, "dedup": dedup_res, "swap": swap_res})
            except PermissionError as exc:
                _log(f"WARN [Batch A] dedup-rebuild {rel} permission denied: {exc}")
                results.append(
                    {
                        "survey": rel,
                        "step": "dedup_rebuild",
                        "status": "skipped_permission_denied",
                        "error": str(exc),
                    }
                )

    # 3. Purely additive public ACL fixes (clauds, euclid/dr1/*)
    for rel in ACL_PUBLIC_TARGETS:
        if not _matches_only(rel, only):
            continue
        target = hats_root / rel
        if not target.is_dir():
            _log(f"SKIP missing {target}")
            continue
        _log(f"[Batch A] acl-public {rel} (execute={execute})")
        try:
            acl_res = fix_acl_public(target, dry_run=not execute)
            if acl_res.get("skipped_permission_denied", 0) > 0:
                _log(
                    f"WARN [Batch A] acl-public {rel}: skipped "
                    f"{acl_res['skipped_permission_denied']} permission-denied path(s)"
                )
            results.append({"survey": rel, **acl_res})
        except PermissionError as exc:
            _log(f"WARN [Batch A] acl-public {rel} permission denied: {exc}")
            results.append(
                {
                    "survey": rel,
                    "action": "fix_acl_public",
                    "path": str(target),
                    "status": "skipped_permission_denied",
                    "error": str(exc),
                }
            )

    # 4. Zero-rewrite additive HATS v1.0 metadata upgrades
    for rel, spec in SURVEY_METADATA_UPGRADES.items():
        if not _matches_only(rel, only):
            continue
        target = hats_root / rel
        if not target.is_dir():
            _log(f"SKIP missing {target}")
            continue
        _log(f"[Batch A] metadata-upgrade {rel} (execute={execute})")
        try:
            meta_res = upgrade_hats_metadata_additive(
                target,
                epoch=spec.get("epoch"),
                survey_id=spec.get("id_cols"),
                generate_parquet_metadata=bool(spec.get("generate_parquet_metadata", False)),
                dry_run=not execute,
            )
            if meta_res.get("status") == "skipped_permission_denied":
                _log(
                    f"WARN [Batch A] metadata-upgrade {rel} permission denied: "
                    f"{meta_res.get('error', '')}"
                )
            results.append({"survey": rel, **meta_res})
        except PermissionError as exc:
            _log(f"WARN [Batch A] metadata-upgrade {rel} permission denied: {exc}")
            results.append(
                {
                    "survey": rel,
                    "action": "upgrade_hats_metadata_additive",
                    "path": str(target),
                    "status": "skipped_permission_denied",
                    "error": str(exc),
                }
            )
    return results


def run_batch_b(
    *,
    hats_root: Path,
    staging_root: Path,
    only: set[str] | None,
    execute: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for rel, spec in SURGICAL_BATCH_B_TARGETS.items():
        if not _matches_only(rel, only):
            continue
        target = hats_root / rel
        if not target.is_dir():
            _log(f"SKIP missing {target}")
            continue
        # A dated directory per run: a backup is never replaced.
        backup_dir = staging_root / "surgical_backups" / stamp / rel
        _log(f"[Batch B] surgical-repair {rel} (execute={execute})")
        results.append(
            repair_partitions_surgical(
                target,
                recompute_hp29=bool(spec["recompute_hp29"]),
                dedup_id_cols=spec.get("dedup_id_cols"),
                epoch=spec.get("epoch"),
                backup_dir=backup_dir,
                dry_run=not execute,
            )
        )
    return results


def run_re_qa(
    *,
    hats_root: Path,
    qa_root: Path,
    gaia_ref: Path | None,
    only: set[str] | None,
    sample_parts: int,
) -> list[dict[str, Any]]:
    targets = sorted(
        {
            *STRING_REBUILD_TARGETS,
            *DEDUP_REBUILD_TARGETS,
            *ACL_PUBLIC_TARGETS,
            *SURVEY_METADATA_UPGRADES,
            *SURGICAL_BATCH_B_TARGETS,
            *REMAINING_GAIA_DR4_QA,
        }
    )
    results: list[dict[str, Any]] = []
    for rel in targets:
        if not _matches_only(rel, only):
            continue
        target = hats_root / rel
        if not target.is_dir():
            continue
        spec = (
            STRING_REBUILD_TARGETS.get(rel)
            or DEDUP_REBUILD_TARGETS.get(rel)
            or SURVEY_METADATA_UPGRADES.get(rel)
            or {}
        )
        out_dir = qa_root / rel
        _log(f"[Re-QA] {rel} -> {out_dir}")
        try:
            rep = qa_hats(
                target,
                out_dir,
                id_columns=spec.get("id_cols"),
                epoch=spec.get("epoch"),
                gaia_ref=gaia_ref,
                sample_parts=sample_parts,
                expect_acl="public",
            )
        except CrossMatchError as exc:  # a tree that cannot be checked does not stop the others
            _log(f"WARN [Re-QA] {rel}: {exc}")
            results.append({"survey": rel, "overall_verdict": "ERROR", "error": str(exc)})
            continue
        results.append(
            {
                "survey": rel,
                "overall_verdict": rep["overall_verdict"],
                "layer_verdicts": rep["layer_verdicts"],
            }
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage-verify-swap upstream /arc/projects/hats repairs for PENSUS v1."
    )
    parser.add_argument(
        "--batch",
        choices=("A", "B", "re-qa", "all"),
        default="A",
        help="Batch to run: A (Phase-3-safe), B (post-wave surgical), re-qa, or all.",
    )
    parser.add_argument(
        "--only",
        help="Comma-separated substring/path filters to restrict which surveys run.",
    )
    parser.add_argument(
        "--hats-root",
        default="/arc/projects/hats",
        help="Upstream HATS root directory.",
    )
    parser.add_argument(
        "--staging-root",
        default="/arc/projects/unions/pensus/v1_build/hats_repairs",
        help="Writable staging and backup root directory.",
    )
    parser.add_argument(
        "--qa-root",
        default="/arc/projects/astroai/pensus/qa/v1_repaired",
        help="Output directory for staged and post-repair QA reports.",
    )
    parser.add_argument(
        "--gaia-ref",
        default="/arc/projects/hats/gaia/dr4",
        help="Local Gaia DR4 reference HATS tree for Layer 4/5 QA ('': skip those checks).",
    )
    parser.add_argument(
        "--sample-parts",
        type=int,
        default=32,
        help="Sample partitions for Re-QA pass (default: 32).",
    )
    parser.add_argument(
        "--allow-warn",
        action="store_true",
        help="Allow swapping a staged tree whose QA overall verdict is WARN (0 FAIL layers).",
    )
    parser.add_argument(
        "--skip-rebuilds",
        action="store_true",
        help="In Batch A, skip full string/dedup rebuilds and run only ACL + metadata upgrades.",
    )
    parser.add_argument(
        "--overwrite-staging",
        action="store_true",
        help="In Batch A, replace staged trees that an earlier run left in --staging-root.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Apply changes (without --execute, runs in safe --dry-run mode).",
    )
    args = parser.parse_args(argv)

    hats_root = Path(args.hats_root)
    staging_root = Path(args.staging_root)
    qa_root = Path(args.qa_root)
    gaia_ref = Path(args.gaia_ref) if args.gaia_ref else None
    if gaia_ref is not None and not gaia_ref.is_dir():
        parser.error(f"--gaia-ref {gaia_ref} is not a directory; --gaia-ref '' skips its checks")
    only = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    summary: dict[str, Any] = {
        "batch": args.batch,
        "execute": bool(args.execute),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": {},
    }
    if args.batch in ("A", "all"):
        summary["results"]["batch_A"] = run_batch_a(
            hats_root=hats_root,
            staging_root=staging_root,
            qa_root=qa_root,
            gaia_ref=gaia_ref,
            only=only,
            execute=bool(args.execute),
            allow_warn=bool(args.allow_warn),
            skip_rebuilds=bool(args.skip_rebuilds),
            overwrite_staging=bool(args.overwrite_staging),
        )
    if args.batch in ("B", "all"):
        summary["results"]["batch_B"] = run_batch_b(
            hats_root=hats_root,
            staging_root=staging_root,
            only=only,
            execute=bool(args.execute),
        )
    if args.batch in ("re-qa", "all"):
        summary["results"]["re_qa"] = run_re_qa(
            hats_root=hats_root,
            qa_root=qa_root,
            gaia_ref=gaia_ref,
            only=only,
            sample_parts=int(args.sample_parts),
        )

    qa_root.mkdir(parents=True, exist_ok=True)
    out_summary = qa_root / f"repair_summary_batch_{args.batch}.json"
    out_summary.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    _log(f"Wrote summary -> {out_summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

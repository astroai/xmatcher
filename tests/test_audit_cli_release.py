"""Release-audit regressions: the source archive is self-consistent."""

import re
import tomllib
from pathlib import Path

from scripts.check_release import package_files, release_notes_path, required_sdist_files

ROOT = Path(__file__).resolve().parents[1]


def _shipped() -> set[str]:
    with (ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    files = required_sdist_files(ROOT, package_files(ROOT), project)
    return {path.relative_to(ROOT).as_posix() for path in files}


def test_shipped_tests_only_use_shipped_script_directories():
    shipped = _shipped()
    for name in sorted(shipped):
        if not name.startswith("tests/") or not name.endswith(".py"):
            continue
        text = (ROOT / name).read_text()
        for directory in re.findall(r'"scripts"\s*/\s*"([\w-]+)"', text):
            assert any(path.startswith(f"scripts/{directory}/") for path in shipped), (
                f"{name} needs scripts/{directory}/, which the source archive omits"
            )


def test_shipped_pixi_tasks_reference_shipped_scripts():
    shipped = _shipped()
    referenced = set(re.findall(r"scripts/[\w./-]+", (ROOT / "pixi.toml").read_text()))
    if "scripts/install-git-hooks.sh" in referenced:
        referenced.add("scripts/git-hooks/pre-push")
    missing = sorted(path for path in referenced if path not in shipped)
    assert not missing, f"pixi tasks reference files the source archive omits: {missing}"


def test_ci_release_job_attaches_the_checked_release_notes():
    """The tag job copies the notes check_release.py --tag verifies (0.6.0 exists)."""
    notes = release_notes_path(ROOT, "0.6.0")
    assert notes.is_file()
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    template = notes.relative_to(ROOT).as_posix().replace("0.6.0", "${GITHUB_REF_NAME#v}")
    assert f'cp "{template}" dist/RELEASE_NOTES.md' in workflow


def test_only_the_canonical_repository_publishes():
    """A v* tag pushed to a fork must not create releases or try PyPI."""
    import yaml

    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    publishing = [
        job
        for job in jobs.values()
        if "release" in str(job.get("name", "")).lower()
        or "pypi" in str(job.get("name", "")).lower()
    ]
    assert len(publishing) == 2
    for job in publishing:
        assert job["if"].startswith("github.repository == 'astroai/xmatcher' && "), job["name"]

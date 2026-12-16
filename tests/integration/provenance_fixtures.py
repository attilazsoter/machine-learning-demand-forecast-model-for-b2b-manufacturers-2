"""Deterministic Git-provenance fixtures for the integration tests.

The ambient repository's working-tree state differs between local development
(dirty) and CI checkouts (clean), so tests that need a SPECIFIC Git state build
a temporary, credential-free local Git snapshot of the actually-executed code
and lockfile, then optionally introduce an uncommitted modification.

Both helpers capture provenance through the REAL train.capture_provenance
logic - the same code path production uses - pointed at the temporary
repository. No ambient repository state is modified; the temporary
repositories are removed with the test's tmp directory."""

import shutil
import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

_MIRRORED_FILES = (
    "src/demand_forecast/__init__.py",
    "src/demand_forecast/train.py",
    "src/demand_forecast/evaluate.py",
    "src/demand_forecast/data_io.py",
    "src/demand_forecast/admission.py",
    "uv.lock",
)


def _build_snapshot_repo(tmp_dir: Path) -> Path:
    """Create a local Git repository mirroring the executed code and lockfile."""
    repo = tmp_dir / "snapshot-repo"
    (repo / "src/demand_forecast").mkdir(parents=True)
    for rel in _MIRRORED_FILES:
        shutil.copyfile(_REPO_ROOT / rel, repo / rel)

    def git(args):
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()

    git(["init", "-q"])
    git(["config", "user.email", "fixture@example.invalid"])
    git(["config", "user.name", "fixture"])
    git(["add", "-A"])
    git(["commit", "-qm", "fixture snapshot"])
    return repo


def clean_tree_provenance(snapshot, tmp_dir: Path):
    """Deployment-eligible provenance (git_dirty=False) from a CLEAN local
    snapshot repository. The recorded SHA's tree is byte-identical to the
    executed files (verifiable with git ls-tree vs git hash-object)."""
    from demand_forecast import train

    return train.capture_provenance(snapshot, repo_root=_build_snapshot_repo(tmp_dir))


def dirty_tree_provenance(snapshot, tmp_dir: Path):
    """Deployment-INELIGIBLE provenance (git_dirty=True) from a local snapshot
    repository with a deliberate uncommitted modification - the deterministic
    dirty-tree state the release-refusal and promotion-gate tests require."""
    from demand_forecast import train

    repo = _build_snapshot_repo(tmp_dir)
    marker = repo / "src/demand_forecast/__init__.py"
    marker.write_text(marker.read_text() + "\n# uncommitted fixture modification\n")
    provenance = train.capture_provenance(snapshot, repo_root=repo)
    assert provenance["git_dirty"] is True  # the fixture's own invariant
    return provenance

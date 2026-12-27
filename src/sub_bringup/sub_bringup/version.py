"""Which code a workspace holds, for the bags."""

import subprocess
from pathlib import Path

# scripts/deploy.sh leaves notes here on the vehicle, whose git knows nothing of the laptop's commits.
DEPLOYED = Path("install", "deployed")


def _git(workspace: Path, *arguments: str) -> str:
    command = ["git", "-C", workspace, *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip()


def _is_deployed(workspace: Path) -> bool:
    """Whether git's HEAD here is still the one that it was at the deploy."""
    head = workspace / DEPLOYED / "vehicle_head"
    return head.exists() and head.read_text().strip() == _git(workspace, "rev-parse", "HEAD")


def describe(workspace: Path) -> str:
    if _is_deployed(workspace):
        return (workspace / DEPLOYED / "version").read_text().strip()
    return _git(workspace, "describe", "--always", "--dirty")


def changes(workspace: Path) -> str:
    """What is not in the commit, as a diff."""
    if _is_deployed(workspace):
        return (workspace / DEPLOYED / "changes.diff").read_text()
    return _git(workspace, "diff", "HEAD", "--submodule=diff")

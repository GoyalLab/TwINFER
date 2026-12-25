"""
Single source of truth for every path referenced across this repo. Nothing
outside this module should hardcode an absolute path, insert onto
sys.path, or hand-type an output directory. See the root README
for installation and environment-variable configuration.
"""

import os
from pathlib import Path


def get_repo_root() -> Path:
    """
    Root directory of the TwINFER repository.

    Resolved by walking up from this file's own location until a directory
    containing package/pyproject.toml (the repo root's marker) is found.
    This only works for an editable install (`pip install -e package/`),
    since this file must resolve to
    <repo_root>/package/twinfer/utils/paths.py; a regular (non-editable)
    install copies the source into site-packages, severing the link back to
    the repo. Set TWINFER_REPO_ROOT to bypass detection entirely, e.g. when
    twinfer is installed non-editably.

    Returns:
        Path: TWINFER_REPO_ROOT if set, otherwise the detected repository root.

    Raises:
        RuntimeError: If no TWINFER_REPO_ROOT is set and no repo root marker
            is found among this file's parent directories.
    """
    override = os.environ.get("TWINFER_REPO_ROOT")
    if override:
        return Path(override).expanduser().resolve()

    start = Path(__file__).resolve()
    for candidate in start.parents:
        if (candidate / "package" / "pyproject.toml").is_file():
            return candidate

    raise RuntimeError(
        f"Could not locate the TwINFER repository root from {start}. "
        "This typically happens when twinfer is installed as a regular (non-editable) "
        "package, so its source no longer lives inside the repo. Either run "
        "`pip install -e package/` from the repo root, or set TWINFER_REPO_ROOT explicitly."
    )


def get_data_root() -> Path:
    """
    Root directory for repository data.

    Defaults to <repo_root's parent's parent>/analysis_data, i.e. a sibling
    of the code/ directory that also holds this repo and the Beeline/BoolODE
    sibling repos -- matching the layout this
    project already uses on disk, without hardcoding a user-specific path.

    Returns:
        Path: TWINFER_DATA_ROOT if set (symlinks are not followed), otherwise
            $TWINFER_PROJECT_ROOT/analysis_data if that is set, otherwise
            <repo_root>/../../analysis_data.
    """
    override = os.environ.get("TWINFER_DATA_ROOT")
    if override:
        return Path(os.path.abspath(Path(override).expanduser()))
    project = os.environ.get("TWINFER_PROJECT_ROOT")  # the project folder named by TWINFER_PROJECT_ROOT (as the figure scripts read it) holds analysis_data
    if project:
        return Path(os.path.abspath(Path(project).expanduser())) / "analysis_data"
    return get_repo_root().parent.parent / "analysis_data"

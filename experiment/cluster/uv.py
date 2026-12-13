"""Stage the files needed to recreate a uv project on the cluster."""

import shutil
from pathlib import Path
from typing import List, Tuple


def stage_uv_project(
    root: Path,
    run_dir: Path,
    project: str,
    entry_script: Path,
    project_files: List[str],
) -> Tuple[Path, Path, List[Path]]:
    """Copy explicit inputs and return their paths relative to the run directory."""
    project_path = Path(project)
    if project_path.is_absolute() or ".." in project_path.parts:
        raise ValueError("uv.project must be a relative path inside the submission directory")
    try:
        script_path = entry_script.resolve().relative_to(root)
    except ValueError:
        raise ValueError("The experiment script must be inside the submission directory") from None

    paths = dict.fromkeys([
        project_path / "pyproject.toml",
        project_path / "uv.lock",
        script_path,
        *map(Path, project_files),
    ])
    for path in paths:
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"uv project file must be inside the submission directory: {path}")
        source = root / path
        try:
            source.resolve().relative_to(root)
        except ValueError:
            raise ValueError(f"uv project file points outside the submission directory: {path}") from None
        if not source.is_file():
            raise ValueError(f"uv project file is missing or is not a regular file: {path}")

    bundle = Path("project")
    staged = []
    for path in paths:
        destination = bundle / path
        (run_dir / destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / path, run_dir / destination)
        staged.append(destination)

    return bundle / project_path, bundle / script_path, staged

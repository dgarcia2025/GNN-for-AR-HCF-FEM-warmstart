"""Portable artifact references shared by the FEM mesh, solver, and postprocessor."""
import os
from pathlib import Path, PureWindowsPath


def relative_path(path, manifest):
    return os.path.relpath(Path(path).resolve(), Path(manifest).resolve().parent).replace("\\", "/")


def resolve_path(stored, manifest, kind=None):
    """Resolve relative references and relocate moved manifests."""
    anchor = Path(manifest).resolve().parent
    portable = str(stored).replace("\\", "/")
    parts = PureWindowsPath(stored).parts
    absolute = Path(portable).is_absolute() or PureWindowsPath(stored).is_absolute()
    candidates = []
    if not absolute:
        candidates.append(anchor / portable)
    else:
        name = parts[-1]
        candidates.append(anchor / name)
        if kind:
            candidates.append(anchor.parent / kind / name)
        if len(parts) >= 3:
            candidates.append(anchor.parent.parent / Path(*parts[-3:]))
        candidates.append(Path(stored))
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        f"Cannot locate {stored!r}, referenced by {manifest}. "
        "Keep the mesh and solution output directories together."
    )


def wavelength_tag(wl):
    return repr(float(wl))

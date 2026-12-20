"""Where the tool may read and write: fixed folders inside this repo.

Every file name given on the command line is reduced to its bare name and
looked up in (or written to) one of these folders, so a command can never read
or overwrite files elsewhere on the computer:

* ``input/``     your photos, voice-overs, scripts and backgrounds (git-ignored)
* ``examples/``  the synthetic example files that ship with the repo
* ``output/``    everything the tool makes (git-ignored)
* ``models/``    the downloaded MediaPipe face model (git-ignored)

``input/me.jpg``, ``input\\me.jpg`` and ``me.jpg`` all mean the same file.
"""
from __future__ import annotations

import os
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
INPUT = os.path.join(ROOT, "input")
EXAMPLES = os.path.join(ROOT, "examples")
OUTPUT = os.path.join(ROOT, "output")
MODELS = os.path.join(ROOT, "models")
WORK = os.path.join(OUTPUT, ".work")


def _bare_name(name: str) -> str:
    base = os.path.basename(str(name).replace("\\", "/").rstrip("/"))
    if base in ("", ".", ".."):
        raise SystemExit(f"'{name}' is not a file name")
    return base


def _inside(folder: str, name: str) -> str:
    """Join a bare file name to ``folder`` and check the result stays inside it."""
    folder = os.path.realpath(folder)
    path = os.path.realpath(os.path.join(folder, _bare_name(name)))
    if os.path.commonpath([folder, path]) != folder:
        raise SystemExit(f"'{name}' is outside {folder}")
    return path


def input_file(name: str, folders: tuple[str, ...] = (INPUT, EXAMPLES)) -> str:
    """An existing file in input/ (or examples/)."""
    for folder in folders:
        path = _inside(folder, name)
        if os.path.isfile(path):
            return path
    where = " or ".join(os.path.relpath(f, ROOT) + "/" for f in folders)
    raise SystemExit(f"'{_bare_name(name)}' was not found in {where}. Copy it there first.")


def output_dir(name: str | None = None) -> str:
    """output/ itself, or a sub-folder of it named ``name``."""
    if name is None or _bare_name(name) == "output":
        path = os.path.realpath(OUTPUT)
    else:
        path = _inside(OUTPUT, name)
    os.makedirs(path, exist_ok=True)
    return path


def file_in(folder: str, name: str) -> str:
    """A file to write inside ``folder`` (which must be one of the folders above)."""
    os.makedirs(folder, exist_ok=True)
    return _inside(folder, name)


def work_file(suffix: str = "") -> str:
    """A new scratch file name in output/.work/, chosen by us, never from the command line.

    Files handed to ffmpeg are copied here first, so the ffmpeg command line only
    ever holds names this module made up.
    """
    os.makedirs(WORK, exist_ok=True)
    return os.path.join(os.path.realpath(WORK), f"{uuid.uuid4().hex}{suffix}")

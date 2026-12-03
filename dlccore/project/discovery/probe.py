#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/dlccore
#
# Contributors:
# https://github.com/DeepLabCut/dlccore/graphs/contributors
#
# Licensed under GNU Lesser General Public License v3.0
#

"""Low-level, typed filesystem probing.

``probe_path()`` inspects one path on disk and classifies it;
``file_identity()`` tells whether two paths name the same file. Both record
raw filesystem facts only; they never decide schema validity, finding codes,
or remediation.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from dlccore.project.schemas.base.probes import (
    FilesystemEntryKind,
    PathProbe,
    PathProbeStatus,
)
from dlccore.project.schemas.base.symlinks import SymlinkObservation, SymlinkTargetKind

FileIdentity = tuple[int, int] | Path


def probe_path(path: Path) -> PathProbe:
    """Observe one filesystem path without following symlinks unconditionally."""

    try:
        entry_mode = path.lstat().st_mode
    except FileNotFoundError:
        return PathProbe(status=PathProbeStatus.MISSING)
    except (OSError, ValueError) as error:  # ValueError: a path the OS cannot take, such as one holding NUL
        return PathProbe(
            status=PathProbeStatus.INACCESSIBLE,
            error_type=type(error).__name__,
            error_message=str(error),
        )

    if stat.S_ISLNK(entry_mode):
        return _probe_symlink(path)

    if stat.S_ISREG(entry_mode):
        return PathProbe(status=PathProbeStatus.OBSERVED, entry_kind=FilesystemEntryKind.FILE)

    if stat.S_ISDIR(entry_mode):
        return PathProbe(status=PathProbeStatus.OBSERVED, entry_kind=FilesystemEntryKind.DIRECTORY)

    return PathProbe(status=PathProbeStatus.OBSERVED, entry_kind=FilesystemEntryKind.OTHER)


def file_identity(path: Path, *, follow_symlinks: bool = True) -> FileIdentity:
    """Return what two paths are compared by to tell whether they name the same file.

    The device and file ID, or the resolved path where the filesystem reports no file ID. With
    ``follow_symlinks=False`` a symlink is identified itself, not its target. For comparison only: never output it.

    Raises:
        OSError: If the path cannot be stat'd.
        ValueError: If the OS cannot take the path, such as one holding NUL.
    """

    status = os.stat(path, follow_symlinks=follow_symlinks)

    # st_ino is unique only when non-zero (os.stat_result); a shared 0 would merge every file
    if status.st_ino == 0:
        return path.resolve() if follow_symlinks else path.parent.resolve() / path.name

    return status.st_dev, status.st_ino


def _probe_symlink(path: Path) -> PathProbe:
    """Observe a confirmed symlink entry and its lexical/resolved target."""

    try:
        raw_target = path.readlink()
        absolute_target = (raw_target if raw_target.is_absolute() else path.parent / raw_target).absolute()
    except OSError as error:
        return PathProbe(
            status=PathProbeStatus.INACCESSIBLE,
            error_type=type(error).__name__,
            error_message=str(error),
        )

    try:
        target_mode = absolute_target.stat().st_mode
    except FileNotFoundError:
        return PathProbe(
            status=PathProbeStatus.OBSERVED,
            entry_kind=FilesystemEntryKind.SYMLINK,
            symlink=SymlinkObservation(
                raw_target=raw_target,
                absolute_target=absolute_target,
                target_kind=SymlinkTargetKind.MISSING,
            ),
        )
    except OSError as error:
        return PathProbe(
            status=PathProbeStatus.OBSERVED,
            entry_kind=FilesystemEntryKind.SYMLINK,
            symlink=SymlinkObservation(
                raw_target=raw_target,
                absolute_target=absolute_target,
                target_kind=SymlinkTargetKind.INACCESSIBLE,
            ),
            error_type=type(error).__name__,
            error_message=str(error),
        )

    if stat.S_ISREG(target_mode):
        target_kind = SymlinkTargetKind.FILE
    elif stat.S_ISDIR(target_mode):
        target_kind = SymlinkTargetKind.DIRECTORY
    else:
        target_kind = SymlinkTargetKind.OTHER

    return PathProbe(
        status=PathProbeStatus.OBSERVED,
        entry_kind=FilesystemEntryKind.SYMLINK,
        symlink=SymlinkObservation(
            raw_target=raw_target,
            absolute_target=absolute_target,
            target_kind=target_kind,
        ),
    )

"""Stage outputs on their destination volume. No partial files on handled errors."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path


def protect_inputs(output, inputs):
    dest = Path(output)
    for source in inputs:
        if source is None:
            continue
        src = Path(source)
        if dest.resolve() == src.resolve() or (
            dest.exists() and src.exists() and dest.samefile(src)
        ):
            raise ValueError(f"Refusing to overwrite input {src}")


def _cleanup(action, *args, **kwargs):
    primary = sys.exc_info()[1]
    try:
        action(*args, **kwargs)
    except Exception as exc:
        if primary is None:
            raise
        note = f"Additional cleanup failure: {exc!r}"
        if hasattr(primary, "add_note"):
            primary.add_note(note)
        else:  # Python 3.10
            primary.__notes__ = [*getattr(primary, "__notes__", ()), note]


@contextmanager
def _claim(path):
    """Exclusive publisher. A stale lock after a machine crash requires inspection."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise RuntimeError(f"Output locked, check concurrent job or stale lock: {path}") from exc
    try:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(str(os.getpid()))
        yield
    finally:
        _cleanup(Path(path).unlink, missing_ok=True)


@contextmanager
def atomic_open(output, **kwargs):
    """Write text to a sibling, fsync, then publish via a single replace."""
    dest = Path(output)
    kwargs.setdefault("encoding", "utf-8")
    with _claim(dest.with_name("." + dest.name + ".lock")):
        f = tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False, **kwargs)
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, dest)
        finally:
            _cleanup(f.close)
            _cleanup(tmp.unlink, missing_ok=True)


@contextmanager
def stage_files(directory, *, remove=()):
    """Publish a generated file set, restoring earlier files on publication errors.

    Not an atomic snapshot for readers. Only destinations in the staged set or
    explicitly listed for retirement are ever touched. Retain backups on failed
    rollback. The lock serializes cooperating writers to this directory.
    """
    remove = set(map(Path, remove))
    for name in remove:
        if (
            name.anchor or ".." in name.parts
            or not name.parts or name == Path(".braid-publish.lock")
        ):
            raise ValueError(f"Unsafe removal path {name}")
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with _claim(root / ".braid-publish.lock"):
        tmp = Path(tempfile.mkdtemp(prefix=".braid-stage-", dir=root))
        stage = tmp / "new"
        restore_failed = False
        try:
            stage.mkdir()
            yield stage
            outputs = {p.relative_to(stage) for p in stage.rglob("*") if p.is_file()}
            if (
                any(p.is_symlink() for p in stage.rglob("*"))
                or Path(".braid-publish.lock") in outputs
            ):
                raise ValueError("Unsafe staged output")
            changes = sorted(outputs | remove)
            history = []
            try:
                for name in changes:
                    dest = root / name
                    if not dest.resolve().is_relative_to(root) or dest.is_symlink():
                        raise ValueError(f"Unsafe publication path {dest}")
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    old = None
                    if dest.exists():
                        old = tmp / "old" / name
                        old.parent.mkdir(exist_ok=True, parents=True)
                        shutil.copy2(dest, old)
                    if name in outputs:
                        os.replace(stage / name, dest)
                    else:
                        dest.unlink(missing_ok=True)
                    history.append((dest, old))
            except BaseException:
                for dest, old in reversed(history):
                    try:
                        if old is None:
                            dest.unlink(missing_ok=True)
                        else:
                            os.replace(old, dest)
                    except OSError:
                        restore_failed = True
                if restore_failed:
                    raise RuntimeError(f"Rollback failed, recover originals from {tmp}")
                raise
        finally:
            if not restore_failed:
                _cleanup(shutil.rmtree, tmp)

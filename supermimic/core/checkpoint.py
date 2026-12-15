"""Atomic full-state checkpoints with hardlink aliasing and async CPU snapshot I/O."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import errno
import hashlib
import os
from pathlib import Path
import random
import shutil
import numpy as np
import torch


def rng_state():
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(),
            'numpy': np.random.get_state(), 'python': random.getstate()}


def restore_rng(state):
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def snapshot_to_cpu(value):
    """Recursively detach and copy tensors onto CPU so async disk writes are race-free."""
    if torch.is_tensor(value):
        return value.detach().to('cpu', copy=True)
    if isinstance(value, dict):
        return {k: snapshot_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [snapshot_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(snapshot_to_cpu(v) for v in value)
    return value


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_link_or_copy(source, target):
    """Create ``target`` as an atomic hardlink to ``source`` (copying across filesystems)."""
    source, target = Path(source), Path(target)
    temporary = target.with_name(target.name + '.tmp')
    try:
        if temporary.exists():
            temporary.unlink()
        try:
            os.link(source, temporary)
        except OSError as err:
            if err.errno != errno.EXDEV:
                raise
            shutil.copy2(source, temporary)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_save_with_alias(value, primary_path, alias_path=None):
    atomic_save(value, primary_path)
    if alias_path is not None:
        atomic_link_or_copy(primary_path, alias_path)


class AsyncCheckpointer:
    """Single-writer background checkpointer with synchronous CPU snapshotting."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1) if self.enabled else None
        )
        self._pending: Future | None = None

    def wait(self) -> None:
        if self._pending is not None:
            future = self._pending
            self._pending = None
            future.result()

    def save(self, payload, primary_path, alias_path=None) -> None:
        self.wait()
        cpu_payload = snapshot_to_cpu(payload)
        if self._executor is None:
            atomic_save_with_alias(cpu_payload, primary_path, alias_path)
            return
        self._pending = self._executor.submit(
            atomic_save_with_alias, cpu_payload, primary_path, alias_path
        )

    def close(self) -> None:
        try:
            self.wait()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

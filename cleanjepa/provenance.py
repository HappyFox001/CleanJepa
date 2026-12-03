"""Run provenance: what code, software, hardware, and data produced a result.

Every checkpoint and result file should carry `run_metadata()` so a number can be traced back to the
exact commit and environment that produced it, and `file_fingerprint()` for each dataset it used.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(_REPO), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


# Read once, when the library is imported: that is the code this process runs. Reading git at call
# time would report whatever the checkout holds when a long run finishes, e.g. after a branch switch.
_GIT_COMMIT = _git("rev-parse", "HEAD")
_GIT_STATUS = _git("status", "--porcelain", "--untracked-files=no")


def run_metadata() -> dict[str, object]:
    """Describe the code and environment of the current process (JSON-serializable).

    The git fields describe the checkout when `cleanjepa` was imported, so a checkout that changes
    while the process runs does not relabel it. `git_dirty` is True when tracked files differed from
    the commit, so the commit alone does not reproduce the run. Both git fields are None outside a
    git checkout (e.g. a pip install).
    """
    cuda = torch.cuda.is_available()
    return {
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "argv": list(sys.argv),
        "git_commit": _GIT_COMMIT,
        "git_dirty": None if _GIT_STATUS is None else bool(_GIT_STATUS),
        "python": platform.python_version(),
        # torch.__version__ is a str subclass that weights_only checkpoint loading refuses to unpickle.
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda) if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "device": torch.cuda.get_device_name() if cuda else platform.processor() or platform.machine(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "hostname_hash": hashlib.sha256(platform.node().encode()).hexdigest()[:12],
    }


def file_fingerprint(path: str | os.PathLike, chunk: int = 4 << 20) -> dict[str, object]:
    """Identify a (possibly very large) file by its size and a hash of its start, middle, and end.

    Reading three chunks keeps this fast for multi-gigabyte datasets. It detects a replaced or
    regenerated file in practice, but unlike a full hash it cannot prove two files are identical.
    """
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        for offset in sorted({0, max(0, size // 2 - chunk // 2), max(0, size - chunk)}):
            f.seek(offset)
            digest.update(f.read(chunk))
    return {"size": size, "sampled_sha256": digest.hexdigest()}

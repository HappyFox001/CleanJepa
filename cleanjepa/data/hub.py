"""`--data` values: a local file, or a file of a Hugging Face dataset repository.

CleanJepa does not generate datasets. Every recipe that reads data takes `--data`, which is either
an existing local file or `<owner>/<repo>/<file>` on the Hugging Face Hub, downloaded with
`huggingface_hub.hf_hub_download`:

    --data data/my.h5
    --data CleanJepa/grid9-l1-maze/grid_l1.h5
    --data CleanJepa/toy-square/toy.h5

Downloads go to the Hugging Face cache (`HF_HOME`, by default `~/.cache/huggingface`), so each file
is fetched once; the cache locks each file, so DDP ranks may resolve the same value at once.
"""

from __future__ import annotations

import os
from pathlib import Path


def resolve_data(data: str) -> tuple[str, dict[str, str] | None]:
    """Turn a `--data` value into a local file, downloading it from the Hub when it is not one.

    Args:
        data: An existing local path, or `<owner>/<repo>/<file>` of a Hugging Face dataset.

    Returns:
        The local path, and for a Hub file its source `{"repo_id", "filename", "revision"}`, where
        `revision` is the commit the file was downloaded at (None for a local file). Recipes record
        the source next to the file fingerprint, so a run names the dataset version it used.
    """
    if os.path.isfile(data):
        return data, None
    parts = data.split("/")
    if len(parts) < 3 or not all(parts):
        raise SystemExit(f"--data {data!r} is neither an existing file nor <owner>/<repo>/<file> on the Hub.")
    repo_id, filename = "/".join(parts[:2]), "/".join(parts[2:])
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id, filename, repo_type="dataset")
    # The cache keeps each file at snapshots/<commit>/<filename>: the directory names the version.
    commit = Path(path).parents[len(parts) - 3].name
    return path, {"repo_id": repo_id, "filename": filename, "revision": commit}

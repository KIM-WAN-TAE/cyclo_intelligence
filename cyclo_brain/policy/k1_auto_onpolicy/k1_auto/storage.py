"""Small, atomic run manifests. All mutable output remains inside the new workspace."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if read(path) != value:
            raise ValueError(f"Immutable manifest changed: {path}")
        return
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                     suffix=".tmp", delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        temp = Path(stream.name)
    os.replace(temp, path)


def npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, suffix=".tmp", delete=False) as stream:
        np.savez_compressed(stream, **values)
        temp = Path(stream.name)
    os.replace(temp, path)


def verified(path, field):
    row = read(path)
    if sha(Path(path).with_suffix(".npz")) != row[field]:
        raise ValueError(f"Data mismatch: {path}")
    return row

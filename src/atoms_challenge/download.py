"""Small-by-default downloader with atomic publication and verified cache reuse."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

from .sources import SOURCES


def verify(path, source):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != source["bytes"]:
        raise ValueError(
            f"Unexpected size for {path}; expected {source['bytes']} bytes"
        )
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != source["md5"]:
        raise ValueError(f"Checksum mismatch for {path}; do not prepare this file")
    return path


def fetch(kind="experimental", raw_dir="data/raw", local_file=None, allow_large=False):
    source = SOURCES[kind]
    if source["bytes"] > 100_000_000 and not allow_large:
        raise ValueError(
            "Large files require --allow-large (1.05 GB ladder / 5.98 GB training)"
        )
    dest = Path(raw_dir) / source["file"]
    if local_file is not None:
        local_file = verify(local_file, source)  # never change a user-owned original
        if local_file.resolve() == dest.resolve():
            return local_file
    if dest.exists():
        return verify(dest, source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Close the temporary file before verify/replace/unlink: on Windows an open handle blocks
    # both the rename and the cleanup of the .part file.
    fh = tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False)
    temporary = Path(fh.name)
    try:
        with fh:
            if local_file is not None:
                with local_file.open("rb") as src:
                    shutil.copyfileobj(src, fh)
            else:
                request = urllib.request.Request(
                    source["url"],
                    headers={"User-Agent": "microscopy-hackathon-starter/0.1"},
                )
                with urllib.request.urlopen(request, timeout=90) as response:
                    shutil.copyfileobj(response, fh)
            fh.flush()
        verify(temporary, source)
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)
    return dest

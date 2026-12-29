"""Checksum-pinned downloads shared by benchmarks and web model preparation."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from filelock import FileLock


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cached_asset(local: Path, url: str, name: str, digest: str) -> Path:
    shared = local / name
    downloads = local / "performance-comparison" / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    cached = downloads / name
    versioned = downloads / digest / name
    with FileLock(downloads / f"{name}.lock"):
        for path in (shared, cached, versioned):
            if path.is_file() and sha256(path) == digest:
                return path

        with tempfile.TemporaryDirectory(dir=downloads) as scratch:
            staged = Path(scratch) / name
            print(f"Downloading {url}", flush=True)
            with urlopen(url, timeout=120) as response, staged.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            if sha256(staged) != digest:
                raise ValueError(f"Checksum mismatch for downloaded {name}")

            # Linking never replaces a custom checkpoint created during the download.
            if shared.suffix == ".pt":
                try:
                    shared.hardlink_to(staged)
                    return shared
                except OSError:
                    pass  # Occupied name or a filesystem without hard links.
            dest = versioned if cached.exists() else cached
            dest.parent.mkdir(exist_ok=True)
            return staged.replace(dest)

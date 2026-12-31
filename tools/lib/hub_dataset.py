# SPDX-License-Identifier: GPL-3.0-only
# Commercial licensing available under separate agreement; see LICENSING.md.
"""Verify Parquet snapshots using the digest pinned in the checkout."""

import hashlib
import re
from pathlib import Path

from huggingface_hub import hf_hub_download


class HubDataset:
    """Resolve immutable files from the Hub cache or an explicit offline copy."""

    manifest_name = "SHA256SUMS"

    def __init__(
        self,
        repo_id: str,
        revision: str,
        manifest_sha256: str,
        directory: Path | None = None,
    ):
        self.repo_id = repo_id
        self.revision = revision
        self.directory = directory
        manifest = self._fetch(self.manifest_name, manifest_sha256)
        self.checksums = {}
        for line in manifest.read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            if (
                not name
                or name in self.checksums
                or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or Path(name).as_posix() != name
                or "\\" in name
                or Path(name).is_absolute()
                or ".." in Path(name).parts
            ):
                raise ValueError(f"Invalid manifest entry: {name}")
            self.checksums[name] = digest

    def _fetch(self, name: str, expected: str) -> Path:
        if self.directory is None:
            path = Path(
                hf_hub_download(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    filename=name,
                    revision=self.revision,
                    token=False,
                )
            )
        else:
            path = self.directory / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected SHA-256 for {name} at {self.revision}")
        return path

    def fetch(self, name: str) -> Path:
        return self._fetch(name, self.checksums[name])

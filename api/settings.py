"""Environment-only settings for the frozen recommendation HTTP service."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_DIR = PROJECT_ROOT / "models/serving/recommendiq_frozen_v1"


@dataclass(frozen=True)
class APISettings:
    bundle_directory: Path
    bundle_manifest_sha256: str
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self):
        if not re.fullmatch(r"[0-9a-f]{64}", self.bundle_manifest_sha256):
            raise ValueError(
                "RECOMMENDIQ_BUNDLE_SHA256 must contain the trusted, lowercase "
                "64-character bundle manifest digest."
            )
        if self.api_key is not None and (
            self.api_key != self.api_key.strip() or len(self.api_key) < 16
        ):
            raise ValueError("Configured API keys must contain at least 16 characters.")

    @classmethod
    def from_env(cls):
        path = Path(os.environ.get("RECOMMENDIQ_BUNDLE_DIR", str(DEFAULT_BUNDLE_DIR)))
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return cls(
            bundle_directory=path.resolve(),
            bundle_manifest_sha256=os.environ.get("RECOMMENDIQ_BUNDLE_SHA256", ""),
            api_key=os.environ.get("RECOMMENDIQ_API_KEY") or None,
        )

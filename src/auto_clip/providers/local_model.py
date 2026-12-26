"""Fingerprint the actual local inference assets, never download during a job."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from auto_clip.providers.base import ProviderError


def model_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        required = ("model.bin", "config.json", "tokenizer.json")
        if not all((path / name).is_file() for name in required):
            raise OSError
        files = sorted(
            {
                *(path / name for name in required),
                *path.glob("vocabulary.*"),
                *path.glob("preprocessor_config.json"),
            }
        )
        for file in files:
            digest.update(file.name.encode("utf-8") + b"\0")
            with file.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
        for package in ("faster-whisper", "ctranslate2"):
            try:
                package_version = version(package)
            except PackageNotFoundError:
                package_version = "not-installed"
            digest.update(f"{package}:{package_version}\0".encode())
    except OSError:
        raise ProviderError(
            "Local ASR model files are missing or unreadable",
            code="configuration_invalid",
            stage="asr",
        ) from None
    return digest.hexdigest()

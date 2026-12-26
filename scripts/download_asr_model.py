"""Explicit one-time download of the revision-locked English ASR model."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from auto_clip.providers.local_model import model_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=Path("config/models.lock.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=("base.en", "small.en"), default="base.en")
    args = parser.parse_args()
    model_key = f"faster_whisper_{args.model.replace('.', '_')}"
    model = json.loads(args.lock.read_text(encoding="utf-8"))[model_key]
    output = args.output or Path(model["path"])
    snapshot_download(
        repo_id=model["repo_id"],
        revision=model["revision"],
        local_dir=output,
        allow_patterns=[
            "model.bin",
            "config.json",
            "tokenizer.json",
            "vocabulary.*",
            "preprocessor_config.json",
        ],
    )
    print(f"Local ASR model ready: {output.resolve()}")
    print(f"Runtime/assets fingerprint: {model_fingerprint(output)}")


if __name__ == "__main__":
    main()

"""Stable filesystem names for untrusted model-proposed candidate IDs."""

import hashlib


def artifact_stem(candidate_id: str) -> str:
    return "candidate-" + hashlib.sha256(candidate_id.encode("utf-8")).hexdigest()[:24]

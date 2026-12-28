"""Stable per-event random streams with an explicit historical replay mode."""
import hashlib

import numpy as np


def event_seeds(seed, mode):
    if mode not in {"stream", "event"}:
        raise ValueError("Expected seed_mode 'stream' or 'event'")
    rng = np.random.default_rng(seed)
    if mode == "stream":
        return lambda _key: int(rng.integers(0, 2**31))
    master = rng.bytes(16)

    def next_seed(key):
        if not isinstance(key, str) or not key:
            raise ValueError("A stable event ID is required")
        digest = hashlib.blake2b(key.encode("utf8"), key=master, digest_size=16).digest()
        return int.from_bytes(digest, "little")
    return next_seed

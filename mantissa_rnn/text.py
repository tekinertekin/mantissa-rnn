"""Characters to token ids and back, and one text to try them on.

Nothing downloads on import. Fetch the text once::

    python -m mantissa_rnn.text download
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

__all__ = ["CharVocab", "tiny_shakespeare", "download"]

URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


class CharVocab:
    """The characters of a text, in sorted order, as ids from 0."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self._id = {c: i for i, c in enumerate(self.chars)}

    def __len__(self) -> int:
        return len(self.chars)

    def encode(self, text: str):
        try:
            return np.fromiter((self._id[c] for c in text), np.int32, len(text))
        except KeyError as e:
            raise ValueError(f"character {e.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)


def _path() -> Path:
    return Path(os.environ.get("MANTISSA_RNN_DATA", "data")) / "tiny_shakespeare.txt"


def tiny_shakespeare() -> str:
    """40,000 lines of Shakespeare, 1.1 million characters (Karpathy, 2015)."""
    path = _path()
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing - run: "
                                "python -m mantissa_rnn.text download")
    return path.read_text(encoding="utf-8")


def download() -> Path:
    path = _path()
    if path.exists():
        return path
    with urllib.request.urlopen(URL, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise RuntimeError(f"{URL} is not the file this package was written for")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


if __name__ == "__main__":
    if sys.argv[1:] != ["download"]:
        sys.exit("usage: python -m mantissa_rnn.text download")
    print(download())

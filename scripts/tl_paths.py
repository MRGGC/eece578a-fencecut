"""Where the CPSC 521 tma-litmus tree is, for the litmus scripts (litmus_oracle.py, litmus_replace.py).

The tree is `$TMA_LITMUS` if set (as in corpus/build.py), else third_party/tma-litmus if present, else the sibling checkout
`<repo>/../../../CPSC_521/project/tma-litmus`. reproduce.sh sets `$TMA_LITMUS` to the snapshot it unpacks
from data/tma-litmus.tar.xz into third_party/tma-litmus.

The litmus PTX records its sources by absolute path (`.file` lines), and the oracle reads the `// @tag`
comments on those lines. `remap_sources()` makes fencecut.srcloc fall back to the same file under
`$TMA_LITMUS` when the recorded path does not exist, as on any machine but the one that built the corpus.
"""
from __future__ import annotations

import os
import pathlib

from fencecut import srcloc

ROOT = pathlib.Path(__file__).resolve().parents[1]
_SNAPSHOT = ROOT / "third_party" / "tma-litmus"          # unpacked by setup.sh
_SIBLING = ROOT.parent.parent.parent / "CPSC_521" / "project" / "tma-litmus"
TL = pathlib.Path(os.environ.get("TMA_LITMUS") or (_SNAPSHOT if _SNAPSHOT.is_dir() else _SIBLING)).resolve()
MARK = "/tma-litmus/"


def remap_sources() -> None:
    """Read a tma-litmus source that is missing at its recorded path from TL instead (idempotent)."""
    original = srcloc._source_lines
    if getattr(original, "remapped", False):
        return

    def source_lines(path: str) -> list[str] | None:
        lines = original(path)
        if lines is None and MARK in path:
            lines = original(str(TL / path.split(MARK, 1)[1]))
            srcloc._SOURCE_CACHE[path] = lines
        return lines

    source_lines.remapped = True
    srcloc._source_lines = source_lines

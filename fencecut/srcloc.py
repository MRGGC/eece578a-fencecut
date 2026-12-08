"""Source lines of PTX instructions, from `.loc` and the `.file` table (P3, `personal/p3-plan.md` D2).

Interface frozen 2026-12-03 (P3 step 0).

nvcc -lineinfo emits, before an instruction, one `.loc` per inlining level, outermost first:
    .loc 2 159 5, function_name $L__info_string79, inlined_at 2 226 3
    .loc 2 84 3, function_name $L__info_string46, inlined_at 2 159 5
    st.shared.u32 [%r263], %r366;
The frames of that instruction, innermost first, are ((2, 84), (2, 159), (2, 226)): each `.loc`
gives its own (file, line), and its `inlined_at` the call site one level out. Instructions with no
new `.loc` keep the previous one's frames. The stack must be snapshot at each instruction while
walking the function: resolving `inlined_at` after the walk loses the tags (review 2026-12-03).
`.loc F 0 C` (line 0) means "no source line" and gives no frame.

The `.file` table (file number -> path) sits at the end of the module text.

Tags: tma-litmus source lines end with `// @tag` (`// @X`, `// @issue`, `// @slot:w`, ...). The tag
of an instruction is the tag of its innermost tagged frame, as in tma-litmus
`scripts/sass_check.py` TagIndex.
"""
from __future__ import annotations

import os
import re

from .ptx import Function, Module

Frame = tuple[str, int]     # (source path, 1-based line)

# '.loc 2 84 3' or '.loc 2 84 3, function_name $L__info_string46, inlined_at 2 159 5'
LOC_RE = re.compile(r"^\.loc\s+(\d+)\s+(\d+)(?:\s+(\d+))?(.*)$")
INLINED_RE = re.compile(r"inlined_at\s+(\d+)\s+(\d+)(?:\s+(\d+))?")
FILE_RE = re.compile(r'^[ \t]*\.file\s+(\d+)\s+"((?:\\.|[^"\\])*)"', re.M)
TAG_RE = re.compile(r"//\s*@(\S+)")      # as tma-litmus scripts/sass_check.py

# Paths that are not part of the program's own sources (toolkit headers): left out of the common
# source root used by `where`.
SYSTEM_PREFIXES = ("/usr/", "/opt/")

_SOURCE_CACHE: dict[str, list[str] | None] = {}


def _source_lines(path: str) -> list[str] | None:
    """Lines of a source file, read once per process; None if it cannot be read."""
    if path not in _SOURCE_CACHE:
        try:
            with open(path, errors="replace") as fh:
                _SOURCE_CACHE[path] = fh.read().splitlines()
        except OSError:
            _SOURCE_CACHE[path] = None
    return _SOURCE_CACHE[path]


def line_tag(frame: Frame) -> str | None:
    """The `// @tag` on the source line of `frame`, or None."""
    lines = _source_lines(frame[0])
    if lines is None or not 1 <= frame[1] <= len(lines):
        return None
    m = TAG_RE.search(lines[frame[1] - 1])
    return m.group(1) if m else None


class LineInfo:
    """Source frames of every instruction of one function."""

    def __init__(self, mod: Module, func: Function):
        """Walk func.stmts once; instruction k is the k-th 'instr' statement (the index used by
        classify.Classified.instrs and every graph table)."""
        self.files = file_table(mod.text)
        # Frames of the most recent .loc of each location (file, line, col): the target of a
        # later `inlined_at` that names it. Updated during the walk (the snapshot rule).
        latest: dict[tuple[int, int, int], tuple[Frame, ...]] = {}
        current: tuple[Frame, ...] = ()
        self._frames: list[tuple[Frame, ...]] = []
        for s in func.stmts:
            if s.kind == "instr":
                self._frames.append(current)
            elif s.kind == "directive" and s.text.startswith(".loc"):
                current = self._loc(s.text, latest)
        self._root = _common_root(self.files.values())
        self._tags: dict[int, str | None] = {}

    def _frame(self, file_no: int, line: int) -> Frame:
        return (self.files.get(file_no, f"<file {file_no}>"), line)

    def _loc(self, text: str, latest: dict) -> tuple[Frame, ...]:
        m = LOC_RE.match(text)
        if m is None:
            return ()
        f, line, col = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        outer: tuple[Frame, ...] = ()
        if (ia := INLINED_RE.search(m.group(4))) is not None:
            key = (int(ia.group(1)), int(ia.group(2)), int(ia.group(3) or 0))
            outer = latest.get(key)
            if outer is None:       # the call site had no .loc of its own: one frame, no chain
                outer = (self._frame(key[0], key[1]),) if key[1] else ()
        if line == 0:               # 'no source line': no frame of its own
            return outer
        frames = (self._frame(f, line),) + outer
        latest[(f, line, col)] = frames
        return frames

    def frames(self, k: int) -> tuple[Frame, ...]:
        """Frames of instruction k, innermost first (empty if it has no source line)."""
        return self._frames[k]

    def where(self, k: int) -> str:
        """'path:line' of the innermost frame, with the path relative to the common source root
        when possible; '' if none."""
        fr = self._frames[k]
        if not fr:
            return ""
        path, line = fr[0]
        if self._root and path.startswith(self._root + os.sep):
            path = path[len(self._root) + 1:]
        return f"{path}:{line}"

    def tag(self, k: int) -> str | None:
        """The `// @tag` of instruction k's innermost tagged frame, or None. Source files are read
        once and cached; a missing file gives no tag."""
        if k not in self._tags:
            self._tags[k] = next((t for fr in self._frames[k] if (t := line_tag(fr))), None)
        return self._tags[k]

    def tags(self) -> list[str | None]:
        """tag(k) for every instruction k."""
        return [self.tag(k) for k in range(len(self._frames))]


def _common_root(paths) -> str:
    """The deepest directory holding every absolute, non-toolkit path of the file table; '' if
    there is none below '/'."""
    dirs = [os.path.dirname(p) for p in paths
            if os.path.isabs(p) and not p.startswith(SYSTEM_PREFIXES)]
    if not dirs:
        return ""
    root = os.path.commonpath(dirs)
    return "" if root == os.sep else root


def file_table(text: str) -> dict[int, str]:
    """The module's `.file` directives: number -> path."""
    return {int(m.group(1)): m.group(2) for m in FILE_RE.finditer(text)}

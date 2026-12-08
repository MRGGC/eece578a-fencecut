"""Lossless PTX parser.

`parse(text)` keeps the original text and records, for every function definition, its
statements: each with its kind, its exact character span, its line number and the `{ }` scope it
sits in. The parsed form is never printed back. Edits (see `edit.py`) splice new text into the
original at statement boundaries, so an unedited module comes back byte for byte.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

IDENT = r"[A-Za-z_$%][A-Za-z0-9_$]*"
LABEL_RE = re.compile(rf"^({IDENT})\s*:$")
GUARD_RE = re.compile(r"^@(!?)(%?[A-Za-z_$][A-Za-z0-9_$]*)\s+")
FUNCTION_RE = re.compile(r"^(?:\.(?:visible|extern|weak)\s+)*\.(entry|func)\b", re.M)
NAME_RE = re.compile(rf"\s*({IDENT})")
OPEN_PAREN_RE = re.compile(r"\s*\(")

# Directives that end at the end of their line instead of with ';'.
LINE_DIRECTIVES = (".loc", ".file", ".section")


@dataclass(slots=True)
class Stmt:
    """One statement of a function body."""
    idx: int                  # position in Function.stmts
    kind: str                 # 'instr', 'label', 'directive', 'open' ({) or 'close' (})
    text: str                 # the statement, without its ';' (comments blanked out)
    start: int                # offset of its first character in Module.text
    end: int                  # offset just past it (past the ';' if it has one)
    line: int                 # 1-based line number of `start`
    scope: int                # innermost enclosing { } scope; 0 is the function body
    pred: str | None = None   # guard predicate, e.g. '%p3' in '@%p3 bra L'
    pred_neg: bool = False    # True for '@!%p3'
    op: str = ""              # full dotted opcode, e.g. 'cp.async.bulk.global.shared::cta.bulk_group'
    operands: list[str] = field(default_factory=list)
    label: str | None = None  # the label name, for kind == 'label'

    @property
    def base(self) -> str:
        """First part of the opcode: 'st', 'cp', 'mbarrier', ..."""
        return self.op.split(".", 1)[0]

    def __repr__(self) -> str:
        return f"<{self.kind} line {self.line}: {self.text[:60]!r}>"


@dataclass
class Function:
    name: str
    kind: str                 # 'entry' or 'func'
    params: list[str]
    body_start: int           # offset of the opening '{'
    body_end: int             # offset just past the closing '}'
    stmts: list[Stmt]
    scope_parent: dict[int, int]                # scope -> enclosing scope (0 -> -1)
    labels: dict[tuple[int, str], int] = field(default_factory=dict)  # (scope, name) -> stmt idx

    def instrs(self) -> list[Stmt]:
        return [s for s in self.stmts if s.kind == "instr"]

    def resolve_label(self, name: str, scope: int) -> int | None:
        """Index of the label statement `name` as seen from `scope` (innermost scope first)."""
        while scope >= 0:
            if (scope, name) in self.labels:
                return self.labels[(scope, name)]
            scope = self.scope_parent[scope]
        return None


@dataclass
class Module:
    text: str
    version: str | None
    target: str | None
    functions: list[Function]
    line_starts: list[int]

    def line_of(self, offset: int) -> int:
        return bisect.bisect_right(self.line_starts, offset)

    def function(self, name: str) -> Function:
        return next(f for f in self.functions if f.name == name)

    def function_at(self, offset: int) -> Function:
        """The function whose body contains `offset`."""
        for f in self.functions:
            if f.body_start <= offset < f.body_end:
                return f
        raise ValueError(f"offset {offset} is not inside a function body")

    def entries(self) -> list[Function]:
        return [f for f in self.functions if f.kind == "entry"]


def parse_file(path) -> Module:
    with open(path) as fh:
        return parse(fh.read())


def parse(text: str) -> Module:
    code = blank_comments(text)
    line_starts = [0] + [m.end() for m in re.finditer(r"\n", text)]

    def line_of(offset: int) -> int:
        return bisect.bisect_right(line_starts, offset)

    functions = []
    pos = 0
    while (m := FUNCTION_RE.search(code, pos)) is not None:
        header = _read_header(code, m.end())
        if header is None:            # a declaration such as '.extern .func f(...);'
            pos = m.end()
            continue
        name, params, body_start = header
        body_end = matching_close(code, body_start, "{", "}") + 1
        stmts, scope_parent = _read_body(code, body_start + 1, body_end - 1, line_of)
        f = Function(name, m.group(1), params, body_start, body_end, stmts, scope_parent)
        f.labels = {(s.scope, s.label): s.idx for s in stmts if s.kind == "label"}
        functions.append(f)
        pos = body_end

    version = re.search(r"^\s*\.version\s+(\S+)", code, re.M)
    target = re.search(r"^\s*\.target\s+([^\n]+)", code, re.M)
    return Module(text, version and version.group(1), target and target.group(1).strip(),
                  functions, line_starts)


def blank_comments(text: str) -> str:
    """Copy of `text` with every comment replaced by spaces, so offsets stay the same."""
    def blank(m: re.Match) -> str:
        return re.sub(r"[^\n]", " ", m.group(0))
    # strings are matched (and kept) so that '//' inside a string is not taken as a comment
    return re.sub(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/',
                  lambda m: m.group(0) if m.group(0).startswith('"') else blank(m),
                  text, flags=re.S)


def matching_close(code: str, open_pos: int, opener: str, closer: str) -> int:
    """Offset of the bracket that closes the one at `open_pos`."""
    depth = 0
    for i in range(open_pos, len(code)):
        if code[i] == opener:
            depth += 1
        elif code[i] == closer:
            depth -= 1
            if depth == 0:
                return i
    raise ValueError(f"no matching {closer!r} for {opener!r} at offset {open_pos}")


def split_operands(s: str) -> list[str]:
    """Split an operand list on the commas that are not inside [], {} or ()."""
    parts, depth, current = [], 0, ""
    for c in s:
        depth += (c in "[{(") - (c in "]})")
        if c == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += c
    if current.strip():
        parts.append(current.strip())
    return parts


def _read_header(code: str, pos: int):
    """Read a function header after '.entry'/'.func'.

    Returns (name, parameter names, offset of the body's '{'), or None for a declaration."""
    if (ret := OPEN_PAREN_RE.match(code, pos)) is not None:   # '.func (.param .b32 r) name(...)'
        pos = matching_close(code, ret.end() - 1, "(", ")") + 1
    name = NAME_RE.match(code, pos)
    if name is None:
        return None
    pos = name.end()
    params = []
    if (plist := OPEN_PAREN_RE.match(code, pos)) is not None:
        close = matching_close(code, plist.end() - 1, "(", ")")
        params = [p.split()[-1].split("[")[0] for p in split_operands(code[plist.end():close])]
        pos = close + 1
    end = min((i for i in (code.find("{", pos), code.find(";", pos)) if i >= 0), default=-1)
    if end < 0 or code[end] == ";":
        return None
    return name.group(1), params, end


def _read_body(code: str, lo: int, hi: int, line_of) -> tuple[list[Stmt], dict[int, int]]:
    """Statements between offsets lo and hi, with the scope each one sits in."""
    stmts: list[Stmt] = []
    scopes = [0]                 # stack of open scopes
    scope_parent = {0: -1}
    for kind, start, end in _statement_spans(code, lo, hi):
        if kind == "close":
            scopes.pop()
        text = code[start:end].strip().rstrip(";").strip()
        s = Stmt(len(stmts), kind, text, start, end, line_of(start), scopes[-1])
        if kind == "instr":
            s.pred, s.pred_neg, s.op, s.operands = _split_instruction(text)
        elif kind == "label":
            s.label = text[:-1].strip()
        stmts.append(s)
        if kind == "open":
            new_scope = len(scope_parent)
            scope_parent[new_scope] = scopes[-1]
            scopes.append(new_scope)
    return stmts, scope_parent


def _statement_spans(code: str, lo: int, hi: int):
    """Yield (kind, start, end) for each statement in code[lo:hi]."""
    i = lo
    while i < hi:
        c = code[i]
        if c.isspace():
            i += 1
        elif c in "{}":
            yield ("open" if c == "{" else "close"), i, i + 1
            i += 1
        elif code.startswith(LINE_DIRECTIVES, i):
            end = code.find("\n", i, hi)
            end = hi if end < 0 else end
            yield "directive", i, end
            i = end
        else:
            kind, end = _statement_end(code, i, hi)
            yield kind, i, end
            i = end


def _statement_end(code: str, start: int, hi: int) -> tuple[str, int]:
    """Find where the statement starting at `start` ends: at its ';', or at the ':' of a label."""
    i = start
    while i < hi:
        c = code[i]
        if c == "{":                       # vector operand such as {%r1, %r2}
            i = matching_close(code, i, "{", "}") + 1
            continue
        if c == ";":
            kind = "directive" if code[start] == "." else "instr"
            return kind, i + 1
        if c == ":" and code[i - 1] != ":" and code[i + 1] != ":":   # '::' is part of opcodes
            if LABEL_RE.match(code[start:i + 1].strip()):
                return "label", i + 1
        i += 1
    raise ValueError(f"unterminated statement at offset {start}")


def _split_instruction(text: str) -> tuple[str | None, bool, str, list[str]]:
    """'@!%p1 bra.uni L' -> ('%p1', True, 'bra.uni', ['L'])."""
    pred, negated = None, False
    if (guard := GUARD_RE.match(text)) is not None:
        negated, pred = guard.group(1) == "!", guard.group(2)
        text = text[guard.end():]
    op, _, rest = text.replace("\t", " ").partition(" ")
    return pred, negated, op, split_operands(rest)

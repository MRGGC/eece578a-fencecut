"""Output checks (plan D7). This module holds D7.2, the statement diff.

`statement_diff(original, new)` parses both texts and walks each function's statements with two
pointers, in linear time. `new` passes when it is `original` plus only these edits:

  inserted   `fence.proxy.async.shared::cta;`, optionally `@p` / `@!p` predicated;
  commented  a `fence.proxy.async.shared::cta;` statement (optionally predicated) turned into
             `/* removed by fencecut...: <stmt> */` (Editor.comment_out), the comment holding
             exactly that statement; no other fence (`.global`, `.shared::cluster`, one-way,
             unqualified) may be commented out;
  split      an unqualified `fence.proxy.async;` replaced by `fence.proxy.async.shared::cta;` and
             `fence.proxy.async.global;`, or by `fence.proxy.async.global;` alone when its cta half
             is not re-chosen (F4), with the original's predicate or none;
  trampoline Editor.split_edges' block just before a label T: an optional jump-over `bra[.uni] T;`,
             a fresh label, fences, `bra[.uni] T;`;
  retargeted a `bra` or a `.branchtargets` table whose label operands differ only where a
             trampoline label replaced the label the trampoline jumps to.

The text outside function bodies must be byte-identical. Anything else is a problem, reported with
the function and the statement. `/* removed by fencecut ... */` comments already in the original
(fencecut run on its own output) are not statements: they match the same comment in the new text,
and may be dropped. A run of consecutive `.shared::cta`, `.global` and unqualified fences (and such
original comments) is aligned as a whole against the run of fences and removal comments in the new
text (a small DP, `fence_run`), so that e.g. `F; F` -> `F; /* removed: F */` and `U; F` -> `G; F`
(G the `.global`-only split of U) are accepted. Where two alignments differ in counts (`U` -> `F;
G`: an F4 pair, or an inserted fence and a `.global`-only split), the one with more F4 pairs is
counted. Otherwise matching is greedy, so a valid edit can in contrived layouts be reported as a
problem, but an accepted output always decomposes into the edits above.

`DiffResult.per_function[name]` holds the counts of each function (keys `inserted`, `commented`,
`split`, `trampolines`, `retargeted`); the top-level counts are their sums. `split` counts both F4
forms (the `.global`-only form is the one whose fence also appears in EntryResult.removed).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ptx import Function, Module, Stmt, parse

SHARED_FENCE = "fence.proxy.async.shared::cta"
GLOBAL_FENCE = "fence.proxy.async.global"
UNQUALIFIED_FENCE = "fence.proxy.async"
REMOVED = "removed by fencecut"
# the comment regex of ptx.blank_comments: strings are matched so that '//' inside one is skipped
COMMENT_RE = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.S)
REMOVED_RE = re.compile(rf"/\*\s*{REMOVED}[^;\n]*?: (.*) \*/\Z", re.S)
IDENT_SPLIT = re.compile(r"([A-Za-z_$%][A-Za-z0-9_$]*)")
MAX_PROBLEMS = 200     # kept in DiffResult.problems


@dataclass
class DiffResult:
    ok: bool
    problems: list[str] = field(default_factory=list)
    inserted: int = 0       # fences inserted (in place and in trampolines)
    commented: int = 0      # proxy fences turned into /* removed by fencecut */ comments
    split: int = 0          # unqualified fences split in two (F4)
    trampolines: int = 0    # trampoline blocks
    retargeted: int = 0     # label operands renamed to a trampoline label
    per_function: dict[str, dict] = field(default_factory=dict)   # name -> the five counts above


COUNTS = ("inserted", "commented", "split", "trampolines", "retargeted")


@dataclass(slots=True)
class _Removed:
    """A `/* removed by fencecut: <stmt> */` comment, seen as a statement."""
    start: int
    line: int
    body: str               # the commented-out statement text
    text: str               # the whole comment
    kind: str = "removed"
    idx: int = -1           # not a statement of Function.stmts


def statement_diff(original: str, new: str) -> DiffResult:
    a, b = parse(original), parse(new)
    res = DiffResult(ok=True)
    _outside_functions(a, b, res)
    if len(a.functions) != len(b.functions) or any(
            f.name != g.name for f, g in zip(a.functions, b.functions)):
        res.problems.append(f"function list changed: {[f.name for f in a.functions]} -> "
                            f"{[f.name for f in b.functions]}")
    else:
        removed_a, removed_b = _removed_comments(a), _removed_comments(b)
        for f, g in zip(a.functions, b.functions):
            fd = _FunctionDiff(a, f, b, g, removed_a.get(f.name, []), removed_b.get(g.name, []), res)
            fd.run()
            counts = res.per_function.setdefault(f.name, dict.fromkeys(COUNTS, 0))
            for k in COUNTS:
                counts[k] += fd.counts[k]
                setattr(res, k, getattr(res, k) + fd.counts[k])
    del res.problems[MAX_PROBLEMS:]
    res.ok = not res.problems
    return res


def _outside_functions(a: Module, b: Module, res: DiffResult) -> None:
    def segments(m: Module):
        pos = 0
        for f in m.functions:
            yield m.text[pos:f.body_start]
            pos = f.body_end
        yield m.text[pos:]
    for k, (x, y) in enumerate(zip(segments(a), segments(b))):
        if x != y:
            where = "before the first function" if k == 0 else f"after function #{k}"
            res.problems.append(f"text outside function bodies changed ({where})")


def _removed_comments(b: Module) -> dict[str, list[_Removed]]:
    """The fencecut removal comments of `b`, per function (comments outside functions are caught
    by the outside-text check). Called on the new text, and on the original (fencecut's own
    output as input), whose comments are matched as they are."""
    out: dict[str, list[_Removed]] = {}
    funcs = b.functions
    k = 0
    for m in COMMENT_RE.finditer(b.text):
        c = m.group(0)
        if not c.startswith("/*") or REMOVED not in c:
            continue
        while k < len(funcs) and funcs[k].body_end <= m.start():
            k += 1
        if k == len(funcs) or m.start() < funcs[k].body_start:
            continue
        body = REMOVED_RE.match(c)
        out.setdefault(funcs[k].name, []).append(
            _Removed(m.start(), b.line_of(m.start()), body.group(1) if body else c, c))
    return out


def _is_shared_fence(s) -> bool:
    return s.kind == "instr" and s.op == SHARED_FENCE and not s.operands


def _is_unqualified_fence(s) -> bool:
    return s.kind == "instr" and s.op == UNQUALIFIED_FENCE and not s.operands


def _in_run(s) -> bool:
    """A statement that fence_run aligns: a `.shared::cta`, `.global` or unqualified fence, or a
    removal comment."""
    return s.kind == "removed" or (s.kind == "instr" and not s.operands and
                                   s.op in (SHARED_FENCE, GLOBAL_FENCE, UNQUALIFIED_FENCE))


def _same_guard(s, x) -> bool:
    """`s` has no guard or the guard of `x`."""
    return s.pred is None or (s.pred, s.pred_neg) == (x.pred, x.pred_neg)


def _is_bra(s) -> bool:
    """An unpredicated `bra` / `bra.uni` with one label operand."""
    return (s.kind == "instr" and s.base == "bra" and s.op in ("bra", "bra.uni") and s.pred is None
            and len(s.operands) == 1)


class _FunctionDiff:
    def __init__(self, a: Module, f: Function, b: Module, g: Function, removed_a: list[_Removed],
                 removed_b: list[_Removed], res: DiffResult):
        self.a, self.f, self.b, self.g, self.res = a, f, b, g, res
        self.A = _merge(f.stmts, removed_a)
        self.B = _merge(g.stmts, removed_b)
        self.old_labels = {s.label for s in f.stmts if s.kind == "label"}
        self.tramps: dict[str, tuple[str, int]] = {}         # fresh label -> (target, target stmt idx)
        self.retargets: list[tuple[str, str, Stmt]] = []     # (fresh, old, original stmt)
        self.pending: list[tuple[str, str]] = []             # (target, fresh or '' for a jump-over)
        self.counts = dict.fromkeys(COUNTS, 0)

    def count(self, key: str, n: int = 1) -> None:
        self.counts[key] += n

    def problem(self, msg: str) -> None:
        self.res.problems.append(f"{self.f.name}: {msg}")

    def where_a(self, s) -> str:
        return f"line {s.line} `{s.text[:100]}`"

    def where_b(self, s) -> str:
        text = s.text if s.kind != "removed" else f"/* {REMOVED}: {s.body} */"
        return f"new line {s.line} `{text[:100]}`"

    def run(self) -> None:
        A, B = self.A, self.B
        i = j = 0
        while i < len(A) or j < len(B):
            if i < len(A) and j < len(B):
                step = self.match(i, j)
                if step is not None:
                    i, j = i + step[0], j + step[1]
                    continue
            if j < len(B):
                step = self.insertion(j, A[i] if i < len(A) else None)
                if step:
                    j += step
                    continue
            if i < len(A) and A[i].kind == "removed":     # an original comment, dropped
                i += 1
                continue
            self.mismatch(i, j)
            return
        if self.pending:
            self.problem(f"inserted jump(s) to {sorted({t for t, _ in self.pending})} at the end of the body")
        for fresh, old, stmt in self.retargets:
            tramp = self.tramps.get(fresh)
            if tramp is None:
                self.problem(f"{self.where_a(stmt)} retargeted to {fresh}, which is not a trampoline")
                continue
            target, target_idx = tramp
            if target != old or self.f.resolve_label(old, stmt.scope) != target_idx:
                self.problem(f"{self.where_a(stmt)}: {old} renamed to {fresh}, a trampoline to "
                             f"{target} (line {self.f.stmts[target_idx].line})")

    # -- one original statement against the new statement(s) at j

    def match(self, i: int, j: int) -> tuple[int, int] | None:
        x, y = self.A[i], self.B[j]
        if not self.pending and _in_run(x) and _in_run(y):
            return self.fence_run(i, j)
        if y.kind == "removed" or x.kind == "removed":
            return None
        if x.kind == y.kind and x.text == y.text:
            if self.pending:
                bad = sorted({t for t, _ in self.pending if x.kind != "label" or t != x.label})
                if bad:
                    self.problem(f"inserted jump(s) to {bad} before {self.where_a(x)}, not to the "
                                 f"label that follows them")
                for t, fresh in self.pending:
                    if fresh:
                        self.tramps[fresh] = (t, x.idx)
                self.pending = []
            return 1, 1
        if self.pending:
            return None
        if x.kind == y.kind and x.kind in ("instr", "directive") and \
                (x.base in ("bra", "brx") or x.text.startswith(".branchtargets")):
            renamed = self.renamed_labels(x, y)
            if renamed:
                for old, fresh in renamed:
                    self.retargets.append((fresh, old, x))
                self.count("retargeted", len(renamed))
                return 1, 1
        return None

    def fence_run(self, i: int, j: int) -> tuple[int, int] | None:
        """Align the run of fences at A[i:] with the run at B[j:] (`_in_run`: `.shared::cta`,
        `.global` and unqualified fences, removal comments). Each item of A is consumed: a
        `.shared::cta` fence is kept (an equal fence) or commented out (a comment holding it); an
        original comment matches an equal comment; a `.global` fence is kept; an unqualified fence
        is kept or split (F4: `.shared::cta` + `.global` in either order, or `.global` alone, each
        with its guard or none). The other `.shared::cta` fences of B are inserted. Both runs are
        consumed whole (a fence of B after the run could only be inserted too); among the
        alignments, the one with the most F4 pairs (the fewest insertions) is counted. Returns the
        step, or None."""
        A, B = self.A, self.B
        m = n = 0
        while i + m < len(A) and _in_run(A[i + m]):
            m += 1
        while j + n < len(B) and _in_run(B[j + n]):
            n += 1
        raw = lambda x: self.a.text[x.start:x.end]

        def steps(x, q):
            """The B items `x` can consume from B[j + q]: [(length, F4 pair)]."""
            y = B[j + q]
            if x.kind == "removed":
                return [(1, False)] if y.kind == "removed" and y.text == x.text else []
            if _is_shared_fence(x):
                ok = y.body == raw(x) if y.kind == "removed" else y.text == x.text
                return [(1, False)] if ok else []
            if y.kind == "removed":                         # x .global or unqualified
                return []
            if y.text == x.text or (_is_unqualified_fence(x) and y.op == GLOBAL_FENCE and
                                    not y.operands and _same_guard(y, x)):
                out = [(1, False)]
            else:
                out = []
            if _is_unqualified_fence(x) and q + 1 < n:
                z = B[j + q + 1]
                if z.kind == "instr" and not y.operands and not z.operands and \
                        {y.op, z.op} == {SHARED_FENCE, GLOBAL_FENCE} and \
                        _same_guard(y, x) and _same_guard(z, x):
                    out.append((2, True))
            return out
        best = [[-1] * (n + 1) for _ in range(m + 1)]   # most F4 pairs on a path to (p, q)
        best[0][0] = 0
        for q in range(n + 1):
            for p in range(m + 1):
                v = best[p][q]
                if v < 0 or q == n:
                    continue
                if _is_shared_fence(B[j + q]) and best[p][q + 1] < v:
                    best[p][q + 1] = v                      # an inserted fence
                if p < m:
                    for k, pair in steps(A[i + p], q):
                        if best[p + 1][q + k] < v + pair:
                            best[p + 1][q + k] = v + pair
        q = n if best[m][n] >= 0 else None
        if q is None:
            # no alignment of the whole run: consume what aligns, so that the caller reports the
            # first item of B that cannot be placed (a comment, `.global` or unqualified fence of
            # B after the run can only be a problem: A's next statement is not in a run)
            q = next((q for q in range(n + 1) if best[m][q] >= 0), None)
            if q is None:
                return None
        unq = _is_unqualified_fence
        self.count("inserted", q - m - best[m][q])
        self.count("commented", sum(1 for y in B[j:j + q] if y.kind == "removed")
                   - sum(1 for x in A[i:i + m] if x.kind == "removed"))
        self.count("split", sum(1 for x in A[i:i + m] if unq(x)) - sum(1 for y in B[j:j + q] if unq(y)))
        return m, q

    def renamed_labels(self, x: Stmt, y: Stmt) -> list[tuple[str, str]]:
        """[(old, fresh)] if `y` is `x` with some label operands renamed to fresh labels, else []."""
        p = IDENT_SPLIT.split(x.text)
        q = IDENT_SPLIT.split(y.text)
        if len(p) != len(q):
            return []
        out = []
        for k, (u, v) in enumerate(zip(p, q)):
            if u == v:
                continue
            if k % 2 == 0 or u not in self.old_labels or v in self.old_labels:
                return []
            out.append((u, v))
        return out

    # -- a new statement that is not in the original

    def insertion(self, j: int, x) -> int:
        y = self.B[j]
        if _is_shared_fence(y):
            self.count("inserted")
            return 1
        nxt = self.B[j + 1] if j + 1 < len(self.B) else None
        if _is_bra(y) and nxt is not None and self.fresh(nxt):     # the jump-over bra
            self.pending.append((y.operands[0], ""))
            return 1
        if self.fresh(y):                                          # a trampoline block
            k = j + 1
            while k < len(self.B) and _is_shared_fence(self.B[k]):
                k += 1
            if k < len(self.B) and _is_bra(self.B[k]) and y.label not in self.tramps:
                self.count("inserted", k - j - 1)
                self.count("trampolines")
                self.pending.append((self.B[k].operands[0], y.label))
                return k - j + 1
        return 0

    def fresh(self, s) -> bool:
        return s.kind == "label" and s.label not in self.old_labels

    def mismatch(self, i: int, j: int) -> None:
        A, B = self.A, self.B
        x = A[i] if i < len(A) else None
        y = B[j] if j < len(B) else None
        same = lambda s, t: s is not None and t is not None and s.kind == t.kind and \
            getattr(s, "text", None) == getattr(t, "text", None)
        if y is None:
            self.problem(f"statement deleted: {self.where_a(x)}")
        elif x is None:
            self.problem(f"statement inserted: {self.where_b(y)}")
        elif y.kind == "removed" and _is_shared_fence(x) and y.body == self.a.text[x.start:x.end]:
            self.problem(f"statement deleted in the run of fences from {self.where_a(x)} (more "
                         f"fences than fences and removal comments in the new text)")
        elif y.kind == "removed":
            self.problem(f"{self.where_b(y)} does not hold the original statement {self.where_a(x)}")
        elif self.pending:
            self.problem(f"inserted jump(s) to {sorted({t for t, _ in self.pending})} not followed by "
                         f"that label: {self.where_a(x)} vs {self.where_b(y)}")
        elif i + 1 < len(A) and same(A[i + 1], y):
            self.problem(f"statement deleted: {self.where_a(x)}")
        elif j + 1 < len(B) and same(x, B[j + 1]):
            self.problem(f"statement inserted: {self.where_b(y)} before {self.where_a(x)}")
        else:
            self.problem(f"statement changed or moved: {self.where_a(x)} -> {self.where_b(y)}")


def _merge(stmts: list[Stmt], removed: list[_Removed]) -> list:
    """`stmts` and `removed` in text order (both are sorted by offset)."""
    if not removed:
        return stmts
    out, k = [], 0
    for s in stmts:
        while k < len(removed) and removed[k].start < s.start:
            out.append(removed[k])
            k += 1
        out.append(s)
    out += removed[k:]
    return out

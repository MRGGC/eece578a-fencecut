"""Edit a parsed PTX module.

An `Editor` collects edits against the original text of a module and `text()` applies them all
at once. Every edit is an insertion or a replacement at a statement boundary, so the result
differs from the input only where something was edited.

    ed = Editor(module)
    ed.insert_after(store, "fence.proxy.async.shared::cta;")
    ed.split_edge(branch, "L_target", ["fence.proxy.async.shared::cta;"])
    ed.split_edges([bra_1, bra_2], "L_join", ["fence.proxy.async.shared::cta;"])  # one shared block
    new_ptx = ed.text()

Insertions and replacements must not overlap, with one exception: label renames in one statement
(several split jumps out of one jump table) are merged into a single replacement.
"""
from __future__ import annotations

import re

from .ptx import Function, Module, Stmt

NO_FALLTHROUGH = {"bra", "brx", "ret", "exit", "trap"}


class Editor:
    def __init__(self, module: Module):
        self.module = module
        self.edits: list[tuple[int, int, str]] = []   # (start, end, new text)
        self.renames: dict[int, tuple[Stmt, dict[str, str]]] = {}   # stmt.start -> (stmt, {old: new})
        self.new_labels = 0

    def text(self) -> str:
        """The module text with every edit applied."""
        old = self.module.text
        edits = self.edits + [(stmt.start, stmt.end, self._renamed(stmt, names))
                              for stmt, names in self.renames.values()]
        out, pos = [], 0
        for start, end, new in sorted(edits, key=lambda e: (e[0], e[1])):
            if start < pos:
                raise ValueError(f"two edits overlap at line {self.module.line_of(start)}")
            out += [old[pos:start], new]
            pos = end
        out.append(old[pos:])
        return "".join(out)

    def insert_before(self, stmt: Stmt, line: str) -> None:
        """Put `line` (one PTX statement) on its own line just before `stmt`."""
        self.edits.append((stmt.start, stmt.start, f"{line}\n{self._indent(stmt)}"))

    def insert_after(self, stmt: Stmt, line: str) -> None:
        """Put `line` on its own line just after `stmt`."""
        self.edits.append((stmt.end, stmt.end, f"\n{self._indent(stmt)}{line}"))

    def comment_out(self, stmt: Stmt, reason: str = "removed by fencecut") -> None:
        """Turn `stmt` into a block comment `/* reason: stmt */`. Only the statement is hidden (a
        `//` comment would also hide later statements on the same line), and its newlines are kept,
        so line numbers do not move."""
        original = self.module.text[stmt.start:stmt.end]
        if "*/" in original:
            raise ValueError(f"cannot comment out a statement holding '*/': {original!r}")
        self.edits.append((stmt.start, stmt.end, f"/* {reason}: {original} */"))

    def replace(self, stmt: Stmt, lines: list[str]) -> None:
        """Replace `stmt` by `lines` (PTX statements), the first in its place and each further one
        on its own line with the statement's indentation."""
        sep = f"\n{self._indent(stmt)}"
        self.edits.append((stmt.start, stmt.end, sep.join(lines)))

    def split_edge(self, branch: Stmt, target: str, lines: list[str]) -> str:
        """Run `lines` only on the jump from `branch` to label `target`.

        A new block holding `lines` is placed just before the target label, and the branch is
        pointed at it:

                bra.uni target;      <- only if the code above can fall into the label
            $fencecut_1:
                <lines>
                bra.uni target;
            target:

        The new label sits in the target's { } scope, so the branch can see it. `branch` is a
        `bra` (target = its label operand) or a `brx.idx` (target = one of its table labels).
        Returns the new label.
        """
        return self.split_edges([branch], target, lines)

    def split_edges(self, branches: list[Stmt], target: str, lines: list[str]) -> str:
        """Run `lines` only on the jumps from each of `branches` to label `target`, through one
        shared new block (the layout of `split_edge`). Every branch must resolve `target` to the
        same label statement. Returns the new label."""
        func = self.module.function_at(branches[0].start)
        if any(self.module.function_at(b.start) is not func for b in branches):
            raise ValueError(f"branches {branches} are in different functions")
        holders = [self._label_holder(func, b) for b in branches]   # the stmts naming `target`
        if any(target in self.renames.get(h.start, (h, {}))[1] for h in holders):
            raise ValueError(f"a jump to {target} in {branches} is already split")
        found = {target_label(func, b, target) for b in branches}
        if len(found) != 1:
            raise ValueError(f"{target} names different labels from {branches}")
        target_stmt = func.stmts[found.pop()]
        new_label = self._fresh_label()

        block = []
        if self._can_fall_into(func, target_stmt):
            block.append(f"bra.uni {target};")
        block.append(f"{new_label}:")
        block += lines
        block.append(f"bra.uni {target};")
        indent = self._indent(target_stmt)
        self.edits.append((target_stmt.start, target_stmt.start,
                           "".join(f"{b}\n{indent}" for b in block)))
        for holder in holders:
            self._rename(holder, target, new_label)
        return new_label

    # ---- helpers

    def _indent(self, stmt: Stmt) -> str:
        """The whitespace before `stmt` on its line, or a tab if other code precedes it."""
        line_start = self.module.text.rfind("\n", 0, stmt.start) + 1
        prefix = self.module.text[line_start:stmt.start]
        return prefix if prefix.strip() == "" else "\t"

    def _fresh_label(self) -> str:
        while True:
            self.new_labels += 1
            name = f"$fencecut_{self.new_labels}"
            if name not in self.module.text:
                return name

    @staticmethod
    def _find_label(func: Function, name: str, scope: int) -> int:
        idx = func.resolve_label(name, scope)
        if idx is None:
            raise ValueError(f"label {name} is not visible from scope {scope} of {func.name}")
        return idx

    @staticmethod
    def _can_fall_into(func: Function, label: Stmt) -> bool:
        """Can execution reach `label` by falling through from the code just above it?"""
        for prev in reversed(func.stmts[:label.idx]):
            if prev.kind == "label":
                return True
            if prev.kind == "instr":
                return prev.base not in NO_FALLTHROUGH or prev.pred is not None
        return False   # the label is the first statement of the function

    @staticmethod
    def _label_holder(func: Function, branch: Stmt) -> Stmt:
        """The statement that names the branch's targets: the bra itself, or a brx's table."""
        if branch.base == "bra":
            return branch
        if branch.base == "brx":
            return branch_table(func, branch)
        raise ValueError(f"not a branch: {branch}")

    def _rename(self, stmt: Stmt, old: str, new: str) -> None:
        """Replace every whole-word `old` inside `stmt` by `new` (applied by `text()`)."""
        if not _word([old]).search(self.module.text[stmt.start:stmt.end]):
            raise ValueError(f"{old} not found in {stmt}")
        _, names = self.renames.setdefault(stmt.start, (stmt, {}))
        if names.setdefault(old, new) != new:
            raise ValueError(f"{old} in {stmt} is renamed twice")

    def _renamed(self, stmt: Stmt, names: dict[str, str]) -> str:
        text = self.module.text[stmt.start:stmt.end]
        return _word(list(names)).sub(lambda m: names[m.group(0)], text)


def _word(words: list[str]) -> re.Pattern:
    """Any of `words`, as a whole PTX identifier."""
    alternatives = "|".join(map(re.escape, sorted(words, key=len, reverse=True)))
    return re.compile(rf"(?<![\w$%])(?:{alternatives})(?![\w$])")


def branch_table(func: Function, brx: Stmt) -> Stmt:
    """The .branchtargets directive named by `brx` (the first one after its label, as in cfg)."""
    idx = Editor._find_label(func, brx.operands[-1], brx.scope)
    for s in func.stmts[idx + 1:]:
        if s.kind == "directive" and s.text.startswith(".branchtargets"):
            return s
        if s.kind != "directive":
            break
    raise ValueError(f"no .branchtargets table after {brx.operands[-1]}")


def target_label(func: Function, branch: Stmt, label: str) -> int:
    """Index of the label statement that `branch` jumps to when it names `label`: resolved from the
    branch's scope for a `bra`, from its table's scope for a `brx.idx` (as cfg does)."""
    scope = branch_table(func, branch).scope if branch.base == "brx" else branch.scope
    return Editor._find_label(func, label, scope)

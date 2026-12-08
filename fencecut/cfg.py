"""Control-flow graph of one PTX function.

Interface frozen 2026-12-03 (P2 step 0b, `personal/p2-plan.md`). The dataclasses and signatures
below are the contract with graph.py; change them only through the plan.

Blocks are maximal runs of instructions (indices into `CFG.instrs`, which is `func.instrs()`).
    leaders      the first instruction, the first instruction after every label that is a branch
                 or jump-table target, and the instruction after every terminator
    terminators  bra (unconditional: one successor; predicated, including '@p bra.uni': target and
                 fallthrough), brx.idx (every label of its .branchtargets table, wherever the table
                 sits in the body), ret / exit / trap (to EXIT; predicated: also the fallthrough)
Labels resolve per { } scope with `Function.resolve_label`. A target that does not resolve is listed
in `CFG.unresolved` (the kernel is then 'unverified').

Loop depth is the nesting depth of strongly connected components of the block graph: a block in a
cycle has depth >= 1; inside the cycle, the edges entering the SCC's entry blocks are removed and the
rest is decomposed again. This also covers irreducible flow.

A spin loop is a cyclic SCC whose only events (`Event.is_event`) are mbarrier waits
(`try_wait`/`test_wait`, at least one). Idioms seen in the corpus:
    LAB_WAIT: try_wait P1, [..]; @P1 bra DONE; bra LAB_WAIT; DONE:        (CUTLASS inline asm)
    WAIT_K:   try_wait done, [..]; @!done bra WAIT_K;                       (Figure 2)
    waitLoop: try_wait complete, [..]; @!complete bra.uni waitLoop;         (Triton)
plus the C++ form (try_wait; selp; setp; @p bra back).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import networkx as nx

from .ptx import Function, Stmt, split_operands

EXIT = -1   # pseudo block id: function exit

TERMINATORS = {"bra", "brx", "ret", "exit", "trap"}


@dataclass(frozen=True)
class Succ:
    """One outgoing CFG edge of a block. A block may have two edges to the same block
    ('@p bra L' where L is also the fallthrough): they are separate Succ entries."""
    dst: int              # block id, or EXIT
    via: str              # 'fall', 'bra', 'brx' (a jump-table entry) or 'ret' (ret/exit/trap -> EXIT)
    branch: int | None    # index (into CFG.instrs) of the bra/brx/ret; None for a plain fallthrough
    label: str | None     # the target label as written in the branch or table; None for 'fall'/'ret'


@dataclass
class Block:
    id: int
    first: int            # index of its first instruction in CFG.instrs
    last: int             # index of its last instruction (inclusive)
    succ: list[Succ] = field(default_factory=list)
    pred: list[int] = field(default_factory=list)   # source block id of every incoming edge (repeats allowed)
    depth: int = 0        # loop nesting depth
    spin: bool = False    # part of a try_wait/test_wait spin loop


@dataclass(frozen=True)
class Loop:
    """One strongly connected component of the block graph (a loop), as found by _loops. Nested
    loops are found after the back edges into their parent's entry blocks are removed."""
    id: int                       # index into CFG.loops
    blocks: frozenset             # block ids in the SCC
    entries: frozenset            # blocks of the SCC entered from outside it (or the entry block)
    parent: int | None            # the enclosing loop's id, None at the top level
    depth: int                    # 1 for a top-level loop; every block of it has Block.depth >= depth
    spin: bool                    # a try_wait/test_wait spin loop


@dataclass
class CFG:
    func: Function
    instrs: list[Stmt]                 # func.instrs()
    blocks: list[Block]                # blocks[0] is the entry block
    block_of: list[int]                # instruction index -> block id
    unresolved: list[tuple[int, str]] = field(default_factory=list)   # (instr index, label)
    loops: list[Loop] = field(default_factory=list)                   # every SCC loop, parents first

    def edges(self) -> Iterator[tuple[int, Succ]]:
        """Every CFG edge as (source block id, Succ)."""
        for b in self.blocks:
            for s in b.succ:
                yield b.id, s

    def is_critical(self, b: int, s: Succ) -> bool:
        """An edge from a block with more than one outgoing edge into a block with more than one
        incoming edge. Edges to EXIT are never critical."""
        return (s.dst != EXIT and len(self.blocks[b].succ) > 1
                and len(self.blocks[s.dst].pred) > 1)

    def critical_edges(self) -> list[tuple[int, Succ]]:
        return [(b, s) for b, s in self.edges() if self.is_critical(b, s)]

    def reachable(self) -> set[int]:
        """Ids of the blocks reachable from the entry block (dead code is not)."""
        seen, stack = set(), [0] if self.blocks else []
        while stack:
            b = stack.pop()
            if b not in seen:
                seen.add(b)
                stack += [s.dst for s in self.blocks[b].succ if s.dst != EXIT]
        return seen

    def spin_blocks(self) -> list[int]:
        return [b.id for b in self.blocks if b.spin]

    # ---- dominators (P2 step 11; for P4's at-use+hoist and guards.py). Cached on first use: build
    # them after the CFG is final.

    def idom(self) -> dict[int, int]:
        """Block id -> immediate dominator, from block 0. The entry block and unreachable blocks
        are not keys."""
        if "_idom" not in self.__dict__:
            g = nx.DiGraph()
            g.add_nodes_from(b.id for b in self.blocks)
            g.add_edges_from((b, s.dst) for b, s in self.edges() if s.dst != EXIT)
            self._idom = _immediate(g, 0) if self.blocks else {}
        return self._idom

    def ipdom(self) -> dict[int, int]:
        """Block id -> immediate post-dominator (a block id or EXIT). Blocks that cannot reach
        EXIT (an endless loop) are not keys."""
        if "_ipdom" not in self.__dict__:
            g = nx.DiGraph()
            g.add_nodes_from([EXIT] + [b.id for b in self.blocks])
            g.add_edges_from((s.dst, b) for b, s in self.edges())
            self._ipdom = _immediate(g, EXIT)
        return self._ipdom

    def dominates(self, a: int, b: int) -> bool:
        """Every path from the entry to block b goes through block a (a block dominates itself).
        False if b is unreachable."""
        return _on_chain(self.idom(), a, b, 0)

    def post_dominates(self, a: int, b: int) -> bool:
        """Every path from block b to EXIT goes through a (a block or EXIT; reflexive). False if
        b cannot reach EXIT."""
        return _on_chain(self.ipdom(), a, b, EXIT)


def build_cfg(func: Function, instrs: list[Stmt] | None = None, events: list | None = None) -> CFG:
    """Build the CFG of `func`. `instrs` defaults to func.instrs(); `events` (one classify.Event per
    instruction) is needed only for spin-loop detection: without it no block is marked spin.

    Conventions: a branch to a label with no instruction after it goes to EXIT (via 'bra'); the last
    block falls through to EXIT (via 'fall') if it does not end in an unconditional terminator; an
    unresolved target gets no edge; dead blocks are kept (see `reachable`); repeated labels in one
    jump table give one edge."""
    instrs =func.instrs() if instrs is None else instrs
    cfg = CFG(func, instrs, [], [])
    if not instrs:
        return cfg
    at = _instr_after_stmt(func, instrs)
    targets = [_targets(func, s, at, cfg.unresolved, i) for i, s in enumerate(instrs)]

    leaders = {0}
    for i, s in enumerate(instrs):
        if s.base in TERMINATORS and i + 1 < len(instrs):
            leaders.add(i + 1)
        leaders.update(dst for _, dst, _ in targets[i] if dst is not None)
    starts = sorted(leaders)
    for b, first in enumerate(starts):
        last = (starts[b + 1] if b + 1 < len(starts) else len(instrs)) - 1
        cfg.blocks.append(Block(b, first, last))
        cfg.block_of += [b] * (last - first + 1)

    for blk in cfg.blocks:
        _add_succs(cfg, blk, targets[blk.last])
    for blk in cfg.blocks:
        for s in blk.succ:
            if s.dst != EXIT:
                cfg.blocks[s.dst].pred.append(blk.id)
    _loops(cfg, events)
    return cfg


# ---- helpers

def _immediate(g: nx.DiGraph, root: int) -> dict[int, int]:
    """networkx immediate dominators without the root (networkx < 3.5 maps the root to itself)."""
    return {n: d for n, d in nx.immediate_dominators(g, root).items() if n != root}


def _on_chain(parent: dict[int, int], a: int, b: int, root: int) -> bool:
    """a is b or an ancestor of b in the (post-)dominator tree given by `parent`."""
    if b != root and b not in parent:
        return False
    while True:
        if b == a:
            return True
        if b == root:
            return False
        b = parent[b]


def _instr_after_stmt(func: Function, instrs: list[Stmt]) -> dict[int, int | None]:
    """Statement index -> index (into instrs) of the first instruction at or after it; None past
    the last instruction. Only label statements are looked up."""
    pos = {s.idx: i for i, s in enumerate(instrs)}
    at, nxt = {}, None
    for s in reversed(func.stmts):
        nxt = pos.get(s.idx, nxt)
        if s.kind == "label":
            at[s.idx] = nxt
    return at


def _targets(func: Function, s: Stmt, at, unresolved, i: int) -> list[tuple[str, int | None, str]]:
    """Branch targets of instruction `s` as (via, instr index or None for EXIT, label)."""
    if s.base == "bra":
        labels, via, scope = [s.operands[-1]], "bra", s.scope
    elif s.base == "brx":
        table = _branch_table(func, s)
        if table is None:
            unresolved.append((i, s.operands[-1]))
            return []
        labels, scope = table
        via = "brx"
    else:
        return []
    out = []
    for label in labels:
        idx = func.resolve_label(label, scope)
        if idx is None:
            unresolved.append((i, label))
        else:
            out.append((via, at[idx], label))
    return out


def _branch_table(func: Function, brx: Stmt) -> tuple[list[str], int] | None:
    """The labels of the .branchtargets table named by `brx` (deduplicated, in order) and the
    scope to resolve them in; None if the table is not found."""
    idx = func.resolve_label(brx.operands[-1], brx.scope)
    if idx is None:
        return None
    for s in func.stmts[idx + 1:]:
        if s.kind == "directive" and s.text.startswith(".branchtargets"):
            labels = split_operands(s.text[len(".branchtargets"):])
            return list(dict.fromkeys(labels)), s.scope
        if s.kind != "directive":
            return None
    return None


def _add_succs(cfg: CFG, blk: Block, targets) -> None:
    last = cfg.instrs[blk.last]
    after = blk.id + 1 if blk.id + 1 < len(cfg.blocks) else EXIT
    for via, dst, label in targets:
        blk.succ.append(Succ(EXIT if dst is None else cfg.block_of[dst], via, blk.last, label))
    if last.base in ("ret", "exit", "trap"):
        blk.succ.append(Succ(EXIT, "ret", blk.last, None))
    if last.base not in TERMINATORS or last.pred is not None:
        blk.succ.append(Succ(after, "fall", None, None))


def _loops(cfg: CFG, events: list | None) -> None:
    """Set Block.depth (SCC nesting) and Block.spin (see the module docstring)."""
    g = nx.DiGraph()
    g.add_nodes_from(b.id for b in cfg.blocks)
    g.add_edges_from((b, s.dst) for b, s in cfg.edges() if s.dst != EXIT)
    waits, others = _block_events(cfg, events)
    work = [(list(g.nodes), None, 0)]          # (blocks, enclosing loop id, its depth)
    while work:
        nodes, parent, depth = work.pop()
        sub = g.subgraph(nodes)
        for scc in sorted(nx.strongly_connected_components(sub), key=min):
            if len(scc) == 1 and not g.has_edge(b := next(iter(scc)), b):
                continue                       # a single block without a self-loop
            for b in scc:
                cfg.blocks[b].depth += 1
            spin = any(b in waits for b in scc) and not any(b in others for b in scc)
            if spin:
                for b in scc:
                    cfg.blocks[b].spin = True
            entries = {b for b in scc if b == 0 or any(p not in scc for p in g.predecessors(b))}
            if not entries:                    # an unreachable cycle
                entries = {min(scc)}
            loop = Loop(len(cfg.loops), frozenset(scc), frozenset(entries), parent, depth + 1, spin)
            cfg.loops.append(loop)
            # back edges into the entries; a self-loop on an entry of a larger SCC stays, so the
            # next pass finds that inner loop (a try_wait spin block that heads an outer loop)
            g.remove_edges_from([(p, e) for e in entries for p in list(g.predecessors(e))
                                 if p in scc and (p != e or len(scc) == 1)])
            work.append((list(scc), loop.id, depth + 1))


def _block_events(cfg: CFG, events: list | None) -> tuple[set[int], set[int]]:
    """Blocks holding an mbarrier wait, and blocks holding any other event."""
    waits, others = set(), set()
    for i, e in enumerate(events or []):
        if not e.is_event:
            continue
        op = cfg.instrs[i].op
        if e.sync == "mbar" and e.acq and ("try_wait" in op or "test_wait" in op):
            waits.add(cfg.block_of[i])
        else:
            others.add(cfg.block_of[i])
    return waits, others

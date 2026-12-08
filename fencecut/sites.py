"""Fence sites: where a fence on a cuttable edge of the fence graph goes in the PTX (P2 step 8).

`site_of(fg, u, v)` turns a cuttable edge into a `Site`; `apply(fg, sites)` puts a fence at each.
Statement indices are into `fg.func.stmts`.

    Before(stmt)          just before statement `stmt`
    After(stmt)           just after it
    Split(branch, label)  only on the jump from `branch` (a bra or brx.idx) to `label`: a trampoline
                          block before the label (Editor.split_edges). Critical edges into the
                          same label that get the same fence share one trampoline.
    FallInto(branch)      only on the fallthrough past the conditional terminator `branch`
Every site has guard=(pred, neg) or None; a guarded fence is written '@pred fence' ('@!pred' if neg).

Where each cuttable edge goes:
  gap (also arm, step 9)  the latest point in the gap, so the fence stays in the gap's block:
                          next_stmt set -> Before(next_stmt); at the block end -> Before(the
                          terminator) if the block's last instruction is bra/brx/ret/exit/trap,
                          else After(that instruction). An event-free block (bin -> bout) is the
                          same. The point may be inside an inline-asm { } scope: a fence has no
                          operands, so the scope does not matter, only the block.
  cfg via bra/brx         Split(branch_stmt, label).
  cfg via fall            FallInto(the source block's last instruction). A critical fallthrough
                          leaves a block with two or more successors, so (cfg.py) that block ends
                          in a predicated terminator and the destination is the next block, which
                          starts at the next instruction (a leader after every terminator). Every
                          label that resolves to that block sits after the terminator, so a fence
                          inserted just after the terminator runs only on the fallthrough path and
                          jumps to the label skip it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx

from .cfg import TERMINATORS
from .edit import Editor, target_label
from .graph import FenceGraph, unfenced_pairs

FENCE = "fence.proxy.async.shared::cta;"


@dataclass(frozen=True)
class Site:
    guard: tuple[str, bool] | None = field(default=None, kw_only=True)   # (pred, neg); None: unguarded


@dataclass(frozen=True)
class Before(Site):
    stmt: int


@dataclass(frozen=True)
class After(Site):
    stmt: int


@dataclass(frozen=True)
class Split(Site):
    branch: int
    label: str


@dataclass(frozen=True)
class FallInto(Site):
    branch: int


def cuttable_edges(fg: FenceGraph) -> list[tuple]:
    return [(u, v) for u, v, d in fg.g.edges(data=True) if d["cuttable"]]


def site_of(fg: FenceGraph, u, v) -> Site:
    """The fence site of the cuttable edge u -> v."""
    d = fg.g[u][v]
    if not d["cuttable"]:
        raise ValueError(f"edge {u} -> {v} is not cuttable")
    guard = d.get("guard")
    if d["kind"] in ("gap", "arm"):
        return _gap_site(fg, d, guard)
    if d["kind"] == "cfg" and d["via"] in ("bra", "brx"):
        return Split(d["branch_stmt"], d["label"], guard=guard)
    if d["kind"] == "cfg" and d["via"] == "fall":
        last = fg.cfg.instrs[fg.cfg.blocks[d["block"]].last]
        if last.base not in TERMINATORS or last.pred is None:
            raise ValueError(f"critical fallthrough from block {d['block']} without a conditional terminator")
        return FallInto(last.idx, guard=guard)
    raise ValueError(f"no fence site for {d['kind']} edge {u} -> {v}")


def _gap_site(fg: FenceGraph, d: dict, guard) -> Site:
    if d["next_stmt"] is not None:
        return Before(d["next_stmt"], guard=guard)
    if d["kind"] == "arm":                     # out(kn) -> rout: right after the run's last event,
        return After(d["prev_stmt"], guard=guard)   # before anything can rewrite the predicate
    last = fg.cfg.instrs[fg.cfg.blocks[d["block"]].last]
    if last.base not in TERMINATORS:
        return After(last.idx, guard=guard)
    if d["prev_stmt"] == last.idx:
        raise ValueError(f"gap starts at the terminator {last}: nothing after it is in the block")
    return Before(last.idx, guard=guard)


def all_sites(fg: FenceGraph) -> dict[tuple, Site]:
    """Every cuttable edge -> its site."""
    return {(u, v): site_of(fg, u, v) for u, v in cuttable_edges(fg)}


def place(ed: Editor, fg: FenceGraph, sites, line: str = FENCE) -> None:
    """Add the edits for a fence at each site (deduplicated) to `ed`, an Editor of fg.module."""
    stmts = fg.func.stmts
    splits: dict[tuple[int, str, str], list] = {}
    for site in dict.fromkeys(sites):
        text = guarded(line, site.guard)
        if isinstance(site, Before):
            ed.insert_before(stmts[site.stmt], text)
        elif isinstance(site, After):
            ed.insert_after(stmts[site.stmt], text)
        elif isinstance(site, FallInto):
            ed.insert_after(stmts[site.branch], text)
        elif isinstance(site, Split):
            branch = stmts[site.branch]
            key = (target_label(fg.func, branch, site.label), site.label, text)
            splits.setdefault(key, []).append(branch)
        else:
            raise TypeError(f"not a site: {site!r}")
    for (_, label, text), branches in splits.items():
        ed.split_edges(branches, label, [text])


def apply(fg: FenceGraph, sites, line: str = FENCE) -> str:
    """The module text with a fence (`line`) at each site."""
    ed = Editor(fg.module)
    place(ed, fg, sites, line)
    return ed.text()


def guarded(line: str, guard: tuple[str, bool] | None) -> str:
    if guard is None:
        return line
    pred, neg = guard
    return f"@{'!' if neg else ''}{pred} {line}"


def residue(fg: FenceGraph, space: str = "cta") -> set[tuple[int, int]]:
    """Conflicting (source, sink) pairs that no fence site can separate: joined by a path with no
    cuttable edge. After a fence at every site, exactly these stay unfenced."""
    keep = nx.subgraph_view(fg.g, filter_edge=lambda u, v: not fg.g[u][v]["cuttable"])
    sub = FenceGraph(fg.module, fg.func, fg.classified, fg.cfg, keep, fg.sources, fg.sinks)
    return set(unfenced_pairs(sub, space))

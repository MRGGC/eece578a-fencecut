"""Synchronization model: which hub each release / acquire connects to, and the two special
attachments (non-bulk cp.async completions, MMA issue markers).

Interface frozen 2026-12-03 (P2 step 0b, `personal/p2-plan.md`, modelling rules 2-5).

Hubs, one kind per synchronization mechanism (H§3 pairs operations only within a mechanism):
    ("bar", id)   bar.sync / barrier.sync / bar.red release and acquire; bar.arrive releases only.
                  One hub per constant id; an instruction whose id is unknown joins every bar hub
                  and the wildcard hub ("bar", "?"), which connects unknown ids to each other.
    ("mbar",)     mbarrier.arrive*, tcgen05.commit, cp.async.mbarrier.arrive release;
                  mbarrier.try_wait / test_wait acquire. A TMA load's complete-tx is not an edge.
                  Split by address when the caller passes the keys (P2 step 10, address.mbar_keys):
                  ("mbar", base, offset) per proven mbarrier object; an operation whose object is
                  not bounded joins every mbar hub and the wildcard ("mbar", "?").
    ("mem",)      release/acquire ld/st/atom/red, and memory fences (fence.acq_rel/sc, membar) as both
    ("cbar",)     barrier.cluster.arrive -> barrier.cluster.wait
    ("warp",)     bar.warp.sync
    an unknown call has no hub of its own: it releases into and acquires from every hub above
Both directions attach at out(i): out(release) -> hub -> out(acquire).
A `cluster` tag means "may also be remote", never "only remote" (review S1, 2026-12-03).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .cfg import CFG, EXIT
from .classify import Classified, Event

HUB_KINDS = ("bar", "mbar", "mem", "cbar", "warp", "call")
UNKNOWN_BAR = "?"


@dataclass(frozen=True)
class SyncEnd:
    hub: tuple            # ("bar", id) | ("bar", "?") | ("mbar",) | ("mbar", base, offset) |
                          # ("mbar", "?") | ("mem",) | ("cbar",) | ("warp",)
    cluster: bool         # remote-capable edge (rule 5)
    relaxed: bool         # weak by the text: .relaxed, mbarrier.complete_tx, cp.async.mbarrier.arrive


def hub_keys(e: Event, bar_id: int | None, bar_ids: set[int], mbar: frozenset | None = None,
             mbar_ids: set | None = None) -> tuple[list[SyncEnd], list[SyncEnd]]:
    """(release ends, acquire ends) of one instruction. `bar_id` is its constant barrier id (None if
    unknown), `bar_ids` every constant barrier id used in the function. With `mbar_ids` (every
    proven mbarrier key of the function), the mbar hub is split: `mbar` is this instruction's key
    set, None if not bounded. Without it, there is one ("mbar",) hub."""
    if not (e.rel or e.acq):
        return [], []
    if e.sync == "bar":
        hubs = [("bar", bar_id)] if bar_id is not None else _all_bar_hubs(bar_ids)
    elif e.sync == "mbar":
        hubs = ([("mbar",)] if mbar_ids is None else
                sorted(mbar) if mbar is not None else _all_mbar_hubs(mbar_ids))
    elif e.sync in ("mem", "cbar", "warp"):
        hubs = [(e.sync,)]
    elif e.sync == "call":
        mbars = [("mbar",)] if mbar_ids is None else _all_mbar_hubs(mbar_ids)
        hubs = _all_bar_hubs(bar_ids) + mbars + [("mem",), ("cbar",), ("warp",)]
    else:
        raise ValueError(f"release/acquire with unknown sync kind {e.sync!r}")
    ends = [SyncEnd(h, cluster=e.sync_cluster, relaxed=e.sync_relaxed or e.not_release_by_text)
            for h in hubs]
    return (ends if e.rel else []), (ends if e.acq else [])


def _all_bar_hubs(bar_ids: set[int]) -> list[tuple]:
    return [("bar", i) for i in sorted(bar_ids)] + [("bar", UNKNOWN_BAR)]


def _all_mbar_hubs(mbar_ids: set) -> list[tuple]:
    return sorted(mbar_ids) + [("mbar", UNKNOWN_BAR)]


# ---- non-bulk cp.async (P4-CA)

@dataclass
class CpAsyncInfo:
    waits: list[int]          # wait-form completion points: every cp.async.wait_group/wait_all, if the
                              # function issues any cp.async (source at out(wait))
    mbar_arrives: list[int]   # cp.async.mbarrier.arrive instructions (source node feeding the mbar hub)
    unobserved: list[int]     # cp.async issues that reach a release or a sink with no wait or
                              # cp.async.mbarrier.arrive on the way (tag 'cpasync-unobserved')


def cpasync_completions(cfg: CFG, c: Classified) -> CpAsyncInfo:
    issues = [k for k, e in enumerate(c.events) if e.cpasync]
    if not issues:
        return CpAsyncInfo([], [], [])
    waits = [k for k, e in enumerate(c.events) if e.cpasync_wait]
    arrives = [k for k, e in enumerate(c.events) if e.cpasync_mbar]
    unobserved = [k for k in issues if _reaches_unobserved(cfg, c.events, k)]
    return CpAsyncInfo(waits, arrives, unobserved)


def completes_all(s) -> bool:
    """An unpredicated cp.async.wait_all or cp.async.wait_group 0: every earlier cp.async of the
    thread has completed after it (a wait_group N > 0 leaves the newest N groups pending)."""
    if s.pred is not None:
        return False
    if s.op.startswith("cp.async.wait_all"):
        return True
    return s.op.startswith("cp.async.wait_group") and bool(s.operands) and s.operands[0].strip() == "0"


def cpasync_pending(cfg: CFG, c: Classified, k: int) -> bool:
    """Can some cp.async issue reach instruction k (a cp.async.mbarrier.arrive) on a CFG path with
    no completing wait (completes_all) in between? If not, the arrive tracks no copy: every copy
    already landed at the wait, which is its own completion point (a cpasync_wait source), so the
    arrive's completion node carries nothing (FA3 PR #3009's fix: wait<0>, fence, arrive)."""
    events, instrs = c.events, cfg.instrs

    def scan_back(start: int, first: int) -> str:
        for j in range(start, first - 1, -1):
            if events[j].cpasync:
                return "issue"
            if events[j].cpasync_wait and completes_all(instrs[j]):
                return "done"
        return "open"

    b = cfg.block_of[k]
    result = scan_back(k - 1, cfg.blocks[b].first)
    if result != "open":
        return result == "issue"
    seen, todo = set(), deque(cfg.blocks[b].pred)
    while todo:
        p = todo.popleft()
        if p in seen:
            continue
        seen.add(p)
        result = scan_back(cfg.blocks[p].last, cfg.blocks[p].first)
        if result == "issue":
            return True
        if result == "open":
            todo.extend(cfg.blocks[p].pred)
    return False


def _reaches_unobserved(cfg: CFG, events: list[Event], issue: int) -> bool:
    """Does some path from `issue` reach a release or a sink before any completion point?"""
    def scan(start: int, last: int) -> str:
        for k in range(start, last + 1):
            e = events[k]
            if e.cpasync_wait or e.cpasync_mbar:
                return "observed"
            if e.is_sink or (e.rel and not e.cpasync_mbar):
                return "exposed"
        return "open"

    block = cfg.block_of[issue]
    first = scan(issue + 1, cfg.blocks[block].last)
    if first != "open":
        return first == "exposed"
    seen, todo = set(), deque(s.dst for s in cfg.blocks[block].succ)
    while todo:
        b = todo.popleft()
        if b == EXIT or b in seen:
            continue
        seen.add(b)
        result = scan(cfg.blocks[b].first, cfg.blocks[b].last)
        if result == "exposed":
            return True
        if result == "open":
            todo.extend(s.dst for s in cfg.blocks[b].succ)
    return False


# ---- MMA issue markers (W1 / TC1)

@dataclass
class MmaInfo:
    mma: int                  # the wgmma.mma_async / tcgen05.mma / tcgen05.cp instruction
    tag: str                  # 'W1-marked', 'W1-unmarked', 'TC1-marked' or 'TC1-unmarked'
    markers: list[int]        # the markers found on the backward walk
    forbidden: list[tuple[int, int]]   # (marker, commit) instruction ranges, same block, straight-line:
                                       # no new fence may go between them (existing fences still block)


MMA_FAMILY = {"wgmma": ("W1", "wgmma.fence"),
              "tcgen05_mma": ("TC1", "tcgen05.after"), "tcgen05_cp": ("TC1", "tcgen05.after")}


def mma_markers(cfg: CFG, c: Classified) -> dict[int, MmaInfo]:
    """For every MMA sink: walk backward over the CFG to the nearest marker on every path
    (wgmma.fence for wgmma, tcgen05.fence::after_thread_sync for tcgen05)."""
    events = c.events
    present = {e.issue_marker for e in events if e.issue_marker}
    out = {}
    for k, e in enumerate(events):
        if e.sink_kind not in MMA_FAMILY:
            continue
        family, marker = MMA_FAMILY[e.sink_kind]
        markers, complete = (_markers_before(cfg, events, k, marker) if marker in present
                             else ([], False))
        tag = f"{family}-marked" if complete else f"{family}-unmarked"
        forbidden = _mma_group_ranges(cfg, events, k, markers) if complete and family == "W1" else []
        out[k] = MmaInfo(k, tag, markers, forbidden)
    return out


def _markers_before(cfg: CFG, events: list[Event], k: int, marker: str) -> tuple[list[int], bool]:
    """Markers that are the nearest one on some backward path from k, and whether every backward
    path from k meets one before reaching the function entry."""
    def scan_back(last: int, first: int) -> int | None:
        for j in range(last, first - 1, -1):
            if events[j].issue_marker == marker:
                return j
        return None

    block = cfg.block_of[k]
    j = scan_back(k - 1, cfg.blocks[block].first)
    if j is not None:
        return [j], True
    found = []
    complete = block != 0                          # the entry block's top is the function entry
    seen, todo = set(), deque([block])             # `seen`: blocks scanned in full
    while todo:
        for p in cfg.blocks[todo.popleft()].pred:
            if p in seen:
                continue
            seen.add(p)
            j = scan_back(cfg.blocks[p].last, cfg.blocks[p].first)
            if j is not None:
                found.append(j)
            else:
                complete = complete and p != 0
                todo.append(p)
    return sorted(set(found)), complete and bool(found)


def _mma_group_ranges(cfg: CFG, events: list[Event], k: int, markers: list[int]) -> list[tuple[int, int]]:
    """(marker, commit) for each marker in k's block that precedes k, where commit is the first
    wgmma.commit_group after k in the same block (or the block's last instruction)."""
    block = cfg.blocks[cfg.block_of[k]]
    commit = next((j for j in range(k + 1, block.last + 1) if events[j].mma_commit), block.last)
    return [(m, commit) for m in markers if block.first <= m < k]

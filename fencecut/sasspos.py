"""SASS position check (plan D7.4; handoff H§6, "position, not count").

`check(in_cubin, out_cubin)` compares, per function, the ordered memory/sync sequence
(`sasslib.memseq` of nvdisasm's output) of the input build with the output build. ptxas lowers
`fence.proxy.async.shared::cta` to `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S`, so the only expected
differences are such pairs, inserted or removed. The pairs are collapsed into one token.

Order. With the pairs taken out, the *hard* ops (barriers, mbarrier ops, fences, async issue, ...:
everything but plain data accesses) must come in the same order, and between two hard ops the
*soft* ops (LDS, STS, LDSM, STSM, LDTM, STTM, LDG, STG, LD, ST: plain data accesses) must be the same
multiset. A soft op that only changed places with other soft ops between the same two hard ops is
not a problem: ptxas rescheduled it (seen on Triton `matmul_persistent_subtile`, where a
`tcgen05.ld` -> LDTM moved past two STS.128 after an edit elsewhere); it is listed in `reordered`
with its instructions. Anything else (a hard op moved, an op added or dropped, a soft op moved past
a hard op) is a problem; on CUTLASS that happens because ptxas reschedules after an edit, and the
caller only reports it there.

Counts. Each pair gets a gap key: (the hard ops before it, the multiset of soft ops since the last
of them). Without reordering this is just "the gap it sits in"; with it, a soft op that crossed a
pair changes the pair's key. Per key, more pairs in the output are inserted pairs, fewer are
removed pairs. ptxas's own `FENCE.VIEW.ASYNC.S` before each `mbarrier.init` (`SYNCS.EXCH`) has no
MEMBAR in front, so it is an ordinary (hard) token and never counts as a pair.

Position (`anchors=`, for `repair` outputs). Counting alone passes a fence that ptxas hoisted above
the store it must order (e18: [STS, BAR] -> [MEMBAR, FENCE, STS, BAR]). `anchors(original, new)`
finds the fences `new` inserts into `original` and, for each, its two anchors in the output PTX:
the nearest anchor instruction (shared-memory generic access, barrier or mbarrier op, TMA / bulk
copy, wgmma / tcgen05 issue op: `ptx_class`, the SASS class it lowers to) above it in its block
(the scan crosses a conditional branch, not a label or an unconditional jump: a Split trampoline
has no anchor above, a FallInto fence takes the branch's block), and the first anchor on every
path after it (both ways at a conditional branch, along unconditional `bra`s, across labels: a
trampoline's jump leads to the target block's first anchor; `next` is the one on the fall-through
path, for the report). Instructions whose lowering may give an anchor-class op without being one
(generic or cluster accesses, other mbarrier / barrier ops but bar.warp.sync, tcgen05.alloc,
calls) end a path with ANY (matches anything); a path that leaves the function ends with END.
Instructions under a constant-false guard (`mov.pred %p, 0` its only definition) are skipped
(ptxas drops them), a branch under a constant-true one is a jump.
Each new SASS pair has a context too: the class (`sass_class`) of the nearest anchor-class op above
it in address order (START if none), and the classes of the first anchor-class op on every path
after it (a branch is conditional if it has an @P guard or a predicate operand: `BRA.U UP0, L`).
A pair fits a gap when the class above is the fence's (or the fence has no anchor above) and the
two sets of first anchors after share a class (or either holds ANY). Following one path only is not
enough: ptxas lays out branches its own way (tk_mamba2: the PTX fall-through reaches a TMA load 84
lines on, the SASS fall-through the mbarrier.arrive.expect_tx of the other path). cp.async.mbarrier
.arrive starts with SYNCS.ARRIVE.TRANS64.RED.A0T1 before its ARRIVES.LDGSTSBAR (ALIASES).
Fences with no anchor between them share a gap and may become one pair. The check is a matching:
every gap needs a new pair of its own that fits it (unless an input fence already sits in the gap:
ptxas may keep one pair for both), and every new pair must fit some gap, at most one pair per
fence. No PTX-to-SASS index mapping is used: ptxas lays out blocks in its own order (Triton
`attn_fwd_causal`: the 24th bar.sync is not the 24th BAR).
Statuses per fence:
    placed      its gap got a new pair with the right context
    merged      its gap kept one pair for several fences, or an input fence's pair
    missing     no new pair with its context: a problem (a hoisted or sunk fence)
    dead        its guard is constant false: ptxas drops it with the sink it guards (Triton
                `attn_fwd_causal` at-use: two `@%p272` TMA loads and their fences)
    unanchored  no anchor above and ANY after (fits any pair; still needs one; counted)
A new pair that fits no gap is a problem ('stray'); so is a gap without one. With anchors the exact
`inserted` count is not used: the matching bounds it (at least one per gap, at most one per fence).

For each inserted pair the scoreboard chain is checked: the FENCE must wait on the MEMBAR's
scoreboard (`fence_waits_membar`; true on all 23,990 inserted pairs of the first corpus gate), and,
walking forward from the FENCE (falling through conditional branches, following unconditional
ones) to the next hand-off or async op (BAR, SYNCS.ARRIVE*, UTMA*, UBLK*, HGMMA-family, UTC*MMA,
UCGABAR_ARV), some instruction at or before it must wait on the FENCE's scoreboard: ptxas puts that
wait on the op itself, on `WARPGROUP.ARRIVE` before a wgmma or on `ELECT` before tcgen05.mma / a
bulk copy. A FENCE that sets no scoreboard has nothing outstanding to wait on. Statuses: 'waits',
'no-scoreboard' (both good), 'not-waited' (bad), 'no-handoff' (no hand-off within the walk;
reported, not a problem).

Per function the result also records D7.1's sizes: `sass_insns` and `fence_view_async`
(FENCE.VIEW.ASYNC.* instructions), [input, output].
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import sasslib
from .toolchain import nvdisasm_functions

MEMBAR = "MEMBAR.ALL.CTA"
FENCE = "FENCE.VIEW.ASYNC.S"
PAIR = f"{MEMBAR}; {FENCE}"
NO_SB = 7
WALK_LIMIT = 512
HANDOFF_PREFIX = ("BAR.", "SYNCS.ARRIVE", "UTMA", "UBLK", "UCGABAR_ARV") + sasslib.MMA_PREFIX
TC_MMA_RE = re.compile(r"^UTC\w*MMA")
DEPBAR_RE = re.compile(r"DEPBAR\.LE SB(\d), (0x[0-9a-f]+|\d+)")
# plain data accesses: ptxas may reschedule these among themselves between two hard ops
SOFT_ROOTS = {"LDS", "STS", "LDSM", "STSM", "LDTM", "STTM", "LDG", "STG", "LD", "ST"}
PTX_FENCE = "fence.proxy.async.shared::cta"


@dataclass
class SassPos:
    ok: bool
    per_function: dict[str, dict] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


# ---- anchors: classes of the instructions around an inserted fence, PTX and SASS side

def sass_class(insn: sasslib.Insn) -> str | None:
    """The anchor class of a labelled SASS instruction (see ptx_class), or None."""
    op = insn.op
    root = op.split(".")[0]
    if op.startswith("BAR."):
        return "BAR"
    for p in ("SYNCS.EXCH", "SYNCS.ARRIVE", "SYNCS.PHASECHK", "UTMALDG", "UTMASTG", "UTMAPF", "UTMAREDG",
              "UBLKCP", "UBLKRED", "UBLKPF", "WARPGROUP.ARRIVE", "UTCBAR", "UCGABAR_ARV", "UCGABAR_WAIT"):
        if op.startswith(p):
            return p
    if op.startswith(sasslib.MMA_PREFIX):
        return "GMMA"
    if TC_MMA_RE.match(op):
        return "UTCMMA"
    if root in ("LDS", "STS", "LDSM", "STSM", "ATOMS", "LDGSTS", "ARRIVES"):
        return root
    return None


def _own_shared(parts: list[str]) -> bool:
    return ("shared" in parts or "shared::cta" in parts) and "shared::cluster" not in parts


def ptx_class(s) -> str | None:
    """The SASS class a PTX instruction (ptx.Stmt) lowers to, for the instructions used as anchors:
    shared-memory generic accesses (own CTA), barriers, mbarrier ops, TMA and bulk copies, wgmma and
    tcgen05 issue ops. None for everything else (and for spellings whose lowering is not 1:1)."""
    op = s.op
    parts = op.split(".")
    base = parts[0]
    if base in ("bar", "barrier"):
        if op.startswith(("bar.warp", "barrier.warp")):
            return None
        if op.startswith("barrier.cluster.arrive"):
            return "UCGABAR_ARV"
        if op.startswith("barrier.cluster.wait"):
            return "UCGABAR_WAIT"
        if op.startswith("barrier.cluster"):
            return None
        return "BAR"
    if base == "mbarrier":
        kind = parts[1] if len(parts) > 1 else ""
        if kind == "init":
            return "SYNCS.EXCH"
        if kind in ("arrive", "arrive_drop"):
            return "SYNCS.ARRIVE"
        if kind in ("try_wait", "test_wait"):
            return "SYNCS.PHASECHK"
        return None
    if op.startswith("cp.reduce.async.bulk.tensor"):
        return "UTMAREDG"
    if op.startswith("cp.reduce.async.bulk"):
        return "UBLKRED"
    if op.startswith("cp.async.bulk.prefetch.tensor"):
        return "UTMAPF"
    if op.startswith("cp.async.bulk.prefetch"):
        return "UBLKPF"
    if op.startswith("cp.async.bulk.tensor"):
        dst = next((p for p in parts[4:] if p.startswith(("shared", "global"))), "")
        return "UTMASTG" if dst == "global" else "UTMALDG"
    if op.startswith("cp.async.bulk."):
        return None if parts[3] in ("commit_group", "wait_group") else "UBLKCP"
    if op.startswith("cp.async.mbarrier.arrive"):
        return "ARRIVES"
    if op.startswith(("cp.async.ca.", "cp.async.cg.")):
        return "LDGSTS"
    if base == "wgmma":
        if op.startswith("wgmma.mma_async"):
            return "GMMA"
        return "WARPGROUP.ARRIVE" if op.startswith("wgmma.fence") else None
    if base == "tcgen05":
        if op.startswith("tcgen05.mma"):
            return "UTCMMA"
        return "UTCBAR" if op.startswith("tcgen05.commit") else None
    if base in ("ld", "st", "atom", "ldmatrix", "stmatrix") and _own_shared(parts):
        return {"ld": "LDS", "st": "STS", "atom": "ATOMS", "ldmatrix": "LDSM", "stmatrix": "STSM"}[base]
    return None


@dataclass(frozen=True)
class Anchor:
    """The anchor instruction next to an inserted fence: its class, line and text (output PTX)."""
    cls: str
    line: int
    text: str


@dataclass
class FenceAnchors:
    """An inserted fence and its anchors. `prev` / `next` None: no anchor that side (the scan met
    a label, a jump, or an instruction whose lowering is not known), which matches anything."""
    line: int                          # line of the fence in the output PTX
    text: str
    guard: str | None = None           # '%p3' or '!%p3'
    dead: bool = False                 # the guard is constant false
    trampoline: bool = False           # in a Split trampoline
    prev: Anchor | None = None
    next: Anchor | None = None
    gap: tuple = ()                    # fences with the same gap have no anchor between them
    existing: bool = False             # an input proxy fence shares the gap (ptxas may keep one pair)
    # the classes of the first anchor on every path from the fence (both ways at a conditional
    # branch), END for a path that leaves the function first, ANY for one that meets an instruction
    # of unknown lowering; None: just {next.cls} (ANY if next is None)
    next_all: frozenset | None = None

    def nexts(self) -> frozenset:
        if self.next_all is not None:
            return self.next_all
        return frozenset({self.next.cls if self.next else ANY})


@dataclass
class FunctionAnchors:
    fences: list[FenceAnchors]


STOP = "stop"
ANY = "*"          # context that matches anything (unknown)
# PTX classes whose lowering starts with another op: cp.async.mbarrier.arrive (without .noinc) is
# SYNCS.ARRIVE.TRANS64.RED.A0T1 (the pending-count increment), then ARRIVES.LDGSTSBAR
ALIASES = {"ARRIVES": {"ARRIVES", "SYNCS.ARRIVE"}}
END = "END"        # no anchor before the function ends
START = "START"    # no anchor-class op above a pair


def _is_proxy_fence(s) -> bool:
    return s.kind == "instr" and s.op == PTX_FENCE


def _may_lower_to_class(s) -> bool:
    """A PTX instruction without a class that may still lower to an anchor-class SASS op (or whose
    lowering is unknown): the scan for anchors stops there."""
    parts = s.op.split(".")
    base = parts[0]
    if base in ("ld", "ldu", "st", "atom", "red"):
        return not any(p in ("global", "param", "const", "local") for p in parts)
    if base in ("bar", "barrier"):
        return not s.op.startswith(("bar.warp", "barrier.warp"))     # bar.warp.sync -> WARPSYNC
    if base in ("mbarrier", "call"):
        return True
    if base == "tcgen05":
        return len(parts) > 1 and parts[1] in ("alloc", "dealloc", "relinquish_alloc_permit")
    if base == "cp":
        return not any(p in ("commit_group", "wait_group", "wait_all") for p in parts)
    return False


def _same(x, y) -> bool:
    """Is output statement y input statement x (a branch may be retargeted to a trampoline)?"""
    if x.text == y.text:
        return True
    return (x.base == y.base == "bra" and x.pred == y.pred and x.pred_neg == y.pred_neg and x.op == y.op
            and len(y.operands) == 1 and y.operands[0].strip().startswith("$fencecut_"))


def inserted_fences(f_in, f_out) -> list | None:
    """The fence statements of output function `f_out` that are not in input function `f_in`
    (two-pointer walk over the instructions; `repair` only inserts fences and trampoline
    branches, and may retarget branches). None if the two cannot be aligned that way."""
    a, b = f_in.instrs(), f_out.instrs()
    i, out = 0, []
    for y in b:
        if i < len(a) and _same(a[i], y):
            i += 1
        elif _is_proxy_fence(y):
            out.append(y)
        elif y.base == "bra" and y.pred is None:          # a trampoline's jump
            continue
        else:
            return None
    return out if i == len(a) else None


def _constants(func):
    from .classify import Provenance, constant_registers, registers, writes_register
    prov = Provenance({}, {}, set(), set(), registers(func))
    return prov, constant_registers([s for s in func.instrs() if s.operands and writes_register(s)], prov)


def _dead(s, prov, consts) -> bool:
    if s.pred is None:
        return False
    v = consts.get(prov.key(s.pred, s.scope))
    return v is not None and (v != 0) == s.pred_neg


def _function_anchors(f_out, fences) -> FunctionAnchors:
    stmts = f_out.stmts
    prov, consts = _constants(f_out)
    inserted = {s.idx for s in fences}

    def kind(s):
        """Class, STOP, 'fence' (an input proxy fence), or None (skip)."""
        if _dead(s, prov, consts):
            return None                                   # ptxas drops it
        if s.op.startswith("fence.proxy.async") and ".global" not in s.op:
            return None if s.idx in inserted else "fence"
        if (c := ptx_class(s)) is not None:
            return c
        return STOP if _may_lower_to_class(s) else None

    def backward(k: int):
        """Within the block, and across a conditional branch (the fence's block is then entered
        only by falling through it)."""
        existing, i = False, k - 1
        while i >= 0:
            s = stmts[i]
            if s.kind == "label":
                return None, ("start", i), existing, s.label.startswith("$fencecut_")
            if s.kind == "instr":
                c = kind(s)
                if c == "fence":
                    existing = True
                elif c == STOP or (s.base in ("bra", "brx", "ret", "exit", "trap") and always(s)):
                    return None, ("start", i), existing, False
                elif c is not None:
                    return Anchor(c, s.line, s.text.strip()), i, existing, False
            i -= 1
        return None, ("start", -1), existing, False

    def target_of(s):
        return (f_out.resolve_label(s.operands[-1].strip(), s.scope)
                if s.base == "bra" and s.operands else None)

    def always(s) -> bool:
        """Unconditional, or guarded by a constant-true predicate."""
        if s.pred is None:
            return True
        v = consts.get(prov.key(s.pred, s.scope))
        return v is not None and (v != 0) != s.pred_neg

    def forward(k: int):
        """Along the path the fence falls into: across labels and conditional branches, along
        unconditional `bra`s (as the SASS walk follows BRA)."""
        existing, i, seen = False, k + 1, set()
        while i < len(stmts) and i not in seen and len(seen) < WALK_LIMIT:
            seen.add(i)
            s = stmts[i]
            if s.kind == "instr":
                c = kind(s)
                if c == "fence":
                    existing = True
                elif c == STOP:
                    return None, ("end", i), existing
                elif c is not None:
                    return Anchor(c, s.line, s.text.strip()), i, existing
                elif s.base in ("bra", "brx", "ret", "exit", "trap") and always(s):
                    target = target_of(s)
                    if target is None:
                        return None, ("end", i), existing
                    i = target
                    continue
            i += 1
        return None, ("end", i), existing

    def forward_all(k: int):
        """The classes of the first anchor on every path from statement k (both ways at a
        conditional branch), the statements where the paths stop, and whether an input proxy
        fence lies on one of them before its anchor."""
        found, stops, existing = set(), set(), False
        todo, seen = [k + 1], set()
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            if len(seen) >= 8 * WALK_LIMIT:
                found.add(ANY)
                break
            seen.add(i)
            if i >= len(stmts):
                found.add(END)
                continue
            s = stmts[i]
            if s.kind != "instr":
                todo.append(i + 1)
                continue
            c = kind(s)
            if c == "fence":
                existing = True
            elif c == STOP:
                found.add(ANY)
                stops.add(i)
                continue
            elif c is not None:
                found.add(c)
                stops.add(i)
                continue
            elif s.base in ("bra", "brx", "ret", "exit", "trap") and c is None and not _dead(s, prov, consts):
                if s.base == "bra":
                    t = target_of(s)
                    if t is None:
                        found.add(ANY)
                        continue
                    todo.append(t)
                    if always(s):
                        continue
                elif s.base == "brx":
                    found.add(ANY)
                    continue
                elif always(s):
                    found.add(END)
                    continue
            todo.append(i + 1)
        return frozenset(found), frozenset(stops), existing

    out = []
    for s in fences:
        prev, g0, ex0, tramp = backward(s.idx)
        nxt, _, ex1 = forward(s.idx)
        nexts, stops, ex2 = forward_all(s.idx)
        guard = None if s.pred is None else ("!" if s.pred_neg else "") + s.pred
        out.append(FenceAnchors(s.line, s.text.strip(), guard, _dead(s, prov, consts), tramp, prev, nxt,
                                (g0, stops), ex0 or ex1 or ex2, nexts))
    return FunctionAnchors(out)


def anchors(original, new, names=None) -> dict[str, FunctionAnchors]:
    """{function: FunctionAnchors} for the fences that `new` (a repair output; PTX text or parsed
    Module) inserts into `original`, for the functions in `names` (default: all of `new`).
    A function whose statements cannot be aligned with the input's is left out (its fences are
    then only counted, as without anchors)."""
    from .ptx import parse
    a = parse(original) if isinstance(original, str) else original
    b = parse(new) if isinstance(new, str) else new
    fa = {f.name: f for f in a.functions}
    out = {}
    for f in b.functions:
        if (names is not None and f.name not in names) or f.name not in fa:
            continue
        fences = inserted_fences(fa[f.name], f)
        if fences is not None:
            out[f.name] = _function_anchors(f, fences)
    return out


# ---- comparison

def check(in_cubin: Path, out_cubin: Path, *, inserted: dict[str, int] | None = None,
          removed: dict[str, int] | None = None,
          anchors: dict[str, FunctionAnchors] | None = None) -> SassPos:
    """Compare the SASS of `in_cubin` and `out_cubin`. `inserted` / `removed`, when given, are the
    expected numbers of fence pairs per function (a function left out expects 0). `anchors`
    (from `anchors()`), when given, adds the position check for its functions; for them it
    replaces the exact `inserted` count by "at most one pair per inserted fence"."""
    return compare(nvdisasm_functions(Path(in_cubin)), nvdisasm_functions(Path(out_cubin)),
                   inserted=inserted, removed=removed, anchors=anchors)


def compare(before: dict[str, list[sasslib.Insn]], after: dict[str, list[sasslib.Insn]], *,
            inserted: dict[str, int] | None = None, removed: dict[str, int] | None = None,
            anchors: dict[str, FunctionAnchors] | None = None) -> SassPos:
    res = SassPos(ok=True)
    for name in sorted(set(before) ^ set(after)):
        res.problems.append(f"{name}: only in the {'input' if name in before else 'output'} SASS")
    for name in sorted(set(before) & set(after)):
        fa = (anchors or {}).get(name)
        r = function_diff(before[name], after[name], fa)
        for key, expected in (("inserted", inserted), ("removed", removed)):
            if expected is None or (key == "inserted" and fa is not None):
                continue
            if r[key] != expected.get(name, 0):
                r["problems"].append(f"{r[key]} pairs {key}, expected {expected.get(name, 0)}")
        for p in r["chains"]:
            if p["status"] == "not-waited":
                r["problems"].append(f"inserted pair at {p['fence']}: the hand-off {p['handoff_op']} at "
                                     f"{p['handoff']} does not wait on the fence's scoreboard SB{p['fence_sb']}")
            if not p["fence_waits_membar"]:
                r["problems"].append(f"inserted pair at {p['membar']}: the FENCE at {p['fence']} does not "
                                     f"wait on the MEMBAR's scoreboard")
        res.problems += [f"{name}: {p}" for p in r["problems"]]
        res.per_function[name] = r
    res.ok = not res.problems
    return res


def tokens(insns: list[sasslib.Insn]) -> list[tuple[str, list[sasslib.Insn]]]:
    """memseq with each MEMBAR.ALL.CTA directly followed by FENCE.VIEW.ASYNC.S collapsed into one
    PAIR token: [(label, [instructions])]."""
    seq = sasslib.memseq(insns)
    out, k = [], 0
    while k < len(seq):
        if seq[k].lab == MEMBAR and k + 1 < len(seq) and seq[k + 1].lab == FENCE:
            out.append((PAIR, [seq[k].insn, seq[k + 1].insn]))
            k += 2
        else:
            out.append((seq[k].lab, [seq[k].insn]))
            k += 1
    return out


def is_soft(lab: str) -> bool:
    return lab != PAIR and lab.split(" ")[0].split(".")[0] in SOFT_ROOTS


def _gaps(toks) -> tuple[list[str], list[list[list[sasslib.Insn]]]]:
    """The labels without pairs, and the pairs in each gap (gap g sits before base label g)."""
    base, gaps = [], [[]]
    for lab, insns in toks:
        if lab == PAIR:
            gaps[-1].append(insns)
        else:
            base.append(lab)
            gaps.append([])
    return base, gaps


def _segments(toks):
    """Split the non-pair tokens at the hard ones: (hard labels in order, per segment the soft
    (label, insn) list), and each pair's gap key with its instructions."""
    hard, soft, pairs = [], [[]], []
    for lab, insns in toks:
        if lab == PAIR:
            key = (len(hard), tuple(sorted(Counter(l for l, _ in soft[-1]).items())))
            pairs.append((key, insns))
        elif is_soft(lab):
            soft[-1].append((lab, insns[0]))
        else:
            hard.append(lab)
            soft.append([])
    return hard, soft, pairs


def _fmt(insns) -> str:
    return "; ".join(f"{x.text} @{x.addr:#x}" for x in insns)


def function_diff(before: list[sasslib.Insn], after: list[sasslib.Insn],
                  fa: FunctionAnchors | None = None) -> dict:
    ta, tb = tokens(before), tokens(after)
    base_a, gaps_a = _gaps(ta)
    base_b, gaps_b = _gaps(tb)
    r = {"ops_in": len(ta), "ops_out": len(tb), "pairs_in": sum(map(len, gaps_a)),
         "pairs_out": sum(map(len, gaps_b)), "inserted": 0, "removed": 0, "same_order": base_a == base_b,
         "sass_insns": [len(before), len(after)],
         "fence_view_async": [sum(x.op.startswith("FENCE.VIEW.ASYNC") for x in v) for v in (before, after)],
         "reordered": [], "chains": [], "problems": []}
    hard_a, soft_a, pairs_a = _segments(ta)
    hard_b, soft_b, pairs_b = _segments(tb)
    aligned = hard_a == hard_b and all(Counter(l for l, _ in x) == Counter(l for l, _ in y)
                                       for x, y in zip(soft_a, soft_b))
    if not aligned:
        r["problems"].append(_describe_difference(ta, tb))
        net = r["pairs_out"] - r["pairs_in"]
        r["inserted"], r["removed"] = max(net, 0), max(-net, 0)
        if fa is not None:
            r["anchors"] = [{"line": f.line, "guard": f.guard, "status": "dead" if f.dead else "unchecked"}
                            for f in fa.fences]
        return r
    for seg, (x, y) in enumerate(zip(soft_a, soft_b)):
        if [l for l, _ in x] != [l for l, _ in y]:
            r["reordered"].append({"after_hard_op": seg, "input": _fmt(i for _, i in x),
                                   "output": _fmt(i for _, i in y)})
    count_a = Counter(k for k, _ in pairs_a)
    new_pairs = []                                       # the output's extra pairs, per gap key
    by_key = defaultdict(list)
    for k, insns in pairs_b:
        by_key[k].append(insns)
    for k, lst in by_key.items():
        extra = len(lst) - count_a.get(k, 0)
        if extra > 0:
            new_pairs += lst[len(lst) - extra:]
    r["inserted"] = len(new_pairs)
    r["removed"] = sum(max(c - len(by_key.get(k, [])), 0) for k, c in count_a.items())
    index = {id(x): k for k, x in enumerate(after)}
    by_addr = {x.addr: k for k, x in enumerate(after)}
    for membar, fence in sorted(new_pairs, key=lambda p: p[0].addr):
        r["chains"].append(chain(after, index[id(membar)], index[id(fence)], by_addr))
    if fa is not None:
        _positions(r, fa, after, new_pairs, by_addr)
    return r


# ---- the position check

UPRED_RE = re.compile(r"^!?U?P(\d+|T)$")


def _guarded(x: sasslib.Insn) -> bool:
    """Is a branch / exit conditional: an '@P' guard, or a predicate operand other than (U)PT
    (`BRA.U UP0, target` jumps only where UP0 holds; `BRA.U !UPT, ...` never)."""
    if x.text.startswith("@"):
        return not x.text.startswith(("@PT ", "@UPT "))
    first = x.text.split(None, 1)[1].split(",")[0].strip() if " " in x.text else ""
    return bool(UPRED_RE.match(first)) and first not in ("PT", "UPT")


def _sass_prev(insns: list[sasslib.Insn], k: int) -> int | None:
    """Index of the nearest anchor-class op above instruction k (address order), or None."""
    for j in range(k - 1, -1, -1):
        if sasslib.label(insns[j]) is not None and sass_class(insns[j]) is not None:
            return j
    return None


def _sass_next_all(insns: list[sasslib.Insn], k: int, by_addr: dict[int, int]) -> tuple[frozenset, int | None]:
    """The classes of the first anchor-class op on every path after instruction k (both ways at a
    conditional branch; END where a path exits first, ANY where it cannot be followed), and the
    index of the first one on the fall-through path (or None)."""
    found, first = set(), None
    todo, seen = [k + 1], set()
    while todo:
        j = todo.pop()
        if j in seen:
            continue
        if len(seen) >= 8 * WALK_LIMIT:
            found.add(ANY)
            break
        seen.add(j)
        if not 0 <= j < len(insns):
            found.add(END)
            continue
        x = insns[j]
        if sasslib.label(x) is not None and sass_class(x) is not None:
            found.add(sass_class(x))
            continue
        if x.op in ("EXIT", "RET", "RET.REL", "RET.ABS") and not _guarded(x):
            found.add(END)
            continue
        if x.op.startswith(("BRX", "JMX", "JMP", "CALL")):
            found.add(ANY)
            continue
        if x.op.startswith("BRA") and x.target is not None:
            if x.target not in by_addr:
                found.add(ANY)
                continue
            todo.append(by_addr[x.target])
            if not _guarded(x):
                continue
        todo.append(j + 1)
    j, steps = k + 1, 0                       # the fall-through path, for the report
    while 0 <= j < len(insns) and steps < WALK_LIMIT:
        steps += 1
        x = insns[j]
        if sasslib.label(x) is not None and sass_class(x) is not None:
            first = j
            break
        if x.op in ("EXIT", "RET", "RET.REL", "RET.ABS") and not _guarded(x):
            break
        if x.op.startswith("BRA") and not _guarded(x) and x.target in by_addr:
            j = by_addr[x.target]
            continue
        j += 1
    return frozenset(found), first


def _ptx_side(a: Anchor | None) -> dict | None:
    return None if a is None else {"class": a.cls, "line": a.line, "ptx": a.text[:100]}


def _positions(r, fa: FunctionAnchors, after: list[sasslib.Insn], new_pairs, by_addr) -> None:
    """Match the new pairs to the inserted fences by local context (module docstring)."""
    import networkx as nx
    index = {id(x): k for k, x in enumerate(after)}
    pairs = []
    for membar, fence in sorted(new_pairs, key=lambda p: p[0].addr):
        p = _sass_prev(after, index[id(membar)])
        nexts, n = _sass_next_all(after, index[id(fence)], by_addr)
        pairs.append({"addr": hex(membar.addr),
                      "prev": START if p is None else sass_class(after[p]),
                      "next": None if n is None else sass_class(after[n]),
                      "nexts": sorted(nexts),
                      "prev_sass": None if p is None else f"{after[p].text} @{after[p].addr:#x}",
                      "next_sass": None if n is None else f"{after[n].text} @{after[n].addr:#x}"})
    rows, groups = [], {}
    for f in fa.fences:
        row = {"line": f.line, "guard": f.guard, "trampoline": f.trampoline, "existing": f.existing,
               "prev": _ptx_side(f.prev), "next": _ptx_side(f.next)}
        rows.append(row)
        if f.dead:
            row["status"] = "dead"
            continue
        g = groups.setdefault(f.gap, {"prev": f.prev and f.prev.cls, "nexts": f.nexts(), "rows": [],
                                      "required": True})
        row["nexts"] = sorted(f.nexts())
        g["rows"].append(row)
        g["required"] = g["required"] and not f.existing
    glist = list(groups.values())
    def fits(g, p) -> bool:
        """The pair's context agrees with the gap's anchors: the same class above (or no anchor
        known above the fence), and some path after the fence and some path after the pair
        reach the same first anchor (or either side cannot be followed)."""
        if g["prev"] is not None and p["prev"] not in ALIASES.get(g["prev"], {g["prev"]}):
            return False
        theirs = set(p["nexts"])
        mine = set().union(*(ALIASES.get(c, {c}) for c in g["nexts"]))
        return ANY in mine or ANY in theirs or bool(mine & theirs)

    edges = [(gi, pj) for gi, g in enumerate(glist) for pj, p in enumerate(pairs) if fits(g, p)]

    # every gap without an input fence needs a new pair of its own
    required = {gi for gi, g in enumerate(glist) if g["required"]}
    bip = nx.Graph()
    bip.add_nodes_from(("g", gi) for gi in required)
    bip.add_nodes_from(("p", pj) for pj in range(len(pairs)))
    bip.add_edges_from((("g", gi), ("p", pj)) for gi, pj in edges if gi in required)
    matched = nx.bipartite.hopcroft_karp_matching(bip, top_nodes=[("g", gi) for gi in required])
    # every new pair must belong to some gap, at most one pair per fence
    flow = nx.DiGraph()
    flow.add_edges_from(("s", ("p", pj), {"capacity": 1}) for pj in range(len(pairs)))
    flow.add_edges_from((("p", pj), ("g", gi), {"capacity": 1}) for gi, pj in edges)
    flow.add_edges_from((("g", gi), "t", {"capacity": len(g["rows"])}) for gi, g in enumerate(glist))
    assigned = [0] * len(glist)
    stray = list(range(len(pairs)))
    if glist and pairs:
        _, fl = nx.maximum_flow(flow, "s", "t")
        stray = [pj for pj in range(len(pairs)) if sum(fl[("p", pj)].values()) == 0]
        for gi in range(len(glist)):
            assigned[gi] = sum(fl[("p", pj)].get(("g", gi), 0) for pj in range(len(pairs)))
    for gi, g in enumerate(glist):
        if gi in required and ("g", gi) not in matched:
            status, placed = "missing", 0
        else:
            status = "unanchored" if g["prev"] is None and ANY in g["nexts"] else "placed"
            placed = max(assigned[gi], 1 if gi in required else 0)
        for k, row in enumerate(g["rows"]):
            row["status"] = status if status == "missing" or k < placed else "merged"
        if status == "missing":
            near = [f"{p['addr']} ({p['prev']}, {'|'.join(p['nexts'])})" for p in pairs[:6]]
            r["problems"].append(
                f"inserted fence(s) at PTX line {', '.join(str(x['line']) for x in g['rows'])} not in place: "
                f"no new {PAIR} between {_side(g['rows'][0]['prev'], 'a block start')} and "
                f"{_side(g['rows'][0]['next'], 'a block end')} (first anchors on all paths: "
                f"{'|'.join(sorted(g['nexts']))}); new pairs (prev, nexts): "
                f"{', '.join(near) or 'none'}{' ...' if len(pairs) > 6 else ''}")
    for pj in stray:
        p = pairs[pj]
        r["problems"].append(f"new pair at {p['addr']} between {p['prev_sass'] or 'the function start'} and "
                             f"{p['next_sass'] or 'the function end'} is in the gap of no inserted fence")
    r["anchors"] = rows
    r["new_pairs"] = pairs
    r["stray"] = [pairs[pj]["addr"] for pj in stray]
    for status in ("placed", "merged", "missing", "dead", "unanchored"):
        r[status] = sum(row["status"] == status for row in rows)


def _side(x: dict | None, default: str) -> str:
    return default if x is None else f"a {x['class']} (PTX line {x['line']}: {x['ptx'][:60]})"


def _describe_difference(ta, tb) -> str:
    """The first difference of the two token sequences outside the pairs, with its instructions."""
    import difflib
    a = [(l, i) for l, i in ta if l != PAIR]
    b = [(l, i) for l, i in tb if l != PAIR]
    sm = difflib.SequenceMatcher(a=[l for l, _ in a], b=[l for l, _ in b], autojunk=False)
    diffs = [op for op in sm.get_opcodes() if op[0] != "equal"]
    if not diffs:
        return "memory/sync order differs beyond fence pairs: soft ops moved past a hard op"
    show = lambda m: "; ".join(f"{i[0].text} @{i[0].addr:#x}" for _, i in m[:6]) + (" ..." if len(m) > 6 else "")
    tag, i1, i2, j1, j2 = diffs[0]
    more = f" (+{len(diffs) - 1} more difference(s))" if len(diffs) > 1 else ""
    return (f"memory/sync order differs beyond fence pairs: from op {i1}, input has {i2 - i1} ops "
            f"[{show(a[i1:i2])}], output has {j2 - j1} [{show(b[j1:j2])}]{more}")


# ---- the scoreboard chain

def _scoreboard(insn: sasslib.Insn, first: str) -> int:
    c = insn.ctrl
    a, b = (c.wr, c.rd) if first == "wr" else (c.rd, c.wr)
    return a if a != NO_SB else b


def _waits_on(insn: sasslib.Insn, sb: int) -> bool:
    if sb in insn.ctrl.waits():
        return True
    m = DEPBAR_RE.match(insn.text)
    return bool(m) and int(m.group(1)) == sb and int(m.group(2), 0) == 0


def is_handoff(insn: sasslib.Insn) -> bool:
    return insn.op.startswith(HANDOFF_PREFIX) or bool(TC_MMA_RE.match(insn.op))


def chain(insns: list[sasslib.Insn], membar_i: int, fence_i: int, by_addr: dict[int, int]) -> dict:
    """The scoreboard chain of the pair at (membar_i, fence_i): MEMBAR -> FENCE -> hand-off."""
    membar, fence = insns[membar_i], insns[fence_i]
    m_sb = _scoreboard(membar, "rd")
    f_sb = _scoreboard(fence, "wr")
    out = {"membar": hex(membar.addr), "fence": hex(fence.addr), "fence_sb": f_sb,
           "fence_waits_membar": m_sb == NO_SB or m_sb in fence.ctrl.waits(),
           "handoff": None, "handoff_op": None, "waiter": None, "waiter_op": None}
    k, seen, steps = fence_i + 1, set(), 0
    while 0 <= k < len(insns) and k not in seen and steps < WALK_LIMIT:
        seen.add(k)
        steps += 1
        x = insns[k]
        if f_sb != NO_SB and out["waiter"] is None and _waits_on(x, f_sb):
            out["waiter"], out["waiter_op"] = hex(x.addr), x.op
        if is_handoff(x):
            out["handoff"], out["handoff_op"] = hex(x.addr), x.op
            break
        unconditional = not _guarded(x)
        if x.op in ("EXIT", "RET", "RET.REL", "RET.ABS") and unconditional:
            break
        if x.op.startswith("BRA") and unconditional and x.target is not None and x.target in by_addr:
            k = by_addr[x.target]
            continue
        k += 1
    if f_sb == NO_SB:
        out["status"] = "no-scoreboard"
    elif out["handoff"] is None:
        out["status"] = "no-handoff"
    else:
        out["status"] = "waits" if out["waiter"] is not None else "not-waited"
    return out

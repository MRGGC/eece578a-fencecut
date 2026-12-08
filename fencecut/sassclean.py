"""Clean-SASS comparison of a fence variant against its baseline (P9, `personal/p9-plan.md` Terms
"clean SASS", decision D6; manifest field `clean_sass` of hw/p9/README.md section 5).

`sasspos.function_diff` compares memory/sync tokens only. This module compares the WHOLE
instruction stream of two builds of one kernel, after taking out the proxy-fence pairs that a
fence placement is allowed to add or remove:

    pair      MEMBAR.ALL.CTA, then (with only non-memory instructions in between, as in
              sasspos.tokens) FENCE.VIEW.ASYNC.S under the same predicate: what ptxas makes of one
              `fence.proxy.async.shared::cta`. A FENCE.VIEW.ASYNC.S without its MEMBAR (ptxas's own
              fence before an mbarrier init) is not a pair and stays in the stream.
    stream    with every pair removed from both sides, the instruction streams are equal:
              opcode, modifiers, predicate and operands of every instruction, per function.
              Instruction addresses are ignored, and so are branch targets as addresses: the
              target of BRA / BRX / JMP / JMX / CALL / BSSY / WARPSYNC.COLLECTIVE / ... is rewritten to the index of the
              target instruction in the cleaned stream (a target that was a removed pair moves to
              the next kept instruction), so a branch must still go to the same instruction.
    control   stream holds AND every aligned instruction has the same scheduling control field:
              bits 105..125 of the 128-bit encoding, i.e. (hi >> 41) & 0x1FFFFF of the second
              64-bit word that `cuobjdump -sass` prints under each instruction (the layout of
              sasslib.decode_ctrl: stall[3:0], yield[4], write barrier[7:5], read barrier[10:8],
              wait mask[16:11], reuse[20:17]; all 21 bits are compared).
    diff      number of differing instructions: the cleaned streams are aligned (difflib) with
              branch targets masked; per non-equal block max(instructions on either side), plus
              every aligned branch whose target is not the instruction aligned with the other
              side's target; summed over functions (0 when stream holds). Masking first keeps an
              inserted instruction from counting every later branch as different.
    control_diff  aligned (equal-text) instruction pairs whose control field differs.

Read with `cuobjdump -sass` (parse_raw); trailing padding (NOP, BRA-to-self) is dropped as in
sasslib.parse_sass. A function present on one side only makes stream False.

    base = parse_raw(open("shipped.sass").read()); other = parse_raw(open("or.sass").read())
    compare(base, other) -> {"stream": True, "control": False, "diff": 0, "control_diff": 12,
                             "pairs": [4, 4], "functions": {...}}
"""
from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass

from . import sasslib

MEMBAR = "MEMBAR.ALL.CTA"
FENCE = "FENCE.VIEW.ASYNC.S"
CTRL_SHIFT = sasslib.CTRL_SHIFT
CTRL_MASK = sasslib.CTRL_MASK
# opcodes (root before the first '.') whose hex operands are code addresses
BRANCH_ROOTS = {"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "BSSY", "SSY", "PBK", "PCNT", "PRET",
                "BREAK", "BPT"}
BRANCH_OPS = ("WARPSYNC.COLLECTIVE",)    # WARPSYNC.COLLECTIVE Rx, <address of its fallback path>
# `MOV Rx, <code address>`: a return address that a later RET / BRX / CALL jumps to (ptxas's
# CALL.REL.NOINC / RET.REL.NODEC calling sequence); masked like a branch target when the immediate is
# a nonzero instruction address of the function, and also accepted when both values are equal (it
# may be a plain constant)
ADDR_MOV_ROOTS = ("MOV", "MOV32I")
HEX_RE = re.compile(r"(?<![\w\[.])0x([0-9a-f]+)\b")


@dataclass(frozen=True)
class RawInsn:
    addr: int
    text: str       # normalized (sasslib.normalize): predicate, opcode, operands
    op: str         # opcode with modifiers, predicate stripped
    pred: str       # '@P0', '@!PT', ... or ''
    lo: int         # first 64-bit word
    hi: int         # second 64-bit word (control field in bits 41..61)

    @property
    def control(self) -> int:
        return (self.hi >> CTRL_SHIFT) & CTRL_MASK


def _make(addr: int, text: str, lo: int, hi: int) -> RawInsn:
    toks = text.split()
    pred = toks[0] if toks and toks[0].startswith("@") and len(toks) > 1 else ""
    op = toks[1] if pred else (toks[0] if toks else "")
    return RawInsn(addr, text, op, pred, lo, hi)


def parse_raw(text: str) -> dict[str, list[RawInsn]]:
    """{function: [RawInsn]} from `cuobjdump -sass` output, trailing padding dropped."""
    funcs: dict[str, list[RawInsn]] = {}
    cur, pending = None, None
    for line in text.splitlines():
        m = sasslib.CUOBJDUMP_FUNCTION_RE.search(line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            pending = None
            continue
        if cur is None:
            continue
        m = sasslib.INSN_RE.search(line)
        if m:
            pending = (int(m.group(1), 16), sasslib.normalize(m.group(2)), int(m.group(3), 16))
            continue
        m = sasslib.HI_RE.match(line)
        if m and pending is not None:
            funcs[cur].append(_make(*pending, int(m.group(1), 16)))
            pending = None
    for name, insns in funcs.items():
        while insns and (insns[-1].op == "NOP" or sasslib.PADDING_BRANCH_RE.fullmatch(insns[-1].text)):
            insns.pop()
    return funcs


def _is_mem(x: RawInsn) -> bool:
    return x.op.startswith(sasslib.LABELLED_PREFIX) and not x.op.startswith(sasslib.NOT_MEM)


def pair_indices(insns: list[RawInsn]) -> list[tuple[int, int]]:
    """(membar index, fence index) of every proxy-fence pair."""
    out, k = [], 0
    while k < len(insns):
        x = insns[k]
        if x.op == MEMBAR:
            j = k + 1
            while j < len(insns) and not _is_mem(insns[j]):
                j += 1
            if j < len(insns) and insns[j].op == FENCE and insns[j].pred == x.pred:
                out.append((k, j))
                k = j + 1
                continue
        k += 1
    return out


def fence_pairs(funcs: dict[str, list[RawInsn]], name: str | None = None) -> int:
    """Number of proxy-fence pairs in one function, or summed over all."""
    names = [name] if name is not None else list(funcs)
    return sum(len(pair_indices(funcs[n])) for n in names if n in funcs)


def clean(insns: list[RawInsn]) -> tuple[list[str], list[int], int]:
    """(normalized texts, control fields, pairs removed) of the stream without proxy-fence pairs,
    branch targets as '@<index in the cleaned stream>'."""
    texts, targets, controls, removed = _clean(insns)
    return ([t if tg is None else t.replace(MASK, f"@{tg}") for t, tg in zip(texts, targets)], controls, removed)


MASK = "@T"


def _clean(insns: list[RawInsn], raw_out: list | None = None) -> tuple[list[str], list[int | None], list[int], int]:
    """(texts with code-address operands masked as '@T', the target index in the cleaned stream of
    each branch (None for others), control fields, pairs removed). `raw_out` receives, per kept
    instruction, the unmasked address of an ADDR_MOV_ROOTS immediate (None for others)."""
    drop = {i for p in pair_indices(insns) for i in p}
    kept = [i for i in range(len(insns)) if i not in drop]
    pos = {k: n for n, k in enumerate(kept)}
    new_index, nxt = {}, len(kept)
    for i in range(len(insns) - 1, -1, -1):        # a removed target moves to the next kept insn
        if i in pos:
            nxt = pos[i]
        new_index[insns[i].addr] = nxt
    texts, targets = [], []
    for i in kept:
        x = insns[i]
        t, tg, raw = x.text, None, None
        root = x.op.split(".")[0]
        if root in BRANCH_ROOTS or x.op.startswith(BRANCH_OPS):
            found = [int(m.group(1), 16) for m in HEX_RE.finditer(t) if int(m.group(1), 16) in new_index]
            if found:
                tg = new_index[found[-1]]
                t = HEX_RE.sub(lambda m: MASK if int(m.group(1), 16) == found[-1] else m.group(0), t)
        elif root in ADDR_MOV_ROOTS:
            found = [int(m.group(1), 16) for m in HEX_RE.finditer(t)
                     if int(m.group(1), 16) in new_index and int(m.group(1), 16) > 0]
            if len(found) == 1:
                tg, raw = new_index[found[0]], found[0]
                t = HEX_RE.sub(lambda m: MASK if int(m.group(1), 16) == found[0] else m.group(0), t)
        if raw_out is not None:
            raw_out.append(raw)
        texts.append(t)
        targets.append(tg)
    return texts, targets, [insns[i].control for i in kept], len(drop) // 2


def compare_function(base: list[RawInsn], other: list[RawInsn]) -> dict:
    """Align the cleaned streams with branch targets masked; then every aligned branch must jump
    to the instruction aligned with its counterpart's target (else it counts as differing)."""
    ra, rb = [], []
    ta, ga, ca, pa = _clean(base, ra)
    tb, gb, cb, pb = _clean(other, rb)
    sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    ops = sm.get_opcodes()
    amap = {}
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            amap.update((i1 + d, j1 + d) for d in range(i2 - i1))
    diff, control_diff, first, targets_moved = 0, 0, None, 0
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for d in range(i2 - i1):
                i, j = i1 + d, j1 + d
                if ga[i] is not None and amap.get(ga[i], -1) != gb[j] and \
                        not (ra[i] is not None and ra[i] == rb[j]):
                    diff += 1
                    targets_moved += 1
                    if first is None:
                        first = {"base": [f"{ta[i]} -> {ga[i]}"], "other": [f"{tb[j]} -> {gb[j]}"], "at": [i, j]}
                elif ca[i] != cb[j]:
                    control_diff += 1
            continue
        diff += max(i2 - i1, j2 - j1)
        if first is None:
            first = {"base": ta[i1:min(i2, i1 + 4)], "other": tb[j1:min(j2, j1 + 4)], "at": [i1, j1]}
    stream = diff == 0
    return {"stream": stream, "control": stream and control_diff == 0, "diff": diff,
            "control_diff": control_diff, "targets_moved": targets_moved, "pairs": [pa, pb],
            "insns": [len(base), len(other)], "first_difference": first}


def compare(base: dict[str, list[RawInsn]], other: dict[str, list[RawInsn]]) -> dict:
    """Stream / control comparison of two parsed SASS files (every function)."""
    funcs = {}
    only = sorted(set(base) ^ set(other))
    for name in sorted(set(base) & set(other)):
        funcs[name] = compare_function(base[name], other[name])
    stream = not only and all(f["stream"] for f in funcs.values())
    return {"stream": stream,
            "control": stream and all(f["control"] for f in funcs.values()),
            "diff": sum(f["diff"] for f in funcs.values()) + sum(len(base.get(n, other.get(n))) for n in only),
            "control_diff": sum(f["control_diff"] for f in funcs.values()),
            "pairs": [fence_pairs(base), fence_pairs(other)],
            "only_in_one": only, "functions": funcs}


def _root(text: str) -> str:
    toks = text.split()
    op = toks[1] if toks and toks[0].startswith("@") and len(toks) > 1 else (toks[0] if toks else "")
    return op.split(".")[0]


# instructions an edit itself may add: a Split trampoline's jump, a guard branch (dc*) and the
# reconvergence ptxas wraps around a divergent branch (BSSY / BSYNC, WARPSYNC)
EDIT_ROOTS = ("BRA", "BSSY", "BSYNC", "WARPSYNC")


def classify(result: dict, base: dict[str, list[RawInsn]], other: dict[str, list[RawInsn]], *,
             regs: tuple | None = None, spills: tuple | None = None, edit_roots=EDIT_ROOTS,
             edit_changes_branches: bool = False, max_lines: int = 20) -> dict:
    """The clean-SASS class of `compare`'s result (adds "class" and "detail" to it, returns it):
        clean    stream holds (pairs removed, everything else equal in order);
        local    not clean, but the register count (and spill bytes, when given) are equal and the
                 multiset of instructions (texts with code addresses masked as '@T', pairs removed)
                 equals the baseline's once the edit's own instructions are taken out: extra
                 instructions in `other` whose opcode root is in `edit_roots` (trampoline / guard
                 branches and their BSSY / BSYNC / WARPSYNC), and never-executed `@!PT` instructions
                 (ptxas's dummy `@!PT LDS RZ, [RZ]` next to a fence). Only order changed otherwise.
                 With `edit_changes_branches` (the edit split an edge or retargeted a branch: a
                 trampoline, or the dc guard), missing `edit_roots` instructions are the edit's too
                 (a branch whose sense ptxas inverted around the new block). Operand-reuse flags
                 (`.reuse`, a scheduling hint) are ignored here;
        rename   not local, but the remaining missing and extra multisets are equal once register and
                 predicate names are canonicalised (R/UR/P/UP/B numbers -> placeholders; RZ, URZ,
                 PT, UPT, immediates and masked addresses kept; a missing branch may match a
                 renamed edit branch), with the same register count and spills: only register /
                 predicate allocation changed, in at most RENAME_MAX instructions (more is unclean;
                 `detail.renamed_only` records the count either way);
        unclean  anything else (an instruction missing or changed, a predicate dropped, ...).
    `detail` lists the attributed edit instructions and the multiset difference (up to max_lines)."""
    from collections import Counter
    if result["stream"]:
        result["class"], result["detail"] = "clean", {}
        return result
    missing, extra = Counter(), Counter()
    for name in sorted(set(base) | set(other)):
        ta = Counter(t.replace(".reuse", "") for t in _clean(base.get(name, []))[0])
        tb = Counter(t.replace(".reuse", "") for t in _clean(other.get(name, []))[0])
        for t, n in (ta - tb).items():
            missing[(name, t)] += n
        for t, n in (tb - ta).items():
            extra[(name, t)] += n
    attributed = Counter({k: n for k, n in extra.items()
                          if _root(k[1]) in edit_roots or k[1].startswith("@!PT ")})
    rest_extra = extra - attributed
    attributed_missing = Counter()
    if edit_changes_branches:
        attributed_missing = Counter({k: n for k, n in missing.items() if _root(k[1]) in edit_roots})
        missing = missing - attributed_missing
    same_regs = regs is None or regs[0] == regs[1]
    same_spills = spills is None or spills[0] == spills[1]
    local = same_regs and same_spills and not missing and not rest_extra
    def canon(c: Counter) -> Counter:
        out = Counter()
        for (name, t), n in c.items():
            out[(name, canonical_names(t))] += n
        return out

    # every remaining extra is a renamed missing instruction; a missing instruction left over may be
    # matched by a renamed branch the edit attribution took (`@!P2 BRA` -> `@!P0 BRA`)
    cm, ce = canon(missing), canon(rest_extra)
    rename = (not local and same_regs and same_spills and bool(missing or rest_extra)
              and not (ce - cm) and not ((cm - ce) - canon(attributed)))
    renamed = sum(missing.values()) if rename else None
    if rename and renamed > RENAME_MAX:
        rename = False
    several = len({name for c in (missing, extra) for name, _ in c}) > 1
    fmt = lambda c: [f"{n}x {t}" + (f"  [{name[:40]}]" if several else "")
                     for (name, t), n in sorted(c.items(), key=lambda x: (-x[1], x[0]))][:max_lines]
    result["class"] = "local" if local else "rename" if rename else "unclean"
    result["detail"] = {"edit_instructions": fmt(attributed),
                        **({"edit_replaced": fmt(attributed_missing)} if attributed_missing else {}),
                        **({"renamed_only": renamed, "rename_max": RENAME_MAX} if renamed is not None else {}),
                        "missing": fmt(missing),
                        "extra": fmt(rest_extra), "regs": list(regs) if regs else None,
                        "spills": [list(x) if isinstance(x, (list, tuple)) else x for x in spills] if spills else None}
    return result


# a variant is `rename` only if at most this many baseline instructions differ from it by names only
RENAME_MAX = 16

NAME_RES = [(re.compile(r"\bUR\d+\b"), "UR#"), (re.compile(r"\bUP\d\b"), "UP#"),
             (re.compile(r"\bR\d+\b"), "R#"), (re.compile(r"\bP\d\b"), "P#"), (re.compile(r"\bB\d+\b"), "B#")]


def canonical_names(text: str) -> str:
    """Register / predicate / barrier-register numbers replaced by placeholders (RZ, URZ, PT, UPT kept)."""
    for rx, sub in NAME_RES:
        text = rx.sub(sub, text)
    return text


def digest(funcs: dict[str, list[RawInsn]]) -> str:
    """sha256 of the code: function names and every instruction's text and both encoding words
    (independent of the cubin's line table and of cuobjdump's header lines)."""
    h = hashlib.sha256()
    for name in sorted(funcs):
        h.update(f"F {name}\n".encode())
        for x in funcs[name]:
            h.update(f"{x.addr:x} {x.text} {x.lo:016x} {x.hi:016x}\n".encode())
    return h.hexdigest()

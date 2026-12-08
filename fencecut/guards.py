"""Which threads run each block: guards for P4's static edge weights (P2 step 11, plan §B5).

c(e) = 10^depth x (warps that run e); this module estimates the second factor. It is a weight, not
a correctness input: a wrong class only mis-weights an edge, and every doubt resolves to 'all'.

Thread sets. A thread set is a bitmask over the threads 0..n-1 of the CTA (tid.x), n = ntid from
the kernel's .reqntid or .maxntid (`ntid_of`); 1024 if unknown (then subset sizes are not
reported). A 2-D or 3-D CTA is not modelled (every guard is 'all').

Thread-identity values. A flow-insensitive pass evaluates, for every thread, the registers computed
from %tid.x, %laneid, %warpid (taken as tid.x / 32) and immediates by mov, cvt, add, sub, mul.lo,
div, rem, and, or, xor, not, shl, shr, min, max, selp and shfl.sync.idx (CUTLASS's broadcast of the
warp index and warp-group index), and the predicates that setp, and/or/xor/not/mov.pred and
elect.sync compute from them. Registers are scope-keyed (classify.Registers.key). A register has a
per-thread value only if all its definitions sit in one basic block; inside that block they are
evaluated in order, so CUTLASS's elect_one_sync (`mov %r, 0` then `@%px mov %r, 1` in an inline-asm
scope) is a per-thread select.

elect.sync keeps one lane per warp: the lowest lane of the set it is and-ed with (an `elect` flag on
the set, applied when the set is used; alone, lane 0). An unknown predicate counts as every thread
in and.pred, and the result is then an upper bound (`exact` False): it is never negated, and or, xor
and not of an upper bound or an unknown predicate are unknown.

Block guards. A block whose only forward entry edge (every other incoming edge is a back edge from a
block it dominates) is one side of a conditional branch on a known predicate runs only on that
side's threads, and so does every block it dominates. A join reached from both sides keeps the
guard of the branch block.

Classes, from the thread set: 'one_thread', 'one_warp' (threads of one warp), 'warp_subset' (several
warps, not all) and 'all' (every warp has a thread in the set, nothing is known, or the set is empty
under the declared ntid). So elect.sync run by every warp is 'all': every warp issues the
instruction. `warps` counts the warps that issue it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .cfg import CFG, EXIT, TERMINATORS, Succ, build_cfg
from .classify import IMMEDIATE, NO_DESTINATION, Classified, immediate_value
from .ptx import Function, Module, Stmt, blank_comments

WARP = 32
MAX_THREADS = 1024
NTID_RE = re.compile(r"\.(reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?")
TYPE_RE = re.compile(r"^[usbf](8|16|32|64)$")
CMP = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b,
       "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
       "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b,
       "lo": lambda a, b: a < b, "ls": lambda a, b: a <= b,
       "hi": lambda a, b: a > b, "hs": lambda a, b: a >= b}
ARITH = {"add", "sub", "mul", "div", "rem", "and", "or", "xor", "shl", "shr", "min", "max"}
EVALUATED = ARITH | {"mov", "cvt", "not", "setp", "selp", "shfl", "elect"}


@dataclass(frozen=True)
class Guard:
    threads: str              # 'one_thread', 'one_warp', 'warp_subset' or 'all'
    warps: int | None         # warps that run it: 1 for one_thread/one_warp; k for warp_subset when
                              # ntid is known; None for 'all' or a subset of unknown size
    why: str = ""             # the predicates' defining instructions, as 'pred (line N: text)'
    nthreads: int | None = None   # threads that run it (an upper bound), when ntid is known


ALL = Guard("all", None)


@dataclass(frozen=True)
class Threads:
    """The value of a predicate as a set of threads."""
    mask: int                 # bit t: the predicate is true in thread t
    elect: bool = False       # elect.sync then keeps the lowest lane of each warp
    exact: bool = True        # False: `mask` is an upper bound


def ntid_of(mod: Module, func: Function) -> int | None:
    """Threads per CTA from the function's .reqntid (preferred) or .maxntid; None if neither is
    given or the CTA is not 1-D."""
    head = blank_comments(mod.text[mod.text.rfind(func.name, 0, func.body_start):func.body_start])
    found = {m.group(1): m for m in NTID_RE.finditer(head)}
    m = found.get("reqntid") or found.get("maxntid")
    if m is None or int(m.group(3) or 1) * int(m.group(4) or 1) != 1:
        return None
    return int(m.group(2))


class Analysis:
    """Thread-identity values and guards of one function. `blocks`: block id -> Guard."""

    def __init__(self, cfg: CFG, classified: Classified, ntid: int | None = None):
        self.cfg, self.c, self.ntid = cfg, classified, ntid
        self.n = ntid or MAX_THREADS
        self.full = (1 << self.n) - 1
        self.special = {"%tid.x": tuple(range(self.n)),
                        "%laneid": tuple(t % WARP for t in range(self.n)),
                        "%warpid": tuple(t // WARP for t in range(self.n)),
                        "%ntid.x": ntid}
        if ntid is not None:                   # a 1-D CTA
            self.special.update({"%tid.y": 0, "%tid.z": 0})
        self.single = self._single_block_registers()
        self.value: dict[str, object] = {}     # register key -> value at the end of its block
        self.at: dict[int, tuple] = {}         # predicated instr -> (Threads | None, why)
        for _ in range(20):                    # to a fixed point: values only become known
            new = {}
            for b in cfg.blocks:
                new.update(self._run(b, record=False))
            if new == self.value:
                break
            self.value = new
        self.origin: dict[str, Stmt] = {}      # register key -> its latest definition
        for b in cfg.blocks:
            self._run(b, record=True)
        self.sets = self._block_sets()         # block id -> (Threads | None, [why])
        self.blocks = {b.id: self._classify(*self.sets.get(b.id, (None, []))) for b in cfg.blocks}

    def instr(self, k: int) -> Guard:
        """Guard of instruction k: its block's guard and its own predicate (Triton's `@%p`)."""
        threads, why = self.sets.get(self.cfg.block_of[k], (None, []))
        if k in self.at:
            own, own_why = self.at[k]
            threads, why = self._and(threads or Threads(self.full), own), why + [own_why]
        return self._classify(threads, why)

    def edge(self, b: int, s: Succ) -> Guard:
        """Guard of the CFG edge b -> s.dst: b's guard and the branch side the edge takes."""
        return self._classify(*self._meet(*self.sets.get(b, (None, [])), b, s))

    # ---- values

    def _single_block_registers(self) -> set[str]:
        blocks: dict[str, set[int]] = {}
        for i, s in enumerate(self.cfg.instrs):
            for key in self._dests(s):
                if key is not None:
                    blocks.setdefault(key, set()).add(self.cfg.block_of[i])
        return {key for key, bs in blocks.items() if len(bs) == 1}

    def _dests(self, s: Stmt) -> list[str | None]:
        """Keys of the registers `s` writes, one per name of its first operand ('%rx|%px' gives
        two); None for '_' and for names that are not registers."""
        if s.base in NO_DESTINATION or not s.operands:
            return []
        names = re.split(r"[|,]", s.operands[0].strip().strip("{}"))
        return [self.c.prov.key(n.strip(), s.scope) for n in names]

    def _run(self, b, record: bool) -> dict:
        """Evaluate block b in order. Returns the end-of-block values of its single-block registers;
        with `record`, also fills `at` and `origin`."""
        env: dict = {}
        for i in range(b.first, b.last + 1):
            s = self.cfg.instrs[i]
            guard = None
            if s.pred is not None:
                guard = self._as_threads(
                    self._get(("!" if s.pred_neg else "") + s.pred, s.scope, env))
                if record:
                    self.at[i] = (guard, self._why(s.pred, s.pred_neg, s.scope))
            keys = self._dests(s)
            if not keys:
                continue
            values = self._eval(s, env) if s.base in EVALUATED else []
            values = (values + [None] * len(keys))[:len(keys)]
            for key, v in zip(keys, values):
                if key is None:
                    continue
                if s.pred is not None:
                    v = self._select(guard, v, env[key] if key in env else self.value.get(key))
                env[key] = v
                if record:
                    self.origin[key] = s
        return {k: v for k, v in env.items() if k in self.single and v is not None}

    def _get(self, text: str, scope: int, env: dict):
        """Value of an operand: an int, a tuple (one int per thread), Threads, or None (unknown)."""
        text = text.strip()
        if text.startswith("!"):
            return self._not(self._as_threads(self._get(text[1:], scope, env)))
        if IMMEDIATE.match(text):
            return immediate_value(text)
        if text in self.special:
            return self.special[text]
        key = self.c.prov.key(text, scope)
        if key is None:
            return None
        if key in env:
            return env[key]
        if key in self.single:
            return self.value.get(key)
        return self.c.prov.consts.get(key)     # every definition moves the same immediate

    def _eval(self, s: Stmt, env: dict) -> list:
        """Values of the destinations of `s`, in the order of `_dests`."""
        parts = s.op.split(".")
        ops = [self._get(o, s.scope, env) for o in s.operands[1:]]
        types = [p for p in parts[1:] if TYPE_RE.match(p)]
        width = int(types[-1][1:]) if types else 32
        signed = bool(types) and types[-1][0] == "s"
        if not ops or any(t.startswith("f") for t in types):
            return []
        if s.base == "elect":
            return [None, Threads(self.full, elect=True)]
        if s.base == "setp" and len(ops) >= 2:
            return self._setp(parts, ops, width, signed)
        if "pred" in parts:
            return [self._pred_op(s.base, [self._as_threads(v) for v in ops])]
        if s.base == "selp" and len(ops) == 3:
            return [self._select(self._as_threads(ops[2]),
                                 self._norm(ops[0], width), self._norm(ops[1], width))]
        if s.base == "shfl" and "idx" in parts and len(ops) >= 2:
            return [self._shuffle(ops[0], ops[1])]
        if s.base == "mov" and len(ops) == 1:
            return [self._norm(ops[0], width)]
        if s.base == "cvt" and len(types) == 2:
            v = self._norm(ops[0], int(types[1][1:]), types[1][0] == "s")
            return [self._norm(v, width)]
        if s.base == "not" and len(ops) == 1:
            return [self._map(lambda x: ~x & ((1 << width) - 1), ops[0])]
        if s.base in ARITH and len(ops) == 2 and not {"wide", "hi"} & set(parts):
            return [self._arith(s.base, ops, width, signed)]
        return []

    def _setp(self, parts: list[str], ops: list, width: int, signed: bool) -> list:
        """setp.cmp[.boolop].type p[|q], a, b[, c]."""
        cmp = CMP.get(parts[1])
        a, b = ops[0], ops[1]
        if cmp is None or not isinstance(a, tuple) and not isinstance(b, tuple):
            return []                          # uniform or unknown: not a thread test
        values = self._map(lambda x, y: int(cmp(self._signed(x, width, signed),
                                                self._signed(y, width, signed))), a, b)
        if values is None:
            return []
        p = Threads(self._mask(values))
        q = Threads(self.full & ~p.mask)
        boolop = parts[2] if len(parts) > 3 and parts[2] in ("and", "or", "xor") else None
        if boolop and len(ops) >= 3:
            c = self._as_threads(ops[2])
            p, q = self._pred_op(boolop, [p, c]), self._pred_op(boolop, [q, c])
        return [p, q]

    def _shuffle(self, a, lane):
        """shfl.sync.idx: every thread reads `a` from lane `lane` of its warp."""
        if not isinstance(lane, int) or a is None or isinstance(a, Threads):
            return None
        if isinstance(a, int):
            return a
        src = [t - t % WARP + lane % WARP for t in range(self.n)]
        return None if max(src) >= self.n else tuple(a[i] for i in src)

    def _arith(self, base: str, ops: list, width: int, signed: bool):
        bits = (1 << width) - 1

        def f(x: int, y: int) -> int:
            sx, sy = self._signed(x, width, signed), self._signed(y, width, signed)
            if base in ("div", "rem"):
                q = abs(sx) // abs(sy) * (-1 if (sx < 0) != (sy < 0) else 1)
                r = q if base == "div" else sx - q * sy
            elif base == "shl":
                r = x << (y & bits) if (y & bits) < width else 0
            elif base == "shr":
                r = sx >> min(y & bits, width)
            elif base in ("min", "max"):
                r = (min if base == "min" else max)(sx, sy)
            else:
                r = {"add": sx + sy, "sub": sx - sy, "mul": sx * sy,
                     "and": x & y, "or": x | y, "xor": x ^ y}[base]
            return r & bits
        return self._map(f, self._norm(ops[0], width), self._norm(ops[1], width))

    def _map(self, f, *args):
        """f applied thread by thread (ints broadcast); None if an argument is unknown."""
        if any(a is None or isinstance(a, Threads) for a in args):
            return None
        try:
            if not any(isinstance(a, tuple) for a in args):
                return f(*args)
            return tuple(f(*(a[t] if isinstance(a, tuple) else a for a in args))
                         for t in range(self.n))
        except (ZeroDivisionError, TypeError):
            return None

    def _norm(self, v, width: int, signed: bool = False):
        """v truncated to `width` bits, sign-extended to 64 bits if `signed` (cvt from .sN)."""
        return self._map(lambda x: self._signed(x, width, signed) & ((1 << 64) - 1)
                         if signed else x & ((1 << width) - 1), v)

    @staticmethod
    def _signed(x: int, width: int, signed: bool) -> int:
        x &= (1 << width) - 1
        return x - (1 << width) if signed and x >> (width - 1) else x

    @staticmethod
    def _mask(values: tuple) -> int:
        return int("".join("1" if v else "0" for v in reversed(values)), 2)

    # ---- thread sets

    def _as_threads(self, v):
        if isinstance(v, Threads) or v is None:
            return v
        if isinstance(v, int):                 # mov.pred %p, 1
            return Threads(self.full if v else 0)
        return None

    def _bits(self, t: Threads) -> int:
        """The set's mask, with elect applied: the lowest set lane of each warp."""
        if not t.elect:
            return t.mask
        out = 0
        for w in range(0, self.n, WARP):
            lanes = (t.mask >> w) & 0xFFFFFFFF
            out |= (lanes & -lanes) << w
        return out

    def _and(self, a, b):
        if a is None or b is None:
            known = a or b
            return None if known is None else replace(known, exact=False)
        return Threads(a.mask & b.mask, a.elect or b.elect, a.exact and b.exact)

    def _not(self, a):
        return None if a is None or not a.exact else Threads(self.full & ~self._bits(a))

    def _pred_op(self, base: str, ops: list):
        if base == "and" and len(ops) == 2:
            return self._and(*ops)
        if base == "not" and len(ops) == 1:
            return self._not(ops[0])
        if base == "mov" and len(ops) == 1:
            return ops[0]
        if base in ("or", "xor") and len(ops) == 2 and None not in ops:
            a, b = ops
            if base == "or":
                return Threads(self._bits(a) | self._bits(b), exact=a.exact and b.exact)
            if a.exact and b.exact:
                return Threads(self._bits(a) ^ self._bits(b))
        return None

    def _select(self, guard, new, old):
        """`@guard` def: new where guard holds, old elsewhere (selp, predicated mov)."""
        if new == old:
            return new
        if guard is None or not guard.exact or new is None or old is None:
            return None
        bits = self._bits(guard)
        if isinstance(new, Threads) and isinstance(old, Threads):
            return Threads((bits & self._bits(new)) | (self.full & ~bits & self._bits(old)),
                           exact=new.exact and old.exact)
        tid = self.special["%tid.x"]
        return self._map(lambda x, y, t: x if bits >> t & 1 else y, new, old, tid)

    # ---- guards

    def _why(self, pred: str, neg: bool, scope: int) -> str:
        d = self.origin.get(self.c.prov.key(pred, scope) or "")
        where = f" (line {d.line}: {' '.join(d.text.split())})" if d is not None else ""
        return f"{'!' if neg else ''}{pred}{where}"

    def _block_sets(self) -> dict[int, tuple]:
        """Block id -> (thread set or None, whys), down the dominator tree from block 0."""
        cfg = self.cfg
        if not cfg.blocks:
            return {}
        idom = cfg.idom()
        children: dict[int, list[int]] = {}
        for b, d in idom.items():
            children.setdefault(d, []).append(b)
        incoming: dict[int, list] = {}
        for b, s in cfg.edges():
            if s.dst != EXIT and (b == 0 or b in idom):
                incoming.setdefault(s.dst, []).append((b, s))
        sets = {0: (None, [])}
        work = [0]
        while work:
            parent = work.pop()
            for b in children.get(parent, []):
                threads, why = sets[parent]
                forward = [(p, s) for p, s in incoming.get(b, []) if not cfg.dominates(b, p)]
                if len(forward) == 1:          # b's only entry (other than back edges)
                    threads, why = self._meet(threads, why, *forward[0])
                sets[b] = (threads, why)
                work.append(b)
        return sets

    def _meet(self, threads, why: list[str], b: int, s: Succ) -> tuple:
        """(threads, why) and the side of block b's conditional terminator that edge s takes."""
        last = self.cfg.blocks[b].last
        term = self.cfg.instrs[last]
        if term.base not in TERMINATORS or term.pred is None or last not in self.at:
            return threads, why
        taken, _ = self.at[last]
        fall = s.via == "fall"
        side = self._not(taken) if fall else taken
        if side is None or self._bits(side) == self.full:
            return threads, why
        return (self._and(threads or Threads(self.full), side),
                why + [self._why(term.pred, term.pred_neg != fall, term.scope)])

    def _classify(self, threads, why: list[str]) -> Guard:
        if threads is None:
            return ALL
        bits = self._bits(threads)
        count = bin(bits).count("1")
        warps = sum(1 for w in range(0, self.n, WARP) if (bits >> w) & 0xFFFFFFFF)
        known = self.ntid is not None
        text = "; ".join(why)
        if count == 0:
            return Guard("all", None, f"empty: {text}")
        nthreads = count if known else None
        if warps == -(-self.n // WARP):
            return Guard("all", None, text, nthreads)
        if count == 1:
            return Guard("one_thread", 1, text, 1)
        if warps == 1:
            return Guard("one_warp", 1, text, nthreads)
        return Guard("warp_subset", warps if known else None, text, nthreads)


_last: list = []      # [cfg, classified, ntid, Analysis] of the latest call


def analyse(cfg: CFG, classified: Classified, ntid: int | None = None) -> Analysis:
    """The Analysis of (cfg, classified, ntid); the latest one is cached."""
    if not (_last and _last[0] is cfg and _last[1] is classified and _last[2] == ntid):
        _last[:] = [cfg, classified, ntid, Analysis(cfg, classified, ntid)]
    return _last[3]


def guards(cfg: CFG, classified: Classified, ntid: int | None = None) -> dict[int, Guard]:
    """Block id -> Guard. Pass ntid (`ntid_of`) for subset sizes."""
    return analyse(cfg, classified, ntid).blocks


def instr_guard(classified: Classified, k: int, cfg: CFG | None = None,
                ntid: int | None = None) -> Guard:
    """Guard of instruction k: its block's guard and its own predicate. Without `cfg`, reuses the
    latest analysis of `classified`, or builds its CFG."""
    if cfg is None:
        if _last and _last[1] is classified:
            return _last[3].instr(k)
        cfg = build_cfg(classified.func, classified.instrs, classified.events)
    return analyse(cfg, classified, ntid).instr(k)

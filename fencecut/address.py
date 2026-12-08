"""Shared-memory address abstraction (P2 step 10, `personal/p2-plan.md`): buffer tags and mbarrier keys.

Each register gets an abstract value, the union over all its definitions (flow-insensitive, like
`classify.provenance`; registers are resolved through the `{ }` scope chain):
    num   an integer that is not a shared address (immediates, special registers, kernel
          parameters, values loaded from param/global/const memory), with a set of possible values
    ptr   base + offset, where base is a .shared symbol or DYNAMIC (every `.extern .shared` array
          starts at the same address), in one of four forms:
              shared   a shared-window address (what `mov %r, sym` gives)
              generic  the generic address of it (after cvta.shared)
              field    (address >> 4), the start-address field of an MMA descriptor; offsets are
                       counted in 16-byte units
              desc     a value whose bits 0-13 are such a field and whose other bits are unknown
    top   anything
Offsets are a finite set (at most CAP values), a strided interval, or None (unknown).

Transfer functions: mov (symbol, register, immediate, {lo, hi} packing); cvta to and from shared;
cvt; add/sub/mad with a num; mul/shl/shr/and/or/xor/rem/div/min/max/bfe/selp on nums; mapa (keeps
base and offsets, marks remote); shfl (another lane's copy of the same register); `>> 4`, `bfe 4`,
`& 0x3FFF` and `| high bits` on addresses (descriptors). Any other operation gives num if all its
inputs are nums, else top. A register whose offsets keep changing is widened to unknown offsets.

Assumptions, stated in the reports:
  - provenance: arithmetic on a pointer into one .shared object stays inside that object, so two
    different objects never alias (as LLVM's alias analysis assumes);
  - a value loaded from param/global/const memory is not a shared address (classify assumes the same);
  - a shared address is below 256 KB (so `addr >> 4` fits the 14-bit descriptor field) and an
    added descriptor offset does not carry out of the field.
"""
from __future__ import annotations

import math
import re
import weakref
from dataclasses import dataclass

from .classify import (IMMEDIATE, NO_DESTINATION, SPACES, TOKEN, Classified, destinations,
                       immediate_value, memory_operand)
from .ptx import Module, Stmt

DYNAMIC = "<dynamic>"          # the base of every .extern .shared array
CAP = 64                       # most values in a finite offset set
WIDEN = 8                      # changes to one register before its offsets are widened to unknown
ROUNDS = 200                   # fixed-point rounds before everything still moving becomes top
PTR_LIMIT = 1 << 31            # pointer offsets outside +-PTR_LIMIT become unknown
NUM_LIMIT = 1 << 64
FIELD_MASK = 0x3FFF            # the 14-bit start-address field of a descriptor
SPECIAL = {"%tid": (0, 1023), "%ntid": (1, 1024), "%laneid": (0, 31), "%cluster_ctarank": (0, 15)}


# ---- offset sets

@dataclass(frozen=True, slots=True)
class Offsets:
    """Every lo + i*stride in [lo, hi] (stride 0: just lo), or exactly `values` when it is set."""
    lo: int
    hi: int
    stride: int = 0
    values: frozenset | None = None

    def __contains__(self, x: int) -> bool:
        if self.values is not None:
            return x in self.values
        if not self.lo <= x <= self.hi:
            return False
        return x == self.lo if self.stride == 0 else (x - self.lo) % self.stride == 0

    @property
    def finite(self) -> bool:
        return self.values is not None


def offsets_of(values, limit: int = NUM_LIMIT) -> Offsets | None:
    """The offset set holding exactly `values`: a strided interval past CAP values, None past `limit`."""
    values = frozenset(values)
    lo, hi = min(values), max(values)
    if lo < -limit or hi > limit:
        return None
    stride = math.gcd(*(v - lo for v in values))
    return Offsets(lo, hi, stride, values if len(values) <= CAP else None)


def interval(lo: int, hi: int, stride: int = 1, limit: int = NUM_LIMIT) -> Offsets | None:
    if lo < -limit or hi > limit:
        return None
    if lo == hi:
        return Offsets(lo, lo, 0, frozenset({lo}))
    if (hi - lo) // max(stride, 1) < CAP:
        return offsets_of(range(lo, hi + 1, stride), limit)
    return Offsets(lo, hi, stride)


def join_offsets(a: Offsets | None, b: Offsets | None) -> Offsets | None:
    if a is None or b is None:
        return None
    if a.finite and b.finite:
        return offsets_of(a.values | b.values)
    return Offsets(min(a.lo, b.lo), max(a.hi, b.hi), math.gcd(a.stride, b.stride, a.lo - b.lo))


def add_offsets(a: Offsets | None, b: Offsets | None, limit: int = NUM_LIMIT) -> Offsets | None:
    if a is None or b is None:
        return None
    if a.finite and b.finite and len(a.values) * len(b.values) <= CAP * CAP:
        return offsets_of({x + y for x in a.values for y in b.values}, limit)
    if a.lo + b.lo < -limit or a.hi + b.hi > limit:
        return None
    return Offsets(a.lo + b.lo, a.hi + b.hi, math.gcd(a.stride, b.stride))


def scale_offsets(a: Offsets | None, c: int, limit: int = NUM_LIMIT) -> Offsets | None:
    if a is None:
        return None
    if a.finite:
        return offsets_of({v * c for v in a.values}, limit)
    lo, hi = sorted((a.lo * c, a.hi * c))
    return None if lo < -limit or hi > limit else Offsets(lo, hi, a.stride * abs(c))


def _map(a: Offsets | None, f) -> Offsets | None:
    """f applied to each value of a finite set; None otherwise."""
    return offsets_of({f(v) for v in a.values}) if a is not None and a.finite else None


def _nonneg(a: Offsets | None) -> bool:
    return a is not None and a.lo >= 0


def _single(a: Offsets | None) -> int | None:
    return next(iter(a.values)) if a is not None and a.finite and len(a.values) == 1 else None


# ---- abstract values

@dataclass(frozen=True, slots=True)
class Val:
    kind: str                       # 'num', 'ptr' or 'top'
    off: Offsets | None = None      # num: its values; ptr: offsets from base (16-byte units for field/desc)
    base: str | None = None         # ptr: a .shared symbol or DYNAMIC
    form: str = ""                  # ptr: 'shared', 'generic', 'field' or 'desc'
    remote: bool = False            # ptr: came through mapa (may name another CTA's shared memory)


TOP = Val("top")
NUM = Val("num")                    # an integer, values unknown


def num(off: Offsets | None) -> Val:
    return Val("num", off)


def ptr(base: str, off: Offsets | None, form: str = "shared", remote: bool = False) -> Val:
    if off is not None and (off.lo < -PTR_LIMIT or off.hi > PTR_LIMIT):
        off = None
    return Val("ptr", off, base, form, remote)


def join(a: Val | None, b: Val | None) -> Val | None:
    if a is None or b is None:
        return a if b is None else b
    if a.kind == "num" and b.kind == "num":
        return num(join_offsets(a.off, b.off))
    if a.kind == "ptr" and b.kind == "ptr" and (a.base, a.form) == (b.base, b.form):
        return ptr(a.base, join_offsets(a.off, b.off), a.form, a.remote or b.remote)
    return TOP


def _with_off(v: Val, off: Offsets | None) -> Val:
    return num(off) if v.kind == "num" else ptr(v.base, off, v.form, v.remote)


# ---- the public view of an address

@dataclass(frozen=True)
class Addr:
    """A shared-memory address: `base` + one of `offsets` bytes. base None: unknown (may be anywhere);
    offsets None: anywhere inside base."""
    base: str | None
    offsets: Offsets | None = None
    remote: bool = False

    @property
    def known(self) -> bool:
        return self.base is not None


UNKNOWN = Addr(None)


@dataclass(frozen=True)
class Region:
    addr: Addr
    size: int | None                # bytes from each offset; None: unknown (up to the end of base)


def may_alias(a: Addr | None, b: Addr | None, size_a: int | None = None, size_b: int | None = None) -> bool:
    """Can [a, a+size_a) and [b, b+size_b) overlap? Sound: an unknown base aliases everything,
    different bases never alias, the same base aliases unless the byte ranges are provably disjoint.
    A size of None means unknown (unbounded). Remote addresses are compared by offset as well: an
    access to another CTA's copy can only overlap the same offsets."""
    if a is None or b is None or a.base is None or b.base is None:
        return True
    if a.base != b.base:
        return False
    oa, ob = a.offsets, b.offsets
    if oa is None or ob is None:
        return True
    if size_b is not None and oa.lo >= ob.hi + size_b or size_a is not None and ob.lo >= oa.hi + size_a:
        return False                    # the ranges are disjoint
    if size_a is None or size_b is None:
        return True
    if oa.finite and ob.finite and len(oa.values) * len(ob.values) <= CAP * CAP:
        return any(-size_b < y - x < size_a for x in oa.values for y in ob.values)
    # y - x is congruent to ob.lo - oa.lo modulo g; is any such value in (-size_b, size_a)?
    g = math.gcd(oa.stride, ob.stride)
    r = ob.lo - oa.lo
    if g == 0:
        return -size_b < r < size_a
    first = -size_b + 1 + (r - (-size_b + 1)) % g
    return first < size_a


# ---- shared symbols

@dataclass(frozen=True)
class Symbol:
    base: str                       # its own name, or DYNAMIC for an .extern array
    align: int
    size: int | None                # bytes; None for an unsized (dynamic) array


DECLARATION = re.compile(r"^[ \t]*((?:\.(?:extern|visible|weak)\s+)*)\.shared\s+([^;\n]*?)"
                         r"([A-Za-z_$][\w$]*)\s*((?:\[\s*\d*\s*\])*)\s*(?:=[^;]*)?;", re.M)
TYPE_BITS = re.compile(r"\.[bsuf](\d+)\b")


def shared_symbols(text: str) -> dict[str, Symbol]:
    """Every .shared variable declared in `text` (module scope or inside a function)."""
    symbols = {}
    for m in DECLARATION.finditer(text):
        qualifiers, name, dims = m.group(2), m.group(3), m.group(4)
        align = int(a.group(1)) if (a := re.search(r"\.align\s+(\d+)", qualifiers)) else 0
        bits = int(t.group(1)) if (t := TYPE_BITS.search(qualifiers)) else 8
        vector = int(v.group(1)) if (v := re.search(r"\.v(\d)\b", qualifiers)) else 1
        counts = re.findall(r"\[\s*(\d*)\s*\]", dims)
        unsized = "extern" in m.group(1) or "" in counts
        size = None if unsized else bits // 8 * vector * math.prod(int(n) for n in counts)
        symbols[name] = Symbol(DYNAMIC if unsized else name, align or max(bits // 8 * vector, 1), size)
    return symbols


# ---- per-instruction helpers

def _width(parts: list[str]) -> int:
    """Bit width of an opcode's type suffix (the last .b32/.u64/... part); 32 if there is none."""
    for p in reversed(parts):
        if m := re.fullmatch(r"[bsuf](\d+)", p):
            return int(m.group(1))
    return 32


def _imm(text: str, width: int) -> int:
    """An immediate as a signed `width`-bit value."""
    v = immediate_value(text)
    return v - (1 << width) if (1 << (width - 1)) <= v < (1 << width) else v


def _space(parts: list[str]) -> str | None:
    """The state space named in an opcode ('shared', 'shared::cta', 'global', ...), None if generic."""
    return next((p for p in parts[1:] if p in SPACES or p.split("::")[0] in SPACES and "::" in p), None)


def access_size(s: Stmt, an: "Addresses | None" = None) -> int | None:
    """Bytes a thread's access touches at its shared address: from the type and vector width of
    ld/st/atom/red, 16 for an m8n8 ldmatrix/stmatrix row, the cp-size of cp.async, the size operand
    of a non-tensor bulk copy when it is constant (an immediate, or a register `an` can bound), 8 for
    an mbarrier, 4 for tcgen05.alloc's slot. None if unknown (tensor copies, MMA operands)."""
    parts = s.op.split(".")
    if s.base in ("ld", "st", "atom", "red", "ldu"):
        bits = _width(parts) if any(re.fullmatch(r"[bsuf]\d+", p) for p in parts) else None
        if bits is None:
            bits = 32 if any(p in ("f16x2", "bf16x2") for p in parts) else None
        vector = next((int(p[1:]) for p in parts if re.fullmatch(r"v\d", p)), 1)
        return None if bits is None else max(bits // 8, 1) * vector
    if s.base in ("ldmatrix", "stmatrix"):
        return 16 if "m8n8" in parts else None
    if s.base == "mbarrier" or s.op.startswith("cp.async.mbarrier") or s.op.startswith("tcgen05.commit"):
        return 8
    if s.op.startswith("tcgen05.alloc"):
        return 4
    if s.op.startswith("clusterlaunchcontrol"):
        return 16
    if s.base == "cp" and "bulk" not in parts and len(s.operands) > 2:
        return immediate_value(s.operands[2]) if IMMEDIATE.match(s.operands[2].strip()) else None
    if s.base == "cp" and "bulk" in parts and "tensor" not in parts and len(s.operands) > 2:
        size = s.operands[2].strip()
        if IMMEDIATE.match(size):
            return immediate_value(size)
        if an is not None:
            v = an.value(size, s.scope)
            if v is not None and v.kind == "num" and v.off is not None and v.off.lo >= 0:
                return v.off.hi
    return None


# ---- the analysis

OPERAND = re.compile(r"^(%?[A-Za-z_$][\w$]*)((?:\.[A-Za-z_]\w*)?)\s*(?:([+-])\s*(-?\s*\w+))?$")


class Addresses:
    """The abstract value of every register of one function (see the module docstring)."""

    def __init__(self, c: Classified, mod: Module | None = None):
        self._classified = weakref.ref(c)        # the cache must not keep `c` alive
        self.func = c.func
        self.instrs = c.instrs
        self.prov = c.prov
        self.with_module = mod is not None
        if mod is not None:
            self.symbols = shared_symbols(mod.text)
        else:                           # without the module, module-scope symbols merge into DYNAMIC
            local = shared_symbols("\n".join(s.text + ";" for s in c.func.stmts if s.kind == "directive"))
            self.symbols = {n: local.get(n, Symbol(DYNAMIC, 1, None)) for n in c.prov.shared_syms} | local
        self.values: dict[str, Val] = {}
        self._solve()

    # -- operands

    def _declared(self, name: str, scope: int) -> bool:
        regs = self.prov.regs
        while regs is not None and scope >= 0:
            if regs.declares(scope, name):
                return True
            scope = regs.parent.get(scope, -1)
        return False

    def value(self, text: str, scope: int, width: int = 32) -> Val | None:
        """Abstract value of an operand: a register, an immediate, a symbol, `x+imm`. None while a
        register has no value yet (during the fixed point)."""
        t = text.strip()
        if IMMEDIATE.match(t):
            return num(offsets_of({_imm(t, width)}))
        if re.match(r"^0[fdFD][0-9a-fA-F]+$", t):
            return NUM
        m = OPERAND.match(t)
        if not m:
            return TOP
        name, suffix, sign, extra = m.groups()
        v = self._name(name, suffix, scope)
        if v is None or extra is None:
            return v
        extra = extra.replace(" ", "")
        if not IMMEDIATE.match(extra):
            return TOP
        delta = _imm(extra, 64) * (-1 if sign == "-" else 1)
        return _add(v, num(offsets_of({delta})))

    def _name(self, name: str, suffix: str, scope: int) -> Val | None:
        key = self.prov.key(name, scope)
        if key is not None and not suffix and key in self.values:
            return self.values[key]
        if key is not None and self._declared(name, scope):
            return None if key in self._defined else TOP
        if name.startswith("%"):                    # a special register
            bounds = SPECIAL.get(name)
            return num(interval(*bounds)) if bounds else NUM
        if name in self.symbols:
            sym = self.symbols[name]
            return ptr(sym.base, offsets_of({0}))
        if name in self.prov.params or name in self.prov.global_syms:
            return NUM                              # not a shared address
        return TOP

    def address(self, operand: str, scope: int, space: str | None) -> Addr:
        """The Addr of an address operand `[x+imm]` used with state space `space` (None: generic)."""
        inner = operand.strip().strip("[]").strip()
        v = self.value(inner, scope, 64)
        if v is None or v.kind != "ptr" or v.form not in ("shared", "generic"):
            return UNKNOWN
        direct = OPERAND.match(inner) and OPERAND.match(inner).group(1) in self.symbols
        wanted = "generic" if space is None else "shared"
        if v.form != wanted and not direct:
            return UNKNOWN
        return Addr(v.base, v.off, v.remote)

    def descriptor(self, operand: str, scope: int) -> Addr:
        """The start address of an MMA descriptor operand, if it is a field or desc value."""
        v = self.value(operand, scope, 64)
        if v is None or v.kind != "ptr" or v.form not in ("field", "desc") or v.remote:
            return UNKNOWN
        return Addr(v.base, scale_offsets(v.off, 16, PTR_LIMIT))

    # -- the fixed point

    def _solve(self) -> None:
        prov = self.prov
        self._defined: set[str] = set()
        self._defs: dict[str, list[Stmt]] = {}
        seeded: dict[str, Val] = {}
        work = []
        for s in self.instrs:
            if not s.operands:
                continue
            if s.base in NO_DESTINATION:
                # instructions that write their first operand without being modelled here
                # (mbarrier.arrive's state, try_wait's predicate, wgmma's accumulators, bar.red)
                first = s.operands[0].strip()
                if first.startswith("[") or s.base in ("bar", "barrier") and "red" not in s.op.split("."):
                    continue
                if s.base in ("bra", "brx", "nanosleep", "setmaxnreg", "st", "red", "stmatrix", "prefetch",
                              "prefetchu", "fence", "membar", "discard", "applypriority", "pmevent"):
                    continue
                for token in TOKEN.findall(first):
                    if (key := prov.key(token, s.scope)) is not None:
                        seeded[key] = TOP
                        self._defs.setdefault(key, []).append(s)
                continue
            dsts = destinations(s, prov)
            if dsts:
                work.append((s, dsts))
                self._defined.update(dsts)
                for d in dsts:
                    self._defs.setdefault(d, []).append(s)
        self._defined.update(seeded)
        self.values.update(seeded)
        changes: dict[str, int] = {}
        for _ in range(ROUNDS):
            changed = False
            for s, dsts in work:
                for dst, v in self._transfer(s, dsts):
                    old = self.values.get(dst)
                    new = join(old, v)
                    if new == old:
                        continue
                    changes[dst] = changes.get(dst, 0) + 1
                    if changes[dst] > WIDEN and new.off is not None:
                        new = _with_off(new, None)
                    self.values[dst] = new
                    changed = True
            if not changed:
                return
        for s, dsts in work:                # did not converge (it should): give up on what moves
            for dst in dsts:
                self.values[dst] = TOP

    def _transfer(self, s: Stmt, dsts: list[str]) -> list[tuple[str, Val]]:
        parts = s.op.split(".")
        width = _width(parts)
        if len(dsts) != 1:
            if s.base == "shfl" and len(s.operands) > 1:     # 'd|p': d is another lane's copy
                v = self.value(s.operands[1], s.scope, width)
                return [] if v is None else [(dsts[0], v)] + [(d, NUM) for d in dsts[1:]]
            if s.base in ("setp", "elect") or s.base in ("ld", "ldu", "atom") and _loads_number(parts):
                return [(d, NUM) for d in dsts]
            return [(d, TOP) for d in dsts]
        v = self._result(s, parts, width)
        return [] if v is None else [(dsts[0], v)]

    def _result(self, s: Stmt, parts: list[str], width: int) -> Val | None:
        op, args = s.base, s.operands[1:]
        val = lambda i, w=width: self.value(args[i], s.scope, w)   # noqa: E731
        if op in ("ld", "ldu", "atom"):
            return NUM if _loads_number(parts) else TOP
        if op in ("tcgen05", "ldmatrix"):          # loads from tensor or shared memory
            return TOP
        if op == "mov" and len(args) == 1:
            if args[0].strip().startswith("{"):
                return self._pack(args[0], s.scope, width)
            return val(0)
        if op == "cvta" and len(args) == 1:
            a = val(0, 64)
            to_shared = "to" in parts
            space = next((p for p in parts[1:] if p.startswith("shared")), None)
            if a is None:
                return None
            if space is None:                     # global, local, const, param
                return NUM if a.kind == "num" else TOP
            if a.kind == "ptr" and a.form == ("generic" if to_shared else "shared"):
                return ptr(a.base, a.off, "shared" if to_shared else "generic", a.remote)
            return TOP
        if op == "cvt" and len(args) == 1:
            return self._cvt(parts, val(0, 64))
        if op == "mapa" and len(args) >= 1:
            a = val(0)
            if a is None or a.kind != "ptr" or a.form not in ("shared", "generic"):
                return None if a is None else TOP
            return ptr(a.base, a.off, a.form, remote=True)
        if op == "shfl" and args:
            return val(0)
        if op == "selp" and len(args) == 3:
            a, b = val(0), val(1)
            if a is None or b is None:
                return None
            if (guard := self._guard(s)) is not None:      # selp a, b, (x CMP c): refine x
                x, cmp, c = guard
                if args[0].strip() == x:
                    a = _refine(a, cmp, c)
                if args[1].strip() == x:
                    b = _refine(b, _NEGATE[cmp], c)
            return join(a, b)
        if op in ("add", "sub") and len(args) == 2 and not any(p in ("cc", "sat") for p in parts):
            a, b = val(0), val(1)
            if a is None or b is None:
                return None
            return _add(a, b, width) if op == "add" else _sub(a, b, width)
        if op in ("mul", "mad", "shl", "shr", "and", "or", "xor", "not", "rem", "div", "min", "max",
                  "bfe", "neg") and args:
            ins = [val(i) for i in range(len(args))]
            if any(v is None for v in ins):
                return None
            if op in ("shr", "bfe") and ins[0].kind == "ptr":
                return self._field(op, parts, ins)
            v = _arith(op, parts, width, ins)
            return num(_wrap(v.off, 2 * width if "wide" in parts else width)) if v.kind == "num" else v
        return self._default(s)

    def _guard(self, s: Stmt) -> tuple[str, str, int] | None:
        """For `selp d, a, b, p`: (x, cmp, c) if p is `setp.cmp x, c` with x a register, and the value
        of x the setp compared is the one selp reads: p and x have one definition each, and the setp
        comes before the selp in the same straight-line run with x's definition not in between."""
        p = self.prov.key(s.operands[3].strip(), s.scope)
        defs = self._defs.get(p, [])
        if len(defs) != 1 or defs[0].base != "setp" or defs[0].pred is not None or len(defs[0].operands) != 3:
            return None
        t = defs[0]
        parts = t.op.split(".")
        if t.operands[0].strip() != s.operands[3].strip() or any(q[0] == "f" for q in parts[2:]):
            return None                     # 'p|q' writes two predicates; float compares are not ours
        x, c = t.operands[1].strip(), t.operands[2].strip()
        if not IMMEDIATE.match(c) or (key := self.prov.key(x, t.scope)) is None or len(self._defs.get(key, [])) != 1:
            return None
        if self.prov.key(x, s.scope) != key or not t.idx < s.idx:
            return None
        between = self.func.stmts[t.idx + 1:s.idx]
        if any(u.kind == "label" or u.base in ("bra", "brx", "ret", "exit") for u in between) \
                or t.idx < self._defs[key][0].idx < s.idx:
            return None
        cmp = next((q for q in parts[1:] if q in _NEGATE), None)
        if cmp is None:
            return None
        width = _width(parts)
        signed = any(q.startswith("s") for q in parts[2:]) and cmp in ("lt", "le", "gt", "ge")
        return x, cmp if signed or cmp in ("eq", "ne") else _UNSIGNED.get(cmp, cmp), _imm(c, width) \
            if signed else immediate_value(c)

    def _default(self, s: Stmt) -> Val | None:
        """An operation not modelled: num if every input is a num, else top."""
        for operand in s.operands[1:]:
            for token in TOKEN.findall(operand):
                v = self._name(token, "", s.scope)
                if v is None:
                    return None
                if v.kind != "num":
                    return TOP
        return NUM

    def _pack(self, text: str, scope: int, width: int) -> Val | None:
        """mov.b32 d, {lo, hi} / mov.b64 d, {a, b, ...}: a descriptor if the low part is a field."""
        items = [x.strip() for x in text.strip().strip("{}").split(",")]
        part = width // len(items)
        vals = [self.value(x, scope, part) for x in items]
        if any(v is None for v in vals):
            return None
        lo = vals[0]
        if lo.kind == "ptr" and lo.form in ("field", "desc"):
            return ptr(lo.base, lo.off, "desc")
        if all(v.kind == "num" for v in vals):
            if all(_single(v.off) is not None for v in vals):
                total = sum((_single(v.off) % (1 << part)) << (i * part) for i, v in enumerate(vals))
                return num(offsets_of({total}))
            return NUM
        return TOP

    def _cvt(self, parts: list[str], a: Val | None) -> Val | None:
        if a is None:
            return None
        types = [p for p in parts[1:] if re.fullmatch(r"[bsuf]\d+", p)]
        if len(types) < 2:
            return NUM if a.kind == "num" else TOP
        (dst, wd), (src, ws) = ((t[0], int(t[1:])) for t in types[-2:])
        if a.kind == "num":
            if "f" in (dst, src) or a.off is None:
                return NUM
            o = a.off
            fits = 0 <= o.lo and o.hi < 1 << (min(wd, ws) - 1)
            fits = fits or src == "s" and wd >= ws and -(1 << (ws - 1)) <= o.lo and o.hi < 1 << (ws - 1)
            return a if fits else NUM
        if a.kind != "ptr" or "f" in (dst, src):
            return TOP
        if a.form == "shared" and wd >= 32 or a.form == "generic" and wd >= ws \
                or a.form in ("field", "desc") and wd >= 16:
            return a
        return TOP

    def _field(self, op: str, parts: list[str], ins: list[Val]) -> Val:
        """`addr >> 4` or `bfe.u32 addr, 4, n>=14`: the descriptor field of a 16-byte-aligned base."""
        a = ins[0]
        aligns = [s.align for s in self.symbols.values() if s.base == a.base]
        ok = a.form == "shared" and not a.remote and max(aligns, default=1) >= 16 and _unsigned(parts)
        if op == "shr":
            ok = ok and len(ins) == 2 and _const(ins[1]) == 4
        else:
            ok = ok and len(ins) == 3 and _const(ins[1]) == 4 and (_const(ins[2]) or 0) >= 14
        return ptr(a.base, _floor16(a.off), "field") if ok else TOP


_NEGATE = {"eq": "ne", "ne": "eq", "lt": "ge", "ge": "lt", "le": "gt", "gt": "le",
           "lo": "hs", "hs": "lo", "ls": "hi", "hi": "ls"}
_UNSIGNED = {"lt": "lo", "le": "ls", "gt": "hi", "ge": "hs"}


def _refine(v: Val, cmp: str, c: int) -> Val:
    """v restricted to the values x with `x cmp c` (signed: lt le gt ge; unsigned: lo ls hi hs).
    Only a bounded num is refined, and an unsigned comparison only when v is non-negative."""
    if v.kind != "num" or v.off is None or cmp == "ne":
        return v
    x = v.off
    if cmp in ("lo", "ls", "hi", "hs"):
        if x.lo < 0 or c < 0:
            return v
        cmp = {"lo": "lt", "ls": "le", "hi": "gt", "hs": "ge"}[cmp]
    elif x.lo < -(1 << 31) or x.hi >= 1 << 31:
        return v                            # the signed reading may differ from ours
    keep = {"eq": lambda y: y == c, "lt": lambda y: y < c, "le": lambda y: y <= c,
            "gt": lambda y: y > c, "ge": lambda y: y >= c}[cmp]
    if x.finite:
        values = {y for y in x.values if keep(y)}
        return num(offsets_of(values)) if values else v     # empty: that arm never runs; keep v
    lo, hi = x.lo, x.hi
    if cmp == "eq":
        return num(offsets_of({c})) if c in x else v
    if cmp in ("lt", "le"):
        hi = min(hi, c - (cmp == "lt"))
    else:
        lo = max(lo, c + (cmp == "gt"))
    if lo > hi:
        return v
    step = max(x.stride, 1)
    lo = x.lo + -(-(lo - x.lo) // step) * step          # back onto the stride
    hi = x.lo + (hi - x.lo) // step * step
    return num(Offsets(lo, hi, x.stride) if lo < hi else offsets_of({lo})) if lo <= hi else v


def _loads_number(parts: list[str]) -> bool:
    """A load whose result is not a shared address: from param, global or const memory, or ldu."""
    return parts[0] == "ldu" or _space(parts) in ("param", "global", "const")


def _wrap(off: Offsets | None, width: int) -> Offsets | None:
    """A num result of a `width`-bit operation: kept if no value can have wrapped around, reduced
    modulo 2^width if it is a finite set, else unknown."""
    if off is None or -(1 << (width - 1)) <= off.lo and off.hi < 1 << width:
        return off
    return _map(off, lambda v: v % (1 << width))


def _fits(off: Offsets | None, width: int, signed: bool) -> bool:
    """Do our values read the same as the operation's signed (or unsigned) `width`-bit values?"""
    if off is None:
        return False
    if signed:
        return -(1 << (width - 1)) <= off.lo and off.hi < 1 << (width - 1)
    return 0 <= off.lo and off.hi < 1 << width


def _add(a: Val, b: Val, width: int = 64) -> Val:
    if a.kind == "ptr" and b.kind == "num":
        a, b = b, a
    if a.kind == "num" and b.kind == "num":
        return num(_wrap(add_offsets(a.off, b.off), width))
    if a.kind == "num" and b.kind == "ptr":
        if b.form == "desc":                # only a change of the field (no carry out of it), or none
            if a.off is not None and a.off.finite:
                if all(v & FIELD_MASK == 0 for v in a.off.values):
                    return b
                if all(0 <= v <= FIELD_MASK for v in a.off.values):
                    return ptr(b.base, add_offsets(b.off, a.off), "desc", b.remote)
            return TOP
        return ptr(b.base, add_offsets(b.off, a.off, PTR_LIMIT), b.form, b.remote)
    return TOP


def _sub(a: Val, b: Val, width: int = 64) -> Val:
    if b.kind == "num":
        return _add(a, num(scale_offsets(b.off, -1)), width)
    if a.kind == "ptr" and b.kind == "ptr" and (a.base, a.form) == (b.base, b.form):
        return num(_wrap(add_offsets(a.off, scale_offsets(b.off, -1)), width))   # same object
    return TOP


def _const(v: Val) -> int | None:
    return _single(v.off) if v.kind == "num" else None


def _arith(op: str, parts: list[str], width: int, ins: list[Val]) -> Val:
    """mul, mad, shl, shr, and, or, xor, not, neg, rem, div, min, max, bfe on abstract values."""
    a = ins[0]
    b = ins[1] if len(ins) > 1 else None
    if op == "mad" and len(ins) == 3:
        if "lo" not in parts and "wide" not in parts:
            return NUM if all(v.kind == "num" for v in ins) else TOP
        return _add(_arith("mul", ["mul", "lo"], width, ins[:2]), ins[2])
    if op in ("and", "or", "xor") and b is not None and a.kind == "ptr" and b.kind == "num":
        a, b = b, a                         # the pointer, if any, second
    if op in ("and", "or", "xor") and b is not None and b.kind == "ptr" and a.kind == "num":
        return _bitwise_pointer(op, b, a)
    if any(v.kind != "num" for v in ins):
        return TOP
    x, y = a.off, b.off if b is not None else None
    c = _const(b) if b is not None else None
    unsigned = _unsigned(parts)
    if op == "mul":
        if "hi" in parts:
            return NUM
        if c is not None or _const(a) is not None:
            k, other = (c, x) if c is not None else (_const(a), y)
            return num(scale_offsets(other, k))
        if x is not None and y is not None and x.finite and y.finite and len(x.values) * len(y.values) <= CAP * CAP:
            return num(offsets_of({p * q for p in x.values for q in y.values}))
        if _nonneg(x) and _nonneg(y):
            return num(interval(x.lo * y.lo, x.hi * y.hi))
        return NUM
    if op == "shl":
        return num(scale_offsets(x, 1 << c)) if c is not None and 0 <= c < 64 else NUM
    if op == "shr":
        if c is None or not 0 <= c < 64:
            return NUM
        if _fits(x, width, not unsigned):
            return num(_map(x, lambda v: v >> c) or interval(x.lo >> c, x.hi >> c))
        return num(interval(0, (1 << max(width - c, 0)) - 1)) if unsigned else NUM
    if op == "and":
        if c is None and _const(a) is not None:
            c, x = _const(a), y
        return num(_and(x, y, c))
    if op in ("or", "xor"):
        if x is not None and y is not None and x.finite and y.finite and len(x.values) * len(y.values) <= CAP * CAP:
            f = (lambda p, q: p | q) if op == "or" else (lambda p, q: p ^ q)
            return num(offsets_of({f(p, q) for p in x.values for q in y.values}))
        if _nonneg(x) and _nonneg(y):
            return num(interval(0, (1 << max(x.hi, y.hi).bit_length()) - 1))
        return NUM
    if op in ("not", "neg"):
        return num(_map(x, (lambda v: ~v) if op == "not" else (lambda v: -v)))
    if op == "rem" and c is not None and c > 0:
        if unsigned:
            return num(_map(x, lambda v: v % c) if _fits(x, width, False) and x.finite else interval(0, c - 1))
        return num(interval(-(c - 1), c - 1))
    if op == "div" and c is not None and c > 0 and _nonneg(x) and _fits(x, width, not unsigned):
        return num(interval(x.lo // c, x.hi // c))
    if op in ("min", "max") and _fits(x, width, not unsigned) and _fits(y, width, not unsigned):
        f = min if op == "min" else max
        return num(interval(f(x.lo, y.lo), f(x.hi, y.hi)))
    if op == "bfe" and len(ins) == 3 and unsigned and (n := _const(ins[2])) is not None and 0 <= n < 64:
        pos = _const(ins[1])
        if pos is not None and x is not None and x.finite:
            return num(_map(x, lambda v: (v >> pos) & ((1 << n) - 1)))
        return num(interval(0, (1 << n) - 1))
    return NUM


def _unsigned(parts: list[str]) -> bool:
    """No .sNN type: unsigned or untyped bits (shr.u32, shr.b32, rem.u32)."""
    return not any(re.fullmatch(r"s\d+", p) for p in parts[1:])


def _floor16(off: Offsets | None) -> Offsets | None:
    if off is None:
        return None
    if off.finite:
        return _map(off, lambda v: v >> 4)
    return Offsets(off.lo >> 4, off.hi >> 4, 1)


def _and(x: Offsets | None, y: Offsets | None, m: int | None) -> Offsets | None:
    """x & y for nums, m the value of y when it is a single constant."""
    if m is None:
        bounds = [o.hi for o in (x, y) if _nonneg(o)]
        return interval(0, min(bounds)) if bounds else None
    if x is not None and x.finite:
        return _map(x, lambda v: v & m)
    if m >= 0:
        bits = [1 << i for i in range(m.bit_length()) if m >> i & 1]
        if len(bits) <= 6:                  # every submask of m
            subs = {sum(b for i, b in enumerate(bits) if k >> i & 1) for k in range(1 << len(bits))}
            return offsets_of(subs)
        return interval(0, min(m, x.hi) if _nonneg(x) else m)
    if x is not None and m == -(1 << ((-m).bit_length() - 1)):    # align down to 2^k
        return interval(x.lo & m, x.hi & m, -m)
    return interval(0, x.hi) if _nonneg(x) else None


def _bitwise_pointer(op: str, p: Val, n: Val) -> Val:
    """and/or/xor of a pointer with a num: aligning, masking a descriptor field, or adding the
    descriptor's high bits."""
    c = _const(n)
    if op == "and" and c is not None:
        if p.form in ("shared", "generic") and c < 0 and c == -(1 << ((-c).bit_length() - 1)):
            if p.off is None:               # x & -2^k lies in (x - 2^k, x]
                return p
            return ptr(p.base, interval(p.off.lo + c + 1, p.off.hi), p.form, p.remote)
        if p.form in ("field", "desc") and c & FIELD_MASK == FIELD_MASK:
            return p                        # the field (< 2^14) is kept
    if op in ("or", "xor") and p.form in ("field", "desc") and n.off is not None and n.off.finite \
            and all(v & FIELD_MASK == 0 for v in n.off.values):
        return ptr(p.base, p.off, "desc")
    return TOP


# ---- per instruction

_CACHE: dict[int, Addresses] = {}


def analyze(c: Classified, mod: Module | None = None) -> Addresses:
    """The address analysis of one classified function (cached per Classified object). Pass the
    module: without it, every module-scope .shared symbol is merged into DYNAMIC."""
    key = id(c)
    an = _CACHE.get(key)
    if an is None or an._classified() is not c or mod is not None and not an.with_module:
        an = Addresses(c, mod)
        _CACHE[key] = an
        weakref.finalize(c, _CACHE.pop, key, None)
    return an


def regions(c: Classified, k: int, mod: Module | None = None) -> list[Region]:
    """The shared-memory regions instruction k touches: its memory operand; both shared sides of a
    shared-to-shared bulk copy; each descriptor operand of an MMA (unknown size). Empty if none."""
    an = analyze(c, mod)
    s, e = c.instrs[k], c.events[k]
    parts = s.op.split(".")
    if e.sink_kind in ("wgmma", "tcgen05_mma", "tcgen05_cp"):
        if s.base == "wgmma":
            candidates = s.operands[1:3]
        elif e.sink_kind == "tcgen05_cp":
            candidates = s.operands[1:2]
        else:
            candidates = s.operands[1:3]
        return [Region(an.descriptor(o, s.scope), None) for o in candidates
                if not o.strip().startswith(("{", "["))]
    size = access_size(s, an)
    if s.base == "cp" and "bulk" in parts:
        spaces = [p for p in parts if p == "global" or p.startswith("shared")]
        addresses = [o for o in s.operands if o.strip().startswith("[")]
        return [Region(an.address(addresses[i], s.scope, space), size)
                for i, space in enumerate(spaces[:2]) if space.startswith("shared") and i < len(addresses)]
    operand = memory_operand(s)
    if operand is None:
        return []
    space = _space(parts)
    if space is not None and not space.startswith("shared"):
        return []
    return [Region(an.address(operand, s.scope, space), size)]


def address_of(c: Classified, k: int, mod: Module | None = None) -> Addr | None:
    """The shared address instruction k accesses (for an MMA, the join of its descriptor operands),
    None if it has no shared-memory operand."""
    rs = regions(c, k, mod)
    if not rs:
        return None
    a = rs[0].addr
    for r in rs[1:]:
        if r.addr.base != a.base or a.base is None:
            return UNKNOWN
        a = Addr(a.base, join_offsets(a.offsets, r.addr.offsets), a.remote or r.addr.remote)
    return a


def mbar_keys(c: Classified, k: int, mod: Module | None = None) -> frozenset | None:
    """Hub keys ('mbar', base, offset) of every mbarrier object the mbarrier operation k may name,
    None if they cannot be bounded (then it must join every mbar hub). A mapa'd (remote) address
    keeps its key: the same object in another CTA is the same object in the CTA graph."""
    if c.events[k].sync != "mbar":
        return None
    a = address_of(c, k, mod)
    if a is None or a.base is None or a.offsets is None or not a.offsets.finite:
        return None
    return frozenset(("mbar", a.base, o) for o in a.offsets.values)


def mbar_key(c: Classified, k: int, mod: Module | None = None) -> tuple | None:
    """The hub key of the one mbarrier object k provably names, None if it cannot be proven."""
    keys = mbar_keys(c, k, mod)
    return next(iter(keys)) if keys is not None and len(keys) == 1 else None


# ---- sources and sinks of a FenceGraph

def source_regions(fg, src) -> list[Region]:
    """Regions a graph Source writes or reads. A non-bulk cp.async completion (its wait or its
    mbarrier arrive) stands for every cp.async the function issues."""
    c = fg.classified
    if src.kind in ("cpasync_wait", "cpasync_mbar"):
        return [r for j, e in enumerate(c.events) if e.cpasync for r in regions(c, j, fg.module)]
    return regions(c, src.instr, fg.module)


def sink_regions(fg, sink) -> list[Region]:
    return regions(fg.classified, sink.instr, fg.module)


def pair_tag(fg, src, sink) -> str:
    """'one-location-only' if no region of the source can overlap a region of the sink, else
    'aliasing' (also when either side has no region it can name)."""
    a, b = source_regions(fg, src), sink_regions(fg, sink)
    if not a or not b:
        return "aliasing"
    if any(may_alias(x.addr, y.addr, x.size, y.size) for x in a for y in b):
        return "aliasing"
    return "one-location-only"

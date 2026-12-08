"""Classify PTX instructions into what the proxy-fence analysis needs to know.

For each instruction, `classify` returns an `Event` that says whether it is
  a source     a generic-proxy access to shared memory: ld/st/atom/red.shared, ldmatrix, stmatrix,
               ld/st/atom/red through a generic address that may point to shared memory, and
               tcgen05.alloc, which writes the TMEM address to a shared-memory slot (§9.7.18.6.1).
               Non-bulk cp.async is a source too, but its write lands at the completing wait;
               the `cpasync*` fields mark the issue, the wait and the mbarrier hand-off.
  a sink       an async-proxy operation that reads or writes shared memory: bulk copies (TMA) and
               bulk reductions, wgmma.mma_async, tcgen05.mma / tcgen05.cp, clusterlaunchcontrol.try_cancel
  a fence      fence.proxy.async[.shared::cta | .shared::cluster | .global], and the one-way forms
  a sync       release-type and acquire-type instructions: barriers, mbarrier arrive and wait,
               cluster barriers, release/acquire memory operations, memory fences
  unmodelled   a memory instruction or call the classifier does not know; it is reported, not guessed

Registers come from the `.reg` declarations of each `{ }` scope (`%r<91>` declares %r0..%r90; names
need no '%', e.g. `remAddr32`, `P1`). A use resolves through the scope chain. A register declared in
an inner scope is keyed 'name@scope', so the many inline-asm scopes that declare `%tmp` or `P1` are
not merged; a function-scope register keeps its plain name.

Addresses are resolved by `provenance`, a flow-insensitive pass: the origin of a register is the union
of the origins of every value written to it. Origins: S own-CTA shared, R remote-capable shared (from
`mapa`), G global (also param and const), L local, U unknown (loaded from shared, local or generic
memory). `cvta` from .shared::cluster keeps its input's origin. A generic access counts as a shared
access unless its address is provably G or L; it is `maybe` unless its origin is exactly {S}.
Assumption, stated in the reports: a pointer loaded from global or param memory points to global memory.

Cluster tags come from origin R, not from the `.shared::cluster` spelling (an own-CTA address is a
valid .shared::cluster address). Origin R comes from mapa, or from an and/or/xor immediate that
changes the CTA-rank bits 24-31 of a shared address (CUTLASS's 2-SM peer-bit mask). An access,
arrive or tcgen05.commit is remote-capable if its address has origin R, or an unknown origin (U or
none) under a .shared::cluster spelling, or it is multicast. mbarrier waits are never remote (a
thread waits on its own CTA's mbarrier); barrier.cluster is always cluster. A cluster tag means
"may also be remote", never "only remote". Memory-ordering operations and memory
fences are cluster if their scope is wider than the CTA (.cluster, .gpu, .sys; membar.gl, membar.sys).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ptx import Function, Module, Stmt

SPACES = ("shared", "global", "local", "param", "const")
# Opcodes whose first operand is not a register they write.
NO_DESTINATION = {"st", "red", "bar", "barrier", "cp", "mbarrier", "fence", "membar", "bra", "brx",
                  "call", "ret", "exit", "trap", "wgmma", "stmatrix", "prefetch", "prefetchu",
                  "griddepcontrol", "setmaxnreg", "discard", "applypriority", "tensormap", "pmevent",
                  "nanosleep"}
# Memory instructions that touch no shared data (or only address arithmetic).
NOT_DATA_ACCESS = {"prefetch", "prefetchu", "discard", "applypriority", "tensormap", "createpolicy",
                   "isspacep", "cvta", "mapa", "getctarank", "multimem"}
HARMLESS_CALLS = {"__assertfail", "vprintf", "__nv_assertfail"}
# A name in an operand: a register (with or without '%') or a symbol. Not the 'x' of '%tid.x', and
# not the tail of an immediate such as 0x10 or 0f3F800000.
TOKEN = re.compile(r"(?<![\w$.%])%?[A-Za-z_$][A-Za-z0-9_$]*")
IMMEDIATE = re.compile(r"^-?(0[xX][0-9a-fA-F]+|\d+)[Uu]?$")
NAME = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
DECLARED = re.compile(r"(%?[A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<\s*(\d+)\s*>)?")
NUMBERED = re.compile(r"^(.*?)(\d+)$")
SCOPES = ("cta", "cluster", "gpu", "sys", "gl")      # memory-ordering scopes (gl: membar.gl)


@dataclass(slots=True)
class Event:
    """What the proxy-fence analysis needs to know about one instruction.

    Interface frozen 2026-12-03 (P2 step 0b, `personal/p2-plan.md`): field names and meanings below
    are the contract with cfg.py, sync.py and graph.py. Change them only through the plan."""
    # sources: generic-proxy accesses to shared memory
    src_w: bool = False          # generic write to shared memory
    src_r: bool = False          # generic read of shared memory
    src_kind: str = ""           # "" for ordinary accesses; "tmem_alloc" for tcgen05.alloc's slot write
    generic: bool = False        # through a generic address (was `possible` before 2026-12-03)
    maybe: bool = False          # generic, and the address is not proven to be shared (origin != {S})
    src_cluster: bool = False    # may access another CTA's shared memory: address origin R (mapa, peer-bit mask),
                                 # or a .shared::cluster access whose origin is unknown
    # sinks: async-proxy operations on shared memory
    sink_r: bool = False         # async op reads shared memory
    sink_w: bool = False         # async op writes shared memory
    sink_kind: str = ""          # tma_load, tma_store, tma_reduce, bulk_s2s, wgmma, tcgen05_mma, tcgen05_cp, clc
    sink_cluster: bool = False   # multicast, cta_group::2, or a destination with origin R
    # fences
    fence: frozenset = frozenset()   # what a two-way proxy fence covers: {'cta', 'cluster', 'global'}
    fence_uni: str = ""          # one-way proxy fences: 'rel', 'rel_read' or 'acq'
    # synchronization
    rel: bool = False            # release-type
    acq: bool = False            # acquire-type
    sync: str = ""               # bar, mbar, mem, cbar (cluster barrier), warp or call
    sync_cluster: bool = False   # remote-capable: an arrive whose address has origin R, multicast
                                 # tcgen05.commit, barrier.cluster, a wide-scope memory op or fence.
                                 # mbarrier waits are never remote.
    sync_relaxed: bool = False   # .relaxed arrive/wait, or mbarrier.complete_tx: weak by the text
    not_release_by_text: bool = False   # cp.async.mbarrier.arrive: kept as a release edge, flagged
    bar_id: str | None = None    # barrier id operand of bar/barrier (constant-folded in Classified.bar_ids)
    # non-bulk cp.async (P4-CA): the source lands at the completion point
    cpasync: bool = False        # non-bulk cp.async issue
    cpasync_wait: bool = False   # cp.async.wait_group / wait_all
    cpasync_mbar: bool = False   # cp.async.mbarrier.arrive (completion lands at the mbarrier wait)
    # completion waits of bulk copies (for the async->generic check, P3)
    bulk_wait: bool = False      # cp.async.bulk.wait_group[.read]
    bulk_wait_restrict: bool = False   # cp.async.bulk.wait_group.sync_restrict::proxy::async (orders only async accesses)
    # MMA issue structure (W1/TC1)
    issue_marker: str = ""       # 'wgmma.fence' or 'tcgen05.after' (tcgen05.fence::after_thread_sync)
    mma_commit: bool = False     # wgmma.commit_group: end of the region where no new fence may go
    # everything else
    unmodelled: str = ""         # why the classifier could not model this instruction

    @property
    def is_source(self) -> bool:
        return self.src_w or self.src_r

    @property
    def is_sink(self) -> bool:
        return self.sink_r or self.sink_w

    @property
    def is_event(self) -> bool:
        """True if the graph needs nodes for this instruction (anything above is set)."""
        return bool(self.is_source or self.is_sink or self.fence or self.fence_uni or self.rel
                    or self.acq or self.cpasync or self.cpasync_wait or self.cpasync_mbar
                    or self.bulk_wait or self.bulk_wait_restrict or self.issue_marker
                    or self.mma_commit or self.unmodelled)


# ---- registers and pointer provenance

@dataclass
class Registers:
    """The `.reg` declarations of a function, per `{ }` scope."""
    names: dict[int, set[str]]            # scope -> names declared one by one
    ranges: dict[int, dict[str, int]]     # scope -> {'%r': 91} for '.reg .b32 %r<91>'
    parent: dict[int, int]                # Function.scope_parent
    _keys: dict = field(default_factory=dict)

    def declares(self, scope: int, name: str) -> bool:
        if name in self.names.get(scope, ()):
            return True
        m = NUMBERED.match(name)
        return bool(m) and int(m.group(2)) < self.ranges.get(scope, {}).get(m.group(1), 0)

    def key(self, name: str, scope: int) -> str | None:
        """The register `name` as seen from `scope`: its plain name if it is declared in the function
        body, 'name@scope' if declared in an inner scope, None if `name` is not a register (a symbol,
        a label, '_'). An undeclared '%' name (a special register such as %tid) keeps its name."""
        if (name, scope) not in self._keys:
            found, s = None, scope
            while s >= 0:
                if self.declares(s, name):
                    found = name if s == 0 else f"{name}@{s}"
                    break
                s = self.parent.get(s, -1)
            if found is None and name.startswith("%"):
                found = name
            self._keys[(name, scope)] = found
        return self._keys[(name, scope)]


def registers(func: Function) -> Registers:
    names: dict[int, set[str]] = {}
    ranges: dict[int, dict[str, int]] = {}
    for s in func.stmts:
        if s.kind != "directive" or not re.match(r"\.reg\b", s.text):
            continue
        declared = re.sub(r"\.align\s+\d+|\.[A-Za-z_][\w:]*", " ", s.text)   # drop .reg, .b32, .v4
        for item in declared.split(","):
            if m := DECLARED.match(item.strip()):
                if m.group(2) is not None:
                    ranges.setdefault(s.scope, {})[m.group(1)] = int(m.group(2))
                else:
                    names.setdefault(s.scope, set()).add(m.group(1))
    return Registers(names, ranges, func.scope_parent)


@dataclass
class Provenance:
    origin: dict[str, frozenset]    # register key (Registers.key) -> subset of {'S','R','G','L','U'}
    consts: dict[str, int]          # register keys that only ever hold one immediate
    shared_syms: set[str]
    global_syms: set[str]
    regs: Registers | None = None
    params: set[str] = field(default_factory=set)
    converged: bool = True          # False if the fixed point was cut off (the kernel is then unverified)

    def key(self, name: str, scope: int = 0) -> str | None:
        if self.regs is None:
            return name if name.startswith("%") else None
        return self.regs.key(name, scope)

    def of_text(self, text: str, scope: int = 0) -> set:
        """Union of the origins of the registers and symbols named in `text`."""
        origin = set()
        for token in TOKEN.findall(text):
            if (reg := self.key(token, scope)) is not None:
                origin |= {"L"} if token in ("%SP", "%SPL") else self.origin.get(reg, frozenset())
            elif token in self.shared_syms:
                origin.add("S")
            elif token in self.global_syms or token in self.params:
                origin.add("G")
        return origin

    def of_operand(self, operand: str | None, scope: int = 0) -> frozenset:
        """Origin of an address operand such as '[%rd5+16]' or 'smem_buf', used in `scope`."""
        return frozenset(self.of_text(operand.strip("[] "), scope)) if operand else frozenset()

    def may_be_shared(self, operand: str, scope: int = 0) -> bool:
        return _may_be_shared(self.of_operand(operand, scope))


def _may_be_shared(origin: frozenset) -> bool:
    return not origin or bool(origin & {"S", "R", "U"})


def _unknown(origin: frozenset) -> bool:
    return not origin or "U" in origin


def _remote(origin: frozenset, parts: list[str]) -> bool:
    """A remote-capable address: origin R, or an unknown origin under a .shared::cluster spelling."""
    return "R" in origin or (_unknown(origin) and "shared::cluster" in parts)


def _multicast(parts: list[str]) -> bool:
    return any(p.startswith("multicast") for p in parts)


def _wider_than_cta(parts: list[str]) -> bool:
    """The scope of a memory-ordering operation or memory fence is .cluster, .gpu or .sys. With no
    scope qualifier (atom, red) the default is .gpu."""
    return next((p for p in parts[1:] if p in SCOPES), "gpu") != "cta"


def module_symbols(mod: Module) -> tuple[set[str], set[str]]:
    """Names of the module's .shared variables, and of its .global/.const variables."""
    shared, other = set(), set()
    declaration = re.compile(r"^\s*(?:\.extern\s+|\.visible\s+|\.weak\s+)*\.(shared|global|const)\b[^;\n]*?"
                             r"([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:\[[^\]]*\])*\s*(?:=|;)", re.M)
    for m in declaration.finditer(mod.text):
        (shared if m.group(1) == "shared" else other).add(m.group(2))
    return shared, other


def provenance(mod: Module, func: Function, symbols=None) -> Provenance:
    shared_syms, global_syms = symbols or module_symbols(mod)
    shared_syms = set(shared_syms)             # a copy: function-local .shared names stay local
    for s in func.stmts:                       # .shared variables declared inside the function
        if s.kind == "directive" and s.text.startswith(".shared"):
            if m := re.search(r"([A-Za-z_$][A-Za-z0-9_$]*)\s*(\[[^\]]*\])*\s*$", s.text):
                shared_syms.add(m.group(1))
    instrs = [s for s in func.instrs() if s.operands and writes_register(s)]
    prov = Provenance({}, {}, shared_syms, global_syms, registers(func), set(func.params))
    origin = prov.origin

    def origin_of_result(s: Stmt) -> frozenset:
        parts = s.op.split(".")
        if s.base == "cvta":
            space = next((p for p in parts[1:] if p in SPACES or p.startswith("shared")), "")
            if space == "shared::cluster":     # keeps whatever CTA its input points into
                return frozenset(prov.of_text(" ".join(s.operands[1:]), s.scope))
            return frozenset("S" if space.startswith("shared") else "L" if space == "local" else "G")
        if s.base == "mapa":                   # another CTA's (or this CTA's) shared memory
            return frozenset("R")
        if s.base in ("ld", "ldu", "atom"):
            loads_a_global = s.base == "ldu" or _space(parts) in ("param", "global", "const")
            return frozenset("G" if loads_a_global else "U")
        result, immediates = set(), []
        for operand in s.operands[1:]:
            if IMMEDIATE.match(operand.strip()):
                immediates.append(operand)
            else:
                result |= prov.of_text(operand, s.scope)
        if result & {"S", "R"} and any(_sets_rank_bits(s.base, i) for i in immediates):
            result.add("R")
        return frozenset(result)

    for _ in range(MAX_PASSES):                # iterate to a fixed point
        changed = False
        for s in instrs:
            for dst in destinations(s, prov):
                new = origin.get(dst, frozenset()) | origin_of_result(s)
                if new != origin.get(dst, frozenset()):
                    origin[dst] = new
                    changed = True
        if not changed:
            break
    prov.converged = not changed
    prov.consts = constant_registers(instrs, prov)
    return prov


def immediate_value(text: str) -> int:
    """Value of a PTX integer immediate: decimal, 0x hex, or 0-prefixed octal; optional U suffix."""
    text = text.strip().rstrip("Uu")
    digits = text.lstrip("-")
    if len(digits) > 1 and digits[0] == "0" and digits[1] not in "xX":
        return int(text, 8)
    return int(text, 0)


def _sets_rank_bits(base: str, immediate: str) -> bool:
    """A bitwise and/or/xor whose immediate changes bits 24-31 of a shared address, which hold the
    CTA rank in the cluster window: CUTLASS's 2-SM `addr & Sm100MmaPeerBitMask` (0xFEFFFFFF) names
    the leader CTA's mbarrier without mapa (barrier.h, umma_arrive_2x1SM_sm0). An `and` counts only
    if it keeps the offset bits 4-23, so swizzle bit extractions such as `addr & 896` do not."""
    value = immediate_value(immediate) & 0xFFFFFFFF
    if base == "and":
        return value & 0x00FFFFF0 == 0x00FFFFF0 and value >> 24 != 0xFF
    return base in ("or", "xor") and (value >> 24) & 0xFF != 0


MAX_PASSES = 50


def writes_register(s: Stmt) -> bool:
    """Does the first operand of `s` name registers it writes? Most NO_DESTINATION opcodes write
    none, but a few do, and constant folding must see every write (a missed one could fold a
    barrier id wrongly and separate two hubs that may synchronize)."""
    if s.base not in NO_DESTINATION:
        return True
    op = s.op
    if s.base in ("bar", "barrier"):
        return ".red" in op                                   # bar.red.popc.u32 %r, id, %p
    if s.base == "mbarrier":                                  # state / predicate / count results
        return (any(w in op for w in ("arrive", "try_wait", "test_wait", "pending_count"))
                and s.operands[0].strip() != "_")
    if s.base == "wgmma":
        return "mma_async" in op                              # accumulator registers
    return False


def destinations(s: Stmt, prov: Provenance) -> list[str]:
    """Keys of the registers an instruction writes: '%r1', 'P1@7', '%rx|%px', '{%r1, %r2}'."""
    first = s.operands[0].strip().strip("{}")
    names = (n.strip() for n in re.split(r"[|,]", first))
    return [key for n in names if (key := prov.key(n, s.scope)) is not None]


def constant_registers(instrs: list[Stmt], prov: Provenance) -> dict[str, int]:
    """Registers whose every definition is `mov %r, <the same immediate>`."""
    value: dict[str, int] = {}
    not_constant = set()
    for s in instrs:
        dsts = destinations(s, prov)
        if s.base == "mov" and len(dsts) == 1 and len(s.operands) == 2 \
                and IMMEDIATE.match(s.operands[1].strip()):
            v = immediate_value(s.operands[1])
            if value.get(dsts[0], v) != v:
                not_constant.add(dsts[0])
            value[dsts[0]] = v
        else:
            not_constant.update(dsts)
    return {reg: v for reg, v in value.items() if reg not in not_constant}


# ---- classification, one function per instruction family

def classify(s: Stmt, prov: Provenance) -> Event:
    event = Event()
    if s.kind == "instr":
        handler = HANDLERS.get(s.base, _other)
        handler(s, s.op.split("."), prov, event)
    return event


def memory_operand(s: Stmt) -> str | None:
    """The address operand whose origin matters: the shared-memory side of a bulk copy, the mbarrier
    of an arrive or wait, the slot of tcgen05.alloc, the address of a load or store. None if the
    instruction has none (tcgen05.mma/cp/ld/st name tensor memory, not shared memory)."""
    addresses = [o for o in s.operands if o.startswith("[")]
    parts = s.op.split(".")
    if not addresses or s.base == "tcgen05" and parts[1] not in ("alloc", "commit"):
        return None
    if s.base == "cp" and "bulk" in parts:
        spaces = [p for p in parts if p == "global" or p.startswith("shared")]
        for position, space in enumerate(spaces[:2]):
            if space.startswith("shared") and position < len(addresses):
                return addresses[position]
        return None
    return addresses[0]


def address_origin(s: Stmt, prov: Provenance) -> frozenset | None:
    """Origin of the instruction's memory operand (see `memory_operand`), None if it has none."""
    operand = memory_operand(s) if s.kind == "instr" else None
    return None if operand is None else prov.of_operand(operand, s.scope)


def _origin(s: Stmt, prov: Provenance) -> frozenset:
    return address_origin(s, prov) or frozenset()


def _load_store(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    """ld / st / atom / red / ldu."""
    kind = parts[0]
    if "async" in parts:                       # st.async / red.async: remote stores with mbarrier completion
        e.unmodelled = s.op
        return
    if kind in ("st", "atom", "red") and any(p in parts for p in ("release", "acq_rel")):
        e.rel, e.sync = True, "mem"
    if kind in ("ld", "atom") and any(p in parts for p in ("acquire", "acq_rel")):
        e.acq, e.sync = True, "mem"
    if e.sync:
        e.sync_cluster = _wider_than_cta(parts)
    space = _space(parts)
    if kind == "ldu" or space in ("global", "local", "param", "const"):
        return
    address = _address(s.operands, first=kind in ("st", "red"))
    origin = prov.of_operand(address, s.scope)
    if space is None:                          # generic address
        if address is None or not _may_be_shared(origin):
            return
        e.generic = True
        e.maybe = origin != {"S"}
    e.src_cluster = _remote(origin, parts)
    e.src_r = kind in ("ld", "atom", "red")
    e.src_w = kind in ("st", "atom", "red")


def _matrix(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    """ldmatrix / stmatrix."""
    e.src_r = parts[0] == "ldmatrix"
    e.src_w = parts[0] == "stmatrix"


def _copy(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    """The cp family: bulk copies (sinks) and non-bulk cp.async (sources)."""
    op = s.op
    if op.startswith(("cp.async.bulk", "cp.reduce.async.bulk")):
        if "prefetch" in parts or "commit_group" in parts:
            return
        if any(p.startswith("wait_group") for p in parts):
            if any(p.startswith("sync_restrict") for p in parts):
                e.bulk_wait_restrict = True    # orders async accesses only, not later generic ones
            else:
                e.bulk_wait = True
            return
        spaces = [p for p in parts if p == "global" or p.startswith("shared")]
        dst, src = (spaces + [None, None])[:2]
        e.sink_w = bool(dst and dst.startswith("shared"))
        e.sink_r = bool(src and src.startswith("shared"))
        e.sink_cluster = _multicast(parts) or "cta_group::2" in parts or "R" in _origin(s, prov)
        if op.startswith("cp.reduce"):
            e.sink_kind = "tma_reduce"
        elif e.sink_w and e.sink_r:
            e.sink_kind, e.sink_cluster = "bulk_s2s", True
        else:
            e.sink_kind = "tma_load" if e.sink_w else "tma_store"
        if not e.is_sink:
            e.unmodelled = op
    elif op.startswith("cp.async.mbarrier.arrive"):
        e.rel, e.sync, e.cpasync_mbar = True, "mbar", True
        e.not_release_by_text = True           # kept as a release edge, but weak by the text
        e.sync_cluster = _remote(_origin(s, prov), parts)
    elif op.startswith(("cp.async.wait_group", "cp.async.wait_all")):
        e.cpasync_wait = True
    elif op.startswith("cp.async.commit_group"):
        pass
    elif op.startswith("cp.async"):
        e.cpasync = True
    else:
        e.unmodelled = op


def _wgmma(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    if "mma_async" in parts:
        e.sink_r, e.sink_kind = True, "wgmma"
    elif "fence" in parts:
        e.issue_marker = "wgmma.fence"
    elif "commit_group" in parts:
        e.mma_commit = True


def _tcgen05(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    what = parts[1]
    if what.startswith("mma") or what == "cp":
        e.sink_r, e.sink_kind = True, "tcgen05_mma" if what.startswith("mma") else "tcgen05_cp"
        e.sink_cluster = "cta_group::2" in parts
    elif what == "commit":
        e.rel, e.sync = True, "mbar"
        e.sync_cluster = _multicast(parts) or _remote(_origin(s, prov), parts)
    elif what.startswith("fence::after_thread_sync"):
        e.issue_marker = "tcgen05.after"
    elif what == "alloc":                      # writes the TMEM address to a shared-memory slot, in
        e.src_w, e.src_kind = True, "tmem_alloc"   # the generic proxy (§9.7.18.6.1); dealloc does not
        e.src_cluster = _remote(_origin(s, prov), parts)


def _cluster_launch_control(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    if "try_cancel" in parts:                  # writes its 16-byte response to shared memory
        e.sink_w, e.sink_kind = True, "clc"
        e.sink_cluster = _multicast(parts) or "R" in _origin(s, prov)


def _mbarrier(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    what = parts[1]
    if what.startswith("arrive") or what == "complete_tx":
        e.rel, e.sync = True, "mbar"
        e.sync_cluster = _remote(_origin(s, prov), parts)
        e.sync_relaxed = "relaxed" in parts or what == "complete_tx"
    elif what in ("try_wait", "test_wait"):
        e.acq, e.sync = True, "mbar"           # a wait is on the CTA's own mbarrier: never remote
        e.sync_relaxed = "relaxed" in parts


def _barrier(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    """bar / barrier: CTA barriers, warp barriers and cluster barriers."""
    what = parts[1] if len(parts) > 1 else ""
    if what == "cluster":
        if "arrive" in parts:
            e.rel, e.sync, e.sync_cluster = True, "cbar", True
            e.sync_relaxed = "relaxed" in parts
        elif "wait" in parts:
            e.acq, e.sync, e.sync_cluster = True, "cbar", True
    elif what == "warp":
        e.rel = e.acq = True
        e.sync = "warp"
    else:
        e.sync = "bar"
        id_position = 1 if what == "red" else 0
        e.bar_id = s.operands[id_position].strip() if len(s.operands) > id_position else None
        e.rel = True
        e.acq = what != "arrive"


def _fence(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    """fence / membar: proxy fences, and memory fences (which may head a release or acquire)."""
    if len(parts) > 2 and parts[1] == "proxy":
        if parts[2] == "async":
            covers = {"": {"cta", "cluster", "global"}, "shared::cta": {"cta"},
                      "shared::cluster": {"cta", "cluster"}, "global": {"global"}}
            space = parts[3] if len(parts) > 3 else ""
            if space in covers:
                e.fence = frozenset(covers[space])
            else:
                e.unmodelled = s.op
        elif parts[2].startswith("async::generic"):
            if "::read" in s.op:
                e.fence_uni = "rel_read"
            elif "release" in parts:
                e.fence_uni = "rel"
            elif "acquire" in parts:
                e.fence_uni = "acq"
            else:
                e.unmodelled = s.op
        return                                 # fence.proxy.alias / tensormap: other proxies
    if "mbarrier_init" in s.op:
        return
    if parts[0] == "membar" or "sc" in parts or "acq_rel" in parts:
        e.rel = e.acq = True
        e.sync = "mem"
    elif "release" in parts:
        e.rel, e.sync = True, "mem"
    elif "acquire" in parts:
        e.acq, e.sync = True, "mem"
    e.sync_cluster = e.sync == "mem" and _wider_than_cta(parts)


def _call(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    callee = next((o.strip() for o in s.operands if not o.strip().startswith("(")), "")
    if callee not in HARMLESS_CALLS:           # unknown code may synchronize or touch shared memory
        e.unmodelled = f"call {callee}"
        e.rel = e.acq = True
        e.sync = "call"


def _other(s: Stmt, parts: list[str], prov: Provenance, e: Event) -> None:
    if s.base not in NOT_DATA_ACCESS and any(o.startswith("[") for o in s.operands):
        e.unmodelled = s.op


HANDLERS = {
    "ld": _load_store, "st": _load_store, "atom": _load_store, "red": _load_store, "ldu": _load_store,
    "ldmatrix": _matrix, "stmatrix": _matrix,
    "cp": _copy,
    "wgmma": _wgmma, "tcgen05": _tcgen05, "clusterlaunchcontrol": _cluster_launch_control,
    "mbarrier": _mbarrier,
    "bar": _barrier, "barrier": _barrier,
    "fence": _fence, "membar": _fence,
    "call": _call,
}


def _space(parts: list[str]) -> str | None:
    """The state space an ld/st-style opcode names, or None for a generic address."""
    for p in parts[1:]:
        if p in SPACES or p.split("::")[0] in SPACES and "::" in p:
            return p
    return None


def _address(operands: list[str], first: bool) -> str | None:
    addresses = [o for o in operands if o.startswith("[")]
    if not addresses:
        return None
    return addresses[0] if first else addresses[-1]


# ---- a whole function

@dataclass
class Classified:
    func: Function
    instrs: list[Stmt]
    events: list[Event]
    prov: Provenance
    bar_ids: list[int | None] = field(default_factory=list)   # constant barrier id, if known
    # origin of each instruction's memory operand (subset of {'S','G','L','U','R'}), None if it has
    # none; graph.py uses it for cluster tags and P2 step 10 for buffer tags
    addr_origin: list[frozenset | None] = field(default_factory=list)


def classify_function(mod: Module, func: Function, symbols=None) -> Classified:
    prov = provenance(mod, func, symbols)
    instrs = func.instrs()
    events = [classify(s, prov) for s in instrs]
    bar_ids = []
    for s, e in zip(instrs, events):
        bar_id = None
        if e.sync == "bar" and e.bar_id is not None:
            if IMMEDIATE.match(e.bar_id):
                bar_id = immediate_value(e.bar_id)
            elif (reg := prov.key(e.bar_id, s.scope)) is not None:
                bar_id = prov.consts.get(reg)
        bar_ids.append(bar_id)
    addr_origin = [address_origin(s, prov) for s in instrs]
    return Classified(func, instrs, events, prov, bar_ids, addr_origin)

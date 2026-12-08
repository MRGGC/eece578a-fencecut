"""(Copied unchanged from stress/tilelang_fa/sasslib.py, itself a copy of tma-litmus/scripts/sasslib.py,
on 2026-12-04; keep the copies in step.) SASS parsing and memory/sync labelling shared by fence_zoo_sass.py and sass_check.py.

Two input formats:
    cuobjdump -sass <cubin>          -> parse_sass
    nvdisasm -c -gi -hex <cubin>     -> parse_nvdisasm (adds branch targets and inline frames)
"""
from __future__ import annotations

import re
from dataclasses import dataclass

INSN_RE = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;?\s*/\*\s*0x([0-9a-f]{16})\s*\*/")
HI_RE = re.compile(r"^\s*/\*\s*0x([0-9a-f]{16})\s*\*/\s*$")
CUOBJDUMP_FUNCTION_RE = re.compile(r"Function : (\S+)")
NVDISASM_SECTION_RE = re.compile(r"^\s*\.section\s+\.text\.([^,\s]+),")
NVDISASM_LABEL_RE = re.compile(r"^(\.L\w+):\s*$")
NVDISASM_FRAME_RE = re.compile(r'^\s*//## File "([^"]+)", line (\d+)')
LABEL_OPERAND_RE = re.compile(r"`\((\.L\w+)\)")
PADDING_BRANCH_RE = re.compile(r"BRA (0x[0-9a-f]+|`\(\.L\w+\))")

CTRL_SHIFT = 41
CTRL_MASK = 0x1FFFFF
SCOREBOARDS = 6
WAIT_ALL = (1 << SCOREBOARDS) - 1

DRAIN = "NOP(drain)"
CLOCK = "CLOCK"
GLOBALTIMER = "GLOBALTIMER"
MEM_PREFIX = ("LDS", "STS", "LDG.", "STG", "LDSM", "STSM", "LD.", "ST.", "ATOM", "RED", "MEMBAR", "FENCE",
              "BAR", "SYNCS", "UBLKCP", "UTMA", "DEPBAR", "CCTL", "ERRBAR", "CGAERRBAR", "UCGABAR")
# Non-bulk cp.async (P7 `mpa_ca`, docs/p7/sass-study.md §9): the copy -> LDGSTS, a global read whose write lands in
# shared memory (a shared write, not the global load that a bare "LDG" prefix would make it); commit_group, and
# wait_all's implicit commit -> LDGDEPBAR, of the DEPBAR class (it counts a group on SB0, which DEPBAR.LE waits on);
# cp.async.mbarrier.arrive -> ARRIVES.LDGSTSBAR, an mbarrier arrive. ptxas pads each LDGSTS with never-executed
# `@!PT LDS RZ, [RZ]` on the copy's own source line.
CP_ASYNC_COPY = "LDGSTS"
CP_ASYNC_COMMIT = "LDGDEPBAR"
CP_ASYNC_ARRIVE = "ARRIVES"
CP_ASYNC_PREFIX = (CP_ASYNC_COPY, CP_ASYNC_COMMIT, CP_ASYNC_ARRIVE)
NEVER_EXECUTED = "@!PT "
# Warpgroup MMA (wgmma): wgmma.fence -> WARPGROUP.ARRIVE, wgmma.wait_group -> WARPGROUP.DEPBAR, the MMA -> HGMMA
# (f16/bf16/tf32), IGMMA (integer), QGMMA (fp8), BGMMA (b1). Async-proxy readers of shared memory.
MMA_PREFIX = ("HGMMA", "IGMMA", "QGMMA", "BGMMA")
# Cluster barrier (P7 `cld`): barrier.cluster.arrive -> [MEMBAR.ALL.GPU; ERRBAR; CGAERRBAR;] UCGABAR_ARV,
# barrier.cluster.wait -> UCGABAR_WAIT; CCTL.IVALL.
CLUSTER_BARRIER_PREFIX = "UCGABAR"
WARPGROUP_PREFIX = "WARPGROUP"
# tcgen05 (sm_100a): tcgen05.mma -> UTCHMMA (and UTCQMMA, UTCIMMA, ... for other kinds), tcgen05.commit -> UTCBAR,
# tensor-memory allocation -> UTCATOMSWS.* and UVIRTCOUNT.*, tcgen05.ld/st -> LDTM/STTM.
TC_PREFIX = ("UTC", "UVIRTCOUNT", "LDTM", "STTM")
TC_ALLOC_PREFIX = ("UTCATOMSWS", "UVIRTCOUNT")
NOT_MEM = ("REDUX",)
LABELLED_PREFIX = MEM_PREFIX + CP_ASYNC_PREFIX + MMA_PREFIX + (WARPGROUP_PREFIX,) + TC_PREFIX


@dataclass(frozen=True)
class Ctrl:
    stall: int
    wr: int
    rd: int
    wait: int

    def waits(self) -> list[int]:
        return sbs(self.wait)

    def sets(self, sb: int) -> bool:
        return sb in (self.wr, self.rd)


@dataclass(frozen=True)
class Frame:
    path: str
    line: int


@dataclass
class Insn:
    addr: int
    text: str
    op: str
    ctrl: Ctrl
    target: int | None = None
    frames: tuple[Frame, ...] = ()


@dataclass(frozen=True)
class MemOp:
    insn: Insn
    lab: str


def decode_ctrl(hi: int) -> Ctrl:
    """Control bits of a 128-bit Volta+ instruction (bits 105..125, i.e. hi >> 41).

    Layout as documented by CuAssembler / maxas for sm_70..sm_90: stall[3:0], yield[4],
    write-barrier[7:5], read-barrier[10:8], wait-mask[16:11], reuse[20:17].
    Barrier index 7 means "none". Assumed (not verified) to be unchanged on sm_100/sm_120.
    """
    c = (hi >> CTRL_SHIFT) & CTRL_MASK
    return Ctrl(stall=c & 0xF, wr=(c >> 5) & 7, rd=(c >> 8) & 7, wait=(c >> 11) & WAIT_ALL)


def sbs(mask: int) -> list[int]:
    return [i for i in range(SCOREBOARDS) if mask >> i & 1]


def make_insn(addr: int, text: str, hi: int, frames: tuple[Frame, ...] = ()) -> Insn:
    toks = text.split()
    predicated = bool(toks) and toks[0].startswith("@") and len(toks) > 1
    op = toks[1] if predicated else (toks[0] if toks else "")
    return Insn(addr=addr, text=text, op=op, ctrl=decode_ctrl(hi), frames=frames)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().rstrip(";").strip())


def drop_padding(insns: list[Insn]) -> None:
    while insns and (insns[-1].op == "NOP" or PADDING_BRANCH_RE.fullmatch(insns[-1].text)):
        insns.pop()


def parse_sass(text: str) -> dict[str, list[Insn]]:
    """{function: [Insn, ...]} from cuobjdump -sass output."""
    funcs: dict[str, list[Insn]] = {}
    cur, pending = None, None
    for line in text.splitlines():
        m = CUOBJDUMP_FUNCTION_RE.search(line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            pending = None
            continue
        if cur is None:
            continue
        m = INSN_RE.search(line)
        if m:
            pending = (int(m.group(1), 16), normalize(m.group(2)))
            continue
        m = HI_RE.match(line)
        if m and pending is not None:
            funcs[cur].append(make_insn(*pending, int(m.group(1), 16)))
            pending = None
    for insns in funcs.values():
        drop_padding(insns)
    return funcs


def parse_nvdisasm(text: str) -> dict[str, list[Insn]]:
    """{kernel: [Insn, ...]} from nvdisasm -c -gi -hex output, with branch targets and inline frames.

    Each `//## File` block lists one frame per line, innermost first; it applies to every
    instruction up to the next block.
    """
    return {name: parse_nvdisasm_kernel(lines) for name, lines in split_text_sections(text)}


def split_text_sections(text: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        m = NVDISASM_SECTION_RE.match(line)
        if m:
            sections.append((m.group(1), []))
        elif sections:
            sections[-1][1].append(line)
    return sections


def parse_nvdisasm_kernel(lines: list[str]) -> list[Insn]:
    insns: list[Insn] = []
    label_addr: dict[str, int] = {}
    frames: tuple[Frame, ...] = ()
    in_frame_block = False
    pending_labels: list[str] = []
    pending = None
    for line in lines:
        m = NVDISASM_FRAME_RE.match(line)
        if m:
            frames = (frames if in_frame_block else ()) + (Frame(m.group(1), int(m.group(2))),)
            in_frame_block = True
            continue
        in_frame_block = False
        m = NVDISASM_LABEL_RE.match(line)
        if m:
            pending_labels.append(m.group(1))
            continue
        m = INSN_RE.search(line)
        if m:
            pending = (int(m.group(1), 16), normalize(m.group(2)))
            label_addr.update((name, pending[0]) for name in pending_labels)
            pending_labels = []
            continue
        m = HI_RE.match(line)
        if m and pending is not None:
            insns.append(make_insn(*pending, int(m.group(1), 16), frames))
            pending = None
    resolve_targets(insns, label_addr)
    drop_padding(insns)
    return insns


def resolve_targets(insns: list[Insn], label_addr: dict[str, int]) -> None:
    for insn in insns:
        m = LABEL_OPERAND_RE.search(insn.text)
        if m:
            insn.target = label_addr.get(m.group(1))


def barrier_immediate(insn: Insn) -> str | None:
    operands = insn.text.split(insn.op, 1)[1].split(",")
    first = operands[0].strip()
    return first if first.startswith("0x") else None


def label(ins: Insn) -> str | None:
    """Memory/sync label of an instruction, or None if it is irrelevant for ordering."""
    op = ins.op
    if ins.text.startswith(NEVER_EXECUTED):
        return None
    if op == "NOP":
        return DRAIN if ins.ctrl.wait == WAIT_ALL else None
    if op.split(".")[0] in ("CS2R", "CS2UR", "S2UR") and "SR_CLOCK" in ins.text:
        return CLOCK
    if op in ("S2UR", "CS2R") and "SR_GLOBALTIMER" in ins.text:
        return GLOBALTIMER
    if op.startswith("BAR."):
        imm = barrier_immediate(ins)
        return f"{op} {imm}" if imm else op
    if op.startswith(LABELLED_PREFIX) and not op.startswith(NOT_MEM):
        return op
    return None


def memseq(insns: list[Insn]) -> list[MemOp]:
    """Labelled instructions in order; consecutive clock reads (a delay loop) count once."""
    out: list[MemOp] = []
    for i in insns:
        lab = label(i)
        if lab is None:
            continue
        if lab == CLOCK and out and out[-1].lab == CLOCK:
            continue
        out.append(MemOp(i, lab))
    return out

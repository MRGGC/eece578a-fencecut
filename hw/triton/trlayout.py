"""Kernel parameter layout of Triton 3.9 kernels (stdlib only; shipped to the GPU worker).

Three independent descriptions of one kernel's parameters must agree before anything is launched:

  1. the PTX `.entry` parameter list (parse_entry), what ptxas compiled;
  2. Triton 3.9's host-side expansion of the signature (expand_signature): every
     `tensordesc<T[b0, b1]>` becomes a by-value 128-byte CUtensorMap followed by ndim i32 shapes and
     ndim i64 strides (triton/backends/driver.py `_expand_descriptor` with tensordesc metadata),
     every non-constexpr argument keeps its place, and two trailing pointers follow (global and
     profile scratch, NULL when their sizes are 0; triton/backends/nvidia/driver.py CudaLauncher);
  3. the cubin's own parameter table (kparams): the `EIATTR_KPARAM_INFO` records of the
     `.nv.info.<entry>` ELF section (ordinal, offset, size, pointer space), which is what the driver
     uses to copy `kernelParams` into the constant bank.

check_layout compares 1 and 2 (types, sizes, alignment, pointer-ness, order) and returns the slots;
check_kparams compares the slots with 3. pack() turns role -> value into the ctypes objects of a
launch, each exactly the slot's size, and image() lays their bytes out at the cubin's offsets: the
bytes the kernel sees. echo_ptx() is a kernel with the same parameter list that stores those bytes
to global memory (its output pointer is the last parameter); run.py JIT-loads it and compares.
"""
from __future__ import annotations

import ctypes
import re
import struct
from dataclasses import dataclass

# ---------------------------------------------------------------- PTX .entry

ENTRY_RE = re.compile(r"\.entry\s+([\w$]+)\s*\(([^)]*)\)", re.S)
PARAM_RE = re.compile(
    r"^\s*\.param\s+(?:\.align\s+(?P<align>\d+)\s+)?\.(?P<type>[a-z]+\d+)"
    r"(?P<ptr>\s+\.ptr(?:\s+\.(?P<space>global|shared|const|local))?(?:\s+\.align\s+(?P<palign>\d+))?)?"
    r"\s+(?P<name>[\w$]+)(?:\[(?P<n>\d+)\])?\s*$")
TYPE_BYTES = {"b8": 1, "u8": 1, "s8": 1, "b16": 2, "u16": 2, "s16": 2, "f16": 2, "b32": 4, "u32": 4, "s32": 4,
              "f32": 4, "b64": 8, "u64": 8, "s64": 8, "f64": 8}


@dataclass(frozen=True)
class PtxParam:
    name: str
    type: str          # PTX type without the dot (u32, f32, u64, b8)
    count: int         # array length (1 for a scalar)
    align: int         # .align, or the type size
    ptr: bool          # `.ptr` attribute (a pointer to global memory)
    decl: str          # the declaration as written (without the trailing comma)

    @property
    def size(self) -> int:
        return TYPE_BYTES[self.type] * self.count


def parse_entry(ptx: str, entry: str | None = None) -> tuple[str, list[PtxParam]]:
    """(entry name, parameters) of the first `.entry` (or the one named `entry`)."""
    for m in ENTRY_RE.finditer(ptx):
        if entry is not None and m.group(1) != entry:
            continue
        params = []
        for raw in m.group(2).split(","):
            raw = raw.strip()
            if not raw:
                continue
            p = PARAM_RE.match(raw)
            if p is None:
                raise ValueError(f"unparsed .param declaration: {raw!r}")
            t = p.group("type")
            if t not in TYPE_BYTES:
                raise ValueError(f"unknown .param type .{t} in {raw!r}")
            count = int(p.group("n")) if p.group("n") else 1
            align = int(p.group("align")) if p.group("align") else TYPE_BYTES[t]
            params.append(PtxParam(p.group("name"), t, count, align, bool(p.group("ptr")), raw))
        return m.group(1), params
    raise ValueError(f"no .entry {entry or ''} in the PTX")


def entry_header(ptx: str, entry: str | None = None) -> str:
    """The `.entry NAME( ... )` text: two PTX files with equal headers have equal parameter lists."""
    for m in ENTRY_RE.finditer(ptx):
        if entry is None or m.group(1) == entry:
            return m.group(0)
    raise ValueError(f"no .entry {entry or ''} in the PTX")


def reqntid(ptx: str) -> int | None:
    m = re.search(r"\.reqntid\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?", ptx)
    if not m:
        return None
    n = 1
    for g in m.groups():
        n *= int(g) if g else 1
    return n


# ---------------------------------------------------------------- Triton's signature expansion

DESC_RE = re.compile(r"tensordesc(?:_im2col)?<([^[>]*)\[([^\]]*)\]")
# Triton type -> (PTX type, size, alignment, pointer); i1/i8/i16 do not occur in the corpus.
TRITON_PTX = {"i32": ("u32", 4, 4, False), "u32": ("u32", 4, 4, False), "i64": ("u64", 8, 8, False),
              "u64": ("u64", 8, 8, False), "fp32": ("f32", 4, 4, False), "f32": ("f32", 4, 4, False),
              "nvTmaDesc": ("b8", 128, 64, False)}
SCRATCH = ("global_scratch", "profile_scratch")


@dataclass(frozen=True)
class Slot:
    """One kernel parameter as the launcher fills it."""
    role: str          # "a_desc.tmap", "a_desc.shape0", "a_desc.stride1", "M", "global_scratch", ...
    kind: str          # "tmap" | "u32" | "u64" | "f32" | "ptr"
    size: int
    align: int
    ptx_name: str = ""


def expand_signature(signature: dict, tensordesc_meta: list | None) -> list[tuple[str, str]]:
    """(role, Triton type) per kernel parameter, in order, as Triton 3.9's launcher passes them."""
    if not tensordesc_meta:
        raise ValueError("no tensordesc metadata: Triton would decompose the descriptors (not supported)")
    out = []
    ndesc = 0
    for name, ty in signature.items():
        if ty == "constexpr":
            continue
        m = DESC_RE.match(ty)
        if m:
            rank = re.search(r",input_rank=(\d+)", ty)
            ndim = int(rank.group(1)) if rank else m.group(2).count(",") + 1
            out.append((f"{name}.tmap", "nvTmaDesc"))
            out += [(f"{name}.shape{i}", "i32") for i in range(ndim)]
            out += [(f"{name}.stride{i}", "i64") for i in range(ndim)]
            ndesc += 1
        else:
            out.append((name, ty))
    if ndesc != len(tensordesc_meta):
        raise ValueError(f"{ndesc} tensor descriptors in the signature, {len(tensordesc_meta)} in the metadata")
    out += [(s, "*i8") for s in SCRATCH]
    return out


def _expected(ty: str) -> tuple[str, int, int, bool]:
    if ty.startswith("*"):
        return ("u64", 8, 8, True)
    if ty not in TRITON_PTX:
        raise ValueError(f"Triton type {ty!r} not supported by this launcher")
    return TRITON_PTX[ty]


def _kind(ty: str) -> str:
    if ty.startswith("*"):
        return "ptr"
    return {"nvTmaDesc": "tmap", "i32": "u32", "u32": "u32", "i64": "u64", "u64": "u64", "fp32": "f32",
            "f32": "f32"}[ty]


def check_layout(ptx_params: list[PtxParam], signature: dict, tensordesc_meta: list | None) -> list[Slot]:
    """The slots of the kernel, after checking the PTX parameter list against Triton's expansion of
    the signature, parameter by parameter. Raises ValueError with every difference."""
    exp = expand_signature(signature, tensordesc_meta)
    bad = []
    if len(exp) != len(ptx_params):
        bad.append(f"{len(ptx_params)} PTX parameters, Triton's signature expands to {len(exp)}")
    slots = []
    for i, ((role, ty), p) in enumerate(zip(exp, ptx_params)):
        t, size, align, ptr = _expected(ty)
        got = (p.type, p.size, p.align, p.ptr)
        if got != (t, size, align, ptr):
            bad.append(f"param {i} {p.name} ({p.decl}): expected {role} as .{t} size {size} align {align} "
                       f"ptr {ptr}, got .{p.type} size {p.size} align {p.align} ptr {p.ptr}")
        slots.append(Slot(role, _kind(ty), size, align, p.name))
    if bad:
        raise ValueError("parameter layout mismatch:\n  " + "\n  ".join(bad))
    return slots


# ---------------------------------------------------------------- the cubin's parameter table

EIATTR_KPARAM_INFO = 0x17
EIATTR_PARAM_CBANK = 0x0A
EIATTR_CBANK_PARAM_SIZE = 0x19
EIFMT_SVAL = 4


@dataclass(frozen=True)
class KParam:
    ordinal: int
    offset: int
    size: int
    space: int         # 4 for a `.ptr .global` pointer, else 0 (as cuobjdump -elf prints it)


def _elf_sections(data: bytes) -> dict[str, bytes]:
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a 64-bit little-endian ELF (cubin)")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    secs = []
    for i in range(shnum):
        name, _typ, _flags, _addr, off, size = struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize)
        secs.append((name, off, size))
    stroff = secs[shstrndx][1]
    out = {}
    for name, off, size in secs:
        end = data.index(b"\0", stroff + name)
        out[data[stroff + name:end].decode()] = data[off:off + size]
    return out


def kparams(cubin: bytes, entry: str) -> dict:
    """{"params": [KParam by ordinal], "cbank_size": bytes or None, "cbank_base": offset or None}
    from the `.nv.info.<entry>` section of a cubin."""
    secs = _elf_sections(cubin)
    sec = secs.get(f".nv.info.{entry}")
    if sec is None:
        raise ValueError(f"cubin has no .nv.info.{entry} section")
    params, size, base = {}, None, None
    p = 0
    while p + 4 <= len(sec):
        fmt, attr, val = struct.unpack_from("<BBH", sec, p)
        p += 4
        if fmt == EIFMT_SVAL:
            payload = sec[p:p + val]
            p += val
            if attr == EIATTR_KPARAM_INFO:
                _index, ordinal, offset, flags = struct.unpack("<IHHI", payload)
                params[ordinal] = KParam(ordinal, offset, (flags >> 18) & 0x3FFF, (flags >> 8) & 0xF)
            elif attr == EIATTR_PARAM_CBANK and len(payload) >= 8:
                _sec, base, _size = struct.unpack_from("<IHH", payload)
        elif attr == EIATTR_CBANK_PARAM_SIZE:
            size = val
    ordered = [params[i] for i in sorted(params)]
    if [k.ordinal for k in ordered] != list(range(len(ordered))):
        raise ValueError(f"KPARAM_INFO ordinals are not 0..n-1: {sorted(params)}")
    return {"params": ordered, "cbank_size": size, "cbank_base": base}


def check_kparams(slots: list[Slot], table: dict) -> list[str]:
    """Differences between the slots and the cubin's parameter table (empty = consistent): count,
    size of each parameter, pointer space, offsets in order and inside the bank."""
    ks = table["params"]
    bad = []
    if len(ks) != len(slots):
        bad.append(f"cubin has {len(ks)} parameters, the layout {len(slots)}")
    end = 0
    for s, k in zip(slots, ks):
        if k.size != s.size:
            bad.append(f"param {k.ordinal} {s.role}: cubin size {k.size} != {s.size}")
        if (k.space == 4) != (s.kind == "ptr"):
            bad.append(f"param {k.ordinal} {s.role}: cubin pointer space {k.space}, slot kind {s.kind}")
        if k.offset < end:
            bad.append(f"param {k.ordinal} {s.role}: offset {k.offset} overlaps the previous parameter (end {end})")
        if table.get("cbank_base") is not None and (table["cbank_base"] + k.offset) % s.align:
            bad.append(f"param {k.ordinal} {s.role}: bank address {table['cbank_base'] + k.offset} not "
                       f"{s.align}-aligned")
        end = k.offset + k.size
    if table.get("cbank_size") is not None and end > table["cbank_size"]:
        bad.append(f"parameters end at {end} > the bank size {table['cbank_size']}")
    return bad


# ---------------------------------------------------------------- packing

class TensorMap(ctypes.Structure):
    _fields_ = [("opaque", ctypes.c_uint64 * 16)]


CTYPE = {"u32": ctypes.c_uint32, "u64": ctypes.c_uint64, "f32": ctypes.c_float, "ptr": ctypes.c_uint64}


def pack(slots: list[Slot], values: dict) -> list:
    """ctypes objects for the launch, one per slot, each exactly slot.size bytes. values: role ->
    int / float / TensorMap (a scratch pointer may be omitted: NULL)."""
    out = []
    for s in slots:
        if s.role in values:
            v = values[s.role]
        elif s.role in SCRATCH:
            v = 0
        else:
            raise KeyError(f"no value for parameter {s.role}")
        if s.kind == "tmap":
            if ctypes.sizeof(v) != 128:
                raise TypeError(f"{s.role}: a tensor map must be 128 bytes, got {ctypes.sizeof(v)}")
            obj = v
        else:
            obj = CTYPE[s.kind](v)
            if s.kind == "u32" and not (-(1 << 31) <= v < (1 << 32)):
                raise OverflowError(f"{s.role}: {v} does not fit 32 bits")
        if ctypes.sizeof(obj) != s.size:
            raise TypeError(f"{s.role}: packed {ctypes.sizeof(obj)} bytes, the parameter has {s.size}")
        out.append(obj)
    return out


def image(objs: list, table: dict) -> bytes:
    """The parameter bank as the kernel sees it: each packed object's bytes at its cubin offset
    (gaps zero), up to the end of the last parameter."""
    ks = table["params"]
    end = max(k.offset + k.size for k in ks) if ks else 0
    buf = bytearray(end)
    for obj, k in zip(objs, ks):
        raw = ctypes.string_at(ctypes.addressof(obj), ctypes.sizeof(obj))
        buf[k.offset:k.offset + k.size] = raw
    return bytes(buf)


def masked_image(slots: list[Slot], table: dict, img: bytes) -> bytes:
    """`img` with the bytes outside every parameter zeroed (what an echo kernel can report)."""
    out = bytearray(len(img))
    for k in table["params"]:
        out[k.offset:k.offset + k.size] = img[k.offset:k.offset + k.size]
    return bytes(out)


# ---------------------------------------------------------------- echo kernel

ECHO_ENTRY = "fc_param_echo"


def echo_ptx(ptx_params: list[PtxParam], table: dict) -> str:
    """A kernel with the same parameter list (renamed) that stores every parameter's bytes at its
    cubin offset into the buffer passed as the last parameter (a pointer). PTX 7.8 for sm_80, so the
    driver JIT-compiles it for any GPU from Ampere on (the laptop's sm_89 included). Run it with one
    thread; the buffer must hold max(offset + size) bytes and be zeroed first."""
    if not ptx_params or not ptx_params[-1].ptr:
        raise ValueError("the last parameter must be a pointer (the echo writes through it)")
    names = [f"fc_p{i}" for i in range(len(ptx_params))]
    decls = []
    for p, n in zip(ptx_params, names):
        d = re.sub(r"(?<=\s)" + re.escape(p.name) + r"(?=\s*(\[|$))", n, p.decl)
        if n not in d:
            raise ValueError(f"could not rename {p.decl!r}")
        decls.append("\t" + d)
    body = [f"\tld.param.u64 %rd1, [{names[-1]}];", "\tcvta.to.global.u64 %rd1, %rd1;"]
    for p, n, k in zip(ptx_params, names, table["params"]):
        if p.size != k.size:
            raise ValueError(f"{p.name}: PTX size {p.size} != cubin size {k.size}")
        if p.size % 4:
            raise ValueError(f"{p.name}: size {p.size} is not a multiple of 4")
        if p.count == 1 and p.size == 8:
            body.append(f"\tld.param.b64 %rd2, [{n}];")
            body.append("\tmov.b64 {%r1, %r2}, %rd2;")
            body.append(f"\tst.global.b32 [%rd1+{k.offset}], %r1;")
            body.append(f"\tst.global.b32 [%rd1+{k.offset + 4}], %r2;")
        else:
            for c in range(0, p.size, 4):
                body.append(f"\tld.param.b32 %r1, [{n}+{c}];")
                body.append(f"\tst.global.b32 [%rd1+{k.offset + c}], %r1;")
    return ("//\n// fencecut P7: parameter echo kernel (hw/triton/trlayout.py)\n//\n"
            ".version 7.8\n.target sm_80\n.address_size 64\n\n"
            f".visible .entry {ECHO_ENTRY}(\n" + ",\n".join(decls) + "\n)\n.reqntid 1, 1, 1\n{\n"
            "\t.reg .b32 %r<4>;\n\t.reg .b64 %rd<4>;\n\n" + "\n".join(body) + "\n\tret;\n}\n")


def summary(slots: list[Slot]) -> str:
    """One line: the slots in order, tensor descriptors folded (for reports)."""
    out, i = [], 0
    while i < len(slots):
        s = slots[i]
        if s.kind == "tmap":
            base = s.role.split(".")[0]
            j = i + 1
            while j < len(slots) and slots[j].role.startswith(base + ".") and slots[j].kind != "tmap":
                j += 1
            inner = [x.kind for x in slots[i + 1:j]]
            out.append(f"{base}=CUtensorMap[128]+{'+'.join(inner)}")
            i = j
        else:
            out.append(f"{s.role}:{s.kind}")
            i += 1
    return ", ".join(out)

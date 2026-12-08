"""Pure-Python parts of the PTX-swap kit (hw/ptxswap/kit.py); stdlib only, unit-tested in
tests/test_ptxswap.py.

The kit builds one host program per kernel in the CUDA 13.5 container with `nvcc --keep`, records
the step list with `nvcc -dryrun`, and rebuilds each device-code variant by replaying the steps from
`ptxas -arch=<arch>` onward on a copy of the kept intermediates in which only the arch-specific PTX
is replaced (generalized from stress/hw_demo/cutlass/replay.py, which was fixed to coop_c1/sm_90a).
"""
from __future__ import annotations

import difflib
import hashlib
import pathlib
import re
import shlex

# files a replay regenerates (from ptxas onward), and cicc/cudafe inputs read only before ptxas
REGENERATED = re.compile(r"(\.cubin|\.fatbin|\.fatbin\.c|\.o)$|_dlink\.")
UNUSED = re.compile(r"\.(ii|gpu)$")
ENV_LINE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
FILE_LINE = re.compile(r"^\s*\.file\s")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------------- flags and names

def flags_from_corpus_cmd(cmd: list[str]) -> tuple[list[str], str, str]:
    """(flags, source, arch) of a corpus/out/<suite>/meta.json command
    (`nvcc -arch=A -ptx ... -o OUT SRC`): the flags without nvcc, -ptx, -o OUT and the source."""
    words = list(cmd)
    if not words or pathlib.Path(words[0]).name != "nvcc":
        raise ValueError(f"not an nvcc command: {words[:3]}")
    words = words[1:]
    source = words.pop()
    if not source.endswith(".cu"):
        raise ValueError(f"the last word is not a .cu source: {source}")
    if "-o" in words:
        i = words.index("-o")
        del words[i:i + 2]
    words = [w for w in words if w != "-ptx"]
    arch = next((w.split("=", 1)[1] for w in words if w.startswith("-arch=")), None)
    if arch not in ("sm_90a", "sm_100a"):
        raise ValueError(f"arch {arch!r}: the kit handles sm_90a and sm_100a")
    return words, source, arch


def compute_of(arch: str) -> str:
    """sm_90a -> compute_90a."""
    if not re.fullmatch(r"sm_\d+a", arch):
        raise ValueError(f"arch {arch!r}")
    return "compute_" + arch[3:]


def kept_ptx_name(source: str, arch: str) -> str:
    """The arch-specific PTX that `nvcc --keep` keeps: <stem>.compute_90a.ptx."""
    return f"{pathlib.Path(source).stem}.{compute_of(arch)}.ptx"


def kept_cubin_name(source: str, arch: str) -> str:
    return f"{pathlib.Path(source).stem}.{compute_of(arch)}.{arch}.cubin"


def build_cmd(flags: list[str], source: str, binary: str, keep_dir: str | None) -> list[str]:
    """The nvcc command of a full build: the corpus flags, static cudart (the worker image has no
    CUDA toolkit), -o binary, optionally --keep --keep-dir."""
    cmd = ["nvcc", *flags, "-cudart", "static", "-o", binary]
    if keep_dir is not None:
        cmd += ["--keep", "--keep-dir", keep_dir]
    return cmd + [source]


# ---------------------------------------------------------------------------------- dryrun / replay

def dryrun_lines(text: str) -> list[str]:
    """The step and environment lines of `nvcc -dryrun` output (stderr lines '#$ ...')."""
    return [line[3:].rstrip("\n") for line in text.splitlines() if line.startswith("#$ ")]


def retarget(lines: list[str], src_dir: str, dst_dir: str) -> list[str]:
    """The step list of the same build in another directory: every occurrence of src_dir (the
    original build's directory, which holds its keep dir and binary) replaced by dst_dir."""
    if not src_dir or src_dir == dst_dir:
        return list(lines)
    src_dir, dst_dir = src_dir.rstrip("/") + "/", dst_dir.rstrip("/") + "/"
    return [line.replace(src_dir, dst_dir) for line in lines]


def replay_steps(lines: list[str], arch: str, keep_dir: str, ptx_name: str) -> tuple[list[str], list[str]]:
    """(exports, steps): PATH / LD_LIBRARY_PATH exports and every step from `ptxas -arch=<arch>`
    on (ptxas -> fatbinary -> host compile -> nvlink -> fatbinary -> link). The first step must read
    <keep_dir>/<ptx_name>."""
    env = [line for line in lines if ENV_LINE.match(line)]
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith(f"ptxas -arch={arch} "))
    except StopIteration:
        raise ValueError(f"no 'ptxas -arch={arch}' step in the dryrun") from None
    steps = [line for line in lines[start:] if line not in env]
    want = f"{keep_dir.rstrip('/')}/{ptx_name}"
    if want not in steps[0]:
        raise ValueError(f"the ptxas step does not read {want}: {steps[0][:300]}")
    if sum(s.startswith("ptxas ") for s in steps) != 1:
        raise ValueError("more than one ptxas step after the arch-specific one")
    exports = [f"export {line}" for line in env if line.startswith(("PATH=", "LD_LIBRARY_PATH="))]
    return exports, steps


def ship_steps(steps: list[str], arch: str, fatbin_name: str) -> list[str]:
    """The replay of a shipped binary: the same steps, except that the fatbinary step creating
    <fatbin_name> (not the dlink one) leaves out the arch-specific PTX image (the only image besides
    the cubin that differs between variants) and stores every image uncompressed
    (--compress-mode=none). The cubin is the same; only its packaging changes, so that xz can share
    the bytes of a kernel's variants in the job bundle (nvcc's compressed fatbins differ completely
    after the first changed byte). The ELF image is then embedded byte for byte."""
    image = re.compile(r'\s+"--image3=kind=ptx,sm=' + re.escape(arch[3:]) + r',file=[^"]*"')
    out, done = [], 0
    for s in steps:
        if s.startswith("fatbinary ") and f'--create="' in s and s.split('--create="', 1)[1].split('"', 1)[0].endswith(
                "/" + fatbin_name):
            new, n = image.subn("", s)
            if n != 1:
                raise ValueError(f"expected one {arch} PTX image in the fatbinary step, found {n}")
            new = new.replace(" -64 ", " -64 --compress-mode=none ", 1)
            if "--compress-mode=none" not in new:
                raise ValueError("no ' -64 ' in the fatbinary step")
            out.append(new)
            done += 1
        else:
            out.append(s)
    if done != 1:
        raise ValueError(f"expected one fatbinary step creating {fatbin_name}, found {done}")
    return out


def replay_script(exports: list[str], steps: list[str]) -> str:
    return "\n".join(["set -e", *exports, "set -x", *steps, ""])


def step_names(steps: list[str]) -> list[str]:
    out = []
    for s in steps:
        try:
            out.append(pathlib.Path(shlex.split(s)[0]).name)
        except ValueError:
            out.append(s.split()[0])
    return out


def copy_intermediates(src_keep: pathlib.Path, dst_keep: pathlib.Path, ptx_name: str,
                       ptx_bytes: bytes) -> list[str]:
    """Copy the original build's kept intermediates into dst_keep, minus the files the replay
    regenerates and the cicc/cudafe inputs, then write `ptx_bytes` as <ptx_name>. #line
    directives in the host files name the keep dir; they are pointed at the new one (no effect on
    code). Returns the copied names."""
    dst_keep.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in sorted(src_keep.iterdir()):
        if not f.is_file() or REGENERATED.search(f.name) or UNUSED.search(f.name) or f.name == ptx_name:
            continue
        data = f.read_bytes()
        if f.name.endswith((".c", ".cpp")):
            data = data.replace(str(src_keep).encode(), str(dst_keep).encode())
        (dst_keep / f.name).write_bytes(data)
        copied.append(f.name)
    (dst_keep / ptx_name).write_bytes(ptx_bytes)
    return copied


# ---------------------------------------------------------------------------------- PTX identity

LOC = re.compile(r"^\s*\.loc\s+(\d+)\s+\d+\s+\d+(.*)$")
FILE_NUM = re.compile(r'^\s*\.file\s+(\d+)\s+"([^"]*)"')
HOST_HEADER = re.compile(r"^/usr/include/")


def ptx_identity(kept: str, corpus: str) -> dict:
    """Compare the container's kept PTX with the corpus PTX.

    `only_file_lines`: every differing line is a `.file` directive (the CUDA install path,
    /usr/local/cuda vs /opt/cuda), which feeds only line info; the line count is equal and every
    other line is identical.
    `only_debug_info` (weaker, reported separately): the line count is equal and every differing
    line pair, position by position, is either two `.file` lines with the same file number, or two
    `.loc` lines that differ only in line and column of the same file number, where that file is a
    host C++ header (/usr/include/...: the container's gcc 13 libstdc++ vs the corpus host's gcc 16;
    std::min/max moved by a line). Debug line info only: no instruction, label or operand differs.
    """
    la, lb = kept.splitlines(), corpus.splitlines()
    diff = [l for l in difflib.unified_diff(la, lb, lineterm="", n=0)
            if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    other = [l for l in diff if not FILE_LINE.match(l[1:])]
    debug_only = len(la) == len(lb)
    loc_lines = 0
    files_a = {m.group(1): m.group(2) for l in la if (m := FILE_NUM.match(l))}
    if debug_only:
        for x, y in zip(la, lb):
            if x == y:
                continue
            fx, fy = FILE_NUM.match(x), FILE_NUM.match(y)
            if fx and fy and fx.group(1) == fy.group(1):
                continue
            lx, ly = LOC.match(x), LOC.match(y)
            if lx and ly and lx.group(1) == ly.group(1) and lx.group(2) == ly.group(2) \
                    and HOST_HEADER.match(files_a.get(lx.group(1), "")):
                loc_lines += 1
                continue
            debug_only = False
            break
    return {"identical": kept == corpus, "changed_lines": len(diff), "same_line_count": len(la) == len(lb),
            "only_file_lines": len(la) == len(lb) and not other, "only_debug_info": debug_only,
            "loc_lines_differing": loc_lines, "non_file_diff": other[:20], "diff": diff[:20]}


def ptx_accepted(ident: dict) -> bool:
    return ident["identical"] or ident["only_file_lines"] or ident["only_debug_info"]


# the one line a -DFENCECUT_PROF build of corpus/src/cutlass_gemm.cu adds to the device PTX (P7)
PROF_DECL = re.compile(r"^\.global \.align 8 \.b8 __fencecut_prof\[32768\];$")


def prof_decl_identity(kept: str, corpus: str) -> dict:
    """The PTX of a -DFENCECUT_PROF build against the corpus PTX (P7): exactly one line must be the
    counter array's declaration (PROF_DECL); with it removed, the rest is compared by ptx_identity.
    `accepted`: one declaration and the rest identical, or different in `.file` lines / host-header
    debug info only (as P6 accepted for the container's kept PTX)."""
    lines = kept.split("\n")
    at = [i for i, line in enumerate(lines) if PROF_DECL.match(line)]
    res: dict = {"decl_lines": len(at), "decl_line": at[0] + 1 if len(at) == 1 else None,
                 "corpus_has_decl": any(PROF_DECL.match(line) for line in corpus.split("\n"))}
    if len(at) != 1 or res["corpus_has_decl"]:
        res.update(accepted=False, identical=False, why="the declaration must occur once, and only in the build")
        return res
    ident = ptx_identity("\n".join(lines[:at[0]] + lines[at[0] + 1:]), corpus)
    res.update(ident)
    res["accepted"] = ptx_accepted(ident)
    return res


# ---------------------------------------------------------------------------------- SASS

def fence_sites(funcs: dict) -> dict[str, dict]:
    """{function: {"fence_view_async": [addr hex], "fence_count": n, "insns": n}} from
    sasslib-parsed SASS ({name: [Insn]}, Insn.addr / Insn.text)."""
    out = {}
    for name, insns in funcs.items():
        addrs = [hex(i.addr) for i in insns if "FENCE.VIEW.ASYNC" in i.text]
        out[name] = {"fence_view_async": addrs, "fence_count": len(addrs), "insns": len(insns)}
    return out


# ---------------------------------------------------------------------------------- manifest

def manifest(root: pathlib.Path, files: list[str] | None = None) -> dict[str, str]:
    """{relative path: sha256} of `files` (relative to root) or of every file under root."""
    root = pathlib.Path(root)
    if files is None:
        files = sorted(str(p.relative_to(root)) for p in root.rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts)
    return {f: sha256(root / f) for f in files}


def check_manifest(root: pathlib.Path, want: dict[str, str]) -> list[str]:
    """Problems: files missing under root or with another sha256."""
    problems = []
    for rel, h in sorted(want.items()):
        p = pathlib.Path(root) / rel
        if not p.is_file():
            problems.append(f"{rel}: missing")
        elif sha256(p) != h:
            problems.append(f"{rel}: sha256 differs")
    return problems

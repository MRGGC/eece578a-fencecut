"""The CUDA tools fencecut calls on its outputs, and the shared corpus iterator.

    files = corpus_files(suites=["litmus"])           # sorted, the heavy CUTLASS files last
    argv = ptxas_command(files[0])                    # the producer's ptxas flags
    res = assemble(new_ptx, files[0].arch, out_dir, argv=argv)
    sass = sass_functions(res.cubin)                  # {function: [SASS instruction text]}

Every ptxas / cuobjdump / nvdisasm call runs under scripts/capped.sh (a cgroup memory cap, no
swap): an uncapped compile crashed the laptop once. `ptxas_command` reproduces the producer's
assembler step: for the nvcc suites, the ptxas line that `nvcc -dryrun` prints for the corpus
command (as scripts/check_ptxas.py does); for Triton, the command Triton recorded in its meta.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import sasslib

ROOT = Path(__file__).resolve().parents[1]
CAPPED = ROOT / "scripts" / "capped.sh"
HEAVY_LAST = ("cutlass_ex88", "cutlass_ex77")

COMPILING_RE = re.compile(r"Compiling (?:entry )?function '([^']+)'")
PROPERTIES_RE = re.compile(r"Function properties for (\S+)")
REGISTERS_RE = re.compile(r"Used (\d+) registers")
SPILLS_RE = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")


# ---- corpus

@dataclass
class CorpusFile:
    path: Path      # absolute path of the .ptx
    suite: str      # 'litmus', 'cutlass', ...
    name: str       # file name without '.<arch>.ptx', e.g. 'cutlass_ex49'
    arch: str       # 'sm_90a' or 'sm_100a'
    meta: dict      # the file's entry in <suite>/meta.json

    @property
    def key(self) -> str:
        """'cutlass/cutlass_ex49.sm_90a'."""
        return f"{self.suite}/{self.name}.{self.arch}"


def _heavy_rank(filename: str) -> int:
    return next((i + 1 for i, h in enumerate(HEAVY_LAST) if filename.startswith(h)), 0)


def corpus_files(root: Path = Path("corpus/out"), suites=None, heavy_last: bool = True) -> list[CorpusFile]:
    """Every corpus/out/<suite>/<name>.<arch>.ptx listed in its suite's meta.json, sorted by path,
    with ex88 and ex77 last when `heavy_last` (as scripts/check_corpus.py orders them). A relative
    `root` is taken from the repository root."""
    root = root if root.is_absolute() else ROOT / root
    out = []
    for meta_path in sorted(root.glob("*/meta.json")):
        suite = meta_path.parent.name
        if suites is not None and suite not in suites:
            continue
        files = json.loads(meta_path.read_text())["files"]
        for filename, meta in files.items():
            path = meta_path.parent / filename
            if not path.exists():
                continue
            stem, arch, _ = filename.rsplit(".", 2)
            out.append(CorpusFile(path, suite, stem, arch, meta))
    key = (lambda f: (_heavy_rank(f.path.name), str(f.path))) if heavy_last else (lambda f: str(f.path))
    return sorted(out, key=key)


# ---- ptxas

_PTXAS_STEP: dict[tuple[str, ...], list[str]] = {}


def as_cubin_command(cmd: list[str], cubin: Path) -> list[str]:
    """The corpus nvcc command with -cubin instead of -ptx."""
    cmd = list(cmd)
    cmd[cmd.index("-ptx")] = "-cubin"
    cmd[cmd.index("-o") + 1] = str(cubin)
    return cmd


def nvcc_ptxas_step(cmd: list[str]) -> list[str]:
    """The ptxas command nvcc runs after cicc, without its input and output files (from
    `nvcc -dryrun`, which compiles nothing). Cached per command."""
    key = tuple(cmd)
    if key not in _PTXAS_STEP:
        res = subprocess.run([str(CAPPED), "-m", "1G", *as_cubin_command(cmd, Path("x.cubin")), "-dryrun"],
                             capture_output=True, text=True)
        line = next((l for l in res.stderr.splitlines() if l.startswith("#$ ptxas ")), None)
        if line is None:
            raise RuntimeError(f"nvcc -dryrun printed no ptxas step:\n{res.stderr[-1500:]}")
        words = shlex.split(line[3:])
        out_at = words.index("-o")
        del words[out_at:out_at + 2]
        _PTXAS_STEP[key] = [w for w in words if not w.endswith(".ptx")]
    return list(_PTXAS_STEP[key])


def ptxas_command(cf: CorpusFile) -> list[str]:
    """The producer's ptxas argv, without input and output: the nvcc suites' ptxas step, or the
    command Triton recorded."""
    if "cmd" in cf.meta:
        return nvcc_ptxas_step(cf.meta["cmd"])
    if "ptxas" in cf.meta:
        return list(cf.meta["ptxas"])
    raise KeyError(f"{cf.key}: meta has neither 'cmd' nor 'ptxas'")


@dataclass
class AsmResult:
    ok: bool
    returncode: int
    stderr: str
    cubin: Path | None
    seconds: float
    registers: dict[str, int] = field(default_factory=dict)              # function -> registers
    spills: dict[str, tuple[int, int]] = field(default_factory=dict)     # function -> (stores, loads) bytes


def parse_verbose(text: str) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
    """Registers and spill bytes per function from `ptxas -v` output."""
    registers, spills = {}, {}
    current = None
    for line in text.splitlines():
        if (m := COMPILING_RE.search(line)) or (m := PROPERTIES_RE.search(line)):
            current = m.group(1)
        elif current is not None and (m := SPILLS_RE.search(line)):
            spills[current] = (int(m.group(1)), int(m.group(2)))
        elif current is not None and (m := REGISTERS_RE.search(line)):
            registers[current] = int(m.group(1))
    return registers, spills


def assemble(text: str, arch: str, out_dir: Path, *, argv: list[str] | None = None, cap: str = "3G",
             name: str = "k") -> AsmResult:
    """Write `text` to out_dir/<name>.ptx and assemble it to <name>.cubin with `argv` (the
    producer's ptxas command, see ptxas_command) or plain `ptxas -arch=<arch>`, adding -v, under a
    memory cap of `cap`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ptx, cubin = out_dir / f"{name}.ptx", out_dir / f"{name}.cubin"
    ptx.write_text(text)
    cubin.unlink(missing_ok=True)
    cmd = list(argv) if argv is not None else ["ptxas", f"-arch={arch}"]
    if "-v" not in cmd and "--verbose" not in cmd:
        cmd.append("-v")
    t0 = time.perf_counter()
    res = subprocess.run([str(CAPPED), "-m", cap, *cmd, "-o", str(cubin), str(ptx)],
                         capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    registers, spills = parse_verbose(res.stdout + "\n" + res.stderr)
    ok = res.returncode == 0 and cubin.exists()
    return AsmResult(ok, res.returncode, res.stderr, cubin if ok else None, round(seconds, 3), registers, spills)


# ---- SASS

def _capped_output(cmd: list[str], cap: str) -> str:
    res = subprocess.run([str(CAPPED), "-m", cap, *cmd], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({res.returncode}):\n{res.stderr[-1500:]}")
    return res.stdout


def sass_functions(cubin: Path, cap: str = "3G") -> dict[str, list[str]]:
    """{function: [SASS instruction text, ...]} from `cuobjdump -sass` (trailing padding dropped)."""
    funcs = sasslib.parse_sass(_capped_output(["cuobjdump", "-sass", str(cubin)], cap))
    return {name: [i.text for i in insns] for name, insns in funcs.items()}


def nvdisasm_functions(cubin: Path, cap: str = "3G") -> dict[str, list[sasslib.Insn]]:
    """{function: [Insn, ...]} from `nvdisasm -c -hex`, with control bits and branch targets."""
    return sasslib.parse_nvdisasm(_capped_output(["nvdisasm", "-c", "-hex", str(cubin)], cap))

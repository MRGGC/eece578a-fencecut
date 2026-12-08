"""The kernels the P6 CUTLASS route runs (personal/p6-plan.md, Part 2 Step 3, rows 1-5; ex88 staged).

Each kernel is one corpus file of corpus/out/cutlass/: its nvcc command in meta.json gives the
source, the flags and the arch. The kit builds the whole host program from that source.
"""
from __future__ import annotations

import json
import pathlib

from . import core

F = pathlib.Path(__file__).resolve().parents[2]
META = F / "corpus/out/cutlass/meta.json"

# name -> corpus file, GPU, kind ('gemm': corpus/src/cutlass_gemm.cu; 'example': a CUTLASS example)
KERNELS = {
    "coop_c1": ("gemm_sm90_coop_c1.sm_90a.ptx", "h100", "gemm"),
    "coop_c2": ("gemm_sm90_coop_c2.sm_90a.ptx", "h100", "gemm"),
    "pingpong_c1": ("gemm_sm90_pingpong_c1.sm_90a.ptx", "h100", "gemm"),
    "sm100_1sm_c1": ("gemm_sm100_1sm_c1.sm_100a.ptx", "b200", "gemm"),
    "sm100_2sm_c2": ("gemm_sm100_2sm_c2.sm_100a.ptx", "b200", "gemm"),
    "ex49": ("cutlass_ex49.sm_90a.ptx", "h100", "example"),
    "ex52": ("cutlass_ex52.sm_90a.ptx", "h100", "example"),
    "ex55": ("cutlass_ex55.sm_90a.ptx", "h100", "example"),
    "ex88": ("cutlass_ex88.sm_90a.ptx", "h100", "example"),   # staged only: cicc needs > 9 GB
    "ex71": ("cutlass_ex71.sm_100a.ptx", "b200", "example"),
    "ex77": ("cutlass_ex77.sm_100a.ptx", "b200", "example"),
}


def tag_dirs(tag: str | None) -> tuple[pathlib.Path, pathlib.Path]:
    """(build root, p6 variants root) of a build set: build/hw and build/p6 by default; a tagged set
    (e.g. 'followup') lives in build/hw_<tag> and build/p6_<tag>, so the frozen P6 builds stay as they are."""
    if tag is None:
        return F / "build/hw", F / "build/p6"
    if not tag.replace("_", "").isalnum():
        raise ValueError(f"bad tag {tag!r}")
    return F / f"build/hw_{tag}", F / f"build/p6_{tag}"


class Kernel:
    def __init__(self, name: str, tag: str | None = None):
        if name not in KERNELS:
            raise KeyError(f"unknown kernel {name!r}; known: {', '.join(KERNELS)}")
        self.name = name
        self.tag = tag
        self.corpus_file, self.gpu, self.kind = KERNELS[name]
        meta = json.loads(META.read_text())["files"][self.corpus_file]
        self.corpus_cmd = list(meta["cmd"])
        self.flags, self.source, self.arch = core.flags_from_corpus_cmd(self.corpus_cmd)
        self.corpus_ptx = F / "corpus/out/cutlass" / self.corpus_file
        self.ptx_name = core.kept_ptx_name(self.source, self.arch)
        self.cubin_name = core.kept_cubin_name(self.source, self.arch)
        hw_root, p6_root = tag_dirs(tag)
        self.build = hw_root / name                        # build/hw/<name>/<variant>/{keep,<name>}
        self.p6 = p6_root / name                           # p6_variants.py (or p6_followup.py) output

    def dir(self, variant: str) -> pathlib.Path:
        return self.build / variant

    def binary(self, variant: str) -> pathlib.Path:
        return self.dir(variant) / self.name

    def keep(self, variant: str) -> pathlib.Path:
        return self.dir(variant) / "keep"

    def kept_ptx(self) -> pathlib.Path:
        return self.keep("original") / self.ptx_name

    def cubin(self, variant: str) -> pathlib.Path:
        return self.keep(variant) / self.cubin_name

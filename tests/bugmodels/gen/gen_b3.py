"""Generate tests/bugmodels/b3_trtllm_17621.{before,after}.ptx from b3_template.ptx.

Line numbers are before-version lines of cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu (parent
2562a0a). The fix (e532383) deletes before:687 and inserts 6 lines after before:688, so a before
line n > 688 is n + 5 in the after; lines <= 686 are unchanged. Each name is checked against the
real source text of both versions."""
import pathlib
import re
import sys

DL = pathlib.Path(__file__).resolve().parents[3] / "third_party" / "bugs" / "b3_trtllm_17621"
OUT = pathlib.Path(sys.argv[1])
SRC = {"before": (DL / "before/cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu").read_text().splitlines(),
       "after": (DL / "after/cpp/tensorrt_llm/kernels/fusedMoeCommKernels.cu").read_text().splitlines()}

# name -> (before line, substring that must be on that line in both versions)
L = {
    "ctor_init": (732, "initSmemBar(mSmemBar, mLaneId);"),
    "s_gds": (817, "cudaGridDependencySynchronize();"),
    "s_g2s": (823, "g2sAllFields<HAS_BASIC_FIELD, FIELD_COUNT>("),
    "s_upd": (831, "updateWriteEntry();"),
    "s_new": (833, "newSendEntry();"),
    "s_wait": (835, "waitG2SAllFields<HAS_BASIC_FIELD>(mSmemBar, &phaseParity);"),
    "s_pack": (836, "packAllFields<FIELD_COUNT>("),
    "s_proto": (858, "FusedMoeProto::protoPack("),
    "s_s2greg": (861, "startWorkspaceS2GReg(getFifoEntryPtr(), mShmemBase,"),
    "s_loop": (820, "for (; sendIndex < tokenCount; sendIndex += mPairInfo.runChannelCount)"),
    "s_last": (871, "updateWriteEntry();"),
    "pack_mm": (541, "memmoveFieldOnSharedMemory<true>(sendFieldInfo.fieldsInfo[i]"),
    "pack_sw": (543, "__syncwarp();"),
    "r_gds": (892, "cudaGridDependencySynchronize();"),
    "r_loop": (895, "for (; recvIndex < tokenCount; recvIndex += mPairInfo.runChannelCount)"),
    "r_new": (907, "newReceiveEntry();"),
    "r_g2s": (911, "startWorkspaceG2S(mShmemBase, getFifoEntryPtr(),"),
    "r_upd": (916, "updateReadEntry();"),
    "r_wait": (919, "smemBarWait(mSmemBar, &phaseParity);"),
    "r_check": (920, "checkDataReceivedInShm<false>(mShmemBase, mTail,"),
    "r_proto": (924, "FusedMoeProto::protoUnpack("),
    "r_unpack": (945, "unpackAllFields<FIELD_COUNT>("),
    "r_s2g": (947, "s2gAllFields<HAS_BASIC_FIELD, FIELD_COUNT>("),
    "r_waitrd": (949, "waitS2GBulkRead();"),
    "r_rearm": (951, "rearmFifoBuffer();"),
    "r_last": (957, "updateReadEntry();"),
    "unpack_mm": (553, "memmoveFieldOnSharedMemory<false>(recvFieldInfo.fieldsInfo[i]"),
    "unpack_sw": (555, "__syncwarp();"),
    "basic_ld1": (669, "int selectedSlot = reinterpret_cast<int*>(sharedMemoryBase)[laneId];"),
    "basic_st1": (670, "*tokenSelectedSlotsPtr = selectedSlot;"),
    "basic_ld2": (673, "float scale = reinterpret_cast<float*>(sharedMemoryBase)[laneId + topK];"),
    "basic_call": (686, "s2gBasicFields(recvFieldInfo, expertParallelInfo, dataIndex, sharedMemoryBase, warpId, laneId);"),
    "field_s2g": (692, "startFieldS2G(recvFieldInfo.fieldsInfo[i], dataIndex, sharedMemoryBase, warpId, laneId);"),
    "commit": (694, "cp_async_bulk_commit_group();"),
}
BEFORE_ONLY = {"basic_sw": (687, "__syncwarp();")}
AFTER_ONLY = {"fence": (692, "fence_view_async_shared();"), "fix_sw": (693, "__syncwarp();")}


def after_line(n):
    assert n != 687
    return n if n <= 686 else n + 5


def lines(version):
    out = {}
    for name, (n, pat) in L.items():
        m = n if version == "before" else after_line(n)
        assert pat in SRC[version][m - 1], (version, name, m, SRC[version][m - 1])
        out[name] = m
    extra = BEFORE_ONLY if version == "before" else AFTER_ONLY
    for name, (n, pat) in extra.items():
        assert pat in SRC[version][n - 1], (version, name, n)
        out[name] = n
    return out


TEMPLATE = (pathlib.Path(__file__).parent / "b3_template.ptx").read_text()


def render(version):
    ln = lines(version)
    out = []
    for raw in TEMPLATE.splitlines():
        m = re.match(r"(\s*)@(BEFORE|AFTER) (.*)$", raw)
        if m:
            if m.group(2).lower() != version:
                continue
            raw = m.group(1) + m.group(3)
        raw = re.sub(r"\{(\w+)\}", lambda mm: str(ln[mm.group(1)]), raw)
        out.append(raw)
    return "\n".join(out).replace("@VERSION", version) + "\n"


for v in ("before", "after"):
    (OUT / f"b3_trtllm_17621.{v}.ptx").write_text(render(v))
    print(v, {k: lines(v)[k] for k in ("unpack_mm", "unpack_sw", "r_proto", "field_s2g")})

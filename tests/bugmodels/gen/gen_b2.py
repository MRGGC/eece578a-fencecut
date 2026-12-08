"""Generate tests/bugmodels/b2_flashinfer_6138.{before,after}.ptx from one template.

The .loc line numbers are looked up in the real source of each version (pattern, occurrence
inside the pinned kernel), so the site matchers work on the model and on the real PTX alike.
"""
import pathlib
import re
import sys

DL = pathlib.Path(__file__).resolve().parents[3] / "third_party" / "bugs" / "b2_flashinfer_6138"
OUT = pathlib.Path(sys.argv[1])
SRC = {"before": DL / "before/csrc/msa_decode_nvfp4_specialized.cu", "after": DL / "after/csrc/msa_decode_nvfp4_specialized.cu"}
ENTRY = ("_ZN10flashinfer17msa_decode_nvfp46pinned39kernel_msa_decode_nvfp4_kv_paged_pinned"
         "ILi1ELi4ELb1ELb0EEEvPK13__nv_bfloat16PKhS7_S7_S7_PKiS9_S9_iiiiiiiifffPS3_")

# name -> (substring, occurrence inside the pinned kernel, 0-based)
PAT = {
    "init": ("if (warp == 0 && elect_sync()) {", 0),
    "mbinit": ("mbarrier_init(mbarA, 1);", 0),
    "alloc": ("tcgen05.alloc.cta_group::1", 0),
    "sel": ("sSelected[lane] = q2k_indices", 0),
    "spt": ("sPT[i] = prow[i]", 0),
    "q": ("*reinterpret_cast<uint32_t*>(sQ + swz(row, col))", 0),
    "bar_q": ("__syncthreads();", 0),
    "ldsel": ("blk_reg = sSelected[slot];", 0),
    "ldpt": ("physical = sPT[blk_reg];", 0),
    "sblk": ("sBlk[compact] = blk_reg;", 0),
    "spo": ("sPageOff[compact] =", 0),
    "snp": ("if (lane == 0) sNpages = __popc(mask);", 0),
    "bar_sel": ("__syncthreads();", 1),
    "ldnp": ("const int npages = sNpages;", 0),
    "ldslot": ("const int taddrS = tmem_slot;", 0),
    "so0": ("sO[(e >> 7) * kOStride + (e & (kHeadDim - 1))] = 0.0f;", 0),
    "clamp": ("sPageOff[tid] = sPageOff[0];", 0),
    "bar_clamp": ("__syncthreads();", 2),
    "pre": ("load_raw<false>(k_data, k_scale, sPageOff[i], addr, rk[i]);", 0),
    "k1": ("store_tile(sT + i * kTileBytes, addr, rk[i]);", 0),
    "ldk2": ("load_raw<false>(k_data, k_scale, sPageOff[p0 + kHalf + i]", 0),
    "bar_k1": ("__syncthreads();", 3),
    "aft_k1": ('asm volatile("tcgen05.fence::after_thread_sync;");', 0),
    "el_k1": ("elect_sync()) {", 1),
    "mma_qk1": ("mma_f8(taddrS + i * 16,", 0),
    "cm_qk1": ("commit_mma(mbarA);", 0),
    "k2": ("store_tile(sT + (kHalf + i) * kTileBytes, addr, rk[i]);", 0),
    "ldv1": ("load_raw<true>(v_data, v_scale, sPageOff[p0 + i]", 0),
    "bar_k2": ("__syncthreads();", 4),
    "aft_k2": ('asm volatile("tcgen05.fence::after_thread_sync;");', 1),
    "el_k2": ("elect_sync()) {", 2),
    "mma_qk2": ("mma_f8(taddrS + (kHalf + i) * 16,", 0),
    "cm_qk2": ("commit_mma(mbarB);", 0),
    "wA": ("mbarrier_wait(mbarA, phaseA);", 0),
    "aft_wA": ('asm volatile("tcgen05.fence::after_thread_sync;");', 2),
    "v1": ("store_tile(sT + i * kTileBytes, addr, rv[i]);", 0),
    "ldv2": ("load_raw<true>(v_data, v_scale, sPageOff[p0 + kHalf + i]", 0),
    "wB": ("mbarrier_wait(mbarB, phaseB);", 0),
    "aft_wB": ('asm volatile("tcgen05.fence::after_thread_sync;");', 3),
    "tld_s": ("tmem_ld16(taddrS + pg * 16, s);", 0),
    "ss": ("for (int h = 0; h < 16; ++h) dst[h * kSStride] = s[h];", 0),
    "bar_s": ("__syncthreads();", 5),
    "ldss": ("*reinterpret_cast<const float4*>(sS + shead * kSStride", 0),
    "ldblk": ("if ((sBlk[p0 + p] + 1) * kPageSize > seq) tail = true;", 0),
    "sp": ("*reinterpret_cast<uint32_t*>(sP + pgi * 2048", 0),
    "salpha": ("if (lane == 0 && c != 0) sAlpha[shead] = alpha;", 0),
    "bar_p": ("__syncthreads();", 6),
    "aft_p": ('asm volatile("tcgen05.fence::after_thread_sync;");', 4),
    "resc": ("if (c != 0) {", 0),
    "tld_o": ("tmem_ld16(taddrO, o);", 0),
    "ldalpha": ("mul_f32x2(make_float2(o[h], o[h + 1]), make_float2(sAlpha[h]", 0),
    "tst_o": ("tmem_st16(taddrO, o);", 0),
    "bef": ('asm volatile("tcgen05.fence::before_thread_sync;");', 0),
    "bar_r": ("__syncthreads();", 7),
    "aft_r": ('asm volatile("tcgen05.fence::after_thread_sync;");', 5),
    "el_pv1": ("if (warp == 0 && elect_sync()) {", 2),
    "mma_pv1": ("mma_f8(taddrO, make_smem_desc(tile_a + i * kTileBytes", 0),
    "v2": ("store_tile(sT + (kHalf + i) * kTileBytes, addr, rv[i]);", 0),
    "ldk": ("load_raw<false>(k_data, k_scale, sPageOff[p0 + kChunk + i]", 0),
    "bar_v2": ("__syncthreads();", 8),
    "aft_v2": ('asm volatile("tcgen05.fence::after_thread_sync;");', 6),
    "el_pv2": ("elect_sync()) {", 4),
    "mma_pv2": ("mma_f8(taddrO, make_smem_desc(tile_a + (kHalf + i) * kTileBytes", 0),
    "cm_pv2": ("commit_mma(mbarA);", 2),
    "wA2": ("mbarrier_wait(mbarA, phaseA);", 2),
    "bar_end": ("__syncthreads();", 9),
    "aft_end": ('asm volatile("tcgen05.fence::after_thread_sync;");', 7),
    "loop": ("for (int c = 0; c < kChunks; ++c) {", 0),
    "tld_e": ("tmem_ld16(taddrO, o);", 1),
    "so": ("for (int h = 0; h < 16; ++h) dst_o[h * kOStride] = o[h];", 0),
    "ssum": ("sSum[warp] = run_sum;", 0),
    "bar_e": ("__syncthreads();", 10),
    "dealloc": ("tcgen05.dealloc.cta_group::1", 0),
    "sinv": ("if (tid < kHeadsPerKV) sInv[tid] =", 0),
    "bar_inv": ("__syncthreads();", 11),
    "out": ("dst[e] = __float2bfloat16_rn(sO[h * kOStride + d] * sInv[h]);", 0),
    "fence_k1": ("fence_proxy_async_smem();", 0),
    "fence_k2": ("fence_proxy_async_smem();", 1),
    "fence_p": ("fence_proxy_async_smem();", 2),
    "fence_v2": ("fence_proxy_async_smem();", 3),
}


def lines(version):
    text = SRC[version].read_text().splitlines()
    start = next(i for i, l in enumerate(text) if "void kernel_msa_decode_nvfp4_kv_paged_pinned(" in l)
    end = next(i for i in range(start, len(text)) if text[i].startswith("cudaError_t launch("))
    out = {}
    for name, (pat, nth) in PAT.items():
        hits = [i + 1 for i in range(start, end) if pat in text[i]]
        if name.startswith("fence_"):
            out[name] = hits[nth] if len(hits) > nth else None
            continue
        assert len(hits) > nth, (version, name, pat, hits)
        out[name] = hits[nth]
    return out


TEMPLATE = (pathlib.Path(__file__).parent / "b2_template.ptx").read_text()


def render(version):
    ln = lines(version)
    out = []
    for raw in TEMPLATE.splitlines():
        m = re.match(r"(\s*)@FENCE\((\w+)\)$", raw)
        if m:
            if version == "after":
                out.append(f"{m.group(1)}.loc\t1 {ln['fence_' + m.group(2)]} 5")
                out.append(f"{m.group(1)}fence.proxy.async.shared::cta;")
            continue
        raw = re.sub(r"\{(\w+)\}", lambda mm: str(ln[mm.group(1)]) if mm.group(1) in ln else mm.group(0), raw)
        out.append(raw)
    text = "\n".join(out) + "\n"
    return text.replace("@ENTRY", ENTRY).replace("@VERSION", version)


for v in ("before", "after"):
    (OUT / f"b2_flashinfer_6138.{v}.ptx").write_text(render(v))
    print(v, {k: lines(v)[k] for k in ("k1", "bar_k1", "mma_qk1", "k2", "bar_k2", "mma_qk2", "sp", "bar_p", "mma_pv1", "v2", "bar_v2", "mma_pv2")})

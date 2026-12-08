"""Generate tests/bugmodels/b5_flashinfer_7428.{before,after}.ptx from b5_template.ptx.

Line numbers are before-version lines of the Cake kernel .cu (parent 05e4258). The fix (6bd679e)
inserts one line after before:700 and one after before:709, so a before line n is n (n <= 700),
n + 1 (701..709) or n + 2 (n >= 710) in the after. Each name is checked against the real source
text of both versions."""
import pathlib
import re
import sys

DL = pathlib.Path(__file__).resolve().parents[3] / "third_party" / "bugs" / "b5_flashinfer_7428"
OUT = pathlib.Path(sys.argv[1])
SRC = {"before": (DL / "before/flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu").read_text().splitlines(),
       "after": (DL / "after/flashinfer/experimental/cake_stepfun_moe/csrc/cake_stepfun_moe/cake_stepfun_moe_c16c727913eac39c7f25_kernel.cu").read_text().splitlines()}

L = {
    "ctarank": (109, 'mov.b32 %0, %%cluster_ctarank;'),
    "init_if": (136, "if (warp == 0) {"),
    "mbinit": (149, "mbarrier_init(smem + 48, 2);"),
    "mbfence": (183, "fence.mbarrier_init.release.cluster;"),
    "syncwarp0": (187, "__syncwarp();"),
    "clarrive": (188, "barrier.cluster.arrive.release.aligned;"),
    "clwait": (189, "barrier.cluster.wait.acquire.aligned;"),
    "alloc": (195, "tcgen05.alloc.cta_group::2"),
    "alloc_sw": (196, "__syncwarp();"),
    "relinq": (197, "tcgen05.relinquish_alloc_permit.cta_group::2"),
    "syncthreads": (200, "__syncthreads();"),
    "alloc_fence": (201, "tcgen05.fence::after_thread_sync;"),
    "taddr": (203, "const int taddr = tmem_addr_storage[0];"),
    "e_wait": (242, "mbarrier_wait(mma_full_addr, _phase_mma_full_0);"),
    "e_fence_a": (244, "tcgen05.fence::after_thread_sync;"),
    "e_ld": (252, "asm volatile("),
    "e_wld": (257, "tcgen05.wait::ld.sync.aligned;"),
    "e_fence_b": (266, "tcgen05.fence::before_thread_sync;"),
    "e_free": (267, "asm volatile("),
    "e_bwait": (271, "cp.async.bulk.wait_group.read 0;"),
    "e_fence_c": (272, "tcgen05.fence::before_thread_sync;"),
    "e_bar1": (273, "barrier.sync 7, 128;"),
    "e_amax_st": (376, "amax_smem[warp_0 * 64 + token0] = bm0;"),
    "e_bar2": (380, "barrier.sync 7, 128;"),
    "e_amax_ld": (384, "float peer0 = amax_smem[(warp_0 ^ 1) * 64 + token0_1];"),
    "e_pairs_st": (440, "epi_pairs[flat0 / 2 ^ flat0 / 128 % 4 * 8] = _e4m3x2_f32_0;"),
    "e_fence": (443, "fence.proxy.async.shared::cta;"),
    "e_bar3": (444, "barrier.sync 7, 128;"),
    "e_store": (448, "tma_store_4d((&C)"),
    "e_commit": (451, "cp.async.bulk.commit_group;"),
    "e_bar4": (452, "barrier.sync 7, 128;"),
    "e_fence_d": (453, "tcgen05.fence::after_thread_sync;"),
    "e_wfull": (456, "mbarrier_wait(work_full_addr + (work_stage) * 8, _phase_work_full);"),
    "e_clc": (462, "asm volatile("),
    "e_clc_fence": (501, "fence.proxy.async.shared::cta;"),
    "e_empty": (505, "asm volatile("),
    "l_gdc": (640, "griddepcontrol.wait;"),
    "l_kdone": (665, "mbarrier_wait(k_done_addr + (stage_1) * 8, _phase_k_done_1);"),
    "l_cp0": (667, "asm volatile("),
    "l_cp1": (675, "asm volatile("),
    "l_cp2": (683, "asm volatile("),
    "l_cp3": (691, "asm volatile("),
    "l_commit": (698, "cp.async.commit_group;"),
    "l_wait1": (700, "cp.async.wait_group 1;"),
    "l_arrive1": (701, "asm volatile("),
    "l_wait0": (709, "cp.async.wait_group 0;"),
    "l_arrive0": (710, "asm volatile("),
    "l_wfull": (713, "mbarrier_wait(work_full_addr + (work_stage_2) * 8, _phase_work_full_2);"),
    "l_clc": (719, "asm volatile("),
    "l_clc_fence": (758, "fence.proxy.async.shared::cta;"),
    "l_empty": (762, "asm volatile("),
    "l_launch": (777, "griddepcontrol.launch_dependents;"),
    "m_leader": (1046, "if ((cta_rank & 1) == 0) {"),
    "m_free": (1057, "mbarrier_wait(mma_free_addr, _phase_mma_free_0);"),
    "m_sfa_full": (1063, "mbarrier_wait(sfa_full_addr + (stage_4) * 8, _phase_sfa_full);"),
    "m_sfb_full": (1064, "mbarrier_wait(sfb_full_addr + (stage_4) * 8, _phase_sfb_full);"),
    "m_fence": (1065, "tcgen05.fence::after_thread_sync;"),
    "m_elect": (1066, "uint32_t _elected_0 = elect_sync();"),
    "m_cp_sfa0": (1072, "asm volatile("),
    "m_cp_sfa1": (1083, "asm volatile("),
    "m_cp_sfb0": (1094, "asm volatile("),
    "m_cp_sfb1": (1105, "asm volatile("),
    "m_cp_sfb2": (1116, "asm volatile("),
    "m_cp_sfb3": (1127, "asm volatile("),
    "m_mma": (1139, "tcgen05_mma_mxf8_bs_cta2_elect("),
    "m_kdone": (1163, "elect_commit_cg2_multicast(k_done_addr"),
    "m_mfull": (1167, "elect_commit_cg2_multicast(mma_full_addr"),
    "m_wfull": (1169, "mbarrier_wait(work_full_addr + (work_stage_5) * 8, _phase_work_full_5);"),
    "m_clc": (1175, "asm volatile("),
    "m_clc_fence": (1214, "fence.proxy.async.shared::cta;"),
    "m_tfence": (1218, "tcgen05.fence::before_thread_sync;"),
    "m_empty": (1219, "asm volatile("),
    "c_fence": (1414, "tcgen05.fence::before_thread_sync;"),
    "c_arrive": (1415, "barrier.cluster.arrive.release.aligned;"),
    "c_wait": (1416, "barrier.cluster.wait.acquire.aligned;"),
    "c_dealloc": (1419, "tcgen05.dealloc.cta_group::2"),
}
# sanity of the asm statements' contents (the line after or a few lines below)
CONTENT = {"e_free": (268, 2, "mbarrier.arrive.release.cta.shared::cluster"),
           "l_cp0": (671, 0, "cp.async.ca.shared::cta.global"), "l_arrive1": (702, 1, "mbarrier.arrive.release"),
           "l_arrive0": (711, 2, "mbarrier.arrive.release"),
           "m_cp_sfb0": (1096, 2, "tcgen05.cp.cta_group::2"), "m_cp_sfb3": (1129, 2, "tcgen05.cp.cta_group::2"),
           "l_empty": (766, 2, "mbarrier.arrive.release.cta.shared::cluster")}
AFTER_ONLY = {"l_fence1": (701, "fence.proxy.async.shared::cta;"), "l_fence0": (711, "fence.proxy.async.shared::cta;")}


def after_line(n):
    return n if n <= 700 else n + 1 if n <= 709 else n + 2


def lines(version):
    f = (lambda n: n) if version == "before" else after_line
    out = {}
    for name, (n, pat) in L.items():
        m = f(n)
        assert pat in SRC[version][m - 1], (version, name, m, SRC[version][m - 1])
        out[name] = m
    for name, (n, _, pat) in CONTENT.items():
        assert pat in SRC[version][f(n) - 1], (version, name, f(n))
    if version == "after":
        for name, (n, pat) in AFTER_ONLY.items():
            assert pat in SRC[version][n - 1], (version, name, n)
            out[name] = n
    return out


TEMPLATE = (pathlib.Path(__file__).parent / "b5_template.ptx").read_text()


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
    (OUT / f"b5_flashinfer_7428.{v}.ptx").write_text(render(v))
    print(v, {k: lines(v)[k] for k in ("l_wait1", "l_arrive1", "l_wait0", "l_arrive0", "m_cp_sfb0", "m_cp_sfb3")})

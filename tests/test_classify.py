import dataclasses
import pathlib

import pytest

from fencecut.classify import Event, classify_function, destinations, module_symbols, registers
from fencecut.ptx import parse, parse_file

ROOT = pathlib.Path(__file__).resolve().parents[1]


def events(ptx_text: str):
    module = parse(ptx_text)
    return classify_function(module, module.functions[0], module_symbols(module))


KERNEL = """\
.version 9.5
.target sm_90a
.address_size 64
.extern .shared .align 16 .b8 smem[];

.visible .entry k(.param .u64 k_out)
{
	.reg .b32 %r<9>;
	.reg .b64 %rd<9>;
	ld.param.u64 %rd1, [k_out];
	mov.u32 %r1, smem;
	mov.u32 %r2, 3;
	cvta.shared.u64 %rd2, %rd1;
	st.shared.u32 [%r1], %r2;
	st.u32 [%rd2], %r2;
	st.global.u32 [%rd1], %r2;
	fence.proxy.async.shared::cta;
	bar.sync %r2, 128;
	cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;
	cp.async.bulk.wait_group.read 0;
	ret;
}
"""


def test_sources_sinks_fences_and_barriers():
    c = events(KERNEL)
    by_op = {s.op: e for s, e in zip(c.instrs, c.events)}
    assert by_op["st.shared.u32"].src_w and not by_op["st.shared.u32"].generic
    assert by_op["st.u32"].src_w and by_op["st.u32"].generic          # generic address from cvta.shared
    assert not by_op["st.global.u32"].is_source
    assert by_op["fence.proxy.async.shared::cta"].fence == {"cta"}
    store = by_op["cp.async.bulk.global.shared::cta.bulk_group"]
    assert store.sink_r and not store.sink_w and store.sink_kind == "tma_store"
    assert by_op["cp.async.bulk.wait_group.read"].bulk_wait
    bar = c.instrs.index(next(s for s in c.instrs if s.base == "bar"))
    assert c.events[bar].sync == "bar" and c.events[bar].rel and c.events[bar].acq
    assert c.bar_ids[bar] == 3                                          # constant-folded from mov


FIG2 = ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx"


@pytest.mark.skipif(not FIG2.exists(), reason="run corpus/build.py synthetic first")
def test_figure2_kernel():
    module = parse_file(FIG2)
    c = classify_function(module, module.function("fig2"))
    kinds = {e.sink_kind for e in c.events if e.is_sink}
    assert kinds == {"tma_load", "tma_store"}
    assert any(e.cpasync for e in c.events) and any(e.cpasync_wait for e in c.events)
    assert any(e.src_w for e in c.events)                               # the rare-branch st.shared
    assert not any(e.fence for e in c.events)                           # PLACEMENT_NONE
    assert not any(e.unmodelled for e in c.events)


# ---- one row per handler branch
#
# Each row is a few PTX lines put into TABLE_MODULE at '// ROW'; the row checks its *last*
# instruction. `fields` lists every Event field that differs from its default, so a row also fails
# when a field is set that should not be. `origin` (optional) is the expected Classified.addr_origin
# of the instruction.
# The syntax was checked with ptxas 13.5 (sm_100a; sm_90a for wgmma).

TABLE_MODULE = """\
.version 9.5
.target sm_100a
.address_size 64
.extern .func (.param .b32 func_retval0) vprintf (.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);
.extern .func helper ();
.extern .shared .align 16 .b8 smem[];
.shared .align 8 .b64 mbar;
.const .align 4 .b32 cbuf[4];

.visible .entry k(.param .u64 k_out)
{
	.reg .b32 %r<20>;
	.reg .b64 %rd<20>;
	.reg .pred %p<4>;
	.reg .b16 %rs<4>;
	.reg .f32 %f<8>;
	ld.param.u64 %rd1, [k_out];
	mov.u32 %r0, %cluster_ctarank;
	mov.u32 %r1, smem;                  // S
	mov.u32 %r7, mbar;                  // S, an mbarrier
	mov.u64 %rd9, smem;
	cvta.shared.u64 %rd2, %rd9;         // generic, S
	cvta.to.global.u64 %rd3, %rd1;      // generic, G
	ld.shared.u64 %rd4, [%r1];          // generic, U
	ld.shared.u32 %r6, [%r1];           // U
	mapa.shared::cluster.u32 %r5, %r1, %r0;   // R
	mapa.u64 %rd5, %rd2, %r0;           // generic, R
	mov.u32 %r2, 3;
	mov.u16 %rs1, 3;
	setp.ne.u32 %p1, %r2, 0;
	// ROW
	ret;
}
"""

S, G, U, R = (frozenset(x) for x in "SGUR")
MBAR = {"rel": True, "sync": "mbar"}
MEM_BOTH = {"rel": True, "acq": True, "sync": "mem"}
CLUSTER = {"sync_cluster": True}


def row(name, ptx, origin=None, **fields):
    return pytest.param(ptx, fields, origin, id=name)


ROWS = [
    # ld / st / atom / red, by state space
    row("st.shared", "st.shared.u32 [%r1], %r2;", S, src_w=True),
    row("ld.shared", "ld.shared.u32 %r3, [%r1];", S, src_r=True),
    row("ld.shared::cta", "ld.shared::cta.u32 %r3, [%r1+4];", S, src_r=True),
    row("st.shared::cluster own", "st.shared::cluster.u32 [%r1], %r2;", S, src_w=True),
    row("st.shared::cluster mapa", "st.shared::cluster.u32 [%r5], %r2;", R, src_w=True, src_cluster=True),
    row("ld.shared::cluster unknown", "ld.shared::cluster.u32 %r3, [%r6];", U, src_r=True, src_cluster=True),
    row("atom.shared", "atom.shared.add.u32 %r3, [%r1], 1;", S, src_r=True, src_w=True),
    row("red.shared", "red.shared.add.u32 [%r1], 1;", S, src_r=True, src_w=True),
    row("st.global", "st.global.u32 [%rd3], %r2;", G),
    row("ld.global", "ld.global.u32 %r3, [%rd3];", G),
    row("st.local", "st.local.u32 [%rd3], %r2;", G),
    row("ld.param", "ld.param.u64 %rd7, [k_out];", G),
    row("ld.const", "ld.const.u32 %r3, [cbuf];", G),
    row("ldu.global", "ldu.global.u32 %r3, [%rd3];", G),
    # through a generic address
    row("st generic S", "st.u32 [%rd2], %r2;", S, src_w=True, generic=True),
    row("st generic G", "st.u32 [%rd3], %r2;", G),
    row("ld generic U", "ld.u32 %r3, [%rd4];", U, src_r=True, generic=True, maybe=True),
    row("st generic R", "st.u32 [%rd5], %r2;", R, src_w=True, generic=True, maybe=True,
        src_cluster=True),
    row("atom generic S", "atom.add.u32 %r3, [%rd2+8], 1;", S, src_r=True, src_w=True, generic=True),
    row("st generic no origin", "st.u32 [%rd10], %r2;", frozenset(), src_w=True, generic=True,
        maybe=True),
    # release / acquire / relaxed
    row("st.release.cta", "st.release.cta.shared::cta.u32 [%r1], %r2;", S, src_w=True, rel=True,
        sync="mem"),
    row("ld.acquire.gpu", "ld.acquire.gpu.global.u32 %r3, [%rd3];", G, acq=True, sync="mem",
        sync_cluster=True),
    row("atom.acq_rel.cluster", "atom.acq_rel.cluster.shared::cta.add.u32 %r3, [%r1], 1;", S,
        src_r=True, src_w=True, **MEM_BOTH, sync_cluster=True),
    row("atom.release default scope", "atom.release.shared::cta.add.u32 %r3, [%r1], 1;", S,
        src_r=True, src_w=True, rel=True, sync="mem", sync_cluster=True),
    row("red.release.gpu", "red.release.gpu.global.add.u32 [%rd3], 1;", G, rel=True, sync="mem",
        sync_cluster=True),
    row("ld.relaxed", "ld.relaxed.gpu.shared::cta.u32 %r3, [%r1];", S, src_r=True),
    row("st.async", "st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%r5], %r2, [%r7];", R,
        unmodelled="st.async.shared::cluster.mbarrier::complete_tx::bytes.u32"),
    # ldmatrix / stmatrix
    row("ldmatrix", "ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r3}, [%r1];", S, src_r=True),
    row("stmatrix", "stmatrix.sync.aligned.m8n8.x1.shared.b16 [%r1], {%r3};", S, src_w=True),
    # bulk copies (TMA)
    row("bulk load cta", "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd3], 16, [%r7];",
        S, sink_w=True, sink_kind="tma_load"),
    row("bulk load cluster own", "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd3], 16, [%r7];",
        S, sink_w=True, sink_kind="tma_load"),
    row("bulk load cluster mapa", "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r5], [%rd3], 16, [%r7];",
        R, sink_w=True, sink_kind="tma_load", sink_cluster=True),
    row("bulk load multicast", "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%r1], [%rd3], 16, [%r7], %rs1;",
        S, sink_w=True, sink_kind="tma_load", sink_cluster=True),
    row("bulk store", "cp.async.bulk.global.shared::cta.bulk_group [%rd3], [%r1], 16;", S, sink_r=True,
        sink_kind="tma_store"),
    row("tensor load", "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r2}], [%r7];",
        S, sink_w=True, sink_kind="tma_load"),
    row("tensor load cta_group::2", "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r2, %r2}], [%r7];",
        S, sink_w=True, sink_kind="tma_load", sink_cluster=True),
    row("tensor store", "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r2, %r2}], [%r1];",
        S, sink_r=True, sink_kind="tma_store"),
    row("tensor reduce", "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group [%rd1, {%r2, %r2}], [%r1];",
        S, sink_r=True, sink_kind="tma_reduce"),
    row("bulk reduce", "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.u32 [%rd3], [%r1], 16;",
        S, sink_r=True, sink_kind="tma_reduce"),
    row("bulk s2s", "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%r5], [%r1], 16, [%r7];",
        R, sink_r=True, sink_w=True, sink_kind="bulk_s2s", sink_cluster=True),
    row("bulk prefetch", "cp.async.bulk.prefetch.L2.global [%rd3], 16;", None),
    row("tensor prefetch", "cp.async.bulk.prefetch.tensor.2d.L2.global [%rd1, {%r2, %r2}];", None),
    row("bulk commit", "cp.async.bulk.commit_group;"),
    row("bulk wait", "cp.async.bulk.wait_group 0;", bulk_wait=True),
    row("bulk wait read", "cp.async.bulk.wait_group.read 0;", bulk_wait=True),
    row("bulk wait sync_restrict", "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;",
        bulk_wait_restrict=True),
    # non-bulk cp.async
    row("cp.async.ca", "cp.async.ca.shared.global [%r1], [%rd3], 4;", S, cpasync=True),
    row("cp.async.cg", "cp.async.cg.shared.global [%r1], [%rd3], 16;", S, cpasync=True),
    row("cp.async commit", "cp.async.commit_group;"),
    row("cp.async wait_group", "cp.async.wait_group 0;", cpasync_wait=True),
    row("cp.async wait_all", "cp.async.wait_all;", cpasync_wait=True),
    row("cp.async.mbarrier.arrive", "cp.async.mbarrier.arrive.shared::cta.b64 [%r7];", S, **MBAR,
        cpasync_mbar=True, not_release_by_text=True),
    row("cp.async.mbarrier.arrive.noinc", "cp.async.mbarrier.arrive.noinc.shared.b64 [%r7];", S, **MBAR,
        cpasync_mbar=True, not_release_by_text=True),
    # wgmma
    row("wgmma.fence", "wgmma.fence.sync.aligned;", issue_marker="wgmma.fence"),
    row("wgmma.mma_async", "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%f0, %f1, %f2, %f3}, %rd10, %rd11, %p1, 1, 1, 0, 0;",
        sink_r=True, sink_kind="wgmma"),
    row("wgmma.commit_group", "wgmma.commit_group.sync.aligned;", mma_commit=True),
    row("wgmma.wait_group", "wgmma.wait_group.sync.aligned 0;"),
    # tcgen05
    row("tcgen05.mma", "tcgen05.mma.cta_group::1.kind::f16 [%r8], %rd10, %rd11, %r9, %p1;", None,
        sink_r=True, sink_kind="tcgen05_mma"),
    row("tcgen05.mma cta_group::2", "tcgen05.mma.cta_group::2.kind::f16 [%r8], %rd10, %rd11, %r9, %p1;",
        None, sink_r=True, sink_kind="tcgen05_mma", sink_cluster=True),
    row("tcgen05.cp", "tcgen05.cp.cta_group::1.128x256b [%r8], %rd10;", None, sink_r=True,
        sink_kind="tcgen05_cp"),
    row("tcgen05.commit own", "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%r7];",
        S, **MBAR),
    row("tcgen05.commit multicast", "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r7], %rs1;",
        S, **MBAR, **CLUSTER),
    row("tcgen05.fence after", "tcgen05.fence::after_thread_sync;", issue_marker="tcgen05.after"),
    row("tcgen05.fence before", "tcgen05.fence::before_thread_sync;"),
    row("tcgen05.alloc", "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 32;", S,
        src_w=True, src_kind="tmem_alloc"),
    row("tcgen05.dealloc", "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r8, 32;", None),
    row("tcgen05.relinquish", "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;", None),
    # cluster launch control
    row("clc try_cancel", "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r1], [%r7];",
        S, sink_w=True, sink_kind="clc"),
    row("clc try_cancel multicast", "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%r1], [%r7];",
        S, sink_w=True, sink_kind="clc", sink_cluster=True),
    # mbarrier
    row("mbarrier.init", "mbarrier.init.shared::cta.b64 [%r7], 1;", S),
    row("mbarrier.inval", "mbarrier.inval.shared::cta.b64 [%r7];", S),
    row("mbarrier.arrive", "mbarrier.arrive.shared::cta.b64 %rd12, [%r7];", S, **MBAR),
    row("mbarrier.arrive.expect_tx", "mbarrier.arrive.expect_tx.shared::cta.b64 %rd12, [%r7], 16;", S, **MBAR),
    row("mbarrier.expect_tx", "mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%r7], 16;", S),
    row("mbarrier.complete_tx", "mbarrier.complete_tx.shared::cta.b64 [%r7], 16;", S, **MBAR,
        sync_relaxed=True),
    row("mbarrier.try_wait", "mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r7], %r2;", S, acq=True,
        sync="mbar"),
    row("mbarrier.test_wait", "mbarrier.test_wait.parity.shared::cta.b64 %p2, [%r7], %r2;", S, acq=True,
        sync="mbar"),
    row("mbarrier.try_wait relaxed cluster", "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 %p2, [%r7], %r2;",
        S, acq=True, sync="mbar", sync_relaxed=True),
    row("mbarrier.arrive relaxed", "mbarrier.arrive.relaxed.cluster.shared::cta.b64 %rd12, [%r7];", S,
        **MBAR, sync_relaxed=True),
    row("mbarrier.arrive release cluster own", "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%r7];",
        S, **MBAR),
    row("mbarrier.arrive shared::cluster own", "mbarrier.arrive.shared::cluster.b64 _, [%r7];", S, **MBAR),
    row("mbarrier.arrive shared::cluster mapa",
        "mapa.shared::cluster.u32 %r13, %r7, %r0;\n\tmbarrier.arrive.shared::cluster.b64 _, [%r13];",
        R, **MBAR, **CLUSTER),
    row("mbarrier.arrive shared::cluster unknown", "mbarrier.arrive.shared::cluster.b64 _, [%r6];", U,
        **MBAR, **CLUSTER),
    row("mbarrier.arrive peer-bit mask",            # CUTLASS umma_arrive_2x1SM_sm0
        "and.b32 %r14, %r7, -16777224;\n\tmbarrier.arrive.shared::cluster.b64 _, [%r14];",
        frozenset("SR"), **MBAR, **CLUSTER),
    row("st.shared swizzle bits", "and.b32 %r14, %r1, 896;\n\txor.b32 %r15, %r14, %r1;\n\tst.shared.u32 [%r15], %r2;",
        S, src_w=True),
    row("mbarrier.arrive alignment mask", "and.b32 %r14, %r7, -8;\n\tmbarrier.arrive.shared::cluster.b64 _, [%r14];",
        S, **MBAR),
    # bar / barrier
    row("bar.sync imm", "bar.sync 1, 128;", rel=True, acq=True, sync="bar", bar_id="1"),
    row("bar.sync reg", "bar.sync %r2, 128;", rel=True, acq=True, sync="bar", bar_id="%r2"),
    row("barrier.sync.aligned", "barrier.sync.aligned 0;", rel=True, acq=True, sync="bar", bar_id="0"),
    row("bar.arrive", "bar.arrive 1, 128;", rel=True, sync="bar", bar_id="1"),
    row("bar.red", "bar.red.popc.u32 %r3, 2, %p1;", rel=True, acq=True, sync="bar", bar_id="2"),
    row("bar.warp.sync", "bar.warp.sync -1;", rel=True, acq=True, sync="warp"),
    row("barrier.cluster.arrive", "barrier.cluster.arrive;", rel=True, sync="cbar", **CLUSTER),
    row("barrier.cluster.arrive.relaxed", "barrier.cluster.arrive.relaxed.aligned;", rel=True, sync="cbar",
        sync_relaxed=True, **CLUSTER),
    row("barrier.cluster.wait", "barrier.cluster.wait;", acq=True, sync="cbar", **CLUSTER),
    # proxy fences
    row("fence.proxy.async.shared::cta", "fence.proxy.async.shared::cta;", fence=frozenset({"cta"})),
    row("fence.proxy.async.shared::cluster", "fence.proxy.async.shared::cluster;",
        fence=frozenset({"cta", "cluster"})),
    row("fence.proxy.async.global", "fence.proxy.async.global;", fence=frozenset({"global"})),
    row("fence.proxy.async", "fence.proxy.async;", fence=frozenset({"cta", "cluster", "global"})),
    row("one-way release read", "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;",
        fence_uni="rel_read"),
    row("one-way release", "fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster;",
        fence_uni="rel"),
    row("one-way acquire", "fence.proxy.async::generic.acquire.sync_restrict::shared::cluster.cluster;",
        fence_uni="acq"),
    # fences that are not proxy fences
    row("fence.acq_rel.cta", "fence.acq_rel.cta;", **MEM_BOTH),
    row("fence.acq_rel.gpu", "fence.acq_rel.gpu;", **MEM_BOTH, **CLUSTER),
    row("fence.sc.cluster", "fence.sc.cluster;", **MEM_BOTH, **CLUSTER),
    row("fence.acquire restricted", "fence.acquire.sync_restrict::shared::cluster.cluster;", acq=True,
        sync="mem", **CLUSTER),
    row("fence.release restricted", "fence.release.sync_restrict::shared::cta.cluster;", rel=True,
        sync="mem", **CLUSTER),
    row("membar.cta", "membar.cta;", **MEM_BOTH),
    row("membar.gl", "membar.gl;", **MEM_BOTH, **CLUSTER),
    row("membar.sys", "membar.sys;", **MEM_BOTH, **CLUSTER),
    row("fence.mbarrier_init", "fence.mbarrier_init.release.cluster;"),
    row("fence.proxy.tensormap", "fence.proxy.tensormap::generic.release.gpu;"),
    row("fence.proxy.alias", "fence.proxy.alias;"),
    # calls
    row("call vprintf", "{\n\t.param .b64 param0;\n\tst.param.b64 [param0], %rd1;\n"
        "\t.param .b64 param1;\n\tst.param.b64 [param1], %rd1;\n\t.param .b32 retval0;\n"
        "\tcall.uni (retval0), vprintf, (param0, param1);\n\t}"),
    row("call unknown", "call.uni helper, ();", rel=True, acq=True, sync="call",
        unmodelled="call helper"),
    # other memory instructions
    row("prefetch", "prefetch.global.L2 [%rd3];", G),
    row("unknown opcode with memory operand", "suld.b.1d.b32.trap {%r3}, [%rd1, {%r2}];", G,
        unmodelled="suld.b.1d.b32.trap"),
]


def nondefault(e: Event) -> dict:
    return {f.name: getattr(e, f.name) for f in dataclasses.fields(Event)
            if getattr(e, f.name) != f.default}


@pytest.mark.parametrize("ptx, fields, origin", ROWS)
def test_classify_table(ptx, fields, origin):
    c = events(TABLE_MODULE.replace("// ROW", ptx))
    assert c.instrs[-2].text in ptx                              # [-1] is the closing ret
    assert nondefault(c.events[-2]) == fields
    if origin is not None:
        assert c.addr_origin[-2] == origin


def test_table_has_no_unmodelled_prelude():
    c = events(TABLE_MODULE.replace("// ROW", ""))
    assert not any(e.unmodelled for e in c.events)


# ---- registers: scopes, names without '%', ranges

SCOPED = """\
.version 9.5
.target sm_100a
.address_size 64
.shared .align 8 .b64 mbar;

.visible .entry k(.param .u64 k_out)
{
	.reg .b32 %r<91>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [k_out];
	mov.u32 %r1, mbar;
	mov.u32 %r90, %cluster_ctarank;
	{
	.reg .b32 addr;
	mapa.shared::cluster.u32 addr, %r1, %r90;
	mbarrier.arrive.shared::cluster.b64 _, [addr];
	}
	{
	.reg .b32 addr;
	mov.u32 addr, mbar;
	mbarrier.arrive.shared::cluster.b64 _, [addr];
	}
	{
	.reg .b64 %tmp;
	cvta.shared.u64 %tmp, %rd1;
	st.u32 [%tmp], %r1;
	}
	{
	.reg .b64 %tmp;
	cvta.to.global.u64 %tmp, %rd1;
	st.u32 [%tmp], %r1;
	}
	{
	.reg .b32 bid;
	mov.b32 bid, 5;
	bar.sync bid, 128;
	}
	{
	.reg .b32 %rx;
	.reg .pred %px;
	elect.sync %rx|%px, -1;
	}
	ret;
}
"""


def test_scoped_registers_are_not_merged():
    c = events(SCOPED)
    arrives = [k for k, s in enumerate(c.instrs) if s.op.startswith("mbarrier.arrive")]
    assert [c.events[k].sync_cluster for k in arrives] == [True, False]   # mapa vs own address
    assert [c.addr_origin[k] for k in arrives] == [frozenset("R"), frozenset("S")]
    stores = [k for k, s in enumerate(c.instrs) if s.op == "st.u32"]
    assert [c.events[k].src_w for k in stores] == [True, False]           # %tmp: shared vs global
    assert c.prov.origin["addr@1"] == {"R"} and c.prov.origin["addr@2"] == {"S"}
    assert "addr" not in c.prov.origin


def test_register_without_percent_folds_barrier_id():
    c = events(SCOPED)
    bar = next(k for k, s in enumerate(c.instrs) if s.base == "bar")
    assert c.events[bar].bar_id == "bid" and c.bar_ids[bar] == 5


def test_register_declarations():
    module = parse(SCOPED)
    func = module.functions[0]
    regs = registers(func)
    assert regs.key("%r90", 0) == "%r90" and regs.key("%r90", 3) == "%r90"    # range, seen from inside
    assert not regs.declares(0, "%r91")
    assert regs.key("addr", 1) == "addr@1" and regs.key("addr", 2) == "addr@2"
    assert regs.key("addr", 0) is None                                       # not visible outside
    assert regs.key("mbar", 1) is None and regs.key("_", 1) is None          # a symbol, the sink
    assert regs.key("%tid", 0) == "%tid"                                     # a special register
    c = classify_function(module, func, module_symbols(module))
    elect = next(s for s in c.instrs if s.base == "elect")
    assert destinations(elect, c.prov) == [f"%rx@{elect.scope}", f"%px@{elect.scope}"]

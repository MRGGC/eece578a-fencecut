"""The shared-memory address abstraction (P2 step 10): buffer tags and mbarrier hub keys."""
import pathlib

import pytest

from fencecut import address as A
from fencecut.address import DYNAMIC, Addr, Offsets, may_alias, offsets_of
from fencecut.classify import classify_function, module_symbols
from fencecut.graph import build_graph
from fencecut.ptx import parse, parse_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG2 = ROOT / "corpus/out/synthetic"

HEADER = """\
.version 9.5
.target sm_90a
.address_size 64
.extern .shared .align 16 .b8 smem[];
.extern .shared .align 128 .b8 smem2[];

.visible .entry k(.param .u64 k_p)
{
	.reg .pred %p<9>;
	.reg .b16 %rs<9>;
	.reg .b32 %r<99>;
	.reg .b64 %rd<99>;
	.shared .align 128 .b8 bufa[1024];
	.shared .align 128 .b8 bufb[1024];
	.shared .align 8 .b64 bar0;
"""


def kernel(body: str):
    mod = parse(HEADER + body + "\n\tret;\n}\n")
    c = classify_function(mod, mod.functions[0], module_symbols(mod))
    return mod, c


def at(c, text: str) -> int:
    """Index of the instruction whose text starts with `text`."""
    return next(k for k, s in enumerate(c.instrs) if s.text.strip().startswith(text))


def addr(body: str, text: str):
    mod, c = kernel(body)
    return A.address_of(c, at(c, text), mod)


def offs(*values):
    return offsets_of(values)


# ---- may_alias

def test_may_alias_rules():
    q0, k0 = Addr("q", offs(0)), Addr("k", offs(0))
    assert not may_alias(q0, k0, 4, 4)                       # different symbols
    assert may_alias(Addr(None), k0, 4, 4)                   # unknown base aliases everything
    assert may_alias(Addr("q"), q0, 4, 4)                    # unknown offsets inside q
    assert not may_alias(Addr("q", offs(0)), Addr("q", offs(16)), 16, 16)
    assert may_alias(Addr("q", offs(0)), Addr("q", offs(12)), 16, 4)
    assert may_alias(Addr("q", offs(0)), Addr("q", offs(4096)), None, 4)   # unknown size: to the end
    assert not may_alias(Addr("q", offs(4096)), Addr("q", offs(0)), None, 4096)
    # strided: 0, 32, 64, ... (4 bytes each) never meets 16, 48, ... (4 bytes each)
    a = Addr("q", Offsets(0, 32000, 32))
    b = Addr("q", Offsets(16, 32016, 32))
    assert not may_alias(a, b, 4, 4)
    assert may_alias(a, b, 20, 4)


def test_offsets_cap_becomes_a_strided_interval():
    o = offsets_of(range(0, 4096, 4))
    assert not o.finite and (o.lo, o.hi, o.stride) == (0, 4092, 4)


# ---- transfer functions

def test_distinct_symbols_do_not_alias():
    body = """
	mov.u32 %r1, bufa;
	mov.u32 %r2, bufb;
	st.shared.u32 [%r1], %r9;
	st.shared.u32 [%r2], %r9;"""
    mod, c = kernel(body)
    a = A.address_of(c, at(c, "st.shared.u32 [%r1]"), mod)
    b = A.address_of(c, at(c, "st.shared.u32 [%r2]"), mod)
    assert (a.base, b.base) == ("bufa", "bufb")
    assert not may_alias(a, b, 4, 4)


def test_same_symbol_distinct_constant_offsets():
    body = """
	mov.u32 %r1, smem;
	add.s32 %r2, %r1, 1024;
	mov.u32 %r3, 2048;
	add.s32 %r4, %r3, %r1;
	st.shared.v4.u32 [%r2], {%r9, %r9, %r9, %r9};
	st.shared.u32 [%r4+-4], %r9;
	st.shared.u32 [%r1+1036], %r9;"""
    mod, c = kernel(body)
    a = A.address_of(c, at(c, "st.shared.v4.u32"), mod)
    b = A.address_of(c, at(c, "st.shared.u32 [%r4"), mod)
    d = A.address_of(c, at(c, "st.shared.u32 [%r1+"), mod)
    assert a == Addr(DYNAMIC, offs(1024)) and b == Addr(DYNAMIC, offs(2044)) and d == Addr(DYNAMIC, offs(1036))
    assert not may_alias(a, b, 16, 4)
    assert may_alias(a, d, 16, 4)                            # 1036 is inside [1024, 1040)


def test_extern_arrays_share_one_base():
    a = addr("\tmov.u32 %r1, smem2;\n\tst.shared.u32 [%r1], %r9;", "st.shared")
    b = addr("\tmov.u32 %r1, smem;\n\tst.shared.u32 [%r1], %r9;", "st.shared")
    assert a.base == b.base == DYNAMIC and may_alias(a, b, 4, 4)


def test_stage_indexed_array_is_bounded_or_unknown():
    # CUTLASS-style: stage = counter mod 6 through a magic multiply -> unknown offsets in smem
    body = """
	mov.u32 %r1, smem;
	mov.u32 %r2, 0;
$L_loop:
	add.s32 %r2, %r2, 1;
	mul.hi.u32 %r3, %r2, -1431655765;
	shr.u32 %r4, %r3, 2;
	mul.lo.s32 %r5, %r4, 6;
	sub.s32 %r6, %r2, %r5;
	shl.b32 %r7, %r6, 3;
	add.s32 %r8, %r1, %r7;
	mbarrier.arrive.shared::cta.b64 _, [%r8];
	add.s32 %r10, %r8, 48;
	mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r10], 0;
	@%p1 bra $L_loop;"""
    mod, c = kernel(body)
    full = A.address_of(c, at(c, "mbarrier.arrive"), mod)
    empty = A.address_of(c, at(c, "mbarrier.try_wait"), mod)
    assert full.base == empty.base == DYNAMIC and full.offsets is None and empty.offsets is None
    assert may_alias(full, empty, 8, 8)                      # the advisor's limit: cannot separate them
    assert A.mbar_key(c, at(c, "mbarrier.arrive"), mod) is None


def test_stage_clamped_by_selp_is_bounded():
    # Triton: stage = (stage + 1 > 2) ? 0 : stage + 1
    body = """
	mov.u32 %r1, smem;
	mov.u32 %r2, 0;
$L_loop:
	add.s32 %r3, %r2, 1;
	setp.gt.s32 %p1, %r3, 2;
	selp.b32 %r2, 0, %r3, %p1;
	shl.b32 %r4, %r2, 3;
	add.s32 %r5, %r1, %r4;
	add.s32 %r6, %r5, 4096;
	mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r6], 0;
	@%p2 bra $L_loop;"""
    mod, c = kernel(body)
    a = A.address_of(c, at(c, "mbarrier.try_wait"), mod)
    assert a == Addr(DYNAMIC, offs(4096, 4104, 4112))
    k = at(c, "mbarrier.try_wait")
    assert A.mbar_keys(c, k, mod) == {("mbar", DYNAMIC, o) for o in (4096, 4104, 4112)}
    assert A.mbar_key(c, k, mod) is None                     # several objects: not one key


def test_selp_not_refined_across_a_label():
    body = """
	mov.u32 %r2, 0;
$L_loop:
	add.s32 %r3, %r2, 1;
	setp.gt.s32 %p1, %r3, 2;
$L_mid:
	selp.b32 %r2, 0, %r3, %p1;
	@%p1 bra $L_loop;
	mov.u32 %r1, smem;
	add.s32 %r5, %r1, %r2;
	st.shared.u32 [%r5], %r9;"""
    a = addr(body, "st.shared")
    assert a.base == DYNAMIC and a.offsets is None


def test_selp_guard_with_two_predicates_is_not_refined():
    # setp p|q writes q = !(x > 2): selp on q must not be read as selp on p
    body = """
	mov.u32 %r2, 0;
$L_loop:
	add.s32 %r3, %r2, 1;
	setp.gt.s32 %p1|%p2, %r3, 2;
	selp.b32 %r2, 0, %r3, %p2;
	bra $L_loop;
	mov.u32 %r1, smem;
	add.s32 %r5, %r1, %r2;
	st.shared.u32 [%r5], %r9;"""
    a = addr(body, "st.shared")
    assert a.base == DYNAMIC and a.offsets is None


def test_wrapped_arithmetic_is_reduced_before_a_shift():
    body = """
	mov.u32 %r1, 65537;
	mul.lo.s32 %r2, %r1, 65536;
	shr.u32 %r3, %r2, 4;
	mov.u32 %r4, bufa;
	add.s32 %r5, %r4, %r3;
	st.shared.u32 [%r5], %r9;"""
    assert addr(body, "st.shared") == Addr("bufa", offs(4096))      # (2^32 + 65536) mod 2^32 >> 4


def test_cvta_round_trip_and_space_mismatch():
    body = """
	mov.u64 %rd1, bufa;
	cvta.shared.u64 %rd2, %rd1;
	add.s64 %rd3, %rd2, 64;
	st.u32 [%rd3], %r9;
	cvta.to.shared.u64 %rd4, %rd3;
	cvt.u32.u64 %r1, %rd4;
	st.shared.u32 [%r1+4], %r9;
	st.shared.u32 [%rd3], %r9;
	cvt.u32.u64 %r2, %rd3;
	st.shared.u32 [%r2], %r9;"""
    mod, c = kernel(body)
    assert A.address_of(c, at(c, "st.u32 [%rd3]"), mod) == Addr("bufa", offs(64))       # generic
    assert A.address_of(c, at(c, "st.shared.u32 [%r1+4]"), mod) == Addr("bufa", offs(68))
    assert not A.address_of(c, at(c, "st.shared.u32 [%rd3]"), mod).known   # a generic address in .shared
    assert not A.address_of(c, at(c, "st.shared.u32 [%r2]"), mod).known    # truncated generic address


def test_mapa_keeps_base_and_offset_and_marks_remote():
    body = """
	mov.u32 %r1, bar0;
	mapa.shared::cluster.u32 %r2, %r1, %r9;
	mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%r2];
	mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r1], 0;"""
    mod, c = kernel(body)
    arrive, wait = at(c, "mbarrier.arrive"), at(c, "mbarrier.try_wait")
    a = A.address_of(c, arrive, mod)
    assert a == Addr("bar0", offs(0), remote=True)
    assert A.mbar_key(c, arrive, mod) == A.mbar_key(c, wait, mod) == ("mbar", "bar0", 0)


def test_scoped_registers_are_not_merged():
    body = """
	mov.u32 %r1, bufa;
	mov.u32 %r2, bufb;
	{
	.reg .b32 %t;
	mov.u32 %t, %r1;
	st.shared.u32 [%t], %r9;
	}
	{
	.reg .b32 %t;
	mov.u32 %t, %r2;
	st.shared.u32 [%t+8], %r9;
	}"""
    mod, c = kernel(body)
    stores = [k for k, s in enumerate(c.instrs) if s.op == "st.shared.u32"]
    assert [A.address_of(c, k, mod) for k in stores] == [Addr("bufa", offs(0)), Addr("bufb", offs(8))]


def test_unknown_inputs_give_unknown_addresses():
    body = """
	mov.u32 %r1, bufa;
	ld.shared.u32 %r2, [%r1];
	st.shared.u32 [%r2], %r9;
	add.s32 %r3, %r1, %r2;
	st.shared.u32 [%r3], %r9;
	mbarrier.arrive.shared::cta.b64 %rd5, [%r1];
	cvt.u32.u64 %r4, %rd5;
	add.s32 %r6, %r1, %r4;
	st.shared.u32 [%r6], %r9;
	ld.param.u32 %r7, [k_p];
	add.s32 %r8, %r1, %r7;
	st.shared.u32 [%r8], %r9;"""
    mod, c = kernel(body)
    assert not A.address_of(c, at(c, "st.shared.u32 [%r2]"), mod).known   # a pointer loaded from shared
    assert not A.address_of(c, at(c, "st.shared.u32 [%r3]"), mod).known   # bufa + that pointer
    assert not A.address_of(c, at(c, "st.shared.u32 [%r6]"), mod).known   # an mbarrier state is not modelled
    p = A.address_of(c, at(c, "st.shared.u32 [%r8]"), mod)                 # a parameter is a plain integer
    assert p.base == "bufa" and p.offsets is None


def test_register_widened_in_a_loop_keeps_its_base():
    body = """
	mov.u32 %r1, bufb;
$L:
	st.shared.u32 [%r1], %r9;
	add.s32 %r1, %r1, 128;
	bra $L;"""
    a = addr(body, "st.shared")
    assert a.base == "bufb" and a.offsets is None


def test_access_sizes():
    body = """
	mov.u32 %r1, smem;
	ld.param.u64 %rd1, [k_p];
	st.shared.v4.b32 [%r1], {%r9, %r9, %r9, %r9};
	ld.shared.v2.u8 {%rs1, %rs2}, [%r1];
	st.shared.u16 [%r1], %rs1;
	atom.shared.add.u64 %rd2, [%r1], 1;
	stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r1], {%r9, %r9, %r9, %r9};
	cp.async.ca.shared.global [%r1], [%rd1], 16;
	mov.u32 %r2, 4096;
	cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], %r2;
	cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%rd1, {%r9, %r9}], [%r1];
	tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 32;"""
    mod, c = kernel(body)
    an = A.analyze(c, mod)
    sizes = {s.op: A.access_size(s, an) for s in c.instrs}
    assert sizes["st.shared.v4.b32"] == 16
    assert sizes["ld.shared.v2.u8"] == 2
    assert sizes["st.shared.u16"] == 2
    assert sizes["atom.shared.add.u64"] == 8
    assert sizes["stmatrix.sync.aligned.m8n8.x4.shared.b16"] == 16
    assert sizes["cp.async.ca.shared.global"] == 16
    assert sizes["cp.async.bulk.global.shared::cta.bulk_group"] == 4096
    assert A.access_size(c.instrs[at(c, "cp.async.bulk.global")]) is None   # register size, no analysis
    assert sizes["cp.async.bulk.tensor.2d.global.shared::cta.bulk_group"] is None
    assert sizes["tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32"] == 4


# ---- descriptors

def test_wgmma_descriptor_triton_style():
    # Triton: (addr >> 4) & 0x7FFF or bfe.u32 addr, 4, 15; then cvt.u64 and `or` with the high bits
    body = """
	mov.u32 %r1, smem;
	add.s32 %r2, %r1, 32768;
	shr.u32 %r3, %r2, 4;
	add.s32 %r4, %r3, 2;
	and.b32 %r5, %r4, 32767;
	bfe.u32 %r6, %r1, 4, 15;
	cvt.u64.u32 %rd1, %r5;
	cvt.u64.u32 %rd2, %r6;
	or.b64 %rd3, %rd1, 4611686293305294848;
	or.b64 %rd4, %rd2, 4611686293305294848;
	wgmma.fence.sync.aligned;
	wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%r10, %r11}, %rd3, %rd4, %p1, 1, 1, 0, 0;"""
    mod, c = kernel(body)
    rs = A.regions(c, at(c, "wgmma.mma_async"), mod)
    assert [r.addr for r in rs] == [Addr(DYNAMIC, offs(32800)), Addr(DYNAMIC, offs(0))]
    assert all(r.size is None for r in rs)


def test_wgmma_descriptor_packed_halves_and_register_a():
    # TileLang/CUTLASS: 16-bit field packed with a 16-bit LBO, then {lo, hi} into 64 bits
    body = """
	mov.u32 %r1, bufb;
	shr.u32 %r2, %r1, 4;
	cvt.u16.u32 %rs1, %r2;
	and.b16 %rs2, %rs1, 16383;
	mov.u16 %rs3, 1;
	mov.b32 %r3, {%rs2, %rs3};
	add.s32 %r4, %r3, 8;
	mov.u32 %r5, 1073741888;
	mov.b64 %rd1, {%r4, %r5};
	wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%r10, %r11}, {%r12, %r13, %r14, %r15}, %rd1, %p1, 1, 1, 1;"""
    mod, c = kernel(body)
    rs = A.regions(c, at(c, "wgmma.mma_async"), mod)
    assert [r.addr for r in rs] == [Addr("bufb", offs(128))]


def test_descriptor_from_memory_or_misaligned_base_is_unknown():
    body = """
	mov.u32 %r1, bufa;
	ld.shared.u64 %rd1, [%r1];
	mov.u32 %r2, bar0;
	shr.u32 %r3, %r2, 4;
	cvt.u64.u32 %rd2, %r3;
	tcgen05.mma.cta_group::1.kind::f16 [%r9], %rd1, %rd2, %r9, %p1;"""
    mod, c = kernel(body)
    rs = A.regions(c, at(c, "tcgen05.mma"), mod)
    assert [r.addr.known for r in rs] == [False, False]      # loaded from memory; bar0 is 8-aligned


# ---- graph helpers and Figure 2

def roles(fg):
    """Q (the cp.async wait), K (the K-buffer stores), and the three sinks, by role. The TMA stores
    come in (Q, K) pairs in program order (as in test_fig2.py)."""
    src = {"Q": [s for s in fg.sources if s.kind == "cpasync_wait"],
           "K": [s for s in fg.sources if s.kind == "plain"]}
    stores = sorted((s for s in fg.sinks if s.kind == "tma_store"), key=lambda s: s.instr)
    assert stores and len(stores) % 2 == 0
    sink = {"load": [s for s in fg.sinks if s.kind == "tma_load"],
            "store_q": stores[0::2], "store_k": stores[1::2]}
    return src, sink


@pytest.mark.parametrize("arch", ["sm_90a", "sm_100a"])
def test_fig2_buffers(arch):
    mod = parse_file(FIG2 / f"fig2_none.{arch}.ptx")
    fg = build_graph(mod, mod.entries()[0])
    c = fg.classified
    src, sink = roles(fg)
    assert src["Q"] and src["K"] and all(sink.values())
    expected_src = {"Q": "_ZZ4fig2E1q", "K": "_ZZ4fig2E1k"}
    expected_sink = {"load": "_ZZ4fig2E1k", "store_q": "_ZZ4fig2E1q", "store_k": "_ZZ4fig2E1k"}
    for role, items in src.items():
        for s in items:
            assert {r.addr.base for r in A.source_regions(fg, s)} == {expected_src[role]}
    for role, items in sink.items():
        for s in items:
            assert [r.addr for r in A.sink_regions(fg, s)] == [Addr(expected_sink[role], offs(0))]
            assert [r.size for r in A.sink_regions(fg, s)] == [4096]
    # the k_full mbarrier: one proven object, shared by the arrive and the wait
    mbar = [k for k, e in enumerate(c.events) if e.sync == "mbar"]
    assert mbar and {A.mbar_key(c, k, mod) for k in mbar} == {("mbar", "_ZZ4fig2E6k_full", 0)}
    # Q, K and k_full are pairwise non-aliasing
    q = A.sink_regions(fg, sink["store_q"][0])[0]
    kbuf = A.sink_regions(fg, sink["load"][0])[0]
    kfull = A.regions(c, mbar[0], mod)[0]
    for x, y in ((q, kbuf), (q, kfull), (kbuf, kfull)):
        assert not may_alias(x.addr, y.addr, x.size, y.size)


def test_fig2_pair_tags_by_role():
    """`personal/p2-plan.md`, Expected Figure-2 results: aliasing Q->store Q, K->store K, K->load;
    one-location-only for the other three."""
    mod = parse_file(FIG2 / "fig2_none.sm_90a.ptx")
    fg = build_graph(mod, mod.entries()[0])
    src, sink = roles(fg)
    tags = {}
    for s_role, sources in src.items():
        for k_role, sinks in sink.items():
            pair = {A.pair_tag(fg, s, k) for s in sources for k in sinks}
            tags[s_role, k_role] = "aliasing" if "aliasing" in pair else "one-location-only"
    assert tags == {("Q", "store_q"): "aliasing", ("K", "store_k"): "aliasing", ("K", "load"): "aliasing",
                    ("Q", "load"): "one-location-only", ("Q", "store_k"): "one-location-only",
                    ("K", "store_q"): "one-location-only"}


def test_without_the_module_module_symbols_merge():
    """address_of without the module cannot tell module-scope .shared symbols apart: it merges
    them into DYNAMIC, which only loses precision."""
    mod = parse(HEADER.replace(".extern .shared .align 128 .b8 smem2[];",
                               ".shared .align 128 .b8 gsym[64];")
                + "\tmov.u32 %r1, gsym;\n\tst.shared.u32 [%r1], %r9;\n\tret;\n}\n")
    c = classify_function(mod, mod.functions[0], module_symbols(mod))
    k = at(c, "st.shared")
    assert A.Addresses(c).address("[%r1]", c.instrs[k].scope, "shared").base == DYNAMIC
    assert A.Addresses(c, mod).address("[%r1]", c.instrs[k].scope, "shared").base == "gsym"

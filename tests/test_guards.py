"""guards.py: which threads run each block and each predicated instruction (P2 step 11)."""
import pathlib

import pytest

from fencecut.cfg import build_cfg
from fencecut.classify import classify_function, module_symbols
from fencecut.guards import Guard, analyse, guards, instr_guard, ntid_of
from fencecut.ptx import parse, parse_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGS = "\t.reg .pred %p<16>;\n\t.reg .b32 %r<16>;\n"


def kernel(body: str, launch: str = ".maxntid 128, 1, 1\n") -> str:
    return (".version 9.5\n.target sm_90a\n.address_size 64\n"
            ".shared .align 16 .b8 buf[64];\n\n"
            f".visible .entry k(\n\t.param .u32 k_n\n)\n{launch}{{\n{REGS}{body}}}\n")


def analysis(body: str, launch: str = ".maxntid 128, 1, 1\n"):
    module = parse(kernel(body, launch))
    func = module.functions[0]
    c = classify_function(module, func, module_symbols(module))
    cfg = build_cfg(func, c.instrs, c.events)
    return cfg, c, analyse(cfg, c, ntid_of(module, func))


def instr(c, text: str) -> int:
    """Index of the one instruction whose text contains `text`."""
    [k] = [k for k, s in enumerate(c.instrs) if text in s.text]
    return k


def block(cfg, c, text: str) -> int:
    return cfg.block_of[instr(c, text)]


def shape(g: Guard) -> tuple:
    return g.threads, g.warps, g.nthreads


TID0 = """\
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra JOIN;
	st.shared.u32 [buf], %r1;
JOIN:
	bar.sync 0;
	ret;
"""


def test_tid_zero_guards_its_block_but_not_the_join():
    cfg, c, a = analysis(TID0)
    g = a.blocks[block(cfg, c, "st.shared")]
    assert shape(g) == ("one_thread", 1, 1)
    assert g.why == "!%p1 (line 14: setp.ne.u32 %p1, %r1, 0)"
    assert a.blocks[0].threads == "all" and a.blocks[block(cfg, c, "bar.sync")].threads == "all"
    skip, issue = cfg.blocks[0].succ                       # '@%p1 bra JOIN' and the fallthrough
    assert shape(a.edge(0, skip)) == ("all", None, 127)             # every warp but lane 0
    assert shape(a.edge(0, issue)) == ("one_thread", 1, 1)
    assert shape(a.edge(1, cfg.blocks[1].succ[0])) == ("one_thread", 1, 1)
    assert guards(cfg, c, 128) == a.blocks


ELECT = """\
	mov.u32 %r1, %tid.x;
	shr.u32 %r2, %r1, 5;
	setp.eq.u32 %p1, %r2, 0;
	elect.sync %r3|%p2, -1;
	and.pred %p3, %p1, %p2;
	@%p3 st.shared.u32 [buf], 1;
	@%p2 st.shared.u32 [buf+4], 2;
	@%p1 st.shared.u32 [buf+8], 3;
	@!%p3 bra END;
	st.shared.u32 [buf+12], 4;
END:
	ret;
"""


def test_elect_sync_and_warp_index_by_shift():
    cfg, c, a = analysis(ELECT)
    assert shape(a.instr(instr(c, "[buf], 1"))) == ("one_thread", 1, 1)
    assert shape(a.instr(instr(c, "[buf+8]"))) == ("one_warp", 1, 32)
    # elect.sync alone, run by every warp: one lane in each of the 4 warps, so every warp issues
    assert shape(a.instr(instr(c, "[buf+4]"))) == ("all", None, 4)
    assert shape(a.blocks[block(cfg, c, "[buf+12]")]) == ("one_thread", 1, 1)
    assert "and.pred %p3, %p1, %p2" in a.blocks[block(cfg, c, "[buf+12]")].why


CUTLASS_ELECT = """\
	mov.u32 %r1, %tid.x;
	div.u32 %r2, %r1, 32;
	mov.u32 %r5, 0;
	mov.u32 %r6, -1;
	shfl.sync.idx.b32 %r3|%p4, %r2, %r5, 31, %r6;
	mov.u32 %r4, %r5;
	{
	.reg .b32 %rx;
	.reg .pred %px;
	elect.sync %rx|%px, %r6;
	@%px mov.s32 %r4, 1;
	}
	setp.ne.s32 %p1, %r3, 1;
	setp.eq.s32 %p2, %r4, 0;
	or.pred %p3, %p1, %p2;
	@%p3 bra END;
	st.shared.u32 [buf], %r1;
END:
	ret;
"""


def test_cutlass_elect_one_sync_in_warp_one():
    """canonical_warp_idx_sync (shfl of tid / 32) == 1 && elect_one_sync(): thread 32."""
    cfg, c, a = analysis(CUTLASS_ELECT)
    g = a.blocks[block(cfg, c, "st.shared")]
    assert shape(g) == ("one_thread", 1, 1) and "or.pred %p3" in g.why
    assert a.sets[block(cfg, c, "st.shared")][0].mask == 1 << 32


WARP_GROUPS = """\
	mov.u32 %r1, %tid.x;
	shr.u32 %r2, %r1, 7;
	shfl.sync.idx.b32 %r3, %r2, 0, 31, -1;
	setp.eq.s32 %p1, %r3, 0;
	@%p1 bra PRODUCER;
	add.s32 %r4, %r3, -1;
	setp.gt.u32 %p2, %r4, 1;
	@%p2 bra END;
	st.shared.u32 [buf], 1;
	bra.uni END;
PRODUCER:
	shr.u32 %r5, %r1, 5;
	and.b32 %r6, %r5, 3;
	setp.ne.s32 %p3, %r6, 0;
	@%p3 bra END;
	st.shared.u32 [buf+4], 2;
END:
	shr.u32 %r7, %r1, 5;
	setp.ge.u32 %p4, %r7, 4;
	@%p4 st.shared.u32 [buf+8], 3;
	ret;
"""


def test_warp_group_role_dispatch():
    """CUTLASS's cooperative kernel: warp group 0 produces (its warp 0 issues), 1 and 2 consume."""
    cfg, c, a = analysis(WARP_GROUPS, ".maxntid 384, 1, 1\n")
    assert shape(a.blocks[block(cfg, c, "[buf], 1")]) == ("warp_subset", 8, 256)
    assert shape(a.blocks[block(cfg, c, "shr.u32 %r5")]) == ("warp_subset", 4, 128)
    assert shape(a.blocks[block(cfg, c, "[buf+4]")]) == ("one_warp", 1, 32)
    assert shape(a.instr(instr(c, "[buf+8]"))) == ("warp_subset", 8, 256)     # warp_idx >= 4
    assert a.blocks[block(cfg, c, "shr.u32 %r7")].threads == "all"


AND_OR = """\
	mov.u32 %r1, %tid.x;
	ld.param.u32 %r2, [k_n];
	setp.eq.u32 %p1, %r1, 0;
	setp.eq.u32 %p2, %r1, 32;
	setp.lt.u32 %p3, %r1, 32;
	setp.ne.u32 %p4, %r2, 0;
	or.pred %p5, %p1, %p2;
	or.pred %p6, %p1, %p4;
	and.pred %p7, %p3, %p4;
	setp.eq.and.u32 %p8, %r1, 5, %p3;
	@%p5 st.shared.u32 [buf], 1;
	@%p6 st.shared.u32 [buf+4], 2;
	@%p7 st.shared.u32 [buf+8], 3;
	@!%p7 st.shared.u32 [buf+12], 4;
	@%p8 st.shared.u32 [buf+16], 5;
	ret;
"""


def test_and_pred_and_or_pred():
    cfg, c, a = analysis(AND_OR)
    assert shape(a.instr(instr(c, "[buf], 1"))) == ("warp_subset", 2, 2)    # tid 0 or 32
    assert a.instr(instr(c, "[buf+4]")).threads == "all"                    # or with unknown
    assert shape(a.instr(instr(c, "[buf+8]"))) == ("one_warp", 1, 32)       # and: the narrower
    assert a.instr(instr(c, "[buf+12]")).threads == "all"                   # not of an upper bound
    assert shape(a.instr(instr(c, "[buf+16]"))) == ("one_thread", 1, 1)     # setp.eq.and


NESTED = """\
	mov.u32 %r1, %tid.x;
	mov.u32 %r2, %laneid;
	shr.u32 %r3, %r1, 5;
	setp.ne.u32 %p1, %r3, 1;
	@%p1 bra OUT;
	setp.ne.u32 %p2, %r2, 3;
	@%p2 bra INNER_END;
LOOP:
	st.shared.u32 [buf], %r1;
	ld.param.u32 %r4, [k_n];
	setp.ne.u32 %p3, %r4, 0;
	@%p3 bra LOOP;
INNER_END:
	st.shared.u32 [buf+4], %r1;
OUT:
	ret;
"""


def test_nested_guards_and_a_loop_inside():
    cfg, c, a = analysis(NESTED)
    g = a.blocks[block(cfg, c, "[buf], %r1")]       # the loop header: entered once, back edge
    assert shape(g) == ("one_thread", 1, 1) and g.why.count("line") == 2
    assert a.sets[block(cfg, c, "[buf], %r1")][0].mask == 1 << 35
    assert shape(a.blocks[block(cfg, c, "[buf+4]")]) == ("one_warp", 1, 32)
    assert a.blocks[block(cfg, c, "ret")].threads == "all"


REDEFINED = """\
	mov.u32 %r1, %tid.x;
	ld.param.u32 %r2, [k_n];
	setp.eq.u32 %p1, %r2, 0;
	@%p1 bra SKIP;
	mov.u32 %r1, 7;
SKIP:
	setp.eq.u32 %p2, %r1, 0;
	@%p2 st.shared.u32 [buf], 1;
	ret;
"""


def test_a_register_defined_in_two_blocks_is_unknown():
    cfg, c, a = analysis(REDEFINED)
    assert a.instr(instr(c, "st.shared")).threads == "all"


def test_unknown_ntid():
    cfg, c, a = analysis(TID0, launch="")
    assert a.ntid is None
    assert shape(a.blocks[block(cfg, c, "st.shared")]) == ("one_thread", 1, 1)
    cfg, c, a = analysis(WARP_GROUPS, launch="")
    assert shape(a.blocks[block(cfg, c, "[buf+4]")]) == ("one_warp", 1, None)
    assert shape(a.blocks[block(cfg, c, "shr.u32 %r5")]) == ("warp_subset", None, None)


def test_ntid_of_the_header():
    def ntid(launch):
        module = parse(kernel("\tret;\n", launch))
        return ntid_of(module, module.functions[0])
    assert ntid(".reqntid 256\n") == 256
    assert ntid(".maxntid 384, 1, 1\n.minnctapersm 1\n") == 384
    assert ntid(".maxntid 512, 1, 1\n.reqntid 128, 1, 1\n") == 128
    assert ntid(".maxntid 16, 8, 1\n") is None and ntid("") is None


def test_instr_guard_reuses_the_latest_analysis():
    cfg, c, a = analysis(ELECT)
    assert instr_guard(c, instr(c, "[buf+8]")) == a.instr(instr(c, "[buf+8]"))
    assert instr_guard(c, instr(c, "[buf+8]"), cfg, 128).threads == "one_warp"


# ---- corpus files: the blocks and predicated instructions of the sinks

def corpus(path: pathlib.Path):
    if not path.exists():
        pytest.skip(f"{path.name}: run corpus/build.py first")
    module = parse_file(path)
    func = module.entries()[-1]
    c = classify_function(module, func)
    cfg = build_cfg(func, c.instrs, c.events)
    return module, func, cfg, c, analyse(cfg, c, ntid_of(module, func))


def sink_classes(c, a) -> dict[str, set]:
    """sink kind -> {(threads, warps)} of the sink instructions."""
    out: dict[str, set] = {}
    for k, e in enumerate(c.events):
        if e.is_sink:
            g = a.instr(k)
            out.setdefault(e.sink_kind, set()).add((g.threads, g.warps))
    return out


def test_figure2():
    module, func, cfg, c, a = corpus(ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx")
    assert a.ntid == 128
    for k, e in enumerate(c.events):              # the TMA load and the two stores: thread 0
        if e.is_sink:
            g = a.blocks[cfg.block_of[k]]
            assert shape(g) == ("one_thread", 1, 1) and "setp.ne.s32 %p6, %r1, 0" in g.why
    assert a.blocks[block(cfg, c, "mbarrier.init")].threads == "one_thread"
    rare = block(cfg, c, "[%r23], %r70")                 # the rare branch's first store
    label = func.resolve_label("$L__BB0_21", 0)           # its join: bar.sync, then the issuer test
    join = cfg.block_of[next(k for k, s in enumerate(c.instrs) if s.idx > label)]
    assert a.blocks[rare].threads == "all" and a.blocks[join].threads == "all"


def test_cutlass_cooperative_gemm():
    """Producer: warp group 0, its warp 0, the elected lane issues the TMA loads. Consumers: warp
    groups 1 and 2 (8 of 12 warps) issue wgmma; one consumer warp issues the TMA stores."""
    module, func, cfg, c, a = corpus(ROOT / "corpus/out/cutlass/gemm_sm90_coop_c1.sm_90a.ptx")
    assert a.ntid == 384
    assert sink_classes(c, a) == {"tma_load": {("one_thread", 1)},
                                  "wgmma": {("warp_subset", 8)},
                                  "tma_store": {("one_warp", 1)}}


def test_triton_persistent_matmul():
    """Per-instruction predicates: `@%p cp.async.bulk.tensor` with %p = and.pred of elect.sync and
    a thread test. Loads: warp 0's elected lane. Stores: tid < 128 and elect, one lane in each of
    warp group 0's 4 warps. wgmma: every warp."""
    module, func, cfg, c, a = corpus(ROOT / "corpus/out/triton/matmul_persistent.sm_90a.ptx")
    assert a.ntid == 256
    assert sink_classes(c, a) == {"tma_load": {("one_thread", 1)},
                                  "tma_store": {("warp_subset", 4)},
                                  "wgmma": {("all", None)}}
    assert all(a.blocks[cfg.block_of[k]].threads == "all"
               for k, e in enumerate(c.events) if e.is_sink)


def test_attach_threads_weights_figure2_sink_gaps():
    """graph.attach_threads: the gaps just before Figure 2's TMA issues run on one thread."""
    from fencecut.graph import attach_threads, build_graph
    path = ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx"
    if not path.exists():
        pytest.skip("corpus not built")
    mod = parse_file(path)
    fg = build_graph(mod, mod.functions[0])
    attach_threads(fg)
    for sk in fg.sinks:
        (d,) = [d for *_, d in fg.g.in_edges(sk.node, data=True)]
        assert d["threads"].threads == "one_thread" and d["threads"].warps == 1
    assert all("threads" in d for *_, d in fg.g.edges(data=True) if d["kind"] in ("gap", "arm"))

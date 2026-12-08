"""P7 instrumentation pass (fencecut/profile.py, `personal/p7-plan.md` Part 1).

(a) small hand-written kernels: one counter per key of every placer-cuttable edge, at the right
    kind of site (block, guarded run, an arm whose last event rewrites the predicate, critical
    edges by bra and by fallthrough, a jump table), fences without a counter, at_fences, reuse,
    and the gates catching tampering;
(b) on the laptop GPU (sm_89): a kernel with a loop, a divergent branch lane 0 does not take,
    critical edges, guarded runs and a rewritten predicate. The key counters equal the closed form,
    one counter at every distinct site agrees with them through profkeys.key_of_site, and the
    kernel's output is the same with and without counters;
(c) the gates (ptxas with the producer's flags) on corpus files.
"""
import argparse
import ctypes
import json
import pathlib
import re
import shutil
from ctypes import byref, c_int32, c_size_t, c_uint, c_uint64

import pytest

from fencecut import profile
from fencecut.classify import module_symbols
from fencecut.graph import build_graph, fingerprint
from fencecut.place import unmarked_mma_spans
from fencecut.profkeys import CounterMap, key_from_json, key_of_edge, key_of_instr, key_of_site
from fencecut.ptx import parse
from fencecut.sites import After, Before, FallInto, Split, site_of
from fencecut.weights import capacities, cuttable
from runner import cuda

ROOT = pathlib.Path(__file__).resolve().parents[1]

HEAD = """\
\t.reg .pred %p<8>;
\t.reg .b32 %r<16>;
\t.reg .b64 %rd<8>;
\t.reg .f32 %f<9>;
\t.shared .align 128 .b8 buf[256];
\t.shared .align 8 .b64 bar;
\tld.param.u64 %rd1, [k_in];
\tld.param.u64 %rd2, [k_out];
\tmov.u32 %r1, %tid.x;
\tmov.u32 %r2, buf;
\tmov.u32 %r3, bar;
\tmov.u32 %r4, 256;
\tmov.u32 %r5, 0;
\tsetp.eq.u32 %p1, %r1, 0;
\tsetp.ne.u32 %p2, %r1, 1;
"""
ST = "st.shared.u32 [%r2], %r1;"
ADD = "add.u32 %r6, %r1, 1;"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
FENCE = "fence.proxy.async.shared::cta;"


def kernel(lines, target="sm_90a", extra=""):
    body = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in lines if l)
    return (f".version 9.5\n.target {target}\n.address_size 64\n\n{extra}"
            f".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out,\n\t.param .u32 k_n\n)\n"
            f".reqntid 128\n{{\n{HEAD}{body}}}\n")


def graph_of(text):
    mod = parse(text)
    return build_graph(mod, mod.entries()[0])


def edge_keys(fg):
    uncut, _, _ = unmarked_mma_spans(fg)
    return {key_of_edge(fg, u, v) for u, v in cuttable(fg, uncuttable=uncut)}


def check_one_counter_per_key(original, new, cmap):
    """Every key of every placer-cuttable edge (and of every fence) has exactly one counter; the
    gates pass; static_w is the weights' static w."""
    mod = parse(original)
    syms = module_symbols(mod)
    rows = {}
    for c in cmap["counters"]:
        rows.setdefault(c["entry"], []).append(c)
    for func in mod.entries():
        fg = build_graph(mod, func, syms)
        keys = [key_from_json(c["key"]) for c in rows.get(func.name, [])]
        assert len(keys) == len(set(keys)), "a key with two counters"
        want = edge_keys(fg) | {key_of_instr(fg, f.instr) for f in fg.fences}
        assert set(keys) == want
        uncut, _, _ = unmarked_mma_spans(fg)
        w = capacities(fg, uncuttable=uncut)
        by_key = {}
        for e in w.static:
            by_key.setdefault(key_of_edge(fg, *e), set()).add(w.static[e])
        for c in rows.get(func.name, []):
            if not c.get("fence"):
                assert c["static_w"] in by_key[key_from_json(c["key"])]
    assert [c["i"] for c in cmap["counters"]] == list(range(len(cmap["counters"])))
    g = profile.gate(original, new, None, cmap=cmap, ptxas=False)
    assert g["ok"], g


def rows_by_key(cmap):
    return {tuple(c["key"]): c for c in cmap["counters"]}


# ---- (a) unit tests

def test_block_counters_and_map():
    text = kernel([ST, "bar.sync 0;", TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text, file="x.ptx")
    check_one_counter_per_key(text, new, cmap)
    assert cmap["version"] == 1 and cmap["file"] == "x.ptx" and cmap["declared"] == "added"
    assert cmap["capacity"] == len(cmap["counters"]) == 1     # one block: one counter
    assert cmap["entries"]["k"]["fingerprint"] == fingerprint(graph_of(text))
    assert f".visible .global .align 8 .u64 {profile.SYMBOL}[1];\n.visible .entry k(" in new
    assert "red.global.add.u64 [__fencecut_prof+0], 1;" in new and "vote" not in new
    # the static w of an 'all' block of a 128-thread CTA: 10**0 x 4 warps
    assert cmap["counters"][0]["static_w"] == 4


def test_guarded_run_gets_a_ballot_counter():
    text = kernel([ST, "@%p1 " + TMA_STORE, "@%p1 " + TMA_STORE, "setp.ne.u32 %p1, %r1, 7;", ADD, "ret;"])
    new, cmap = profile.instrument(text)
    check_one_counter_per_key(text, new, cmap)
    runs = [c for c in cmap["counters"] if c["key"][0] == "run"]
    assert len(runs) == 1 and runs[0]["guarded"] and runs[0]["site"] == "Before"
    assert "vote.sync.ballot.b32 %fencecut_b, %p1, %fencecut_m;" in new
    assert "0xffffffff" not in new


def test_negated_guard():
    text = kernel([ST, "@!%p2 " + TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text)
    check_one_counter_per_key(text, new, cmap)
    assert "vote.sync.ballot.b32 %fencecut_b, !%p2, %fencecut_m;" in new


def test_rewritten_predicate_arm_maps_to_the_block():
    """`@%p1 st; @%p1 mbarrier.try_wait %p1`: the last arm edge's site is an unguarded After, so its
    key is the block's, which has its counter; the run has its own guarded counter."""
    wait = "@%p1 mbarrier.try_wait.shared::cta.b64 %p1, [%r3], %rd3;"
    text = kernel([ST, "@%p1 " + ST, wait, ADD, "ret;"])
    fg = graph_of(text)
    k_wait = next(k for k, s in enumerate(fg.cfg.instrs) if s.op.startswith("mbarrier.try_wait"))
    (u, v), = [(u, v) for u, v, d in fg.g.edges(data=True)
               if d["kind"] == "arm" and u == ("out", k_wait)]
    assert fg.g[u][v]["guard"] is None
    assert site_of(fg, u, v) == After(fg.cfg.instrs[k_wait].idx)
    b = fg.cfg.block_of[k_wait]
    assert key_of_edge(fg, u, v) == ("block", b)
    new, cmap = profile.instrument(text)
    check_one_counter_per_key(text, new, cmap)
    keys = rows_by_key(cmap)
    assert ("block", b) in keys and not keys[("block", b)]["guarded"]
    assert sum(1 for k in keys if k[0] == "run") == 1


def test_critical_edges_each_get_their_own_trampoline():
    """Two critical bra edges into L1 (two keys): two trampolines, one counter each (placing
    fences there would share one: sites.place)."""
    text = kernel([ST, "@%p1 bra L1;", ADD, "@%p2 bra L1;", ADD, "L1:", TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text)
    check_one_counter_per_key(text, new, cmap)
    splits = [c for c in cmap["counters"] if c["site"] == "Split"]
    assert len(splits) == 2 and {c["key"][0] for c in splits} == {"edge"}
    assert new.count("$fencecut_1:") == 1 and new.count("$fencecut_2:") == 1
    assert "bra $fencecut_1;" in new and "bra $fencecut_2;" in new
    assert profile.gate(text, new, None, cmap=cmap, ptxas=False)["diff"]["trampolines"] == 2


def test_critical_fallthrough_edge():
    text = kernel([ST, "@%p1 bra L2;", "L1:", ADD, "@%p2 bra L1;", "L2:", TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text)
    check_one_counter_per_key(text, new, cmap)
    sites = {c["site"] for c in cmap["counters"] if c["key"][0] == "edge"}
    assert "FallInto" in sites


def test_bra_and_fallthrough_into_the_same_label():
    """`@%p1 bra L1; L1:` with L1 also reached from elsewhere: the bra edge (trampoline) and the
    fallthrough (right after the branch) are two keys with two counters."""
    text = kernel([ST, "@%p2 bra L1;", ADD, "@%p1 bra L1;", "L1:", TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text)
    check_one_counter_per_key(text, new, cmap)
    fg = graph_of(text)
    b = fg.cfg.block_of[next(k for k, s in enumerate(fg.cfg.instrs) if s.text.startswith("@%p1 bra"))]
    keys = rows_by_key(cmap)
    assert {keys[("edge", b, i)]["site"] for i in range(2) if ("edge", b, i) in keys} == {"Split", "FallInto"}


def test_jump_table_with_a_repeated_label():
    """brx edges with the same label share one key (the lowest succ index) and one counter."""
    text = kernel([ST, "ts: .branchtargets L0, L1, L1, L2;", "brx.idx %r5, ts;",
                   "L0:", ADD, "L1:", ADD, "L2:", TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text)
    check_one_counter_per_key(text, new, cmap)
    edges = [c for c in cmap["counters"] if c["key"][0] == "edge"]
    assert len(edges) == 2                       # L1 (entries 1 and 2) and L2
    m = re.search(r"\.branchtargets L0, ([^,]+), ([^,]+), ([^;]+);", new)
    assert m.group(1) == m.group(2) != "L1" and m.group(3) not in ("L2", m.group(1))


def test_fences_without_an_edge_counter_get_one(monkeypatch):
    """A fence whose key no cuttable edge has gets a counter right before it (guarded if the fence
    is in a guarded run): forced here by an empty cuttable set."""
    text = kernel([ST, FENCE, TMA_STORE, "@%p1 " + ST, "@%p1 " + FENCE, "@%p1 " + TMA_STORE, "ret;"])
    monkeypatch.setattr(profile, "placer_cuttable", lambda fg: ([], frozenset()))
    new, cmap = profile.instrument(text)
    rows = cmap["counters"]
    assert [r["key"][0] for r in rows] == ["block", "run"] and all(r["fence"] for r in rows)
    assert rows[1]["guarded"] and "vote.sync.ballot.b32 %fencecut_b, %p1, %fencecut_m;" in new
    fg = graph_of(text)
    assert {key_from_json(r["key"]) for r in rows} == {key_of_instr(fg, f.instr) for f in fg.fences}
    assert cmap["entries"]["k"]["fences_without_slot"] == []
    lines = new.splitlines()
    for r in rows:                               # right before a fence
        k = next(i for i, l in enumerate(lines) if f"[__fencecut_prof+{8 * r['i']}]" in l)
        assert lines[k + 1].strip().endswith(FENCE)
    assert profile.gate(text, new, None, cmap=cmap, ptxas=False)["ok"]


def test_fences_in_a_counted_block_need_no_extra_counter():
    text = kernel([ST, FENCE, TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text)
    check_one_counter_per_key(text, new, cmap)
    assert not any(c.get("fence") for c in cmap["counters"])


def test_at_fences():
    text = kernel([ST, FENCE, "@%p1 bra L1;", "@!%p2 " + FENCE, "L1:", TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text, at_fences=True)
    assert cmap["mode"] == "at_fences"
    rows = cmap["counters"]
    assert [r["predicated"] for r in rows] == [False, True] and all("key" not in r for r in rows)
    assert "vote.sync.ballot.b32 %fencecut_b, !%p2, %fencecut_m;" in new
    mod = parse(text)
    for r in rows:
        s = mod.entries()[0].stmts[r["fence_stmt"]]
        assert s.op.startswith("fence.proxy.async") and r["line"] == s.line
    assert profile.gate(text, new, None, cmap=cmap, ptxas=False)["ok"]


def test_reuse_declared_array():
    decl = ".global .align 8 .b8 __fencecut_prof[40];\n"
    text = kernel([ST, "@%p1 bra L1;", ADD, "L1:", TMA_STORE, "ret;"], extra=decl)
    new, cmap = profile.instrument(text, reuse=True)
    assert cmap["declared"] == "reused" and cmap["capacity"] == 5 and len(cmap["counters"]) == 4
    assert new.count("__fencecut_prof[") == 1          # nothing declared
    assert profile.gate(text, new, None, cmap=cmap, ptxas=False)["ok"]
    small = kernel([ST, "@%p1 bra L1;", ADD, "@%p2 bra L1;", ADD, "L1:", TMA_STORE, "ret;"],
                   extra=".global .align 8 .b8 __fencecut_prof[16];\n")
    with pytest.raises(profile.InstrumentError, match="but __fencecut_prof holds 2 slots"):
        profile.instrument(small, reuse=True)
    with pytest.raises(profile.InstrumentError, match="already appears"):
        profile.instrument(text)
    with pytest.raises(profile.InstrumentError, match="does not define"):
        profile.instrument(kernel([ST, "ret;"]), reuse=True)
    with pytest.raises(profile.InstrumentError, match="aligned"):
        profile.instrument(kernel([ST, "ret;"], extra=".global .align 4 .b8 __fencecut_prof[64];\n"),
                           reuse=True)


def test_symbol_option():
    text = kernel([ST, "ret;"])
    new, cmap = profile.instrument(text, symbol="myprof")
    assert ".visible .global .align 8 .u64 myprof[1];" in new and "[myprof+0]" in new
    assert profile.gate(text, new, None, cmap=cmap, ptxas=False)["ok"]


def test_diff_gate_catches_tampering():
    text = kernel([ST, "@%p1 bra L1;", ADD, "@%p2 bra L1;", ADD, "L1:", TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text)
    ok = lambda t: profile.gate(text, t, None, cmap=cmap, ptxas=False)["ok"]
    assert ok(new)
    assert not ok(new.replace("add.u32 %r6, %r1, 1;", "add.u32 %r6, %r1, 2;", 1))   # changed stmt
    assert not ok(new.replace("[__fencecut_prof+8]", "[__fencecut_prof+0]"))       # slot twice
    assert not ok(new.replace("activemask.b32 %fencecut_m;", "activemask.b32 %fencecut_m; ADD;", 1))
    assert not ok(new.replace("ret;", "add.u32 %r7, %r1, 1;\n\tret;"))               # inserted stmt
    assert not ok(new.replace(".visible .global .align 8 .u64 __fencecut_prof[", ".global .u64 __fencecut_prof["))


def test_strip_counters_restores_placeholders():
    text = kernel([ST, "@%p1 " + TMA_STORE, "@%p1 " + TMA_STORE, "ret;"])
    new, cmap = profile.instrument(text)
    canon, slots = profile.strip_counters(new, added_decl=profile.declaration(profile.SYMBOL, cmap["capacity"]))
    assert sorted(slots) == list(range(len(cmap["counters"])))
    assert "%fencecut" not in canon and f"@%p1 {FENCE}" in canon
    assert canon.count(FENCE) == len(cmap["counters"])


def test_entries_filter_and_errors():
    text = kernel([ST, "ret;"])
    with pytest.raises(profile.InstrumentError, match="no entry"):
        profile.instrument(text, entries=["nope"])
    new, cmap = profile.instrument(text, entries="k")
    assert list(cmap["entries"]) == ["k"]


def test_cli(tmp_path):
    text = kernel([ST, "@%p1 bra L1;", ADD, "L1:", TMA_STORE, "ret;"])
    src = tmp_path / "k.sm_90a.ptx"
    src.write_text(text)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command")
    profile.add_instrument_parser(sub)
    out, mp = tmp_path / "o.ptx", tmp_path / "m" / "MAP.json"
    args = ap.parse_args(["instrument", str(src), "-o", str(out), "--map", str(mp)])
    assert args.run(args) == 0
    cmap = json.loads(mp.read_text())
    assert out.read_text() == profile.instrument(text, file=str(src))[0]
    assert CounterMap.load(mp).by_entry["k"]
    args = ap.parse_args(["instrument", str(src), "-o", str(out), "--map", str(mp), "--at-fences"])
    assert args.run(args) == 0 and json.loads(mp.read_text())["counters"] == []
    assert cmap["counters"]


# ---- (b) the laptop GPU

GPU_KERNEL = """\
.version 8.0
.target sm_89
.address_size 64

.visible .entry k(
	.param .u64 k_out,
	.param .u64 k_flags,
	.param .u32 k_n
)
.reqntid 128
{
	.reg .pred %p<16>;
	.reg .b32 %r<40>;
	.reg .b64 %rd<16>;
	.shared .align 8 .b8 buf[512];
	.shared .align 8 .b64 mbar;
	ld.param.u64 %rd1, [k_out];
	ld.param.u64 %rd2, [k_flags];
	ld.param.u32 %r1, [k_n];
	cvta.to.global.u64 %rd1, %rd1;
	cvta.to.global.u64 %rd2, %rd2;
	mov.u32 %r2, %tid.x;
	and.b32 %r3, %r2, 31;
	shr.u32 %r4, %r2, 5;
	mov.u32 %r5, buf;
	shl.b32 %r6, %r2, 2;
	add.u32 %r7, %r5, %r6;
	mov.u32 %r8, mbar;
	mov.u32 %r9, 0;
	mov.u32 %r10, 0;
	setp.eq.u32 %p1, %r2, 0;
	@!%p1 bra INIT_DONE;
INIT:
	mbarrier.init.shared.b64 [%r8], 1000000;
INIT_DONE:
	bar.sync 0;
	mbarrier.arrive.shared.b64 %rd5, [%r8];
LOOP:
	mul.wide.u32 %rd3, %r9, 4;
	add.u64 %rd4, %rd2, %rd3;
	ld.global.u32 %r11, [%rd4];
	st.shared.u32 [%r7], %r9;
	setp.ne.u32 %p2, %r11, 0;
	setp.ne.u32 %p3, %r3, 0;
	and.pred %p4, %p2, %p3;
	@!%p4 bra SKIP_RARE;
RARE:
	add.u32 %r10, %r10, %r9;
	st.shared.u32 [%r7], %r10;
SKIP_RARE:
	setp.eq.u32 %p6, %r4, 1;
	@%p6 bra SIDE;
MID:
	ld.shared.u32 %r12, [%r7];
	add.u32 %r10, %r10, %r12;
	bra.uni AFTER;
SIDE:
	add.u32 %r10, %r10, 3;
	bra.uni MID;
AFTER:
	shl.b32 %r13, %r4, 3;
	add.u32 %r13, %r13, %r3;
	setp.lt.u32 %p7, %r13, %r9;
	@%p7 st.shared.u32 [%r7], %r9;
	@%p7 st.shared.u32 [%r7], %r10;
	setp.gt.u32 %p5, %r3, 15;
	@%p5 st.shared.u32 [%r7], %r2;
	@%p5 mbarrier.test_wait.shared.b64 %p5, [%r8], %rd5;
	selp.u32 %r14, 7, 0, %p5;
	add.u32 %r10, %r10, %r14;
	bar.sync 0;
	add.u32 %r9, %r9, 1;
	setp.lt.u32 %p8, %r9, %r1;
	@%p8 bra LOOP;
END:
	ld.shared.u32 %r15, [%r7];
	add.u32 %r10, %r10, %r15;
	mov.u32 %r16, %ctaid.x;
	shl.b32 %r17, %r16, 7;
	add.u32 %r17, %r17, %r2;
	mul.wide.u32 %rd6, %r17, 4;
	add.u64 %rd7, %rd1, %rd6;
	st.global.u32 [%rd7], %r10;
	ret;
}
"""
CTAS, ITER, WARPS = 3, 40, 4
FLAGS = [1 if (it * 7) % 5 == 2 else 0 for it in range(ITER)]      # 8 flagged iterations


def closed_form() -> dict:
    """Warp-executions per named key over the whole launch (CTAS x 4 warps)."""
    C, N, K, W = CTAS, ITER, sum(FLAGS), WARPS
    # %p7 = 8*warp + lane < it: a warp votes if lane 0 does
    p7 = sum(1 for it in range(N) for w in range(W) if 8 * w < it)
    return {
        ("block", "ENTRY"): C * W,
        ("edge", "ENTRY", "INIT_DONE"): C * W,               # every warp has a lane other than tid 0
        ("block", "INIT"): C, ("block", "INIT_DONE"): C * W,
        ("block", "LOOP"): C * W * N,
        ("edge", "LOOP", "SKIP_RARE"): C * W * N,            # lane 0 always jumps
        ("block", "RARE"): C * W * K,                        # lanes 1..31 on flagged iterations only
        ("block", "SKIP_RARE"): C * W * N,
        ("edge", "SKIP_RARE", "MID"): C * (W - 1) * N,       # every warp but warp 1 falls through
        ("block", "MID"): C * W * N, ("block", "SIDE"): C * N,
        ("block", "AFTER"): C * W * N,
        ("run", "AFTER", "%p7"): C * p7,
        ("run", "AFTER", "%p5"): C * W * N,                  # lanes 16..31 of every warp
        ("edge", "AFTER", "LOOP"): C * W * (N - 1),
        ("block", "END"): C * W,
    }


def block_names(fg) -> dict[int, str]:
    """Block id -> the label just before its first instruction ('ENTRY' for block 0)."""
    stmts = fg.func.stmts
    out = {}
    for b in fg.cfg.blocks:
        i = fg.cfg.instrs[b.first].idx - 1
        while i >= 0 and stmts[i].kind not in ("label", "instr"):
            i -= 1
        out[b.id] = stmts[i].label if i >= 0 and stmts[i].kind == "label" else "ENTRY"
    return out


def named(fg, key) -> tuple:
    names = block_names(fg)
    if key[0] == "block":
        return ("block", names[key[1]])
    if key[0] == "run":
        return ("run", names[key[1]], fg.cfg.instrs[key[2]].pred)
    return ("edge", names[key[1]], names[fg.cfg.blocks[key[1]].succ[key[2]].dst])


needs_gpu = pytest.mark.skipif(not cuda.available() or shutil.which("ptxas") is None,
                               reason="needs a local CUDA GPU and ptxas")


def run_gpu(gpu, text, tmp, counters):
    """Assemble for sm_89 (capped), launch CTAS x 128 threads, return (output, counters)."""
    from fencecut.toolchain import assemble
    res = assemble(text, "sm_89", tmp, cap="1G")
    assert res.ok, res.stderr
    mod = gpu.load(res.cubin.read_bytes())
    try:
        out, flags = gpu.alloc(4 * 128 * CTAS), gpu.alloc(4 * ITER)
        gpu.to_device(flags, (c_int32 * ITER)(*FLAGS))
        if counters:
            ptr, size = c_uint64(), c_size_t()
            gpu.check(gpu.lib.cuModuleGetGlobal_v2(byref(ptr), byref(size), mod, profile.SYMBOL.encode()))
            gpu.check(gpu.lib.cuMemsetD8_v2(ptr, 0, size))
        gpu.launch(gpu.kernel(mod, "k"), CTAS, 128, [out, flags, c_uint(ITER)])
        host = (c_int32 * (128 * CTAS))()
        gpu.from_device(host, out)
        counts = None
        if counters:
            arr = (ctypes.c_uint64 * (size.value // 8))()
            gpu.from_device(arr, ptr)
            counts = list(arr)
        gpu.free(out)
        gpu.free(flags)
    finally:
        gpu.unload(mod)
    return list(host), counts


def all_site_points(mod):
    """Test-only per-site variant: one counter at every distinct site of the placer-cuttable edges."""
    out = []
    for func in mod.entries():
        fg = build_graph(mod, func)
        uncut, _, _ = unmarked_mma_spans(fg)
        sites = dict.fromkeys(site_of(fg, u, v) for u, v in cuttable(fg, uncuttable=uncut))
        out += [profile.Point(func, s, {"key": list(key_of_site(fg, s)), "repr": repr(s)}) for s in sites]
    return out


@needs_gpu
def test_counts_equal_closed_form_on_gpu(tmp_path):
    gpu = cuda.Cuda()
    fg = graph_of(GPU_KERNEL)
    new, cmap = profile.instrument(GPU_KERNEL)
    check_one_counter_per_key(GPU_KERNEL, new, cmap)
    plain, _ = run_gpu(gpu, GPU_KERNEL, tmp_path / "plain", False)
    out, counts = run_gpu(gpu, new, tmp_path / "keys", True)
    assert out == plain                                   # counters do not change the result
    assert len(set(plain)) > 3
    got = {named(fg, key_from_json(c["key"])): counts[c["i"]] for c in cmap["counters"]}
    assert got == closed_form()
    kinds = {(c["key"][0], c["site"], c["guarded"]) for c in cmap["counters"]}
    assert {("edge", "Split", False), ("edge", "FallInto", False), ("run", "Before", True)} <= kinds

    # the per-site variant: every site of a key counts what the key's counter counts
    site_text, rows = profile.instrument_points(GPU_KERNEL, all_site_points)
    assert len(rows) > len(cmap["counters"])
    out2, site_counts = run_gpu(gpu, site_text, tmp_path / "sites", True)
    assert out2 == plain
    by_key = {tuple(c["key"]): counts[c["i"]] for c in cmap["counters"]}
    for r in rows:
        assert site_counts[r["i"]] == by_key[tuple(r["key"])], r
    # the rewritten-predicate arm: an unguarded After right after the test_wait, keyed to AFTER
    k_tw = next(k for k, s in enumerate(fg.cfg.instrs) if s.op.startswith("mbarrier.test_wait"))
    after = [r for r in rows if r["repr"] == repr(After(fg.cfg.instrs[k_tw].idx))]
    assert len(after) == 1 and named(fg, tuple(after[0]["key"])) == ("block", "AFTER")
    assert site_counts[after[0]["i"]] == CTAS * WARPS * ITER


@needs_gpu
def test_at_fences_counts_on_gpu(tmp_path):
    """at_fences on the GPU kernel with a fence in the rare block and a predicated `@%p7` one:
    the counters right before them count the warp-executions that issue them. sm_89 has no
    fence.proxy.async, so the instrumented text runs with each fence spelled membar.cta."""
    p7 = "\t@%p7 st.shared.u32 [%r7], %r10;\n"
    fenced = GPU_KERNEL.replace("\nRARE:\n", f"\nRARE:\n\t{FENCE}\n").replace(p7, p7 + f"\t@%p7 {FENCE}\n")
    new, cmap = profile.instrument(fenced, at_fences=True)
    assert [c["predicated"] for c in cmap["counters"]] == [False, True]
    assert profile.gate(fenced, new, None, cmap=cmap, ptxas=False)["ok"]
    runnable = new.replace(FENCE, "membar.cta;")
    gpu = cuda.Cuda()
    out, counts = run_gpu(gpu, runnable, tmp_path / "f", True)
    plain, _ = run_gpu(gpu, fenced.replace(FENCE, "membar.cta;"), tmp_path / "p", False)
    assert out == plain
    p7_warps = sum(1 for it in range(ITER) for w in range(WARPS) if 8 * w < it)
    assert counts[:2] == [CTAS * WARPS * sum(FLAGS), CTAS * p7_warps]


# ---- (c) corpus files: every gate, with the producer's ptxas flags

def corpus(key):
    from fencecut.toolchain import corpus_files
    for cf in corpus_files():
        if cf.key == key:
            return cf
    pytest.skip(f"{key} not in the corpus")


CORPUS = ["synthetic/fig2_none.sm_90a", "synthetic/fig2_none.sm_100a",
          "cutlass/gemm_sm90_coop_c1.sm_90a", "triton/matmul_persistent_subtile.sm_90a"]


@pytest.mark.parametrize("key", CORPUS)
def test_corpus_gates(key, tmp_path):
    from fencecut.toolchain import ptxas_command
    cf = corpus(key)
    argv = ptxas_command(cf)
    if shutil.which(argv[0]) is None and not pathlib.Path(argv[0]).exists():
        pytest.skip(f"{argv[0]} not found")
    text = cf.path.read_text()
    new, cmap = profile.instrument(text, file=str(cf.path.relative_to(ROOT)))
    check_one_counter_per_key(text, new, cmap)
    g = profile.gate(text, new, cf.arch, argv, cmap=cmap, out_dir=tmp_path)
    assert g["ok"], {k: v for k, v in g.items() if k != "ptxas"} | {"stderr": g["ptxas"].get("stderr")}
    assert g["ptxas"]["registers"]
    for e, info in cmap["entries"].items():
        assert info["fences_without_slot"] == []
    if "subtile" in key:
        assert any(c["guarded"] for c in cmap["counters"])


def test_reuse_on_coop_c1(tmp_path):
    """The GEMM route: a copy of coop_c1 with the driver's #ifdef array line before the first
    function, instrumented with reuse (4096 slots), passes every gate."""
    from fencecut.toolchain import ptxas_command
    cf = corpus("cutlass/gemm_sm90_coop_c1.sm_90a")
    text = cf.path.read_text()
    m = re.search(r"^(?:\.(?:visible|extern|weak)\s+)*\.(?:entry|func)\b", text, re.M)
    text = text[:m.start()] + ".global .align 8 .b8 __fencecut_prof[32768];\n" + text[m.start():]
    new, cmap = profile.instrument(text, reuse=True)
    assert cmap["declared"] == "reused" and cmap["capacity"] == 4096
    assert new.count("__fencecut_prof[") == 1
    g = profile.gate(text, new, cf.arch, ptxas_command(cf), cmap=cmap, out_dir=tmp_path)
    assert g["ok"], g


@pytest.mark.parametrize("key", ["synthetic/fig2_mincut.sm_90a", "synthetic/fig2_mincut.sm_100a",
                                 "synthetic/fig2_guide.sm_100a"])
def test_at_fences_gates_on_fenced_corpus_files(key, tmp_path):
    """at_fences on hand-placed Figure 2 variants: one counter per proxy fence, every gate."""
    from fencecut.toolchain import ptxas_command
    cf = corpus(key)
    text = cf.path.read_text()
    new, cmap = profile.instrument(text, at_fences=True)
    fences = [s for f in parse(text).entries() for s in f.stmts
              if s.kind == "instr" and s.op.startswith("fence.proxy.async")]
    assert len(cmap["counters"]) == len(fences) > 0
    g = profile.gate(text, new, cf.arch, ptxas_command(cf), cmap=cmap, out_dir=tmp_path)
    assert g["ok"], g


def test_p7_instrument_script(tmp_path):
    """scripts/p7_instrument.py writes the PTX, the MAP and the summary row (no ptxas here)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("p7_instrument", ROOT / "scripts/p7_instrument.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    corpus("synthetic/fig2_none.sm_90a")
    summary = tmp_path / "sum.json"
    assert mod.main(["synthetic/fig2_none.sm_90a", "--no-ptxas", "--out-root", str(tmp_path),
                     "--summary", str(summary)]) == 0
    row = json.loads(summary.read_text())["synthetic/fig2_none.sm_90a"]
    ptx, mp = mod.paths("synthetic/fig2_none.sm_90a", tmp_path)
    assert row["ok"] and ptx.exists() and mp.exists()
    cm = CounterMap.load(mp)
    assert cm.sha256 == row["map_sha256"] and cm.raw["file"] == "corpus/out/synthetic/fig2_none.sm_90a.ptx"
    assert sum(row["keys"].values()) == row["counters"] == len(cm.raw["counters"])

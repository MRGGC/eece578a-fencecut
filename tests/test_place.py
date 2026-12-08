"""The placer (P4, `personal/p4-plan.md`), written tests-first against the frozen `place.py` API.

One snippet (or a few) per row of the plan's hand-derived table (Wave B): skew, weights, residue,
optimize, tie, read class, unmarked MMA, Figure 2; plus a clean kernel, a predicated sink
(`no_predicated`), and the legality check (PlaceError). Every snippet declares `.reqntid 128`, so
warps('all') = ceil(128/32) = 4, and assembles with ptxas before placement.

Static units (plan D3): an edge costs 10^depth x warps, warps = the attach_threads Guard's warps,
'all' -> 4 here. Every expected number below is derived by hand from the fence graph
(graph.build_graph + graph.attach_threads); the arithmetic is in a comment next to each assertion.
Placements are stated as facts about the output text ("the line right before X is the fence"),
not as edge ids.

Thread classes used below (guards.py), for HEAD's predicates:
    %p1 = (tid == 0)              one thread, warps 1
    a block behind `@%p1 bra L`   (fallthrough) tid != 0: threads 1..127, every warp -> 'all', 4
    a block at L                  one thread, 1

Snippet kernels in the style of tests/test_repair.py (the helpers are copied, not imported).
"""
import pathlib
import re
import shutil
import subprocess

import pytest

from fencecut import graph, place
from fencecut.check import check
from fencecut.classify import module_symbols
from fencecut.ptx import parse, parse_file
from fencecut.sites import Before

ROOT = pathlib.Path(__file__).resolve().parents[1]
NTID = 128          # every snippet: .reqntid 128 -> warps('all') = 4
ALL_WARPS = 4

HEAD = """\
\t.reg .pred %p<16>;
\t.reg .b32 %r<32>;
\t.reg .b64 %rd<8>;
\t.reg .f32 %f<9>;
\t.reg .b16 %rs<4>;
\t.shared .align 128 .b8 buf[256];
\t.shared .align 8 .b64 bar;
\tld.param.u64 %rd1, [k_in];
\tld.param.u64 %rd2, [k_out];
\tmov.u32 %r1, %tid.x;
\tmov.u32 %r2, buf;
\tmov.u32 %r3, bar;
\tmov.u32 %r4, 256;
\tmov.u32 %r5, 0;
\tmov.u32 %r9, 0;
\tsetp.eq.u32 %p1, %r1, 0;
\tsetp.ne.u32 %p2, %r1, 1;
"""


def kernel(lines, target="sm_90a", ntid=NTID, version="9.5"):
    body = "".join(l + "\n" if l.endswith(":") else "\t" + l + "\n" for l in lines if l)
    return (f".version {version}\n.target {target}\n.address_size 64\n\n"
            f".visible .entry k(\n\t.param .u64 k_in,\n\t.param .u64 k_out,\n\t.param .u32 k_n\n)\n"
            f".reqntid {ntid}\n"
            f"{{\n{HEAD}{body}}}\n")


ST = "st.shared.u32 [%r2], %r1;"
ST_INNER = "st.shared.u32 [%r2+4], %r1;"
LD = "ld.shared.u32 %r6, [%r2];"
LDMATRIX = "ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r7}, [%r2];"
TMA_STORE = "cp.async.bulk.global.shared::cta.bulk_group [%rd2], [%r2], %r4;"
TMA_LOAD = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%r2], [%rd1], %r4, [%r3];"
FENCE = "fence.proxy.async.shared::cta;"
ARRIVE = "mbarrier.arrive.shared::cta.b64 %rd5, [%r3];"
INIT = "mbarrier.init.shared::cta.b64 [%r3], 1;"
BAR = "bar.sync 0;"
WGMMA_FENCE = "wgmma.fence.sync.aligned;"
WGMMA = ("wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
         "{%f1, %f2, %f3, %f4, %f5, %f6, %f7, %f8}, %rd3, %rd4, %p2, 1, 1, 0, 0;")
DESCS = ["add.s32 %r8, %r2, 0;", "mov.b64 %rd3, {%r8, %r4};", "mov.b64 %rd4, {%r8, %r4};"]
PAD = ["add.u32 %r11, %r11, 1;", "add.u32 %r12, %r12, 1;", "add.u32 %r13, %r13, 1;"]
GROUP_END = ["wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 0;"]


def wait(label):
    return [f"{label}:", "mbarrier.try_wait.parity.shared::cta.b64 %p3, [%r3], 0;", f"@!%p3 bra {label};"]


def loop_back(label, counter="%r5"):
    return [f"add.u32 {counter}, {counter}, 1;", f"setp.lt.u32 %p4, {counter}, 4;", f"@%p4 bra {label};"]


SNIPPETS = {
    # skew: consumer loop (every warp but thread 0) reads buf, runs a wgmma group, arrives;
    # producer (thread 0) loop spins on the mbarrier, then reloads buf with a TMA load.
    "skew": kernel(["@%p1 bra PROD;",
                    "CONS:", LD, WGMMA_FENCE, *DESCS, WGMMA, *GROUP_END, ARRIVE, *loop_back("CONS"),
                    "ret;",
                    "PROD:", "add.u32 %r10, %r10, 1;", *wait("WAIT"), TMA_LOAD, *loop_back("PROD", "%r9"),
                    "ret;"]),
    # weights: 4-warp writers (st; arrive) at depth 0; thread 0 loops: try_wait, TMA store.
    "weights": kernel(["@%p1 bra ISSUE;", ST, ARRIVE, "ret;",
                       "ISSUE:", "add.u32 %r10, %r10, 1;", *wait("WAIT"), TMA_STORE,
                       *loop_back("ISSUE"), "ret;"]),
    # residue: an outer store before bar.sync, an inner store inside the wgmma group.
    "residue": kernel([ST, BAR, WGMMA_FENCE, ST_INNER, *DESCS, WGMMA, *GROUP_END, "ret;"]),
    # optimize: two shipped fences in series after the writers' store, a fence next to
    # mbarrier.init, a join barrier, then thread 0 issues the TMA store.
    # (three non-events keep the store's fences out of mbarrier.init's 3-instruction window)
    "optimize": kernel([INIT, FENCE, *PAD, ST, FENCE, FENCE, BAR, "@!%p1 bra END;", TMA_STORE,
                        "END:", "ret;"]),
    # tie: a straight line, every gap in the same block (equal weights).
    "tie": kernel([ST, BAR, BAR, TMA_STORE, "ret;"]),
    # read class: ldmatrix feeds a wgmma (reads buf) and is followed by thread 0's TMA reload.
    "read_class": kernel([LDMATRIX, BAR, WGMMA_FENCE, *DESCS, WGMMA, *GROUP_END, BAR,
                          "@!%p1 bra END;", TMA_LOAD, "END:", "ret;"]),
    # unmarked MMA: wgmma.fence in its own block, the MMA reachable around it (W1-unmarked).
    "unmarked": kernel([ST, BAR, "@%p1 bra SKIP;", WGMMA_FENCE, "SKIP:", *DESCS, WGMMA,
                        *GROUP_END, "ret;"]),
    # predicated: thread 0's TMA store is predicated (a guarded run), not branched around.
    "predicated": kernel([ST, BAR, "@%p1 " + TMA_STORE, "ret;"]),
    # hoist: thread 0 runs a TMA-store loop with no source and no acquire inside it.
    "hoist": kernel([ST, BAR, "@!%p1 bra END;", "LOOP:", TMA_STORE, *loop_back("LOOP"),
                     "END:", "ret;"]),
    # split: two writer branches of one thread each (tid 0, tid 1) join at bar.sync; thread 0
    # issues the TMA store (predicated). Strict cuts each writer (2 x 1) rather than the barrier
    # (4); strict-unweighted counts fences, so it takes the one fence before the barrier.
    "split": kernel(["@%p1 bra W0;", "@!%p2 bra W1;", "bra.uni JOIN;",
                     "W0:", ST, "bra.uni JOIN;", "W1:", ST, "JOIN:", BAR,
                     "@%p1 " + TMA_STORE, "ret;"]),
    # clean in every reading: accessor fence before the hand-off, issuer fence after it.
    "clean": kernel([ST, FENCE, BAR, FENCE, TMA_STORE, "ret;"]),
}
# sm_100a has no wgmma; every other snippet also assembles for sm_100a.
WGMMA_SNIPPETS = {"skew", "residue", "read_class", "unmarked"}
SM100 = {name: text.replace(".target sm_90a", ".target sm_100a")
         for name, text in SNIPPETS.items() if name not in WGMMA_SNIPPETS}

FIG2 = ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx"

CUT_MODES = ("relaxed", "strict", "defensive", "unweighted", "strict-unweighted")
AT_USE_MODES = ("at-use", "at-use+hoist")
READINGS_OF = {"relaxed": ("relaxed",), "unweighted": ("relaxed",), "at-use": ("relaxed",),
               "at-use+hoist": ("relaxed",), "strict": ("strict",), "defensive": ("strict", "issuer"),
               "strict-unweighted": ("strict",)}


# ---- helpers

def graphs_of(mod):
    sym = module_symbols(mod)
    return [graph.build_graph(mod, f, (set(sym[0]), set(sym[1]))) for f in mod.entries()]


def placed(text, mode="relaxed", operation="repair", **options):
    """(new text, the one EntryResult) of place_module on a one-entry module."""
    mod = parse(text)
    out, results = place.place_module(mod, graphs_of(mod), mode, operation, **options)
    (res,) = results
    assert res.mode == mode and res.operation == operation
    return out, res


FENCE_RE = re.compile(r"^(@!?%\w+\s+)?fence\.proxy\.async\.shared::cta;$")


def code_lines(text):
    """Stripped lines that hold a statement or label (no blank, `//` or `/* */` lines)."""
    out = []
    for l in text.splitlines():
        t = l.strip()
        if not t or t.startswith("//") or (t.startswith("/*") and t.endswith("*/")):
            continue
        out.append(t)
    return out


def fences(text):
    """Indices into code_lines(text) of the live (not commented out) fence lines."""
    return [i for i, t in enumerate(code_lines(text)) if FENCE_RE.match(t)]


def before(text, stmt, nth=0):
    """The code line right before the nth occurrence of `stmt`."""
    lines = code_lines(text)
    at = [i for i, t in enumerate(lines) if t == stmt][nth]
    return lines[at - 1]


def between(text, a, b):
    """Live fence lines strictly between the first `a` and the first `b` after it."""
    lines = code_lines(text)
    i = lines.index(a)
    j = lines.index(b, i + 1)
    return [t for t in lines[i + 1:j] if FENCE_RE.match(t)]


def ident(fg, k):
    """An instruction's identity that survives inserted fences, labels and bras: its text and
    how many identical instructions precede it."""
    instrs = fg.classified.instrs
    return instrs[k].text, sum(1 for j in range(k) if instrs[j].text == instrs[k].text)


def left(text, readings, excused=frozenset()):
    """CTA-scope findings of `readings` in every entry of `text`, as (reading, kind, {source
    ident}, target ident), minus the (source, target) idents in `excused`."""
    mod = parse(text)
    out = []
    for fg in graphs_of(mod):
        rep = check(fg, readings=tuple(r for r in readings if r != "relaxed") or ("relaxed",),
                    address=False, explain=False)
        for f in rep.findings:
            if f.reading not in readings or f.scope != "cta":
                continue
            t = ident(fg, f.target)
            srcs = {ident(fg, s) for s in f.sources if (ident(fg, s), t) not in excused
                    and (ident(fg, s), None) not in excused}
            if srcs:
                out.append((f.reading, f.kind, frozenset(srcs), t))
    return out


def excused_of(text, res):
    """The residue and unfixable of an EntryResult as idents of the input."""
    (fg,) = graphs_of(parse(text))
    return ({(ident(fg, s), ident(fg, t)) for s, t in res.residue}
            | {(ident(fg, s), None) for s in res.unfixable})


def ptxas(text, arch="sm_90a", tmp=None):
    if shutil.which("ptxas") is None:
        pytest.skip("ptxas not installed")
    path = tmp / "k.ptx"
    path.write_text(text)
    r = subprocess.run(["ptxas", f"-arch={arch}", str(path), "-o", str(tmp / "k.cubin")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def input_graph(text):
    (fg,) = graphs_of(parse(text))
    return fg


def at(fg, stmt, nth=0):
    """Instruction index (fg.classified.instrs) of the nth instruction whose text is `stmt`."""
    want = stmt.rstrip(";").strip()
    return [k for k, s in enumerate(fg.classified.instrs) if s.text.strip() == want][nth]


# ---- every snippet assembles (before placement)

ASSEMBLE = [(n, "sm_90a") for n in SNIPPETS] + [(n, "sm_100a") for n in SM100]


@pytest.mark.parametrize("name,arch", ASSEMBLE)
def test_snippet_assembles(name, arch, tmp_path):
    text = SNIPPETS[name] if arch == "sm_90a" else SM100[name]
    ptxas(text, arch=arch, tmp=tmp_path)


# ---- hand-derived cost of every snippet, repair, per mode: (static units, fences)
#
# Edge costs (from build_graph + attach_threads, ntid 128 -> 'all' = 4 warps):
#   skew      consumer gaps (tid != 0, loop): depth 1, all  -> 10^1 x 4 = 40
#             producer gap before the TMA load (thread 0, loop): 10^1 x 1 = 10
#   weights   writer gap st -> arrive (tid != 0, straight line): 10^0 x 4 = 4
#             issuer gap before the TMA store (thread 0, loop): 10^1 x 1 = 10
#   residue   st -> bar.sync and bar.sync -> wgmma.fence: 10^0 x 4 = 4 each; the inner store's
#             edges to the MMA are all in the mma group (uncuttable): residue
#   optimize  writer gaps 10^0 x 4 = 4; thread 0's gap before the TMA store 10^0 x 1 = 1
#   tie       three gaps of one block: 10^0 x 4 = 4 each
#   read_class  gaps of the straight line 4 each; thread 0's gap before the TMA load 1
#   unmarked  gaps of blocks 0 and 2 (tid != 0 for block 1 too): 4; the taken `@%p1 bra SKIP`
#             edge 10^0 x 1 = 1 but it alone does not cut the fallthrough route
#   predicated  gaps 4; the arm edge of `@%p1 cp.async...` (thread 0) 10^0 x 1 = 1, guarded
#   hoist     gaps 4; the fallthrough into LOOP (critical: `@!%p1 bra END` has 2 successors,
#             LOOP 2 predecessors) runs thread 0 at depth min(0, 1) = 0: 1;
#             the gap before the TMA store inside LOOP: 10^1 x 1 = 10
# Strict ends every route at in(r) of a qualifying release; issuer starts it at out(a).
# Unweighted counts fences, then the edit kind (a plain gap before a guarded or split one),
# then takes the sink-side cut; its cost is still reported in static units.
EXPECTED = {
    "skew": {
        "relaxed": (10, 1),       # ld.shared -> TMA load: before the TMA load, 10^1 x 1
        "unweighted": (10, 1),    # three 1-fence cuts tie; sink-side: before the TMA load (10)
        "strict": (40, 1),        # ld.shared -> in(arrive) in P: 10^1 x 4, sink-side before the arrive
        "strict-unweighted": (40, 1),  # one fence, as strict
        "defensive": (50, 2),     # strict 40 + issuer out(try_wait) -> TMA load 10
        "at-use": (10, 1),        # before the TMA load
        "at-use+hoist": (10, 1),  # refused: the producer loop holds the try_wait acquire
    },
    "weights": {
        "relaxed": (4, 1),        # before the arrive: 10^0 x 4 = 4 < 10^1 x 1 = 10
        "unweighted": (10, 1),    # 1 fence either way; sink-side: before the TMA store (10)
        "strict": (4, 1),         # st -> in(arrive): 4
        "strict-unweighted": (4, 1),  # one fence, as strict
        "defensive": (14, 2),     # strict 4 + issuer out(try_wait) -> TMA store 10
        "at-use": (10, 1),
        "at-use+hoist": (10, 1),  # refused: the loop holds the try_wait acquire
    },
    "residue": {
        "relaxed": (4, 1),        # outer store: before wgmma.fence (sink-side of two 4s)
        "unweighted": (4, 1),
        "strict": (4, 1),         # outer store -> in(bar.sync): 4
        "strict-unweighted": (4, 1),  # one fence, as strict
        "defensive": (8, 2),      # strict 4 + issuer out(bar.sync) -> wgmma.fence 4
        "at-use": (4, 1),         # before wgmma.fence (test_repair: never inside the group)
        "at-use+hoist": (4, 1),
    },
    "optimize": {                 # repair: the two shipped fences already close every route
        "relaxed": (0, 0), "unweighted": (0, 0), "strict": (0, 0), "strict-unweighted": (0, 0),
        "defensive": (1, 1),      # issuer leg out(bar.sync) -> TMA store: thread 0's gap, 1
        "at-use": (0, 0), "at-use+hoist": (0, 0),
    },
    "tie": {
        "relaxed": (4, 1),        # before bar #1 or before the TMA store (4 each); sink-side
        "unweighted": (4, 1),
        "strict": (4, 1),         # st -> in(bar #1)
        "strict-unweighted": (4, 1),  # one fence, as strict
        "defensive": (8, 2),      # strict before bar #1 + issuer before the TMA store
        "at-use": (4, 1), "at-use+hoist": (4, 1),
    },
    "read_class": {
        "relaxed": (1, 1),        # ldmatrix -> TMA load only (the wgmma reads): thread 0's gap, 1
        "unweighted": (1, 1),
        "strict": (4, 1),         # ldmatrix -> in(bar #1) (Q_r: both bars reach the TMA load)
        "strict-unweighted": (4, 1),  # one fence, as strict
        "defensive": (5, 2),      # strict 4 + issuer out(bar #2) -> TMA load 1
        "at-use": (1, 1), "at-use+hoist": (1, 1),
    },
    "unmarked": {
        "relaxed": (4, 1),        # see test_unmarked_mma: before `@%p1 bra SKIP`
        "unweighted": (4, 1),
        "strict": (4, 1),         # st -> in(bar.sync)
        "strict-unweighted": (4, 1),  # one fence, as strict
        "defensive": (8, 2),      # strict 4 + issuer out(bar.sync) -> before the bra 4
        # at-use: nearest cuttable edges once the marker->MMA span is forbidden (D6, cross-block):
        # the bra-taken Split (1) and the gap before wgmma.fence (4)
        "at-use": (5, 2), "at-use+hoist": (5, 2),
    },
    "predicated": {
        "relaxed": (1, 1),        # `@%p1 fence` on the arm: 10^0 x 1
        "unweighted": (4, 1),     # 1 fence either way; edit kind: a plain gap beats a guarded one
        "strict": (4, 1),         # st -> in(bar.sync)
        "strict-unweighted": (4, 1),  # one fence, as strict
        "defensive": (5, 2),      # strict 4 + issuer arm 1
        "at-use": (1, 1),         # at-use takes the sink's arm (test_repair predicated_sink)
        "at-use+hoist": (1, 1),
    },
    "hoist": {
        "relaxed": (1, 1),        # the fallthrough into LOOP: 1 < 4 (writer gaps) < 10 (in LOOP)
        "unweighted": (10, 1),    # 1 fence: plain gaps beat the FallInto; sink-side: in LOOP, 10
        "strict": (4, 1),         # st -> in(bar.sync)
        "strict-unweighted": (4, 1),  # one fence, as strict
        "defensive": (5, 2),      # strict 4 + issuer out(bar.sync) -> fallthrough 1
        "at-use": (10, 1),        # before the TMA store, inside LOOP: 10^1 x 1
        "at-use+hoist": (1, 1),   # LOOP has no source and no acquire: hoisted onto its entry, 1
    },
    "split": {
        "relaxed": (1, 1),        # `@%p1 fence` on thread 0's arm before the TMA store: 1
        "unweighted": (4, 1),     # 1 fence; a plain gap beats the guarded arm: before the store, 4
        "strict": (2, 2),         # each writer's own gap (thread 0, thread 1): 1 + 1 < 4
        "strict-unweighted": (4, 1),  # one fence before bar.sync: 4 warps, but 1 fence < 2
        "defensive": (3, 3),      # strict 2 + issuer arm 1
        "at-use": (1, 1), "at-use+hoist": (1, 1),
    },
    "clean": {mode: (0, 0) for mode in place.MODES},
}


@pytest.mark.parametrize("mode", place.MODES)
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_repair_cost(name, mode):
    text = SNIPPETS[name]
    out, res = placed(text, mode)
    cost, n = EXPECTED[name][mode]
    assert res.cost == cost
    assert res.fences == n and len(res.added) == n      # repair keeps nothing of its own: added only
    assert res.kept == [] and res.removed == []
    assert len(fences(out)) == len(fences(text)) + n
    assert res.ntid == NTID
    if mode in AT_USE_MODES:
        assert res.lower_bound is None and res.exact is None
    else:
        assert res.lower_bound is not None and res.lower_bound <= res.cost


# single-commodity problems: the min cut is exact and equals its own bound
SINGLE = [(name, mode) for name in ("skew", "weights", "residue", "tie", "read_class", "unmarked",
                                    "predicated", "hoist") for mode in ("relaxed", "strict")]


@pytest.mark.parametrize("name,mode", SINGLE)
def test_single_commodity_is_exact(name, mode):
    _, res = placed(SNIPPETS[name], mode)
    assert res.exact is True
    assert res.lower_bound == res.cost == EXPECTED[name][mode][0]


# ---- every output: the mode's reading and Relaxed are clean except the reported residue

ALL_INPUTS = sorted(SNIPPETS) + ["fig2"]


def source_text(name):
    if name == "fig2":
        if not FIG2.exists():
            pytest.skip(f"{FIG2.name} missing: run corpus/build.py synthetic")
        return FIG2.read_text()
    return SNIPPETS[name]


@pytest.mark.parametrize("operation", place.OPERATIONS)
@pytest.mark.parametrize("mode", place.MODES)
@pytest.mark.parametrize("name", ALL_INPUTS)
def test_output_is_clean_in_its_reading(name, mode, operation):
    text = source_text(name)
    out, res = placed(text, mode, operation)
    excused = excused_of(text, res)
    assert left(out, READINGS_OF[mode], excused) == []
    assert left(out, ("relaxed",), excused) == []          # every mode is M★-correct
    assert res.fences == len(res.added) + len(res.kept)
    assert res.guarded == sum(1 for s in res.added if s.guard is not None)
    assert len(fences(out)) == len(fences(text)) + len(res.added) - len(res.removed)
    assert res.fingerprint == graph.fingerprint(input_graph(text))
    if mode in AT_USE_MODES:
        assert res.lower_bound is None and res.exact is None
    else:
        assert res.lower_bound <= res.cost


@pytest.mark.parametrize("operation", place.OPERATIONS)
@pytest.mark.parametrize("mode", place.MODES)
@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_output_assembles(name, mode, operation, tmp_path):
    out, _ = placed(SNIPPETS[name], mode, operation)
    ptxas(out, tmp=tmp_path)


# ---- clean kernels come out byte-identical

@pytest.mark.parametrize("mode", place.MODES)
def test_clean_kernel_is_byte_identical(mode):
    out, res = placed(SNIPPETS["clean"], mode)
    assert out == SNIPPETS["clean"]
    assert res.added == [] and res.cost == 0 and res.fences == 0


@pytest.mark.parametrize("mode", ["relaxed", "strict", "unweighted", "at-use", "at-use+hoist"])
def test_repair_of_the_optimize_snippet_makes_no_edit(mode):
    """The plan's optimize row: `repair` on the same file makes no edit (its two fences close the
    Relaxed and Strict routes; defensive still adds the issuer fence, test_repair_cost)."""
    out, res = placed(SNIPPETS["optimize"], mode)
    assert out == SNIPPETS["optimize"]
    assert res.added == []


# ---- row: skew

def test_skew_relaxed_fences_the_producer_only():
    """ld.shared (read) conflicts only with the TMA load (writes), not with the wgmma (reads).
    Two-commodity relaxed: one fence before the TMA load, 10^1 x 1 = 10. The merged cut
    (W ∪ R -> T_all) would fence the consumer before wgmma.fence: 10^1 x 4 = 40 here
    (320 with the 32-warp fallback the plan quotes)."""
    text = SNIPPETS["skew"]
    out, res = placed(text, "relaxed")
    assert len(fences(out)) == 1
    assert FENCE_RE.match(before(out, TMA_LOAD))           # the line right before the TMA load
    assert between(out, LD, ARRIVE) == []                  # nothing in the consumer
    assert between(out, "CONS:", "ret;") == []
    assert res.cost == 10 and res.lower_bound == 10 and res.exact is True
    assert [s.guard for s in res.added] == [None]


def test_skew_strict_fences_between_the_load_and_the_arrive():
    """Strict: ld.shared -> in(mbarrier.arrive) in P (the arrive qualifies: its hub reaches the
    TMA load in G). Cuttable gaps: ld.shared -> wgmma.fence and wait_group -> arrive (the group
    wgmma.fence .. commit is uncuttable), both 10^1 x 4 = 40; sink-side: right before the arrive."""
    out, res = placed(SNIPPETS["skew"], "strict")
    assert len(fences(out)) == 1
    assert FENCE_RE.match(before(out, ARRIVE))
    assert between(out, WGMMA_FENCE, GROUP_END[0]) == []   # never inside the group
    assert between(out, "PROD:", "ret;") == []             # nothing in the producer
    assert res.cost == 40


def test_skew_defensive_fences_both_sides():
    out, res = placed(SNIPPETS["skew"], "defensive")
    assert len(fences(out)) == 2
    assert FENCE_RE.match(before(out, ARRIVE))             # strict leg: 40
    assert FENCE_RE.match(before(out, TMA_LOAD))           # issuer leg out(try_wait) -> load: 10
    assert res.cost == 40 + 10


def test_skew_unweighted_takes_the_sink_side_tie():
    out, res = placed(SNIPPETS["skew"], "unweighted")
    assert len(fences(out)) == 1 and FENCE_RE.match(before(out, TMA_LOAD))
    assert res.cost == 10                                  # reported in static units


# ---- row: weights

@pytest.mark.parametrize("mode", ["relaxed", "strict"])
def test_weights_fence_before_the_arrive(mode):
    """4 warps x 10^0 = 4 before the arrive beats 1 thread x 10^1 = 10 before the store."""
    out, res = placed(SNIPPETS["weights"], mode)
    assert len(fences(out)) == 1
    assert FENCE_RE.match(before(out, ARRIVE))
    assert before(out, TMA_STORE) == wait("WAIT")[-1]      # store unfenced: right after the spin
    assert res.cost == 4


@pytest.mark.parametrize("mode", ["unweighted", "at-use", "at-use+hoist"])
def test_weights_fence_before_the_store(mode):
    """Unweighted: both cuts are one fence; sink-side picks the store. At-use: at the sink. Hoist:
    refused, the loop around the store holds the try_wait acquire fed by the writers' hub."""
    out, res = placed(SNIPPETS["weights"], mode)
    assert len(fences(out)) == 1
    assert FENCE_RE.match(before(out, TMA_STORE))
    assert res.cost == 10                                  # 10^1 x 1


def test_weights_defensive_fences_both():
    out, res = placed(SNIPPETS["weights"], "defensive")
    assert len(fences(out)) == 2
    assert FENCE_RE.match(before(out, ARRIVE)) and FENCE_RE.match(before(out, TMA_STORE))
    assert res.cost == 4 + 10


def test_ntid_override_flips_the_weights_choice():
    """--ntid 1024: warps('all') = 32, so the writer gap costs 10^0 x 32 = 32 > 10: the fence
    moves to the issuer, before the TMA store."""
    out, res = placed(SNIPPETS["weights"], "relaxed", ntid=1024)
    assert res.ntid == 1024
    assert len(fences(out)) == 1 and FENCE_RE.match(before(out, TMA_STORE))
    assert res.cost == 10


# ---- row: residue

@pytest.mark.parametrize("mode", place.MODES)
def test_residue_is_reported_not_raised(mode):
    """The inner store sits between wgmma.fence and the MMA: every edge from it to the MMA is in
    the mma group, so (inner store, wgmma) is residue (no-site) in every mode."""
    text = SNIPPETS["residue"]
    fg = input_graph(text)
    out, res = placed(text, mode)
    assert (at(fg, ST_INNER), at(fg, WGMMA)) in res.residue
    assert (at(fg, ST), at(fg, WGMMA)) not in res.residue
    assert between(out, WGMMA_FENCE, WGMMA) == []          # never inside the group
    assert left(out, ("relaxed",)) == [("relaxed", "pair", frozenset({ident(fg, at(fg, ST_INNER))}),
                                        ident(fg, at(fg, WGMMA)))]


def test_residue_relaxed_fences_the_outer_store_before_wgmma_fence():
    out, res = placed(SNIPPETS["residue"], "relaxed")
    assert len(fences(out)) == 1
    assert FENCE_RE.match(before(out, WGMMA_FENCE))        # sink-side of two 4-unit gaps
    assert res.cost == 4


def test_residue_strict_fences_before_the_barrier():
    out, res = placed(SNIPPETS["residue"], "strict")
    assert len(fences(out)) == 1 and FENCE_RE.match(before(out, BAR))
    assert res.cost == 4


# ---- row: optimize

def optimize_fences(fg):
    """(init fence, store fence 1, store fence 2) instruction indices of the optimize snippet."""
    return at(fg, FENCE, 0), at(fg, FENCE, 1), at(fg, FENCE, 2)


def test_optimize_relaxed_moves_the_fences_to_the_issuer():
    """Owned: the two fences after the store (in series, both on the store -> TMA store route,
    each 10^0 x 4 = 4: shipped 8). Pinned: the fence next to mbarrier.init. Re-placed: one fence
    in thread 0's block before the TMA store, 10^0 x 1 = 1."""
    text = SNIPPETS["optimize"]
    fg = input_graph(text)
    init_f, f1, f2 = optimize_fences(fg)
    out, res = placed(text, "relaxed", "optimize")
    assert sorted(res.removed) == [f1, f2] and res.kept == []
    assert "mbarrier.init" in res.pinned[init_f]
    assert f1 not in res.pinned and f2 not in res.pinned
    assert res.shipped == 4 + 4
    assert res.cost == 1 and res.fences == 1 and len(res.added) == 1
    assert res.added[0].guard is None
    assert FENCE_RE.match(before(out, TMA_STORE))
    assert before(out, ST) == PAD[-1]
    assert FENCE_RE.match(code_lines(out)[code_lines(out).index(INIT) + 1])   # init fence untouched
    assert between(out, ST, BAR) == []                     # both store fences commented out
    assert out.count("/*") == 2 and len(out.splitlines()) == len(text.splitlines()) + 1


def test_optimize_strict_keeps_one_store_fence():
    """Strict needs the accessor's fence before bar.sync: 10^0 x 4 = 4. The three gaps around the
    owned fences have edit kind 0 (re-choosing them is "kept"); sink-side: the gap after the second
    fence, so that one is kept and the first is removed."""
    text = SNIPPETS["optimize"]
    fg = input_graph(text)
    init_f, f1, f2 = optimize_fences(fg)
    out, res = placed(text, "strict", "optimize")
    assert res.kept == [f2] and res.removed == [f1] and res.added == []
    assert res.cost == 4 and res.fences == 1 and res.shipped == 8
    assert len(between(out, ST, BAR)) == 1


def test_optimize_defensive():
    text = SNIPPETS["optimize"]
    fg = input_graph(text)
    init_f, f1, f2 = optimize_fences(fg)
    out, res = placed(text, "defensive", "optimize")
    assert res.kept == [f2] and res.removed == [f1] and len(res.added) == 1
    assert FENCE_RE.match(before(out, TMA_STORE))
    assert res.cost == 4 + 1 and res.fences == 2


# ---- row: tie

@pytest.mark.parametrize("mode", ["relaxed", "unweighted"])
def test_tie_lands_on_the_last_edge_before_the_sink(mode):
    """st -> bar.sync #1 and bar.sync #2 -> TMA store both cut (4 each; the gap between the two
    bars is bypassed by the hub). Sink-side: right before the TMA store."""
    out, res = placed(SNIPPETS["tie"], mode)
    lines = code_lines(out)
    i = lines.index(TMA_STORE)
    assert FENCE_RE.match(lines[i - 1]) and lines[i - 2] == BAR
    assert len(fences(out)) == 1 and res.cost == 4


# ---- row: read class

def test_read_class_fences_only_the_reload():
    """ldmatrix is a read: the wgmma (a read) does not conflict with it, the TMA load does.
    One fence on the route to the TMA load: thread 0's gap, 10^0 x 1 = 1."""
    out, res = placed(SNIPPETS["read_class"], "relaxed")
    assert between(out, LDMATRIX, WGMMA) == []
    assert len(fences(out)) == 1 and FENCE_RE.match(before(out, TMA_LOAD))
    assert res.cost == 1 and res.exact is True


# ---- row: unmarked MMA

@pytest.mark.parametrize("mode", ["relaxed", "unweighted", "defensive"])
def test_unmarked_mma_no_fence_between_marker_and_mma(mode):
    """W1-unmarked: `@%p1 bra SKIP` jumps around wgmma.fence. The gap right before the MMA (block
    SKIP) is cuttable in the P2 graph (no mma_group span for an unmarked sink) and would tie at 4
    and win the sink-side choice; the plan's row forbids a fence between wgmma.fence and the MMA.
    Left: before bar.sync or before `@%p1 bra SKIP` (4 each); sink-side: before the bra."""
    out, res = placed(SNIPPETS["unmarked"], mode)
    assert between(out, WGMMA_FENCE, WGMMA) == []
    assert not FENCE_RE.match(before(out, WGMMA))
    assert FENCE_RE.match(before(out, "@%p1 bra SKIP;"))
    assert res.cost == EXPECTED["unmarked"][mode][0]


# ---- row: Figure 2

def test_fig2_relaxed_cost_20():
    """fig2_none.sm_90a: thread 0's gap before the TMA load (line 212) and before store Q (line
    305), both in the main loop: 10^1 x 1 + 10^1 x 1 = 20. Cheaper edges are in the prologue
    (depth 0) and cannot cut the K stores' routes; every depth-1 edge of the 4-warp code is 40."""
    text = source_text("fig2")
    orig = text.splitlines()
    assert orig[211].strip().startswith("cp.async.bulk.shared::cluster.global")
    assert orig[304].strip().startswith("cp.async.bulk.global.shared::cta")
    out, res = placed(text, "relaxed")
    lines = out.splitlines()
    got = [lines[i + 1] for i, l in enumerate(lines) if FENCE_RE.match(l.strip())]
    assert got == [orig[211], orig[304]]
    assert res.cost == 20 and res.fences == 2
    assert res.lower_bound == 20 and res.exact is True    # bound: W -> T_all alone needs 20
    assert left(out, ("relaxed",)) == []


# ---- predicated fences

def test_predicated_sink_gets_a_guarded_fence():
    out, res = placed(SNIPPETS["predicated"], "relaxed")
    assert before(out, "@%p1 " + TMA_STORE) == "@%p1 " + FENCE
    assert [s.guard for s in res.added] == [("%p1", False)]
    assert res.guarded == 1 and res.cost == 1              # arm edge: 10^0 x 1


def test_no_predicated_fences_the_whole_run():
    """Arm edges uncuttable: before bar.sync or before the guarded run (4 each); sink-side: the
    unguarded fence right before `@%p1 cp.async...`."""
    out, res = placed(SNIPPETS["predicated"], "relaxed", no_predicated=True)
    assert before(out, "@%p1 " + TMA_STORE) == FENCE
    assert res.guarded == 0 and res.cost == 4


@pytest.mark.parametrize("mode", CUT_MODES)
@pytest.mark.parametrize("name", ALL_INPUTS)
def test_no_predicated_yields_no_guarded_site(name, mode):
    out, res = placed(source_text(name), mode, no_predicated=True)
    assert all(s.guard is None for s in res.added)
    assert res.guarded == 0
    assert not any(FENCE_RE.match(t) and t.startswith("@") for t in code_lines(out))


# ---- hoist

def test_hoist_moves_the_fence_out_of_the_loop():
    """at-use: before the TMA store inside LOOP (10^1 x 1 = 10). LOOP has no source and no
    acquire, so at-use+hoist puts it on LOOP's entry edge, the fallthrough after `@!%p1 bra END`
    (critical, thread 0, depth 0): 1. Relaxed finds the same edge."""
    text = SNIPPETS["hoist"]
    out, res = placed(text, "at-use")
    assert FENCE_RE.match(before(out, TMA_STORE)) and res.cost == 10
    for mode in ("at-use+hoist", "relaxed"):
        out, res = placed(text, mode)
        lines = code_lines(out)
        i = lines.index("@!%p1 bra END;")
        assert FENCE_RE.match(lines[i + 1]) and lines[i + 2] == "LOOP:"
        assert len(fences(out)) == 1 and res.cost == 1


# ---- legality

@pytest.mark.parametrize("text", [
    kernel([ST, FENCE, TMA_STORE, "ret;"], version="7.8"),
    kernel([ST, BAR, LD, "ret;"], target="sm_80"),
], ids=["ptx7.8", "sm_80"])
def test_old_modules_are_refused(text):
    mod = parse(text)
    with pytest.raises(place.PlaceError):
        place.place_module(mod, graphs_of(mod), "relaxed", "repair")


def test_unknown_mode_is_refused():
    mod = parse(SNIPPETS["weights"])
    with pytest.raises(place.PlaceError):
        place.place_module(mod, graphs_of(mod), "mincut", "repair")


# ---- strict-unweighted (P6: the proposal's 75 % goal, an unweighted Strict-mode minimum cut)

def test_strict_unweighted_counts_fences():
    """On `split` the two objectives disagree: weighted strict fences each one-thread writer
    (2 fences, 2 units); strict-unweighted takes the single fence before the join barrier
    (1 fence, 4 units). Its lower bound is in fence-count units, and both are exact."""
    _, s = placed(SNIPPETS["split"], "strict")
    _, u = placed(SNIPPETS["split"], "strict-unweighted")
    assert (s.fences, s.cost, s.lower_bound, s.exact) == (2, 2, 2, True)
    assert (u.fences, u.cost, u.lower_bound, u.exact) == (1, 4, 1, True)
    assert u.fences < s.fences and u.cost > s.cost


@pytest.mark.parametrize("name", [n for n in sorted(EXPECTED) if n != "clean"])
def test_strict_unweighted_is_strict_with_unit_costs(name):
    """Same commodities as strict (base_mode), unit capacities: never more fences than strict."""
    assert place.base_mode("strict-unweighted") == "strict"
    _, s = placed(SNIPPETS[name], "strict")
    _, u = placed(SNIPPETS[name], "strict-unweighted")
    assert u.fences <= s.fences
    assert u.lower_bound == u.fences if u.exact else u.lower_bound <= u.fences

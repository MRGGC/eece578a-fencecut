"""The DOT view, the CLI and the helpers of scripts/check_graph.py.

The DOT tests use a hand-built FenceGraph that follows graph.py's documented node and edge
formats, so they do not depend on build_graph. The `fencecut graph` tests skip while
build_graph is still a stub."""
import importlib.util
import json
import pathlib
import shutil
import subprocess

import networkx as nx
import pytest

from fencecut import cli
from fencecut.cfg import CFG, EXIT, Block, Succ
from fencecut.classify import classify_function, module_symbols
from fencecut.dot import short_op, to_dot
from fencecut.graph import Fence, FenceGraph, Sink, Source
from fencecut.ptx import parse, parse_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG2 = ROOT / "corpus/out/synthetic/fig2_none.sm_90a.ptx"

SNIPPET = """\
.version 8.0
.target sm_90a
.address_size 64
.shared .align 8 .b8 smem[1024];

.visible .entry tiny(.param .u64 p)
{
	.reg .b32 %r<9>;
	.reg .b64 %rd<9>;
	.reg .pred %p<3>;
	mov.u32 %r1, smem;
	st.shared.u32 [%r1], %r2;
	bar.sync 0;
	@%p1 bra L2;
	add.s32 %r3, %r3, 1;
L2:
	fence.proxy.async.shared::cta;
	cp.async.bulk.global.shared::cta.bulk_group [%rd1], [%r1], 16;
	ret;
}
"""


def tiny_graph() -> FenceGraph:
    """Instructions: 0 mov, 1 st.shared (source), 2 bar.sync, 3 @p bra, 4 add, 5 fence, 6 TMA store
    (sink), 7 ret. Blocks: B0 = 0..3, B1 = 4 (no events), B2 = 5..7. B0 -> B2 is critical."""
    mod = parse(SNIPPET)
    func = mod.entries()[0]
    c = classify_function(mod, func, module_symbols(mod))
    blocks = [Block(0, 0, 3, [Succ(2, "bra", 3, "L2"), Succ(1, "fall", None, None)], []),
              Block(1, 4, 4, [Succ(2, "fall", None, None)], [0]),
              Block(2, 5, 7, [Succ(EXIT, "ret", 7, None)], [0, 1])]
    cfg = CFG(func, c.instrs, blocks, [0, 0, 0, 0, 1, 2, 2, 2])
    g = nx.DiGraph()
    po = dict(cuttable=True, forbidden=None, guard=None, depth=0)
    g.add_edge("ENTRY", ("bin", 0), kind="cfg", via="entry", **{**po, "cuttable": False})
    g.add_edge(("bin", 0), ("in", 1), kind="gap", block=0, **po)
    g.add_edge(("in", 1), ("out", 1), kind="instr", cuttable=False)
    g.add_edge(("out", 1), ("in", 2), kind="gap", block=0, **po)
    g.add_edge(("in", 2), ("out", 2), kind="instr", cuttable=False)
    g.add_edge(("out", 2), ("hub", "bar", 0), kind="sync_rel", cuttable=False, cluster=False, relaxed=False)
    g.add_edge(("hub", "bar", 0), ("out", 2), kind="sync_acq", cuttable=False, cluster=False, relaxed=False)
    g.add_edge(("out", 2), ("bout", 0), kind="gap", block=0, **po)
    g.add_edge(("bout", 0), ("edge", 0, 0), kind="cfg", via="bra", **po)
    g.add_edge(("edge", 0, 0), ("bin", 2), kind="cfg", via="bra", **po)
    g.add_edge(("bout", 0), ("bin", 1), kind="cfg", via="fall", **{**po, "cuttable": False})
    g.add_edge(("bin", 1), ("bout", 1), kind="gap", block=1, **po)
    g.add_edge(("bout", 1), ("bin", 2), kind="cfg", via="fall", **{**po, "cuttable": False})
    g.add_edge(("bin", 2), ("in", 5), kind="gap", block=2, **po)
    g.add_edge(("in", 5), ("out", 5), kind="instr", cuttable=False, fence=frozenset({"cta"}))
    g.add_edge(("out", 5), ("in", 6), kind="gap", block=2, **{**po, "depth": 1})
    g.add_edge(("in", 6), ("out", 6), kind="instr", cuttable=False)
    g.add_edge(("out", 6), ("bout", 2), kind="gap", block=2, **po)
    g.add_edge(("bout", 2), "EXIT", kind="cfg", via="ret", **{**po, "cuttable": False})
    return FenceGraph(mod, func, c, cfg, g,
                      sources=[Source(("out", 1), 1, "w", "plain")],
                      sinks=[Sink(("in", 6), 6, "r", "tma_store")],
                      fences=[Fence(5, frozenset({"cta"}))],
                      releases=[2], acquires=[2])


def node_line(dot: str, node_id: str) -> str:
    return next(l for l in dot.splitlines() if l.strip().startswith(f'"{node_id}" ['))


def edge_line(dot: str, u: str, v: str) -> str:
    return next(l for l in dot.splitlines() if l.strip().startswith(f'"{u}" -> "{v}"'))


# ---- to_dot

def test_short_op():
    assert short_op("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes") == "cp.async.bulk"
    assert short_op("st.shared.u32") == "st.shared"
    assert short_op("mbarrier.try_wait.parity.shared::cta.b64") == "mbarrier.try_wait.parity"


def test_contracted_view():
    fg = tiny_graph()
    dot = to_dot(fg)
    assert dot.startswith('digraph "tiny" {') and dot.rstrip().endswith("}")
    # one cluster per block with events; the empty block is a point outside every cluster
    assert "subgraph cluster_b0" in dot and "subgraph cluster_b2" in dot
    assert "cluster_b1" not in dot
    assert "shape=point" in node_line(dot, "b1")
    assert '"bin' not in dot and '"bout' not in dot and '"e0_0"' not in dot
    # events: one node each, labelled with the PTX line
    lines = {k: fg.classified.instrs[k].line for k in range(8)}
    assert f'label="{lines[1]}: st.shared"' in node_line(dot, "i1")
    assert "#8b0000" in node_line(dot, "i1")                            # source write: dark red
    assert "#3d6fc6" in node_line(dot, "i6")                            # sink: blue
    assert "#4f9a3a" in node_line(dot, "i5") and "\\ncta" in node_line(dot, "i5")   # fence + coverage
    assert "shape=diamond" in node_line(dot, "hub:bar:0")
    # edges
    assert "style=dashed" in edge_line(dot, "i2", "hub:bar:0")
    assert "style=dashed" in edge_line(dot, "hub:bar:0", "i2")
    assert "penwidth=0.8" in edge_line(dot, "i1", "i2")                 # cuttable gap: thin
    assert 'label="d1"' in edge_line(dot, "i5", "i6")                   # depth label
    assert "penwidth=0.8" in edge_line(dot, "i2", "i5")                 # critical edge, contracted
    assert edge_line(dot, "i2", "b1") and edge_line(dot, "b1", "i5")
    assert '"i1" -> "i1"' not in dot                                    # absorbed bin/bout gaps vanish


def test_full_view_keeps_every_node():
    dot = to_dot(tiny_graph(), contract=False)
    for nid in ("bin0", "bout0", "bin1", "bout1", "bin2", "bout2", "e0_0"):
        assert "shape=point" in node_line(dot, nid)
    assert "subgraph cluster_b1" in dot
    assert edge_line(dot, "bout0", "e0_0") and edge_line(dot, "e0_0", "bin2")


def test_forbidden_edges_are_dotted():
    fg = tiny_graph()
    fg.g.edges[("out", 1), ("in", 2)]["forbidden"] = "mma_group"
    assert "style=dotted" in edge_line(to_dot(fg), "i1", "i2")


def test_highlight_witness_path():
    fg = tiny_graph()
    path = [("out", 1), ("in", 2), ("out", 2), ("bout", 0), ("bin", 1), ("bout", 1), ("bin", 2), ("in", 5)]
    dot = to_dot(fg, highlight=[path])
    for u, v in (("i1", "i2"), ("i2", "b1"), ("b1", "i5")):
        assert "#e00000" in edge_line(dot, u, v)
    assert "#e00000" not in edge_line(dot, "i5", "i6")
    assert "#e00000" in node_line(dot, "i1") and "#e00000" not in node_line(dot, "i6")
    # through a critical-edge node
    dot = to_dot(fg, highlight=[[("out", 2), ("bout", 0), ("edge", 0, 0), ("bin", 2), ("in", 5)]])
    assert "#e00000" in edge_line(dot, "i2", "i5")


@pytest.mark.skipif(shutil.which("dot") is None, reason="graphviz dot not installed")
@pytest.mark.parametrize("contract", [True, False])
def test_graphviz_accepts_the_dot(contract):
    fg = tiny_graph()
    dot = to_dot(fg, contract=contract, highlight=[[("out", 1), ("in", 2)]])
    res = subprocess.run(["dot", "-Tsvg"], input=dot, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "<svg" in res.stdout


# ---- fencecut classify

def test_cli_classify_snippet(tmp_path, capsys):
    ptx = tmp_path / "tiny.ptx"
    ptx.write_text(SNIPPET)
    assert cli.main(["classify", str(ptx), "--json"]) == 0
    row = json.loads(capsys.readouterr().out)["tiny"]
    assert row["instructions"] == 8
    assert row["sources"]["w"] == 1
    assert row["sinks"] == {"tma_store": 1}
    assert row["fences"] == {"cta": 1}
    assert row["syncs"]["bar"] == 1
    assert cli.main(["classify", str(ptx)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("tiny: 8 instructions") and "tma_store 1" in text


def test_cli_entry_substring(tmp_path, capsys):
    two = SNIPPET + SNIPPET.split(".shared .align 8 .b8 smem[1024];\n", 1)[1].replace("tiny", "tiny_b")
    ptx = tmp_path / "two.ptx"
    ptx.write_text(two)
    assert cli.main(["classify", str(ptx), "--entry", "ny_", "--json"]) == 0
    assert list(json.loads(capsys.readouterr().out)) == ["tiny_b"]
    assert cli.main(["classify", str(ptx), "--entry", "tiny", "--json"]) == 0     # exact match wins
    assert list(json.loads(capsys.readouterr().out)) == ["tiny"]
    assert cli.main(["classify", str(ptx), "--entry", "ny", "--json"]) != 0
    err = capsys.readouterr().err
    assert "tiny_b" in err and "  tiny\n" in err
    assert cli.main(["classify", str(ptx), "--entry", "nothing"]) != 0


@pytest.mark.skipif(not FIG2.exists(), reason="run corpus/build.py synthetic first")
def test_cli_classify_fig2(capsys):
    assert cli.main(["classify", str(FIG2), "--json"]) == 0
    row = json.loads(capsys.readouterr().out)["fig2"]
    assert row["sinks"] == {"tma_load": 1, "tma_store": 2}
    assert row["cp_async"]["issue"] == 5 and row["cp_async"]["wait"] == 1
    assert row["sources"]["w"] == 7 and "fences" in row and not row["fences"]


# ---- fencecut graph (skips while build_graph is a stub)

def built_fig2():
    if not FIG2.exists():
        pytest.skip("run corpus/build.py synthetic first")
    from fencecut.graph import build_graph
    mod = parse_file(FIG2)
    try:
        return build_graph(mod, mod.entries()[0], module_symbols(mod))
    except NotImplementedError:
        pytest.skip("build_graph is not implemented yet")


def test_cli_graph_stats_fig2(capsys):
    built_fig2()
    assert cli.main(["graph", str(FIG2), "--entry", "fig2", "--stats"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("fig2\n") and "sinks     3" in out and "hubs" in out
    assert "unfenced" in out


def test_cli_graph_dot_fig2(tmp_path, capsys):
    fg = built_fig2()
    out = tmp_path / "fig2.dot"
    png = tmp_path / "fig2.png"
    args = ["graph", str(FIG2), "--entry", "fig2", "--dot", str(out)]
    if shutil.which("dot"):
        args += ["--png", str(png)]
    assert cli.main(args) == 0
    dot = out.read_text()
    assert dot.startswith('digraph "fig2"') and "subgraph cluster_b" in dot
    for s in fg.sinks:                                       # every sink is drawn, labelled by its line
        assert f'"{fg.classified.instrs[s.instr].line}: ' in dot
    if shutil.which("dot"):
        assert png.stat().st_size > 1000


# ---- scripts/check_graph.py helpers

def load_check_graph():
    spec = importlib.util.spec_from_file_location("check_graph", ROOT / "scripts/check_graph.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_check_graph_partition():
    cg = load_check_graph()
    cfg = tiny_graph().cfg
    assert cg.partition_problems(cfg) == []
    cfg.blocks[1].last = 5                                   # overlap with block 2
    assert any("in 2 blocks" in p for p in cg.partition_problems(cfg))
    cfg.blocks[1].last = 4
    cfg.blocks[2].first = 6                                  # instruction 5 in no block
    assert any("instr 5" in p and "in 0 blocks" in p for p in cg.partition_problems(cfg))


def test_check_graph_counts_and_waits():
    cg = load_check_graph()
    fg = tiny_graph()
    inventory = cg.inventory_counts(fg.func)
    ours = cg.graph_counts(fg)
    assert inventory["tma_st"] == ours["tma_st"] == 1
    assert inventory["smem_st"] == ours["smem_st"] == 1
    assert inventory["fence"] == ours["fence"] == 1
    assert cg.count_mismatches(inventory, ours) == {}
    fg.sinks.clear()
    assert cg.count_mismatches(inventory, cg.graph_counts(fg)) == {"tma_st": [1, 0]}
    assert cg.waits_outside_spin(fg.cfg, fg.classified.instrs) == []
    assert cg.cpasync_issues_missing(fg) == []


def test_check_graph_waits_outside_spin():
    cg = load_check_graph()
    mod = parse(SNIPPET.replace("\tbar.sync 0;\n", "WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 %p2, [%r1], 0;\n"
                                                    "\t@!%p2 bra WAIT;\n"))
    func = mod.entries()[0]
    instrs = func.instrs()
    wait = next(i for i, s in enumerate(instrs) if s.op.startswith("mbarrier.try_wait"))
    blocks = [Block(0, 0, len(instrs) - 1)]
    cfg = CFG(func, instrs, blocks, [0] * len(instrs))
    assert cg.waits_outside_spin(cfg, instrs) == [[instrs[wait].line, instrs[wait].op]]
    blocks[0].spin = True
    assert cg.waits_outside_spin(cfg, instrs) == []


def test_short_op_keeps_qualified_second_part():
    assert short_op("tcgen05.fence::after_thread_sync") == "tcgen05.fence::after_thread_sync"
    assert short_op("ret") == "ret"

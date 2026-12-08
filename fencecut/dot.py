"""Graphviz DOT view of a FenceGraph (plain text, no graphviz Python package).

    to_dot(fg)                      contracted view: events, hubs, and one point per empty block
    to_dot(fg, contract=False)      every node of the graph (bin/bout/edge nodes as points)
    to_dot(fg, highlight=paths)     witness paths (node lists from graph.unfenced_pairs) in bold red

Drawing rules:
  - one `cluster_bN` per basic block, labelled with its PTX line range, loop depth and `spin`;
  - an event instruction is one box (its in/out pair collapsed), labelled "<line>: <short opcode>":
    sources red (dark red for writes), sinks blue, two-way proxy fences green (with what they
    cover), unmodelled instructions orange, other events grey;
  - hubs are diamonds outside the clusters;
  - sync edges dashed; cuttable program-order edges solid and thin, labelled with the loop depth
    when > 0; forbidden edges ('spin', 'mma_group') dotted; other program-order edges solid grey.
Contraction merges a block's `bin` into its first event and its `bout` into its last one (when
that gap edge is the node's only edge on that side), merges `bin`/`bout` of an empty block into
one point, and replaces each critical-edge node by a direct edge.
"""
from __future__ import annotations

import re

TYPE_PART = re.compile(r"^([usbf]\d+|pred|[eu][0-9]m[0-9]|tf32|bf16|bf16x2|f16x2|e2m1|ue8m0|x\d+)$")
COLOURS = {
    "src_w": ("#8b0000", "white"),     # dark red: generic write
    "src_r": ("#e06666", "black"),     # red: generic read
    "sink": ("#3d6fc6", "white"),      # blue
    "fence": ("#4f9a3a", "white"),     # green: two-way proxy fence
    "unmodelled": ("#f6b26b", "black"),
    "other": ("#d9d9d9", "black"),     # syncs, markers, waits, one-way fences
}
HIGHLIGHT = 'color="#e00000", penwidth=2.8'


def to_dot(fg, contract: bool = True, highlight=None) -> str:
    """The DOT text of `fg`. `highlight` is a list of witness paths (node lists)."""
    g = fg.g
    sets = _NodeSets(g, fg.cfg, contract)
    roles = _roles(fg)
    ids = {n: sets.dot_id(n) for n in g}

    lines = [f'digraph {_q(fg.func.name)} {{',
             '  graph [rankdir=TB, fontname="Helvetica", fontsize=11, '
             f'label={_q(fg.func.name)}, labelloc=t, newrank=true];',
             '  node [fontname="Helvetica", fontsize=10];',
             '  edge [fontname="Helvetica", fontsize=8, arrowsize=0.6];']

    hot_nodes, hot_edges = _highlighted(highlight or [], ids)
    by_block: dict[int, list[str]] = {}
    top: list[str] = []
    seen = set()
    for n in sorted(g, key=lambda n: _order(n, fg.cfg)):
        nid = ids[n]
        if nid is None or nid in seen:
            continue
        seen.add(nid)
        text = f"{_q(nid)} [{_node_attrs(fg, n, sets, roles)}"
        text += f", {HIGHLIGHT}]" if nid in hot_nodes else "]"
        block = sets.block_of(n)
        if block is not None and (not contract or block in sets.blocks_with_events):
            by_block.setdefault(block, []).append(text)
        else:
            top.append(text)

    for b in sorted(by_block):
        lines.append(f"  subgraph cluster_b{b} {{")
        lines.append(f'    label={_q(_block_label(fg.cfg, b))}; style=rounded; color="#999999"; '
                     'fontsize=9; labeljust=l;')
        lines += ["    " + t for t in by_block[b]]
        lines.append("  }")
    lines += ["  " + t for t in top]

    for (u, v), d in _edges(g, sets, ids).items():
        attrs = _edge_attrs(d)
        if (u, v) in hot_edges:
            attrs += ", " + HIGHLIGHT
        lines.append(f"  {_q(u)} -> {_q(v)} [{attrs}];")
    lines.append("}")
    return "\n".join(lines) + "\n"


# ---- which graph nodes become which DOT node

def _kind(n) -> str:
    return n[0] if isinstance(n, tuple) else str(n)


class _NodeSets:
    """Union-find over graph nodes: in(k)/out(k) always merge; with contraction, bin/bout merge
    into a neighbouring event or with each other. At most one event per set."""

    def __init__(self, g, cfg, contract: bool):
        self.g, self.cfg, self.contract = g, cfg, contract
        self.parent = {n: n for n in g}
        self.event = {n: n[1] if _kind(n) in ("in", "out") else None for n in g}
        self.merged = set()                 # graph edges absorbed into a node
        for n in g:
            if _kind(n) == "out" and ("in", n[1]) in self.parent:
                self._union(("in", n[1]), n)
        if contract:
            for u, v, d in g.edges(data=True):
                if d.get("kind") != "gap":
                    continue
                if (_kind(u) == "bin" and g.out_degree(u) == 1) or (_kind(v) == "bout" and g.in_degree(v) == 1):
                    if self._union(u, v):
                        self.merged.add((u, v))
        self.members: dict = {}
        for n in g:
            self.members.setdefault(self.find(n), []).append(n)
        self.blocks_with_events = {cfg.block_of[k] for k in self.event.values() if k is not None}

    def find(self, n):
        while self.parent[n] != n:
            self.parent[n] = self.parent[self.parent[n]]
            n = self.parent[n]
        return n

    def _union(self, a, b) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb or (self.event[ra] is not None and self.event[rb] is not None):
            return False
        if self.event[ra] is None:
            ra, rb = rb, ra
        self.parent[rb] = ra                # the root keeps the event, if any
        return True

    def dot_id(self, n) -> str | None:
        """DOT id of the node that stands for `n`; None for a critical-edge node when contracted."""
        k = _kind(n)
        if k == "edge" and self.contract:
            return None
        root = self.find(n)
        if self.event[root] is not None:
            return f"i{self.event[root]}"
        kinds = {_kind(m) for m in self.members.get(root, [n])}
        if kinds == {"bin", "bout"}:
            return f"b{n[1]}"
        n, k = root, _kind(root)                # one id for every member of a contracted set
        if k in ("bin", "bout"):
            return f"{k}{n[1]}"
        if k == "edge":
            return "e" + "_".join(map(str, n[1:]))
        if k == "hub":
            return "hub:" + ":".join(map(str, n[1:]))
        if k == "ca_mbar":
            return f"ca{n[1]}"
        if k in ("rin", "rout"):
            return f"{k}{n[1]}"
        return str(n) if not isinstance(n, tuple) else "_".join(map(str, n))

    def block_of(self, n) -> int | None:
        """The basic block whose cluster holds `n`'s DOT node (None: outside every cluster)."""
        root = self.find(n)
        if self.event[root] is not None:
            return self.cfg.block_of[self.event[root]]
        if _kind(n) in ("bin", "bout"):
            return n[1]
        if _kind(n) in ("rin", "rout"):
            return self.cfg.block_of[n[1]]
        return None


# ---- node styles

def _roles(fg) -> dict:
    """Instruction index -> what to draw it as, from the FenceGraph side tables."""
    roles = {}
    for f in fg.fences:
        roles[f.instr] = ("fence", f) if f.covers else ("other", f)
    for s in fg.sinks:
        roles[s.instr] = ("sink", s)
    for s in fg.sources:
        if s.node == ("out", s.instr):
            roles[s.instr] = ("src_w" if "w" in s.rw else "src_r", s)
    return roles


def short_op(op: str, parts: int = 3) -> str:
    """'cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes' -> 'cp.async.bulk'.
    The first two parts are kept as written ('tcgen05.fence::after_thread_sync'); later ones
    lose types and '::' qualifiers."""
    head, *rest = op.split(".")
    kept = [head] + rest[:1] + [p for p in rest[1:] if "::" not in p and not TYPE_PART.match(p)]
    return ".".join(kept[:parts])


def _node_attrs(fg, n, sets: _NodeSets, roles: dict) -> str:
    k = _kind(n)
    root = sets.find(n)
    instr = sets.event[root]
    if instr is not None:
        return _event_attrs(fg, instr, roles)
    if k == "hub":
        label = " ".join(map(str, n[1:]))
        return f'label={_q(label)}, shape=diamond, style=filled, fillcolor="#fff2cc", fontsize=9'
    if k == "ca_mbar":
        s = fg.classified.instrs[n[1]]
        fill, font = COLOURS["src_w"]
        return (f'label={_q(f"{s.line}: cp.async->mbar")}, shape=box, style="filled,rounded", '
                f'fillcolor="{fill}", fontcolor="{font}"')
    if n in ("ENTRY", "EXIT"):
        return f'label="{n}", shape=plaintext, fontsize=9'
    if k in ("rin", "rout"):
        return f'label="", shape=point, width=0.06, tooltip={_q(f"guarded run {k[1:]}")}'
    if k in ("bin", "bout", "edge"):
        tip = _block_label(fg.cfg, n[1]) if k != "edge" else f"critical edge {n[1:]}"
        return f'label="", shape=point, width=0.08, tooltip={_q(tip)}'
    return f'label={_q(str(n))}, shape=point, width=0.08'


def _event_attrs(fg, k: int, roles: dict) -> str:
    s = fg.classified.instrs[k]
    role, info = roles.get(k, (None, None))
    event = fg.classified.events[k]
    if role is None:
        role = "unmodelled" if event.unmodelled else "other"
    label = f"{s.line}: {'@' + ('!' if s.pred_neg else '') + s.pred + ' ' if s.pred else ''}{short_op(s.op)}"
    extra = ""
    if role == "fence" or (role == "other" and getattr(info, "uni", "")):
        extra = "+".join(c for c in ("cta", "cluster", "global") if c in info.covers) or f"one-way {info.uni}"
    elif role == "sink":
        extra = " ".join(x for x in (info.kind.replace("_", " "), info.marker) if x)
    elif event.bulk_wait or event.bulk_wait_restrict:
        extra = "bulk wait_group" + (".read" if ".read" in s.op else "")
    elif role in ("src_w", "src_r") and info.kind != "plain":
        extra = info.kind
    if extra:
        label += f"\n{extra}"
    fill, font = COLOURS[role]
    return (f'label={_q(label)}, tooltip={_q(s.text)}, shape=box, style="filled,rounded", '
            f'fillcolor="{fill}", fontcolor="{font}"')


def _block_label(cfg, b: int) -> str:
    blk = cfg.blocks[b]
    first, last = cfg.instrs[blk.first].line, cfg.instrs[blk.last].line
    text = f"B{b}  lines {first}-{last}" if first != last else f"B{b}  line {first}"
    if blk.depth:
        text += f"  depth {blk.depth}"
    if blk.spin:
        text += "  spin"
    return text


# ---- edges

def _edges(g, sets: _NodeSets, ids: dict) -> dict:
    """(dot u, dot v) -> merged edge attributes. Instr edges and absorbed gap edges vanish;
    with contraction, each critical-edge node becomes a direct edge."""
    out: dict = {}

    def add(u, v, d):
        if u is None or v is None:
            return
        key = (u, v)
        if key not in out:
            out[key] = dict(d)
            return
        old = out[key]                      # parallel edges: keep the most permissive picture
        old["cuttable"] = old.get("cuttable") or d.get("cuttable")
        old["depth"] = max(old.get("depth") or 0, d.get("depth") or 0)
        if not d.get("forbidden"):
            old["forbidden"] = None
        if not str(d.get("kind", "")).startswith("sync"):
            old["kind"] = d.get("kind")

    for u, v, d in g.edges(data=True):
        if d.get("kind") == "instr" or (u, v) in sets.merged:
            continue
        if sets.contract and (_kind(u) == "edge" or _kind(v) == "edge"):
            continue
        add(ids[u], ids[v], d)
    if sets.contract:
        for x in g:
            if _kind(x) != "edge":
                continue
            for p in g.predecessors(x):
                for s in g.successors(x):
                    a, b = g.edges[p, x], g.edges[x, s]
                    add(ids[p], ids[s], {
                        "kind": "cfg", "critical": True,
                        "cuttable": a.get("cuttable") or b.get("cuttable"),
                        "forbidden": a.get("forbidden") or b.get("forbidden"),
                        "depth": max(a.get("depth") or 0, b.get("depth") or 0)})
    return out


def _edge_attrs(d: dict) -> str:
    kind = d.get("kind", "")
    if kind in ("sync_rel", "sync_acq"):
        colour = "#7b3fa0" if d.get("cluster") else "#777777"
        attrs = f'style=dashed, color="{colour}"'
        if d.get("relaxed"):
            attrs += ', label="relaxed"'
        return attrs
    if kind == "skip":
        pred, neg = d["guard"]
        return f'style=dashed, color="#9a9a9a", label={_q(("" if neg else "!") + pred)}'
    if d.get("forbidden"):
        return f'style=dotted, color="#555555", label={_q(d["forbidden"])}'
    if d.get("cuttable"):
        attrs = 'style=solid, penwidth=0.8, color="black"'
        label = " ".join(x for x in (
            f"d{d['depth']}" if d.get("depth") else "",
            f"@{'!' if d['guard'][1] else ''}{d['guard'][0]}" if kind == "arm" and d.get("guard") else "") if x)
        if label:
            attrs += f", label={_q(label)}"
        return attrs
    return 'style=solid, penwidth=1.2, color="#9a9a9a"'


def _highlighted(paths, ids: dict) -> tuple[set, set]:
    """DOT nodes and DOT edges along the witness paths."""
    nodes, edges = set(), set()
    for path in paths:
        seq = []
        for n in path:
            nid = ids.get(n)
            if nid is not None and (not seq or seq[-1] != nid):
                seq.append(nid)
        nodes.update(seq)
        edges.update(zip(seq, seq[1:]))
    return nodes, edges


# ---- small helpers

def _order(n, cfg) -> tuple:
    """Sort key: ENTRY, then nodes in program order, then hubs, the rest, and EXIT."""
    k = _kind(n)
    if k in ("in", "out", "ca_mbar", "rin", "rout"):
        return (1, n[1], {"rin": -0.5, "in": 0, "out": 1, "rout": 1.5}.get(k, 0), "")
    if k in ("bin", "bout", "edge"):
        blk = cfg.blocks[n[1]]
        return (1, blk.first if k == "bin" else blk.last, -1 if k == "bin" else 2, str(n))
    group = {"ENTRY": 0, "hub": 2, "EXIT": 4}.get(k, 3)
    return (group, 0, 0, str(n))


def _q(text: str) -> str:
    """A DOT double-quoted string; newlines become DOT line breaks."""
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'

"""The P7 instrumentation pass (`personal/p7-plan.md` Part 1): a profiling copy of a PTX module
with one warp-execution counter per counter key (profkeys.py).

    new_text, cmap = instrument(text)                     # MAP.json dict (profkeys docstring)
    new_text, cmap = instrument(text, symbol="__fencecut_prof", reuse=True)   # array already declared
    new_text, fmap = instrument(placed_text, at_fences=True)    # a counter before every proxy fence
    report = gate(text, new_text, "sm_90a", argv)          # diff + reparse + ptxas, before writing

Where the counters go (keys mode, per kernel entry). The cuttable set is the placer's own:
`weights.cuttable(fg, uncuttable=place.unmarked_mma_spans(fg)[0])`, so no counter ever sits where a
fence may not (a spin loop, an MMA group, the corridor of an unmarked MMA). Its edges are grouped
by `profkeys.key_of_edge`, and each key gets ONE counter, at the earliest site (statement order) of
its edges:
    ("block", b)      an unguarded counter (a gap edge's site, or the unguarded After of a run whose
                      last event rewrites the predicate)
    ("run", b, k1)    a guarded counter: it counts a warp-execution only if some active lane's guard
                      holds (vote.sync.ballot over the guard, member mask = activemask)
    ("edge", b, i)    its own trampoline (Split: Editor.split_edges once per edge, so two edges into
                      one label get two trampolines) or right after the conditional terminator
                      (FallInto)
Then every existing proxy fence (graph.Fence) whose `profkeys.key_of_instr` has no counter yet gets
one right before it (guarded by the fence's own predicate if it is in a guarded run), so a fence that
is kept or pinned can be priced too. `fences_without_slot` in the map lists any fence still without
a counter (none expected).

The counter (one line, a scoped block, so it adds no registers to the function's declarations):

    { .reg .b32 %fencecut_m, %fencecut_b; .reg .pred %fencecut_p; activemask.b32 %fencecut_m;
      [vote.sync.ballot.b32 %fencecut_b, [!]PRED, %fencecut_m; | mov.b32 %fencecut_b, %fencecut_m;]
      ... lowest set bit of b == %lanemask_eq -> %fencecut_p ...
      @%fencecut_p red.global.add.u64 [SYMBOL+8*i], 1; }

The array: `.visible .global .align 8 .u64 SYMBOL[N];` inserted before the first function header,
or (reuse=True) an array the module already defines (our GEMM driver's #ifdef array, e.g.
`.global .align 8 .b8 __fencecut_prof[32768];`, capacity = bytes / 8).

at_fences mode (Part 6, "measured = predicted"): one counter right before every `fence.proxy.async*`
instruction of the (placed) module's entries, guarded by the fence's own predicate, and no other
counter. Its map has "mode": "at_fences" and counters {"i", "entry", "fence_stmt", "line",
"predicated", "op"} without "key" (so profkeys.CounterMap.load does not apply to it).

Gates (`gate`, run by the CLI before anything is written): the instrumented text re-parses with the
same functions; a statement diff (verify.statement_diff after turning every counter back into a
`fence.proxy.async.shared::cta` placeholder and dropping the added declaration) shows that the only
inserted statements are the counters and their trampolines, with every counter index exactly once;
ptxas (the producer's argv) assembles both texts, with registers and spills reported.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import profkeys
from .edit import Editor
from .ptx import FUNCTION_RE, Module, blank_comments, parse
from .sites import After, Before, FallInto, Split, site_of

SYMBOL = profkeys.SYMBOL
PROXY_FENCE = "fence.proxy.async"
PLACEHOLDER = "fence.proxy.async.shared::cta;"


class InstrumentError(Exception):
    pass


# ---------------------------------------------------------------- the counter snippet

def counter_snippet(i: int, guard: tuple[str, bool] | None = None, symbol: str = SYMBOL) -> str:
    """The counter of slot i, one line. With guard=(pred, neg), only lanes whose guard holds vote."""
    if guard is None:
        vote = "mov.b32 %fencecut_b, %fencecut_m;"
    else:
        pred, neg = guard
        vote = f"vote.sync.ballot.b32 %fencecut_b, {'!' if neg else ''}{pred}, %fencecut_m;"
    return ("{ .reg .b32 %fencecut_m, %fencecut_b, %fencecut_l, %fencecut_q; .reg .pred %fencecut_p; "
            f"activemask.b32 %fencecut_m; {vote} "
            "neg.s32 %fencecut_l, %fencecut_b; and.b32 %fencecut_l, %fencecut_l, %fencecut_b; "
            "mov.u32 %fencecut_q, %lanemask_eq; setp.eq.b32 %fencecut_p, %fencecut_l, %fencecut_q; "
            f"@%fencecut_p red.global.add.u64 [{symbol}+{8 * i}], 1; }}")


def _snippet_re(symbol: str) -> re.Pattern:
    """Matches exactly the text of counter_snippet(i, guard, symbol); groups: neg, pred, offset."""
    probe = counter_snippet(0, ("%PRED", False), symbol)
    head, tail = probe.split("vote.sync.ballot.b32 %fencecut_b, %PRED, %fencecut_m;")
    tail = tail.replace(f"[{symbol}+0]", "\0")
    vote = (r"(?:mov\.b32 %fencecut_b, %fencecut_m;|vote\.sync\.ballot\.b32 %fencecut_b, "
            r"(?P<neg>!?)(?P<pred>%?[A-Za-z_$][A-Za-z0-9_$]*), %fencecut_m;)")
    tail_re = re.escape(tail).replace("\0", rf"\[{re.escape(symbol)}\+(?P<off>\d+)\]")
    return re.compile(re.escape(head) + vote + tail_re)


def declaration(symbol: str, n: int) -> str:
    return f".visible .global .align 8 .u64 {symbol}[{max(n, 1)}];"


DECL_RE = r"^[ \t]*((?:\.(?:visible|extern|weak)\s+)*)\.global\s+(?:\.align\s+(\d+)\s+)?\.([bsuf])(8|16|32|64)\s+{sym}\s*\[(\d+)\]"


def declared_array(text: str, symbol: str) -> dict | None:
    """The module-level definition of `symbol` ({'bytes', 'align', 'line'}), or None."""
    code = blank_comments(text)
    m = re.search(DECL_RE.format(sym=re.escape(symbol)), code, re.M)
    if m is None:
        return None
    if "extern" in (m.group(1) or ""):
        raise InstrumentError(f"{symbol} is only declared .extern here: the module must define it")
    size = int(m.group(4)) // 8
    return {"bytes": size * int(m.group(5)), "align": int(m.group(2) or size),
            "line": text.count("\n", 0, m.start()) + 1}


# ---------------------------------------------------------------- counter points

@dataclass
class Point:
    """One counter to insert: its site in `func` (statement indices into func.stmts)."""
    func: object                      # ptx.Function
    site: object                      # sites.Before / After / Split / FallInto (guard: the counter's)
    meta: dict = field(default_factory=dict)   # copied into the MAP counter row


def site_pos(site) -> tuple:
    """Statement order of a site: Before(s) < After(s) = FallInto(s) < Split(s)."""
    if isinstance(site, Before):
        return (site.stmt, 0)
    if isinstance(site, (After, FallInto)):
        return (site_stmt(site), 1)
    if isinstance(site, Split):
        return (site.branch, 2, site.label)
    raise TypeError(f"not a site: {site!r}")


def site_stmt(site) -> int:
    return site.stmt if isinstance(site, (Before, After)) else site.branch


def placer_cuttable(fg) -> tuple[list[tuple], frozenset]:
    """The placer's cuttable edges for repair (place.place_entry): uncuttable = the unmarked-MMA
    corridors."""
    from .place import unmarked_mma_spans
    from .weights import cuttable
    uncut, _, _ = unmarked_mma_spans(fg)
    return cuttable(fg, uncuttable=uncut), uncut


def key_points(fg) -> tuple[list[Point], dict]:
    """One Point per counter key of the entry (module docstring), plus a summary dict."""
    from .weights import capacities, instr_static
    edges, uncut = placer_cuttable(fg)
    w = capacities(fg, uncuttable=uncut) if edges else None
    first: dict[tuple, tuple] = {}            # key -> (pos, site, edge)
    for u, v in edges:
        key = profkeys.key_of_edge(fg, u, v)
        site = site_of(fg, u, v)
        if key[0] == "block" and site.guard is not None:
            raise InstrumentError(f"{fg.func.name}: block key {key} with a guarded site {site}")
        if key[0] == "run" and site.guard is None:
            raise InstrumentError(f"{fg.func.name}: run key {key} with an unguarded site {site}")
        pos = site_pos(site)
        if key not in first or pos < first[key][0]:
            first[key] = (pos, site, (u, v))
    points = []
    for key, (_, site, e) in sorted(first.items(), key=lambda kv: kv[1][0]):
        points.append(Point(fg.func, site, {"key": profkeys.key_json(key), "static_w": w.static[e]}))
    keyed = set(first)
    fence_points, no_slot = [], []
    instrs = fg.cfg.instrs
    for f in fg.fences:
        key = profkeys.key_of_instr(fg, f.instr)
        if key in keyed:
            continue
        s = instrs[f.instr]
        guard = None
        if key[0] == "run":
            if s.pred is None:
                no_slot.append(f.instr)
                continue
            guard = (s.pred, s.pred_neg)
        keyed.add(key)
        fence_points.append(Point(fg.func, Before(s.idx, guard=guard),
                                  {"key": profkeys.key_json(key), "static_w": instr_static(fg, f.instr),
                                   "fence": True}))
    points += fence_points
    kinds = {k: 0 for k in profkeys.KINDS}
    for p in points:
        kinds[p.meta["key"][0]] += 1
    summary = {"cuttable_edges": len(edges), "keys": kinds, "fence_counters": len(fence_points),
               "fences": len(fg.fences),
               "fences_without_slot": [instrs[k].line for k in no_slot]}
    return points, summary


def fence_points(func) -> list[Point]:
    """at_fences: a Point right before every proxy fence instruction of `func`."""
    out = []
    for s in func.stmts:
        if s.kind == "instr" and s.op.startswith(PROXY_FENCE):
            guard = (s.pred, s.pred_neg) if s.pred is not None else None
            out.append(Point(func, Before(s.idx, guard=guard),
                             {"fence_stmt": s.idx, "predicated": s.pred is not None, "op": s.op}))
    return out


def place_points(ed: Editor, points: list[Point], first_index: int, symbol: str) -> list[dict]:
    """Insert the counters of `points` (slots first_index, first_index + 1, ...) into `ed`. Every
    Split point gets its own trampoline (split_edges is called once per point, with its own
    counter). Returns the MAP counter rows."""
    rows = []
    for n, p in enumerate(points):
        i = first_index + n
        text = counter_snippet(i, p.site.guard, symbol)
        stmts = p.func.stmts
        site = p.site
        if isinstance(site, Before):
            ed.insert_before(stmts[site.stmt], text)
        elif isinstance(site, After):
            ed.insert_after(stmts[site.stmt], text)
        elif isinstance(site, FallInto):
            ed.insert_after(stmts[site.branch], text)
        elif isinstance(site, Split):
            ed.split_edges([stmts[site.branch]], site.label, [text])
        else:
            raise TypeError(f"not a site: {site!r}")
        stmt = site_stmt(site)
        row = {"i": i, "entry": p.func.name}
        if "key" in p.meta:
            row["key"] = p.meta["key"]
        row.update({"stmt": stmt, "line": stmts[stmt].line, "site": type(site).__name__,
                    "guarded": site.guard is not None})
        row.update({k: v for k, v in p.meta.items() if k != "key"})
        rows.append(row)
    return rows


# ---------------------------------------------------------------- the pass

def _module(text_or_module) -> Module:
    return text_or_module if isinstance(text_or_module, Module) else parse(text_or_module)


def _entries(mod: Module, entries) -> list:
    funcs = mod.entries()
    if entries is None:
        return funcs
    names = [entries] if isinstance(entries, str) else list(entries)
    missing = [n for n in names if n not in {f.name for f in funcs}]
    if missing:
        raise InstrumentError(f"no entry named {missing}")
    return [f for f in funcs if f.name in names]


def finish(mod: Module, ed: Editor, n: int, symbol: str, reuse: bool) -> tuple[str, dict]:
    """The edited text with the counter array declared (or reused): (text, array info)."""
    existing = declared_array(mod.text, symbol)
    if reuse:
        if existing is None:
            raise InstrumentError(f"--reuse: the module does not define {symbol}")
        if existing["align"] < 8:
            raise InstrumentError(f"{symbol} is aligned to {existing['align']} bytes; red.u64 needs 8")
        capacity = existing["bytes"] // 8
        if n > capacity:
            raise InstrumentError(f"{n} counters but {symbol} holds {capacity} slots")
        return ed.text(), {"declared": "reused", "capacity": capacity, "decl_line": existing["line"]}
    if existing is not None or re.search(rf"(?<![\w$]){re.escape(symbol)}(?![\w$])", mod.text):
        raise InstrumentError(f"{symbol} already appears in the module (use --reuse, or another --symbol)")
    text = ed.text()
    m = FUNCTION_RE.search(blank_comments(text))
    if m is None:
        raise InstrumentError("no function header to put the counter array before")
    decl = declaration(symbol, n)
    return text[:m.start()] + decl + "\n" + text[m.start():], {
        "declared": "added", "capacity": max(n, 1), "decl_line": text.count("\n", 0, m.start()) + 1}


def instrument(text_or_module, *, entries=None, symbol: str = SYMBOL, reuse: bool = False,
               at_fences: bool = False, file: str | None = None) -> tuple[str, dict]:
    """The profiling copy of a module and its MAP.json dict (module docstring). `entries`: None
    (every entry), a name, or a list of names. `file`: the MAP's "file" (default: none)."""
    from .classify import module_symbols
    from .graph import build_graph, fingerprint
    mod = _module(text_or_module)
    ed = Editor(mod)
    rows: list[dict] = []
    entry_info: dict[str, dict] = {}
    funcs = _entries(mod, entries)
    syms = module_symbols(mod) if not at_fences else None
    for func in funcs:
        if at_fences:
            points = fence_points(func)
            info = {"counters": len(points)}
        else:
            fg = build_graph(mod, func, syms)
            fp = fingerprint(fg)              # as place_entry records it (before attach_threads)
            points, summary = key_points(fg)
            info = {"fingerprint": fp, "counters": len(points), **summary}
        rows += place_points(ed, points, len(rows), symbol)
        entry_info[func.name] = info
    new_text, arr = finish(mod, ed, len(rows), symbol, reuse)
    cmap = {"version": 1, "mode": "at_fences" if at_fences else "keys", "file": file,
            "sha256": hashlib.sha256(mod.text.encode()).hexdigest(), "symbol": symbol,
            "declared": arr["declared"], "capacity": arr["capacity"], "counters": rows,
            "entries": entry_info}
    return new_text, cmap


def instrument_points(text_or_module, points_of, *, symbol: str = SYMBOL) -> tuple[str, list[dict]]:
    """Counters at arbitrary sites (tests: the per-site variant). `points_of(mod)` returns the
    Points, built from the parsed module it is given. Returns (text, counter rows)."""
    mod = _module(text_or_module)
    ed = Editor(mod)
    rows = place_points(ed, points_of(mod), 0, symbol)
    text, _ = finish(mod, ed, len(rows), symbol, reuse=False)
    return text, rows


def map_bytes(cmap: dict) -> bytes:
    """The MAP.json bytes (profiles store their sha256)."""
    return (json.dumps(cmap, indent=1) + "\n").encode()


# ---------------------------------------------------------------- gates

def strip_counters(new_text: str, symbol: str = SYMBOL, added_decl: str | None = None) -> tuple[str, list[int]]:
    """`new_text` with every counter replaced by a placeholder fence (`@[!]pred` for a guarded one)
    and the added declaration line removed: what verify.statement_diff can compare with the
    original. Returns (text, slot indices in text order)."""
    slots = []

    def repl(m: re.Match) -> str:
        off = int(m.group("off"))
        if off % 8:
            raise InstrumentError(f"counter offset {off} is not a multiple of 8")
        slots.append(off // 8)
        if m.group("pred"):
            return f"@{m.group('neg')}{m.group('pred')} {PLACEHOLDER}"
        return PLACEHOLDER

    text = _snippet_re(symbol).sub(repl, new_text)
    if added_decl is not None:
        line = added_decl + "\n"
        if text.count(line) != 1:
            raise InstrumentError(f"the added declaration {added_decl!r} is not there exactly once")
        text = text.replace(line, "", 1)
    return text, slots


def diff_gate(original: str, new_text: str, cmap: dict) -> dict:
    """Statement diff of the instrumented text against the original (module docstring)."""
    from .verify import statement_diff
    symbol = cmap["symbol"]
    added = declaration(symbol, cmap["capacity"]) if cmap["declared"] == "added" else None
    problems = []
    try:
        canon, slots = strip_counters(new_text, symbol, added)
    except InstrumentError as err:
        return {"ok": False, "problems": [str(err)]}
    n = len(cmap["counters"])
    if sorted(slots) != list(range(n)):
        problems.append(f"counter slots in the text {sorted(slots)[:10]}... are not 0..{n - 1} once each")
    if "%fencecut_" in canon:
        problems.append("a %fencecut_ register outside a recognised counter snippet")
    res = statement_diff(original, canon)
    problems += res.problems
    # every counter came back as one inserted placeholder; original fences next to it are aligned
    if res.inserted != n:
        problems.append(f"{res.inserted} inserted statements, {n} counters")
    if res.commented or res.split:
        problems.append(f"fences commented out ({res.commented}) or split ({res.split})")
    splits = sum(1 for c in cmap["counters"] if c.get("site") == "Split")
    if res.trampolines != splits:
        problems.append(f"{res.trampolines} trampolines, {splits} Split counters")
    return {"ok": not problems, "problems": problems[:50], "counters": n,
            "trampolines": res.trampolines, "retargeted": res.retargeted}


def reparse_gate(original: str, new_text: str) -> dict:
    a, b = parse(original), parse(new_text)
    same = [f.name for f in a.functions] == [f.name for f in b.functions]
    return {"ok": same, "functions": len(b.functions)}


def ptxas_gate(original: str, new_text: str, arch: str, argv=None, out_dir=None,
               cap: str = "6G") -> dict:
    """Assemble both texts with the producer's argv (toolchain.assemble, capped)."""
    from .toolchain import assemble
    tmp = None
    if out_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="fencecut-inst-")
        out_dir = tmp.name
    try:
        a = assemble(original, arch, Path(out_dir) / "orig", argv=argv, cap=cap)
        b = assemble(new_text, arch, Path(out_dir) / "inst", argv=argv, cap=cap)
    finally:
        if tmp is not None:
            tmp.cleanup()
    out = {"ok": a.ok and b.ok, "orig_ok": a.ok, "seconds": {"orig": a.seconds, "inst": b.seconds},
           "registers": {f: [a.registers.get(f), b.registers.get(f)] for f in sorted(set(a.registers) | set(b.registers))},
           "spills": {f: [list(a.spills.get(f, (0, 0))), list(b.spills.get(f, (0, 0)))]
                      for f in sorted(set(a.spills) | set(b.spills))}}
    if not b.ok:
        out["stderr"] = b.stderr[-3000:]
    if not a.ok:
        out["orig_stderr"] = a.stderr[-1500:]
    return out


def gate(original_text: str, new_text: str, arch: str | None, argv=None, *, cmap: dict | None = None,
         ptxas: bool = True, out_dir=None, cap: str = "6G") -> dict:
    """Every gate on one instrumented module: {'ok', 'reparse', 'diff', 'ptxas'}. `cmap` is the map
    `instrument` returned (needed for the diff). ptxas only if `ptxas` (arch from .target if None)."""
    out = {"reparse": reparse_gate(original_text, new_text)}
    if cmap is not None:
        out["diff"] = diff_gate(original_text, new_text, cmap)
    if ptxas:
        arch = arch or arch_of(parse(original_text))
        out["ptxas"] = ptxas_gate(original_text, new_text, arch, argv, out_dir, cap)
    out["ok"] = all(v["ok"] for v in out.values())
    return out


def arch_of(mod: Module) -> str:
    return (mod.target or "").split(",")[0].strip()


def corpus_argv(path) -> list[str] | None:
    """The producer's ptxas argv if `path` is a corpus file (same file name, same bytes), else None."""
    from .toolchain import corpus_files, ptxas_command
    path = Path(path).resolve()
    data = path.read_bytes()
    for cf in corpus_files():
        if cf.path.name == path.name and cf.path.read_bytes() == data:
            return ptxas_command(cf)
    return None


# ---------------------------------------------------------------- CLI (wired by cli.py)

def add_instrument_parser(subparsers) -> None:
    p = subparsers.add_parser("instrument", help="profiling copy: one warp-execution counter per "
                                                 "counter key (P7), with MAP.json")
    p.add_argument("file")
    p.add_argument("-o", "--output", required=True, help="the instrumented PTX")
    p.add_argument("--map", required=True, help="the MAP.json to write")
    p.add_argument("--entry", help="entry name or unique substring (default: every entry)")
    p.add_argument("--symbol", default=SYMBOL, help=f"the counter array (default {SYMBOL})")
    p.add_argument("--reuse", action="store_true",
                   help="reuse the array the module already defines (--symbol), capacity = bytes/8")
    p.add_argument("--at-fences", action="store_true",
                   help="one counter right before every proxy fence (a placed output), nothing else")
    p.add_argument("--ptxas", action="store_true",
                   help="also assemble input and output (the producer's flags for a corpus file, "
                        "else ptxas -arch=<.target>); refuse to write if it fails")
    p.add_argument("--map-file", help="the MAP's 'file' field (default: FILE as given)")
    p.set_defaults(run=cmd_instrument)


def cmd_instrument(args) -> int:
    from .cli import CliError, select_entries
    path = Path(args.file)
    original = path.read_text()
    mod = parse(original)
    try:
        names = [f.name for f in select_entries(mod, args.entry)] if args.entry else None
        new_text, cmap = instrument(mod, entries=names, symbol=args.symbol, reuse=args.reuse,
                                    at_fences=args.at_fences, file=args.map_file or str(args.file))
    except (InstrumentError, CliError) as err:
        print(f"fencecut: {err}", file=sys.stderr)
        return 2
    argv = corpus_argv(path) if args.ptxas else None
    report = gate(original, new_text, None, argv, cmap=cmap, ptxas=args.ptxas)
    for name, info in cmap["entries"].items():
        keys = info.get("keys")
        extra = f" ({', '.join(f'{k} {v}' for k, v in keys.items())}; " \
                f"{info['fence_counters']} at fences)" if keys else ""
        print(f"{name}: {info['counters']} counters{extra}")
        if info.get("fences_without_slot"):
            print(f"  fences without a counter at lines {info['fences_without_slot']}")
    if "ptxas" in report:
        px = report["ptxas"]
        for f, (r0, r1) in px["registers"].items():
            s0, s1 = px["spills"].get(f, [[0, 0], [0, 0]])
            print(f"  ptxas {f[:60]}: registers {r0} -> {r1}, spills {s0} -> {s1}")
    if not report["ok"]:
        for name, g in report.items():
            if isinstance(g, dict) and not g.get("ok", True):
                print(f"fencecut: gate {name} failed: {g.get('problems') or g.get('stderr', '')}",
                      file=sys.stderr)
        return 1
    Path(args.output).write_text(new_text)
    Path(args.map).parent.mkdir(parents=True, exist_ok=True)
    Path(args.map).write_bytes(map_bytes(cmap))
    print(f"wrote {args.output} ({len(cmap['counters'])} counters) and {args.map}")
    return 0

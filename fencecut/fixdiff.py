"""Fix-differential scoring for the P8 bug corpus (`personal/p8-plan.md` Part 4).

Interface frozen 2026-12-06 (wave 0). The record format is corpus/bugs/_schema.py (Bug, Site,
Matcher, Change). Bodies are filled in by wave 1 (agent E); names and signatures change only
through the plan.

The checker runs as a library on each file (saved `--json` reports keep frames only for the
target, the via and the first source, which is not enough): per entry,
graph.build_graph -> check.check(readings=('relaxed', 'strict', 'issuer')) and
srcloc.LineInfo for the frames. Only CTA-scope findings count, except for sites whose expected
class is 'out-of-model', which are scored on cluster-scope findings.

Two ways to compare a before and an after (plan "ordinal identity"):
  * ordinal  the two files are strip-equal: same entries, and per entry the same instruction
             stream once every `fence.proxy.*` and `bra` is removed (ownership.ordinals numbers
             the instructions that remain). Findings are then keyed by (reading, kind, target
             ordinal, frozenset of source ordinals) and the changed set is exact.
  * predicate otherwise (compiler bugs, fixes that add other instructions): findings are compared
             through the site matchers only, and the changed set through the Change matchers.

Cells (corpus/bugs/_schema.py docstring): per site, version and reading, 'U' if some finding of
that reading matches the site, else 'c'; 'defensive' = 'U' if strict or issuer is 'U'.
A matcher matches instruction k when every non-empty part holds: its opcode starts with one of
`ops`; one of its `.loc` frames (any inlining depth, LineInfo.frames(k)) has a path ending with a
Loc.path and a line in Loc.lines. TileLang venv prefixes (third_party/venvs/tilelang-X/...) are
irrelevant to suffix matching.

Rules fixed by the implementation (wave 1, agent E, 2026-12-06):
  * Path suffixes compare whole components: 'a/b.cu' matches '/x/a/b.cu', not '/x/aa/b.cu'.
  * Strict cell of a site with no release matcher: only its 'same-thread' and 'unfixable'
    findings count, and the SiteResult notes 'no release matcher'.
  * A Strict 'unfixable' finding matches a site on its sources alone: its target is one
    representative sink (coordinator, 2026-12-06, before the freeze; A5's Q copies).
  * Changed-set keys. Findings with the same head (entry, reading, kind, scope, target, via) are
    merged (check.py splits one target's sources by class, layer and tags, which a moved fence can
    change without changing the pairs). Instructions are named by ordinal (ordinal method) or by
    their user-frame key (predicate method). The changed set is a source-level diff per head: the
    sources only in the before form one 'disappears' item, those only in the after one 'appears'
    item; a head in both versions with the same sources is background. This refines the frozen
    "(reading, kind, target, frozenset(sources))" key: with that key, a fix that fences one of a
    target's two sources would list the whole before finding as disappearing and the untouched
    source as a new finding. A head whose sources all change gives the same items as that key.
    The via (an Issuer finding's acquire) is part of the head: two acquires before one sink are two
    findings. `in_site` and `predicted` look at the item's own (changed) sources only.
  * User-frame key (predicate method): the outermost frame whose path is not a system path
    ('/usr/', '/opt/') and not a library path (a component sequence starting with 'cute/',
    'cutlass/', 'tl_templates/', 'include/kittens', or anything under 'site-packages/'). The
    outermost user frame is the kernel's own call site, which a patch to an inner helper does not
    shift. With no user frame, the key is the whole frame chain; with no frame at all, the opcode
    (base and second part). Paths in keys are normalized: the part after 'site-packages/' when
    there is one (a TileLang or Triton venv), else the last three components.
  * Scopes in the changed set and the background: CTA, plus cluster when some site of the bug is
    'out-of-model'.
  * A Change's matchers (one per Change, not per version) are matched against the version the
    finding is in: the before for 'disappears', the after for 'appears'.
  * `background` counts, per reading, the heads that are background against every after scored
    (when the afters use one method; else the minimum per after, with a note);
    `background_by_version` gives the count per after.
  * Detection is per reading over READINGS + 'defensive'; agreement compares every predicted cell
    of a version present in `files`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

READINGS = ("relaxed", "strict", "issuer")          # the checker's; 'defensive' is derived
ALL_READINGS = READINGS + ("defensive",)
SYSTEM_PREFIXES = ("/usr/", "/opt/")
LIBRARY_PREFIXES = ("cute/", "cutlass/", "tl_templates/", "include/kittens", "site-packages/")
NO_RELEASE = "no release matcher: strict uses the same-thread and unfixable findings only"
SOURCE_ONLY = "strict U (source-only): only an 'unfixable' finding hits the site; its target is not the site's sink"


@dataclass
class EntryFindings:
    """One checked entry. Instruction k indexes fg.classified.instrs (= Function.instrs())."""
    name: str
    ops: list[str]                                  # opcode of each instruction
    lines: list[int]                                # its PTX line
    frames: list[tuple]                             # srcloc.LineInfo.frames(k), innermost first
    ordinals: list                                  # ownership.ordinals (None: bra, fence.proxy.*)
    findings: list = field(default_factory=list)    # check.Finding (witness node lists dropped)
    witness: list[str] = field(default_factory=list)   # cli.witness_text, parallel to findings
    verdict: dict = field(default_factory=dict)     # check.Report.verdict
    fences: list[tuple] = field(default_factory=list)  # (instr, static cost) of two-way CTA proxy fences
    _matches: dict = field(default_factory=dict, repr=False)   # Matcher -> frozenset of instrs


@dataclass
class FileFindings:
    """One PTX file, checked: per entry, the findings, the frames and the ordinals."""
    path: Path
    entries: dict = field(default_factory=dict)     # entry name -> EntryFindings (implementation-defined)


@dataclass
class SiteResult:
    site: str
    version: str
    cells: dict[str, str]                           # reading (incl. 'defensive') -> 'U' | 'c'
    witness: dict[str, str] = field(default_factory=dict)   # reading -> witness text of the matching finding
    notes: list[str] = field(default_factory=list)  # e.g. NO_RELEASE
    instances: dict = field(default_factory=dict)   # reading -> (entries hitting the site, entries scored)


@dataclass
class ChangedItem:
    reading: str
    direction: str                                  # 'appears' | 'disappears'
    version: str                                    # the after version
    entry: str
    target: str                                     # 'op file:line' of the target (innermost user frame)
    sources: list[str]
    predicted: bool                                 # matched by some Change of the record
    in_site: bool                                   # part of a site cell (not an extra)
    kind: str = ""                                  # the finding kind ('pair', 'handoff', ...)
    scope: str = "cta"
    witness: str = ""
    predicted_wide_only: bool = False               # predicted only by Changes without source or
                                                    # target lines (wide matchers), counted apart


@dataclass
class BugScore:
    bug: str
    method: dict[str, str]                          # after version -> 'ordinal' | 'predicate'
    sites: list[SiteResult]                         # every (site, version)
    predicted: dict                                 # copy of Bug.predicted
    agreement: dict                                 # {'cells': (matching, total), 'disagreements': [...]}
    changed: list[ChangedItem]
    background: dict[str, int]                      # reading -> findings present in before and after
    detection: dict[str, bool | None]               # reading -> before flagged at every site (None if not predicted U)
    fix_acceptance: dict[str, dict[str, bool]]      # after version -> reading -> site clean, for Bug.fix_satisfies
    background_by_version: dict = field(default_factory=dict)   # after -> reading -> count
    notes: list[str] = field(default_factory=list)
    recall: dict = field(default_factory=dict)      # reading -> before flagged at every site, for
                                                    # the readings in Bug.violates (None otherwise)
    differential: dict = field(default_factory=dict)    # reading -> before U and the primary after
                                                    # (versions[1]) c at every site, for the readings
                                                    # in violates and its fix_satisfies (None otherwise)

    def cell(self, site: str, version: str) -> dict[str, str]:
        """The observed cells of one (site, version)."""
        return next(r.cells for r in self.sites if r.site == site and r.version == version)


# ------------------------------------------------------------------------------------- loading

def entry_filter(entry):
    """A predicate on entry names: substring `entry`, any of several substrings, or everything."""
    if entry is None:
        return lambda name: True
    if isinstance(entry, str):
        return lambda name: entry in name
    wanted = tuple(entry)
    return lambda name: any(w in name for w in wanted)


def _load(path: Path, want, run_checker: bool) -> FileFindings:
    """Parse `path`; per selected entry the opcodes, frames and ordinals, and with `run_checker`
    the findings (one graph per entry, dropped after use)."""
    from .ownership import ordinals
    from .ptx import parse_file
    from .srcloc import LineInfo
    mod = parse_file(str(path))
    symbols = None
    out = FileFindings(Path(path))
    for func in mod.entries():
        if not want(func.name):
            continue
        instrs = func.instrs()
        li = LineInfo(mod, func)
        ef = EntryFindings(func.name, [s.op for s in instrs], [s.line for s in instrs],
                           [li.frames(k) for k in range(len(instrs))], ordinals(instrs))
        if run_checker:
            if symbols is None:
                from .classify import module_symbols
                symbols = module_symbols(mod)
            _run_checker(mod, func, symbols, ef, str(path))
        out.entries[func.name] = ef
    return out


def _run_checker(mod, func, symbols, ef: EntryFindings, file: str) -> None:
    from . import graph, weights
    from .check import check
    from .cli import witness_text
    fg = graph.build_graph(mod, func, (set(symbols[0]), set(symbols[1])))
    if len(fg.classified.instrs) != len(ef.ops):
        raise RuntimeError(f"{func.name}: classified instructions differ from Function.instrs()")
    report = check(fg, READINGS, address=True, explain=True, file=file)
    for f in report.findings:
        ef.witness.append(witness_text(fg, f.witness))
        f.witness = []
        ef.findings.append(f)
    ef.verdict = dict(report.verdict)
    for fence in fg.fences:
        if fence.uni or "cta" not in fence.covers:
            continue
        try:
            cost = weights.instr_static(fg, fence.instr)
        except ValueError:
            cost = None
        ef.fences.append((fence.instr, cost))


def check_file(path: Path, entry: str | None = None) -> FileFindings:
    """Run the checker on every entry of `path` whose name contains `entry` (all if None; a tuple
    of substrings selects the entries that contain any of them). One graph per entry, built once
    and dropped after its check: only the findings, frames, ordinals and fence costs are kept."""
    return _load(Path(path), entry_filter(entry), True)


def scan_file(path: Path, entry: str | None = None) -> FileFindings:
    """Opcodes, frames and ordinals only (no checker): what pair_gates and strip_equal need."""
    return _load(Path(path), entry_filter(entry), False)


# ------------------------------------------------------------------------------------- matching

def path_suffix_match(frame_path: str, suffix: str) -> bool:
    """`frame_path` ends with `suffix`, compared on whole path components."""
    want = [c for c in suffix.replace("\\", "/").split("/") if c not in ("", ".")]
    have = frame_path.replace("\\", "/").split("/")
    return bool(want) and len(have) >= len(want) and have[-len(want):] == want


def matches(ef: EntryFindings, m) -> frozenset:
    """The instructions of `ef` that Matcher `m` selects (cached per matcher)."""
    hit = ef._matches.get(m)
    if hit is None:
        hit = ef._matches[m] = frozenset(_select(ef, m))
    return hit


def _select(ef: EntryFindings, m):
    paths = {p for fr in ef.frames for p, _ in fr} if m.locs else set()
    locs = [({p for p in paths if path_suffix_match(p, loc.path)}, set(loc.lines)) for loc in m.locs]
    for k, op in enumerate(ef.ops):
        if m.ops and not any(op.startswith(prefix) for prefix in m.ops):
            continue
        if locs and not any(p in ps and line in ls for p, line in ef.frames[k] for ps, ls in locs):
            continue
        yield k


def _scopes(bug) -> frozenset:
    return frozenset({"cta", "cluster"} if any(s.expected_class == "out-of-model" for s in bug.sites)
                     else {"cta"})


def _site_scope(site) -> str:
    return "cluster" if site.expected_class == "out-of-model" else "cta"


def _site_entries(site, ff: FileFindings):
    return [ef for name, ef in ff.entries.items() if site.entry is None or site.entry in name]


def finding_hits_site(site, version: str, ef: EntryFindings, f) -> bool:
    """Finding f (of entry ef, in `version`) is a site finding: the cell rule of the module
    docstring, for its own reading."""
    return _site_hit(site, version, ef, f, f.sources)


def _site_hit(site, version: str, ef: EntryFindings, f, sources) -> bool:
    """finding_hits_site with only `sources` (a subset of f.sources) considered."""
    if f.scope != _site_scope(site) or (site.entry is not None and site.entry not in ef.name):
        return False
    if not any(s in matches(ef, site.source[version]) for s in sources):
        return False
    if f.reading == "strict" and f.kind == "handoff":
        release = site.release.get(version) if site.release else None
        return release is not None and f.target in matches(ef, release)
    if f.reading == "strict" and f.kind == "unfixable":
        # a property of the source (readings.py, Strict step 3): its target is one representative
        # sink (the end of the weakest route), so it is matched by its sources alone (2026-12-06,
        # before the freeze)
        return True
    return f.target in matches(ef, site.sink[version])


# ------------------------------------------------------------------------------------- display

def _is_system(path: str) -> bool:
    return path.startswith(SYSTEM_PREFIXES)


def _is_library(path: str) -> bool:
    p = "/" + path.replace("\\", "/")
    return any("/" + prefix in p for prefix in LIBRARY_PREFIXES)


def norm_path(path: str) -> str:
    """The path as compared across versions: after 'site-packages/' if present, else the last
    three components."""
    path = path.replace("\\", "/")
    if "site-packages/" in path:
        return path.split("site-packages/")[-1]
    return "/".join(path.split("/")[-3:])


def user_frame_key(ef: EntryFindings, k: int) -> tuple:
    """The predicate-method name of instruction k (module docstring)."""
    frames = ef.frames[k]
    user = [fr for fr in frames if not _is_system(fr[0]) and not _is_library(fr[0])]
    if user:
        path, line = user[-1]
        return (norm_path(path), line)
    if frames:
        return tuple((norm_path(p), line) for p, line in frames)
    return (".".join(ef.ops[k].split(".")[:2]),)


def describe(ef: EntryFindings, k: int) -> str:
    """'op file:line' with the innermost user frame (else the innermost frame, else the PTX line)."""
    frames = ef.frames[k]
    user = [fr for fr in frames if not _is_system(fr[0]) and not _is_library(fr[0])]
    fr = (user or [fr for fr in frames if not _is_system(fr[0])] or list(frames) or [None])[0]
    where = f"{norm_path(fr[0])}:{fr[1]}" if fr else f"ptx:{ef.lines[k]}"
    return f"{ef.ops[k]} {where}"


def _witness_text(ef: EntryFindings, i: int) -> str:
    f = ef.findings[i]
    more = f" (+{len(f.sources) - 1})" if len(f.sources) > 1 else ""
    via = f" via {describe(ef, f.via)}" if f.via is not None else ""
    return (f"{ef.name}: {f.kind} {describe(ef, f.target)} @{ef.lines[f.target]}{via} <- "
            f"{describe(ef, f.sources[0])} @{ef.lines[f.sources[0]]}{more}; {ef.witness[i]}")


# ------------------------------------------------------------------------------------- cells

def cells_of(bug, checked: dict[str, FileFindings]) -> list[SiteResult]:
    """site_cells() on files already checked (version -> FileFindings, checked with the versions'
    own matchers: a repaired before is scored with the before's)."""
    out = []
    for site in bug.sites:
        for version, ff in checked.items():
            cells, witness, source_only, instances = {}, {}, [], {}
            entries = list(_site_entries(site, ff))
            for reading in READINGS:
                hits = [(ef, i) for ef in entries for i, f in enumerate(ef.findings)
                        if f.reading == reading and finding_hits_site(site, version, ef, f)]
                instances[reading] = (len({id(ef) for ef, _ in hits}), len(entries))
                hit = next((h for h in hits if h[0].findings[h[1]].kind != "unfixable"), None)
                if hit is None and hits:
                    hit = hits[0]
                    source_only.append(reading)
                cells[reading] = "U" if hit else "c"
                if hit:
                    witness[reading] = _witness_text(*hit)
            cells["defensive"] = "U" if "U" in (cells["strict"], cells["issuer"]) else "c"
            notes = [] if site.release.get(version) is not None else [NO_RELEASE]
            notes += [SOURCE_ONLY] if source_only else []
            out.append(SiteResult(site.name, version, cells, witness, notes, instances))
    return out


def site_cells(bug, files: dict[str, Path]) -> list[SiteResult]:
    """The observed cells of every site of `bug`, for every version in `files` (version name ->
    PTX path: the real build or the bug's PTX model)."""
    return cells_of(bug, {v: check_file(p, bug_entries(bug)) for v, p in files.items()})


def bug_entries(bug):
    """The entry filter of a bug: the sites' substrings, or None (every entry) if some site has none."""
    subs = [s.entry for s in bug.sites]
    return None if not subs or None in subs else tuple(subs)


# ------------------------------------------------------------------------------------- strip-equal

def strip_equal(before: Path, after: Path) -> bool:
    """True when the two files have the same entries and, per entry, the same instruction stream
    without `fence.proxy.*` and `bra` (the ordinal method applies)."""
    from .ownership import ordinals
    from .ptx import parse_file
    a, b = parse_file(str(before)), parse_file(str(after))
    fa, fb = a.entries(), b.entries()
    if [f.name for f in fa] != [f.name for f in fb]:
        return False

    def stream(func):
        instrs = func.instrs()
        return [(s.pred, s.pred_neg, s.op, tuple(s.operands))
                for s, o in zip(instrs, ordinals(instrs)) if o is not None]

    return all(stream(x) == stream(y) for x, y in zip(fa, fb))


# ------------------------------------------------------------------------------------- changed set

def _groups(ff: FileFindings, method: str, scopes) -> dict:
    """Finding head (entry, reading, kind, scope, target name, via name) -> {source name: [(entry,
    finding index, source instr)]} (module docstring, 'Changed-set keys')."""
    groups: dict = {}
    for ef in ff.entries.values():
        if method == "ordinal":
            name = ef.ordinals.__getitem__
        else:
            name = lambda k, ef=ef: user_frame_key(ef, k)       # noqa: E731
        for i, f in enumerate(ef.findings):
            if f.scope not in scopes:
                continue
            head = (ef.name, f.reading, f.kind, f.scope, name(f.target),
                    None if f.via is None else name(f.via))
            per_source = groups.setdefault(head, {})
            for s in f.sources:
                per_source.setdefault(name(s), []).append((ef, i, s))
    return groups


def _change_hits(c, ef: EntryFindings, f, sources) -> bool:
    if f.target not in matches(ef, c.target):
        return False
    return not (c.source.ops or c.source.locs) or any(s in matches(ef, c.source) for s in sources)


def _item(bug, members, direction: str, version: str, after: str) -> ChangedItem:
    """One changed-set item: the sources `members` [(entry, finding index, source instr)] of one
    finding head that are only in `version` ('disappears': the before, 'appears': the after)."""
    by_finding: dict = {}
    for ef, i, s in members:
        by_finding.setdefault((id(ef), i), (ef, i, []))[2].append(s)
    ef, i, _ = next(iter(by_finding.values()))
    f = ef.findings[i]
    sources = sorted({describe(e, s) for e, _, s in members})
    in_site = any(_site_hit(site, version, e, e.findings[j], ss)
                  for site in bug.sites for e, j, ss in by_finding.values())
    hitting = [c for c in bug.changed
               if c.reading == f.reading and c.direction == direction and c.version == after
               and any(_change_hits(c, e, e.findings[j], ss) for e, j, ss in by_finding.values())]
    predicted = bool(hitting)
    wide_only = predicted and all(not (c.target.locs and c.source.locs) for c in hitting)
    return ChangedItem(f.reading, direction, after, ef.name, describe(ef, f.target), sources,
                       predicted, in_site, f.kind, f.scope, _witness_text(ef, i), wide_only)


def _changed(bug, before: str, after: str, checked, method: str) -> tuple[list[ChangedItem], set]:
    """The changed set of one (before, after) and the heads that are background (in both, with
    the same sources)."""
    scopes = _scopes(bug)
    gb, ga = _groups(checked[before], method, scopes), _groups(checked[after], method, scopes)
    items, background = [], set()
    for head in list(gb) + [h for h in ga if h not in gb]:
        sb, sa = gb.get(head, {}), ga.get(head, {})
        gone = [m for name, ms in sb.items() if name not in sa for m in ms]
        new = [m for name, ms in sa.items() if name not in sb for m in ms]
        if gone:
            items.append(_item(bug, gone, "disappears", before, after))
        if new:
            items.append(_item(bug, new, "appears", after, after))
        if not gone and not new:
            background.add(head)
    items.sort(key=lambda c: (c.direction, READINGS.index(c.reading), c.entry, c.target))
    return items, background


def _count(keys) -> dict[str, int]:
    """Keys per reading (a key's second element is its reading)."""
    return {r: sum(1 for k in keys if k[1] == r) for r in READINGS}


# ------------------------------------------------------------------------------------- score

def score(bug, files: dict[str, Path]) -> BugScore:
    """Everything above for one bug: cells against Bug.predicted, the changed set (each item
    predicted or not, in a site or an extra), background counts, detection and fix acceptance."""
    names = [v.name for v in bug.versions]
    before = names[0]
    if before not in files:
        raise ValueError(f"{bug.id}: no file for the before version {before!r}")
    order = [n for n in names if n in files]
    entries = bug_entries(bug)
    checked = {v: check_file(Path(files[v]), entries) for v in order}
    return score_checked(bug, checked, {v: Path(files[v]) for v in order})


def score_checked(bug, checked: dict[str, FileFindings], files: dict[str, Path]) -> BugScore:
    """score() on files already checked (version -> FileFindings, the before first)."""
    order = list(checked)
    before, afters = order[0], order[1:]
    notes = []
    method = {a: ("ordinal" if strip_equal(files[before], files[a]) else "predicate") for a in afters}
    sites = cells_of(bug, checked)
    observed = {(r.site, r.version): r.cells for r in sites}
    for r in sites:
        if r.notes and r.version == before:
            notes += [f"site {r.site}: {n}" for n in r.notes]

    changed, by_version, common = [], {}, []
    for a in afters:
        items, both = _changed(bug, before, a, checked, method[a])
        changed += items
        by_version[a] = _count(both)
        common.append(both)
    background = {}
    if afters and len(set(method.values())) == 1:
        background = _count(set.intersection(*common))
    elif afters:                        # keys of different methods are not comparable
        background = {r: min(v[r] for v in by_version.values()) for r in READINGS}
        notes.append("background: the afters use different methods; the minimum per reading is shown")

    matching, total, disagreements = 0, 0, []
    for site, per_version in bug.predicted.items():
        for version, cells in per_version.items():
            if (site, version) not in observed:
                continue
            for reading, want in cells.items():
                if reading == "defensive":          # derived from strict and issuer: not counted
                    continue
                got = observed[(site, version)][reading]
                total += 1
                if got == want:
                    matching += 1
                else:
                    disagreements.append({"site": site, "version": version, "reading": reading,
                                          "predicted": want, "observed": got})

    detection = {}
    for reading in ALL_READINGS:
        sites_u = [s for s, pv in bug.predicted.items() if pv.get(before, {}).get(reading) == "U"]
        detection[reading] = (None if not sites_u else
                              all(observed[(s, before)][reading] == "U" for s in sites_u))

    fix_acceptance = {a: {r: all(observed[(s.name, a)][r] == "c" for s in bug.sites)
                          for r in bug.fix_satisfies.get(a, ())}
                      for a in afters if a in bug.fix_satisfies}
    recall = {r: (all(observed[(s.name, before)][r] == "U" for s in bug.sites) if r in bug.violates else None)
              for r in ALL_READINGS}
    primary = bug.versions[1].name if len(bug.versions) > 1 else None
    both = set(bug.violates) & set(bug.fix_satisfies.get(primary, ())) if primary in afters else set()
    differential = {r: (recall[r] and all(observed[(s.name, primary)][r] == "c" for s in bug.sites)
                        if r in both else None) for r in ALL_READINGS}
    return BugScore(bug.id, method, sites, dict(bug.predicted),
                    {"cells": (matching, total), "disagreements": disagreements},
                    changed, background, detection, fix_acceptance, by_version, notes, recall,
                    differential)


# ------------------------------------------------------------------------------------- gates

def pair_gates(bug, files: dict[str, Path]) -> dict:
    """Build gates used by corpus/build_bugs.py gate: {'ok', 'problems': [...], 'method': {after:
    'ordinal' | 'predicate'}, 'site_lines_found': {site: {version: bool}}}. A site's matcher with
    `locs` must match at least one instruction in every version (else a problem: the frame chain
    does not reach the patched file)."""
    names = [v.name for v in bug.versions if v.name in files]
    problems = []
    method = {}
    if names and names[0] == bug.versions[0].name:
        for a in names[1:]:
            method[a] = "ordinal" if strip_equal(files[names[0]], files[a]) else "predicate"
    else:
        problems.append("no file for the before version")
    entries = bug_entries(bug)
    scanned = {v: scan_file(Path(files[v]), entries) for v in names}
    found = {}
    for site in bug.sites:
        found[site.name] = {}
        for v in names:
            ok = True
            efs = _site_entries(site, scanned[v])
            if not efs:
                problems.append(f"{v}: site {site.name}: no entry matches {site.entry!r}")
                ok = False
            for part in ("source", "sink", "release"):
                m = getattr(site, part).get(v)
                if m is None or not m.locs:
                    continue
                if any(matches(ef, m) for ef in efs):
                    continue
                ok = False
                lines_only = type(m)(ops=(), locs=m.locs)
                why = (f"its lines occur, but on no {'/'.join(m.ops)} instruction"
                       if any(matches(ef, lines_only) for ef in efs)
                       else "the frame chain does not reach the patched file")
                locs = ", ".join(f"{l.path}:{','.join(map(str, l.lines))}" for l in m.locs)
                problems.append(f"{v}: site {site.name}: {part} ({locs}) matches no instruction: {why}")
            found[site.name][v] = ok
    return {"ok": not problems, "problems": problems, "method": method, "site_lines_found": found}

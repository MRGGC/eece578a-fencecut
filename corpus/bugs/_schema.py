"""The P8 bug-corpus record (frozen 2026-12-06, wave 0; `personal/p8-plan.md`). Change a name or a
field only through the plan.

One bug = one module `corpus/bugs/<id>.py` that defines `BUG: Bug` and, for bugs that are built,

    def fetch(version: Version, dest: pathlib.Path) -> None
        Put the version's source tree (only what the build needs) into `dest`, which is empty.
        Usually corpus.build_bugs.fetch_subset(repo, sha, paths, dest). For kind 'patch' the
        driver fetches the base version first and applies the patch itself: fetch() is called
        with the *base* version.
    def build(version: Version, arch: str, stage: pathlib.Path, out: pathlib.Path) -> list[str]
        Compile the staged tree (cwd = stage; `stage` is the same path for every version of the
        bug, so `.loc` paths are equal) to PTX at `out`. Run every compile through
        corpus.build_bugs.heavy(cmd) (a heavy.sh slot + a capped.sh memory cap). Return the
        command (as run, with stage-relative paths), which goes into the meta file.

Versions. `versions[0]` is the before (the bug). Every other version is an after (a fix), each
with its own fix status. Kinds:
    'upstream'  a commit of `repo` (`sha`)
    'patch'     `base` (another version's name) + `patch` (a file in corpus/bugs/patches/)
    'compiler'  the same user source as `base`, built with another compiler (`compiler`, e.g.
                'tilelang==0.1.15', 'triton==3.5.0'); fetch() is called with the base version

Sites. A site is the bug: the accesses (sources) and the async op (sink) that the fix orders, and
the hand-off between them (release). Each matcher selects instructions; an instruction matches
when it satisfies every non-empty part: `ops` (an opcode prefix, e.g. 'st.shared', 'stmatrix',
'cp.async.bulk.tensor', 'wgmma.mma_async') and `locs` (it has a `.loc` frame, at any inlining
depth, whose path ends with `Loc.path` and whose line is in `Loc.lines`). Lines differ between
versions, so each matcher is given per version name. `entry` (a substring of the `.entry` name)
selects the kernel; None means every entry of the file.

Cells (scored by fencecut/fixdiff.py, per site, version and reading; 'U' = flagged at the site,
'c' = clean there), counting CTA-scope findings only:
    relaxed, issuer   some finding of that reading whose target matches `sink` and some of whose
                      sources match `source`
    strict            the same, with the target matched against `release` for kind 'handoff'
                      (a Strict finding's target is the hand-off) and against `sink` for kind
                      'same-thread'; an 'unfixable' finding (a cp.async source observed through
                      an mbarrier) is a property of its source and matches on its sources alone,
                      since its target is one representative sink; the finding's class is ignored
    defensive         'U' if strict or issuer is 'U'
A site with expected class 'out-of-model' is scored on cluster-scope findings instead.

Prediction. `predicted[site][version][reading]` for the four readings. `changed` lists the
findings expected to appear or disappear between the before and an after, outside the site
cells (for example Issuer findings that appear after a writer-side fix). `fix_satisfies[version]`
lists the readings in which that version's placement should make the site clean (fix acceptance).
`violates` is the ground truth: the readings in which the before is a bug at its sites, decided
from the memory model; it is the denominator of recall, so a predicted miss still counts as a miss.
All of these come from the source, the patch and the checker run on the bug's PTX model
(`tests/bugmodels/<id>.<version>.ptx`), never from the bug's real PTX (D2).
"""
from __future__ import annotations

from dataclasses import dataclass, field

READINGS = ("relaxed", "strict", "issuer", "defensive")
CELL = ("U", "c")
TIERS = ("A", "B", "C")
SPLITS = ("dev", "held-out")
KINDS = ("kernel", "compiler")
CLASSES = ("tier1", "strict-only", "issuer-only", "out-of-model")
VERSION_KINDS = ("upstream", "patch", "compiler")
FIX_STATUS = ("bug", "merged", "open-pr", "first-commit", "hand")
STATUS = ("planned", "noted", "built", "not-built", "not-attempted")
PROVENANCE = ("upstream", "probe-checked", "own-kernel")   # held-out reporting groups (prereg)


@dataclass(frozen=True)
class Loc:
    path: str                       # suffix of the frame's path, e.g. 'mx_kernels/mx_block_rearrange_2d_M_groups.cu'
    lines: tuple[int, ...]          # 1-based lines of that file


@dataclass(frozen=True)
class Matcher:
    ops: tuple[str, ...] = ()       # opcode prefixes (any)
    locs: tuple[Loc, ...] = ()      # frame locations (any frame, any loc)


@dataclass(frozen=True)
class Site:
    name: str
    source: dict[str, Matcher]      # version name -> matcher
    sink: dict[str, Matcher]
    release: dict[str, Matcher] = field(default_factory=dict)   # needed for the Strict cell
    entry: str | None = None        # substring of the .entry name; None = every entry
    expected_class: str = "tier1"   # one of CLASSES
    note: str = ""


@dataclass(frozen=True)
class Version:
    name: str                       # 'before', 'after', 'after_first', ...
    kind: str                       # one of VERSION_KINDS
    fix_status: str                 # one of FIX_STATUS ('bug' for versions[0])
    repo: str | None = None         # 'pytorch/ao'
    sha: str | None = None          # full 40-hex sha for 'upstream'
    base: str | None = None         # 'patch' / 'compiler': the version it starts from
    patch: str | None = None        # 'patch': file name in corpus/bugs/patches/
    compiler: str | None = None     # 'compiler' (and the base's compiler when relevant): 'tilelang==0.1.15'
    note: str = ""


@dataclass(frozen=True)
class Change:
    """A finding expected to appear (in `version`) or disappear (from versions[0]) outside the site
    cells. Scored like a site: reading, target matcher, optional source matcher."""
    reading: str
    direction: str                  # 'appears' | 'disappears'
    version: str                    # the after version it concerns
    target: Matcher
    source: Matcher = Matcher()
    note: str = ""


@dataclass(frozen=True)
class Bug:
    id: str                         # 'h1_torchao_4278' (module name)
    title: str
    tier: str                       # one of TIERS
    split: str                      # one of SPLITS
    kind: str                       # one of KINDS
    lang: str                       # 'CUDA C++', 'CUTLASS C++', 'TileLang', 'Triton', ...
    links: tuple[str, ...]          # issue / PR / commit URLs
    shape: str                      # 'RAW st.shared -> TMA store (misplaced fence)'
    archs: tuple[str, ...]          # ('sm_90a', 'sm_100a')
    versions: tuple[Version, ...]   # versions[0] is the before
    sites: tuple[Site, ...] = ()
    predicted: dict = field(default_factory=dict)       # site -> version -> reading -> 'U' | 'c'
    changed: tuple[Change, ...] = ()
    fix_satisfies: dict = field(default_factory=dict)   # after version -> tuple of readings
    violates: tuple[str, ...] = READINGS   # ground truth: the readings under whose model the before
                                    # is buggy at its sites (from the memory model, never from the
                                    # checker). Default: all four (a missing fence). A misplaced fence
                                    # after the hand-off: ('strict', 'defensive'). Added 2026-12-06,
                                    # before the freeze: the denominator of recall.
    provenance: str = "upstream"    # one of PROVENANCE: 'upstream' (an upstream kernel never
                                    # compiled before the freeze), 'probe-checked' (a compiler bug
                                    # whose pass was shown to fire by compile + grep), 'own-kernel'
                                    # (the user kernel is ours)
    status: str = "planned"         # one of STATUS
    status_note: str = ""           # why not built / not attempted; time spent
    upstream_failure: str = ""      # what upstream reported on hardware ('' = none reported)
    note: str = ""


def check_bug(bug: Bug) -> list[str]:
    """Consistency problems of one record ([] if none). The driver and the tests call it."""
    p = []
    if bug.tier not in TIERS: p.append(f"tier {bug.tier!r}")
    if bug.split not in SPLITS: p.append(f"split {bug.split!r}")
    if bug.kind not in KINDS: p.append(f"kind {bug.kind!r}")
    if bug.status not in STATUS: p.append(f"status {bug.status!r}")
    if bug.provenance not in PROVENANCE: p.append(f"provenance {bug.provenance!r}")
    if not bug.versions:
        return p + ["no versions"]
    names = [v.name for v in bug.versions]
    if len(set(names)) != len(names): p.append("duplicate version names")
    if bug.versions[0].fix_status != "bug": p.append("versions[0] must have fix_status 'bug'")
    for v in bug.versions:
        if v.kind not in VERSION_KINDS: p.append(f"{v.name}: kind {v.kind!r}")
        if v.fix_status not in FIX_STATUS: p.append(f"{v.name}: fix_status {v.fix_status!r}")
        if v.kind == "upstream" and not (v.repo and v.sha and len(v.sha) == 40):
            p.append(f"{v.name}: upstream needs repo and a full sha")
        if v.kind in ("patch", "compiler") and v.base not in names: p.append(f"{v.name}: base {v.base!r}")
        if v.kind == "patch" and not v.patch: p.append(f"{v.name}: patch file missing")
        if v.kind == "compiler" and not v.compiler: p.append(f"{v.name}: compiler missing")
    for s in bug.sites:
        if s.expected_class not in CLASSES: p.append(f"site {s.name}: class {s.expected_class!r}")
        for part in ("source", "sink"):
            if set(getattr(s, part)) != set(names): p.append(f"site {s.name}: {part} needs every version")
        if s.release and set(s.release) != set(names): p.append(f"site {s.name}: release needs every version")
    for site, per_version in bug.predicted.items():
        if site not in {s.name for s in bug.sites}: p.append(f"predicted: unknown site {site!r}")
        for vname, cells in per_version.items():
            if vname not in names: p.append(f"predicted: unknown version {vname!r}")
            if set(cells) != set(READINGS) or set(cells.values()) - set(CELL):
                p.append(f"predicted[{site}][{vname}]: needs a U/c cell for each of {READINGS}")
    for c in bug.changed:
        if c.reading not in READINGS[:3] or c.direction not in ("appears", "disappears") or c.version not in names:
            p.append(f"changed: bad entry {c}")
    if set(bug.violates) - set(READINGS): p.append(f"violates: {bug.violates}")
    if ("strict" in bug.violates or "issuer" in bug.violates) != ("defensive" in bug.violates):
        p.append("violates: defensive must be listed exactly when strict or issuer is")
    for vname, rs in bug.fix_satisfies.items():
        if vname not in names[1:] or set(rs) - set(READINGS): p.append(f"fix_satisfies: bad entry {vname}: {rs}")
    return p

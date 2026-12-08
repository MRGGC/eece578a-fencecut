"""Render the generated part of the P8 pre-registration from the bug records, and check it later.

    .venv/bin/python eval/prereg.py render > build/bugs/prereg-records.md
    .venv/bin/python eval/prereg.py fill results/p8-prereg.md     (before the freeze only)
    .venv/bin/python eval/prereg.py verify results/p8-prereg.md

`render` prints, for every record in corpus/bugs/: the population row, the versions, the sites with
their matchers, the predicted cells, the fix's readings and the expected changes, then a sha256 table
of every file the prediction depends on (record, note, models, patches, and the scorer code).
`results/p8-prereg.md` embeds that output verbatim, so the frozen text and the code cannot drift.

`verify` re-hashes the files listed in the prereg's hash table and reports every file that changed
since the freeze (each must then be a logged deviation). It never runs the checker.
"""
from __future__ import annotations

import hashlib
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from corpus.build_bugs import load_bugs  # noqa: E402
from corpus.bugs._schema import READINGS, Matcher  # noqa: E402

# Everything a result depends on: the checker itself (plan D4: no checker change), the scorer, the
# build driver and generators, our own kernels, stubs and shims, and the model generators.
CODE_GLOBS = ("fencecut/*.py", "corpus/bugs/_schema.py", "corpus/build_bugs.py", "corpus/tilelang_gen.py",
              "corpus/triton_bugs_gen.py", "corpus/src/triton_issue7262.py", "corpus/src/bugs/**/*",
              "corpus/bugs/src/*", "eval/bugcorpus.py", "eval/prereg.py", "tests/test_bugmodels.py",
              "tests/test_fixdiff.py", "tests/bugmodels/gen/*")


def code_files() -> list[pathlib.Path]:
    out = []
    for g in CODE_GLOBS:
        out += sorted(p for p in ROOT.glob(g) if p.is_file() and "__pycache__" not in p.parts)
    return list(dict.fromkeys(out))


def sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranges(lines) -> str:
    """(3, 4, 5, 9) -> '3-5,9'"""
    out, xs = [], sorted(set(lines))
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(str(xs[i]) if i == j else f"{xs[i]}-{xs[j]}")
        i = j + 1
    return ",".join(out)


def matcher(m: Matcher) -> str:
    ops = "|".join(m.ops) if m.ops else "any op"
    locs = "; ".join(f"{l.path}:{ranges(l.lines)}" for l in m.locs)
    return f"`{ops}`" + (f" @ {locs}" if locs else "")


def cells(row: dict) -> str:
    return " / ".join(f"{r[0].upper()} {row[r]}" for r in READINGS)


def version_text(v) -> str:
    if v.kind == "upstream":
        what = f"{v.repo}@`{v.sha[:12]}`"
    elif v.kind == "patch":
        what = f"{v.base} + `{v.patch}`"
    else:
        what = f"{v.base} source, `{v.compiler}`"
    if v.compiler and v.kind == "upstream":
        what += f", `{v.compiler}`"
    return f"{v.name} ({v.kind}, {v.fix_status}): {what}"


def files_of(bug) -> list[pathlib.Path]:
    fs = [ROOT / "corpus/bugs" / f"{bug.id}.py", ROOT / "corpus/bugs/notes" / f"{bug.id}.md"]
    fs += sorted((ROOT / "tests/bugmodels").glob(f"{bug.id}.*.ptx"))
    fs += [ROOT / "corpus/bugs/patches" / v.patch for v in bug.versions if v.patch]
    return [f for f in fs if f.exists()]


def render() -> str:
    bugs = sorted((m.BUG for m in load_bugs().values()), key=lambda b: (b.tier, b.split != "held-out", b.id))
    o = ["### Population (generated)", "",
         "hw failure: a wrong output reported upstream on hardware before the fix (else none reported).", "",
         "| id | tier | set | provenance | kind | lang | archs | afters | violates | hw failure | status |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in bugs:
        afters = ", ".join(f"{v.name} ({v.fix_status})" for v in b.versions[1:])
        hw = "none" if not b.upstream_failure or b.upstream_failure.lower().startswith("none") else "yes"
        prov = "out-of-model" if any(s.expected_class == "out-of-model" for s in b.sites) else b.provenance
        o.append(f"| `{b.id}` | {b.tier} | {b.split} | {prov if b.split == 'held-out' else '-'} | {b.kind} "
                 f"| {b.lang} | {', '.join(b.archs)} | {afters} | {', '.join(r[0].upper() for r in b.violates)} "
                 f"| {hw} | {b.status} |")
    o.append("")
    for b in bugs:
        o += [f"### `{b.id}`: {b.title}", "", f"- **Shape:** {b.shape}"]
        o.append(f"- **Links:** {' '.join(b.links)}")
        o.append("- **Versions:** " + "; ".join(version_text(v) for v in b.versions))
        if b.status_note:
            o.append(f"- **Status note:** {b.status_note}")
        o.append(f"- **Upstream failure:** {b.upstream_failure or 'none reported'}")
        for s in b.sites:
            o.append(f"- **Site `{s.name}`** (class {s.expected_class}; entry {s.entry or 'any'}){': ' + s.note if s.note else ''}")
            for v in b.versions:
                part = [f"source {matcher(s.source[v.name])}"]
                if s.release:
                    part.append(f"release {matcher(s.release[v.name])}")
                part.append(f"sink {matcher(s.sink[v.name])}")
                o.append(f"  - {v.name}: " + "; ".join(part))
        o += ["", "| site | version | predicted cells (R / S / I / D) |", "|---|---|---|"]
        for site, per in b.predicted.items():
            for v in b.versions:
                if v.name in per:
                    o.append(f"| {site} | {v.name} | {cells(per[v.name])} |")
        o.append("")
        if b.fix_satisfies:
            o.append("- **Fix should satisfy:** " + "; ".join(f"{k}: {', '.join(v) or 'none'}" for k, v in b.fix_satisfies.items()))
        if b.changed:
            o.append(f"- **Expected changes ({len(b.changed)}):**")
            for c in b.changed:
                src = f" from {matcher(c.source)}" if (c.source.ops or c.source.locs) else ""
                o.append(f"  - {c.reading} {c.direction} in {c.version}: target {matcher(c.target)}{src}"
                         + (f": {c.note}" if c.note else ""))
        o.append("")
    o += ["### File hashes (generated)", "", "| file | sha256 |", "|---|---|"]
    for p in code_files() + [f for b in bugs for f in files_of(b)]:
        o.append(f"| `{p.relative_to(ROOT)}` | `{sha(p)}` |")
    return "\n".join(o) + "\n"


BEGIN, END = "<!-- BEGIN GENERATED: eval/prereg.py render -->", "<!-- END GENERATED -->"


def fill(prereg: pathlib.Path) -> int:
    """Replace the generated region of the prereg with a fresh render. Refused once it is frozen."""
    text = prereg.read_text()
    if re.search(r"^\*\*Status: FROZEN\*\*", text, re.M):
        print("refused: the prereg is frozen; changes go to Deviations")
        return 1
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    prereg.write_text(f"{head}{BEGIN}\n\n{render()}\n{END}{tail}")
    return 0


def verify(prereg: pathlib.Path) -> int:
    rows = re.findall(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|$", prereg.read_text(), re.M)
    bad = 0
    for rel, want in rows:
        p = ROOT / rel
        got = sha(p) if p.exists() else "missing"
        if got != want:
            bad += 1
            print(f"CHANGED {rel}: {got[:12]} (frozen {want[:12]})")
    print(f"{len(rows)} files checked, {bad} changed since the freeze")
    return 1 if bad else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["render"]:
        sys.stdout.write(render())
    elif sys.argv[1:2] == ["fill"] and len(sys.argv) == 3:
        sys.exit(fill(pathlib.Path(sys.argv[2])))
    elif sys.argv[1:2] == ["verify"] and len(sys.argv) == 3:
        sys.exit(verify(pathlib.Path(sys.argv[2])))
    else:
        sys.exit(__doc__)

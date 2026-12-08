"""P8, descriptive only: which of each record's predicted Changes were observed in the built PTX.

    scripts/heavy.sh scripts/capped.sh -m 6G .venv/bin/python eval/p8_changes_seen.py [ID ...] > out.md

The frozen agreement metric (results/p8-prereg.md) counts cells and *unpredicted* changed-set
items; it does not count a predicted Change that never happened. This script reports that
direction, added after the freeze (a new file; the frozen scorer, fencecut/fixdiff.py and
eval/bugcorpus.py, is unchanged). It recomputes the changed set exactly as
fixdiff._changed does (per-source keys, the same method choice) and, for every Change of the
record, says whether at least one changed item of that (reading, direction, after) hits it.
It also prints, per predicate-method pair, how many distinct names the predicate method gives
the findings' instructions (see resolution()).
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from corpus.build_bugs import OUT, load_bugs  # noqa: E402
from fencecut import fixdiff  # noqa: E402


def seen(bug, arch: str) -> list[tuple[int, object, bool]] | None:
    names = [v.name for v in bug.versions]
    files = {n: OUT / bug.id / f"{n}.{arch}.ptx" for n in names}
    if not all(p.exists() for p in files.values()):
        return None
    entries = fixdiff.bug_entries(bug)
    checked = {n: fixdiff.check_file(files[n], entries) for n in names}
    before, scopes = names[0], fixdiff._scopes(bug)
    hit = [False] * len(bug.changed)
    for a in names[1:]:
        method = "ordinal" if fixdiff.strip_equal(files[before], files[a]) else "predicate"
        gb, ga = fixdiff._groups(checked[before], method, scopes), fixdiff._groups(checked[a], method, scopes)
        for head in set(gb) | set(ga):
            sb, sa = gb.get(head, {}), ga.get(head, {})
            for direction, members in (("disappears", [m for n, ms in sb.items() if n not in sa for m in ms]),
                                       ("appears", [m for n, ms in sa.items() if n not in sb for m in ms])):
                if not members:
                    continue
                by_finding: dict = {}
                for ef, i, s in members:
                    by_finding.setdefault((id(ef), i), (ef, i, []))[2].append(s)
                reading = head[1]
                for k, c in enumerate(bug.changed):
                    if hit[k] or c.reading != reading or c.direction != direction or c.version != a:
                        continue
                    if any(fixdiff._change_hits(c, ef, ef.findings[i], ss) for ef, i, ss in by_finding.values()):
                        hit[k] = True
    return [(k, c, hit[k]) for k, c in enumerate(bug.changed)]


def resolution(bug, arch: str) -> list[tuple[str, str, int, int]]:
    """Per predicate-method after: (after, entry, finding instructions, distinct predicate names) in
    the before. The predicate method names an instruction by its outermost user frame
    (fixdiff.user_frame_key); when a kernel is wrapped (FA3's enable_sm90, a Triton kernel's def
    line) every instruction can share one name, and the changed set then sees only whole finding
    heads appear or disappear."""
    names = [v.name for v in bug.versions]
    files = {n: OUT / bug.id / f"{n}.{arch}.ptx" for n in names}
    if not all(p.exists() for p in files.values()):
        return []
    pred = [a for a in names[1:] if not fixdiff.strip_equal(files[names[0]], files[a])]
    if not pred:
        return []
    ff = fixdiff.check_file(files[names[0]], fixdiff.bug_entries(bug))
    out = []
    for ef in ff.entries.values():
        ins = set()
        for f in ef.findings:
            ins |= {f.target, *f.sources} | ({f.via} if f.via is not None else set())
        out.append((",".join(pred), ef.name, len(ins), len({fixdiff.user_frame_key(ef, k) for k in ins})))
    return out


def main(ids: list[str]) -> int:
    bugs = [m.BUG for m in load_bugs(ids or None).values()]
    print("### Predicate-method name resolution (before; findings' instructions vs distinct names)\n")
    print("| bug | arch | afters | entry | instructions | names |")
    print("|---|---|---|---|---|---|")
    for bug in sorted(bugs, key=lambda b: b.id):
        for arch in bug.archs:
            for afters, entry, n_ins, n_names in resolution(bug, arch):
                print(f"| {bug.id} | {arch} | {afters} | `{entry[-40:]}` | {n_ins} | {n_names} |")
    print("\n### Predicted Changes observed\n")
    print("| bug | arch | # | reading | direction | after | observed | note |")
    print("|---|---|---|---|---|---|---|---|")
    totals = [0, 0]
    for bug in sorted(bugs, key=lambda b: b.id):
        for arch in bug.archs:
            rows = seen(bug, arch)
            if rows is None:
                continue
            for k, c, ok in rows:
                totals[0] += ok
                totals[1] += 1
                note = (c.note or "").replace("|", "/")[:110]
                print(f"| {bug.id} | {arch} | {k} | {c.reading} | {c.direction} | {c.version} | "
                      f"{'yes' if ok else '**no**'} | {note} |")
    print(f"\nPredicted Changes observed: {totals[0]}/{totals[1]} (bug x arch x Change)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

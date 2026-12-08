"""Profile JSON records for P7 (the schema frozen in fencecut/profkeys.py, version 1).

Stdlib only: this file is copied next to each P7 worker (Figure 2, TileLang, our CUTLASS GEMMs) and
imported there as `profjson`. One record = one instrumented file x one shape x one GPU:

    {"version": 1, "map_sha256": <sha256 of the MAP.json bytes>, "file": <as in MAP>,
     "arch": "sm_90a", "gpu": <device name>, "gpu_uuid": <uuid>,
     "shape": {"name": ..., "args": {...}}, "tiles": <output tiles of one launch>,
     "launches": <launches read>, "counts": [<slot 0>, ...],   # the first launch
     "varying": [<slot>, ...],                                   # slots that differed between launches
     "check": {"ok": true, ...}}                                 # the kernel's own output check

Extra keys a harness adds ("harness", provenance) are allowed; profkeys.Profile reads only the above.
Files are written as <root>/p7-profiles/<suite>/<name>.<arch>/<gpu label>.<shape name>.json, the layout
of results/p7-profiles/ (plan "Interfaces"), so collecting a job's output is a copy. A part may
write under another top directory by setting ROOT before the worker runs (the P7 follow-up,
results/p7-prereg.md Deviation 5: "p7-fu", hw/p7/fu_gemm_run.py), so that its profiles can never
be mistaken for round-1 ones.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

VERSION = 1
REQUIRED = ("version", "map_sha256", "file", "arch", "gpu", "gpu_uuid", "shape", "tiles", "launches",
            "counts", "varying", "check")
SHAPE_NAME = re.compile(r"^[A-Za-z0-9_.x+-]+$")
ROOT = "p7-profiles"          # the top directory of rel_path (module docstring)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def varying_slots(launches: list[list[int]]) -> list[int]:
    """Slots whose count differs between any two launches (compared with the first)."""
    if not launches:
        return []
    first = launches[0]
    for other in launches[1:]:
        if len(other) != len(first):
            raise ValueError(f"launches read {len(first)} and {len(other)} slots")
    return [i for i in range(len(first)) if any(other[i] != first[i] for other in launches[1:])]


def record(*, map_sha256: str, file: str, arch: str, gpu: str, gpu_uuid: str, shape_name: str,
           shape_args: dict, tiles: int, launches: list[list[int]], check: dict, harness: dict | None = None) -> dict:
    """A profile record from the counts of every launch (each zeroed before, read after)."""
    if not launches:
        raise ValueError("no launch was read")
    rec = {"version": VERSION, "map_sha256": map_sha256, "file": file, "arch": arch, "gpu": gpu,
           "gpu_uuid": gpu_uuid, "shape": {"name": shape_name, "args": shape_args}, "tiles": int(tiles),
           "launches": len(launches), "counts": [int(x) for x in launches[0]],
           "varying": varying_slots(launches), "check": check}
    if harness:
        rec["harness"] = harness
    return rec


def complete(partial: dict, **fields) -> dict:
    """A record written by a host program (our GEMM driver: tiles, launches, counts, varying, check,
    shape) with the fields only the worker knows filled in (map_sha256, file, arch, gpu, gpu_uuid)."""
    rec = {"version": VERSION}
    rec.update(partial)
    rec.update(fields)
    return {k: rec[k] for k in REQUIRED if k in rec} | {k: v for k, v in rec.items() if k not in REQUIRED}


def validate(rec: dict, capacity: int | None = None, counters: int | None = None) -> list[str]:
    """Problems with a record (empty = well formed). With `capacity` (the MAP's slots), the counts
    must have exactly that many slots; with `counters` (the MAP's counter count), every slot past the
    last counter must be zero (nothing else writes the array)."""
    bad = [f"missing {k}" for k in REQUIRED if k not in rec]
    if bad:
        return bad
    if rec["version"] != VERSION:
        bad.append(f"version {rec['version']}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(rec["map_sha256"])):
        bad.append("map_sha256 is not a sha256")
    if not re.fullmatch(r"sm_\d+a?", str(rec["arch"])):
        bad.append(f"arch {rec['arch']!r}")
    name = rec["shape"].get("name") if isinstance(rec["shape"], dict) else None
    if not name or not SHAPE_NAME.match(name) or not isinstance(rec["shape"].get("args"), dict):
        bad.append(f"shape {rec['shape']!r}")
    if not isinstance(rec["tiles"], int) or rec["tiles"] < 1:
        bad.append(f"tiles {rec['tiles']!r}")
    if not isinstance(rec["launches"], int) or rec["launches"] < 1:
        bad.append(f"launches {rec['launches']!r}")
    counts = rec["counts"]
    if not isinstance(counts, list) or not all(isinstance(c, int) and c >= 0 for c in counts):
        bad.append("counts are not a list of non-negative ints")
        return bad
    if capacity is not None and len(counts) != capacity:
        bad.append(f"{len(counts)} slots, the map has {capacity}")
    if counters is not None and any(counts[counters:]):
        bad.append(f"slots past the {counters} counters are not zero")
    if not all(isinstance(i, int) and 0 <= i < len(counts) for i in rec["varying"]):
        bad.append("varying slots out of range")
    if not isinstance(rec["check"], dict) or "ok" not in rec["check"]:
        bad.append("check has no 'ok'")
    return bad


def rel_path(suite: str, name_arch: str, gpu_label: str, shape_name: str) -> str:
    """<ROOT>/<suite>/<name>.<arch>/<gpu>.<shape>.json (ROOT = "p7-profiles" unless a part sets it)"""
    if not SHAPE_NAME.match(shape_name):
        raise ValueError(f"bad shape name {shape_name!r}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", ROOT):
        raise ValueError(f"bad profile root {ROOT!r}")
    return f"{ROOT}/{suite}/{name_arch}/{gpu_label}.{shape_name}.json"


def write(out_root, rel: str, rec: dict) -> str:
    path = os.path.join(str(out_root), rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
    os.replace(path + ".tmp", path)
    return path


def load_map(path) -> dict:
    """{"sha256", "file", "capacity", "counters" (highest slot + 1), "symbol", "entries"} of a
    MAP.json, from its bytes."""
    with open(path, "rb") as f:
        data = f.read()
    raw = json.loads(data)
    return {"sha256": sha256_bytes(data), "file": raw["file"], "capacity": int(raw["capacity"]),
            "counters": max((int(c["i"]) for c in raw["counters"]), default=-1) + 1, "symbol": raw.get("symbol", "__fencecut_prof"),
            "entries": sorted(raw.get("entries", {}))}

#!/usr/bin/env python3
"""Run the Figure-2 kernel (corpus/src/fig2.cu) with each fence placement and check its output.

    python3 runner/fig2.py make build/jobs/fig2     # laptop: assemble the cubins, write the bundle
    python3 fig2.py                                 # worker, inside the bundle: writes out/fig2.json
    python3 run.py --out OUT [--dry]                # P7 part worker (hw/p7/build.py copies this file
                                                    # as run.py next to plan.json): profiles, variants

Every CTA writes, for every iteration, Q followed by its K tile, with every 8th word of K set to
-1 on the rare iterations. The check compares the whole output with that expectation.

The number of iterations and the rare iterations are kernel arguments (`iterations`, `rare[]`), so
one cubin runs every shape. The old mode keeps today's pattern (64 iterations, `it % 16 == 5`). P7
(personal/p7-plan.md, Part 3) uses `rare_pattern(n, k)`: k rare iterations of n scattered with a
fixed seed, so that each of the four unrolled copies of the loop body on sm_100a (and its remainder
copy, which runs the last n % 4 iterations) sees rare and common iterations; `it % 16 == 5` puts
every rare iteration in the same copy.

P7 part (plan.json, written by hw/p7/build.py; every file's sha256 is in part.json, checked first):
  "profiles": instrumented cubins (a `__fencecut_prof` u64 array, one slot per counter, see
      fencecut/profkeys.py) with their MAP.json. Per shape: `launches` launches, each with the counter
      array zeroed before (cuModuleGetGlobal_v2 + cuMemsetD8_v2) and read after, and the output
      prefilled with 0xA5 bytes and checked word for word (the behaviour gate). Writes one profile
      JSON per shape, OUT/p7-profiles/synthetic/<file stem>/<gpu>.<shape>.json, tiles = CTAs x
      iterations, counts = the first launch, varying = slots that differed between launches.
  "variants": plain cubins run at the plan's shapes and checked word for word. `expect_exact`
      false marks a control whose wrong words are a finding, not a failure (fig2_none: its proxy
      fences are missing). Round 2 (plan Part 6) ships placed outputs here (bit-exact) and an
      at-fences instrumented placement under "profiles" (measured fence counts).
Writes OUT/<name>.json = {"ok", "cases", "profiles", "gpu_uuid", ...}; exit 0 even when a case fails.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import time
from array import array

CTAS = 64
ITERATIONS = 64
THREADS = 128
Q_WORDS = K_WORDS = 1024
RARE = [1 if it % 16 == 5 else 0 for it in range(ITERATIONS)]
PLACEMENTS = ["none", "guide", "issuer", "mincut"]

UNROLL = 4                 # sm_100a unrolls the loop 4x, plus a remainder loop for the last n % 4
PATTERN_SEED = 578         # the fixed seed of rare_pattern (P7)
SENTINEL = 0xA5            # output prefill byte: 0xA5A5A5A5 is no expected word (see check_sentinel)
SYMBOL = "__fencecut_prof"


# ------------------------------------------------------------------ shapes

def shape_name(iterations: int, rare: int) -> str:
    return f"it{iterations}_rare{rare}"


def _covers(flags: list[int], unroll: int) -> bool:
    """Every unrolled copy sees a rare and a common iteration, as far as the counts allow: each
    residue class (mod unroll) of the main loop (the first n - n % unroll iterations) holds a rare
    iteration when k >= unroll and a common one when n - k >= unroll; the remainder iterations (the
    last n % unroll) hold a rare one when k > unroll and a common one when n - k > unroll."""
    n, k = len(flags), sum(flags)
    main = n - n % unroll if n >= unroll else 0
    for r in range(unroll):
        cls = [flags[i] for i in range(r, main, unroll)]
        if not cls:
            continue
        if k >= unroll and not any(cls):
            return False
        if n - k >= unroll and all(cls):
            return False
    rem = flags[main:]
    if rem and k > unroll and not any(rem):
        return False
    if rem and n - k > unroll and all(rem):
        return False
    return True


def rare_pattern(iterations: int, k: int, seed: int = PATTERN_SEED, unroll: int = UNROLL) -> list[int]:
    """0/1 flags, k of them 1, scattered with a fixed seed: the first of
    random.Random(f"fig2:{seed}:{iterations}:{k}:{attempt}").sample(range(iterations), k) for
    attempt = 0, 1, ... that covers every unrolled copy (_covers). The worker never regenerates a
    pattern: plan.json and every profile record carry the rare iterations explicitly."""
    if not 0 <= k <= iterations:
        raise ValueError(f"k = {k} rare iterations of {iterations}")
    for attempt in range(1000):
        rng = random.Random(f"fig2:{seed}:{iterations}:{k}:{attempt}")
        rare = set(rng.sample(range(iterations), k))
        flags = [1 if it in rare else 0 for it in range(iterations)]
        if _covers(flags, unroll):
            return flags
    raise RuntimeError(f"no covering pattern for k = {k} of {iterations}")


def p7_shapes() -> list[dict]:
    """The P7 profile shapes (plan Part 3): k in {0, 4, 16, 24, 32, 48, 64} rare of 64 iterations, and
    32 of 63 (63 = 4 x 15 + 3 runs sm_100a's remainder copy)."""
    out = []
    for n, k in [(64, k) for k in (0, 4, 16, 24, 32, 48, 64)] + [(63, 32)]:
        flags = rare_pattern(n, k)
        out.append({"name": shape_name(n, k), "iterations": n, "rare": k,
                    "rare_iterations": [i for i, f in enumerate(flags) if f], "pattern_seed": PATTERN_SEED})
    return out


def flags_of(shape: dict) -> list[int]:
    rare = set(shape["rare_iterations"])
    if len(rare) != shape["rare"] or not all(0 <= i < shape["iterations"] for i in rare):
        raise ValueError(f"bad shape {shape}")
    return [1 if it in rare else 0 for it in range(shape["iterations"])]


# ------------------------------------------------------------------ inputs and expectation

def inputs(iterations: int = ITERATIONS) -> tuple[array, array]:
    q = array("i", ((cta << 16) | i for cta in range(CTAS) for i in range(Q_WORDS)))
    k = array("i", (-(((cta * iterations + it) << 12) | i) - 2
                    for cta in range(CTAS) for it in range(iterations) for i in range(K_WORDS)))
    return q, k


def expected(q: array, k: array, rare: list[int] | None = None) -> array:
    rare = RARE if rare is None else rare
    iterations = len(rare)
    out = array("i")
    for cta in range(CTAS):
        for it in range(iterations):
            out.extend(q[cta * Q_WORDS:(cta + 1) * Q_WORDS])
            start = (cta * iterations + it) * K_WORDS
            tile = k[start:start + K_WORDS]
            if rare[it]:
                for i in range(0, K_WORDS, 8):
                    tile[i] = -1
            out.extend(tile)
    return out


def check_sentinel() -> bool:
    """No expected word equals the sentinel word: Q words are >= 0; K words are -(x) - 2 with
    x = (tile << 12) | i, so the sentinel would need tile = 0x5A5A5 > CTAS x iterations."""
    w = int.from_bytes(bytes([SENTINEL]) * 4, "little", signed=True)
    x = -w - 2
    return w < 0 and (x >> 12) >= CTAS * 1024 and w != -1


def wrong_words(got: array, want: array) -> int:
    if got == want:
        return 0
    return sum(1 for a, b in zip(got, want) if a != b) + abs(len(got) - len(want))


# ------------------------------------------------------------------ the old mode (4 placements)

def make(dest: pathlib.Path) -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    (dest / "runner").mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, dest / "fig2.py")
    shutil.copy(root / "runner" / "cuda.py", dest / "runner" / "cuda.py")
    (dest / "runner" / "__init__.py").write_text("")
    for placement in PLACEMENTS:
        for arch in ("sm_90a", "sm_100a"):
            ptx = root / "corpus" / "out" / "synthetic" / f"fig2_{placement}.{arch}.ptx"
            subprocess.run(["ptxas", f"-arch={arch}", "-m64", "--generate-line-info",
                            "-o", str(dest / f"fig2_{placement}.{arch}.cubin"), str(ptx)], check=True)
    print(f"bundle written to {dest}")


def run_once(gpu, cubin: bytes, q: array, k: array, want: array, rare: list[int] | None = None) -> dict:
    res = run_shape(gpu, cubin, q, k, want, RARE if rare is None else rare, launches=1)
    return {"wrong_words": res["wrong_words"][0], "launch_s": res["launch_s"][0]}


def run() -> None:
    from runner.cuda import Cuda

    gpu = Cuda()
    major, minor = gpu.compute_capability()
    arch = f"sm_{major}{minor}a"
    q, k = inputs()
    want = expected(q, k)
    report = {"gpu": gpu.name(), "arch": arch, "ctas": CTAS, "iterations": ITERATIONS,
              "rare_iterations": sum(RARE), "results": {}}
    for placement in PLACEMENTS:
        cubin = pathlib.Path(f"fig2_{placement}.{arch}.cubin")
        try:
            report["results"][placement] = run_once(gpu, cubin.read_bytes(), q, k, want)
        except Exception as err:     # keep going: report every placement
            report["results"][placement] = {"error": str(err)}
    report["ok"] = all(r.get("wrong_words") == 0 for r in report["results"].values())
    pathlib.Path("out").mkdir(exist_ok=True)
    pathlib.Path("out/fig2.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


# ------------------------------------------------------------------ launches with counters

def counter_array(gpu, module, symbol: str = SYMBOL) -> tuple[ctypes.c_uint64, int]:
    """(device pointer, bytes) of the module's counter array."""
    ptr, size = ctypes.c_uint64(), ctypes.c_size_t()
    gpu.check(gpu.lib.cuModuleGetGlobal_v2(ctypes.byref(ptr), ctypes.byref(size), module, symbol.encode()))
    return ptr, size.value


def run_shape(gpu, cubin: bytes, q: array, k: array, want: array, rare: list[int], launches: int,
              symbol: str | None = None) -> dict:
    """Load the cubin once and launch it `launches` times at this shape. Before each launch the
    output is prefilled with the sentinel and, with `symbol`, the counter array is zeroed; after it,
    the output is compared with `want` and the counters are read."""
    from ctypes import c_int

    iterations = len(rare)
    module = gpu.load(cubin)
    out = {"wrong_words": [], "launch_s": [], "counts": [], "counter_bytes": None}
    device = {}
    try:
        kernel = gpu.kernel(module, "fig2")
        prof = None
        if symbol is not None:
            prof = counter_array(gpu, module, symbol)
            out["counter_bytes"] = prof[1]
        host = {"q": q, "k": k, "rare": array("i", rare)}
        buffers = {name: (ctypes.c_int32 * len(data)).from_buffer(data) for name, data in host.items()}
        out_host = (ctypes.c_int32 * len(want))()
        device = {name: gpu.alloc(ctypes.sizeof(buf)) for name, buf in buffers.items()}
        device["out"] = gpu.alloc(ctypes.sizeof(out_host))
        for name, buf in buffers.items():
            gpu.to_device(device[name], buf)
        for _ in range(launches):
            gpu.check(gpu.lib.cuMemsetD8_v2(device["out"], ctypes.c_ubyte(SENTINEL), ctypes.c_size_t(ctypes.sizeof(out_host))))
            if prof is not None:
                gpu.check(gpu.lib.cuMemsetD8_v2(prof[0], ctypes.c_ubyte(0), ctypes.c_size_t(prof[1])))
            start = time.perf_counter()
            gpu.launch(kernel, CTAS, THREADS, [device["q"], device["k"], device["out"], device["rare"], c_int(iterations)])
            out["launch_s"].append(round(time.perf_counter() - start, 6))
            gpu.from_device(out_host, device["out"])
            out["wrong_words"].append(wrong_words(array("i", bytes(out_host)), want))
            if prof is not None:
                counts = (ctypes.c_uint64 * (prof[1] // 8))()
                gpu.from_device(counts, prof[0])
                out["counts"].append([int(x) for x in counts])
    finally:
        for ptr in device.values():
            gpu.free(ptr)
        gpu.unload(module)
    return out


def device_info(gpu) -> dict:
    info = {"name": gpu.name(), "cc": list(gpu.compute_capability())}
    try:
        buf = (ctypes.c_ubyte * 16)()
        f = getattr(gpu.lib, "cuDeviceGetUuid_v2", None) or gpu.lib.cuDeviceGetUuid
        gpu.check(f(buf, gpu.device))
        u = bytes(buf).hex()
        info["uuid"] = f"GPU-{u[0:8]}-{u[8:12]}-{u[12:16]}-{u[16:20]}-{u[20:32]}"
    except Exception as e:  # noqa: BLE001
        info["uuid"] = None
        info["uuid_error"] = repr(e)
    return info


# ------------------------------------------------------------------ the P7 part worker

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_files(base: pathlib.Path) -> list[str]:
    try:
        part = json.loads((base / "part.json").read_text())
    except (OSError, ValueError) as e:
        return [f"part.json: {e}"]
    bad = [f"{rel}: {'missing' if not (base / rel).is_file() else 'sha256 differs'}"
           for rel, h in sorted(part.get("files", {}).items())
           if not (base / rel).is_file() or sha256_file(base / rel) != h]
    return bad + ([] if part.get("files") else ["part.json lists no files"])


def check_plan(base: pathlib.Path, plan: dict) -> list[str]:
    """Plan problems: shapes, the sha256 of each map against the plan, unknown keys."""
    import profjson
    bad = []
    for p in plan.get("profiles", []):
        try:
            m = profjson.load_map(base / p["map"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            bad.append(f"{p['map']}: unreadable ({e!r})")
            continue
        if m["sha256"] != p["map_sha256"]:
            bad.append(f"{p['map']}: sha256 {m['sha256'][:12]} != plan {p['map_sha256'][:12]}")
        if m["file"] != p["file"]:
            bad.append(f"{p['map']}: file {m['file']} != plan {p['file']}")
        if m["counters"] > m["capacity"]:
            bad.append(f"{p['map']}: {m['counters']} counters > capacity {m['capacity']}")
    for group in plan.get("profiles", []) + plan.get("variants", []):
        for s in group["shapes"]:
            try:
                flags_of(s)
            except ValueError as e:
                bad.append(str(e))
    return bad


def part_main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true", help="files, plan, maps, one expectation; no launch")
    args = ap.parse_args(argv)
    base = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(base))
    import profjson
    t0 = time.time()
    plan = json.loads((base / "plan.json").read_text())
    name = plan["name"]
    out_dir = pathlib.Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {"name": name, "ok": False, "dry": args.dry, "cases": [], "profiles": [], "gpu_uuid": None,
                 "arch": plan["arch"], "gpu_label": plan["gpu"]}

    def write() -> None:
        res["elapsed_s"] = round(time.time() - t0, 2)
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")

    bad = verify_files(base) + check_plan(base, plan)
    res["files_ok"] = not bad
    if bad:
        res["error"] = f"refused: {bad[:5]}"
        write()
        print(json.dumps({"ok": False, "error": res["error"]}))
        return 1
    if not check_sentinel():
        res["error"] = "the sentinel word is an expected word"
        write()
        return 1
    if args.dry:
        t = time.time()
        s = (plan.get("profiles") or plan.get("variants"))[0]["shapes"][0]
        q, k = inputs(s["iterations"])
        want = expected(q, k, flags_of(s))
        res["dry_expectation"] = {"shape": s["name"], "words": len(want), "seconds": round(time.time() - t, 2)}
        try:
            from runner.cuda import Cuda
            gpu = Cuda()
            res["device"] = device_info(gpu)
            try:
                p = (plan.get("profiles") or plan.get("variants"))[0]
                gpu.unload(gpu.load((base / p["cubin"]).read_bytes()))
                res["dry_load"] = "ok"
            except Exception as e:  # noqa: BLE001  (an sm_90a cubin does not load on the laptop)
                res["dry_load"] = repr(e)
        except Exception as e:  # noqa: BLE001
            res["device"] = {"error": repr(e)}
        res["ok"] = True
        write()
        print(json.dumps({k: res[k] for k in ("name", "ok", "dry_expectation", "files_ok")}))
        return 0

    from runner.cuda import Cuda
    gpu = Cuda()
    dev = device_info(gpu)
    res["device"], res["gpu_uuid"] = dev, dev.get("uuid")
    arch = "sm_%d%da" % tuple(dev["cc"])
    if arch != plan["arch"]:
        res["error"] = f"wrong GPU: {dev['name']} is {arch}, the part needs {plan['arch']}"
        write()
        return 1
    launches = int(plan.get("launches", 2))
    budget = float(plan.get("budget_s", 80))
    cache: dict = {}

    def data_for(s: dict):
        key = (s["iterations"], tuple(s["rare_iterations"]))
        if key not in cache:
            cache.clear()
            q, k = inputs(s["iterations"])
            cache[key] = (q, k, expected(q, k, flags_of(s)))
        return cache[key]

    # shape-major: each expectation is computed once
    jobs = []
    for p in plan.get("profiles", []):
        for s in p["shapes"]:
            jobs.append((s["iterations"], tuple(s["rare_iterations"]), "profile", p, s))
    for v in plan.get("variants", []):
        for s in v["shapes"]:
            jobs.append((s["iterations"], tuple(s["rare_iterations"]), "variant", v, s))
    jobs.sort(key=lambda j: (j[0], j[1], j[2] != "profile"))
    skipped = 0
    for _, _, kind, item, s in jobs:
        if time.time() - t0 > budget:
            skipped += 1
            continue
        q, k, want = data_for(s)
        flags = flags_of(s)
        case = {"kind": kind, "label": item["label"], "shape": s["name"], "iterations": s["iterations"],
                "rare": s["rare"]}
        try:
            r = run_shape(gpu, (base / item["cubin"]).read_bytes(), q, k, want, flags,
                          launches if kind == "profile" else int(item.get("launches", 1)),
                          symbol=item.get("symbol", SYMBOL) if kind == "profile" else None)
        except Exception as e:  # noqa: BLE001
            case.update(ok=False, error=repr(e))
            res["cases"].append(case)
            write()
            continue
        case.update(wrong_words=r["wrong_words"], launch_s=r["launch_s"], exact=all(w == 0 for w in r["wrong_words"]))
        if kind == "variant":
            case["expect_exact"] = item.get("expect_exact", True)
            case["ok"] = case["exact"] or not case["expect_exact"]
        else:
            m = profjson.load_map(base / item["map"])
            check = {"ok": case["exact"], "wrong_words": r["wrong_words"], "words": len(want),
                     "kind": "exact output, word for word"}
            rec = profjson.record(
                map_sha256=item["map_sha256"], file=item["file"], arch=plan["arch"], gpu=dev["name"],
                gpu_uuid=dev.get("uuid"), shape_name=s["name"],
                shape_args={"ctas": CTAS, "threads": THREADS, "iterations": s["iterations"], "rare": s["rare"],
                            "rare_iterations": s["rare_iterations"], "pattern_seed": s.get("pattern_seed")},
                tiles=CTAS * s["iterations"], launches=r["counts"], check=check,
                harness={"runner": "runner/fig2.py", "part": name, "label": item["label"],
                         "counter_bytes": r["counter_bytes"]})
            problems = profjson.validate(rec, capacity=m["capacity"], counters=m["counters"])
            rel = profjson.rel_path(item.get("suite", "synthetic"), item["name_arch"], plan["gpu"], s["name"])
            profjson.write(out_dir, rel, rec)
            case.update(profile=rel, varying=rec["varying"], problems=problems,
                        ok=case["exact"] and not problems)
            res["profiles"].append(rel)
        res["cases"].append(case)
        write()
    res["skipped_budget"] = skipped
    res["ok"] = bool(res["cases"]) and skipped == 0 and all(c.get("ok") for c in res["cases"])
    res["summary"] = {"cases": len(res["cases"]), "failed": sum(not c.get("ok") for c in res["cases"]),
                      "profiles": len(res["profiles"]), "skipped_budget": skipped,
                      "controls_wrong": sum(1 for c in res["cases"] if c["kind"] == "variant" and not c.get("exact"))}
    write()
    print(json.dumps({"name": name, "ok": res["ok"], **res["summary"]}))
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["make"]:
        make(pathlib.Path(sys.argv[2]))
    elif "--out" in sys.argv[1:]:
        sys.exit(part_main(sys.argv[1:]))
    else:
        run()

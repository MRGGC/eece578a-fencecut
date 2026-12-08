#!/usr/bin/env python3
"""P7, Triton part: run Triton's kernels, fencecut's variants of them and their profiling builds.

Stdlib only plus libcuda through ctypes (trdrv.py next to this file). Run from the part dir:

    python3 run.py --out OUT          # on the GPU worker: OUT/<part name>.json (+ OUT/p7_profiles/...)
    python3 run.py --out OUT --dry    # anywhere: everything but the Triton launches (file hashes,
                                      # layout and cubin parameter checks, plans, tensor-map encode,
                                      # parameter packing, the echo kernel if a GPU is there, module
                                      # loads, inputs and references, timed)

Files: part.json (sha256 of every file, checked first), manifest.json (kernels, shapes, seeds,
variants and profiling builds), cubin/*.cubin, maps/*.MAP.json, trdrv.py, trlayout.py, trspec.py,
trref.py.

Per kernel, in this order:
  0. setup: the PTX `.entry` parameter list (manifest) against Triton's signature expansion, and
     every cubin's own parameter table (EIATTR_KPARAM_INFO) against it (trlayout); then an echo
     kernel with the same parameter list, JIT-compiled by the driver, returns the parameter bytes of
     a real launch (real tensor maps and pointers), which must equal the packed bytes;
  1. originals: at every shape, for the check seeds, Triton's original is launched twice per seed:
     both outputs must be equal, pass the sampled reference and leave no 0xFF sentinel. A kernel
     whose original fails is reported and skipped (no profile, no variants);
  2. profile (if the part has the kernel's profiling build): at every shape, launches with the
     profile seeds; before each the counter array (__fencecut_prof, cuModuleGetGlobal) is zeroed,
     after it read. Behaviour gate: every launch passes the reference and sentinel checks (and its
     output is compared bitwise with the original's for the same seed: recorded). One profile JSON
     per shape (fencecut/profkeys.py schema) goes to OUT/p7_profiles/triton/<kernel>/<gpu>.<shape>.json
     (<gpu>.<shape>.REJECTED.json when the behaviour gate fails);
  3. instrumented builds (if the kernel has "instrumented": {label: spec}; the P7 follow-up,
     results/p7-prereg.md Deviation 5): any number of counter builds (a profiling copy or an
     at-fences build, each with its own MAP.json), each at its own subset of the kernel's shapes
     (spec "shapes", names), with the profile seeds, exactly as step 2. With spec "require_bitwise"
     the behaviour gate also needs every launch's output bitwise equal to the original's for the
     same seed. Profiles go to OUT/<manifest "profile_root">/triton/<spec "name_arch">/<gpu>.<shape>.json
     (profile_root default "p7_profiles", the round-1 layout);
  4. bit-exact (if the part has variants): the P6 protocol at every shape and seed: `rounds` rounds
     of original, original, then the variants rotated by the round; every output prefilled with
     0xFF, compared bitwise with the seed's first original output, and each variant's first output
     of a seed checked against the reference.

Exit status: 0 when the run finished, whatever the outputs ("ok" in the result); 2 on a harness error.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import statistics
import struct
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trdrv  # noqa: E402
import trlayout  # noqa: E402
import trref  # noqa: E402
import trspec  # noqa: E402

FAULTS = (700, 701, 702, 713, 714, 715, 716, 717, 718, 719, 720)


class Fatal(Exception):
    pass


# ------------------------------------------------------------------ files

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_files(base: str) -> list[str]:
    """Problems with the part's files against part.json (empty = all present and intact)."""
    try:
        with open(os.path.join(base, "part.json")) as f:
            part = json.load(f)
    except (OSError, ValueError) as e:
        return [f"part.json: {e}"]
    bad = []
    for relpath, want in sorted(part.get("files", {}).items()):
        path = os.path.join(base, relpath)
        if not os.path.isfile(path):
            bad.append(f"{relpath}: missing")
        elif sha256_file(path) != want:
            bad.append(f"{relpath}: sha256 differs from part.json")
    if not part.get("files"):
        bad.append("part.json lists no files")
    return bad


def launch_order(variants: list[str], r: int) -> list[str]:
    """Round r: the original twice, then the other variants rotated by r (the P6 protocol)."""
    others = [v for v in variants if v != "original"]
    k = r % len(others) if others else 0
    return ["original", "original"] + others[k:] + others[:k]


def diff_summary(out: bytes, golden: bytes, chunk: int = 4096, limit: int = 8) -> dict:
    """Where an output differs from the golden (bytes; elements are not decoded)."""
    chunks, first = 0, []
    for c in range(0, max(len(out), len(golden)), chunk):
        if out[c:c + chunk] != golden[c:c + chunk]:
            chunks += 1
            if len(first) < limit:
                a, b = out[c:c + chunk], golden[c:c + chunk]
                i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                first.append(c + i)
    return {"differing_chunks": chunks, "first_differing_bytes": first}


# ------------------------------------------------------------------ one kernel

class Kernel:
    """The kernel's parameter layout, loaded cubins and the echo check."""

    def __init__(self, dev, name: str, entry: dict, dry: bool):
        self.dev, self.name, self.entry, self.dry = dev, name, entry, dry
        self.kmeta = entry["meta"]
        self.fn_name, self.params = trlayout.parse_entry(entry["entry_header"])
        self.slots = trlayout.check_layout(self.params, self.kmeta["signature"],
                                           self.kmeta["metadata"]["tensordesc_meta"])
        self.block = 32 * self.kmeta["metadata"]["num_warps"]
        if entry.get("reqntid") not in (None, self.block):
            raise ValueError(f"{name}: .reqntid {entry['reqntid']} != 32 x num_warps = {self.block}")
        self.smem = self.kmeta["metadata"]["shared"]
        self.binaries = dict(entry["variants"])
        if entry.get("profile"):
            self.binaries["profile"] = entry["profile"]
        for label, spec in (entry.get("instrumented") or {}).items():
            if label in self.binaries:
                raise ValueError(f"{name}: instrumented build {label!r} has the name of a variant")
            known = {s["name"] for s in entry["shapes"]}
            if not spec.get("shapes") or set(spec["shapes"]) - known:
                raise ValueError(f"{name}: instrumented build {label!r} names shapes {spec.get('shapes')} "
                                 f"outside the kernel's {sorted(known)}")
            self.binaries[label] = spec
        self.tables, self.kparam_problems = {}, {}
        for v, rec in self.binaries.items():
            with open(os.path.join(HERE, rec["cubin"]), "rb") as f:
                blob = f.read()
            t = trlayout.kparams(blob, self.fn_name)
            self.tables[v] = t
            bad = trlayout.check_kparams(self.slots, t)
            if bad:
                self.kparam_problems[v] = bad
        offs = {v: [(k.offset, k.size) for k in t["params"]] for v, t in self.tables.items()}
        if len({json.dumps(o) for o in offs.values()}) > 1:
            self.kparam_problems["_all"] = [f"the cubins place the parameters differently: {offs}"]
        self.table = self.tables["original"]
        self.funcs, self.mods, self.load_errors, self.func_info = {}, {}, {}, {}
        if dev is None:
            return
        for v, rec in self.binaries.items():
            try:
                with open(os.path.join(HERE, rec["cubin"]), "rb") as f:
                    mod = dev.load_module(f.read())
                fn = dev.function(mod, self.fn_name)
                if self.smem > 48 * 1024:
                    dev.set_max_dynamic_smem(fn, self.smem)
                self.mods[v], self.funcs[v] = mod, fn
                self.func_info[v] = {"registers": dev.func_attr(fn, trdrv.FUNC_ATTR_NUM_REGS),
                                     "static_smem": dev.func_attr(fn, trdrv.FUNC_ATTR_SHARED_SIZE_BYTES),
                                     "local_bytes": dev.func_attr(fn, trdrv.FUNC_ATTR_LOCAL_SIZE_BYTES),
                                     "max_threads": dev.func_attr(fn, trdrv.FUNC_ATTR_MAX_THREADS_PER_BLOCK),
                                     "occupancy": dev.occupancy(fn, self.block, self.smem)}
            except trdrv.CudaError as e:
                self.load_errors[v] = f"{rec['cubin']}: {e}"


class Shape:
    """Device buffers, tensor maps and packed parameters of one kernel at one shape."""

    def __init__(self, k: Kernel, shape: dict, dry: bool):
        self.k, self.shape, self.name = k, shape, shape["name"]
        self.plan = trspec.plan(k.kmeta, shape["args"])
        dev = k.dev
        self.ptrs, self.encode_error = {}, None
        if dev is not None:
            self.ptrs = {t: dev.alloc(trspec.nbytes(self.plan, t)) for t in self.plan["tensors"]}
        else:   # no driver: fake 256-byte-aligned addresses, so that packing is still exercised
            base = 1 << 40
            for t in self.plan["tensors"]:
                self.ptrs[t] = base
                base += (trspec.nbytes(self.plan, t) + 255) // 256 * 256
        self.tmaps = {}
        try:
            if dev is None:
                raise trdrv.CudaError("no driver")
            for dn, d in self.plan["descs"].items():
                self.tmaps[dn] = trdrv.encode_tiled(self.ptrs[d["tensor"]], d["encode"])
        except trdrv.CudaError as e:
            self.encode_error = str(e)
            if not dry:
                raise
            for dn in self.plan["descs"]:   # placeholders with distinct bytes
                tm = trdrv.aligned(trdrv.TensorMap, 64)
                ctypes.memmove(ctypes.addressof(tm), hashlib.sha256(dn.encode()).digest() * 4, 128)
                self.tmaps[dn] = tm
        self.values = trspec.values(self.plan, self.ptrs, self.tmaps)
        self.objs = trlayout.pack(k.slots, self.values)
        self.params = trdrv.Params(*self.objs)
        self.outputs = self.plan["outputs"]
        self.out_dtypes = {t: self.plan["tensors"][t][0] for t in self.outputs}
        if dev is not None:
            self.stream = dev.stream()
            self.ev0, self.ev1 = dev.event(), dev.event()

    def free(self) -> None:
        if self.k.dev is not None:
            for p in self.ptrs.values():
                self.k.dev.free(p)

    def echo(self, timeout: float) -> dict:
        """Launch the echo kernel with this shape's real parameters (the last one replaced by the
        echo's output buffer) and compare what it read with the packed bytes."""
        dev, k = self.k.dev, self.k
        table = k.table
        end = max(p.offset + p.size for p in table["params"])
        buf = dev.alloc(end)
        try:
            dev.memset8(buf, 0, end)
            vals = dict(self.values)
            vals[k.slots[-1].role] = buf
            objs = trlayout.pack(k.slots, vals)
            want = trlayout.masked_image(k.slots, table, trlayout.image(objs, table))
            mod = dev.load_ptx(trlayout.echo_ptx(k.params, table))
            fn = dev.function(mod, trlayout.ECHO_ENTRY)
            p = trdrv.Params(*objs)
            dev.launch(fn, (1, 1, 1), 1, p.array, 0, self.stream)
            dev.wait(self.stream, timeout, f"{k.name} echo")
            got = dev.d2h(buf, end)
            dev.unload_module(mod)
            diff = [i for i in range(end) if got[i] != want[i]]
            return {"ok": not diff, "bytes": end, "differing_bytes": len(diff), "first": diff[:8],
                    "params": len(table["params"])}
        finally:
            dev.free(buf)

    def upload(self, inputs: dict) -> None:
        for t, data in inputs.items():
            self.k.dev.h2d(self.ptrs[t], data)

    def intact(self, inputs: dict) -> bool:
        return all(self.k.dev.d2h(self.ptrs[t], len(d)) == d for t, d in inputs.items())

    def launch(self, variant: str, timeout: float, counters: tuple | None = None):
        """(outputs {tensor: bytes}, ms, counter bytes or None)."""
        dev = self.k.dev
        for t in self.outputs:
            dev.memset8(self.ptrs[t], trref.SENTINEL_BYTE, trspec.nbytes(self.plan, t), self.stream)
        if counters is not None:
            dev.memset8(counters[0], 0, counters[1], self.stream)
        g = self.plan["grid"]
        dev.record(self.ev0, self.stream)
        dev.launch(self.k.funcs[variant], g, self.k.block, self.params.array, self.k.smem, self.stream)
        dev.record(self.ev1, self.stream)
        dev.wait(self.stream, timeout, f"{self.k.name}.{variant} {self.name}")
        ms = dev.elapsed_ms(self.ev0, self.ev1)
        outs = {t: dev.d2h(self.ptrs[t], trspec.nbytes(self.plan, t), self.stream) for t in self.outputs}
        cnt = dev.d2h(counters[0], counters[1], self.stream) if counters is not None else None
        return outs, ms, cnt

    def judge(self, outs: dict, ref: list) -> dict:
        r = trref.ref_check(self.plan, outs, ref)
        sent = sum(trref.sentinel_elements(outs[t], self.out_dtypes[t]) for t in self.outputs)
        return {"ref_ok": r["ok"], "ref_err_over_tol": r["err_over_tol"], "ref_bad": r["bad"],
                "ref_checked": r["checked"], "ref_examples": r["examples"], "sentinel_elements": sent,
                "ok": r["ok"] and sent == 0}


def digest(outs: dict, order: list) -> str:
    h = hashlib.sha256()
    for t in order:
        h.update(outs[t])
    return h.hexdigest()


def ref_key(kernel: str, plan: dict, seed: int) -> tuple:
    """Cache key of a reference: the kernel, the seed and everything in the plan the reference
    depends on. (Round 1 keyed on (shape name, seed) only, so attn_fwd_causal reused attn_fwd's
    non-causal reference for the same shape name: its correct output failed the check.)"""
    sem = {kk: plan.get(kk) for kk in ("family", "args", "causal", "head_dim", "scalars", "tensors")}
    return (kernel, seed, json.dumps(sem, sort_keys=True))


class Inputs:
    """Inputs and reference samples per (kernel, plan, seed), the reference cached."""

    def __init__(self):
        self.refs = {}

    def get(self, sh, seed: int):
        t0 = time.time()
        inputs = trref.make_inputs(sh.plan, seed)
        key = ref_key(sh.k.name, sh.plan, seed)
        if key not in self.refs:
            self.refs[key] = trref.reference(sh.plan, inputs, seed)
        return inputs, self.refs[key], time.time() - t0


def _call(fn, tally_err, what: str):
    """Run one launch; a hang or a fault is fatal (the context is gone), other errors are returned."""
    try:
        return fn(), None
    except trdrv.Hang as e:
        tally_err(f"HANG: {e}")
        raise Fatal(f"{what}: hang")
    except trdrv.CudaError as e:
        tally_err(str(e))
        if e.code in FAULTS:
            raise Fatal(f"{what}: {e}")
        return None, str(e)


# ------------------------------------------------------------------ phases

def phase_originals(k: Kernel, man: dict, args, deadline: float, cache: Inputs, goldens: dict) -> dict:
    res = {"shapes": {}, "ok": True, "truncated": False}
    for shape in k.entry["shapes"]:
        if time.time() > deadline:
            res["truncated"] = True
            res["ok"] = False
            break
        sh = Shape(k, shape, False)
        try:
            rec = {"seeds": {}, "ok": True}
            for seed in man["seeds"]["check"]:
                inputs, ref, gen_s = cache.get(sh, seed)
                sh.upload(inputs)
                outs_list = []
                for i in range(2):
                    errs = []
                    r, err = _call(lambda: sh.launch("original", args.timeout), errs.append,
                                   f"{k.name}.original {sh.name} seed {seed}")
                    if err:
                        outs_list.append((None, err, None))
                    else:
                        outs_list.append((r[0], None, r[1]))
                first = outs_list[0][0]
                cell = {"launches": 2, "errors": [e for _, e, _ in outs_list if e],
                        "ms": [round(m, 4) for _, _, m in outs_list if m is not None], "gen_s": round(gen_s, 2)}
                if first is not None:
                    j = sh.judge(first, ref)
                    d0 = digest(first, sh.outputs)
                    d1 = digest(outs_list[1][0], sh.outputs) if outs_list[1][0] is not None else None
                    cell |= j | {"digest": d0, "deterministic": d0 == d1}
                    goldens[(sh.name, seed)] = d0
                    cell["ok"] = j["ok"] and d0 == d1 and not cell["errors"]
                else:
                    cell["ok"] = False
                cell["intact"] = sh.intact(inputs)
                cell["ok"] = cell["ok"] and cell["intact"]
                rec["seeds"][str(seed)] = cell
                rec["ok"] = rec["ok"] and cell["ok"]
            ds = [c.get("digest") for c in rec["seeds"].values()]
            rec["seeds_differ"] = len(ds) >= 2 and None not in ds and len(set(ds)) == len(ds)
            rec["ok"] = rec["ok"] and rec["seeds_differ"]
            rec["grid"], rec["tiles"] = sh.plan["grid"], sh.plan["tiles"]
        finally:
            sh.free()
        res["shapes"][shape["name"]] = rec
        res["ok"] = res["ok"] and rec["ok"]
    return res


def profile_json(map_bytes: bytes, kernel: str, gpu: str, info: dict, shape: dict, tiles: int, launches: list,
                 extra: dict | None = None, require_bitwise: bool = False) -> tuple[str, dict]:
    """(file name, profile) in the fencecut/profkeys.py schema from the launches of one shape.
    launches: [{"seed", "counts" (absent when the launch failed), "ok" (output check), ...}]. counts =
    the first good launch; varying = slots that differ between good launches; check.ok (the behaviour
    gate) = every launch passed its output check and at least 2 were read (with `require_bitwise`,
    also: every launch's output bitwise equal to the original's). A failed gate names the
    file <gpu>.<shape>.REJECTED.json, so that it is never picked up as a profile."""
    cmap = json.loads(map_bytes)
    good = [L for L in launches if "counts" in L]
    cap = int(cmap["capacity"])
    for L in good:
        if len(L["counts"]) != cap:
            raise ValueError(f"{kernel}: {len(L['counts'])} counts for a capacity of {cap}")
    varying = []
    if good:
        first = good[0]["counts"]
        varying = [i for i in range(cap) if any(L["counts"][i] != first[i] for L in good[1:])]
    gate = bool(launches) and all(L.get("ok") for L in launches) and len(good) >= 2
    if require_bitwise:
        gate = gate and all(L.get("bitwise_vs_original") for L in launches)
    profile = {"version": 1, "map_sha256": sha256_bytes(map_bytes), "file": cmap["file"],
               "arch": kernel.split(".")[1], "gpu": info["name"], "gpu_uuid": info["uuid"],
               "shape": {"name": shape["name"], "args": dict(shape["args"])}, "tiles": tiles,
               "launches": len(good), "counts": list(good[0]["counts"]) if good else [], "varying": varying,
               "check": {"ok": gate, "launches": [{kk: v for kk, v in L.items() if kk != "counts"} for L in launches],
                         "bitwise_vs_original": bool(good) and all(L.get("bitwise_vs_original") for L in good),
                         "kernel": kernel, "harness": "hw/triton/run.py", **(extra or {})}}
    if require_bitwise:
        profile["check"]["require_bitwise"] = True
    return f"{gpu}.{shape['name']}{'' if gate else '.REJECTED'}.json", profile


def phase_profile(k: Kernel, man: dict, args, deadline: float, cache: Inputs, goldens: dict, info: dict,
                  out_dir: str, label: str = "profile", spec: dict | None = None) -> dict:
    """Step 2 (label "profile": the round-1 profiling build, every shape, OUT/p7_profiles/triton/<kernel>/)
    or step 3 (an instrumented build `label` with its `spec`: its shapes, name_arch, require_bitwise,
    under OUT/<profile_root>/triton/<name_arch>/)."""
    prof = spec if spec is not None else k.entry["profile"]
    if spec is None:
        root, name_arch, shapes, require_bitwise = "p7_profiles", k.name, k.entry["shapes"], False
    else:
        root, name_arch = man.get("profile_root", "p7_profiles"), spec["name_arch"]
        shapes = [s for s in k.entry["shapes"] if s["name"] in spec["shapes"]]
        require_bitwise = bool(spec.get("require_bitwise"))
    with open(os.path.join(HERE, prof["map"]), "rb") as f:
        map_bytes = f.read()
    cmap = json.loads(map_bytes)
    map_sha = sha256_bytes(map_bytes)
    if prof.get("map_sha256") not in (None, map_sha):
        raise ValueError(f"{k.name}.{label}: {prof['map']} sha256 differs from the manifest")
    ptr, size = k.dev.module_global(k.mods[label], cmap["symbol"])
    cap = int(cmap["capacity"])
    res = {"symbol": cmap["symbol"], "symbol_bytes": size, "capacity": cap, "map_sha256": map_sha,
           "shapes": {}, "ok": True, "truncated": False}
    if spec is not None:
        res.update(name_arch=name_arch, kind=spec.get("kind"), require_bitwise=require_bitwise)
    if size < 8 * cap:
        raise ValueError(f"{k.name}: {cmap['symbol']} has {size} bytes < 8 x capacity {cap}")
    if not all(part and part not in (".", "..") and "/" not in part for part in (root, name_arch)):
        raise ValueError(f"{k.name}.{label}: bad profile path {root!r}/{name_arch!r}")
    pdir = os.path.join(out_dir, root, "triton", name_arch)
    os.makedirs(pdir, exist_ok=True)
    for shape in shapes:
        if time.time() > deadline:
            res["truncated"] = True
            res["ok"] = False
            break
        sh = Shape(k, shape, False)
        try:
            launches = []
            for seed in man["seeds"]["profile"]:
                inputs, ref, _ = cache.get(sh, seed)
                sh.upload(inputs)
                errs = []
                r, err = _call(lambda: sh.launch(label, args.timeout, (ptr, size)), errs.append,
                               f"{k.name}.{label} {sh.name} seed {seed}")
                if err:
                    launches.append({"seed": seed, "error": err, "ok": False})
                    continue
                outs, ms, cnt = r
                counts = list(struct.unpack_from(f"<{cap}Q", cnt))
                j = sh.judge(outs, ref)
                d = digest(outs, sh.outputs)
                launches.append({"seed": seed, "counts": counts, "ms": round(ms, 4), "ok": j["ok"],
                                 "bitwise_vs_original": goldens.get((sh.name, seed)) == d, "digest": d,
                                 "check": {kk: j[kk] for kk in ("ref_ok", "ref_err_over_tol", "ref_bad",
                                                                "sentinel_elements")}})
            extra = {"launch": {"grid": sh.plan["grid"], "block": k.block, "smem": k.smem}, "part": man["part"]}
            if spec is not None:
                extra.update(build=label, kind=spec.get("kind"), cubin_sha256=spec.get("sha256"))
            fname, profile = profile_json(map_bytes, k.name, man["gpu"], info, shape, sh.plan["tiles"], launches,
                                          extra, require_bitwise=require_bitwise)
            gate = profile["check"]["ok"]
            with open(os.path.join(pdir, fname), "w") as f:
                json.dump(profile, f, indent=1)
            res["shapes"][sh.name] = {"ok": gate, "file": os.path.join(root, "triton", name_arch, fname),
                                      "launches": profile["launches"], "varying": len(profile["varying"]),
                                      "total": sum(profile["counts"]), "nonzero": sum(1 for c in profile["counts"] if c),
                                      "bitwise_vs_original": profile["check"]["bitwise_vs_original"]}
            res["ok"] = res["ok"] and gate
        finally:
            sh.free()
    return res


def phase_bitexact(k: Kernel, man: dict, args, deadline: float, cache: Inputs, goldens: dict) -> dict:
    variants = list(k.entry["variants"])
    res = {"shapes": {}, "ok": True, "truncated": False, "variants": variants}
    cases = []
    for shape in k.entry["shapes"]:
        if time.time() > deadline:
            res["truncated"] = True
            res["ok"] = False
            break
        sh = Shape(k, shape, False)
        cells = {}

        def cell(v, seed):
            return cells.setdefault((v, seed), {"launches": 0, "bitwise_equal": 0, "mismatches": 0, "errors": [],
                                                "hashes": {}, "ms": [], "ref": None, "examples": []})
        try:
            srec = {"golden_sha256": {}, "intact": {}, "original_deterministic": True, "truncated": False,
                    "golden_matches_check_phase": {}}
            for seed in man["seeds"]["bitexact"]:
                if time.time() > deadline:
                    srec["truncated"] = True
                    break
                inputs, ref, _ = cache.get(sh, seed)
                sh.upload(inputs)
                golden, gdig, checked = None, None, set()
                for r in range(man["rounds"]):
                    if time.time() > deadline:
                        srec["truncated"] = True
                        break
                    for v in launch_order(variants, r):
                        c = cell(v, seed)
                        out, err = _call(lambda: sh.launch(v, args.timeout), c["errors"].append,
                                         f"{k.name}.{v} {sh.name} seed {seed}")
                        c["launches"] += 1
                        if err:
                            continue
                        outs, ms, _ = out
                        blob = b"".join(outs[t] for t in sh.outputs)
                        if golden is None:
                            if v != "original":
                                c["errors"].append("no golden output (the original's launches failed)")
                                continue
                            golden, gdig = blob, sha256_bytes(blob)
                            srec["golden_sha256"][str(seed)] = gdig
                            if (sh.name, seed) in goldens:
                                srec["golden_matches_check_phase"][str(seed)] = goldens[(sh.name, seed)] == gdig
                        equal = blob == golden
                        d = gdig if equal else sha256_bytes(blob)
                        c["hashes"][d] = c["hashes"].get(d, 0) + 1
                        c["bitwise_equal"] += equal
                        c["mismatches"] += not equal
                        c["ms"].append(ms)
                        if not equal:
                            if v == "original":
                                srec["original_deterministic"] = False
                            if len(c["examples"]) < 3:
                                c["examples"].append({"round": r, **diff_summary(blob, golden)})
                        if v not in checked:
                            checked.add(v)
                            j = sh.judge(outs, ref)
                            c["ref"] = {kk: j[kk] for kk in ("ok", "ref_err_over_tol", "ref_bad", "sentinel_elements")}
                srec["intact"][str(seed)] = sh.intact(inputs)
        finally:
            sh.free()
        for (v, seed), c in sorted(cells.items(), key=lambda kv: (variants.index(kv[0][0]), kv[0][1])):
            ms = c["ms"]
            cases.append({"kernel": k.name, "shape": sh.name, "variant": v,
                          "modes": k.entry["variants"][v].get("modes", []), "seed": seed,
                          "launches": c["launches"], "bitwise_equal": c["bitwise_equal"],
                          "mismatches": c["mismatches"], "errors": c["errors"][:5], "distinct_outputs": len(c["hashes"]),
                          "ref": c["ref"], "examples": c["examples"],
                          "ms": ({"median": round(statistics.median(ms), 5), "min": round(min(ms), 5),
                                  "max": round(max(ms), 5)} if ms else None)})
        gs = list(srec["golden_sha256"].values())
        srec["self_test_seeds_differ"] = len(gs) >= 2 and len(set(gs)) == len(gs)
        mine = [c for c in cases if c["shape"] == sh.name]
        srec["all_bitwise_equal"] = bool(mine) and all(c["mismatches"] == 0 and not c["errors"] and c["launches"] > 0
                                                       for c in mine)
        srec["reference_ok"] = bool(mine) and all(c["ref"] is not None and c["ref"]["ok"] for c in mine)
        srec["inputs_intact"] = bool(srec["intact"]) and all(srec["intact"].values())
        srec["ok"] = bool(srec["all_bitwise_equal"] and srec["self_test_seeds_differ"] and srec["reference_ok"]
                          and srec["inputs_intact"] and srec["original_deterministic"] and not srec["truncated"]
                          and len(gs) == len(man["seeds"]["bitexact"]))
        res["shapes"][sh.name] = srec
        res["ok"] = res["ok"] and srec["ok"]
    res["cases"] = cases
    return res


# ------------------------------------------------------------------ main

def dry_kernel(k: Kernel, man: dict, rec: dict, have_gpu: bool) -> None:
    out = {}
    for shape in k.entry["shapes"]:
        t0 = time.time()
        sh = Shape(k, shape, True)
        seed = man["seeds"]["check"][0]
        inputs = trref.make_inputs(sh.plan, seed)
        t1 = time.time()
        ref = trref.reference(sh.plan, inputs, seed)
        t2 = time.time()
        echo = None
        if have_gpu:
            try:
                echo = sh.echo(10.0)
            except trdrv.CudaError as e:
                echo = {"ok": False, "error": str(e)}
        out[shape["name"]] = {"grid": sh.plan["grid"], "tiles": sh.plan["tiles"], "encode_error": sh.encode_error,
                              "encode_args": {dn: d["encode"] for dn, d in sh.plan["descs"].items()},
                              "params_packed": len(sh.objs), "input_bytes": {t: len(b) for t, b in inputs.items()},
                              "output_bytes": {t: trspec.nbytes(sh.plan, t) for t in sh.outputs},
                              "inputs_s": round(t1 - t0, 3), "reference_s": round(t2 - t1, 3),
                              "reference_points": len(ref), "echo": echo}
        sh.free()
    rec["dry"] = out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--dry", action="store_true", help="everything but the Triton launches")
    ap.add_argument("--kernels", default="", help="comma-separated subset of the manifest's kernels")
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per launch before declaring a hang")
    ap.add_argument("--budget", type=float, default=0.0, help="seconds for the whole run (0: the manifest's)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    with open(os.path.join(HERE, "part.json")) as f:
        part = json.load(f)
    pname = part.get("name", "triton")
    out_path = os.path.join(args.out, f"{pname}.json")
    result = {"part": pname, "dry": args.dry, "ok": False, "cases": [], "gpu_uuid": None, "errors": [], "kernels": {}}

    def write():
        result["wall_s"] = round(time.time() - t_start, 2)
        with open(out_path + ".tmp", "w") as f:
            json.dump(result, f, indent=1)
        os.replace(out_path + ".tmp", out_path)

    def harness_error(msg: str) -> int:
        result["errors"].append(msg)
        result["harness_error"] = msg
        write()
        print(json.dumps({"ok": False, "harness_error": msg}))
        return 2

    bad = verify_files(HERE)
    result["files_ok"] = not bad
    if bad:
        return harness_error(f"file check failed: {bad[:5]}")
    with open(os.path.join(HERE, "manifest.json")) as f:
        man = json.load(f)
    deadline = t_start + (args.budget or man["budget_s"])
    result["manifest"] = {k: man[k] for k in ("part", "gpu", "cc", "round", "note", "seeds", "rounds", "budget_s")}
    names = [n for n in man["kernels"] if not args.kernels or n in args.kernels.split(",")]
    dev, info = None, {"name": None, "uuid": None}
    try:
        dev = trdrv.Device(0)
        info = dev.info()
    except Exception as e:
        if not args.dry:
            return harness_error(f"driver: {type(e).__name__}: {e}")
        result["errors"].append(f"no driver (dry run continues without a GPU): {e}")
        dev = None
    result["device"] = info
    result["gpu_uuid"] = info.get("uuid")
    if dev is not None and info["cc"] != man["cc"] and not args.dry:
        return harness_error(f"wrong GPU: {info['name']} cc {info['cc']}, the part needs cc {man['cc']}")
    write()

    kernels = {}
    for name in names:
        rec = result["kernels"].setdefault(name, {})
        try:
            k = Kernel(dev, name, man["kernels"][name], args.dry)
        except Exception as e:   # a layout mismatch: this kernel cannot be launched safely
            rec["setup_error"] = f"{type(e).__name__}: {e}"
            rec["ok"] = False
            continue
        rec.update({"layout": trlayout.summary(k.slots), "params": len(k.slots),
                    "kparams": {v: {"cbank_base": t["cbank_base"], "cbank_size": t["cbank_size"]}
                                for v, t in k.tables.items()},
                    "kparam_problems": k.kparam_problems, "module_load_errors": k.load_errors,
                    "func_info": k.func_info, "block": k.block, "smem": k.smem,
                    "variants": {v: {kk: r.get(kk) for kk in ("modes", "fences_added", "fence_view_async", "sha256")}
                                 for v, r in k.binaries.items()}})
        if k.kparam_problems:
            rec["setup_error"] = f"cubin parameter table mismatch: {k.kparam_problems}"
            rec["ok"] = False
            continue
        kernels[name] = k
    write()

    if args.dry:
        for name, k in kernels.items():
            dry_kernel(k, man, result["kernels"][name], dev is not None)
            write()
        result["summary"] = {"runs": "dry", "device": info.get("name"),
                             "setup_errors": {n: r["setup_error"] for n, r in result["kernels"].items()
                                              if r.get("setup_error")},
                             "load_errors": {n: k.load_errors for n, k in kernels.items() if k.load_errors},
                             "echo": {n: {s: (d["echo"] or {}).get("ok") for s, d in result["kernels"][n]["dry"].items()}
                                      for n in kernels}}
        write()
        print(json.dumps(result["summary"], indent=1))
        return 0

    cache = Inputs()
    fatal = None
    for name, k in kernels.items():
        rec = result["kernels"][name]
        t0 = time.time()
        if k.load_errors:
            rec["ok"] = False
            rec["skipped"] = f"module load failed: {k.load_errors}"
            write()
            continue
        try:
            sh = Shape(k, k.entry["shapes"][0], False)
            try:
                rec["echo"] = sh.echo(args.timeout)
            finally:
                sh.free()
            if not rec["echo"]["ok"]:
                rec["ok"] = False
                rec["skipped"] = "the echo kernel read other parameter bytes than were packed"
                write()
                continue
            goldens = {}
            rec["originals"] = phase_originals(k, man, args, deadline, cache, goldens)
            write()
            if not rec["originals"]["ok"]:
                rec["ok"] = False
                rec["skipped"] = "Triton's original failed its own check: no profile, no variants"
                write()
                continue
            if k.entry.get("profile"):
                rec["profile"] = phase_profile(k, man, args, deadline, cache, goldens, info, args.out)
                write()
            for label, spec in (k.entry.get("instrumented") or {}).items():
                rec.setdefault("instrumented", {})[label] = phase_profile(k, man, args, deadline, cache, goldens,
                                                                          info, args.out, label, spec)
                write()
            if len(k.entry["variants"]) > 1:
                be = phase_bitexact(k, man, args, deadline, cache, goldens)
                result["cases"] += be.pop("cases")
                rec["bitexact"] = be
                write()
            rec["ok"] = bool(rec["originals"]["ok"] and rec.get("profile", {"ok": True})["ok"]
                             and all(x["ok"] for x in rec.get("instrumented", {}).values())
                             and len(rec.get("instrumented", {})) == len(k.entry.get("instrumented") or {})
                             and rec.get("bitexact", {"ok": True})["ok"])
        except Fatal as e:
            fatal = str(e)
            rec["fatal"] = fatal
            rec["ok"] = False
            result["fatal"] = fatal
            write()
            print(json.dumps({"ok": False, "fatal": fatal}))
            sys.stdout.flush()
            os._exit(0)   # a hung or faulted context cannot be used again; the record is written
        except (trdrv.CudaError, ValueError) as e:
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
        rec["seconds"] = round(time.time() - t0, 2)
        write()
    result["ok"] = bool(names) and all(result["kernels"][n].get("ok") for n in names)
    result["summary"] = {n: {kk: result["kernels"][n].get(kk) for kk in ("ok", "skipped", "setup_error", "error",
                                                                         "seconds")}
                         | {"originals": result["kernels"][n].get("originals", {}).get("ok"),
                            "profile": result["kernels"][n].get("profile", {}).get("ok"),
                            "instrumented": {lab: x.get("ok") for lab, x in
                                             result["kernels"][n].get("instrumented", {}).items()} or None,
                            "bitexact": result["kernels"][n].get("bitexact", {}).get("ok")}
                         for n in names}
    write()
    print(json.dumps({"ok": result["ok"], "gpu_uuid": result["gpu_uuid"], "summary": result["summary"]}, indent=1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:   # last resort: never die without a record
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv[:-1] else "out"
        try:
            with open(os.path.join(HERE, "part.json")) as f:
                pname = json.load(f).get("name", "triton")
        except (OSError, ValueError):
            pname = "triton"
        try:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, f"{pname}.json"), "w") as f:
                json.dump({"part": pname, "ok": False, "cases": [], "gpu_uuid": None,
                           "harness_error": "run.py crashed", "traceback": tb}, f, indent=1)
        except OSError:
            pass
        sys.exit(2)

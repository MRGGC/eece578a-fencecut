"""One-off builder of results/known-bugs-triage.json (P8 agent F, 2026-12-06).

Ports the P3 hand verdicts through eval/precision.port_p3 (every P3 row must reproduce), adds the
P8 hand verdicts for the bug-hunt code bases and for the groups P3's evidence did not cover, and
writes one record per site group. Kept in the repo (moved from the session scratchpad by the
coordinator) because it holds the hand verdicts: `.venv/bin/python scripts/p8_build_triage.py`."""
import json, os, re, sys
from collections import Counter, defaultdict

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT + "/eval")
import precision as P  # noqa: E402

TODAY = "2026-12-06"
P3_BY = "P3 agent T1, reviewed by the main session and Fable 5.2 (2026-12-03); ported by P8 agent F (2026-12-06)"
F_BY = "P8 agent F (2026-12-06), from source and PTX"
BH_BY = "P3 main session + Fable 5.2 review (bughunt.md, 2026-12-03); ported by P8 agent F (2026-12-06)"
FA3_BY = "P3 agent F1 + main session (bughunt-fa3.md, 2026-12-03); ported by P8 agent F (2026-12-06)"

ALIASES = P.p3_aliases()
PATHS = {  # repo-relative paths for evidence
    **{a: ("third_party/cutlass/" + p if not p.startswith("corpus/") else p) for a, p in ALIASES.items()},
}

ADDR_STRUCT = "address: separate struct members the analysis cannot separate"
ADDR_OFFS = "address: disjoint fixed shared-memory offsets the analysis cannot separate"

# per P3 row: (model_only_reason | cause, cause_detail, hw_window, hw_note)
ROW = {
    "A1a": ("other", ADDR_STRUCT + " (persistent StructType)", "no", "n/a: false positive"),
    "A1b": ("branch-correlation", "infeasible route: one tile per CTA, and the zero-KV tile issues no MMA or load", "no", "n/a: false positive"),
    "A2": (None, None, "yes", "SASS: 64 zero ST.E then the arrive, no FENCE.VIEW.ASYNC.S between (results/stress-ex77-empty.md); B200 stress: 0 stale in 122,880,000 + 7,372,800 unfenced hand-offs (valid null)"),
    "A5": ("other", None, "unknown", "tcgen05.alloc protocol; SASS not checked"),
    "A9": (None, None, "unknown", "text level; litmus twin mbar_ref_st never stale in six cells (tma-litmus results/2026-12-02-p7-cpasync.md:120-124); SASS not checked"),
    "A10": ("cpasync-completed", None, "unknown", "cp.async completion via cp.async.mbarrier.arrive; SASS not checked"),
    "A11": ("other", ADDR_STRUCT + " (LSE/sumOdO vs Q/dO/K/V); witness via the [mbar] hub join", "no", "n/a: false positive"),
    "A12": ("mbar-hub", "[mbar] hub joins math_wg_order_barrier with the load pipeline's empty barrier; the executed route is fenced", "no", "n/a: false positive"),
    "A13": ("reg-consumed", None, "no", "SASS: 0/16 loads pending at each arrive (bughunt.md, ex55)"),
    "A14": ("mbar-hub", "[mbar] hub joins acc_pipeline's empty barrier with the epilogue load pipeline's; the executed release is fenced", "no", "n/a: false positive"),
    "A18": ("other", ADDR_STRUCT + " (epilogue smem D vs mainloop A/B); witness via the [mbar] hub join", "no", "n/a: false positive"),
    "A23": (None, None, "yes", "SASS (fa_fwd.sm_100a only): last K ldmatrix loads not waited before SYNCS.ARRIVE @19b0 (bughunt.md); B200 stress: 0 weak in 912,082,488 unfenced hand-offs (results/stress-tilelang-fa.md, valid null)"),
    "A25": (None, None, "yes", "SASS (fa_fwd.sm_100a only): LDSM.MT88 @27c0 then the arrive @27d0 with no wait (bughunt.md); B200 stress valid null (results/stress-tilelang-fa.md)"),
    "A27": ("reg-consumed", None, "unknown", "PTX-level reg-consumed; SASS not checked"),
    "A28": (None, None, "unknown", "TileLang #2634 (fixed upstream); our 0.1.14 reproducer; SASS not checked"),
    "A30": ("other", ADDR_OFFS + " (E_s vs A_s in buf_dyn_shmem)", "no", "n/a: false positive"),
    "A34": ("bar0-hub", "the bar 0 hub pairs the epilogue bar.sync with a prologue instance (non-warp-specialized kernel)", "no", "n/a: false positive"),
    "A41": ("bar0-hub", "the bar 0 hub pairs barrier instance 1834 with 1950; every thread fences at 1949 before 1950", "no", "n/a: false positive"),
    "A43": ("other", None, "unknown", "tcgen05.alloc protocol (TMEM-address slot read back before the second bar.sync)"),
    "A49": ("other", None, "no", "SASS (attn_fwd.sm_100a.cubin): ptxas-inserted FENCE.VIEW.ASYNC.S @0510 between the slot read LDS @0250 and BAR.SYNC @0530; view_only_r litmus 0/125 (H100), 0/75 (B200)"),
    "A52": ("other", ADDR_OFFS + " (Triton WS layout: metadata/alpha buffers above Q/K/V)", "no", "n/a: false positive"),
    "A71": ("reg-consumed", None, "unknown", "PTX-level: the slot register is consumed at PTX 219 before the barriers that precede the TMA (the tool's hint misses it); SASS not checked"),
    "A76": ("other", ADDR_OFFS + " (Triton WS layout: metadata above A/B/C)", "no", "n/a: false positive"),
    "B1": ("issuer-side-fence", None, "unknown", "MT-only: the issuer fences after the barrier (TileLang #3446, open PR #3462)"),
    "B2": ("reg-consumed", None, "unknown", "PTX-level reg-consumed; every thread also fences at :95 before the wgmma"),
    "B3": ("issuer-side-fence", None, "unknown", "MT-only: writers fence after the barrier (:95)"),
    "B4": ("other", None, "unknown", "tcgen05.alloc protocol"),
    "B6": ("other", ADDR_STRUCT + " (smem D vs mainloop A/B stages behind the acc_pipeline release)", "no", "n/a: false positive"),
}
SAME = {"A3a": "A1a", "A4a": "A1a", "A3b": "A1b", "A4b": "A1b", "A6": "A5", "A7": "A5", "A8": "A5",
        "A29": "A28", "A33": "A30", "A40": "A34", "A42": "A34", "A19": "A18", "A50": "A43", "A51": "A43",
        "A63": "A43", "A64": "A43", "A65": "A43", "A66": "A43", "A67": "A43", "A72": "A43", "A73": "A43",
        "A74": "A43", "A75": "A43", "A83": "A43", "A84": "A43", "B5": "B4",
        **{f"A{i}": "A52" for i in range(53, 62)}, **{f"A{i}": "A76" for i in range(77, 82)}}
CAT = {"candidate": "candidate", "known-issue": "known-issue", "model-only": "model-only",
       "fp-disjoint": "fp-disjoint", "fp-infeasible": "fp-infeasible", "fenced-on-route": "fenced-on-route",
       "out-of-model": "one-location"}


def evidence_of(text):
    out = []
    for tok in re.findall(r"`([^`]+)`", text):
        m = re.fullmatch(r"([\w./-]+):(\d+)(?:[-/:]\d+)*", tok.strip())
        if not m:
            continue
        name, line = m.group(1), m.group(2)
        if name in PATHS:
            out.append(f"{PATHS[name]}:{line}")
        elif "." in name and "/" not in name and not name[0].isdigit():
            out.append(f"{name}:{line}")
        elif "/" in name:
            out.append(f"{name}:{line}")
    seen, res = set(), []
    for e in out:
        if e not in seen:
            seen.add(e)
            res.append(e)
    return res


def frame_ev(k):
    d = P.key_dict(k)
    return [x for x in (d["src_frame"], d["tgt_frame"]) if x]


def base_record(k, g):
    return {"key": P.key_dict(k), "key_str": P.key_str(k), "block": "current",
            "files": len(g["files"]), "entries": len(g["entries"]), "pairs": g["pairs"],
            "findings": g["findings"], "file_list": sorted(g["files"]),
            "layers": dict(sorted(g["layers"].items())), "source_sites": sorted(g["source_sites"])}


def ported(k, g, rows, res):
    """A record from the covering P3 rows (all reproduced)."""
    rec = base_record(k, g)
    mds = [res[r]["md"] for r in rows]
    hands = {m["hand"] for m in mds}
    sev = lambda h: P.SEVERITY.get(h, 9)
    main = min(mds, key=lambda m: (sev(m["hand"]), -m["pairs"]))
    r = main["row"]
    info = ROW.get(r) or ROW.get(SAME.get(r, ""))
    cat = CAT.get(main["hand"])
    rec["category"] = cat
    rec["p3_rows"] = sorted(rows)
    rec["source"] = "ported from checker-triage.md " + "+".join(sorted(rows))
    rec["checked_by"] = P3_BY
    rec["reason"] = main["reason"]
    rec["evidence"] = evidence_of(" ".join(m["evidence"] for m in mds)) + frame_ev(k)
    if cat == "one-location":
        rec["cause"] = "one-location"
        rec["cause_detail"] = "one-location-only: the address analysis proves the regions disjoint"
        rec["hw_window"], rec["hw_note"] = "no", "n/a: false positive"
        rec["reason"] = ("one-location-only: the address analysis proves the source and sink regions disjoint, "
                         "so the pair exists only under the one-location abstraction. " + main["reason"]).strip()
    elif info:
        a, detail, hw, note = info
        if cat == "model-only":
            rec["model_only_reason"] = a
        elif cat in P.FP_CATEGORIES:
            rec["cause"] = a
            if detail:
                rec["cause_detail"] = detail
        rec["hw_window"], rec["hw_note"] = hw, note
    if len(hands) > 1:
        rec["mixed_p3"] = {m["row"]: m["hand"] for m in mds}
    return rec


def build():
    res = P.port_p3()
    assert all(v["units"] is not None for r, v in res.items() if not r.startswith("_")), "a P3 row does not reproduce"
    groups = P.site_groups()
    cover = defaultdict(Counter)
    for r, v in res.items():
        if r.startswith("_"):
            continue
        for u in v["units"]:
            if u["f"]["scope"] == "cta":
                cover[P.unit_key(u)][r] += 1
    records = {}
    for k, g in groups.items():
        if k in cover:
            assert sum(cover[k].values()) == g["findings"], P.key_str(k)
            records[k] = ported(k, g, list(cover[k]), res)
        else:
            records[k] = base_record(k, g)
    return res, groups, records


def find(records, cb, src, tgt, onelo=False, reading="relaxed", cls=None, fam=None):
    out = [k for k in records if k[0] == cb and k[1] == reading and k[5].endswith(src) and k[7].endswith(tgt)
           and k[8] == onelo and (cls is None or k[3] == cls) and (fam is None or k[4] == fam)]
    assert len(out) == 1, (cb, src, tgt, onelo, out)
    return out[0]


def setv(rec, cat, reason, evidence, source, by, hw="unknown", hw_note="", mor=None, cause=None, detail=None, **extra):
    for f in ("model_only_reason", "cause", "cause_detail", "p3_rows", "mixed_p3"):
        rec.pop(f, None)
    rec["category"] = cat
    if mor:
        rec["model_only_reason"] = mor
    if cause:
        rec["cause"] = cause
    if detail:
        rec["cause_detail"] = detail
    rec["reason"] = reason
    rec["evidence"] = evidence
    rec["hw_window"], rec["hw_note"] = hw, hw_note
    rec["source"] = source
    rec["checked_by"] = by
    rec.update(extra)


def hand(records, res):
    # ---------------- CUTLASS ex77: the scheduler split (A1a/A1b, A3a/A3b, A4a/A4b) -> one group each
    for k, rec in records.items():
        if rec.get("mixed_p3") and set(rec["mixed_p3"].values()) == {"fp-disjoint", "fp-infeasible"}:
            rows = rec["mixed_p3"]
            a = next(r for r in rows if r.endswith("a"))
            b = next(r for r in rows if r.endswith("b"))
            rec["category"] = "fp-disjoint"
            rec["cause"] = "other"
            rec["cause_detail"] = ("split by tile scheduler: persistent entries " + ADDR_STRUCT
                                   + " (fp-disjoint); individual entries infeasible second tile (fp-infeasible, branch-correlation)")
            rec["split"] = [
                {"entries": "persistent (PersistentTileScheduler), 16", "category": "fp-disjoint", "cause": "other", "p3_row": a,
                 "reason": res[a]["md"]["reason"]},
                {"entries": "individual (IndividualTileScheduler), 16", "category": "fp-infeasible", "cause": "branch-correlation",
                 "p3_row": b, "reason": res[b]["md"]["reason"]}]
            rec["reason"] = ("False positive in every entry, for two different reasons: in the persistent kernels smem_o is a "
                             "separate struct member from Q/K/V (disjoint); in the individual-scheduler kernels the route needs a "
                             "second tile in the CTA, which never runs, and the zero-KV tile issues no load or MMA. See `split`.")
            rec["hw_window"], rec["hw_note"] = "no", "n/a: false positive"
            del rec["mixed_p3"]
    # A2's second target: the stage-1 TMA store
    k = find(records, "cutlass", "sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:1208",
             "sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp:211")
    M77 = "third_party/cutlass/examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp"
    E77 = "third_party/cutlass/examples/77_blackwell_fmha/collective/sm100_fmha_fwd_epilogue_tma_warpspecialized.hpp"
    setv(records[k], "fp-disjoint",
         "P3's A2 row lumped both epilogue TMA stores. This one (:211) stores sO stage 1, which correction_empty zeroes at "
         ":1227 and fences at :1228 before its commit; the unfenced stage-0 zeros (:1208) are a different half of sO. "
         "The stage-0 store (:203) stays a candidate.",
         [f"{M77}:1208", f"{M77}:1224", f"{M77}:1227", f"{M77}:1228", f"{E77}:203", f"{E77}:211"],
         "ported from checker-triage.md A2, re-triaged (new target site in P8)", F_BY, hw="no",
         hw_note="n/a: false positive", cause="other", detail="address: a different stage (half) of sO", p3_rows=["A2"])
    # A82: needs-look -> decided from SASS
    k = find(records, "triton", "09_persistent_matmul_kernels.py:174", "09_persistent_matmul_kernels.py:208", fam="ld")
    setv(records[k], "model-only",
         "WAR on the reused TMEM-address slot at PTX level, but in the shipped cubin every thread consumes the slot value "
         "before the barrier: LDS R2 @0240 sets scoreboard SB1 and R2UR UR9, R2 @0250 waits on SB1 before "
         "BAR.SYNC 0x0 @0260, so the read has returned before any route to the load partition's TMA (UTMALDG @3520/@3540).",
         ["corpus/out/triton/matmul_persistent_ws.sm_100a.ptx:64", "corpus/out/triton/matmul_persistent_ws.sm_100a.ptx:65",
          "corpus/out/triton/matmul_persistent_ws.sm_100a.ptx:495", "corpus/out/triton/src/09_persistent_matmul_kernels.py:174",
          "corpus/out/triton/src/09_persistent_matmul_kernels.py:208"],
         "ported from checker-triage.md A82 (needs-look), re-triaged in P8", F_BY, hw="no",
         hw_note="SASS (cuobjdump of corpus/out/triton/matmul_persistent_ws.sm_100a.cubin): LDS ctrl wr=SB1, R2UR ctrl wait=0b10 (SB1) before BAR.SYNC; P3's 'pending at BAR.SYNC' missed the R2UR",
         mor="reg-consumed", p3_rows=["A82"])

    # ---------------- ThunderKittens
    RC = "third_party/thunderkittens/kernels/rotary/rotary.cu"
    LC = "third_party/thunderkittens/prototype/lcsf/lcsf.cuh"
    k = find(records, "thunderkittens", "rotary.cu:80", "rotary.cu:49")
    setv(records[k], "candidate",
         "WAR on the input ring slot: the consumers ldmatrix the slot (:80) and arrive on inputs_finished (:81); the producer "
         "waits on it and TMA-reloads the same slot with no fence. In SASS ptxas moved the arrive above the conversions, so "
         "the last loads are still pending at the arrive.",
         [f"{RC}:80", f"{RC}:81", f"{RC}:49", f"{LC}:151", f"{LC}:153", f"{LC}:116"],
         "bughunt.md ThunderKittens rotary", BH_BY, hw="yes",
         hw_note="SASS: 4/4 (rotary_template<64>, arrive @13a0) and 6/8 (<128>, @1e70) loads not waited at the arrive; H100 stress: 0 weak in 765 quiet launches (results/stress-tk-rotary.md, valid null; not tested under stress)")
    k = find(records, "thunderkittens", "rotary.cu:104", "rotary.cu:49")
    setv(records[k], "fp-disjoint",
         "The stmatrix writes output_smem (:104); the TMA reload writes input_smem: separate allocations of the lcsf "
         "shared_allocator.",
         [f"{RC}:104", f"{RC}:49", f"{RC}:21", f"{RC}:22", f"{LC}:63", f"{LC}:64"],
         "bughunt.md ThunderKittens rotary", BH_BY, hw="no", hw_note="n/a: false positive",
         cause="other", detail="address: separate shared_allocator allocations (output vs input blocks)")

    MC = "third_party/thunderkittens/kernels/mamba2/mamba2.cu"
    loads = {"mamba2.cu:70": ("q", ":70"), "mamba2.cu:71": ("k", ":71"), "mamba2.cu:74": ("v[i]", ":74"), "mamba2.cu:75": ("a[i]", ":75")}
    alloc_ev = [f"{LC}:62", f"{LC}:63", f"{LC}:64", f"{MC}:23", f"{MC}:33"]
    for tgt, (member, line) in loads.items():
        # ld@102: input.a reads (copy into the cumsum scratch) + scratch a_cumsum reads
        k = find(records, "thunderkittens", "mamba2.cu:102", tgt, cls="r->async-w")
        if member == "a[i]":
            setv(records[k], "model-only",
                 "WAR on input.a: warpgroup::copy (:102) reads input.a[wg] (ld.f32, PTX 1813) and stores the value to "
                 "scratch.a_cumsum (st.f32, PTX 1815): the store needs the loaded value, so the read has returned before "
                 "warpgroup::sync (:103) and long before arrive(inputs_finished) (:194) and the producer's reload (:75). The "
                 "group's other sources read scratch.a_cumsum (:108-:175), which no TMA writes.",
                 [f"{MC}:102", f"{MC}:103", f"{MC}:194", f"{MC}:75", f"{MC}:108", f"{MC}:174"] + alloc_ev,
                 "new, P8 (bughunt.md: mamba2 not hand-checked)", F_BY, hw="unknown",
                 hw_note="SASS not checked; the read feeds a store before the barrier (data dependence)", mor="reg-consumed")
        else:
            setv(records[k], "fp-disjoint",
                 f"The sources read input.a[wg] (:102) and scratch.a_cumsum (:108-:175); the TMA load ({line}) writes input.{member}, "
                 "a different member of the input block, and no TMA writes the scratch block (a separate allocation).",
                 [f"{MC}:102", f"{MC}:108", f"{MC}{line}", f"{MC}:24", f"{MC}:27", f"{MC}:35"] + alloc_ev,
                 "new, P8 (bughunt.md: mamba2 not hand-checked)", F_BY, hw="no", hw_note="n/a: false positive",
                 cause="other", detail="address: separate members / allocations (ThunderKittens lcsf blocks)")
        # ld@120: local_decay reads of scratch.a_cumsum (warp layer)
        k = find(records, "thunderkittens", "mamba2.cu:120", tgt)
        setv(records[k], "fp-disjoint",
             f"The sources read scratch.a_cumsum (:120-:127, the decay matrix); the TMA load ({line}) writes input.{member}. "
             "The scratch block is a separate allocation that no TMA writes. (Witness at the warp layer.)",
             [f"{MC}:120", f"{MC}:127", f"{MC}{line}", f"{MC}:35"] + alloc_ev,
             "new, P8 (bughunt.md: mamba2 not hand-checked)", F_BY, hw="no", hw_note="n/a: false positive",
             cause="other", detail="address: separate members / allocations (ThunderKittens lcsf blocks)")
        # ld@171: warpgroup::load(k_reg, input.k)
        k = find(records, "thunderkittens", "mamba2.cu:171", tgt)
        if member == "k":
            setv(records[k], "model-only",
                 "WAR on input.k: warpgroup::load (:171, ldmatrix) reads input.k; the values are scaled (:178-:185) and stored "
                 "to scratch.k (:188) before warpgroup::sync (:189), so the reads have returned before arrive(inputs_finished) "
                 "(:194) and the producer's reload of input.k (:71).",
                 [f"{MC}:171", f"{MC}:188", f"{MC}:189", f"{MC}:194", f"{MC}:71"] + alloc_ev,
                 "new, P8 (bughunt.md: mamba2 not hand-checked)", F_BY, hw="unknown",
                 hw_note="SASS not checked; the loaded values feed a store before the barrier (data dependence)", mor="reg-consumed")
        else:
            setv(records[k], "fp-disjoint",
                 f"The source reads input.k (:171); the TMA load ({line}) writes input.{member}, a different member of the input block.",
                 [f"{MC}:171", f"{MC}{line}", f"{MC}:24", f"{MC}:25", f"{MC}:26", f"{MC}:27"] + alloc_ev,
                 "new, P8 (bughunt.md: mamba2 not hand-checked)", F_BY, hw="no", hw_note="n/a: false positive",
                 cause="other", detail="address: separate members / allocations (ThunderKittens lcsf blocks)")
        # st@102: writes of scratch.a_cumsum (:102, :110)
        k = find(records, "thunderkittens", "mamba2.cu:102", tgt, cls="w->async-w")
        setv(records[k], "fp-disjoint",
             f"The sources write scratch.a_cumsum (:102 copy, :110 scan); the TMA load ({line}) writes input.{member}. The scratch "
             "block is a separate allocation that no TMA writes.",
             [f"{MC}:102", f"{MC}:110", f"{MC}{line}", f"{MC}:35"] + alloc_ev,
             "new, P8 (bughunt.md: mamba2 not hand-checked)", F_BY, hw="no", hw_note="n/a: false positive",
             cause="other", detail="address: separate members / allocations (ThunderKittens lcsf blocks)")
        # st@162: scratch.kv, output.o, scratch.k stores
        k = find(records, "thunderkittens", "mamba2.cu:162", tgt)
        setv(records[k], "fp-disjoint",
             f"The sources write scratch.kv (:162), output.o (:166) and scratch.k (:188); the TMA load ({line}) writes "
             f"input.{member}. Scratch, input and output blocks are separate allocations (lcsf.cuh:62-64).",
             [f"{MC}:162", f"{MC}:166", f"{MC}:188", f"{MC}{line}"] + alloc_ev,
             "new, P8 (bughunt.md: mamba2 not hand-checked)", F_BY, hw="no", hw_note="n/a: false positive",
             cause="other", detail="address: separate members / allocations (ThunderKittens lcsf blocks)")

    # ---------------- DeepGEMM
    DG = "third_party/deepgemm/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh"
    lay = [f"{DG}:108", f"{DG}:109", f"{DG}:112", f"{DG}:116", f"{DG}:119"]
    tg = {"sm90_fp8_gemm_1d2d.cuh:192": "smem_a (TMA A)", "sm90_fp8_gemm_1d2d.cuh:195": "smem_sfa (TMA SFA)",
          "sm90_fp8_gemm_1d2d.cuh:200": "smem_b (TMA B)"}
    for tgt, what in tg.items():
        k = find(records, "deepgemm", "sm90_fp8_gemm_1d2d.cuh:286", tgt)
        if "sfa" in what:
            setv(records[k], "model-only",
                 "WAR on smem_sfa[stage]: scale_a = ld_shared(smem_sfa[stage]) (:301/:302), then empty_barrier_arrive (:323 via "
                 ":264) and the producer's TMA reload (:195). The values are first used after the arrive (:331), but ptxas "
                 "hoists the scale FMULs above WARPGROUP.DEPBAR and the arrive, and they wait on the loads. Fragile: correct "
                 "only because of ptxas's schedule. The smem_sfb reads (:286/:289) in the group are disjoint.",
                 [f"{DG}:301", f"{DG}:302", f"{DG}:323", f"{DG}:264", f"{DG}:195", f"{DG}:331", f"{DG}:286"] + lay,
                 "bughunt.md DeepGEMM (smem_sfa route)", BH_BY, hw="no",
                 hw_note="SASS: 0/2 loads pending at every arrive (FMULs wait on the loads' scoreboards); depends on ptxas's schedule",
                 mor="reg-consumed")
        else:
            setv(records[k], "fp-disjoint",
                 f"The sources read smem_sfb (:286/:289) and smem_sfa (:301/:302); the TMA load writes {what}, a different "
                 "fixed region of smem_buffer (:108-:119).",
                 [f"{DG}:286", f"{DG}:301", f"{DG}:{tgt.rsplit(':', 1)[1]}"] + lay,
                 "bughunt.md DeepGEMM (disjoint groups)", BH_BY, hw="no", hw_note="n/a: false positive",
                 cause="other", detail=ADDR_OFFS + " (DeepGEMM smem_buffer)")
        k = find(records, "deepgemm", "sm90_fp8_gemm_1d2d.cuh:247", tgt)
        setv(records[k], "fp-disjoint",
             f"st_shared(smem_sfb + i) (:247) writes smem_sfb, which only the math threads write and no TMA loads; the TMA load "
             f"writes {what}.",
             [f"{DG}:247", f"{DG}:{tgt.rsplit(':', 1)[1]}", f"{DG}:119"] + lay,
             "bughunt.md DeepGEMM (smem_sfb groups)", BH_BY, hw="no", hw_note="n/a: false positive",
             cause="other", detail=ADDR_OFFS + " (DeepGEMM smem_buffer)")
    k = find(records, "deepgemm", "sm90_fp8_gemm_1d2d.cuh:247", "sm90_fp8_gemm_1d2d.cuh:313")
    setv(records[k], "fp-disjoint",
         "smem_sfb writes (:247) -> wgmma (:313, program order): the wgmma reads A and B through descriptors (:307-:312), "
         "never smem_sfb, which lies after the A/B/SFA stages.",
         [f"{DG}:247", f"{DG}:313", f"{DG}:307", f"{DG}:308"] + lay,
         "bughunt.md DeepGEMM (smem_sfb groups)", BH_BY, hw="no", hw_note="n/a: false positive",
         cause="other", detail=ADDR_OFFS + " (DeepGEMM smem_buffer; wgmma descriptors)")
    k = find(records, "deepgemm", "sm90_fp8_gemm_1d2d.cuh:247", "sm90_fp8_gemm_1d2d.cuh:437")
    setv(records[k], "fp-disjoint",
         "smem_sfb writes (:247) -> the TMA store of smem_d (:437): smem_d is the first region of smem_buffer (:108), "
         "smem_sfb lies after the A/B/SFA stages (:119). (The D staging itself is fenced: cute::tma_store_fence before the "
         "named barrier.)",
         [f"{DG}:247", f"{DG}:437", f"{DG}:108", f"{DG}:119", f"{DG}:424"],
         "new, P8 (bughunt.md covers the smem_sfb groups)", F_BY, hw="no", hw_note="n/a: false positive",
         cause="other", detail=ADDR_OFFS + " (DeepGEMM smem_buffer)")

    # ---------------- FA3
    H = "third_party/flash-attention/hopper"
    M, E, K, T = f"{H}/mainloop_fwd_sm90_tma_gmma_ws.hpp", f"{H}/epilogue_fwd.hpp", f"{H}/flash_fwd_kernel_sm90.h", f"{H}/tile_scheduler.hpp"
    wg = {"mainloop_fwd_sm90_tma_gmma_ws.hpp:1169": "QK", "mainloop_fwd_sm90_tma_gmma_ws.hpp:1207": "QK",
          "mainloop_fwd_sm90_tma_gmma_ws.hpp:1212": "PV", "mainloop_fwd_sm90_tma_gmma_ws.hpp:1270": "PV"}
    tl = {"mainloop_fwd_sm90_tma_gmma_ws.hpp:753": "K", "mainloop_fwd_sm90_tma_gmma_ws.hpp:767": "V"}
    fa3_hw = "SASS: LDGSTS -> ARRIVES.LDGSTSBAR -> TRYWAIT -> HGMMA with no FENCE.VIEW.ASYNC (bughunt-fa3.md rows A/B); hardware probe mpa_ca never stale after a completed wait (reader a TMA store, not a wgmma)"
    for tgt, kind in wg.items():
        line = tgt.rsplit(":", 1)[1]
        k = find(records, "fa3", "mainloop_fwd_sm90_tma_gmma_ws.hpp:758", tgt)
        setv(records[k], "known-issue",
             f"PagedKVNonTMA: K/V (and Q) arrive by cp.async and are published through producer_commit(cpasync_barrier_arrive) "
             f"(:758/:772, Q :842) -> consumer_wait -> the {kind} wgmma (:{line}) with no proxy fence. PR "
             "Dao-AILab/flash-attention#3009 (open) names this path as 'Not changed'. Text level. Cross pairs (Q -> PV, V -> QK) "
             "in the group are disjoint.",
             [f"{M}:757", f"{M}:758", f"{M}:771", f"{M}:772", f"{M}:842", f"{M}:1082", f"{M}:{line}"],
             "bughunt-fa3.md row B", FA3_BY, hw="yes", hw_note=fa3_hw)
        k = find(records, "fa3", "mainloop_fwd_sm90_tma_gmma_ws.hpp:842", tgt)
        if kind == "QK":
            setv(records[k], "known-issue",
                 f"PackGQA: PackGQAManager::load_Q (:840) issues cp.async into sQ, cpasync_barrier_arrive(barrier_Q) (:842) and "
                 f"barrier_Q.arrive (:843); the MMA warp groups wait on barrier_Q (:1124) and run the QK wgmma (:{line}) with no "
                 "proxy fence. PR Dao-AILab/flash-attention#3009 (open). Text level.",
                 [f"{M}:840", f"{M}:842", f"{M}:843", f"{M}:1124", f"{M}:{line}", f"{H}/pack_gqa.h:118"],
                 "bughunt-fa3.md row A", FA3_BY, hw="yes", hw_note=fa3_hw)
        else:
            setv(records[k], "fp-disjoint",
                 f"bughunt-fa3.md row A lumped these 22 PV targets with the QK ones; the PV wgmma (:{line}) reads smem_v (and P "
                 "from registers, MmaPV_is_RS), never sQ, which the cp.async Q copies (:840-:842) write. Separate TensorStorage "
                 "members (:308-:313).",
                 [f"{M}:842", f"{M}:{line}", f"{M}:308", f"{M}:313"],
                 "bughunt-fa3.md row A (PV targets), re-triaged in P8", F_BY, hw="no", hw_note="n/a: false positive",
                 cause="other", detail=ADDR_STRUCT + " (FA3 sQ vs smem_v)")
        k = find(records, "fa3", "epilogue_fwd.hpp:258", tgt)
        setv(records[k], "fp-infeasible",
             "Epilogue stmatrix to sO (:258) -> the next tile's wgmma: every unfenced witness passes warp_scheduler_barrier_sync "
             "(:924), a bar.sync whose id is 8 + warp_group_idx (9 or 10), which the checker joins to bars 1, 5 and 8. The real "
             "route goes through the fence at epilogue_fwd.hpp:343 before barrier_O.arrive. The group's tile-scheduler "
             "sources (:767/:801) are disjoint (work_info_smem).",
             [f"{E}:258", f"{E}:264", f"{E}:341", f"{E}:343", f"{E}:346", f"{M}:924", f"{M}:936", f"{M}:857", f"{T}:767"],
             "bughunt-fa3.md rows D (+F)", FA3_BY, hw="no", hw_note="n/a: false positive",
             cause="named-barrier-wildcard", detail="dynamic named-barrier id (8 + warp_group_idx) joined to bars 1, 5 and 8")
        k = find(records, "fa3", "pack_gqa.h:193", tgt)
        setv(records[k], "fp-disjoint",
             f"store_O / store_zero (pack_gqa.h:193, from epilogue_fwd.hpp:362/:477) write global memory through make_gmem_ptr; "
             "the pointer passes through __shfl_sync, so the PTX store is generic ('maybe' shared). The wgmma reads shared memory.",
             [f"{H}/pack_gqa.h:185", f"{H}/pack_gqa.h:187", f"{H}/pack_gqa.h:193", f"{E}:362", f"{E}:477", f"{M}:{line}"],
             "bughunt-fa3.md row E", FA3_BY, hw="no", hw_note="n/a: false positive",
             cause="other", detail="address: global stores through a shuffled generic pointer ('maybe' shared)")
    for tgt, buf in tl.items():
        line = tgt.rsplit(":", 1)[1]
        k = find(records, "fa3", "tile_scheduler.hpp:807", tgt)
        setv(records[k], "fp-disjoint",
             f"The consumer's get_next_work reads work_info_smem (tile_scheduler.hpp:807, LDS.128 at 0x348d0); the TMA load "
             f"(:{line}) writes smem_{buf.lower()} below 0x34800. work_info_smem is smem_scheduler in PipelineStorage (flash_fwd_kernel_sm90.h:114).",
             [f"{T}:807", f"{T}:803", f"{T}:806", f"{K}:114", f"{M}:{line}"],
             "bughunt-fa3.md row F", FA3_BY, hw="no", hw_note="n/a: false positive",
             cause="other", detail=ADDR_STRUCT + " (FA3 scheduler slot vs tensors)")
        k = find(records, "fa3", "tile_scheduler.hpp:767", tgt)
        setv(records[k], "fp-disjoint",
             f"The producer writes work_info_smem (tile_scheduler.hpp:767/:801); the TMA load (:{line}) writes smem_{buf.lower()}. "
             "Separate PipelineStorage member (flash_fwd_kernel_sm90.h:114).",
             [f"{T}:767", f"{T}:801", f"{K}:114", f"{M}:{line}"],
             "bughunt-fa3.md row F", FA3_BY, hw="no", hw_note="n/a: false positive",
             cause="other", detail=ADDR_STRUCT + " (FA3 scheduler slot vs tensors)")
        k = find(records, "fa3", "mainloop_fwd_sm90_tma_gmma_ws.hpp:842", tgt)
        setv(records[k], "fp-disjoint",
             f"cp.async Q (:842) -> the TMA load of {buf} (:{line}): smem_q (0x16400-0x1E3FF) and smem_k/smem_v are separate "
             "TensorStorage members (:308-:313). The witness also crosses the [mbar] hub from barrier_Q's arrive (:843) to "
             "pipeline_k's empty wait (:750).",
             [f"{M}:842", f"{M}:843", f"{M}:750", f"{M}:{line}", f"{M}:308", f"{M}:313"],
             "bughunt-fa3.md row C", FA3_BY, hw="no", hw_note="n/a: false positive",
             cause="other", detail=ADDR_STRUCT + " (FA3 sQ vs smem_k/smem_v); witness via the [mbar] hub join")
        k = find(records, "fa3", "epilogue_fwd.hpp:258", tgt)
        setv(records[k], "fp-infeasible",
             f"Epilogue stmatrix to sO (:258) -> the next tile's TMA load of {buf} (:{line}): as the wgmma rows, the only unfenced "
             "routes go through the dynamic-id warp_scheduler_barrier_sync (:924) joined to bars 1, 5 and 8; the executed route "
             "passes the fence at epilogue_fwd.hpp:343 and barrier_O (:346 -> :857). Also K is disjoint from sO.",
             [f"{E}:258", f"{E}:343", f"{E}:346", f"{M}:857", f"{M}:924", f"{M}:{line}"],
             "bughunt-fa3.md row D", FA3_BY, hw="no", hw_note="n/a: false positive",
             cause="named-barrier-wildcard", detail="dynamic named-barrier id (8 + warp_group_idx) joined to bars 1, 5 and 8")
        k = find(records, "fa3", "pack_gqa.h:193", tgt)
        setv(records[k], "fp-disjoint",
             "store_O / store_zero (pack_gqa.h:193) are global stores through a shuffled generic pointer; the TMA load writes "
             "shared memory.",
             [f"{H}/pack_gqa.h:185", f"{H}/pack_gqa.h:187", f"{H}/pack_gqa.h:193", f"{M}:{line}"],
             "bughunt-fa3.md row E", FA3_BY, hw="no", hw_note="n/a: false positive",
             cause="other", detail="address: global stores through a shuffled generic pointer ('maybe' shared)")

    # ---------------- hw_window per file for the TileLang FA candidates (SASS checked on fa_fwd only)
    for k, rec in records.items():
        if k[0] == "tilelang" and rec.get("category") == "candidate" and "fa_fwd.sm_100a" not in rec["file_list"]:
            rec["hw_window"] = "unknown"
            rec["hw_note"] = ("SASS not checked for this file (bughunt.md: fa_fwd_causal and fa_fwd_perf have the same "
                              "groups, SASS checked on fa_fwd only); B200 stress was run on fa_fwd only")


def finish(records):
    out = []
    for k in sorted(records, key=P.key_str):
        rec = records[k]
        rec.setdefault("hw_window", "unknown")
        rec.setdefault("hw_note", "")
        if rec.get("category") in P.FP_CATEGORIES and not rec.get("cause"):
            raise SystemExit(f"no cause: {rec['key_str']}")
        if not rec.get("category"):
            raise SystemExit(f"no verdict: {rec['key_str']}")
        if rec.get("mixed_p3"):
            raise SystemExit(f"unresolved mixed P3 rows: {rec['key_str']} {rec['mixed_p3']}")
        # field order
        order = ["key_str", "key", "block", "category", "model_only_reason", "cause", "cause_detail", "reason",
                 "evidence", "hw_window", "hw_note", "source", "p3_rows", "checked_by", "files", "entries", "pairs",
                 "findings", "file_list", "layers", "source_sites", "split"]
        r = {f: rec[f] for f in order if f in rec}
        r.update({f: v for f, v in rec.items() if f not in r})
        out.append(r)
    return out


if __name__ == "__main__":
    res, groups, records = build()
    # mixed P3 rows whose verdicts agree up to severity (A49+A61): most serious wins, note it
    hand(records, res)
    for k, rec in records.items():
        if rec.get("mixed_p3"):
            vals = rec["mixed_p3"]
            rec["reason"] += (" (This group also holds pairs of P3 rows " + ", ".join(f"{r} ({c})" for r, c in sorted(vals.items()))
                              + "; the category is the most serious one.)")
            del rec["mixed_p3"]
    out = finish(records)
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/results/known-bugs-triage.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print(len(out), "records", Counter(r["category"] for r in out))

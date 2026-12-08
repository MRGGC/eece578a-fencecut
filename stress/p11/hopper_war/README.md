# hopper_war: bug candidate C3 (ThunderKittens rotary's proxy WAR on H100), job J1

J1 is pre-registered in `results/p11-prereg.md`. The bundle contract is `../README.md`. Static results (SASS gates, co-residency arithmetic) are in `STATIC.md`.

## What J1 measures

| component | role | arms | conditions |
|---|---|---|---|
| `i3529` | existence control: TileLang #3529's reproducer (0.1.15 codegen) | `none` (fast math as generated), `fenced`, `precise` | quiet |
| `twin_{tight,rotary}_{quiet,W}` | `war_ldsm`, a twin of rotary's input-ring hand-off (LDSM.x4 → lane-0 arrive → TMA reload of the slot), NLD 4 and 8 | `none`, `fenced` | quiet; W (7 stress warps, CPSC 521 mode 1) |
| `litmus_W` | known-weak anchor: tma-litmus `war` under W, its own runner and frozen cubins | `none`, `pf_r` | W |
| `pilot` | can an 8-register traffic CTA run beside a TK rotary CTA? (%globaltimer flag gate, stream overlap, event time) | 5 configurations | X |
| `twin_rotary_X` | the as-rotary twin with that traffic kernel on a second stream; runs only if the pilot overlapped | `none`, `fenced` | X |

**Controls:**
- #3529:
  - golden: a fenced launch, 0 wrong;
  - inject: one X element changed, exactly that output wrong;
  - NaN prefill on every launch.
- Twin:
  - inject (k/k): a 16-B chunk of a source tile is set to the reload's pattern; the launch must show exactly the predicted bad registers, all classed stale;
  - golden: a fenced launch, 0 bad;
  - a timeout counter in every spin loop.

## Files

| file | what |
|---|---|
| `issue3529_kernel.py`, `gen3529.py`, `build3529.py`, `sass3529.py` | #3529: the kernel (verbatim), TileLang lowering, two-step build with the `fenced` PTX edit, SASS gate |
| `war_ldsm.cu`, `traffic.cuh`, `traffic.cu`, `build_twin.sh`, `sass_twin.py` | the twin, condition X's traffic kernel, and their build (+ the tma-litmus anchor cubins); gates T1–T5, X1, X2, A1 |
| `pilot_rotary.cu`, `build_pilot.sh` | the co-residency pilot: TK `rotary.cu` included unchanged + `traffic.cuh`, built in the CUDA 13.5 container like the bug hunt's stress builds |
| `sasswin.py` | scoreboard windows at a release (pending loads, distances, fence detection, multiset comparison) |
| `cudrv.py` | ctypes CUDA driver binding, copied from `stress/tilelang_fa/cudrv.py`. Adds bf16 tensor maps, mapped host memory, ctx sync, and a host-side tensor-map rule check |
| `comp_3529.py`, `comp_twin.py`, `comp_litmus.py`, `comp_pilot.py` | J1 components (stdlib; one JSON each, rewritten atomically) |
| `run.py` | the bundle's entry point |
| `pack.py` | builds `build/stress/p11/hopper_war/bundle/` and refuses unless every gate passes on the shipped binaries |

## Rebuild

Run from the repo root. `free -m` must show ≥ 8000 MB available. Every compile goes through `scripts/heavy.sh` and `scripts/capped.sh`.

```
scripts/heavy.sh scripts/capped.sh -m 6G third_party/venvs/tilelang-0.1.15/bin/python stress/p11/hopper_war/gen3529.py
.venv/bin/python stress/p11/hopper_war/build3529.py && .venv/bin/python stress/p11/hopper_war/sass3529.py
stress/p11/hopper_war/build_twin.sh         # twin + traffic cubins (local nvcc), tma-litmus war/util (container)
stress/p11/hopper_war/build_pilot.sh        # pilot binary (container), SASS, ldd in the worker image
.venv/bin/python stress/p11/hopper_war/sass_twin.py
python3 stress/p11/hopper_war/pack.py
cd build/stress/p11/hopper_war/bundle && python3 run.py --out /tmp/…/dry_out --dry   # laptop dry run; keep out/ outside the bundle
```

## Submitting J1

```
python3 runpod/client.py run --gpu h100 --bundle build/stress/p11/hopper_war/bundle --timeout 240 -- python3 run.py --out out
```

**Time budget:**
- Smoke: ≤ 20 s. Components run in this order, each with its cap: i3529 6 s, twin_rotary_quiet 6 s, twin_rotary_W 6 s, twin_tight_W 6 s, pilot 8 s, litmus_W 10 s. A component starts only if its whole cap fits before 20 s. Any component that does not fit is recorded as `deadline`; the litmus anchor, a harness proven on H100, is usually the one left out.
- Main deadline: 232 s, with these component caps:
  - i3529: 18 s;
  - each twin cell: 24 s;
  - litmus: 38 s;
  - pilot: 40 s;
  - twin under X: 18 s.
- Caps shrink to the time left.
- Expected execution is about 140 s.

**Cost at $0.0016361/s:**
- expected: about (140 + 26 s cold start) → $0.27;
- maximum execution: (240 + 26) → $0.44;
- client worst case: (240 + 65) → $0.50.

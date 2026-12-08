# Bug-candidate report drafts

These are drafts only; none has been posted on GitHub. The author reads each draft, chooses what to post, and posts it by hand. Each draft has an internal header (evidence, checks, confidence, open questions) above the text to paste.

| candidate | draft | patch | hardware section | status | posted (link, date) | response |
|---|---|---|---|---|---|---|
| C1 + C1b CUTLASS ex77 FMHA `correction_empty` (spec-level + an ordering bug by the text) | `cutlass_ex77.md` (one `[BUG]` issue for both; usable as a PR body) | `../candidate-patches/cutlass_ex77.diff` (FMHA fwd only, built; posted diff); MLA twin named in the text, two-file variant `cutlass_ex77.with-mla-unbuilt.diff` (not built) | done: null on B200 (0 / 1.3e8 stage-0; 0 / 7.1e6 C1b windows, retrospective) | draft, reviewed, must-fix applied; not posted | | |
| C3 ThunderKittens rotary (spec-level) | `tk_rotary.md` | `../candidate-patches/tk_rotary.diff` | done (J1, H100): #3529 control 4,662/4,662 wrong; rotary-shaped twin stale only with an immediate reload under in-CTA stress, 0 with rotary's timing; rotary 0/765 quiet | draft, reviewed, must-fix applied, hardware filled; not posted | | |
| C4 FlashInfer general MSA decode (calibrated null) | `flashinfer_general.md`, text B (informational note; text A deleted under the null) | `../candidate-patches/flashinfer_general.diff` (proposed: 4 fences + `after_thread_sync` after `:1131`, not measured); `flashinfer_general.measured.diff` (what J2-J3 ran) | done (J2-J3, 2 B200s): general 0/319,988 per shape at 6 shapes; #6138 pre-fix control 36 (b64) and 389 (b128) of 69,988 | draft, reviewed, must-fix applied, hardware filled; text B; not posted | | |

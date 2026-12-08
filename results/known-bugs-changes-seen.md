### Predicate-method name resolution (before; findings' instructions vs distinct names)

| bug | arch | afters | entry | instructions | names |
|---|---|---|---|---|---|
| a5_fa3_3009 | sm_90a | after | `Lb1ELb1ELb0ELb1ELb1EEEEEEEEEvNT_6ParamsE` | 143 | 1 |
| a5_fa3_3009 | sm_90a | after | `Lb1ELb1ELb0ELb1ELb1EEEEEEEEEvNT_6ParamsE` | 82 | 1 |
| b1_triton_7262 | sm_90a | after | `persistent_rmsnorm_tma` | 205 | 2 |
| b1_triton_7262 | sm_100a | after | `persistent_rmsnorm_tma` | 205 | 2 |
| b4_tilelang_1850 | sm_90a | after | `gemm_kernel` | 18 | 9 |
| b6_triton_6405 | sm_100a | after | `matmul_kernel` | 237 | 5 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 92 | 35 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 81 | 29 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 84 | 35 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 96 | 29 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 92 | 35 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 86 | 29 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 92 | 35 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 91 | 29 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 92 | 35 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 96 | 29 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 92 | 35 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 101 | 29 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 92 | 35 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 87 | 29 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 92 | 35 |
| h3_deepep_642 | sm_90a | after_first | `3_PKvPKlPKfPKiS8_S4_PlS4_iS4_iiiiiiiiiib` | 87 | 29 |

### Predicted Changes observed

| bug | arch | # | reading | direction | after | observed | note |
|---|---|---|---|---|---|---|---|
| a1_tilelang_2634 | sm_90a | 0 | relaxed | disappears | after | yes | WAR: the consumer's generic reads of B_s / E_s, then the producer's TMA reload after the empty-barrier hand-of |
| a1_tilelang_2634 | sm_90a | 1 | relaxed | disappears | after | yes | WAW: the consumer's st.shared to B_s (and E_s, which the address analysis cannot separate from the TMA tiles), |
| a1_tilelang_2634 | sm_90a | 2 | strict | disappears | after | yes | the consumer's ld.shared of E_s (E_local, after the last bar.sync) handed off by the empty-barrier arrive: 0.1 |
| a5_fa3_3009 | sm_90a | 0 | relaxed | disappears | after | **no** | Q copies -> TMA K/V loads (w->async-w, may-alias; fp-disjoint in P3, bughunt-fa3 row C): the producer's new fe |
| a5_fa3_3009 | sm_90a | 1 | relaxed | disappears | after | **no** | Q copies -> PV wgmma (reads sV; disjoint in reality): blocked by the same fence |
| a5_fa3_3009 | sm_90a | 2 | strict | disappears | after | yes | the Q cpasync_mbar source's one 'unfixable' finding (at the first TMA K load, M:815, in the model); the after' |
| a5_fa3_3009 | sm_90a | 3 | issuer | disappears | after | **no** | issuer findings at the TMA K/V loads and PV wgmma whose sources include the Q copies: they remain after the fi |
| a5_fa3_3009 | sm_90a | 4 | issuer | appears | after | **no** | the same issuer findings, Q source now the cp.async.wait_all |
| b2_flashinfer_6138 | sm_100a | 0 | relaxed | appears | after | **no** | not a new pair: the before's Relaxed finding at each of the four MMAs minus the fixed K/P/V sources. The rest  |
| b4_tilelang_1850 | sm_90a | 0 | relaxed | disappears | after | yes | line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move |
| b4_tilelang_1850 | sm_90a | 1 | relaxed | appears | after | yes | line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move |
| b4_tilelang_1850 | sm_90a | 2 | strict | disappears | after | yes | line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move |
| b4_tilelang_1850 | sm_90a | 3 | strict | appears | after | yes | line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move |
| b4_tilelang_1850 | sm_90a | 4 | issuer | disappears | after | yes | line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move |
| b4_tilelang_1850 | sm_90a | 5 | issuer | appears | after | yes | line-shift artifact: the epilogue is unfenced in both versions; only its .cu lines move |
| b5_flashinfer_7428 | sm_100a | 0 | relaxed | disappears | after | yes | cluster scope: the same SFB completions reach the SFA tcgen05.cp (address-insensitive pairing; SFA itself is T |
| b5_flashinfer_7428 | sm_100a | 1 | relaxed | disappears | after | yes | cluster scope: SFB completions -> the block-scaled tcgen05.mma.cta_group::2 (it reads A/B shared memory, not S |
| b5_flashinfer_7428 | sm_100a | 2 | relaxed | disappears | after | yes | CTA scope: SFB completions -> sfb_full -> MMA warp -> tcgen05.commit mma_full -> epilogue -> bar 7 -> TMA stor |
| b5_flashinfer_7428 | sm_100a | 3 | strict | disappears | after | yes | CTA scope: the Strict hand-off of each SFB completion at its sfb_full arrive (a hand-off finding's scope follo |
| h1_torchao_4278 | sm_90a | 0 | relaxed | appears | after | yes | false positive of the bar 0 hub: thread 0's bookkeeping stores (:95/:97 via find_group, :694-696) reach the TM |
| h1_torchao_4278 | sm_90a | 1 | issuer | appears | after | yes | the site's own Issuer finding (also the after Issuer cell): thread 0 has no fence between the acquire bar :788 |
| h1_torchao_4278 | sm_90a | 2 | strict | disappears | after | yes | the site's own Strict handoff (st :783 -> bar :788), fixed (also the Strict cells) |
| h1_torchao_4278 | sm_90a | 3 | relaxed | appears | after | yes | bar 0 hub false positive, as in the simple kernel: bookkeeping stores (:95/:97 via find_group inlined at :190, |
| h1_torchao_4278 | sm_90a | 4 | relaxed | disappears | after | yes | before: the scatter st :314 -> in(bar :319) -> hub -> out(bar :255 in load_chunk) -> next TMA load into the sa |
| h1_torchao_4278 | sm_90a | 5 | strict | disappears | after | yes | the site's own Strict handoff (st :314 -> bar :319), fixed (also the Strict cells) |
| h1_torchao_4278 | sm_90a | 6 | issuer | appears | after | yes | the site's own Issuer finding (also the after Issuer cell): via the acquire bar :321 |
| h1_torchao_4278 | sm_90a | 7 | issuer | appears | after | yes | two Issuer findings (r->async-w and w->async-w) on the next TMA load via the new unfenced acquire bar :321 (be |
| h1_torchao_4278 | sm_100a | 0 | relaxed | appears | after | yes | false positive of the bar 0 hub: thread 0's bookkeeping stores (:95/:97 via find_group, :694-696) reach the TM |
| h1_torchao_4278 | sm_100a | 1 | issuer | appears | after | yes | the site's own Issuer finding (also the after Issuer cell): thread 0 has no fence between the acquire bar :788 |
| h1_torchao_4278 | sm_100a | 2 | strict | disappears | after | yes | the site's own Strict handoff (st :783 -> bar :788), fixed (also the Strict cells) |
| h1_torchao_4278 | sm_100a | 3 | relaxed | appears | after | yes | bar 0 hub false positive, as in the simple kernel: bookkeeping stores (:95/:97 via find_group inlined at :190, |
| h1_torchao_4278 | sm_100a | 4 | relaxed | disappears | after | yes | before: the scatter st :314 -> in(bar :319) -> hub -> out(bar :255 in load_chunk) -> next TMA load into the sa |
| h1_torchao_4278 | sm_100a | 5 | strict | disappears | after | yes | the site's own Strict handoff (st :314 -> bar :319), fixed (also the Strict cells) |
| h1_torchao_4278 | sm_100a | 6 | issuer | appears | after | yes | the site's own Issuer finding (also the after Issuer cell): via the acquire bar :321 |
| h1_torchao_4278 | sm_100a | 7 | issuer | appears | after | yes | two Issuer findings (r->async-w and w->async-w) on the next TMA load via the new unfenced acquire bar :321 (be |
| h2_fbgemm_hstu_5637 | sm_90a | 0 | relaxed | disappears | after | yes | transpose ldmatrix/stmatrix -> the TMA loads of K and Q (may-alias: the transpose touches sV/sVt, these write  |
| h2_fbgemm_hstu_5637 | sm_90a | 1 | relaxed | disappears | after | yes | stmatrix sVt -> the QK wgmma (reads sQ/sK; may-alias): blocked by the same fence |
| h2_fbgemm_hstu_5637 | sm_90a | 2 | issuer | disappears | after | yes | issuer findings at the K/Q TMA loads whose source set includes the transpose: the elected producer thread now  |
| h3_deepep_642 | sm_90a | 0 | relaxed | disappears | after | yes | the site (also the Relaxed cells) |
| h3_deepep_642 | sm_90a | 1 | strict | disappears | after | yes | the site's handoff (decode reads, cast_info :1092 and log_amax/amin :1102/:1103 -> arrive :1118) |
| h3_deepep_642 | sm_90a | 2 | relaxed | disappears | after | yes | hub artifact: the receive-phase reads reached the send phase's TMA loads (which run earlier) through arrive(em |
| h3_deepep_642 | sm_90a | 3 | relaxed | appears | after | **no** | source-set churn, not a new route: the same send-load finding keeps only the producer's cast_info read :1059 o |
| h3_deepep_642 | sm_90a | 4 | relaxed | disappears | after_first | yes | the site (also the Relaxed cells) |
| h3_deepep_642 | sm_90a | 5 | issuer | disappears | after_first | yes | the site: every issuer finding on the receive load (via the empty wait :1045, the warp syncs, the named barrie |
| h3_deepep_642 | sm_90a | 6 | relaxed | disappears | after_first | yes | the producer's own cast_info read :1059 (and the send phase's ld.shared :580) before its TMA load, program ord |
| h3_deepep_642 | sm_90a | 7 | relaxed | disappears | after_first | yes | logfmt_check_amaxmin's st.shared :660/:661/:668 (other producer lanes, through __syncwarp :669) and the send p |
| h3_deepep_642 | sm_90a | 8 | issuer | disappears | after_first | yes | the issuer and same-thread findings of the same stores |
| h3_deepep_642 | sm_90a | 9 | issuer | disappears | after_first | yes | same-thread (the cast_info read :1059 -> TMA load) |
| h3_deepep_642 | sm_90a | 10 | strict | disappears | after_first | yes | handoff of the producer's read :1059 to its own arrive.expect_tx :1065: the fence now sits between |
| h3_deepep_642 | sm_90a | 11 | strict | disappears | after_first | yes | same-thread (:1059 -> TMA load) |
| h3_deepep_642 | sm_90a | 12 | relaxed | disappears | after_first | yes | source-set churn on the send-load hub artifact: :1059 is now fenced before every release |
| h3_deepep_642 | sm_90a | 13 | relaxed | appears | after_first | yes | the same send-load hub artifact with only the decode reads left in its source set |
| h3_deepep_642 | sm_100a | 0 | relaxed | disappears | after | yes | the site (also the Relaxed cells) |
| h3_deepep_642 | sm_100a | 1 | strict | disappears | after | yes | the site's handoff (decode reads, cast_info :1092 and log_amax/amin :1102/:1103 -> arrive :1118) |
| h3_deepep_642 | sm_100a | 2 | relaxed | disappears | after | yes | hub artifact: the receive-phase reads reached the send phase's TMA loads (which run earlier) through arrive(em |
| h3_deepep_642 | sm_100a | 3 | relaxed | appears | after | **no** | source-set churn, not a new route: the same send-load finding keeps only the producer's cast_info read :1059 o |
| h3_deepep_642 | sm_100a | 4 | relaxed | disappears | after_first | yes | the site (also the Relaxed cells) |
| h3_deepep_642 | sm_100a | 5 | issuer | disappears | after_first | yes | the site: every issuer finding on the receive load (via the empty wait :1045, the warp syncs, the named barrie |
| h3_deepep_642 | sm_100a | 6 | relaxed | disappears | after_first | yes | the producer's own cast_info read :1059 (and the send phase's ld.shared :580) before its TMA load, program ord |
| h3_deepep_642 | sm_100a | 7 | relaxed | disappears | after_first | yes | logfmt_check_amaxmin's st.shared :660/:661/:668 (other producer lanes, through __syncwarp :669) and the send p |
| h3_deepep_642 | sm_100a | 8 | issuer | disappears | after_first | yes | the issuer and same-thread findings of the same stores |
| h3_deepep_642 | sm_100a | 9 | issuer | disappears | after_first | yes | same-thread (the cast_info read :1059 -> TMA load) |
| h3_deepep_642 | sm_100a | 10 | strict | disappears | after_first | yes | handoff of the producer's read :1059 to its own arrive.expect_tx :1065: the fence now sits between |
| h3_deepep_642 | sm_100a | 11 | strict | disappears | after_first | yes | same-thread (:1059 -> TMA load) |
| h3_deepep_642 | sm_100a | 12 | relaxed | disappears | after_first | yes | source-set churn on the send-load hub artifact: :1059 is now fenced before every release |
| h3_deepep_642 | sm_100a | 13 | relaxed | appears | after_first | **no** | the same send-load hub artifact with only the decode reads left in its source set |

Predicted Changes observed: 58/66 (bug x arch x Change)

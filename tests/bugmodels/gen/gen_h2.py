"""Generate the H2 PTX models (before / after) from one template; after = the patch's line shift
(+1 for M lines >= 636) plus the fence at M:636 inside do_transpose_V."""
import re, sys

T = r'''// PTX model of h2_fbgemm_hstu_5637 (FBGEMM PR #5637), version `@VER@`: FBGEMM 3c4ae35,
// fbgemm_gpu/experimental/hstu/src/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp (M) + epilogue_fwd_sm90_tma.hpp (E),
// the FP8 forward kernel compute_attn_ws_fp8 (hdim 128, e4m3, no rab, no mask: the non-causal
// branch of load_fp8 / mma_fp8, kStages 2, Delay_V_release false). Hand-written (agent D, P8 wave 1a);
// `.loc` lines are the upstream files' own lines.@AFTERNOTE@
//   producer warp group (load_fp8): TMA K (:718) -> QueryEmpty bar.sync (:736) -> TMA Q (:852), TMA V
//     (:861) -> barrier_O.wait (:871) -> V wait (:873) -> do_transpose_V (:874: ldmatrix sV :72,
//     stmatrix sVt :84, ProducerWG bar.sync :636) -> vt producer_commit (:875) -> V consumer_release
//     (:876) -> extra iteration { TMA K (:887), TMA V (:904), V wait, transpose (:913), commit, release }
//     -> main loop { TMA K (:926), TMA V (:943), V wait (:951), vt acquire (:952), transpose (:953),
//     commit (:954), release (:955) };
//   MMA warp groups (mma_fp8): mma_init QueryEmpty bar.arrive (:1052) -> barrier_Q wait (:1447) ->
//     K wait (:1453) -> QK wgmma (:1457) -> barrier_O.arrive (:1466) -> release K (:1472) -> vt wait
//     (:1548) -> PV wgmma (:1549, RS: B = sVt) -> release vt (:1552) -> extra iteration (QK :1640,
//     PV :1686) -> main loop (QK :1771, PV :1821) -> QueryEmpty bar.arrive (:1830) -> store_fp8:
//     ValueEmpty bar.sync (E:176), st.shared sO (E:177; sO aliases sVt), fence (E:178), Epilogue
//     bar.sync (E:187), write_tiled ld.shared sO + st.global (utils.h:400).
// Not modelled: the warp-scheduler named barriers (dynamic ids), the tile scheduler's smem,
// load_tail; one instruction stands for each unrolled group.
.version 9.5
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 smem[];

.visible .entry hstu_flash_compute_attn_ws_fp8_hdim128_e4m3(
	.param .u64 p_O,
	.param .u64 p_tmapQ,
	.param .u64 p_tmapK,
	.param .u64 p_tmapV,
	.param .u32 p_nblocks,
	.param .u32 p_ntiles
)
.maxntid 384, 1, 1
{
	.reg .pred 	%p<40>;
	.reg .b32 	%r<120>;
	.reg .b64 	%rd<40>;
	.reg .f32 	%f<9>;

	.loc	2 400 3
	ld.param.u64 	%rd1, [p_O];
	ld.param.u64 	%rd2, [p_tmapQ];
	ld.param.u64 	%rd3, [p_tmapK];
	ld.param.u64 	%rd4, [p_tmapV];
	ld.param.u32 	%r1, [p_nblocks];
	ld.param.u32 	%r2, [p_ntiles];
	mov.u32 	%r3, %tid.x;
	mov.u32 	%r4, smem;              // sQ
	add.s32 	%r5, %r4, 16384;        // sK, 2 stages
	add.s32 	%r6, %r4, 49152;        // sV, 2 stages
	add.s32 	%r7, %r4, 81920;        // sVt = smem_v_out, 2 stages (sO aliases it)
	add.s32 	%r8, %r4, 114688;       // barrier_Q
	add.s32 	%r9, %r8, 8;            // barrier_O
	add.s32 	%r10, %r8, 16;          // K full
	add.s32 	%r11, %r8, 32;          // K empty
	add.s32 	%r12, %r8, 48;          // V full
	add.s32 	%r13, %r8, 64;          // V empty
	add.s32 	%r14, %r8, 80;          // Vt full (PipelineAsync)
	add.s32 	%r15, %r8, 96;          // Vt empty
	shr.u32 	%r16, %r3, 7;           // warp group
	setp.eq.s32 	%p1, %r3, 0;
	@!%p1 bra 	$L__INIT;
	.loc	2 452 5
	mbarrier.init.shared::cta.b64 	[%r8], 1;
	mbarrier.init.shared::cta.b64 	[%r9], 1;
	mbarrier.init.shared::cta.b64 	[%r10], 1;
	mbarrier.init.shared::cta.b64 	[%r11], 256;
	mbarrier.init.shared::cta.b64 	[%r12], 1;
	mbarrier.init.shared::cta.b64 	[%r13], 128;
	mbarrier.init.shared::cta.b64 	[%r14], 128;
	mbarrier.init.shared::cta.b64 	[%r15], 256;
$L__INIT:
	fence.mbarrier_init.release.cluster;
	bar.sync 	0;
	mov.u32 	%r17, 0;                // work_idx
	mov.u32 	%r18, 0;                // phase
	setp.ne.s32 	%p2, %r16, 0;
	@%p2 bra 	$L__CONSUMER;

	// ---------------- producer warp group: CollectiveMainloopFwd::load_fp8
	setp.eq.s32 	%p3, %r3, 0;            // warp_idx_in_warpgroup == 0 && lane_predicate
	mul.lo.s32 	%r19, %r3, 16;
	add.s32 	%r20, %r6, %r19;        // this thread's sV slice
	add.s32 	%r21, %r7, %r19;        // this thread's sVt slice
$L__PTILE:
	.loc	1 716 5
	@!%p3 bra 	$L__PQE;
	.loc	1 717 7
$L__PKE0:
	mbarrier.try_wait.parity.shared::cta.b64 	%p4, [%r11], %r18;
	@!%p4 bra 	$L__PKE0;
	mbarrier.arrive.expect_tx.shared::cta.b64 	%rd5, [%r10], 16384;
	.loc	1 718 7
	.loc	3 80 5, function_name $L__info_string0, inlined_at 1 718 7
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r5], [%rd3, {%r17, %r17}], [%r10];
$L__PQE:
	.loc	1 736 5
	mov.u32 	%r22, 8;
	mov.u32 	%r23, 384;
	bar.sync 	%r22, %r23;
	.loc	1 850 7
	@!%p3 bra 	$L__PWO0;
	.loc	1 851 9
	mbarrier.arrive.expect_tx.shared::cta.b64 	%rd6, [%r8], 16384;
	.loc	1 852 9
	.loc	3 80 5, function_name $L__info_string0, inlined_at 1 852 9
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r4], [%rd2, {%r17, %r17}], [%r8];
	.loc	1 860 9
$L__PVE0:
	mbarrier.try_wait.parity.shared::cta.b64 	%p5, [%r13], %r18;
	@!%p5 bra 	$L__PVE0;
	mbarrier.arrive.expect_tx.shared::cta.b64 	%rd7, [%r12], 16384;
	.loc	1 861 9
	.loc	3 80 5, function_name $L__info_string0, inlined_at 1 861 9
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r6], [%rd4, {%r17, %r17}], [%r12];
$L__PWO0:
	.loc	1 871 7
	xor.b32 	%r24, %r17, 1;
	and.b32 	%r24, %r24, 1;
$L__PWO:
	mbarrier.try_wait.parity.shared::cta.b64 	%p6, [%r9], %r24;
	@!%p6 bra 	$L__PWO;
	.loc	1 873 7
$L__PVF0:
	mbarrier.try_wait.parity.shared::cta.b64 	%p7, [%r12], %r18;
	@!%p7 bra 	$L__PVF0;
@TRANSPOSE:874@
	.loc	1 875 7
	.loc	6 1000 7, function_name $L__info_string2, inlined_at 1 875 7
	mbarrier.arrive.shared::cta.b64 	%rd8, [%r14];
	.loc	1 876 7
	.loc	6 1020 7, function_name $L__info_string3, inlined_at 1 876 7
	mbarrier.arrive.shared::cta.b64 	%rd9, [%r13];
	// extra iteration (kStages - 1 = 1), if n_block >= 0
	.loc	1 884 7
	mov.u32 	%r25, 1;
	setp.ge.s32 	%p8, %r25, %r1;
	@%p8 bra 	$L__PTEND;
	@!%p3 bra 	$L__PXV;
	.loc	1 886 11
$L__PKE1:
	mbarrier.try_wait.parity.shared::cta.b64 	%p9, [%r11], %r18;
	@!%p9 bra 	$L__PKE1;
	mbarrier.arrive.expect_tx.shared::cta.b64 	%rd10, [%r10], 16384;
	.loc	1 887 11
	.loc	3 80 5, function_name $L__info_string0, inlined_at 1 887 11
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r5], [%rd3, {%r25, %r17}], [%r10];
	.loc	1 903 11
$L__PVE1:
	mbarrier.try_wait.parity.shared::cta.b64 	%p10, [%r13], %r18;
	@!%p10 bra 	$L__PVE1;
	mbarrier.arrive.expect_tx.shared::cta.b64 	%rd11, [%r12], 16384;
	.loc	1 904 11
	.loc	3 80 5, function_name $L__info_string0, inlined_at 1 904 11
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r6], [%rd4, {%r25, %r17}], [%r12];
$L__PXV:
	.loc	1 912 9
$L__PVF1:
	mbarrier.try_wait.parity.shared::cta.b64 	%p11, [%r12], %r18;
	@!%p11 bra 	$L__PVF1;
@TRANSPOSE:913@
	.loc	1 914 9
	.loc	6 1000 7, function_name $L__info_string2, inlined_at 1 914 9
	mbarrier.arrive.shared::cta.b64 	%rd12, [%r14];
	.loc	1 915 9
	.loc	6 1020 7, function_name $L__info_string3, inlined_at 1 915 9
	mbarrier.arrive.shared::cta.b64 	%rd13, [%r13];
	// main loop: for (; n_block >= 0; --n_block)
	add.s32 	%r25, %r25, 1;
	setp.ge.s32 	%p12, %r25, %r1;
	@%p12 bra 	$L__PTEND;
$L__PLOOP:
	.loc	1 924 9
	@!%p3 bra 	$L__PMV;
	.loc	1 925 11
$L__PKE2:
	mbarrier.try_wait.parity.shared::cta.b64 	%p13, [%r11], %r18;
	@!%p13 bra 	$L__PKE2;
	mbarrier.arrive.expect_tx.shared::cta.b64 	%rd14, [%r10], 16384;
	.loc	1 926 11
	.loc	3 80 5, function_name $L__info_string0, inlined_at 1 926 11
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r5], [%rd3, {%r25, %r17}], [%r10];
	.loc	1 942 11
$L__PVE2:
	mbarrier.try_wait.parity.shared::cta.b64 	%p14, [%r13], %r18;
	@!%p14 bra 	$L__PVE2;
	mbarrier.arrive.expect_tx.shared::cta.b64 	%rd15, [%r12], 16384;
	.loc	1 943 11
	.loc	3 80 5, function_name $L__info_string0, inlined_at 1 943 11
	cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r6], [%rd4, {%r25, %r17}], [%r12];
$L__PMV:
	.loc	1 951 9
$L__PVF2:
	mbarrier.try_wait.parity.shared::cta.b64 	%p15, [%r12], %r18;
	@!%p15 bra 	$L__PVF2;
	.loc	1 952 9
$L__PVTE:
	mbarrier.try_wait.parity.shared::cta.b64 	%p16, [%r15], %r18;
	@!%p16 bra 	$L__PVTE;
@TRANSPOSE:953@
	.loc	1 954 9
	.loc	6 1000 7, function_name $L__info_string2, inlined_at 1 954 9
	mbarrier.arrive.shared::cta.b64 	%rd16, [%r14];
	.loc	1 955 9
	.loc	6 1020 7, function_name $L__info_string3, inlined_at 1 955 9
	mbarrier.arrive.shared::cta.b64 	%rd17, [%r13];
	.loc	1 923 41
	add.s32 	%r25, %r25, 1;
	setp.lt.s32 	%p17, %r25, %r1;
	@%p17 bra 	$L__PLOOP;
$L__PTEND:
	.loc	2 532 7
	add.s32 	%r17, %r17, 1;
	xor.b32 	%r18, %r18, 1;
	setp.lt.s32 	%p18, %r17, %r2;
	@%p18 bra 	$L__PTILE;
	bra.uni 	$L__EXIT;

	// ---------------- MMA warp groups: CollectiveMainloopFwd::mma_fp8 + CollectiveEpilogueFwd::store_fp8
$L__CONSUMER:
	cvt.u64.u32 	%rd20, %r4;             // descriptor sQ
	cvt.u64.u32 	%rd21, %r5;             // descriptor sK
	cvt.u64.u32 	%rd22, %r7;             // descriptor sVt
	mul.lo.s32 	%r40, %r3, 16;
	add.s32 	%r41, %r7, %r40;        // this thread's sO slice (aliases sVt)
	setp.eq.s32 	%p19, %r3, 352;         // warp kNWarps-1, elected lane
	.loc	1 1052 5
	mov.u32 	%r42, 8;
	mov.u32 	%r43, 384;
	bar.arrive 	%r42, %r43;
$L__CTILE:
	.loc	1 1447 7
	and.b32 	%r44, %r17, 1;
$L__CWQ:
	mbarrier.try_wait.parity.shared::cta.b64 	%p20, [%r8], %r44;
	@!%p20 bra 	$L__CWQ;
	.loc	1 1453 5
$L__CWK0:
	mbarrier.try_wait.parity.shared::cta.b64 	%p21, [%r10], %r18;
	@!%p21 bra 	$L__CWK0;
	.loc	1 1457 5
	wgmma.fence.sync.aligned;
	.loc	7 60 3, function_name $L__info_string4, inlined_at 1 1457 5
	wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%f1, %f2, %f3, %f4}, %rd20, %rd21, %p1, 1, 1;
	wgmma.commit_group.sync.aligned;
	.loc	1 1459 5
	setp.eq.s32 	%p22, %r17, 0;
	@%p22 bra 	$L__CQK0W;
	@!%p19 bra 	$L__CQK0W;
	.loc	1 1466 11
	mbarrier.arrive.shared::cta.b64 	%rd23, [%r9];
$L__CQK0W:
	.loc	1 1470 5
	wgmma.wait_group.sync.aligned 0;
	.loc	1 1472 5
	mbarrier.arrive.shared::cta.b64 	%rd24, [%r11];
	.loc	1 1548 5
$L__CWVT0:
	mbarrier.try_wait.parity.shared::cta.b64 	%p23, [%r14], %r18;
	@!%p23 bra 	$L__CWVT0;
	.loc	1 1549 5
	cvt.rn.satfinite.e4m3x2.f32 	%rs1, %f2, %f1;
	mov.b32 	%r45, {%rs1, %rs1};
	wgmma.fence.sync.aligned;
	.loc	7 60 3, function_name $L__info_string4, inlined_at 1 1549 5
	wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%f5, %f6, %f7, %f8}, {%r45, %r45, %r45, %r45}, %rd22, %p1, 1, 1;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	.loc	1 1552 7
	mbarrier.arrive.shared::cta.b64 	%rd25, [%r15];
	// extra iteration (non-causal, !local: kStages - 1 = 1), if n_block >= 0
	.loc	1 1630 7
	mov.u32 	%r46, 1;
	setp.ge.s32 	%p24, %r46, %r1;
	@%p24 bra 	$L__CEND;
	.loc	1 1634 9
$L__CWK1:
	mbarrier.try_wait.parity.shared::cta.b64 	%p25, [%r10], %r18;
	@!%p25 bra 	$L__CWK1;
	.loc	1 1640 9
	wgmma.fence.sync.aligned;
	.loc	7 60 3, function_name $L__info_string4, inlined_at 1 1640 9
	wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%f1, %f2, %f3, %f4}, %rd20, %rd21, %p1, 1, 1;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	.loc	1 1645 11
	mbarrier.arrive.shared::cta.b64 	%rd26, [%r11];
	.loc	1 1684 11
$L__CWVT1:
	mbarrier.try_wait.parity.shared::cta.b64 	%p26, [%r14], %r18;
	@!%p26 bra 	$L__CWVT1;
	.loc	1 1686 9
	wgmma.fence.sync.aligned;
	.loc	7 60 3, function_name $L__info_string4, inlined_at 1 1686 9
	wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%f5, %f6, %f7, %f8}, {%r45, %r45, %r45, %r45}, %rd22, %p1, 1, 1;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	.loc	1 1689 11
	mbarrier.arrive.shared::cta.b64 	%rd27, [%r15];
	// main loop (!Delay_V_release)
	add.s32 	%r46, %r46, 1;
	setp.ge.s32 	%p27, %r46, %r1;
	@%p27 bra 	$L__CEND;
$L__CLOOP:
	.loc	1 1767 9
$L__CWK2:
	mbarrier.try_wait.parity.shared::cta.b64 	%p28, [%r10], %r18;
	@!%p28 bra 	$L__CWK2;
	.loc	1 1771 9
	wgmma.fence.sync.aligned;
	.loc	7 60 3, function_name $L__info_string4, inlined_at 1 1771 9
	wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%f1, %f2, %f3, %f4}, %rd20, %rd21, %p1, 1, 1;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	.loc	1 1774 9
	mbarrier.arrive.shared::cta.b64 	%rd28, [%r11];
	.loc	1 1817 9
$L__CWVT2:
	mbarrier.try_wait.parity.shared::cta.b64 	%p29, [%r14], %r18;
	@!%p29 bra 	$L__CWVT2;
	.loc	1 1821 9
	wgmma.fence.sync.aligned;
	.loc	7 60 3, function_name $L__info_string4, inlined_at 1 1821 9
	wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%f5, %f6, %f7, %f8}, {%r45, %r45, %r45, %r45}, %rd22, %p1, 1, 1;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 0;
	.loc	1 1823 9
	mbarrier.arrive.shared::cta.b64 	%rd29, [%r15];
	.loc	1 1764 33
	add.s32 	%r46, %r46, 1;
	setp.lt.s32 	%p30, %r46, %r1;
	@%p30 bra 	$L__CLOOP;
$L__CEND:
	.loc	1 1830 5
	mov.u32 	%r47, 8;
	mov.u32 	%r48, 384;
	bar.arrive 	%r47, %r48;
	// epilogue store_fp8 (E)
	.loc	4 176 5
	mov.u32 	%r49, 9;
	mov.u32 	%r50, 256;
	bar.sync 	%r49, %r50;
	.loc	4 177 5
	mov.b32 	%r51, %f5;
	st.shared.v4.u32 	[%r41], {%r51, %r51, %r51, %r51};
	.loc	4 178 5
	.loc	8 732 5, function_name $L__info_string5, inlined_at 4 178 5
	fence.proxy.async.shared::cta;
	.loc	4 187 5
	mov.u32 	%r52, 1;
	bar.sync 	%r52, %r50;
	.loc	4 192 5
	.loc	9 400 5, function_name $L__info_string6, inlined_at 4 192 5
	ld.shared.v4.u32 	{%r53, %r54, %r55, %r56}, [%r41];
	st.global.v4.u32 	[%rd1], {%r53, %r54, %r55, %r56};
	.loc	2 606 7
	add.s32 	%r17, %r17, 1;
	xor.b32 	%r18, %r18, 1;
	setp.lt.s32 	%p31, %r17, %r2;
	@%p31 bra 	$L__CTILE;
$L__EXIT:
	ret;

}
	.file	1 "fbgemm_gpu/experimental/hstu/src/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp"
	.file	2 "fbgemm_gpu/experimental/hstu/src/hstu_hopper/hstu_fwd_kernel.h"
	.file	3 "external/cutlass/include/cute/arch/copy_sm90_tma.hpp"
	.file	4 "fbgemm_gpu/experimental/hstu/src/hstu_hopper/epilogue_fwd_sm90_tma.hpp"
	.file	5 "external/cutlass/include/cute/arch/copy_sm75.hpp"
	.file	6 "external/cutlass/include/cutlass/pipeline/sm90_pipeline.hpp"
	.file	7 "external/cutlass/include/cute/arch/mma_sm90_gmma.hpp"
	.file	8 "external/cutlass/include/cutlass/arch/barrier.h"
	.file	9 "fbgemm_gpu/experimental/hstu/src/hstu_hopper/utils.h"
	.file	10 "external/cutlass/include/cute/arch/copy_sm90.hpp"
	.section	.debug_str
	{
$L__info_string0:
.b8 95,0
$L__info_string1:
.b8 95,0
$L__info_string2:
.b8 95,0
$L__info_string3:
.b8 95,0
$L__info_string4:
.b8 95,0
$L__info_string5:
.b8 95,0
$L__info_string6:
.b8 95,0
$L__info_string7:
.b8 95,0
$L__info_string8:
.b8 95,0
	}
'''

def transpose(call, after):
    sync = 637 if after else 636
    s = f"""	.loc	1 {call} 7
	.loc	1 72 5
	.loc	5 125 5, function_name $L__info_string1, inlined_at 1 72 5
	ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 	{{%r30, %r31, %r32, %r33}}, [%r20];
	.loc	1 80 7
	prmt.b32 	%r34, %r30, %r31, 25632;
	prmt.b32 	%r35, %r30, %r31, 30001;
	.loc	1 84 5
	.loc	10 108 5, function_name $L__info_string7, inlined_at 1 84 5
	stmatrix.sync.aligned.x4.m8n8.shared.b16 	[%r21], {{%r34, %r35, %r32, %r33}};
"""
    if after:
        s += """	.loc	1 636 7
	.loc	8 732 5, function_name $L__info_string5, inlined_at 1 636 7
	fence.proxy.async.shared::cta;
"""
    s += f"""	.loc	1 {sync} 7
	.loc	8 250 5, function_name $L__info_string8, inlined_at 1 {sync} 7
	mov.u32 	%r36, 15;
	mov.u32 	%r37, 128;
	bar.sync 	%r36, %r37;"""
    return s

def shift_m(text):
    f = lambda n: n + 1 if n >= 636 else n
    text = re.sub(r"(\.loc\t1 )(\d+)( )", lambda m: m.group(1) + str(f(int(m.group(2)))) + m.group(3), text)
    text = re.sub(r"(inlined_at 1 )(\d+)( )", lambda m: m.group(1) + str(f(int(m.group(2)))) + m.group(3), text)
    return text

for ver in ("before", "after"):
    after = ver == "after"
    t = T.replace("@VER@", ver).replace("@AFTERNOTE@", (
        "\n// `after`: the PR's one line, fence_view_async_shared() at M:636 in do_transpose_V before the\n"
        "// ProducerWG NamedBarrier::sync (now :637); every later line of M moves by 1.") if after else "")
    body_marks = re.findall(r"@TRANSPOSE:(\d+)@", t)
    if after:
        t = shift_m(t)  # shift the template lines first (TRANSPOSE marks are not .loc lines)
    for call in body_marks:
        c = int(call)
        t = t.replace(f"@TRANSPOSE:{call}@", transpose(c + 1 if after else c, after))
    # the comment header line numbers stay as in `before`
    t = t.replace(".reg .f32 	%f<9>;", ".reg .f32 	%f<9>;\n	.reg .b16 	%rs<4>;")
    open(sys.argv[1] + f"/h2_fbgemm_hstu_5637.{ver}.ptx", "w").write(t)

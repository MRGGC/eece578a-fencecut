// S2 stress test (fencecut results/stress-tk-rotary.md): the `amp` variant of the lcsf kernel.
//
// A copy of third_party/thunderkittens/prototype/lcsf/lcsf.cuh at 67845f5 (never edit third_party/),
// in namespace lcsf_amp. Diff against upstream, nothing else changed (`diff` the two files):
//   1. the includes and the kernel_template concept are taken from upstream lcsf (prototype.cuh);
//   2. the producer's poll loop (upstream :177) replaces `__nanosleep(10)` by amp_poll(): when
//      amp_mode != 0, each producer warp runs amp_rounds rounds of bank-conflicted shared ld/st on a
//      private 512-byte row (mode 1, like tma-litmus Context W) or of global stores to a private
//      buffer (mode 2, like Context T4); amp_mode == 0 keeps the __nanosleep(10). A burst also ends
//      after amp_max_cycles SM cycles, because a producer warp that misses a semaphore phase
//      deadlocks the kernel (see amp_poll).
//   3. the shared rows live in the last 2 KiB of the dynamic shared memory, past output_smem; a CTA
//      whose layout would overlap them sets amp_error and traps (checked once per launch).
// The stress touches no semaphore, named barrier, input or output slot: the synchronization of the
// kernel is upstream's; only the producer's timing while it polls changes.
#pragma once

#include "prototype.cuh"

namespace kittens {
namespace prototype {
namespace lcsf_amp {
using namespace kittens::prototype::lcsf;

__device__ unsigned int amp_mode = 0;    // 0: upstream __nanosleep(10); 1: shared ld/st; 2: global stores
__device__ unsigned int amp_rounds = 16;
__device__ unsigned int amp_max_cycles = 400;   // a burst ends after this many SM cycles (see below)
__device__ unsigned int amp_error = 0;
__device__ uint4 *amp_gbuf = nullptr;    // 512 B per producer warp per CTA (mode 2)

constexpr uint32_t AMP_ROW_BYTES = 512, AMP_STRIDE = 128, AMP_PRODUCER_WARPS = 4;

// tma-litmus include/tl/stress.cuh lane_slot(lane, 128): in each 8-lane phase of an LDS.128, 4 lanes
// hit the same 4 banks (4-way bank conflicts), as in Context W (src_stride 128).
__device__ static inline uint32_t amp_lane_slot(uint32_t lane) {
    const uint32_t k = AMP_STRIDE / 16;
    return (lane * k + lane * k / 32) % 32;
}

__device__ static inline void amp_poll(uint32_t row_addr, uint4 *grow) {
    const unsigned int mode = *(volatile unsigned int *)&amp_mode;
    if (mode == 0) { __nanosleep(10); return; }
    // The burst is bounded in time: every producer warp tracks the semaphore phases itself with
    // test_wait (parity), so a warp that stays away from the poll for two phases of one slot would
    // miss a phase and deadlock the kernel. amp_max_cycles keeps each burst far below a phase.
    const unsigned int rounds = *(volatile unsigned int *)&amp_rounds;
    const unsigned int max_cycles = *(volatile unsigned int *)&amp_max_cycles;
    const long long t0 = clock64();
    if (mode == 1) {
        const uint32_t addr = row_addr + amp_lane_slot(laneid()) * 16;
#pragma unroll 1
        for (unsigned int i = 0; i < rounds && clock64() - t0 < max_cycles; i++) {
            uint32_t a, b, c, d;
            asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
            asm volatile("st.volatile.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "r"(addr), "r"(a + 1), "r"(b), "r"(c), "r"(d) : "memory");
        }
    } else {
#pragma unroll 1
        for (unsigned int i = 0; i < rounds && clock64() - t0 < max_cycles; i++) {
            asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(grow + laneid()), "r"(i), "r"(laneid()), "r"(blockIdx.x), "r"(0u) : "memory");
        }
    }
}


template<typename lcsft> // load-compute-store-finish template
__global__ __launch_bounds__(detail::NUM_THREADS_v<lcsft>, detail::NUM_BLOCKS_v<lcsft>)
void kernel(const __grid_constant__ typename lcsft::layout::globals globals) {
    static_assert(kernel_template<lcsft>, "lcsf kernel template parameter does not satisfy concept requirements");
    using L              = typename lcsft::layout;
    using CKL            = complete_kittens_layout<L>; // complete the layout by filling in the optional types with empty
    using common_state   = typename CKL::common_state_t;
    using producer_state = typename CKL::producer_state_t;
    using consumer_state = typename CKL::consumer_state_t;
    using input_block    = typename CKL::input_block_t;
    using output_block   = typename CKL::output_block_t;
    using scratch_block  = typename CKL::scratch_block_t;
    using finish_block   = typename CKL::finish_block_t;
    using input_alloc_block   = typename CKL::input_alloc_block_t;
    using output_alloc_block  = typename CKL::output_alloc_block_t;
    using scratch_alloc_block = typename CKL::scratch_alloc_block_t;
    constexpr int MAX_BLOCK_SHARED_MEMORY = detail::MAX_SHARED_MEMORY_v<lcsft>;
    constexpr int OUTPUT_PIPE_STAGES  = detail::OUTPUT_PIPE_STAGES_v<lcsft>;
    static_assert(OUTPUT_PIPE_STAGES >= 1 && OUTPUT_PIPE_STAGES <= 16, "Invalid number of output pipe stages");
    constexpr int INPUT_PIPE_STAGES   = detail::INPUT_PIPE_STAGES_v<lcsft>;
    static_assert(INPUT_PIPE_STAGES  >= 1 && INPUT_PIPE_STAGES <= 16, "Invalid number of input pipe stages");
    static_assert(
        INPUT_PIPE_STAGES*sizeof(input_alloc_block) +
        OUTPUT_PIPE_STAGES*sizeof(output_alloc_block) +
        sizeof(scratch_alloc_block)
        <= MAX_BLOCK_SHARED_MEMORY, "Shared memory usage exceeds limits"
    );
    constexpr int NUM_CONSUMER_WARPS = detail::NUM_CONSUMER_WARPS_v<lcsft>;
    constexpr int NUM_PRODUCER_WARPS = detail::NUM_PRODUCER_WARPS_v<lcsft>;

#ifdef KITTENS_SM10X
    constexpr int NCTA_TENSOR_ALLOC = detail::CLUSTER_BLOCKS_v<lcsft> > 1 ? 2 : 1;
    tensor_allocator<detail::NUM_BLOCKS_v<lcsft>, NCTA_TENSOR_ALLOC> tensor_alloc{};
#endif
    
    extern __shared__ int __shm[];
    shared_allocator alloc(&__shm[0]); // allocate shared memory
    scratch_alloc_block (&scratch_smem)                     = alloc.allocate<scratch_alloc_block>();
    input_alloc_block   (&input_smem)  [INPUT_PIPE_STAGES]  = alloc.allocate<input_alloc_block,  INPUT_PIPE_STAGES >();
    output_alloc_block  (&output_smem) [OUTPUT_PIPE_STAGES] = alloc.allocate<output_alloc_block, OUTPUT_PIPE_STAGES>();
    
    // figure out where we're going to put the finish block
    constexpr int FINISH_BLOCK_OFFSET = (MAX_SHARED_MEMORY-1024)/detail::NUM_BLOCKS_v<lcsft> - sizeof(finish_block);
    static_assert(sizeof(scratch_alloc_block) + sizeof(finish_block) <= MAX_BLOCK_SHARED_MEMORY, "Finish block is too large for shared memory.");
    constexpr int NON_FINISH_BLOCK_SPACE = FINISH_BLOCK_OFFSET - 1024 - sizeof(scratch_alloc_block); // including the losses from alignment
    constexpr int SAFE_STAGES_BETWEEN_BLOCKS = NON_FINISH_BLOCK_SPACE/sizeof(input_alloc_block)<INPUT_PIPE_STAGES?NON_FINISH_BLOCK_SPACE/sizeof(input_alloc_block):INPUT_PIPE_STAGES;
    finish_block  (*finish_smem) = reinterpret_cast<finish_block*>((((uint64_t)&__shm[0] + FINISH_BLOCK_OFFSET)/1024)*1024); // alignment

    if constexpr (detail::DEBUG_v<lcsft>) {
        if(threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
            printf("DEBUG REPORT FOR PRODUCER TEMPLATE KERNEL:\n");
            printf("    BLOCK INFORMATION\n");
            printf("        gridDim.x:                         %d\n", gridDim.x);
            printf("        gridDim.y:                         %d\n", gridDim.y);
            printf("        gridDim.z:                         %d\n", gridDim.z);
            printf("        blockDim.x:                        %d\n", blockDim.x);
            printf("        blockDim.y:                        %d\n", blockDim.y);
            printf("        blockDim.z:                        %d\n", blockDim.z);
            printf("        num_blocks per SM:                 %d\n", detail::NUM_BLOCKS_v<lcsft>);
            printf("        num_threads per SM:                %d\n", detail::NUM_THREADS_v<lcsft>);
            printf("        num_warps per SM:                  %d\n", detail::NUM_WARPS_v<lcsft>);
            printf("        num_consumer_warpgroups:           %d\n", detail::NUM_CONSUMER_WARPGROUPS_v<lcsft>);
            printf("        num_consumer_warps:                %d\n", detail::NUM_CONSUMER_WARPS_v<lcsft>);
            printf("        num_producer_warps:                %d\n", detail::NUM_PRODUCER_WARPS_v<lcsft>);
            printf("    PIPELINE INFORMATION\n"); 
            printf("        input_pipe_stages:                 %d\n", INPUT_PIPE_STAGES);
            printf("        output_pipe_stages:                %d\n", OUTPUT_PIPE_STAGES);
            printf("        safe_stages_between_blocks:        %d\n", SAFE_STAGES_BETWEEN_BLOCKS);
            printf("    SHARED MEMORY INFORMATION\n"); 
            printf("        input_smem block size:             %llu\n", sizeof(input_block));
            printf("        input_smem block size (aligned):   %llu\n", sizeof(input_alloc_block));
            printf("        input_smem:                        %p\n", (void*)&input_smem);
            printf("        input_smem size:                   %llu\n", INPUT_PIPE_STAGES*sizeof(input_alloc_block));
            printf("        output_smem block size:            %llu\n", sizeof(output_block));
            printf("        output_smem block size (aligned):  %llu\n", sizeof(output_alloc_block));
            printf("        output_smem:                       %p\n", (void*)&output_smem);
            printf("        output_smem size:                  %llu\n", OUTPUT_PIPE_STAGES*sizeof(output_alloc_block));
            printf("        scratch_smem block size:           %llu\n", sizeof(scratch_block));
            printf("        scratch_smem block size (aligned): %llu\n", sizeof(scratch_alloc_block));
            printf("        scratch_smem:                      %p\n", (void*)&scratch_smem);
            printf("        finish_smem:                       %p\n", (void*)finish_smem);
            printf("        finish_smem size:                  %llu\n", sizeof(finish_block));
            printf("        dynamic shared memory usage:       %llu\n", sizeof(output_block) + uint64_t(&(*output_smem[OUTPUT_PIPE_STAGES-1])) - uint64_t(&__shm[0]));
        }
        everyone::sync(15);
    }

    // Initialize semaphores. This is constant for all two-stage producer-consumer kernels.
    __shared__ kittens::semaphore inputs_arrived[INPUT_PIPE_STAGES],   inputs_finished[INPUT_PIPE_STAGES];
    __shared__ kittens::semaphore outputs_arrived[OUTPUT_PIPE_STAGES], outputs_finished[OUTPUT_PIPE_STAGES];
    __shared__ kittens::semaphore finish_finished;
    uint32_t semaphore_bitfield = 0xFFFF0000; // ***_finished phase bits start as 1s, ***_arrived phase bits start as 0s
    common_state common;

    if (threadIdx.x == 0) { // a single warp (in fact a single thread) does these.
        for(int i = 0; i < INPUT_PIPE_STAGES; i++) {
            init_semaphore(inputs_arrived[i], detail::PRODUCER_BARRIER_ARRIVALS_v<lcsft>, 0); // needs to wait on each producer warp
            init_semaphore(inputs_finished[i], detail::CONSUMER_BARRIER_ARRIVALS_v<lcsft>, 0); // needs to wait on one thread from each consumer warp
        }
        for(int i = 0; i < OUTPUT_PIPE_STAGES; i++) {
            init_semaphore(outputs_arrived[i], detail::CONSUMER_BARRIER_ARRIVALS_v<lcsft>, 0); // needs to wait on one thread from each consumer warp
            init_semaphore(outputs_finished[i], detail::PRODUCER_BARRIER_ARRIVALS_v<lcsft>, 0); // needs to wait on each producer warp
        }
        init_semaphore(finish_finished, detail::CONSUMER_BARRIER_ARRIVALS_v<lcsft>, 0); // consumer warps must say they are done with the finish block
    }
    // all warps must arrive here, confirming semaphore initialization is visible to all threads.
    if constexpr (detail::CLUSTER_BLOCKS_v<lcsft> > 1) everyone::tma::cluster::sync();
    else everyone::sync(15);

    if(warpid() >= NUM_CONSUMER_WARPS) { // code path for producer warps
        using producers = group<NUM_PRODUCER_WARPS>;
        producer_state p_state;
        // [amp] the producer warp's private stress row: the last 2 KiB of dynamic shared memory.
        static_assert(NUM_PRODUCER_WARPS <= AMP_PRODUCER_WARPS, "one 512-byte stress row per producer warp");
        uint32_t amp_dyn_bytes;
        asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(amp_dyn_bytes));
        const uint64_t amp_rows = (uint64_t)&__shm[0] + amp_dyn_bytes - AMP_PRODUCER_WARPS * AMP_ROW_BYTES;
        if (amp_rows < (uint64_t)&output_smem[OUTPUT_PIPE_STAGES]) { atomicExch(&amp_error, 1u); asm volatile("trap;"); }
        const uint32_t amp_row = static_cast<uint32_t>(__cvta_generic_to_shared((void *)amp_rows)) +
                                 (warpid() - NUM_CONSUMER_WARPS) * AMP_ROW_BYTES;
        uint4 *amp_grow = amp_gbuf == nullptr ? nullptr :
            amp_gbuf + ((size_t)(blockIdx.y * gridDim.x + blockIdx.x) * AMP_PRODUCER_WARPS + (warpid() - NUM_CONSUMER_WARPS)) * (AMP_ROW_BYTES / 16);
        for(int task_iter = 0; true; task_iter++) {
            int num_iters = 0;
#ifdef KITTENS_SM10X
            common_setup_args<L> unif{common, task_iter, num_iters, globals, *scratch_smem, tensor_alloc};
#else
            common_setup_args<L> unif{common, task_iter, num_iters, globals, *scratch_smem};
#endif
            lcsft::common_setup(unif);
            if(num_iters < 0) break; // no work to do
            int input_ring  = 0; // tracking which input block is being loaded
            int output_ring = 0; // tracking which output block is being written
            int load_iter, store_iter = 0;
            lcsft::producer::setup({p_state, unif});
            for(load_iter = 0; load_iter<SAFE_STAGES_BETWEEN_BLOCKS && load_iter<num_iters; load_iter++) { // fill the pipeline
                wait(inputs_finished[input_ring], get_phasebit<1>(semaphore_bitfield, input_ring));
                update_phasebit<1>(semaphore_bitfield, input_ring);
                lcsft::producer::load({p_state, *input_smem[input_ring], inputs_arrived[input_ring], load_iter, unif});
                input_ring=ring_advance<INPUT_PIPE_STAGES>(input_ring);
            }
            wait(finish_finished, (task_iter%2)^1); // wait for consumer to finish their finish stage before we can do the rest.
            for(; load_iter<INPUT_PIPE_STAGES && load_iter<num_iters; load_iter++) { // fill the pipeline
                wait(inputs_finished[input_ring], get_phasebit<1>(semaphore_bitfield, input_ring));
                update_phasebit<1>(semaphore_bitfield, input_ring);
                lcsft::producer::load({p_state, *input_smem[input_ring], inputs_arrived[input_ring], load_iter, unif});
                input_ring=ring_advance<INPUT_PIPE_STAGES>(input_ring);
            }
            while(load_iter<num_iters || store_iter<load_iter) {
                if(store_iter<load_iter && test_wait(outputs_arrived[output_ring], get_phasebit<0>(semaphore_bitfield, output_ring))) {
                    update_phasebit<0>(semaphore_bitfield, output_ring); // second half
                    lcsft::producer::store({p_state, *output_smem[output_ring], outputs_finished[output_ring], store_iter, unif});
                    output_ring=ring_advance<OUTPUT_PIPE_STAGES>(output_ring);
                    store_iter++;
                } // poll store, do store
                // need to wait for the next stage to be available to write to.
                if(load_iter<num_iters && test_wait(inputs_finished[input_ring], get_phasebit<1>(semaphore_bitfield, input_ring))) {
                    update_phasebit<1>(semaphore_bitfield, input_ring);
                    lcsft::producer::load({p_state, *input_smem[input_ring], inputs_arrived[input_ring], load_iter, unif});
                    input_ring=ring_advance<INPUT_PIPE_STAGES>(input_ring);
                    load_iter++;
                } // poll load, do load
                amp_poll(amp_row, amp_grow); // [amp] upstream: __nanosleep(10); // relinquish for a little while
            } // load and store loop
            producers::sync(13); // producer warps must finish before consumer warps can proceed
        } // task iter loop
    } // producer warpgroup
    else { // code path for consumer warps
        using consumers = group<NUM_CONSUMER_WARPS>;
        consumer_state c_state;
        for(int task_iter = 0; true; task_iter++) {
            int num_iters = 0;
#ifdef KITTENS_SM10X
            common_setup_args<L> unif{common, task_iter, num_iters, globals, *scratch_smem, tensor_alloc};
#else
            common_setup_args<L> unif{common, task_iter, num_iters, globals, *scratch_smem};
#endif
            lcsft::common_setup(unif);
            if(num_iters < 0) break;
            int input_ring  = 0; // tracking which input block is being loaded
            int output_ring = 0; // tracking which output block is being written
            lcsft::consumer::setup({c_state, unif});
#ifdef CONSUMER_UNROLL
            #pragma unroll CONSUMER_UNROLL_VALUE
#endif
            for(int it = 0; it < num_iters; it++) {
                wait(outputs_finished[output_ring], get_phasebit<1>(semaphore_bitfield, output_ring)); // wait for output to free up
                update_phasebit<1>(semaphore_bitfield, output_ring);
                wait(inputs_arrived[input_ring], get_phasebit<0>(semaphore_bitfield, input_ring)); // wait for memory to arrive, phase changes at half the rate of the ring
                update_phasebit<0>(semaphore_bitfield, input_ring);
                lcsft::consumer::compute({c_state, *input_smem[input_ring], *output_smem[output_ring], inputs_finished[input_ring], outputs_arrived[output_ring], it, unif});
                input_ring=ring_advance<INPUT_PIPE_STAGES>(input_ring);
                output_ring=ring_advance<OUTPUT_PIPE_STAGES>(output_ring);
            } // compute loop
            // ensure the outputs are all written before overwriting that memory
            #pragma unroll
            for(int i = 0; i < OUTPUT_PIPE_STAGES; i++) {
                wait(outputs_finished[i], get_phasebit<1>(semaphore_bitfield, i));
            }
            // no need to update phase bit, as nothing is actually changing before the next wait starts.
            consumers::sync(14); // cannot overwrite finish block until all consumer warps are done.
            lcsft::consumer::finish({c_state, *finish_smem, finish_finished, unif});
            consumers::sync(14); // cannot overwrite finish block until all consumer warps are done.
        } // task iter loop
    } // consumer warpgroup
    // all warps must arrive here, confirming semaphore initialization is visible to all threads.
    if constexpr (detail::CLUSTER_BLOCKS_v<lcsft> > 1) everyone::tma::cluster::sync();
#ifdef KITTENS_SM10X
    else everyone::sync(15);
#endif
}

} // namespace lcsf_amp
} // namespace prototype
} // namespace kittens
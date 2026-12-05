#pragma once

#include <cuda.h>
#include <stdint.h>
#include <cuda/std/__algorithm/min.h>
#include <cuda/std/__algorithm/max.h>
#include <cuda/atomic>
#include <cuda/std/array>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

namespace matx {

namespace detail_filter {
  constexpr uint32_t BLOCK_SIZE_RECURSIVE = 1024;
  constexpr uint32_t CORR_COLS = BLOCK_SIZE_RECURSIVE;
  constexpr uint32_t RECURSIVE_VALS_PER_THREAD = 8;
  constexpr uint32_t MAX_NON_RECURSIVE_COEFFS = 4;
  constexpr uint32_t MAX_RECURSIVE_COEFFS = 4;
  constexpr uint32_t RECURSIVE_CHUNK_SIZE = BLOCK_SIZE_RECURSIVE * RECURSIVE_VALS_PER_THREAD;
  // Largest batch count per launch (the grid's y dimension). Larger batch
  // counts are split across launches.
  constexpr index_t MAX_BATCHES_PER_LAUNCH = 65535;

  // Default shared memory per block, less room for the kernel's static
  // s_chunk_id. Staying under it avoids opting in to more.
  constexpr size_t FILTER_SMEM_LIMIT = 48 * 1024 - 16;

  // Elements of the exchange buffer that RecursiveFilter indexes. The largest
  // uses are:
  // - the FIR halo between warps: the last NNR - 1 inputs of each of the 32
  //   warps in each of the 8 sub-blocks, after NNR - 1 slots for the previous
  //   chunk, so (32 * 8 + 1) * (NNR - 1)
  // - the first merge across warps (32 -> 64 samples): NR carries for each of
  //   the 16 groups of 64 threads in each of the 8 sub-blocks, so 128 * NR
  // The sub-block links (8 * NR), the partial carry and the look-back (at most
  // 32 * NR) need less.
  template <uint32_t num_recursive, uint32_t num_non_recursive>
  __MATX_HOST__ __MATX_DEVICE__ constexpr size_t FilterExchElems()
  {
    constexpr size_t halo = num_non_recursive > 0
        ? (BLOCK_SIZE_RECURSIVE / WARP_SIZE * RECURSIVE_VALS_PER_THREAD + 1) * (num_non_recursive - 1)
        : 0;
    constexpr size_t merge =
        BLOCK_SIZE_RECURSIVE / (2 * WARP_SIZE) * RECURSIVE_VALS_PER_THREAD * num_recursive;
    constexpr size_t lookback = WARP_SIZE * num_recursive;
    return cuda::std::max(halo, cuda::std::max(merge, lookback));
  }

  template <typename ValueType, uint32_t num_recursive, uint32_t num_non_recursive>
  __MATX_HOST__ __MATX_DEVICE__ constexpr size_t FilterExchBytes()
  {
    const size_t bytes = sizeof(ValueType) * FilterExchElems<num_recursive, num_non_recursive>();
    return (bytes + 15) & ~static_cast<size_t>(15);
  }

  // Bytes of the correction table: NR rows of CORR_COLS columns
  template <typename FilterType, uint32_t num_recursive>
  __MATX_HOST__ __MATX_DEVICE__ constexpr size_t FilterCorrBytes()
  {
    return sizeof(FilterType) * CORR_COLS * num_recursive;
  }

  // Each block copies the correction table into shared memory when it fits
  // under the default limit. Otherwise (complex<double> data with complex
  // coefficients and 3 or more recursive taps) the kernel reads it from global
  // memory through the read-only cache.
  template <typename ValueType, typename FilterType, uint32_t num_recursive,
            uint32_t num_non_recursive>
  __MATX_HOST__ __MATX_DEVICE__ constexpr bool FilterCorrInShared()
  {
    return FilterExchBytes<ValueType, num_recursive, num_non_recursive>() +
               FilterCorrBytes<FilterType, num_recursive>() <= FILTER_SMEM_LIMIT;
  }

  // Dynamic shared memory used by RecursiveFilter: the exchange buffer,
  // followed by the correction table when it is kept in shared memory.
  template <typename ValueType, typename FilterType, uint32_t num_recursive,
            uint32_t num_non_recursive>
  __MATX_HOST__ __MATX_DEVICE__ constexpr size_t FilterSharedBytes()
  {
    return FilterExchBytes<ValueType, num_recursive, num_non_recursive>() +
           (FilterCorrInShared<ValueType, FilterType, num_recursive, num_non_recursive>()
                ? FilterCorrBytes<FilterType, num_recursive>()
                : 0);
  }

  // Type of the non-recursive taps and of the FIR sum. A complex input has
  // coefficients of the same precision, so its own type loses nothing. A real
  // input may have coefficients of the other precision: use the more precise
  // of the two, so neither the taps nor the input are rounded before the sum.
  template <typename ValueType, typename FilterType, typename = void>
  struct FilterFirType {
    using type = ValueType;
  };

  template <typename ValueType, typename FilterType>
  struct FilterFirType<ValueType, FilterType, cuda::std::enable_if_t<!is_complex_v<ValueType>>> {
    using type = cuda::std::conditional_t<(sizeof(FilterType) > sizeof(ValueType)), FilterType, ValueType>;
  };
};

#ifdef __CUDACC__

namespace detail_filter {

// Look-back status of a chunk
typedef enum {
  STATUS_FLAG_INCOMPLETE = 0,
  STATUS_FLAG_PARTIAL_COMPLETE = 1,
  STATUS_FLAG_FULL_COMPLETE = 2,
} STATUS_FLAGS;

// Warp shuffles for real and complex values
template <typename T>
__device__ __forceinline__ T FilterShfl(const T &v, int src, int width)
{
  if constexpr (is_complex_v<T>) {
    return T(__shfl_sync(0xffffffffu, v.real(), src, width),
             __shfl_sync(0xffffffffu, v.imag(), src, width));
  }
  else {
    return __shfl_sync(0xffffffffu, v, src, width);
  }
}

template <typename T>
__device__ __forceinline__ T FilterShflUp(const T &v, unsigned int delta)
{
  if constexpr (is_complex_v<T>) {
    return T(__shfl_up_sync(0xffffffffu, v.real(), delta),
             __shfl_up_sync(0xffffffffu, v.imag(), delta));
  }
  else {
    return __shfl_up_sync(0xffffffffu, v, delta);
  }
}

// Look-back status flags. A chunk writes its carry with ordinary stores, then
// sets its flag with a release store. A reader that observes the flag with an
// acquire load is then guaranteed to see that carry. The release/acquire pair
// only orders the writing thread's own stores, so each carry is written by the
// same thread that sets its flag, and read only by a thread that acquired it.
// Each poll is an acquire load rather than a relaxed load followed by one
// acquire fence: the fence adds a full memory barrier, while look-back usually
// needs only a poll or two.
using FilterStatusRef = cuda::atomic_ref<int, cuda::thread_scope_device>;

__device__ __forceinline__ void FilterSetStatus(int *flag, int status)
{
  FilterStatusRef(*flag).store(status, cuda::std::memory_order_release);
}

__device__ __forceinline__ int FilterGetStatus(int *flag)
{
  return FilterStatusRef(*flag).load(cuda::std::memory_order_acquire);
}

// Publish a chunk's full carry. The last num_recursive threads of the block
// each hold one carry value (carry[k] = y[end - num_recursive + k]). Gather
// them into the block's last thread, which stores the carry and then sets the
// flag. Must be called by every thread of the block.
template <uint32_t num_recursive, typename T>
__device__ __forceinline__ void FilterPublishFullCarry(T *chunk_carries, const T &v, int *flag)
{
  static_assert(num_recursive <= WARP_SIZE, "carry holders must share one warp");
  // The carry holders are the top lanes of the last warp
  if (threadIdx.x / WARP_SIZE == BLOCK_SIZE_RECURSIVE / WARP_SIZE - 1) {
    T carry[num_recursive];
MATX_LOOP_UNROLL
    for (uint32_t k = 0; k < num_recursive; k++) {
      carry[k] = FilterShfl(v, static_cast<int>(WARP_SIZE - num_recursive + k), WARP_SIZE);
    }

    if (threadIdx.x == BLOCK_SIZE_RECURSIVE - 1) {
MATX_LOOP_UNROLL
      for (uint32_t k = 0; k < num_recursive; k++) {
        chunk_carries[k] = carry[k];
      }
      FilterSetStatus(flag, STATUS_FLAG_FULL_COMPLETE);
    }
  }
}

// Element idx of signal batch in op. The last dimension is filtered and the
// leading dimensions are flattened into the batch index.
template <typename Op>
__device__ __forceinline__ decltype(auto) FilterElem(Op &op, index_t batch, index_t idx)
{
  constexpr int RANK = remove_cvref_t<Op>::Rank();
  if constexpr (RANK == 1) {
    (void)batch;
    return op(idx);
  }
  else if constexpr (RANK == 2) {
    return op(batch, idx);
  }
  else {
    cuda::std::array<index_t, RANK> ind;
    ind[RANK - 1] = idx;
MATX_LOOP_UNROLL
    for (int d = RANK - 2; d >= 0; d--) {
      const index_t size = op.Size(d);
      ind[d] = batch % size;
      batch /= size;
    }
    return cuda::std::apply([&op](auto... i) -> decltype(auto) { return op(i...); }, ind);
  }
}

template <uint32_t num_recursive, uint32_t num_non_recursive, typename OutType,
          typename InType, typename FilterType>
__global__ __launch_bounds__(BLOCK_SIZE_RECURSIVE, 1) void RecursiveFilter(
    OutType d_out, InType d_in, const FilterType *__restrict__ d_nrec,
    const FilterType *__restrict__ d_corr,
    typename InType::value_type *d_full_carries,
    typename InType::value_type *d_part_carries, index_t len,
    index_t batch_offset,
    int *__restrict__ d_status,
    unsigned int *__restrict__ d_chunk_counter,
    const FilterType *__restrict__ d_chunk_trans)
{
  using intype_strip = typename InType::value_type;

  // The FIR sum and the non-recursive taps use the more precise of the input
  // and coefficient types (see FilterFirType)
  using fir_t = typename FilterFirType<intype_strip, FilterType>::type;
  using tap_t = cuda::std::conditional_t<is_complex_v<intype_strip>, FilterType, fir_t>;

  // Exchange buffer between threads, followed by the correction table when it
  // fits in shared memory. Otherwise the kernel reads the table in global
  // memory.
  constexpr bool corr_shared =
      FilterCorrInShared<intype_strip, FilterType, num_recursive, num_non_recursive>();
  extern __shared__ __align__(16) unsigned char filter_smem[];
  intype_strip *s_exch = reinterpret_cast<intype_strip *>(filter_smem);
  FilterType *s_corr = reinterpret_cast<FilterType *>(
      filter_smem + FilterExchBytes<intype_strip, num_recursive, num_non_recursive>());
  __shared__ uint32_t s_chunk_id;

  intype_strip tmp[RECURSIVE_VALS_PER_THREAD];
  intype_strip vals[RECURSIVE_VALS_PER_THREAD];
  tap_t r_nonr[MAX_NON_RECURSIVE_COEFFS];
  const uint32_t lane = threadIdx.x & 31;
  const uint32_t warp_id = threadIdx.x / WARP_SIZE;
  const index_t batch = batch_offset + static_cast<index_t>(blockIdx.y);
  // Look-back state for this batch within this launch
  const index_t status_base = static_cast<index_t>(blockIdx.y) * gridDim.x;
  const index_t carry_base = status_base * num_recursive;

// Load non-recursive coefficients
MATX_LOOP_UNROLL
  for (uint8_t i = 0; i < MAX_NON_RECURSIVE_COEFFS; i++) {
    if (i < num_non_recursive) {
      r_nonr[i] = static_cast<tap_t>(d_nrec[i]);
    }
    else {
      r_nonr[i] = tap_t{};
    }
  }

  // Get our chunk ID. Chunks are handed out in the order blocks start so a
  // chunk's predecessors are always running or done, which the look-back
  // relies on to make progress. d_chunk_counter is zeroed for each launch.
  if (threadIdx.x == 0) {
    s_chunk_id = atomicAdd(&d_chunk_counter[blockIdx.y], 1u);
  }

  __syncthreads();

  // We use the same nomenclature as the PLR paper here. Namely, a chunk is the
  // entire set of data a block processes
  const int chunk_id =
      s_chunk_id; // register this value since it's used in many places

  index_t tid =
      static_cast<index_t>(chunk_id) * blockDim.x * RECURSIVE_VALS_PER_THREAD +
      threadIdx.x;

MATX_LOOP_UNROLL
  for (index_t r = 0; r < RECURSIVE_VALS_PER_THREAD; r++) {
    vals[r] = intype_strip{};
  }

  // Copy signal input. If we're a thread that needs to share data with other
  // blocks for the map step, store that value as well
  if (tid < len) {
MATX_LOOP_UNROLL
    for (index_t r = 0; r < RECURSIVE_VALS_PER_THREAD; r++) {
      const index_t gidx = tid + BLOCK_SIZE_RECURSIVE * r;
      if (gidx < len) {
        vals[r] = FilterElem(d_in, batch, gidx);
      }
    }

    if constexpr (num_non_recursive > 1) {
      if (lane > WARP_SIZE - num_non_recursive) {
MATX_LOOP_UNROLL
        for (index_t r = 0; r < RECURSIVE_VALS_PER_THREAD; r++) {
          s_exch[((BLOCK_SIZE_RECURSIVE / WARP_SIZE) * r + (warp_id + 1)) *
                     (num_non_recursive - 1) +
                 (WARP_SIZE - lane - 1)] =
              vals[r]; // Leave one spot for first warp to pull from last block
        }
      }
    }
  }

  // The first samples of the chunk need the previous chunk's last
  // num_non_recursive - 1 inputs (zeros for chunk 0). Load them whether or not
  // the loading thread's own sample is in the signal: a last chunk can be
  // shorter than the halo, and lane 0 still reads every slot. These reads are
  // why the output must not overlap the input: the previous chunk may already
  // have written its output over them.
  if constexpr (num_non_recursive > 1) {
    if (threadIdx.x < num_non_recursive - 1) {
      if (chunk_id == 0) {
        s_exch[threadIdx.x] = intype_strip{};
      }
      else {
        const index_t gidx =
            static_cast<index_t>(chunk_id) * blockDim.x * RECURSIVE_VALS_PER_THREAD -
            threadIdx.x - 1;
        s_exch[threadIdx.x] = FilterElem(d_in, batch, gidx);
      }
    }
  }

  // Copy the correction table into shared memory when it fits
  if constexpr (corr_shared) {
    for (uint32_t i = 0; i < CORR_COLS * num_recursive; i += blockDim.x) {
      s_corr[i + threadIdx.x] = d_corr[i + threadIdx.x];
    }
  }

  __syncthreads();

  // Read-only view of the correction table, declared after the copy so nothing
  // writes it while this restrict-qualified pointer is in scope
  const FilterType *__restrict__ corr = corr_shared ? s_corr : d_corr;

  // TODO: Do a map operation optimized for num_recursive == 0. This would
  // ignore the data layout needed for most of this code, and instead do a
  // sliding window FIR with haloing in shared memory

  // Map operation
  if constexpr (num_non_recursive > 0) {
MATX_LOOP_UNROLL
    for (uint32_t r = 0; r < RECURSIVE_VALS_PER_THREAD; r++) {
// Load all values from other threads in our warp. Some values will not be used
// in lanes that straddle warps
MATX_LOOP_UNROLL
      for (uint32_t nrec = 1; nrec < num_non_recursive; nrec++) {
        tmp[nrec - 1] = FilterShflUp(vals[r], nrec);
      }

      if ((tid + BLOCK_SIZE_RECURSIVE * static_cast<index_t>(r)) < len) {
        fir_t acc = static_cast<fir_t>(vals[r]) * r_nonr[0];

        int32_t lid = lane - 1;
// Now apply all coefficients to previous values
MATX_LOOP_UNROLL
        for (uint32_t nrec = 1; nrec < num_non_recursive; nrec++) {
          if (lid < 0) {
            // Need a sample from another warp. The previous warp's last
            // samples are stored newest first: offset 0 is its lane 31, so
            // lane + lid maps to offset -lid - 1
            acc += static_cast<fir_t>(s_exch[((BLOCK_SIZE_RECURSIVE / WARP_SIZE) * r +
                                              warp_id) *
                                                 (num_non_recursive - 1) -
                                             lid - 1]) *
                   r_nonr[nrec];
          }
          else {
            acc += static_cast<fir_t>(tmp[nrec - 1]) * r_nonr[nrec];
          }

          lid--;
        }

        vals[r] = static_cast<intype_strip>(acc);
      }
    }
  }

  // First pass of corrections for phase 1
  int grptid;

// 1->2
MATX_LOOP_UNROLL
  for (uint32_t r = 0; r < RECURSIVE_VALS_PER_THREAD; r++) {
    tmp[0] = FilterShfl(vals[r], 0, 2);

    if ((tid + BLOCK_SIZE_RECURSIVE * static_cast<index_t>(r)) < len) {
      if ((threadIdx.x & 1) == 1) {
        vals[r] += corr[0] * tmp[0];
      }
    }
  }

// Loop through correcting 2->4, 4->8, 8->16, and 16->32. At the end of this
// step the first 32 values will be correct
MATX_LOOP_UNROLL
  for (int32_t wl = 2; wl <= 16; wl *= 2) {
    grptid = threadIdx.x & (2 * wl - 1);

    // Only the upper half of each group applies a correction. Every lane still
    // takes part in the shuffles, but the lower half must not touch its value:
    // multiplying by a zero mask instead would turn a later Inf or NaN into a
    // NaN in an earlier sample.
    const bool active = grptid > (wl - 1);

MATX_LOOP_UNROLL
    for (uint32_t r = 0; r < RECURSIVE_VALS_PER_THREAD; r++) {
// Load all of the values we need from other threads in the warp
MATX_LOOP_UNROLL
      for (uint32_t rec = 0; rec < cuda::std::min(num_recursive, static_cast<uint32_t>(wl)); rec++) {
        tmp[rec + 1] = FilterShfl(vals[r], wl - rec - 1, wl * 2);
      }

      if (active && (tid + BLOCK_SIZE_RECURSIVE * static_cast<index_t>(r)) < len) {
// Now apply those values
MATX_LOOP_UNROLL
        for (uint32_t rec = 0; rec < cuda::std::min(num_recursive, static_cast<uint32_t>(wl)); rec++) {
          vals[r] += corr[CORR_COLS * rec + (grptid - wl)] * tmp[rec + 1];
        }
      }
    }
  }

  __syncthreads();

  // Warp-level operations are done. Now we need to do further aggregations
  // until the chunk size is equal to MAX_CHUNK_SIZE. With 8 values per thread,
  // each block is finishing 8 chunks (assuming a chunk size of 1024). At this
  // stage the first 32 values are correct, and we need to do 5 more iterations
  // (64, 128, 256, 512, 1024) to hit our chunk size before we switch to
  // correcting 1024-element chunks. Prime the next stage by pushing the local
  // carries into shared memory for the next stage. Note that since we're
  // starting by processing Batches of 64 at a time where only the second half
  // do the work, only the first warp must write its values out. Do log2 steps
  // of the block size for the remaining values to correct until the entire
  // block is done. This loop will always require blockDim.x/2 threads active
  // while correcting
  int32_t sub_group_base;
  int32_t sub_group_idx;
  uint32_t cor_size = 32;
  int32_t dcor = 2 * cor_size - 1;
  int32_t cor_log2 = 5;
MATX_LOOP_UNROLL
  do {
    sub_group_base =
        threadIdx.x >>
        (cor_log2 + 1); // base subgroup for each of the 8 iterations
    sub_group_idx = (threadIdx.x & dcor) - cor_size;

    __syncthreads();

    // Pick off the last num_recursive threads in the block
    if (sub_group_idx < 0 && (-sub_group_idx <= static_cast<int32_t>(num_recursive))) {
MATX_LOOP_UNROLL
      for (uint32_t r = 0; r < RECURSIVE_VALS_PER_THREAD; r++) {
        s_exch[num_recursive * (sub_group_base +
                                r * (BLOCK_SIZE_RECURSIVE / 2) / cor_size) -
               sub_group_idx - 1] = vals[r];
      }
    }

    __syncthreads();

    // Each subgroup applies the corrections
    if (sub_group_idx >= 0) {
MATX_LOOP_UNROLL
      for (uint32_t vpt = 0; vpt < RECURSIVE_VALS_PER_THREAD; vpt++) {
        if ((tid + BLOCK_SIZE_RECURSIVE * static_cast<index_t>(vpt)) <
            len) { // Make sure this value is within bounds of the signal
MATX_LOOP_UNROLL
          for (uint32_t r = 0; r < num_recursive; r++) {
            tmp[r] = s_exch[(sub_group_base +
                             vpt * ((BLOCK_SIZE_RECURSIVE / 2) / cor_size)) *
                                num_recursive +
                            r];
            vals[vpt] += corr[CORR_COLS * r + sub_group_idx] * tmp[r];
          }
        }
      }
    }

    cor_size *= 2;
    cor_log2 += 1;
    dcor = 2 * cor_size - 1;
  } while (cor_size <= (BLOCK_SIZE_RECURSIVE >> 1));

  __syncthreads();

  // Start phase 2. Loop starts at 1 since the first block is already done. In
  // order to keep things in registers, only a subset of warps in the block are
  // doing active work for each loop, and it's a different subset in each loop.
  uint32_t block_idx = 1;
  if (chunk_id == 0) {
    do {
      if (threadIdx.x >= BLOCK_SIZE_RECURSIVE - num_recursive) {
        s_exch[BLOCK_SIZE_RECURSIVE - threadIdx.x - 1] = vals[block_idx - 1];
      }

      __syncthreads();

      if ((tid + BLOCK_SIZE_RECURSIVE * static_cast<index_t>(block_idx)) <
          len) { // Make sure this value is within bounds of the signal
MATX_LOOP_UNROLL
        for (uint32_t r = 0; r < num_recursive; r++) {
          vals[block_idx] += s_exch[r] * corr[r * CORR_COLS + threadIdx.x];
        }
      }

      __syncthreads();
    } while (++block_idx < RECURSIVE_VALS_PER_THREAD);
  }

  // Write out the full and partial carry values. Carries are stored oldest
  // first: carry[k] = y[end - num_recursive + k].
  if (chunk_id == 0) {
    // Chunk 0 has linked its sub-blocks above, so its carry is already full
    FilterPublishFullCarry<num_recursive>(
        &d_full_carries[carry_base + static_cast<index_t>(chunk_id) * num_recursive],
        vals[RECURSIVE_VALS_PER_THREAD - 1], &d_status[status_base + chunk_id]);
  }
  else {
    // Other chunks have only solved each 1024-sample sub-block from a zero
    // state. The partial carry is the end state of the whole chunk from a zero
    // state, so compose the sub-block end states with the one-sub-block
    // transition: state_b[i] = local_b[i] + sum_j h_j[1023 - i] * state_{b-1}[j],
    // where state[i] = y[end - 1 - i] and h_j is row j of corr.
    if (threadIdx.x >= (BLOCK_SIZE_RECURSIVE - num_recursive)) {
MATX_LOOP_UNROLL
      for (uint32_t b = 0; b < RECURSIVE_VALS_PER_THREAD; b++) {
        s_exch[b * num_recursive + (BLOCK_SIZE_RECURSIVE - 1 - threadIdx.x)] =
            vals[b];
      }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
      intype_strip state[MAX_RECURSIVE_COEFFS];
      intype_strip next[MAX_RECURSIVE_COEFFS];

MATX_LOOP_UNROLL
      for (uint32_t i = 0; i < num_recursive; i++) {
        state[i] = s_exch[i];
      }

      for (uint32_t b = 1; b < RECURSIVE_VALS_PER_THREAD; b++) {
MATX_LOOP_UNROLL
        for (uint32_t i = 0; i < num_recursive; i++) {
          next[i] = s_exch[b * num_recursive + i];
MATX_LOOP_UNROLL
          for (uint32_t j = 0; j < num_recursive; j++) {
            next[i] += corr[j * CORR_COLS + CORR_COLS - 1 - i] * state[j];
          }
        }

MATX_LOOP_UNROLL
        for (uint32_t i = 0; i < num_recursive; i++) {
          state[i] = next[i];
        }
      }

      const index_t part_base =
          carry_base + static_cast<index_t>(chunk_id) * num_recursive;
MATX_LOOP_UNROLL
      for (uint32_t i = 0; i < num_recursive; i++) {
        d_part_carries[part_base + num_recursive - 1 - i] = state[i];
      }

      // Release: the carry stores above are visible to any thread that
      // acquires this flag
      FilterSetStatus(&d_status[status_base + chunk_id], STATUS_FLAG_PARTIAL_COMPLETE);
    }
  }

  __syncthreads();

  // At this point our block is corrected based on all the information the
  // threads had. Now we do the grid synchronization by setting a flag saying we
  // are done, and look back at our immediate predecessor to see if it's done.
  // Have the first warp loop through to see if anything is ready.
  if (chunk_id > 0) {
    int to_check = chunk_id - threadIdx.x - 1;
    int lstatus = STATUS_FLAG_PARTIAL_COMPLETE;
    int full_complete;
    unsigned int last_full;

    if (threadIdx.x < 32) {
      // Keep looping until we have both a full carry present, and all the
      // carries after the full are partial. If a carry is full, but the partial
      // ones in between are not complete, we can't finish since there's not
      // enough information to finish the computation
      do {
        if (to_check >= 0) {
          lstatus = FilterGetStatus(&d_status[status_base + to_check]);
        }
      } while (__any_sync(~0, lstatus == STATUS_FLAG_INCOMPLETE) ||
               __all_sync(~0, lstatus != STATUS_FLAG_FULL_COMPLETE));

      // Get a bit mask of which threads. Note that the threads are "best"
      // starting from the LSB since those are closest to the answer
      full_complete = __ballot_sync(~0, lstatus == STATUS_FLAG_FULL_COMPLETE);
      last_full = __ffs(full_complete) - 1;

      // Each lane loads the carry whose flag it acquired: lanes before
      // last_full saw a partial flag and load that chunk's partial carry, and
      // lane last_full loads the full carry. Slot t of s_exch holds the carry
      // of chunk chunk_id - 1 - t.
      const index_t lane_carry =
          carry_base +
          static_cast<index_t>(chunk_id - 1 - static_cast<int>(threadIdx.x)) * num_recursive;
      if (threadIdx.x < last_full) {
MATX_LOOP_UNROLL
        for (uint32_t r = 0; r < num_recursive; r++) {
          s_exch[threadIdx.x * num_recursive + r] = d_part_carries[lane_carry + r];
        }
      }
      else if (threadIdx.x == last_full) {
MATX_LOOP_UNROLL
        for (uint32_t r = 0; r < num_recursive; r++) {
          s_exch[threadIdx.x * num_recursive + r] = d_full_carries[lane_carry + r];
        }
      }

      __syncwarp();

      // The first thread composes the carries until we can finally apply the
      // value to all threads. Carries are stored oldest first
      // (carry[k] = y[end - num_recursive + k]), while the correction state is
      // newest first (state[i] = y[end - 1 - i]). s_exch slot 0 holds our
      // immediate predecessor and slot last_full - 1 the chunk right after the
      // full carry, so walk the slots from last_full - 1 down to 0.
      if (threadIdx.x == 0) {
        intype_strip state[MAX_RECURSIVE_COEFFS];
        intype_strip next[MAX_RECURSIVE_COEFFS];
        // The chunk transition matrix is small: keep it in registers
        FilterType trans[MAX_RECURSIVE_COEFFS * MAX_RECURSIVE_COEFFS];
MATX_LOOP_UNROLL
        for (uint32_t k = 0; k < num_recursive * num_recursive; k++) {
          trans[k] = d_chunk_trans[k];
        }

MATX_LOOP_UNROLL
        for (uint32_t i = 0; i < num_recursive; i++) {
          state[i] = s_exch[last_full * num_recursive + num_recursive - 1 - i];
        }

        for (int lookback = static_cast<int>(last_full) - 1; lookback >= 0;
             lookback--) {
MATX_LOOP_UNROLL
          for (uint32_t i = 0; i < num_recursive; i++) {
            next[i] = s_exch[static_cast<uint32_t>(lookback) * num_recursive +
                             num_recursive - 1 - i];
MATX_LOOP_UNROLL
            for (uint32_t j = 0; j < num_recursive; j++) {
              next[i] += trans[i * num_recursive + j] * state[j];
            }
          }

MATX_LOOP_UNROLL
          for (uint32_t i = 0; i < num_recursive; i++) {
            state[i] = next[i];
          }
        }

MATX_LOOP_UNROLL
        for (uint32_t i = 0; i < num_recursive; i++) {
          s_exch[i] = state[i];
        }
      }
    }

    __syncthreads();

    // Now loop through applying all the correction factors. We've already
    // loaded the exchange values for the initial priming above
    block_idx = 0;
    do {
MATX_LOOP_UNROLL
      for (uint32_t r = 0; r < num_recursive; r++) {
        if ((tid + BLOCK_SIZE_RECURSIVE * static_cast<index_t>(block_idx)) < len) {
          vals[block_idx] += s_exch[r] * corr[r * CORR_COLS + threadIdx.x];
        }
      }

      __syncthreads();

      if (threadIdx.x >= BLOCK_SIZE_RECURSIVE - num_recursive) {
        s_exch[BLOCK_SIZE_RECURSIVE - threadIdx.x - 1] = vals[block_idx];
      }

      __syncthreads();
    } while (++block_idx < RECURSIVE_VALS_PER_THREAD);

    // Finally, let everyone know our chunk is done
    FilterPublishFullCarry<num_recursive>(
        &d_full_carries[carry_base + static_cast<index_t>(chunk_id) * num_recursive],
        vals[RECURSIVE_VALS_PER_THREAD - 1], &d_status[status_base + chunk_id]);
  }

// Write solution out
MATX_LOOP_UNROLL
  for (uint32_t r = 0; r < RECURSIVE_VALS_PER_THREAD; r++) {
    if ((tid + r * BLOCK_SIZE_RECURSIVE) < len) {
      FilterElem(d_out, batch, tid + static_cast<index_t>(r) * BLOCK_SIZE_RECURSIVE) = vals[r];
    }
  }

  return;
}

} // namespace detail_filter
#endif

}; // namespace matx

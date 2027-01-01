#include <metal_stdlib>
using namespace metal;

// Keeps results identical to the CPU reference: no product is fused into an addition unless the
// code says fma().
#pragma METAL fp contract(off)

// Every block kernel runs 256 threads per threadgroup and gives each thread 4 consecutive
// elements. Threads are numbered by SIMD-group, then lane, so that SIMD-group prefix sums follow
// element order. RadixMetalContext checks that the GPU can run this layout.
constant uint ELEMENTS_PER_THREAD = 4;
constant uint BLOCK_SIZE = 1024;
constant uint MAX_SIMD_GROUPS = 64;
constant uint BUCKETS = 16;

/// The first element of a thread.
static uint first_element(uint block, uint simd, uint lane, uint width) {
    return block * BLOCK_SIZE + (simd * width + lane) * ELEMENTS_PER_THREAD;
}

/// How many of a thread's elements exist. Only the last block can be short.
static uint valid_elements(uint first, uint count) {
    return first < count ? min(count - first, ELEMENTS_PER_THREAD) : 0;
}

// MARK: - Prefix scan

struct ScanParams {
    uint count;
    uint inclusive;
};

/// Scans each block on its own and writes the block's sum for the next level of the hierarchy.
/// `input` and `output` may be the same buffer. Sums wrap modulo 2^32.
kernel void scan_block_exclusive_u32(device const uint *input [[buffer(0)]],
                                     device uint *output [[buffer(1)]],
                                     device uint *blockSums [[buffer(2)]],
                                     constant ScanParams &p [[buffer(3)]],
                                     uint block [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint simds [[simdgroups_per_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint width [[threads_per_simdgroup]]) {
    threadgroup uint simdSums[MAX_SIMD_GROUPS];

    const uint first = first_element(block, simd, lane, width);
    const uint valid = valid_elements(first, p.count);
    uint values[ELEMENTS_PER_THREAD];
    uint sum = 0;
    for (uint j = 0; j < ELEMENTS_PER_THREAD; ++j) {
        values[j] = j < valid ? input[first + j] : 0;
        sum += values[j];
    }

    uint running = simd_prefix_exclusive_sum(sum);
    const uint simdSum = simd_sum(sum);
    if (lane == 0) {
        simdSums[simd] = simdSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0; s < simd; ++s) {
        running += simdSums[s];
    }
    for (uint j = 0; j < valid; ++j) {
        const uint next = running + values[j];
        output[first + j] = p.inclusive != 0 ? next : running;
        running = next;
    }

    if (simd == 0 && lane == 0) {
        uint total = 0;
        for (uint s = 0; s < simds; ++s) {
            total += simdSums[s];
        }
        blockSums[block] = total;
    }
}

/// Adds the scanned block sums of the level above to every element.
kernel void scan_add_block_offsets_u32(device uint *data [[buffer(0)]],
                                       device const uint *blockOffsets [[buffer(1)]],
                                       uint index [[thread_position_in_grid]]) {
    data[index] += blockOffsets[index / BLOCK_SIZE];
}

// MARK: - Reduction

/// Writes one sum per block. Repeat on the output until a single value is left.
kernel void reduce_sum_u32(device const uint *input [[buffer(0)]],
                           device uint *output [[buffer(1)]],
                           constant uint &count [[buffer(2)]],
                           uint block [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint simds [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint width [[threads_per_simdgroup]]) {
    threadgroup uint partials[MAX_SIMD_GROUPS];

    const uint first = first_element(block, simd, lane, width);
    const uint valid = valid_elements(first, count);
    uint sum = 0;
    for (uint j = 0; j < valid; ++j) {
        sum += input[first + j];
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partials[simd] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0 && lane == 0) {
        uint total = 0;
        for (uint s = 0; s < simds; ++s) {
            total += partials[s];
        }
        output[block] = total;
    }
}

/// Writes one minimum and one maximum per block. The first level reads the same buffer twice.
kernel void reduce_min_max_u32(device const uint *minima [[buffer(0)]],
                               device const uint *maxima [[buffer(1)]],
                               device uint *outMinima [[buffer(2)]],
                               device uint *outMaxima [[buffer(3)]],
                               constant uint &count [[buffer(4)]],
                               uint block [[threadgroup_position_in_grid]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint simds [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint width [[threads_per_simdgroup]]) {
    threadgroup uint2 partials[MAX_SIMD_GROUPS];

    const uint first = first_element(block, simd, lane, width);
    const uint valid = valid_elements(first, count);
    uint low = UINT_MAX;
    uint high = 0;
    for (uint j = 0; j < valid; ++j) {
        low = min(low, minima[first + j]);
        high = max(high, maxima[first + j]);
    }
    low = simd_min(low);
    high = simd_max(high);
    if (lane == 0) {
        partials[simd] = uint2(low, high);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0 && lane == 0) {
        uint2 result = uint2(UINT_MAX, 0);
        for (uint s = 0; s < simds; ++s) {
            result = uint2(min(result.x, partials[s].x), max(result.y, partials[s].y));
        }
        outMinima[block] = result.x;
        outMaxima[block] = result.y;
    }
}

// MARK: - Stream compaction

constant uint PREDICATE_INSIDE = 0;
constant uint PREDICATE_OUTSIDE = 1;

struct CompactParams {
    uint count;
    uint operation;
    uint a;
    uint b;
};

/// Writes 1 for every element to keep. Runs count + 1 threads: the extra flag is 0, so that the
/// exclusive scan leaves the number of kept elements at index `count`.
kernel void compact_flag_predicate(device const uint *input [[buffer(0)]],
                                   device uint *flags [[buffer(1)]],
                                   constant CompactParams &p [[buffer(2)]],
                                   uint index [[thread_position_in_grid]]) {
    if (index >= p.count) {
        flags[index] = 0;
        return;
    }
    const uint value = input[index];
    const bool inside = value >= p.a && value <= p.b;
    bool keep;
    if (p.operation == PREDICATE_INSIDE) {
        keep = inside;
    } else if (p.operation == PREDICATE_OUTSIDE) {
        keep = !inside;
    } else {
        keep = (value & p.a) == p.b;
    }
    flags[index] = keep ? 1 : 0;
}

kernel void compact_scatter_u32(device const uint *input [[buffer(0)]],
                                device const uint *flags [[buffer(1)]],
                                device const uint *offsets [[buffer(2)]],
                                device uint *output [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
    if (flags[index] != 0) {
        output[offsets[index]] = input[index];
    }
}

// MARK: - Radix sort

struct RadixParams {
    uint count;
    uint blocks;
    uint shift;
};

// Sixteen 8-bit counters in a uint4. A SIMD-group of up to 63 lanes holds at most 252 keys, so no
// counter can carry into the next one.
static uint4 digit_counter(uint digit) {
    uint4 counters = 0;
    counters[digit >> 2] = 1u << ((digit & 3) * 8);
    return counters;
}

static uint digit_count(uint4 counters, uint digit) {
    return (counters[digit >> 2] >> ((digit & 3) * 8)) & 0xFF;
}

static void store_digit_counts(uint4 counters, threadgroup ushort *simdCounts, uint simd) {
    for (uint digit = 0; digit < BUCKETS; ++digit) {
        simdCounts[simd * BUCKETS + digit] = ushort(digit_count(counters, digit));
    }
}

/// Counts the keys of each block by digit. Counts are grouped by digit first and block second, so
/// an exclusive scan over them gives the position of every block's first key of each digit.
kernel void radix_histogram_4bit(device const uint *keys [[buffer(0)]],
                                 device uint *counts [[buffer(1)]],
                                 constant RadixParams &p [[buffer(2)]],
                                 uint block [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint simds [[simdgroups_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint width [[threads_per_simdgroup]]) {
    threadgroup ushort simdCounts[MAX_SIMD_GROUPS * BUCKETS];

    const uint first = first_element(block, simd, lane, width);
    const uint valid = valid_elements(first, p.count);
    uint4 own = 0;
    for (uint j = 0; j < valid; ++j) {
        own += digit_counter((keys[first + j] >> p.shift) & 0xF);
    }
    const uint4 total = simd_sum(own);
    if (lane == 0) {
        store_digit_counts(total, simdCounts, simd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint digit = simd * width + lane;
    if (digit < BUCKETS) {
        uint sum = 0;
        for (uint s = 0; s < simds; ++s) {
            sum += simdCounts[s * BUCKETS + digit];
        }
        counts[digit * p.blocks + block] = sum;
    }
}

/// The output position of each of a thread's keys: the block's offset for the digit plus the
/// number of earlier keys in the block with the same digit. Equal digits keep their order.
/// Contains a barrier, so every thread of the group must call it.
static uint4 radix_destinations(uint4 digits, uint valid, device const uint *offsets,
                                threadgroup ushort *simdCounts, constant RadixParams &p,
                                uint block, uint simd, uint lane) {
    uint4 own = 0;
    uint4 rank = 0;
    for (uint j = 0; j < valid; ++j) {
        rank[j] = digit_count(own, digits[j]);
        own += digit_counter(digits[j]);
    }
    const uint4 before = simd_prefix_exclusive_sum(own);
    const uint4 total = simd_sum(own);
    if (lane == 0) {
        store_digit_counts(total, simdCounts, simd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0; j < valid; ++j) {
        const uint digit = digits[j];
        rank[j] += offsets[digit * p.blocks + block] + digit_count(before, digit);
        for (uint s = 0; s < simd; ++s) {
            rank[j] += simdCounts[s * BUCKETS + digit];
        }
    }
    return rank;
}

kernel void radix_scatter_keys_u32(device const uint *keys [[buffer(0)]],
                                   device uint *outKeys [[buffer(1)]],
                                   device const uint *offsets [[buffer(2)]],
                                   constant RadixParams &p [[buffer(3)]],
                                   uint block [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint width [[threads_per_simdgroup]]) {
    threadgroup ushort simdCounts[MAX_SIMD_GROUPS * BUCKETS];

    const uint first = first_element(block, simd, lane, width);
    const uint valid = valid_elements(first, p.count);
    uint4 key = 0;
    for (uint j = 0; j < valid; ++j) {
        key[j] = keys[first + j];
    }
    const uint4 destination =
        radix_destinations((key >> p.shift) & 0xF, valid, offsets, simdCounts, p, block, simd, lane);
    for (uint j = 0; j < valid; ++j) {
        outKeys[destination[j]] = key[j];
    }
}

kernel void radix_scatter_kv_u32(device const uint *keys [[buffer(0)]],
                                 device uint *outKeys [[buffer(1)]],
                                 device const uint *offsets [[buffer(2)]],
                                 constant RadixParams &p [[buffer(3)]],
                                 device const uint *values [[buffer(4)]],
                                 device uint *outValues [[buffer(5)]],
                                 uint block [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint width [[threads_per_simdgroup]]) {
    threadgroup ushort simdCounts[MAX_SIMD_GROUPS * BUCKETS];

    const uint first = first_element(block, simd, lane, width);
    const uint valid = valid_elements(first, p.count);
    uint4 key = 0;
    for (uint j = 0; j < valid; ++j) {
        key[j] = keys[first + j];
    }
    const uint4 destination =
        radix_destinations((key >> p.shift) & 0xF, valid, offsets, simdCounts, p, block, simd, lane);
    for (uint j = 0; j < valid; ++j) {
        outKeys[destination[j]] = key[j];
        outValues[destination[j]] = values[first + j];
    }
}

// MARK: - Float keys

// These work on bit patterns only, so subnormals and NaN payloads survive unchanged.

/// Maps IEEE 754 floats to integers with the same order: negative values have all bits inverted,
/// the others only the sign bit. -0.0 sorts directly before +0.0.
kernel void flip_float_to_sortable_u32(device uint *keys [[buffer(0)]],
                                       uint index [[thread_position_in_grid]]) {
    const uint bits = keys[index];
    keys[index] = bits ^ ((bits >> 31) != 0 ? 0xFFFFFFFFu : 0x80000000u);
}

kernel void unflip_sortable_u32_to_float(device uint *keys [[buffer(0)]],
                                         uint index [[thread_position_in_grid]]) {
    const uint bits = keys[index];
    keys[index] = bits ^ ((bits >> 31) != 0 ? 0x80000000u : 0xFFFFFFFFu);
}

// MARK: - Spatial hash grid

struct GridParams {
    uint count;
    uint bucketMask;
    float inverseCellSize;
    // Slightly more than the radius; see SpatialHashGrid.
    float reach;
    float radiusSquared;
};

static int2 cell_of(float2 position, float inverseCellSize) {
    return int2(floor(position * inverseCellSize));
}

static uint bucket_of(int2 cell, uint mask) {
    uint hash = (uint(cell.x) * 73856093u) ^ (uint(cell.y) * 19349663u);
    hash ^= hash >> 16;
    hash *= 0x9E3779B1u;
    hash ^= hash >> 15;
    return hash & mask;
}

kernel void spatial_hash_particles(device const float2 *positions [[buffer(0)]],
                                   device uint *hashes [[buffer(1)]],
                                   device uint *indices [[buffer(2)]],
                                   constant GridParams &p [[buffer(3)]],
                                   uint index [[thread_position_in_grid]]) {
    hashes[index] = bucket_of(cell_of(positions[index], p.inverseCellSize), p.bucketMask);
    indices[index] = index;
}

/// Writes the start and end of every occupied bucket. `ranges` holds start, end pairs and must be
/// zero on entry, which leaves empty buckets with an empty range.
kernel void spatial_cell_ranges(device const uint *sortedHashes [[buffer(0)]],
                                device uint *ranges [[buffer(1)]],
                                constant GridParams &p [[buffer(2)]],
                                uint index [[thread_position_in_grid]]) {
    const uint hash = sortedHashes[index];
    if (index == 0 || sortedHashes[index - 1] != hash) {
        ranges[2 * hash] = index;
    }
    if (index + 1 == p.count || sortedHashes[index + 1] != hash) {
        ranges[2 * hash + 1] = index + 1;
    }
}

struct NeighborCounter {
    uint count;

    void visit(uint) { ++count; }
};

struct NeighborList {
    device uint *indices;
    uint count;

    void visit(uint index) { indices[count++] = index; }
};

/// Visits every particle within the radius of `point` once. Different cells can share a bucket,
/// so a candidate counts only while its own cell is being visited.
template <typename Visitor>
static void visit_neighbors(float2 point, device const float2 *positions,
                            device const uint *sortedIndices, device const uint *ranges,
                            constant GridParams &p, thread Visitor &visitor) {
    const int2 low = cell_of(point - p.reach, p.inverseCellSize);
    const int2 high = cell_of(point + p.reach, p.inverseCellSize);
    for (int y = low.y; y <= high.y; ++y) {
        for (int x = low.x; x <= high.x; ++x) {
            const int2 cell = int2(x, y);
            const uint bucket = bucket_of(cell, p.bucketMask);
            const uint end = ranges[2 * bucket + 1];
            for (uint i = ranges[2 * bucket]; i < end; ++i) {
                const uint candidate = sortedIndices[i];
                const float2 position = positions[candidate];
                if (any(cell_of(position, p.inverseCellSize) != cell)) {
                    continue;
                }
                const float2 delta = position - point;
                if (fma(delta.x, delta.x, delta.y * delta.y) <= p.radiusSquared) {
                    visitor.visit(candidate);
                }
            }
        }
    }
}

/// Counts the neighbours of every particle, not including the particle itself.
kernel void spatial_count_neighbors(device const float2 *positions [[buffer(0)]],
                                    device const uint *sortedIndices [[buffer(1)]],
                                    device const uint *ranges [[buffer(2)]],
                                    device uint *neighborCounts [[buffer(3)]],
                                    constant GridParams &p [[buffer(4)]],
                                    uint index [[thread_position_in_grid]]) {
    NeighborCounter counter = {0};
    visit_neighbors(positions[index], positions, sortedIndices, ranges, p, counter);
    neighborCounts[index] = counter.count - 1;
}

/// Lists the particles around one point: their number, then their indices in no set order.
kernel void spatial_list_neighbors(device const float2 *positions [[buffer(0)]],
                                   device const uint *sortedIndices [[buffer(1)]],
                                   device const uint *ranges [[buffer(2)]],
                                   device uint *output [[buffer(3)]],
                                   constant GridParams &p [[buffer(4)]],
                                   constant float2 &point [[buffer(5)]]) {
    NeighborList list = {output + 1, 0};
    visit_neighbors(point, positions, sortedIndices, ranges, p, list);
    output[0] = list.count;
}

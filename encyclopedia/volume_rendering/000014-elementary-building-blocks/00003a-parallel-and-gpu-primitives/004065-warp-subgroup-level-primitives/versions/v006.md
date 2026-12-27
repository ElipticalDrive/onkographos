# Warp/Subgroup Level Primitives

Also called: Warp-level primitives, Subgroup operations, Shuffle operations

## Overview
Warp/Subgroup Level Primitives are GPU-specific mechanisms that allow threads within a single execution unit (a warp on NVIDIA, a subgroup/wavefront on AMD) to communicate directly via registers or on-chip interconnects, bypassing global and shared memory [G]. They solve the problem of high-latency synchronization and memory bandwidth pressure inherent in traditional parallel reductions and atomic operations [G]. Unlike sibling methods that rely on shared memory buffers or global atomics, these primitives leverage hardware-supported shuffle instructions and collective operations to achieve significantly lower latency and higher throughput for intra-warp data exchange [G].

## Shared principles
The core mechanism relies on the physical grouping of threads into warps (typically 32 threads on NVIDIA) or subgroups (32 or 64 threads on AMD) [G]. All threads in the group execute the same instruction stream (SIMT), allowing for synchronized collective operations without explicit barriers for simple shuffles [G].

Key shared characteristics include:
1. **Register-Local Communication:** Data is exchanged directly between thread registers using shuffle instructions (e.g., `__shfl_sync`, `subgroupShuffle`), avoiding memory loads/stores [G].
2. **Hardware Synchronization:** Operations are implicitly synchronized within the subgroup; no explicit barrier is required for shuffle-based communication, though barriers may be needed before/after collective arithmetic to ensure visibility [G].
3. **Collective Aggregation:** Primitives often provide built-in functions for reduction (sum, min, max) and ballot (bitmask collection) across the subgroup [G].
4. **Lane Indexing:** Each thread has a unique lane ID within the subgroup (0 to $N-1$), which is used as the source or destination index for shuffle operations [G].

## Subtopics

### [Subgroup Operations](3683-subgroup-operations.md)
Hardware-synchronized collective computations (sums, ballots) using fast on-chip registers. Chosen when general aggregation or predicate collection is needed.

### [Warp Shuffling](4949-warp-shuffling.md)
Single Buffer Shuffling (SBShuffle) using hardware shuffle instructions to reduce data in register space. Chosen for efficient color blending or reduction without shared memory allocation.

### [Warp-level Reduction](10224-warp-level-reduction.md)
Aggregating update requests (e.g., atomicMin) from threads targeting the same memory location to reduce contention. Chosen for dense rendering scenarios where multiple threads write to the same pixel.

## Background
Originating with NVIDIA's Kepler architecture (2012) which introduced warp shuffle instructions, and later standardized in OpenGL via `GL_KHR_shader_subgroup_*` extensions and Vulkan via `VK_KHR_shader_subgroup` [G]. AMD introduced equivalent "wavefront" primitives in GCN architecture [G]. These primitives are widely used in volume rendering for efficient compositing, depth peeling, and atomic deduplication where traditional shared memory approaches are too slow or resource-intensive [G].

## Sources

# Ray Compaction

Also called: SDF Ray Compaction

## Overview
Ray Compaction is a parallel GPU primitive that filters a list of ray payloads, removing terminated rays and packing the remaining active rays into a dense, contiguous array [S1, unofficial][S2, unofficial]. It prepares ray state for subsequent traversal or shading stages by eliminating rays that have already terminated [S1, unofficial][S2, unofficial]. Unlike [In-Kernel Stream Compaction (InK-Compact)](6991-in-kernel-stream-compaction-ink-compact.md), which is a general-purpose list reduction primitive, Ray Compaction specializes in ray state management and optionally separates shadow rays or rays outside the bounding box into distinct buffers [S2, unofficial][G]. It builds on [Parallel and GPU primitives](771-parallel-and-gpu-primitives.md) [G].

## How it works
**Inputs:**
- `rays_alive_old`: Array of ray payloads from the previous step [S1, unofficial].
- `rays_t_old`: Array of termination flags or distances, where a value `< 0` indicates termination [S1, unofficial].
- `src_payload`: Ray state struct containing `alive` flag and auxiliary fields [S2, unofficial].
- `src_positions`, `src_distances`, `src_prev_distances`, `src_total_distances`, `src_min_visibility`: Auxiliary ray state arrays [S2, unofficial].
- `aabb`: Axis-Aligned Bounding Box defining the volume of interest [S2, unofficial].

**Outputs:**
- `rays_alive`: Dense array of active ray payloads [S1, unofficial][S2, unofficial].
- `rays_t`: Dense array of corresponding termination flags or distances [S1, unofficial][S2, unofficial].
- `dst_final_payloads`, `dst_final_positions`, `dst_final_distances`: Arrays for shadow rays or rays outside the bounding box [S2, unofficial].

**Data Structures:**
- Ray Payload: A struct or parallel arrays containing ray state, including `payload`, `positions`, `distances`, `prev_distances`, `total_distances`, and `min_visibility` [S2, unofficial].
- Counters: Global atomic counters (`alive_counter`, `finalCounter`) initialized to 0 [S1, unofficial][S2, unofficial].

**Steps:**
1. Initialize global atomic counters `alive_counter` and `finalCounter` to 0 [S1, unofficial][S2, unofficial].
2. Launch a GPU kernel where each thread `n` processes one ray [G].
3. Determine ray status by checking if `rays_t_old[n] >= 0` [S1, unofficial] or if `src_payload.alive` is true [S2, unofficial].
4. If the ray is alive: compute `idx = atomicAdd(alive_counter, 1)` [S1, unofficial][S2, unofficial]. Copy `rays_alive_old[n]` to `rays_alive[idx]` and `rays_t_old[n]` to `rays_t[idx]` [S1, unofficial]. Copy `src_payload`, `src_positions[n]`, `src_distances[n]`, `src_prev_distances[n]`, `src_total_distances[n]`, and `src_min_visibility[n]` to destination arrays at `idx` [S2, unofficial].
5. If the ray is not alive: check if `aabb.contains(src_positions[n])` is true [S2, unofficial].
6. If inside the AABB: compute `idx = atomicAdd(finalCounter, 1)` [S2, unofficial]. Copy `src_payload`, `src_positions[n]`, and `src_distances[n]` to `dst_final` arrays [S2, unofficial]. Set `dst_final_distances[idx] = 1.0f` to encode a shadowing factor [S2, unofficial].
7. If outside the AABB: discard the ray in `compact_kernel_sdf` [S2, unofficial]. Copy all final samples in `compact_kernel_shadow_sdf` to track partial visibility [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compact_kernel(rays_alive_old, rays_t_old, src_payloads, src_positions, src_distances, src_prev_distances, src_total_distances, src_min_visibility, aabb, rays_alive, rays_t, dst_final_payloads, dst_final_positions, dst_final_distances):
    n = get_thread_index()  # [G]
    # Check termination using S1 flag or S2 boolean [S1, unofficial][S2, unofficial]
    is_alive = rays_t_old[n] >= 0 or src_payloads[n].alive
    if is_alive:
        idx = atomic_add(alive_counter, 1)  # [S1, unofficial][S2, unofficial]
        rays_alive[idx] = rays_alive_old[n]  # [S1, unofficial]
        rays_t[idx] = rays_t_old[n]  # [S1, unofficial]
        dst_final_payloads[idx] = src_payloads[n]  # [S2, unofficial]
        dst_final_positions[idx] = src_positions[n]  # [S2, unofficial]
        dst_final_distances[idx] = src_distances[n]  # [S2, unofficial]
        dst_final_prev_distances[idx] = src_prev_distances[n]  # [S2, unofficial]
        dst_final_total_distances[idx] = src_total_distances[n]  # [S2, unofficial]
        dst_final_min_visibility[idx] = src_min_visibility[n]  # [S2, unofficial]
    else:
        if aabb.contains(src_positions[n]):  # [S2, unofficial]
            idx = atomic_add(finalCounter, 1)  # [S2, unofficial]
            dst_final_payloads[idx] = src_payloads[n]  # [S2, unofficial]
            dst_final_positions[idx] = src_positions[n]  # [S2, unofficial]
            dst_final_distances[idx] = 1.0  # [S2, unofficial]
        # Rays outside AABB are discarded in compact_kernel_sdf [S2, unofficial]
        # In compact_kernel_shadow_sdf, all final samples are copied to track partial visibility [S2, unofficial]
```
*Note: `get_thread_index()` and `atomic_add()` are standard GPU primitives [G].*

**Parameters:**
- `alive_counter`: Atomic integer, initial value 0 [S1, unofficial][S2, unofficial].
- `finalCounter`: Atomic integer, initial value 0 [S2, unofficial].
- `aabb`: Bounding box for spatial culling [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** Atomic operations on counters must be used to avoid race conditions when multiple threads write to the same output array [S1, unofficial][S2, unofficial].
- **Boundaries:** The AABB check is critical for separating active rays from shadow rays or rays that should be discarded [S2, unofficial].
- **Termination Flag:** The definition of "terminated" varies, using either `t < 0` [S1, unofficial] or a boolean flag [S2, unofficial]. The implementer must ensure consistency with the preceding traversal step [G].

## Subtopics

### [Ray Buffer Reordering](4073-ray-buffer-reordering.md)
Rearranges compacted rays for spatial coherence and memory access optimization. Differs from [In-Kernel Stream Compaction (InK-Compact)](6991-in-kernel-stream-compaction-ink-compact.md) by focusing on data layout rather than list reduction [G].

### [In-Kernel Stream Compaction (InK-Compact)](6991-in-kernel-stream-compaction-ink-compact.md)
General-purpose parallel primitive that compacts valid elements into a contiguous array while preserving order, executed entirely within a single GPU kernel. Solves the bottleneck of conventional stream compaction requiring separate prefix-sum and scatter kernels.

## Operating characteristics
- **Time Complexity:** O(N) where N is the number of input rays, as each ray is processed once [G].
- **Memory Complexity:** O(M) where M is the number of active rays, for the output arrays [G].
- **Strengths:** Simple implementation, effective for dynamic ray lists where rays terminate at different times [S1, unofficial][S2, unofficial].
- **Limitations:** Atomic operations may introduce contention when many rays terminate simultaneously [G]. Does not reorder rays, potentially causing poor spatial coherence for subsequent traversal [S1, unofficial].

## Background
Ray Compaction is a common technique in GPU-based ray tracing and volume rendering, particularly in neural rendering frameworks like Instant Neural Graphics Primitives (NGP) and its variants [S2, unofficial]. It is used to manage the dynamic nature of ray lists where rays terminate at different times [S1, unofficial][S2, unofficial]. The method is typically implemented as a CUDA kernel, leveraging atomic operations for parallel insertion [S1, unofficial][S2, unofficial].

## Sources
[S1] megvii-research/cv-master-ex, https://github.com/megvii-research/cv-master-ex, fetched 2026-10-27 (unofficial)
[S2] jaeyeol816/Dynamic-NGPs, https://github.com/jaeyeol816/Dynamic-NGPs, fetched 2026-10-27 (unofficial)

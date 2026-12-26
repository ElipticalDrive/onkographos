# Per-Gaussian Backward

Also called: Bucket-based backward, Mallick et al. backward

## Overview
Per-Gaussian Backward is a backward pass optimization for 3D Gaussian Splatting that operates on fixed-size buckets of 32 Gaussians (one GPU warp) to efficiently compute gradients using warp-level primitives [S1]. It differs from standard pixel-parallel backpropagation by having each thread accumulate the gradient of a single Gaussian across an associated tile, replaying the alpha blending process from intermediate forward-pass buffers [S1]. This approach significantly reduces warp stalls that occur when threads synchronize while loading alpha blending states from global memory [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Forward pass buffers storing intermediate color and transmittance after every 32nd Gaussian, the final number of contributing Gaussians per pixel, and Gaussian attributes (position, covariance, opacity, color) [S1].
*   **Outputs:** Gradients for Gaussian attributes written to global memory [S1].

**Data Structures:**
1.  **Intermediate Buffers:** Allocated during the forward pass to store per-pixel state [S1].
    *   `intermediate_color[tile_id][pixel]`: Accumulated color after every 32nd Gaussian [S1].
    *   `intermediate_transmittance[tile_id][pixel]`: Accumulated transmittance after every 32nd Gaussian [S1].
    *   `contributing_count[tile_id][pixel]`: Final number of contributing Gaussians per pixel [S1].
    *   *Size:* Determined by the known lengths of the per-tile Gaussian lists [S1].
2.  **Bucket:** A group of 32 Gaussians associated with a single tile [S1].
3.  **Shared Memory Buffer:** Used by a warp (32 threads) to store alpha blending states (color/transmittance pairs) for the current bucket's pixels, with one state loaded per thread before computation [S1].

**Numbered Steps:**
1.  **Forward Pass Buffer Population:** During the forward rendering pass, after processing every 32nd Gaussian in a tile's list, write the current accumulated color and transmittance for all pixels in that tile into the intermediate buffers [S1]. Also, write the final count of contributing Gaussians per pixel [S1].
2.  **Bucket Launch:** For each tile, launch a kernel block where each thread block (warp) handles one bucket of 32 Gaussians [S1].
3.  **Thread Assignment:** In a warp of 32 threads, thread $i$ (where $i \in [0, 31]$) is responsible for computing the gradient contribution of the $i$-th Gaussian in the bucket across all pixels in the associated tile [S1].
4.  **Shared Memory Pre-loading:** All 32 threads in the warp collaboratively load a batch of alpha blending states into shared memory (one per thread) before they are needed [S1]. From that point on, the first thread in each warp reads the next state directly from shared memory instead of global memory [S1].
5.  **Gradient Replay:** Starting from the initial color and transmittance values stored in the buffers (or loaded into shared memory), the warp replays the blending process using warp-level primitives to efficiently compute the necessary gradients [S1].
6.  **Atomic Accumulation:** Each thread writes the accumulated gradients to global memory using atomics, as Gaussians can be inside multiple buckets across tiles [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def per_gaussian_backward(bucket_gaussians, tile_id, intermediate_color, intermediate_transmittance, shared_mem, gradients_global):
    # bucket_gaussians: list of 32 Gaussian objects
    # tile_id: integer tile identifier
    # intermediate_color[tile_id][pixel_idx]: color after every 32nd Gaussian
    # intermediate_transmittance[tile_id][pixel_idx]: transmittance after every 32nd Gaussian
    # shared_mem[thread_idx][pixel_idx]: pre-loaded blending state
    # gradients_global[gaussian_id]: accumulates gradients via atomics

    thread_idx = thread_id_in_warp()  # [G] standard thread index within warp
    gauss = bucket_gaussians[thread_idx]
    pixel_indices = rasterize_gaussian_to_tile(gauss, tile_id)  # [G] standard rasterization query returning pixel indices covered by the Gaussian

    # 1. Collaborative shared memory load
    for p in pixel_indices:
        shared_mem[thread_idx][p] = (intermediate_color[tile_id][p], intermediate_transmittance[tile_id][p])
    sync_threads()  # [G] warp barrier to ensure all loads complete

    # 2. Gradient replay using warp-level primitives
    color_grad = 0.0
    trans_grad = 0.0
    for p in pixel_indices:
        c, t = shared_mem[thread_idx][p]
        # Replay blending process to compute gradients [G]
        # The sources do not specify the exact chain-rule implementation for alpha blending gradients.
        dc = compute_alpha_blending_gradient(gauss, p, c, t)  # [G] standard chain-rule computation
        color_grad += dc

    # 3. Atomic accumulation to global memory
    gradients_global[gauss.id].position += gauss.position_grad
    gradients_global[gauss.id].covariance += gauss.covariance_grad
    gradients_global[gauss.id].opacity += gauss.opacity_grad
    gradients_global[gauss.id].color += color_grad
```

**Parameters:**
*   **Bucket Size:** 32 Gaussians (one warp) [S1].
*   **Tile Size:** Typically 16x16 pixels (256 pixels per tile) [G].
*   **Shared Memory Usage:** One alpha blending state (color/transmittance pair) per thread, loaded collaboratively before computation [S1].

**Edge Cases and Pitfalls:**
*   **Warp Stalls:** If threads are synchronized while the first thread loads alpha blending state from global memory, the entire warp stalls. This is mitigated by collaborative loading into shared memory [S1].
*   **Multiple Tile Membership:** A single Gaussian may contribute to multiple tiles. Therefore, gradient accumulation must use atomic operations in global memory [S1].
*   **Buffer Size:** The intermediate buffers must be sized according to the maximum number of 32-Gaussian buckets in any tile. This is determined by the per-tile Gaussian list lengths [S1].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of Gaussians, but with a significantly reduced constant factor due to warp-level parallelism and reduced global memory traffic [G].
*   **Memory Complexity:** Additional memory for intermediate buffers: $O(T \cdot B \cdot P)$ where $T$ is the number of tiles, $B$ is the average number of buckets per tile, and $P$ is the number of pixels per tile [G].
*   **Performance:** The shared memory optimization improves kernel runtime by up to 2x compared to the original Mallick et al. implementation [S1].
*   **Strengths:** Reduces atomic contention by parallelizing over Gaussians; minimizes global memory latency through shared memory usage; efficient use of warp-level primitives [S1].
*   **Limitations:** Requires additional memory for intermediate buffers; complex implementation due to warp-level synchronization and shared memory management; Gaussians spanning multiple tiles still require atomic writes [S1].

## Background
Per-Gaussian Backward was proposed by Mallick et al. [56] as a key optimization for 3D Gaussian Splatting training [S1]. It was later analyzed and improved by the Faster-GS team, who introduced the shared memory optimization to reduce warp stalls [S1]. The method is part of the broader effort to make differentiable volume rendering and radiance field optimization computationally efficient [S1].

## Sources
[S1] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26

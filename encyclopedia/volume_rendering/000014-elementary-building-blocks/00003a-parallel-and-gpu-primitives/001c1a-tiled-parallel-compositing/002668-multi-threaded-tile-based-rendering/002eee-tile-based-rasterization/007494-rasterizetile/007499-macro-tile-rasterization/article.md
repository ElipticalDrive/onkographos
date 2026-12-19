# Macro-tile Rasterization


## Overview
Macro-tile Rasterization is a GPU-accelerated technique for 3D Gaussian Splatting that replaces the standard four-stage per-tile Gaussian list materialization (bitmask generation, counting, prefix sum, fill) with inline visibility determination during the Gaussian load phase [S1, unofficial]. It decouples variable-rate mask iteration from fixed-rate blending arithmetic using a scheduling buffer to maintain high GPU utilization regardless of per-tile density [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A batch of $B_r$ Gaussians, a set of $M$ render tiles, a tile work queue $Q$, and a processing unit configuration of $W$ worker groups with $P$ threads each [S1, unofficial].
*   **Output:** Final pixel colors for all render tiles, computed via front-to-back alpha compositing [S1, unofficial].

**Data Structures:**
*   **Local Storage ($\mathcal{S}$):** Holds Gaussian data for the current batch. Fields: $\mathcal{S}.\text{pos}[j]$, $\mathcal{S}.\text{conic}[j]$, $\mathcal{S}.\text{color}[j]$ for position, conic, and color; $\mathcal{S}.\text{masks}[k \cdot M + \text{thread\_id}]$ stores transposed masks [S1, unofficial].
*   **Scheduling Buffer ($\mathcal{R}$):** Capacity $2B_d$, decouples variable-rate mask compaction from fixed-rate blending [S1, unofficial].
*   **Tile Work Queue ($Q$):** Contains active render tiles assigned to worker groups [S1, unofficial].

**Parameters:**
*   $B_r$: Total number of Gaussians in the batch.
*   $M$: Number of render tiles.
*   $P$: Number of threads per worker group.
*   $W$: Number of worker groups per processing unit.
*   $K = \lceil B_r / P \rceil$: Number of mini-batches [S1, unofficial].
*   $B_d$: Fixed-size drain batch size for blending [S1, unofficial].
*   Precision: Half-precision (fp16) is used for memory efficiency on commodity GPUs, as packed half-precision and single-precision share resources [S1, unofficial].

**Steps:**

1.  **Phase 1: Load and Inline Visibility**
    The processing unit cooperatively loads its batch of $B_r$ Gaussians into local storage in $K$ mini-batches of $P$ Gaussians, one per thread of a worker group [S1, unofficial]. During the load, each Gaussian is tested against all $M$ render tiles using a conservative overlap test on its opacity-threshold ellipse, producing a per-Gaussian tile-visibility mask [S1, unofficial]. These masks are transposed from per-Gaussian to per-tile format [S1, unofficial].

    *   Compute $K \leftarrow \lceil B_r / P \rceil$ [S1, unofficial].
    *   For each mini-batch $k$ from $\text{group\_id}$ to $K-1$ with stride $W$:
        *   Compute global Gaussian index $j \leftarrow k \cdot P + \text{thread\_id}$ [S1, unofficial].
        *   Load Gaussian data: $\mathcal{S}.\text{pos}[j], \mathcal{S}.\text{conic}[j], \mathcal{S}.\text{color}[j] \leftarrow \text{LoadGaussian}(j)$ [S1, unofficial].
        *   Test overlap: $\text{tile\_mask} \leftarrow \text{OverlapTest}(\mathcal{S}.\text{pos}[j], \mathcal{S}.\text{conic}[j])$. This produces an $M$-bit mask where bit $t$ is set if tile $t$ overlaps the Gaussian [S1, unofficial].
        *   Transpose mask: $\mathcal{S}.\text{masks}[k \cdot M + \text{thread\_id}] \leftarrow \text{TransposeMasks}(\text{tile\_mask})$. This converts the per-Gaussian mask into a per-tile visibility entry for this mini-batch [S1, unofficial].
    *   Synchronize all worker groups [S1, unofficial].
    *   If $\text{group\_id} = 0$:
        *   Compute valid tile mask: $\text{hit} \leftarrow \bigvee_{k=0}^{K-1} \mathcal{S}.\text{masks}[k \cdot M + \text{thread\_id}]$. This OR-reduce determines which tiles have at least one visible Gaussian in the batch [S1, unofficial].

2.  **Phase 2: Per-tile Rasterization**
    Active render tiles are assigned to worker groups via the tile work queue $Q$ [S1, unofficial]. For each claimed tile, the worker group iterates over the precomputed mask, extracting only the visible Gaussians from local storage [S1, unofficial]. A scheduling buffer $\mathcal{R}$ accumulates Gaussian indices from the mask, then drains them in fixed-size drain batches of $B_d$ Gaussians through an unrolled blending core [S1, unofficial]. This decouples variable-rate mask iteration from fixed-rate blending arithmetic [S1, unofficial]. Blending uses front-to-back alpha compositing with half-precision accumulators tracking per-pixel RGBT [S1, unofficial]. After each drain batch, a unanimous vote tests whether all pixels in the tile have reached transmittance saturation; if so, the worker group immediately claims the next tile from the queue [S1, unofficial].

    *   Claim a tile from $Q$ [S1, unofficial].
    *   Iterate over the precomputed mask for the claimed tile to extract visible Gaussian indices from $\mathcal{S}$ [S1, unofficial].
    *   Accumulate indices in scheduling buffer $\mathcal{R}$ [S1, unofficial].
    *   While $\mathcal{R}$ is not empty:
        *   Drain $B_d$ Gaussians from $\mathcal{R}$ [S1, unofficial].
        *   Perform $\text{FrontToBackBlend}$ on these $B_d$ Gaussians using half-precision accumulators [S1, unofficial].
        *   Test for transmittance saturation: If all pixels in the tile have $\prod T_i < \epsilon$, break and claim next tile [S1, unofficial].

3.  **Post-rasterization Compositing**
    Because each macro-tile's depth-sorted batches are processed sequentially, the final color is accumulated across batches [S1, unofficial].

    *   Walk each render tile's batch chain in depth order [S1, unofficial].
    *   Accumulate color using front-to-back alpha compositing with transmittance early-out:
        $$C = C_0 + T_0 \cdot C_1 + T_0 T_1 \cdot C_2 + \cdots$$
        with early termination when $\prod_i T_i < \epsilon$ [S1, unofficial].
    *   Each processing unit writes partial RGBT only for tiles with visible Gaussians using a sparse buffer indexed by a per-batch active-tile bitmask [S1, unofficial].
    *   Worker group reads compact stream of partial RGBT records [S1, unofficial].
    *   Tiles that saturate early skip remaining batches [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Algorithm 1 & 2: Macro-tile Rasterization
def MacroTileRasterization(B_r, M, W, P, Q, B_d, epsilon):
    K = (B_r + P - 1) // P
    S_pos = [None] * B_r
    S_conic = [None] * B_r
    S_color = [None] * B_r
    S_masks = [0] * (K * M)

    # Phase 1: Load and Inline Visibility
    for k in range(group_id, K, W):
        j = k * P + thread_id
        if j < B_r:
            S_pos[j], S_conic[j], S_color[j] = LoadGaussian(j)
            tile_mask = OverlapTest(S_pos[j], S_conic[j])
            S_masks[k * M + thread_id] = TransposeMasks(tile_mask)

    synchronize()

    hit = 0
    if group_id == 0:
        for k in range(K):
            hit |= S_masks[k * M + thread_id]

    # Phase 2: Per-tile Rasterization
    while True:
        tile = Q.claim()
        if tile is None: break

        R = []
        # Iterate over precomputed mask for claimed tile to extract visible gaussians
        for k in range(K):
            for t in range(M):
                if (S_masks[k * M + t] >> tile) & 1:
                    R.append(k * P + t)
                    if len(R) >= B_d:
                        # Front-to-back alpha compositing with half-precision accumulators
                        C_tile, T_tile = [0.0, 0.0, 0.0], 1.0
                        for idx in R:
                            c_i, t_i = CompositePixel(S_pos[idx], S_conic[idx], S_color[idx], tile)
                            C_tile = [C_tile[i] + T_tile * c_i for i in range(3)]
                            T_tile *= t_i
                            if T_tile < epsilon: break
                        tile.write_partial(C_tile, T_tile)
                        R = []
                        if T_tile < epsilon:
                            break
            if R:
                C_tile, T_tile = [0.0, 0.0, 0.0], 1.0
                for idx in R:
                    c_i, t_i = CompositePixel(S_pos[idx], S_conic[idx], S_color[idx], tile)
                    C_tile = [C_tile[i] + T_tile * c_i for i in range(3)]
                    T_tile *= t_i
                    if T_tile < epsilon: break
                tile.write_partial(C_tile, T_tile)
                R = []
            if T_tile < epsilon:
                break

    # Post-rasterization Compositing
    for tile in tiles:
        C = [0.0, 0.0, 0.0]
        T = 1.0
        for batch in tile.batches:
            for idx in batch:
                c_i, t_i = CompositePixel(S_pos[idx], S_conic[idx], S_color[idx], tile)
                C = [C[i] + T * c_i for i in range(3)]
                T *= t_i
                if T < epsilon: break
            if T < epsilon: break
        tile.write_output(C)

# Helper definitions
def LoadGaussian(j): return S_pos[j], S_conic[j], S_color[j]
def OverlapTest(pos, conic): return M_bitmask
def TransposeMasks(mask): return mask.T
def synchronize(): pass
def CompositePixel(pos, conic, color, tile): return color, transmittance
```

## Subtopics

### [HiGS Macro-tile Rasterization](23058-higs-macro-tile-rasterization.md)
HiGS Macro-tile Rasterization is a GPU-accelerated rasterization technique for 3D Gaussian Splatting that replaces standard per-tile bitmask generation and prefix-sum dispatch with inline visibility determination during Gaussian loading. It decouples work distribution from screen area by using a scheduling buffer to decouple variable-rate mask iteration from fixed-rate blending, bounding per-unit work to achieve resolution-stable frame times. Unlike baseline rasterizers where partitioning and sorting dominate frame time at high resolutions, HiGS reduces the partitioning bottleneck by ensuring the macro-tile pair count grows significantly slower than screen resolution.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The method replaces the standard four-stage per-tile Gaussian list materialization with inline visibility determination at low marginal cost [S1, unofficial]. The key benefit is that the partitioning bottleneck is reduced because the macro-tile pair count grows significantly slower than screen resolution [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. Local storage $\mathcal{S}$ holds $B_r$ Gaussians and $K \cdot M$ mask entries. The scheduling buffer $\mathcal{R}$ has capacity $2B_d$. Half-precision is used for memory efficiency [S1, unofficial].
*   **Measured Performance:** HiGS achieves 2.5–4.2 ms for a global radix sort over the same content, indicating significant savings compared to traditional sorting-based approaches [S1, unofficial].
*   **Strengths:** Decouples variable-rate mask iteration from fixed-rate blending, keeping utilization high regardless of per-tile density. Reduces partitioning bottleneck at high resolutions.
*   **Limitations:** Requires conservative overlap test on opacity-threshold ellipse, which may include some false positives. The inline visibility determination requires careful synchronization and mask transposition.
*   **When to use:** When rendering 3D Gaussian Splatting at high resolutions where traditional sorting and prefix-sum stages become a bottleneck.
*   **When not to use:** When the number of Gaussians is very small, or when the overhead of inline visibility determination outweighs the benefits of avoiding sorting.

## Background
Macro-tile Rasterization was introduced in the HiGS paper as a novel approach to 3D Gaussian Splatting rasterization [S1, unofficial]. It addresses the limitations of standard rasterizers that rely on explicit per-tile Gaussian lists, which require costly bitmask generation, counting, prefix sum, and fill stages. By moving visibility determination to the load phase and using macro-tiles to group work, HiGS achieves better scalability and performance on commodity GPUs.

## Sources
[S1] HiGS: A Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2606.00352, fetched 2026-10-29 (unofficial)

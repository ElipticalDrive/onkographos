# RasterizeTile
## Overview
RasterizeTile is the core kernel for processing a single screen tile in tiled parallel compositing architectures, specifically designed to decouple variable-rate mask compaction from fixed-rate blending [S1, unofficial]. Unlike sibling methods that process gaussians in a fixed order or without explicit buffering, RasterizeTile ensures that blending always consumes a fixed batch size $B_d$ from local shared memory, stabilizing performance across varying scene densities [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Tile index $t$, scheduling buffer capacity $2B_d$, drain batch size $B_d$, number of mini-batches $K$, number of threads $P$, batch stride $M$, tile pixel dimension $tile\_size$, saturation threshold $\varepsilon$, and the scene data structure $\mathcal{S}$ containing masks, alphas, and colors [S1, unofficial].
*   **Output:** Partially composited color $(R, G, B)$ and opacity $(T)$ for all pixels in tile $t$, stored in `tile_buf[t]` [S1, unofficial].

**Data Structures:**
*   **Scheduling Buffer $\mathcal{R}$:** A per-warp ring buffer in shared memory with capacity $2B_d$ elements [S1, unofficial]. It stores gaussian indices to be blended [S1, unofficial].
*   **Accumulators:** Per-pixel-pair accumulators $(R, G, B, T)$ [S1, unofficial]. Each thread $p$ owns $tile\_size^2/(2P)$ pixel-pairs [S1, unofficial].

**Parameters:**
*   $P$: Number of threads in the worker group [S1, unofficial].
*   $B_d$: Drain batch size (number of gaussians processed per blend step) [S1, unofficial].
*   $K$: Number of mini-batches per batch [S1, unofficial].
*   $\varepsilon$: Saturation threshold for early-out [S1, unofficial].
*   $M$: Batch stride for mask indexing [S1, unofficial].
*   $tile\_size$: Linear dimension of the tile in pixels [S1, unofficial].

**Algorithm Steps:**
1. Initialize per-pixel-pair accumulators $(R, G, B, T) \leftarrow (0, 0, 0, 1)$ [S1, unofficial].
2. Initialize scheduling buffer $\mathcal{R} \leftarrow \emptyset$ [S1, unofficial].
3. Iterate $k$ from $0$ to $K-1$:
    a. Retrieve mask $m \leftarrow \mathcal{S}.masks[k \cdot M + t]$ [S1, unofficial].
    b. Bit $g$ in $m$ is set if gaussian $g$ overlaps tile $t$ [S1, unofficial].
    c. Compact mask $m$ to extract valid gaussian indices [S1, unofficial].
    d. Enqueue compacted indices into $\mathcal{R}$: $\mathcal{R}.\text{EnqueueAll}(k \cdot P + \text{Compact}(m))$ [S1, unofficial].
    e. While $\mathcal{R}$ contains at least $B_d$ elements:
        i. Dequeue a batch of size $B_d$ from $\mathcal{R}$ [S1, unofficial].
        ii. Perform front-to-back blending: `FrontToBackBlend(dequeued_batch, $\mathcal{S}$, $R, G, B, T$)` [S1, unofficial].
        iii. Check for early-out: if all pixels are saturated ($\forall p: T[p] < \varepsilon$), skip remaining mini-batches [S1, unofficial].
4. Flush remaining elements in $\mathcal{R}$ via `FrontToBackBlend($\mathcal{R}.\text{Flush}(), \mathcal{S}, R, G, B, T$)` [S1, unofficial].
5. Store the partial RGBT results to the tile buffer: `StreamStore(tile_buf[t], R, G, B, T)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def RasterizeTile(t, S, P, Bd, K, epsilon, tile_size, M):
    # Each thread owns tile_size^2 / (2*P) pixel-pairs [S1, unofficial]
    num_pixels = tile_size**2 // (2 * P)
    # Initialize per-pixel-pair accumulators (R, G, B, T) <- (0, 0, 0, 1) [S1, unofficial]
    R_acc, G_acc, B_acc, T_acc = [0.0] * num_pixels, [0.0] * num_pixels, [0.0] * num_pixels, [1.0] * num_pixels
    
    # Scheduling buffer R in shared memory, capacity 2*Bd [S1, unofficial]
    sched_buf = []
    
    for k in range(K):
        # Retrieve mask m <- S.masks[k * M + t] [S1, unofficial]
        mask = S.masks[k * M + t]
        # Bit g in m is set if gaussian g overlaps tile t [S1, unofficial]
        # Compact mask m to extract valid gaussian indices [S1, unofficial]
        compacted = [g for g in range(len(mask)) if mask[g]]
        # Enqueue compacted indices into R: R.EnqueueAll(k * P + Compact(m)) [S1, unofficial]
        sched_buf.extend(idx + k * P for idx in compacted)
        
        # While R has at least Bd elements [S1, unofficial]
        while len(sched_buf) >= Bd:
            # Dequeue a batch of size Bd [S1, unofficial]
            batch = sched_buf[:Bd]
            sched_buf = sched_buf[Bd:]
            
            # Perform front-to-back blending [S1, unofficial]
            FrontToBackBlend(batch, S, R_acc, G_acc, B_acc, T_acc)
            
            # Check for early-out: if all pixels are saturated (forall p: T[p] < epsilon) [S1, unofficial]
            if all(t_val < epsilon for t_val in T_acc):
                break  # Skips remaining mini-batches, jumps to flush/store [S1, unofficial]
                
    # Flush remaining elements in R via FrontToBackBlend(R.Flush(), S, R, G, B, T) [S1, unofficial]
    if sched_buf:
        FrontToBackBlend(sched_buf, S, R_acc, G_acc, B_acc, T_acc)
        
    # Store the partial RGBT results to the tile buffer [S1, unofficial]
    StreamStore(tile_buf[t], R_acc, G_acc, B_acc, T_acc)

def FrontToBackBlend(batch, S, R, G, B, T):
    # Standard front-to-back alpha compositing [G]
    for idx in batch:
        alpha = S.alphas[idx]
        r, g, b = S.colors[idx]
        for p in range(len(T)):
            new_alpha = T[p] + alpha * (1.0 - T[p])
            R[p] = R[p] * (1.0 - alpha) + r * alpha
            G[p] = G[p] * (1.0 - alpha) + g * alpha
            B[p] = B[p] * (1.0 - alpha) + b * alpha
            T[p] = new_alpha

def StreamStore(buf, R, G, B, T):
    # Standard memory store operation [G]
    buf[:] = (R, G, B, T)
```

**Edge Cases and Pitfalls:**
*   **Precision:** The method uses half-precision for memory efficiency, though arithmetic precision details are deferred to implementation sections [S1, unofficial].
*   **Saturation:** The early-out condition relies on $T[p] < \varepsilon$ [S1, unofficial]. The source does not specify optimal $\varepsilon$ values [S1, unofficial].
*   **Buffer Overflow:** The scheduling buffer capacity is fixed at $2B_d$ [S1, unofficial]. The source implies the buffer decouples compaction from blending and absorbs bursts [S1, unofficial]. If the compacted mask size exceeds this, the algorithm as described may fail unless `EnqueueAll` handles overflow or the input is guaranteed to fit [S1, unofficial].

## Subtopics

### [Macro-tile Rasterization](23036-macro-tile-rasterization.md)
Macro-tile Rasterization is a GPU-accelerated technique for 3D Gaussian Splatting that replaces the standard four-stage per-tile gaussian list materialization (bitmask generation, counting, prefix sum, fill) with inline visibility determination during the gaussian load phase. It decouples work distribution from screen area by grouping render tiles into macro-tiles (8x4 or 8x8), bounding per-unit work to achieve resolution-stable frame times. Unlike baseline rasterizers where partitioning and sorting dominate frame time at high resolutions, HiGS reduces the partitioning bottleneck by ensuring the macro-tile pair count grows significantly slower than screen resolution.

## Operating characteristics
*   **Time Complexity:** The complexity is dominated by the number of gaussians overlapping the tile and the cost of mask compaction and blending [S1, unofficial]. The scheduling buffer helps amortize the cost of variable-rate compaction [S1, unofficial].
*   **Memory Complexity:** Requires shared memory for the scheduling buffer $\mathcal{R}$ of size $2B_d$ and per-pixel accumulators [S1, unofficial].
*   **Performance:** HiGS (which uses this method) reaches 67.0 dB PSNR without SH compression and 55.6 dB with the 32-byte SH-compression front end enabled by default [S1, unofficial]. The compositing algorithm itself is exact, and against ground-truth images both configurations produce no observable image-quality loss compared to the gsplat baseline [S1, unofficial].
*   **Strengths:** Decouples variable-rate mask compaction from fixed-rate blending, stabilizing performance [S1, unofficial]. Early-out optimization skips remaining mini-batches when pixels are saturated [S1, unofficial].
*   **Limitations:** Requires careful tuning of $B_d$ and buffer size [S1, unofficial]. Relies on efficient mask compaction [S1, unofficial].

## Background
RasterizeTile is part of the HiGS (Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting) framework [S1, unofficial]. It was introduced to address performance bottlenecks in tiled parallel compositing [S1, unofficial]. The method targets NVIDIA Blackwell GPUs and uses half-precision arithmetic for memory efficiency [S1, unofficial].

## Sources
[S1] HiGS: A Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2606.00352, fetched 2026-10-29 (unofficial)

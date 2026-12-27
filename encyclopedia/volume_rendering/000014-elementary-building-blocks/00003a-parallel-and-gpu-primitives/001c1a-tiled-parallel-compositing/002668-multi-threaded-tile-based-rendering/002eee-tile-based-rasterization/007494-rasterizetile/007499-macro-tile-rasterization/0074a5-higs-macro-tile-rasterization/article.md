# HiGS Macro-tile Rasterization


## Overview
HiGS Macro-tile Rasterization is a GPU-accelerated rasterization technique for 3D Gaussian Splatting that replaces standard per-tile bitmask generation and prefix-sum dispatch with a mask transpose and inline work queue construction during the gaussian load phase [S1, unofficial]. It decouples work distribution from screen area by grouping render tiles into macro-tiles (8x4 or 8x8), bounding per-unit work to achieve resolution-stable frame times [S1, unofficial]. Unlike baseline rasterizers where partitioning and sorting dominate frame time at high resolutions, HiGS reduces the partitioning bottleneck by ensuring the macro-tile pair count grows significantly slower than screen resolution [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- A batch of 3D Gaussians defined by position, covariance (Cholesky factor $C$), opacity, and spherical harmonic coefficients [S1, unofficial].
- Camera projection parameters [S1, unofficial].
- Macro-tile layout configuration (8x4 or 8x8 render tiles per macro-tile) [S1, unofficial].
- Global memory tile buffer (preallocated) [S1, unofficial].

**Outputs:**
- Partial RGBT (Red, Green, Blue, Transmittance) results stored in a global-memory sparse tile buffer [S1, unofficial].
- An active-tile bitmask indicating which render tiles within the macro-tile received gaussian contributions [S1, unofficial].

### Data Structures
1.  **Global-Memory Tile Buffer:** A preallocated dense array indexed by `(macro-tile batch, render tile within macro-tile)` [S1, unofficial].
    -   **Size:** 16 KB per batch slot at default 8x8 render-tile size [S1, unofficial].
    -   **Calculation:** 32 tiles per macro-tile $\times$ 64 pixels per tile $\times$ 4 RGBT channels $\times$ 2 bytes (half precision) [S1, unofficial].
    -   **Total Footprint:** $16B$ KB for $B$ macro-tile gaussian batches [S1, unofficial].
2.  **Active Mask:** A per-batch 32-bit integer stored out-of-band. Flags which render tiles received gaussians [S1, unofficial].
3.  **Shared Memory Ring Buffer:** A 2B-entry ring buffer storing gaussian indices, where $B$ is the batch size [S1, unofficial].
4.  **Register Storage:**
    -   32x32 bit matrix for mask transpose (one word per warp lane) [S1, unofficial].
    -   Gaussian attributes packed as `half2` to halve shared memory occupancy and register pressure [S1, unofficial].

### Parameters
-   **Macro-tile Layout:** 8x4 or 8x8 render tiles [S1, unofficial].
    -   For 8x4 layout, pixel coordinates $(x, y)$ relative to the macro-tile center satisfy $|x| \le 4$ and $|y| \le 2$ [S1, unofficial].
-   **Prescaling Factor:** Cholesky factors are prescaled to absorb log2 base conversion and coordinate scaling:
    $$ \tilde{C}'_{ij} = C_{ij} \times \frac{\text{tile\_size}}{2} \times \frac{\text{tile\_size}}{2} \times \text{tile\_size} $$
    This allows the rasterizer to evaluate opacity using a single half-precision `exp2` instruction without runtime base conversion [S1, unofficial].
-   **Batch Size ($B$):** Number of gaussians in a macro-tile batch [S1, unofficial].

### Algorithm Steps
1.  **Mask Transpose:**
    -   Each thread in a warp holds a 32x32 bit matrix in registers, where bit $j$ indicates if gaussian $j$ overlaps tile $i$ [S1, unofficial].
    -   Perform a 5-stage warp-shuffle butterfly operation to transpose the matrix in registers [S1, unofficial].
    -   After transpose, lane $i$ holds a word where bit $j$ indicates gaussian $j$ overlaps tile $i$ [S1, unofficial].
    -   This avoids atomics and shared-memory bank conflicts [S1, unofficial].

2.  **Build Tile Work Queue:**
    -   Warp 0 builds a work queue against a single shared-memory counter [S1, unofficial].
    -   Contention is kept warp-local [S1, unofficial].

3.  **Execute Blending Loop:**
    -   Drain gaussian indices from the shared memory ring buffer in batches of $B$ [S1, unofficial].
    -   Hoist position delta $dx$ and base Cholesky term $C_{base\_0} = C_0 \cdot dx$ outside the pixel-pair loop [S1, unofficial].
    -   For each gaussian:
        -   Load 4 shared-memory values (using `half2` packing) [S1, unofficial].
        -   Execute inner loop (~11 `half2` operations per pixel-pair) [S1, unofficial].
        -   Evaluate opacity:
            $$ \text{opacity} \times \text{exp2}(-\tilde{C}) $$
            where $\tilde{C}$ is the prescaled Cholesky factor [S1, unofficial].
    -   Each gaussian requires exactly 4 shared-memory loads regardless of the number of pixel-pairs owned by the thread [S1, unofficial].

4.  **Check Saturation:**
    -   After draining each batch, perform a warp-unanimous ballot vote to test if all pixel-pairs have saturated transmittance [S1, unofficial].
    -   If saturated, the warp immediately claims the next tile [S1, unofficial].

5.  **Write Partial Results:**
    -   Write partial RGBT results to the global-memory tile buffer [S1, unofficial].
    -   Use cache-bypassing streaming stores to prevent evicting reused gaussian data from cache [S1, unofficial].

6.  **Post-Rasterization Compositing:**
    -   A separate kernel assigns one warp per render tile [S1, unofficial].
    -   Walk parent macro-tile batches in depth order [S1, unofficial].
    -   Read partial RGBT from the sparse tile buffer only if the per-batch active-tile bitmask has the tile's bit set [S1, unofficial].
    -   Accumulate using front-to-back alpha blending with transmittance early-out [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def higs_macro_tile_rasterization(gaussians, camera, macro_tile_config, B):
    # Inputs: gaussians (list of dicts), camera, macro_tile_config (dict), B (batch size)
    # Outputs: partial_rgbt_buffer (global), active_mask (global)

    # 1. Mask Transpose
    # Compute overlap mask: bit j indicates if gaussian j overlaps tile i
    bit_matrix = [[0]*32 for _ in range(32)]
    for j, g in enumerate(gaussians):
        for i in range(32):
            if overlaps(g, camera, macro_tile_config, i):
                bit_matrix[i][j] = 1

    # Transpose 32x32 bit matrix using 5-stage warp-shuffle butterfly (conceptual warp primitive)
    # After transpose: lane i holds word where bit j indicates gaussian j overlaps tile i
    transposed_matrix = [0]*32
    for i in range(32):
        for j in range(32):
            transposed_matrix[i] |= (bit_matrix[j][i] << j)

    # 2. Build Tile Work Queue
    # Warp 0 builds queue against a single shared-memory counter
    shared_counter = 0
    work_queue = []
    if warp_id == 0:
        for i in range(32):
            if transposed_matrix[i] != 0:
                idx = shared_counter
                shared_counter += 1
                work_queue.append((i, transposed_matrix[i]))

    # 3. Execute Blending Loop
    # Shared memory ring buffer for gaussian indices (2B entries)
    ring_buffer = [0] * (2 * B)
    for k in range(len(gaussians)):
        ring_buffer[k % (2 * B)] = gaussians[k].id

    batch_idx = 0
    while batch_idx < len(gaussians):
        current_batch = gaussians[batch_idx : batch_idx + B]
        batch_idx += B

        for g in current_batch:
            # Hoist position delta dx and base Cholesky term C_base_0 = C_0 * dx
            dx = g.position - macro_tile_config['center']
            C_base_0 = g.C[0] * dx

            # Load 4 shared-memory values (half2 packed)
            attrs = load_gaussian_shared(g.id)

            # Inner loop (~11 half2 operations per pixel-pair)
            for pp in active_pixel_pairs:
                # Evaluate opacity: opacity * exp2(-C_tilde)
                C_tilde = compute_prescaled_chol(g.C, dx, macro_tile_config)
                alpha = g.opacity * exp2(-C_tilde)
                accumulate(pp, alpha, g.color, g.sh)

        # 4. Check Saturation
        # Warp-unanimous ballot vote to test if all pixel-pairs have saturated transmittance
        all_saturated = ballot_all(transmittance_saturated)
        if all_saturated:
            # Warp immediately claims the next tile
            break

    # 5. Write Partial Results
    # Write partial RGBT results to global-memory tile buffer using cache-bypassing streaming stores
    write_partial_results(partial_rgbt, cache_bypass=True)

    # 6. Update Active Mask
    active_mask = compute_active_mask(transposed_matrix)
    write_active_mask(active_mask)

def post_rasterization_compositing(active_masks, tile_buffer, macro_tile_batches):
    # Assign one warp per render tile
    tile_id = get_tile_id()

    # Walk parent macro-tile batches in depth order
    for batch in macro_tile_batches:
        # Read partial RGBT from sparse tile buffer only if per-batch active-tile bitmask has tile's bit set
        if active_masks[batch] & (1 << tile_id):
            partial_rgbt = read_tile_buffer(batch, tile_id)
            # Accumulate using front-to-back alpha blending with transmittance early-out
            composite(partial_rgbt)
            if transmittance_saturated():
                break

# Helper definitions (standard operations)
def overlaps(g, camera, config, tile_idx):
    # Standard visibility test returning boolean
    return True  # [G] Placeholder for exact projection math

def warp_shuffle_butterfly(matrix):
    # Conceptual CUDA warp primitive for 5-stage butterfly transpose
    return matrix  # [G] Abstracted per evidence

def atomic_add(var, val):
    return var + val  # [G] Standard atomic operation

def exp2(x):
    return 2**x  # [G] Standard math operation

def accumulate(pp, alpha, color, sh):
    # Standard front-to-back blending accumulation
    pass  # [G] Standard compositing math

def ballot_all(condition):
    return all(condition)  # [G] Standard warp vote

def write_partial_results(buffer, cache_bypass):
    pass  # [G] Standard memory store

def compute_active_mask(matrix):
    return sum(1 for row in matrix if row != 0)  # [G] Standard bit counting

def write_active_mask(mask):
    pass  # [G] Standard memory store

def get_tile_id():
    return 0  # [G] Standard thread indexing

def read_tile_buffer(batch, tile_id):
    return []  # [G] Standard memory load

def composite(partial_rgbt):
    pass  # [G] Standard blending

def transmittance_saturated():
    return False  # [G] Standard saturation check

def load_gaussian_shared(g_id):
    return []  # [G] Standard shared memory load

def compute_prescaled_chol(C, dx, config):
    return C  # [G] Standard prescaling math
```

### Edge Cases and Pitfalls
-   **Shared Memory Pressure:** `half2` packing halves shared memory occupancy for gaussian attributes and doubles the blending loop read rate, while also halving register pressure [S1, unofficial].
-   **Precision:** The prescaling and tile-relative coordinates keep operands below the fp16 range limit, avoiding overflow during Mahalanobis evaluation [S1, unofficial].
-   **Cache Eviction:** Writing partial results without cache-bypassing would evict reused gaussian data from cache, degrading performance [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** The macro-tile pair count grows only 1.3–1.8x from 1080p to 4K, compared to 2.5–3.4x for render-tile schemes [S1, unofficial].
-   **Memory Complexity:** The global-memory tile buffer footprint is $16B$ KB for $B$ macro-tile gaussian batches [S1, unofficial].
-   **Performance:**
    -   At 1080p 8x8 tiles, HiGS is 4.8x faster than gsplat (0.52 ms vs 2.49 ms mean) [S1, unofficial].
    -   At 4K 8x8 tiles, HiGS is 8.4x faster (0.82 ms vs 6.92 ms mean) [S1, unofficial].
    -   Sort stage accounts for 30–41% of intersection+sort time and under 0.08 ms even at 4K [S1, unofficial].
-   **Strengths:** Resolution-stable frame times; reduced partitioning bottleneck; efficient use of fp16 and shared memory [S1, unofficial].
-   **Limitations:** Requires preallocation of global-memory tile buffer; complex warp-shuffle implementation for mask transpose [S1, unofficial].
-   **When to Use:** High-resolution rendering (4K+) where baseline rasterizers suffer from partitioning bottlenecks [S1, unofficial].
-   **When Not to Use:** Low-resolution rendering where the overhead of macro-tile management may not be justified; scenes with extremely sparse gaussian distributions where tile saturation is rare [S1, unofficial].

## Background
HiGS Macro-tile Rasterization was introduced in the HiGS paper (2026) as part of a hierarchical rendering architecture for real-time 3D Gaussian Splatting [S1, unofficial]. It addresses the limitations of baseline rasterizers like gsplat, where partitioning and sorting dominate frame time at high resolutions [S1, unofficial]. The method builds on the concept of macro-tiles to decouple work distribution from screen area, enabling resolution-stable performance [S1, unofficial].

## Sources
[S1] HiGS: A Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2606.00352, fetched 2026-10-29 (unofficial)

# Local-GS

Also called: Local Gaussian Splatting, Tile-Local Warp Coherence

## Overview
Local-GS is a warp-coherent rendering paradigm that restructures alpha computation and reorganizes work around SIMT (Single Instruction, Multiple Threads) execution boundaries to reduce warp divergence and redundant computation in 3D Gaussian Splatting [S1, unofficial]. Unlike methods that focus on macroscopic scene culling or data compression, Local-GS operates as a pure kernel-level optimization that shifts focus to microscopic GPU execution boundaries, mitigating intra-block computational overhead [S1, unofficial]. It achieves this by enforcing tile-local execution through three stages: parameter hoisting, warp-level culling, and coherent blending [S1, unofficial].

## How it works
Local-GS operates on the set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [S1, unofficial]. The method processes image tiles (typically $16 \times 16$ pixels) and subdivides them into warp-aligned strips [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Set of projected 2D Gaussians for the current tile, including conic matrix coefficients $[a, b, c]$ and intrinsic opacity $o$ [S1, unofficial].
    *   Tile top-left global pixel coordinates $T = (T_x, T_y)^T$ [S1, unofficial].
    *   Global pixel coordinates $x = (x, y)^T$ for each thread [S1, unofficial].
*   **Outputs:**
    *   Alpha values $\alpha$ for each pixel covered by the Gaussians [S1, unofficial].
    *   Blended color and opacity contributions [S1, unofficial].

### Data Structures
*   **Hoisted Vector ($V_{\text{hoisted}}$):** A 6D vector $[A, B, C, D, E, F]^T$ stored in shared memory [S1, unofficial].
    *   Layout: One `float4` containing $[A, B, C, F]$ and one `float2` containing $[D, E]$ [S1, unofficial].
    *   This vector is computed once per Gaussian per tile and reused by all threads in the tile [S1, unofficial].
*   **Local Basis Vector ($B_{\text{local}}$):** A 6D vector $[x'^2, x'y', y'^2, x', y', 1]^T$ computed per pixel/thread [S1, unofficial].

### Numbered Steps

1.  **Tile-Local Coordinate Reformulation:**
    Shift the reference frame from global screen space to the local coordinate system of the execution tile [S1, unofficial].
    *   Calculate tile-local pixel coordinates: $x' = x - T_x$, $y' = y - T_y$ [S1, unofficial].
    *   Calculate Gaussian center offsets relative to the tile: $\Delta x = \mu_x - T_x$, $\Delta y = \mu_y - T_y$ [S1, unofficial].
    *   The displacement vector becomes $\tilde{x} = (x' - \Delta x, y' - \Delta y)^T$ [S1, unofficial].
    *   *Note:* This bounds coordinates to approximately $[-16, 32]$, preventing catastrophic cancellation errors associated with large global coordinates (e.g., $\approx 4000$ in 4K resolution) [S1, unofficial].

2.  **Gaussian Parameter Hoisting (Precomputation):**
    For each Gaussian covering the tile, compute the hoisted vector $V_{\text{hoisted}}$ using the canonical polynomial expansion of the log-alpha [S1, unofficial].
    *   The log-alpha is expanded as: $\ln(\alpha) = A x'^2 + B x'y' + C y'^2 + D x' + E y' + F$ [S1, unofficial].
    *   Compute $V_{\text{hoisted}}$ via the linear transformation:
        $$
        \begin{bmatrix} A \\ B \\ C \\ D \\ E \\ F \end{bmatrix} = 
        \begin{bmatrix} 
        -0.5 & 0 & 0 & 0 \\ 
        0 & -1.0 & 0 & 0 \\ 
        0 & 0 & -0.5 & 0 \\ 
        \Delta x & \Delta y & 0 & 0 \\ 
        0 & 0 & 0 & 1.0 \\ 
        -0.5\Delta x^2 & -\Delta x \Delta y & -0.5\Delta y^2 & 1.0 
        \end{bmatrix} 
        \begin{bmatrix} a \\ b \\ c \\ \ln(o) \end{bmatrix}
        $$
    *   Store $V_{\text{hoisted}}$ in shared memory [S1, unofficial].

3.  **Cooperative Staging:**
    All threads in the tile block cooperatively load the hoisted 6D parameter vectors and associated view-dependent colors from global memory into shared memory via coalesced transactions [S1, unofficial].

4.  **Warp-Level Culling:**
    Subdivide the $16 \times 16$ tile into $W_{\text{warp}} = 8$ independent $16 \times 2$ pixel sub-regions, mapping to a single 32-thread hardware warp [S1, unofficial].
    *   Determine the tight bounding box for the Gaussian within the warp's strip [S1, unofficial].
    *   The spatial footprint boundary under opacity threshold $\epsilon = 1/255$ is defined by the conic inequality $\tilde{x}^T \Sigma^{-1} \tilde{x} \le \tau$, where $\tau = 2 \ln(255 \cdot o)$ [S1, unofficial].
    *   If the warp's strip does not intersect the Gaussian's footprint, skip the entire warp to prevent wasted memory fetches and arithmetic [S1, unofficial].

5.  **Warp-Coherent Blending:**
    *   Compute the local basis vector for each pixel: $B_{\text{local}} = [x'^2, x'y', y'^2, x', y', 1]^T$ [S1, unofficial].
    *   Compute alpha using the dot product: $\alpha = \exp(V_{\text{hoisted}}^T \cdot B_{\text{local}})$ [S1, unofficial].
    *   Replace per-pixel branching with warp-uniform exit conditions [S1, unofficial].
    *   Restructure the blending loop into a dense FMA (Fused Multiply-Add) stream [S1, unofficial].
    *   Use a synchronization check with an early stop condition based on a threshold $T < 0.001$ [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def local_gs_tile_render(Tx, Ty, gaussians):
    # 1. Hoisting Stage: Precompute shared parameters
    hoisted_params = []
    for G in gaussians:
        dx = G.mu_x - Tx
        dy = G.mu_y - Ty
        a, b, c = G.conic_a, G.conic_b, G.conic_c
        ln_o = math.log(G.opacity)
        
        # Matrix multiplication from source [S1, unofficial]
        A = -0.5 * a
        B = -1.0 * b
        C = -0.5 * c
        D = dx * a + dy * b
        E = ln_o
        F = -0.5 * dx**2 * a - dx * dy * b - 0.5 * dy**2 * c + ln_o
        
        hoisted_params.append((A, B, C, F, D, E))
        
    # 2. Warp-Level Culling and Blending
    # Tile is 16x16, subdivided into 8 warps of 16x2 pixels
    for warp_id in range(8):
        y_start = warp_id * 2
        y_end = y_start + 2
        
        # Sources do not provide the exact culling loop implementation; 
        # standard conic inequality check applies.
        # if not warp_covers_strip(gaussians, Tx, Ty, warp_id, y_start, y_end):
        #     continue
            
        # 3. Cooperative Blending
        for y in range(y_start, y_end):
            for x in range(0, 16):
                # Tile-local coordinates
                xp = x
                yp = y - y_start
                
                # Compute Local Basis B_local = [xp^2, xp*yp, yp^2, xp, yp, 1]
                b0 = xp * xp
                b1 = xp * yp
                b2 = yp * yp
                b3 = xp
                b4 = yp
                b5 = 1.0
                
                alpha_sum = 0.0
                color_sum = [0.0, 0.0, 0.0]
                
                for i, (A, B, C, F, D, E) in enumerate(hoisted_params):
                    # Dot product V_hoisted . B_local
                    log_alpha = A*b0 + B*b1 + C*b2 + D*b3 + E*b4 + F*b5
                    alpha = math.exp(log_alpha)
                    
                    # Standard front-to-back alpha blending accumulation [G]
                    color_sum[0] += alpha * gaussians[i].color_r
                    color_sum[1] += alpha * gaussians[i].color_g
                    color_sum[2] += alpha * gaussians[i].color_b
                    alpha_sum += alpha * (1.0 - alpha_sum)
                    
                    # Early stop condition check [S1, unofficial]
                    if 1.0 - alpha_sum < 0.001:
                        break
                
                set_pixel_alpha(x, y, alpha_sum)
                set_pixel_color(x, y, color_sum)

def set_pixel_alpha(x, y, alpha):
    """Writes computed alpha to the tile's render target buffer."""
    pass

def set_pixel_color(x, y, color):
    """Writes accumulated color to the tile's render target buffer."""
    pass
```

### Parameters
*   **Tile Size:** $16 \times 16$ pixels [S1, unofficial].
*   **Warp Strip Size:** $16 \times 2$ pixels [S1, unofficial].
*   **Opacity Threshold ($\epsilon$):** $1/255$ for bounding box calculation [S1, unofficial].
*   **Coordinate Bounds:** Tile-local coordinates are bounded within $[-16, 32]$ [S1, unofficial].
*   **Early Stop Threshold:** $T < 0.001$ [S1, unofficial].

### Edge Cases and Pitfalls
*   **Catastrophic Cancellation:** In global coordinates (e.g., 4K resolution), $x$ and $\mu_x$ are around 4000 [S1, unofficial]. The absolute error bound $E_{\text{global}} \approx 4 \times 4000^2 \times 5.96 \times 10^{-8} \approx 3.81$, which overwhelms small signals (e.g., 0.04) [S1, unofficial]. The tile-local formulation bounds coordinates to $[-16, 32]$, reducing the error bound to $E_{\text{local}} \approx 4 \times 32^2 \times 5.96 \times 10^{-8} \approx 2.44 \times 10^{-4}$ [S1, unofficial].
*   **Register Pressure:** Registers per thread increase from 30 to 44 [S1, unofficial]. Implementation must ensure no register spilling occurs [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Significantly reduced SM active cycles [S1, unofficial]. On the truck scene, SM active cycles drop by 64.0% (from 1,270,684 to 456,134) [S1, unofficial].
*   **Memory Complexity:** Registers per thread increase from 30 to 44 [S1, unofficial].
*   **Measured Performance:**
    *   On Deep-Blending dataset with FlashGS on RTX 4080: 7.76x speedup with zero quality loss [S1, unofficial].
    *   On Tanks & Templates train scene: Kernel time reduces from 2.04 ms to 0.52 ms (PSNR 25.76 dB) [S1, unofficial].
    *   On bicycle scene (RTX 4080): Kernel time drops from 3.58 ms to 1.24 ms (2.89x speedup) [S1, unofficial].
    *   On A100: Speedy-Splat speedup reaches 2.00x at native resolution [S1, unofficial].
*   **Strengths:** Eliminates warp divergence, reduces branch instructions by 56.6%, and reduces divergent branches by 47.8% [S1, unofficial]. Orthogonal to culling, pruning, and compression methods [S1, unofficial].
*   **Limitations:** Increased register usage (30 to 44) [S1, unofficial]. Requires specific tile/warp subdivision logic [S1, unofficial].

## Subtopics

### Data Compression and Storage Optimization
Reduces VRAM usage by compressing Gaussian attributes. Chosen when memory bandwidth is the bottleneck. Local-GS is orthogonal to these methods and provides additional performance gains when combined. [Data Compression and Storage Optimization](12943-data-compression-and-storage-optimization.md)

### Hardware and Computational Acceleration
Exploits GPU architecture (shared memory, tensor cores) for faster rasterization. Chosen when raw kernel throughput is insufficient. Local-GS is a specific kernel-level implementation within this family. [Hardware and Computational Acceleration](16214-hardware-and-computational-acceleration.md)

### Occupancy Region Derivation & ϵ-Intersection Criterion
Computes tight 2D bounding boxes for Gaussians to minimize overdraw. Chosen to reduce unnecessary alpha blending. Local-GS uses a tight bounding box derived from this criterion for warp-level culling. [Occupancy Region Derivation & ϵ-Intersection Criterion](19020-occupancy-region-derivation-intersection-criterion.md)

### Gaussian Piling
Sorts and groups Gaussians by tile to improve cache locality. Chosen when tile traversal order causes cache misses. Local-GS operates on the rendering kernel level and is compatible with various organization strategies. [Gaussian Piling](19322-gaussian-piling.md)

### Parallel Differentiable Rasterization
Computes gradients for training. Chosen when optimizing scene parameters rather than inference. Local-GS optimizes the forward pass and is compatible with differentiable pipelines. [Parallel Differentiable Rasterization](19784-parallel-differentiable-rasterization.md)

### CoherentRaster
Optimizes thread scheduling and memory coalescing for rasterization. Chosen when warp divergence persists after culling. Local-GS is orthogonal to CoherentRaster. [CoherentRaster](23405-coherentraster.md)

## Background
Local-GS was introduced in the paper "Local-GS: Accelerating 3D Gaussian Splatting via Tile-Local Warp Coherence" [S1, unofficial]. It addresses microarchitectural limitations in 3DGS rendering, specifically warp divergence and redundant computation caused by irregular spatial distribution of Gaussians [S1, unofficial]. The method shifts optimization focus from macroscopic scene culling to microscopic GPU SIMT execution boundaries [S1, unofficial].

## Sources
[S1] Local-GS: Accelerating 3D Gaussian Splatting via Tile-Local Warp Coherence, https://doi.org/10.48550/arXiv.2606.16566, fetched 2026-10-29 (unofficial)

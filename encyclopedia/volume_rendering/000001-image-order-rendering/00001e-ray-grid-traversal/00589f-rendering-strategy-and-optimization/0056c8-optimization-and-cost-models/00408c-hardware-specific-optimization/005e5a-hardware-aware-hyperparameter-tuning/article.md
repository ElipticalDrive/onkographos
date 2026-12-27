# Hardware-Aware Hyperparameter Tuning

Also called: Hyperparameter Selection, XPR Hyperparameter Selection, automatic hyperparameter tuning

## Overview
Hardware-Aware Hyperparameter Tuning is an automatic process that determines optimal performance parameters (tile size, unroll factor, number of bins, batch divisor) for a specific scene and view set on a target hardware device, ensuring correctness and performance without manual tuning [S1, unofficial]. It sets itself apart from sibling methods like [GPU CSG Ray Tracing with Uniform Grid Index](4098-gpu-csg-ray-tracing-with-uniform-grid-index.md) by focusing on compile-time configuration of shader batch sizes and bin layouts rather than geometric traversal optimization or cache locality [S1, unofficial].

## How it works
The method operates in two distinct phases: profiling to establish safety bounds, and a sequential search to optimize performance parameters [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   The set of target views to be rendered [S1, unofficial].
*   The trained primitive parameters (e.g., Gaussian splats) [S1, unofficial].
*   The target hardware device (GPU or TPU) [S1, unofficial].

**Outputs:**
*   Optimal tile size [S1, unofficial].
*   Optimal unroll factor $U$ [S1, unofficial].
*   Optimal number of bins $L$ [S1, unofficial].
*   Optimal batch divisor $D$ [S1, unofficial].
*   Data-aware assignment of tiles to bins [S1, unofficial].
*   Global bounds $M$ and $I$ sufficient for all target views [S1, unofficial].

### Data Structures
The method relies on the following parameters, defined in the search space [S1, unofficial]:

| Parameter | Description | Search Space (GPU) | Search Space (TPU) |
| :--- | :--- | :--- | :--- |
| Tile size | Resolution of the tile grid | $\{8 \times 8, 16 \times 16\}$ | $\{16 \times 16, 32 \times 32\}$ |
| $P_{max}$ | Global accuracy/speed tuning knob | $\{4096, 8192\}$ | $\{4096, 8192\}$ |
| $L$ | Number of bins | $\{2, 4, 6, 8\}$ | $\{2, 4, 6, 8\}$ |
| $D$ | Batch divisor | $\{1, 2, 4, 8\}$ | $\{1, 2, 4, 8\}$ |
| $U$ | XLA unroll factor | $\{1, 2, 4, 8, 16, 32\}$ | $\{1, 2, 4, 8, 16, 32\}$ |

Bin upper bounds are also selected from hardware-specific sets [S1, unofficial]:
*   **GPU:** $\{64, 128, 256, 512, 768, 1024, 2048\}$
*   **TPU:** $\{256, 512, 768, 1024, 1280, 1536, 2048\}$

### Steps

#### Phase 1: Profiling and Bounds
1.  **Render Forward:** Render every target view exactly once using a forward-only pass (no gradients) [S1, unofficial].
2.  **Record Metrics:** For each view, record:
    *   $M$: The maximum number of primitives intersecting any tile [S1, unofficial].
    *   $I$: The maximum number of primitives intersecting any pixel (or relevant intersection count) [S1, unofficial].
    *   The number of primitives each tile intersects [S1, unofficial].
3.  **Set Global Bounds:** Set the global $M$ and $I$ to the observed maxima across all views. This guarantees bounds are sufficient without safety margins [S1, unofficial].

#### Phase 2: Sequential Parameter Search
The search proceeds in five sequential phases [S1, unofficial]. Each phase benchmarks candidates and selects the best performer [S1, unofficial].

1.  **Phase 1: Tile Size**
    *   Search space: Two candidates (hardware-specific) [S1, unofficial].
    *   Action: Profile each candidate. Different tile sizes change the tile grid topology, requiring separate profiling [S1, unofficial].

2.  **Phase 2: Unroll Factor $U$**
    *   Search space: $\{1, 2, 4, 8, 16, 32\}$ [S1, unofficial].
    *   Action: Benchmark all six candidates exhaustively [S1, unofficial].

3.  **Phase 3: Number of Bins $L$**
    *   Search space: $\{2, 4, 6, 8\}$ [S1, unofficial].
    *   Action: Benchmark all four candidates exhaustively [S1, unofficial].
    *   Tie-Breaker: If candidates are tied within a 2% noise tolerance, re-benchmark the lowest and highest tied candidates with additional runs to break the tie [S1, unofficial].

4.  **Phase 4: Re-search Unroll Factor $U$**
    *   Trigger: Executed whenever $L$ shifts the bin layout [S1, unofficial].
    *   Reason: A larger unrolled scan body shifts the tradeoff between instruction-level parallelism and register pressure [S1, unofficial].
    *   Action: Search $U$ again from the six candidates [S1, unofficial].

5.  **Phase 5: Batch Divisor $D$**
    *   Search space: $\{1, 2, 4, 8\}$ [S1, unofficial].
    *   Action: Search up to four candidates [S1, unofficial].
    *   Preference: Prefer $D=4$ within noise tolerance [S1, unofficial].

#### Data-Aware Assignment
*   Compute the assignment of tiles to bins based on the worst-case cumulative counts of primitives across all views recorded in Phase 1 [S1, unofficial]. This ensures that the bin capacity accommodates the maximum load [S1, unofficial].

### Formulas
The shader batch size $b_l$ for a bin with trip count $P_l$ is derived as [S1, unofficial]:

$$ b_l = \text{round\_to\_multiple}(\lfloor P_l / D \rfloor, U) $$

where $\text{round\_to\_multiple}(x, m)$ rounds $x$ to the nearest integer divisible by $m$ [G].

### Parameters and Typical Values
*   **Tile Size:** Depends on hardware. GPU: $\{8 \times 8, 16 \times 16\}$. TPU: $\{16 \times 16, 32 \times 32\}$ [S1, unofficial].
*   **Number of Bins ($L$):** Affects performance significantly [S1, unofficial]. Increasing bins initially increases FPS by reducing redundant computation [S1, unofficial]. Beyond an optimal count, FPS drops due to reduced SM occupancy and increased launch overhead [S1, unofficial].
*   **Batch Divisor ($D$):** Controls the granularity of early exit in the blend loop [S1, unofficial]. Smaller $D$ checks exit conditions less frequently (lower overhead, more wasted work) [S1, unofficial]. Larger $D$ enables tighter early termination (higher overhead) [S1, unofficial].
*   **Unroll Factor ($U$):** Specifies the XLA unroll factor for the inner loop over primitive entries in each shader batch [S1, unofficial].

### Edge Cases and Pitfalls
*   **Insufficient Bounds:** Any view whose $M$ or $I$ values exceed the chosen bounds can produce incorrect rendered images or a drop in accuracy. Profiling all target views is strictly necessary [S1, unofficial].
*   **Noise in Benchmarking:** The 2% noise tolerance in Phase 3 is critical to avoid selecting suboptimal parameters due to measurement variance [S1, unofficial].
*   **One-Time Cost:** The selection process takes only a few minutes and is a one-time cost, negligible relative to training time [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hardware_aware_hyperparameter_tuning(target_views, primitives, device_type):
    # Phase 1: Profiling and Bounds
    M_global = 0
    I_global = 0
    tile_primitives = {} # Maps (view_id, tile_id) to list of primitive indices
    
    for view in target_views:
        # Render forward pass (no gradients) to record metrics [S1, unofficial]
        render_result = render_forward(view, primitives)
        M_view = render_result.max_primitives_per_tile
        I_view = render_result.max_primitives_per_pixel
        tile_intersections = render_result.tile_primitive_counts
        
        if M_view > M_global: M_global = M_view
        if I_view > I_global: I_global = I_view
        for tile_id, prim_indices in tile_intersections.items():
            tile_primitives[(view.id, tile_id)] = prim_indices
            
    # Phase 2: Sequential Parameter Search
    tile_candidates = [(8, 8), (16, 16)] if device_type == 'GPU' else [(16, 16), (32, 32)]
    U_candidates = [1, 2, 4, 8, 16, 32]
    L_candidates = [2, 4, 6, 8]
    D_candidates = [1, 2, 4, 8]
    
    # Phase 1: Tile Size
    best_tile = max(tile_candidates, key=lambda t: benchmark_tile_size(t, M_global, I_global, tile_primitives))
    
    # Phase 2: Unroll Factor U (Initial)
    best_U = max(U_candidates, key=lambda u: benchmark_unroll(u, L=4, D=4, tile_size=best_tile, M=M_global, I=I_global))
    
    # Phase 3: Number of Bins L
    def score_L(L_val):
        return benchmark_bins(L_val, best_U, 4, best_tile, M_global, I_global)
    scores_L = {L: score_L(L) for L in L_candidates}
    max_score = max(scores_L.values())
    tied_L = [L for L, s in scores_L.items() if abs(s - max_score) / max_score < 0.02]
    
    if len(tied_L) > 1:
        low_L, high_L = min(tied_L), max(tied_L)
        # Re-benchmark lowest and highest tied candidates with additional runs [S1, unofficial]
        fps_low = benchmark_bins(low_L, best_U, 4, best_tile, M_global, I_global, runs=10)
        fps_high = benchmark_bins(high_L, best_U, 4, best_tile, M_global, I_global, runs=10)
        best_L = low_L if fps_low > fps_high else high_L
    else:
        best_L = tied_L[0]
        
    # Phase 4: Re-search Unroll Factor U at chosen L
    best_U = max(U_candidates, key=lambda u: benchmark_unroll(u, L=best_L, D=4, tile_size=best_tile, M=M_global, I=I_global))
    
    # Phase 5: Batch Divisor D
    # Prefer D=4 within noise tolerance [S1, unofficial]
    def score_D(D_val):
        return benchmark_batch_divisor(D_val, best_U, best_L, best_tile, M_global, I_global)
    scores_D = {D: score_D(D) for D in D_candidates}
    max_score_D = max(scores_D.values())
    tied_D = [D for D, s in scores_D.items() if abs(s - max_score_D) / max_score_D < 0.02]
    best_D = 4 if 4 in tied_D else tied_D[0]
    
    # Data-Aware Assignment
    # Compute assignment of tiles to bins based on worst-case cumulative counts across all views [S1, unofficial]
    bin_assignment = compute_bin_assignment(tile_primitives, best_L, M_global)
    
    return {
        'tile_size': best_tile, 'U': best_U, 'L': best_L, 'D': best_D,
        'bin_assignment': bin_assignment, 'M': M_global, 'I': I_global
    }

# Sources do not provide the benchmarking implementation; this would invoke the renderer with the given parameters and measure FPS [G].
def benchmark_tile_size(tile_size, M, I, tile_primitives):
    # Sources do not provide the benchmarking implementation; this would invoke the renderer with the given parameters and measure FPS [G].
    pass

def benchmark_unroll(U, L, D, tile_size, M, I, runs=1):
    # Sources do not provide the benchmarking implementation; this would invoke the renderer with the given parameters and measure FPS [G].
    pass

def benchmark_bins(L, U, D, tile_size, M, I, runs=1):
    # Sources do not provide the benchmarking implementation; this would invoke the renderer with the given parameters and measure FPS [G].
    pass

def benchmark_batch_divisor(D, U, L, tile_size, M, I, runs=1):
    # Sources do not provide the benchmarking implementation; this would invoke the renderer with the given parameters and measure FPS [G].
    pass

def compute_bin_assignment(tile_primitives, L, M):
    # Sources do not provide the implementation; compute assignment based on worst-case cumulative counts across all views [G].
    pass

def render_forward(view, primitives):
    # Standard forward rendering pass without gradients [G].
    pass
```

## Subtopics

### [Bayesian Hyperparameter Optimization for Volume Rendering](19411-bayesian-hyperparameter-optimization-for-volume-rendering.md)
This method is a multi-objective optimization process that automatically selects hyperparameters for HKTex UV-texture and multi-view image fitting, minimizing model storage size and mean squared errors across rendered views. It distinguishes itself from manual tuning by using a Tree-Structured Parzen Estimator (TPE) to navigate a search space of over 30 parameters, balancing the trade-off between reconstruction fidelity and memory footprint.

## Operating characteristics
*   **Time Complexity:** The profiling phase requires one forward render per target view [S1, unofficial]. The search phase involves a small constant number of benchmarks (2 tile sizes, 6 U candidates, 4 L candidates, 6 U candidates again, up to 4 D candidates) [S1, unofficial]. The total time is a few minutes, which is negligible relative to training time [S1, unofficial].
*   **Memory Complexity:** Depends on the storage of tile-primitive counts during profiling [S1, unofficial]. The bin assignment is computed from worst-case cumulative counts [S1, unofficial].
*   **Performance:** On an L40 GPU with the 360 dataset, XPR-4K achieves SSIM 0.87 and LPIPS 0.182 [S1, unofficial]. XPR-8K achieves SSIM 0.87 and LPIPS 0.182 [S1, unofficial]. LinPrim achieves SSIM 0.86 and LPIPS 0.190 for 360, and SSIM 0.83 and LPIPS 0.195 for 360 with XPR-8K [S1, unofficial].
*   **Scaling:** Increasing the number of bins initially increases FPS by reducing redundant computation [S1, unofficial]. Beyond an optimal count, FPS drops due to reduced SM occupancy and increased launch overheads [S1, unofficial].
*   **Strengths:** Automatic configuration eliminates manual tuning [S1, unofficial]. Data-aware bin assignment optimizes for specific scene geometry [S1, unofficial].
*   **Limitations:** Requires profiling all target views [S1, unofficial]. Performance is sensitive to the noise tolerance in benchmarking [S1, unofficial].

## Background
Hardware-Aware Hyperparameter Tuning was introduced as part of the XPR (Extensible Cross-Platform Point-Based Differentiable Renderer) framework [S1, unofficial]. It addresses the need for efficient rendering on diverse hardware (GPU, TPU) by automatically selecting parameters that balance instruction-level parallelism, register pressure, and early termination granularity [S1, unofficial].

## Sources
[S1] XPR: An Extensible Cross-Platform Point-Based Differentiable Renderer, https://doi.org/10.48550/arxiv.2606.11529, fetched 2026-10-26 (unofficial)

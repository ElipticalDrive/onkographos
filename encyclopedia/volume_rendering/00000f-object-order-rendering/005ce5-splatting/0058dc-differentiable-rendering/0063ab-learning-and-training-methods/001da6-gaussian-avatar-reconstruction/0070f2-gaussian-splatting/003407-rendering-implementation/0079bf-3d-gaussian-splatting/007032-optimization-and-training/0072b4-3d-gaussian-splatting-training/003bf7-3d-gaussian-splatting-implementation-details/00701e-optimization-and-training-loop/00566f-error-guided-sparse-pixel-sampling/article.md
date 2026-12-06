# Error-Guided Sparse Pixel Sampling

Also called: Err-SPS, Tile-Wise Pixel Sampling (EPS), Tile-wise Sparse Pixel Sampling, sparse pixel training

## Overview
Error-Guided Sparse Pixel Sampling (Err-SPS), also known as Tile-Wise Pixel Sampling (EPS), is a training acceleration strategy for 3D Gaussian Splatting that restricts loss evaluation and gradient computation to a sparse subset of pixels per tile [S1, unofficial]. It solves the problem of redundant gradient computation in well-reconstructed regions by reallocating optimization effort to perceptually informative, challenging pixels [S1, unofficial]. Unlike vanilla 3DGS which processes all pixels, Err-SPS operates on a tile-wise basis to prioritize difficult regions while skipping those that are already well-explained [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Current Gaussian primitives $G$, camera views $V_t$ for tile $t$, ground truth images $I$, current error map $E$, current age map $A$, training progress $\rho_t$, and sampling rate parameters $(K_t, r_t)$ [S1, unofficial].
*   **Outputs:** Updated Gaussian parameters $G$, updated error map $E$, updated age map $A$, and gradients $\nabla G$ [S1, unofficial].

**Data Structures:**
*   **Error Map ($E$):** A 2D array aligned with the image resolution, storing the exponential moving average (EMA) of reconstruction error per pixel [S1, unofficial]. Initialized to zero or a small constant [G].
*   **Age Map ($A$):** A 2D array aligned with the image resolution, storing the number of consecutive iterations a pixel has *not* been sampled [S1, unofficial]. Initialized to zero [G].
*   **Sampled Pixel Set ($P_{t,v}$):** A list of pixel coordinates $(u, v)$ for view $v$ in tile $t$ selected for optimization [S1, unofficial].

**Numbered Steps:**
1.  **Query Sampling Schedule:** Determine the target sampling rate $(K_t, r_t)$ for the current tile based on maximum/minimum rates, initial error, and training progress [G].
2.  **View Selection:** Select a subset of views $V_t$ for the tile using geometry-aware view sampling (GVS) [S1, unofficial].
3.  **Tile-Wise Pixel Sampling:** For each view $v \in V_t$, identify pixels within the tile boundaries [G]. Rank pixels by a combined score of their current error value $E(p)$ and age $A(p)$ [S1, unofficial]. Select the top $K_t$ pixels (or a fraction $r_t$ of the tile area) to form the sampled set $P_{t,v}$ [S1, unofficial]. Pixels not selected are skipped for gradient computation in this iteration [S1, unofficial].
4.  **Gather Ground Truth and Error:** Retrieve ground truth colors $c^*$ and current errors $e^*$ for the sampled pixels $P_{t,v}$ from the image buffer and error map [S1, unofficial].
5.  **Sparse Forward Rendering:** Perform rasterization only for the sampled pixels $P_{t,v}$ [S1, unofficial]. Compute the rendered colors $o$ and depths $d$ for these specific pixels [S1, unofficial].
6.  **Sparse Loss and Gradients:** Compute the loss $L$ only over the sampled pixels $P_{t,v}$:
    $$L = \mathbb{E}_{v \in V_t, p \in P_{t,v}} [\ell_1(p)] + \mathbb{E}_{v \in V_t, \tau} [\lambda_\tau^{ncc} L_\tau^{S-NCC}]$$
    where $\ell_1(p)$ is the L1 loss at pixel $p$, $\lambda_\tau^{ncc}$ is a weighting coefficient, and $L_\tau^{S-NCC}$ is the sparse Normalized Cross-Correlation term [S1, unofficial]. Compute gradients $\nabla c, \nabla d$ with respect to the rendered values [S1, unofficial].
7.  **EMA Error-Map Update:** Update the global error map $E$ using an exponential moving average of the computed pixel losses $L_{pix}$ for the sampled pixels [S1, unofficial]. For sampled pixels: $E(p) \leftarrow \alpha E(p) + (1-\alpha) L_{pix}(p)$ [S1, unofficial]. For unsampled pixels, $E(p)$ remains unchanged [G].
8.  **Gaussian Backward:** Propagate gradients $\nabla c, \nabla d$ back to the Gaussian primitives using the per-Gaussian backward mechanism (splat-parallel computation) [S1, unofficial]. This yields gradients $\nabla G$ for the Gaussian parameters (position, scale, rotation, opacity, SH coefficients) [S1, unofficial].
9.  **Solve Gaussian Updates:** Apply the optimizer (e.g., a hybrid solver with Hessian-informed updates and Adam moment damping) to update the Gaussian parameters $G$ using $\nabla G$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def error_guided_sparse_pixel_sampling(G, views, images, E, A, progress, K_max, K_min, E_init, alpha_ema):
    """
    G: List of Gaussian primitives
    views: List of camera views for the current tile
    images: Ground truth images indexed by view
    E: Current error map (2D array)
    A: Current age map (2D array)
    progress: Training progress [0, 1)
    K_max, K_min: Sampling rate bounds
    E_init: Initial error value
    alpha_ema: EMA decay factor for error map
    
    Returns: Updated G, E, A
    """
    # 1. Query Sampling Schedule [G]
    # Schedule logic not detailed in sources; typically interpolates between K_max and K_min based on progress
    K_t = K_max - (K_max - K_min) * progress
    
    # 2. View Selection [G]
    # Geometry-aware view selection not detailed in sources; returns subset of views
    selected_views = views
    
    # 3. Tile-Wise Pixel Sampling
    sampled_pixels = []  # List of (view_idx, u, v)
    for v_idx, view in enumerate(selected_views):
        # Get pixel coordinates within the tile boundaries for view v [G]
        tile_coords = [(u, v) for u in range(tile_u_start, tile_u_end) for v in range(tile_v_start, tile_v_end)]
        
        # Compute sampling score combining error and age [S1, unofficial]
        scores = [E[u, v] + A[u, v] for u, v in tile_coords]
        
        # Rank pixels by score in descending order
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        
        # Select top K_t pixels
        num_to_sample = min(K_t, len(tile_coords))
        selected_indices = ranked_indices[:num_to_sample]
        
        # Add to global sampled set for this tile
        for idx in selected_indices:
            u, v = tile_coords[idx]
            sampled_pixels.append((v_idx, u, v))
            
    # 4. Gather Ground Truth and Error
    gt_colors = [images[v_idx][u, v] for v_idx, u, v in sampled_pixels]
    
    # 5. Sparse Forward Rendering
    rendered_colors, rendered_depths = sparse_rasterize_forward(G, sampled_pixels)
    
    # 6. Sparse Loss and Gradients
    l1_losses = [abs(rendered_colors[i] - gt_colors[i]) for i in range(len(sampled_pixels))]
    # Sparse NCC loss computation [S1, unofficial]
    ncc_losses = compute_sparse_ncc(rendered_depths, sampled_pixels)
    losses = [l1_losses[i] + lambda_ncc * ncc_losses[i] for i in range(len(sampled_pixels))]
    
    # Compute gradients w.r.t rendered values [G]
    grad_rendered = [losses[i] for i in range(len(sampled_pixels))]
    
    # 7. EMA Error-Map Update
    for v_idx, u, v in sampled_pixels:
        loss_val = losses[sampled_pixels.index((v_idx, u, v))]
        E[u, v] = alpha_ema * E[u, v] + (1 - alpha_ema) * loss_val
        
    # 8. Gaussian Backward
    grad_G = sparse_rasterize_backward(G, sampled_pixels, grad_rendered)
    
    # 9. Solve Gaussian Updates [G]
    # Optimizer step not detailed in sources; applies Hessian-informed updates with Adam moment damping
    G = optimizer_step(G, grad_G)
    
    # Update Age Map
    for v_idx, u, v in sampled_pixels:
        A[u, v] = 0
    for u, v in tile_coords:
        if (selected_views.index(views[v_idx]), u, v) not in sampled_pixels:
            A[u, v] += 1
            
    return G, E, A
```

**Parameters:**
*   $\alpha_{ema}$: EMA decay factor for error map update. Typical value: Not explicitly given in sources [S1, unofficial].
*   $K_t$: Number of pixels to sample per tile. Typical value: Not explicitly given, but results show significant reduction in NGS (Number of Gaussians/Splats processed) [S1, unofficial].
*   $\lambda_\tau^{ncc}$: Weighting coefficient for sparse NCC loss. Typical value: Not given in sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Degenerate Input:** If all pixels in a tile have zero error, sampling may be arbitrary [S1, unofficial]. The age map helps mitigate this by prioritizing pixels that haven't been sampled recently [S1, unofficial].
*   **Precision:** Floating point precision in error map updates should be sufficient to distinguish small differences in loss [G].
*   **Quality Degradation:** Relying *solely* on sparse-pixel L1 supervision degrades reconstruction quality, particularly high-frequency details [S1, unofficial]. It requires complementary geometry-aware view sampling and sparse NCC regularization [S1, unofficial].
*   **Random Sampling Failure:** Replacing Err-SPS with random pixel sampling (RPS) causes failure to preserve high-frequency details and drops in PSNR [S1, unofficial].

## Subtopics

### TurboGS
The full framework that incorporates Err-SPS along with geometry-aware view sampling, sparse NCC regularization, error-driven density control, and a hybrid optimizer. Choose when maximum training acceleration is needed with minimal quality loss. [TurboGS](15697-turbogs.md)

### Geometry-Aware View Sampling
A complementary technique that selects views based on geometric relevance, often used in conjunction with Err-SPS to ensure informative views are processed [S1, unofficial]. [Active View Selection and Residual Learning for 3DGS](20899-active-view-selection-and-residual-learning-for-3dgs.md)

### Sparse NCC Regularization
A loss component that provides sparse yet effective supervision to preserve fine details, compensating for the information loss from sparse pixel sampling [S1, unofficial]. [Loss Function Design](19337-loss-function-design.md)

## Operating characteristics
*   **Time Complexity:** Significantly reduces training time [S1, unofficial]. On Mip-NeRF 360, Err-SPS reduces training time from 891s to 85s compared to vanilla 3DGS [S1, unofficial].
*   **Memory Complexity:** Reduces the number of Gaussians/Splats processed (NGS) from 2.73M to 0.76M, lowering memory bandwidth usage during rasterization and backward pass [S1, unofficial].
*   **Measured Performance:** On Mip-NeRF 360, Err-SPS alone reduces training time by ~90% and NGS by ~72% [S1, unofficial]. Full TurboGS (with all components) achieves 77s training time and 0.64M NGS [S1, unofficial].
*   **Strengths:** Drastic reduction in training time; efficient allocation of computation to informative pixels; preserves tile-parallel forward execution [S1, unofficial].
*   **Limitations:** Can introduce subtle rippling artifacts in low-frequency regions with weak texture variations (e.g., walls or ceilings) if sparse supervision is not balanced with regularization [S1, unofficial]. Requires careful tuning of sampling rates and EMA parameters [S1, unofficial].
*   **When to Use:** When training time is a bottleneck and high-frequency detail preservation is critical (with complementary NCC loss) [S1, unofficial].
*   **When Not to Use:** When training on scenes with large uniform regions without complementary regularization, or when random sampling is used instead (which performs poorly) [S1, unofficial].

## Background
Error-Guided Sparse Pixel Sampling was introduced as part of the TurboGS framework by Hanson et al. in 2026 (preprint) [S1, unofficial]. It addresses the observation that as 3DGS training progresses, only a small subset of pixels remains difficult to reconstruct, while most become well-explained and yield marginal gradients [S1, unofficial]. The method builds on the concept of prioritized sampling, adapting it to the tile-wise rasterization structure of 3DGS [S1, unofficial].

## Sources
[S1] TurboGS: Accelerating 3D Gaussian Splatting via Error-Guided Sparse Pixel Sampling and Optimization, https://doi.org/10.48550/arXiv.2606.15924, fetched 2026-10-29 (unofficial)

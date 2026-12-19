# Hybrid Transparency

Also called: Core-Tail Blending, Hybrid Transparency Blending, Hybrid Transparency-based blending, Hybrid transparency for 3DGS, Partial depth-ordering blending

## Overview
Hybrid Transparency is a blending formulation for 3D Gaussian Splatting that combines depth-ordered alpha blending for the first $K$ fragments (the 'core') with order-independent accumulation for the remaining fragments (the 'tail') to mitigate popping artifacts while maintaining real-time performance [S1, S2]. Unlike standard 3DGS which uses approximate view-space depth sorting (causing popping) or StopThePop which uses expensive hierarchical sorting, Hybrid Transparency guarantees correct depth ordering for the front-most contributions per pixel and uses fast, unsorted blending for the rest [S1]. It is particularly suited for VR and dynamic scenes where temporal stability is critical [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians defined by mean $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$ (or scale/orientation), opacity $o$, and color $\mathbf{c}$ [G]. Camera parameters (view/projection matrices).
*   **Output:** Final pixel color $\mathbf{C}_{final}$ and opacity $\alpha_{final}$.

**Data Structures:**
*   **Core Buffer:** For each pixel, a buffer storing up to $K$ fragments. Each fragment stores depth $x_{view}$, opacity $\alpha$, color $\mathbf{c}$, and transmittance contribution. To optimize register usage and insertion sort performance, each thread uses a compact 64-bit data structure to store core fragments [S2].
*   **Tail Accumulators:** Per-pixel accumulators for the tail's total opacity $\alpha_{tail}$ and color $\mathbf{c}_{tail}$ [S1].

**Parameters:**
*   $K$: Number of foremost contributions blended explicitly. Default/Optimal value is 16 [S1, S2].
*   $\tau_K$: Minimum alpha threshold for a fragment to be considered for the core. Default value is 0.05 [S1].

**Steps:**

1.  **Splat Staging and Bounding Box Computation:**
    Project 3D Gaussians to screen space. Use plane-fitting to compute exact bounding boxes of each 3D Gaussian in screen space [S2]. Create unordered per-tile fragment lists, omitting the global depth ordering step required by standard 3DGS or StopThePop [S2].

2.  **Per-Pixel Depth Evaluation ($x_{view}$):**
    For each splat contributing to a pixel, compute the pixel-specific depth value $x_{view}$, which is the z-value in view space at the point of maximum contribution along the pixel's viewing ray [S1]. This is computed efficiently using intermediate values from the splat evaluation (e.g., the point $\mathbf{x}$ on the ray where the Gaussian density is maximized) [S1].
    $$ x_{view} = \text{view\_space\_z}(\mathbf{x}_{max}) $$
    [S1]

3.  **Core Identification and Sorting:**
    Identify the initial $K$ splats contributing to each pixel color based on $x_{view}$. Sort these core fragments in correct depth order (front-to-back) [S1].
    *   *Pitfall:* Using only the view-space depth of the mean is insufficient and causes popping artifacts; exact per-pixel depth ordering is required [S1].
    *   *Optimization:* To mitigate divergence caused by insertion sort in per-pixel core tracking, reduce tile size to $8 \times 8$ [S1].

4.  **Core Blending:**
    Alpha-blend the first $K$ fragments (the core) in their correct depth order per pixel using standard $\alpha$-blending [S1].
    $$ \mathbf{C}_{core} = \sum_{i=1}^{K} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
    $$ \alpha_{core} = 1 - \prod_{i=1}^{K} (1 - \alpha_i) $$
    [S1]

5.  **Tail Accumulation:**
    Accumulate the contributions of all remaining fragments (the tail, $N-K$) using an order-independent residual. This involves summing their opacities and colors without sorting [S1].
    $$ \alpha_{tail} = \sum_{j=K+1}^{N} \alpha_j $$
    $$ \mathbf{C}_{tail} = \sum_{j=K+1}^{N} \mathbf{c}_j \alpha_j $$
    [S1]
    *Note:* The computation of $T_{tail}$ (transmittance of the tail) is more accurate than the average-based formulation of Maule et al. [MCTB13]. The partial derivative of the blending function is the same for all splats in the tail, allowing pre-computation of partial derivatives during the forward pass for efficient backward pass (gradient) computation [S1].

6.  **Final Composition:**
    Combine the core and tail results.
    $$ \mathbf{C}_{final} = \mathbf{C}_{core} + \mathbf{C}_{tail} (1 - \alpha_{core}) $$
    $$ \alpha_{final} = \alpha_{core} + \alpha_{tail} (1 - \alpha_{core}) $$
    [S1]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_transparency_render(gaussians, camera, K=16, tau_K=0.05):
    # Initialize per-pixel accumulators
    # core_buffer: list of up to K fragments, sorted by depth
    # tail_alpha: float, accumulated alpha of tail
    # tail_color: vec3, accumulated color of tail
    
    core_buffer = [] # Max size K
    tail_alpha = 0.0
    tail_color = vec3(0.0)
    
    # 1. Rasterize and gather splats for current pixel
    splats = gather_splats_for_pixel(gaussians, camera)
    
    # 2. Evaluate depth and filter
    valid_splats = []
    for splat in splats:
        # Compute point of max contribution along ray
        x_max = compute_max_contribution_point(splat, camera.ray)
        # Compute view-space depth at this point
        x_view = project_to_view_space(x_max).z
        
        # Filter by alpha threshold for core consideration
        if splat.opacity > tau_K:
            valid_splats.append({
                'x_view': x_view,
                'alpha': splat.opacity,
                'color': splat.color,
                'is_core_candidate': True
            })
        else:
            # Low alpha splats go directly to tail
            tail_alpha += splat.opacity
            tail_color += splat.color * splat.opacity
            
    # 3. Sort candidates by depth (front-to-back)
    valid_splats.sort(key=lambda s: s['x_view'])
    
    # 4. Split into Core and Tail
    core_candidates = valid_splats[:K]
    tail_candidates = valid_splats[K:]
    
    # 5. Blend Core
    c_core = vec3(0.0)
    alpha_core = 0.0
    transmittance = 1.0
    
    for splat in core_candidates:
        alpha = splat['alpha']
        color = splat['color']
        
        c_core += color * alpha * transmittance
        alpha_core += alpha * transmittance
        transmittance *= (1.0 - alpha)
        
    # 6. Accumulate Tail
    for splat in tail_candidates:
        tail_alpha += splat['alpha']
        tail_color += splat['color'] * splat['alpha']
        
    # 7. Composite
    # Tail is treated as a single opaque layer behind the core
    # Note: Standard HT assumes tail is unsorted, so we blend it 
    # as a residual against the core's transmittance.
    final_color = c_core + tail_color * (1.0 - alpha_core)
    final_alpha = alpha_core + tail_alpha * (1.0 - alpha_core)
    
    return final_color, final_alpha
```

## Subtopics

### Multi-layers Alpha Blending Approximation
A sorting strategy to approximate the $\tau_{max}$ order of hit particles along a ray by storing the $k$-farthest hit particles in a buffer and incrementally alpha-blending the closest hits until transmittance vanishes [S3]. It stores the $k$-farthest particles (typically $k=16$) and blends closest hits incrementally [S3]. This contrasts with Hybrid Transparency, which stores the $k$-closest particles and blends farthest hits incrementally [S3]. Hybrid Transparency recovers exact $k$-closest particles but requires processing all particles, which is slow without optimizations [S3].

## Operating characteristics
*   **Time Complexity:** Rendering time is reduced because it avoids global depth-sorting overhead for the tail [S1]. It is significantly faster than StopThePop [RSP*24] which uses hierarchical sorting for all splats [S1]. Compared to standard 3DGS, it achieves a training speedup of 2.1× and renders 1.6× faster on average [S1].
*   **Memory Complexity:** Uses a compact 64-bit data structure for core fragments to reduce register usage [S2].
*   **Performance:** On the Mip-NeRF360 dataset, Hybrid Transparency (K=16) achieves comparable image quality to 3DGS but with faster rendering (2.19ms vs 3.422ms on Bicycle scene, 1.228ms vs 1.644ms on Francis scene) [S1].
*   **Strengths:** Eliminates popping artifacts caused by approximate sorting in standard 3DGS [S1]. Provides temporally stable rendering suitable for VR/AR [S2]. Avoids the performance cost of hierarchical sorting or ray tracing [S2].
*   **Limitations:** Blending without any sorting (K=0) is invalid as it causes foreground transparency issues [S1]. Omitting tail computation during training causes catastrophic failure, though it causes only a small drop in image quality during inference [S1]. Sole use of alpha blending allows for early stopping based on transmittance threshold, which is not an option for hybrid transparency by default, potentially impacting performance in very deep scenes [S1]. Achieves slightly lower PSNR than 3DGS, possibly due to the absence of a screen-space aliasing filter [S1].
*   **When to use:** VR/AR applications, dynamic scenes, or any scenario requiring high temporal stability and view-consistency where popping artifacts are noticeable [S1, S2].
*   **When not to use:** Static scenes where standard 3DGS performance is sufficient and popping is not a concern, or when extreme PSNR is prioritized over temporal stability [S1].

## Background
Hybrid Transparency was originally proposed by Wymann et al. [Wym16] as a general rendering paradigm [S1]. It was extended by Maule et al. [MCTB13] for gradient-based optimization [S1]. In the context of 3D Gaussian Splatting, it was integrated by Hahlbohm et al. [HFW*25] to solve popping artifacts and inconsistent splat shapes across viewpoints in VR, avoiding the performance cost of hierarchical sorting [S2]. The method was further refined in "Efficient Perspective-Correct 3D Gaussian Splatting Using Hybrid Transparency" [S1] to improve differentiability and performance.

## Sources
[S1] Efficient Perspective‐Correct 3D Gaussian Splatting Using Hybrid Transparency, https://doi.org/10.1111/cgf.70014, fetched 2026-10-30
[S2] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
[S3] 3DGUT: Enabling Distorted Cameras and Secondary Rays in Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.02425, fetched 2026-10-26

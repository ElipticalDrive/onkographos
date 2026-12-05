# Hybrid Transparency

Also called: Core-Tail Blending, Hybrid Transparency Blending, Hybrid Transparency-based blending, Hybrid transparency for 3DGS, Partial depth-ordering blending

## Overview
Hybrid Transparency is a rendering technique for 3D Gaussian Splatting that mitigates "popping" artifacts caused by incorrect depth ordering in standard alpha blending, while maintaining real-time performance by avoiding global sorting [S1, S2]. It solves the problem of temporal instability in motion by combining depth-ordered alpha blending for the foremost $K$ fragments (the 'core') with order-independent accumulation for the remaining fragments (the 'tail') [S1]. Unlike [Analytic Transmittance 3DGS](4440-analytic-transmittance-3dgs.md) which approximates transmittance analytically, or [SparseOIT Rasterizer](7562-sparseoit-rasterizer.md) which uses hierarchical sorting, Hybrid Transparency guarantees correct depth ordering only for the initial $K$ contributions per pixel and blends the rest without sorting [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D Gaussians defined by mean $\boldsymbol{\mu}$, covariance $\boldsymbol{\Sigma}$ (or scale/orientation), opacity $o$, and color $\mathbf{c}$ [G]. Camera parameters (view/projection matrices) [G].
*   **Output:** Final pixel color $\mathbf{C}_{final}$ and alpha $\alpha_{final}$ [S1].

**Data Structures:**
*   **Core Buffer:** Per-pixel storage for the top $K$ fragments [G]. In optimized implementations (e.g., VR editors), each thread uses a compact 64-bit data structure to store core fragments, reducing register usage and swaps during insertion sort [S2].
*   **Tail Accumulators:** Per-pixel accumulators for RGB color and alpha for the tail contributions [S1].

**Parameters:**
*   $K$: Number of foremost contributions blended explicitly in the core. Typical value: 16 [S1, S2].
*   $\tau_K$: Minimum alpha threshold for a fragment to be considered for the core. Default: 0.05 [S1].

**Steps:**

1.  **Projection and Rasterization:**
    Project 3D Gaussians to screen space. Compute the 2D covariance $\boldsymbol{\Sigma}_{2D}$ using the Jacobian of the projection transformation [G]. Rasterize each Gaussian as an elliptical splat [G]. Compute the alpha value $\alpha(x,y)$ at pixel $(x,y)$:
    $$
    \alpha(x,y) = o \cdot \exp\left(-\frac{1}{2} \mathbf{d}^T \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{d}\right)
    $$
    where $\mathbf{d} = [x - \mu_x, y - \mu_y]^T$ [G].
    *Note:* In some implementations (e.g., Splatshop), plane-fitting is used during splat staging to compute exact bounding boxes, and exact ray casting is used to evaluate the Gaussian at the point of maximum contribution along the pixel ray [S2].

2.  **Depth Evaluation ($x_{view}$):**
    For each splat covering a pixel, compute the pixel-specific depth value $x_{view}$ (the z-value in view space) corresponding to the point of maximum contribution along the pixel ray [S1]. This is computed efficiently using intermediate values from the splat evaluation [S1].
    *Pitfall:* Using only the view-space depth of the mean is insufficient and causes popping artifacts; correct per-pixel depth ordering is required for the core [S1].

3.  **Core Identification and Sorting:**
    Identify the splats contributing to each pixel [S1]. Sort these splats by $x_{view}$ to determine the order [S1]. Select the first $K$ splats (or those with $\alpha > \tau_K$) to form the **Core** [S1].
    *Implementation Detail:* To mitigate thread divergence caused by insertion sort, tile sizes are often reduced (e.g., to $8 \times 8$) [S1].

4.  **Core Blending:**
    Alpha-blend the $K$ core fragments in their correct depth order (back-to-front) using standard alpha blending:
    $$
    \mathbf{C}_{core} = \sum_{i=1}^{K} \mathbf{c}_i \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j)
    $$
    $$
    \alpha_{core} = 1 - \prod_{i=1}^{K} (1 - \alpha_i)
    $$
    where $\mathbf{c}_i$ and $\alpha_i$ are the color and alpha of the $i$-th fragment in the sorted core list [S1].

5.  **Tail Accumulation:**
    Accumulate the contributions of all remaining $N-K$ fragments (the **Tail**) without sorting [S1]. This is done using an order-independent residual accumulation [S1].
    $$
    \mathbf{C}_{tail} = \left(\prod_{i=1}^{K} (1 - \alpha_i)\right) \sum_{j=K+1}^{N} \mathbf{c}_j \alpha_j
    $$
    $$
    \alpha_{tail} = \left(\prod_{i=1}^{K} (1 - \alpha_i)\right) \sum_{j=K+1}^{N} \alpha_j
    $$
    *Note:* The transmittance from the core $T_{core} = \prod_{i=1}^{K} (1 - \alpha_i)$ is applied to all tail terms [S1]. The computation of $T_{tail}$ is more accurate than average-based formulations [S1].

6.  **Final Composition:**
    Combine the core and tail results:
    $$
    \mathbf{C}_{final} = \mathbf{C}_{core} + \mathbf{C}_{tail}
    $$
    $$
    \alpha_{final} = \alpha_{core} + \alpha_{tail}
    $$
    (Clamp $\alpha_{final}$ to 1.0) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_transparency_render(gaussians, K=16, tau_K=0.05, width=1920, height=1080):
    # Initialize per-pixel accumulators
    # core_buffer: list of lists, each inner list holds up to K tuples (x_view, color, alpha)
    core_buffer = [[] for _ in range(width * height)]
    tail_color = [vec3(0.0) for _ in range(width * height)]
    tail_alpha = [0.0 for _ in range(width * height)]

    for g in gaussians:
        # 1. Project and Rasterize
        # Compute alpha and depth at point of max contribution for covered pixels
        alpha_map = g.compute_alpha_map() 
        x_view_map = g.compute_max_contribution_depth() 
        color = g.color

        for p_idx in alpha_map:
            alpha = alpha_map[p_idx]
            x_view = x_view_map[p_idx]

            # 2. Update Core and Tail
            if alpha > tau_K:
                # Insert into core buffer maintaining sorted order (back-to-front)
                core_buffer[p_idx].append((x_view, color, alpha))
                core_buffer[p_idx].sort(key=lambda f: f[0], reverse=True)
                if len(core_buffer[p_idx]) > K:
                    core_buffer[p_idx].pop() # Remove deepest (last element)
            else:
                # Add to tail accumulation
                tail_color[p_idx] += color * alpha
                tail_alpha[p_idx] += alpha

    # 3. Final Composition
    final_colors = []
    final_alphas = []
    for p_idx in range(width * height):
        core_color = vec3(0.0)
        core_alpha = 0.0
        T_core = 1.0

        # Blend core fragments back-to-front
        for i in range(len(core_buffer[p_idx]) - 1, -1, -1):
            x_v, c, a = core_buffer[p_idx][i]
            core_color += c * a * T_core
            T_core *= (1.0 - a)
            core_alpha += a * T_core

        # Apply core transmittance to tail
        final_colors.append(core_color + tail_color[p_idx] * T_core)
        final_alphas.append(min(1.0, core_alpha + tail_alpha[p_idx] * T_core))

    return final_colors, final_alphas
```

## Subtopics

### Multi-layers Alpha Blending Approximation
A sorting strategy that approximates the $\tau_{max}$ order of hit particles along a ray by storing the $k$-farthest hit particles in a buffer and incrementally alpha-blending the closest hits until transmittance vanishes [S3]. It uses $k=16$ farthest particles [S3]. Unlike Hybrid Transparency, which stores the $k$-closest particles and blends farthest hits incrementally, MLAB stores farthest and blends closest [S3]. Hybrid Transparency recovers exact $k$-closest particles but requires processing all particles, which is slower without optimizations [S3].

## Operating characteristics
*   **Time Complexity:** Rendering time is reduced because it avoids global depth-sorting overhead for the tail [S1]. It is significantly faster than hierarchical sorting methods like StopThePop [S1].
*   **Memory Complexity:** Requires storage for core fragments per pixel [G]. Optimized implementations use compact 64-bit structures to reduce register pressure [S2].
*   **Performance:** On Mip-NeRF360 datasets, Hybrid Transparency achieves a training speedup of $2.1\times$ and rendering speedup of $1.6\times$ compared to standard 3DGS [S1].
*   **Strengths:** Eliminates popping artifacts during camera motion; maintains real-time performance; differentiable for gradient-based optimization [S1].
*   **Limitations:** Cannot use early stopping based on transmittance threshold by default, which can be problematic for large scenes with high depth complexity [S1]. The method achieves slightly lower PSNR than standard 3DGS, which is attributed to the absence of a screen-space aliasing filter [S1].
*   **Edge Cases:** $K=0$ (blending without any sorting) is invalid and causes foreground transparency issues [S1]. Omitting tail computation during training causes catastrophic failure, though it causes only a small drop in image quality during inference [S1]. Insertion sort for per-pixel core causes significant thread divergence; mitigated by reducing tile size to $8 \times 8$ [S1].

## Background
Hybrid Transparency was originally proposed by Wymann et al. [Wym16] (cited as [MCTB13] in the context of Maule et al.'s formulation) as a method to combine depth-ordered blending for the core with order-independent blending for the tail [S1]. It was integrated into the 3D Gaussian Splatting framework by Hahlbohm et al. [HFW*25] to solve popping artifacts and inconsistent splat shapes in VR applications [S2]. The method extends the formulation by Maule et al. to improve behavior within gradient descent-based optimization schemes [S1].

## Sources
[S1] Efficient Perspective‐Correct 3D Gaussian Splatting Using Hybrid Transparency, https://doi.org/10.1111/cgf.70014, fetched 2026-10-30
[S2] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
[S3] 3DGUT: Enabling Distorted Cameras and Secondary Rays in Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.02425, fetched 2026-10-26

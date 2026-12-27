# VoGE Ray Tracing (Fine Stage)

## Overview
The VoGE Ray Tracing (Fine Stage) is the second phase of the VoGE rendering pipeline, performing exact ray-ellipsoid intersection tests and density accumulation for candidates identified by a preceding coarse rasterization stage [S1, unofficial]. It distinguishes itself from standard rasterization-based Gaussian splatting by computing true volume densities and alpha blending through ray marching, enabling differentiable analysis-by-synthesis [S1, unofficial].

## How it works
**Inputs:**
*   `mus`: Tensor of shape $(P, 3)$ containing the mean positions of $P$ Gaussian ellipsoids [S1, unofficial].
*   `isigmas`: Tensor of shape $(P, 3, 3)$ containing the inverse covariance matrices for the $P$ ellipsoids [S1, unofficial].
*   `rays`: Tensor of shape $(B, H, W, 3)$ containing ray origins and directions for a batch of $B$ images of size $H \times W$ [S1, unofficial].
*   `bin_points`: Tensor of shape $(B, BH, BW, M)$ containing indices of candidate Gaussian points identified by the coarse rasterization stage, where $BH, BW$ are the bin grid dimensions and $M$ is the maximum number of candidates per bin [S1, unofficial].
*   `thr`: Scalar threshold for density activation [S1, unofficial].
*   `bin_size`: Integer size of the coarse rasterization bins [S1, unofficial].
*   `n_assign`: Integer maximum number of Gaussian ellipsoids to consider per ray for the fine tracing stage [S1, unofficial].

**Outputs:**
*   `sel_idx`: Selected indices of Gaussians for each ray [S1, unofficial].
*   `sel_len`: Length of the selection for each ray [S1, unofficial].
*   `sel_act`: Activated density values [S1, unofficial].
*   `sel_dsd`: Distance samples or derivatives (implementation-specific detail from source) [S1, unofficial].

**Data Structures:**
The method operates on dense tensors. The `bin_points` structure maps spatial bins to candidate Gaussian indices, reducing the search space from all $P$ points to $M$ candidates per pixel bin [S1, unofficial].

**Parameters:**
*   `n_assign`: Maximum number of Gaussians to trace per ray. Limits computational cost [S1, unofficial].
*   `bin_size`: Size of the coarse bins. If not provided, it is calculated as `max(int(2 ** np.ceil(np.log2(max_image_size) - 5)), 10)` where `max_image_size` is the maximum dimension of the image [S1, unofficial].

**Algorithm:**
1.  **Threshold Calculation:** Compute the activation threshold `thr_act` from the input `thr` using the formula $\text{thr\_act} = -\log(\text{thr} + 1/\infty)$ [S1, unofficial].
2.  **Candidate Retrieval:** For each pixel in the batch, retrieve the candidate Gaussian indices from `bin_points` based on the pixel's bin coordinates $(h // \text{bin\_size}, w // \text{bin\_size})$ [S1, unofficial].
3.  **Ray Tracing:** For each ray, iterate through the retrieved candidates, limiting the count to `n_assign` [S1, unofficial].
4.  **Intersection & Selection:** Perform ray-ellipsoid intersection tests using the ray origin/direction, the Gaussian mean `mu`, and the inverse covariance `isigma` [G]. Select Gaussians that intersect the ray and have a density contribution exceeding `thr_act` [S1, unofficial].
5.  **Accumulation:** Compute the density and color contributions for the selected Gaussians [S1, unofficial].
6.  **Output:** Return the selected indices, lengths, activations, and distance samples `sel_idx`, `sel_len`, `sel_act`, `sel_dsd` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_trace_voge_fine(mus, isigmas, rays, bin_points, thr, bin_size, n_assign):
    """
    Performs fine-stage ray tracing for VoGE.
    
    Args:
        mus: (P, 3) Gaussian means
        isigmas: (P, 3, 3) Inverse covariances
        rays: (B, H, W, 3) Ray origins and directions
        bin_points: (B, BH, BW, M) Candidate indices per bin
        thr: Density threshold
        bin_size: Size of coarse bins
        n_assign: Max Gaussians per ray
        
    Returns:
        sel_idx, sel_len, sel_act, sel_dsd
    """
    B, H, W, _ = rays.shape
    sel_idx = []
    sel_len = []
    sel_act = []
    sel_dsd = []
    
    # Calculate activation threshold: thr_act = -log(thr + 1/inf) [S1, unofficial]
    thr_act = -math.log(thr + 1.0 / float('inf'))
    
    # Camera center assumed as origin [G]
    ray_origin = (0.0, 0.0, 0.0)
    
    for b in range(B):
        for h in range(H):
            for w in range(W):
                # Map pixel to bin coordinates
                bh = h // bin_size
                bw = w // bin_size
                
                # Retrieve candidates and filter invalid indices
                candidates = bin_points[b, bh, bw, :]
                valid_candidates = [c for c in candidates if c >= 0]
                valid_candidates = valid_candidates[:n_assign]
                
                ray_dir = rays[b, h, w]
                
                selected_indices = []
                selected_acts = []
                selected_dsd = []
                
                for idx in valid_candidates:
                    mu = mus[idx]
                    isigma = isigmas[idx]
                    
                    # Ray-ellipsoid intersection: (O + tD - mu)^T * isigma * (O + tD - mu) = 1
                    # Quadratic: a*t^2 + b*t + c = 0
                    # a = D^T * isigma * D
                    a = sum(ray_dir[i] * sum(isigma[i][j] * ray_dir[j] for j in range(3)) for i in range(3))
                    # b = 2 * (O - mu)^T * isigma * D
                    b_val = 2.0 * sum((ray_origin[i] - mu[i]) * sum(isigma[i][j] * ray_dir[j] for j in range(3)) for i in range(3))
                    # c = (O - mu)^T * isigma * (O - mu) - 1
                    c = sum((ray_origin[i] - mu[i]) * sum(isigma[i][j] * (ray_origin[j] - mu[j]) for j in range(3)) for i in range(3)) - 1.0
                    
                    disc = b_val**2 - 4.0 * a * c
                    t = float('inf')
                    if disc >= 0:
                        sqrt_disc = math.sqrt(disc)
                        t1 = (-b_val - sqrt_disc) / (2.0 * a)
                        t2 = (-b_val + sqrt_disc) / (2.0 * a)
                        if t1 > 1e-6: t = t1
                        elif t2 > 1e-6: t = t2
                    
                    if t < float('inf'):
                        # Compute density at intersection point
                        hit = [ray_origin[i] + t * ray_dir[i] - mu[i] for i in range(3)]
                        density_sq = sum(hit[i] * sum(isigma[i][j] * hit[j] for j in range(3)) for i in range(3))
                        act = math.exp(-0.5 * density_sq)
                        
                        if act > thr_act:
                            selected_indices.append(idx)
                            selected_acts.append(act)
                            # sel_dsd computation not provided in sources [G]
                            selected_dsd.append(0.0)
                
                sel_idx.append(selected_indices)
                sel_len.append(len(selected_indices))
                sel_act.append(selected_acts)
                sel_dsd.append(selected_dsd)
                
    return sel_idx, sel_len, sel_act, sel_dsd
```

**Edge Cases and Pitfalls:**
*   **Precision:** Ray-ellipsoid intersection involves solving quadratic equations; numerical stability is crucial, especially for grazing rays or very small/large Gaussians [G].
*   **Boundaries:** The `bin_size` calculation assumes a specific image size. If the image size changes, `bin_size` must be recalculated [S1, unofficial].
*   **Degenerate Input:** If `thr` is zero, `thr_act` becomes infinity, potentially selecting no Gaussians [S1, unofficial]. If `isigmas` is singular, the inverse covariance is undefined [G].

## Operating characteristics
*   **Time Complexity:** Depends on the number of candidate points $M$ per pixel bin and `n_assign` [S1, unofficial]. The coarse stage reduces the search space from all $P$ points to $M$ candidates per pixel, and the fine stage then processes up to `n_assign` candidates per ray [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of Gaussians $P$ and the image size $H \times W$ [G]. The `bin_points` tensor requires $O(B \cdot BH \cdot BW \cdot M)$ memory [G].
*   **Strengths:** Physically accurate volumetric integration; differentiable; handles transparency and opacity correctly [G].
*   **Limitations:** Computationally expensive compared to rasterization; requires careful tuning of `n_assign` and `thr` [G].
*   **When to use:** When physical accuracy is required, and differentiability is needed for optimization (e.g., shape fitting, texture extraction) [S1, unofficial].
*   **When not to use:** For real-time rendering where speed is critical and approximate rasterization is sufficient [G].

## Background
VoGE (Volume Gaussian Ellipsoids) is a differentiable volume rendering method introduced by Angtian et al. in 2023 [S1, unofficial]. It uses neural Gaussian ellipsoids for analysis-by-synthesis [S1, unofficial]. The method is implemented as a PyTorch library with CUDA extensions for performance [S1, unofficial]. It builds on the concept of ray tracing volume densities, providing a more physically accurate alternative to standard Gaussian splatting rasterization [S1, unofficial]. The library is designed to be integrated with PyTorch3D for camera handling and other utilities [S1, unofficial].

## Sources
[S1] Angtian/VoGE, https://github.com/Angtian/VoGE, fetched 2026-11-03 (unofficial)

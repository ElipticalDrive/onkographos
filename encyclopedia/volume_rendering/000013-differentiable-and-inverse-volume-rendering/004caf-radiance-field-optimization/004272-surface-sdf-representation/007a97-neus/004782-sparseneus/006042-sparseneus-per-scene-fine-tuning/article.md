# SparseNeuS Per-Scene Fine-Tuning

Also called: Fine-Tuning Networks, Neural Implicit Surface, Per-Scene Optimization, SparseNeuS Network Architecture and Sampling

## Overview
SparseNeuS Per-Scene Fine-Tuning refines a neural surface reconstruction from sparse input views by directly optimizing the geometry encoding volume and SDF network for a specific scene [S1]. It differs from the generic SparseNeuS inference by discarding the 2D feature extraction and 3D sparse CNN networks, replacing the CNN-based blending network with a lightweight MLP, and employing a consistency-aware color loss to handle occlusions and noise [S1]. This approach leverages the initialization from the generic network inference to fast converge to a high-quality surface [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ input images, camera poses, and the pre-trained generic SparseNeuS model parameters (specifically the fine-level geometry encoding volume and the SDF network $f_\theta$) [S1].
*   **Outputs:** Optimized fine-level geometry encoding volume, optimized SDF network $f_\theta$, and the reconstructed 3D surface [S1].

**Data Structures:**
*   **Geometry Encoding Volume:** A 3D grid storing latent features for spatial locations [S1].
*   **SDF Network ($f_\theta$):** An MLP with 4 hidden layers and hidden size 256 [S1].
*   **Blending Network ($f_c'$):** A tiny MLP with 3 hidden layers and hidden size 256 [S1].
*   **Positional Encoding:** Applied to 3D locations (6 frequencies) and view directions (4 frequencies) [S1].

**Numbered Steps:**
1.  **Initialization:** Load the pre-trained generic SparseNeuS model and discard the 2D feature extraction network and the 3D sparse CNN networks [S1]. Keep the fine-level geometry encoding volume and the SDF network $f_\theta$ [S1].
2.  **Network Replacement:** Replace the CNN-based blending network used in the generic setting with the tiny MLP network $f_c'$ [S1]. This MLP outputs blending weights for a query 3D position $q$ [S1].
3.  **Sampling:** Adopt a hierarchical sampling strategy similar to NeuS [S1]. Sample 64 coarse points and 64 fine points along each query ray [S1].
4.  **Blending Weight Calculation:** For each query 3D position $q$, compute the blending weights $\{w_i^q\}_{i=0}^{N-1}$ using the tiny MLP $f_c'$ [S1]. The inputs to $f_c'$ are $PE(q)$ (positional encoding of $q$), $PE(d)$ (positional encoding of ray direction $d$), $n_q$ (surface normal), $s(q)$ (predicted SDF), and $M(q)$ (interpolated geometry encoding feature) [S1]. The formula is:
    $$ \{w_i^q\}_{i=0}^{N-1} = f_c'(PE(q), PE(d), n_q, s(q), M(q)) $$
    where $N$ is the number of input images [S1].
5.  **Alpha Computation:** Compute volume rendering alpha from the SDF using a learned inverse temperature parameter `inv_s` [S2, unofficial]. Adjust the sampling interval using the ray-normal angle via `iter_cos = -(relu(-true_cos * 0.5 + 0.5) * (1.0 - cos_anneal_ratio) + relu(-true_cos) * cos_anneal_ratio)` where `true_cos = dot(dirs, normal)` [S2, unofficial]. Estimate adjacent SDF values: `estimated_next_sdf = sdf + iter_cos * dists * 0.5` and `estimated_prev_sdf = sdf - iter_cos * dists * 0.5` [S2, unofficial]. Compute alpha as $\alpha = (\text{sigmoid}(\text{prev} \cdot \text{inv\_s}) - \text{sigmoid}(\text{next} \cdot \text{inv\_s})) / \text{sigmoid}(\text{prev} \cdot \text{inv\_s})$ with a $10^{-5}$ guard [S2, unofficial].
6.  **Loss Computation:** Compute the consistency-aware color loss to automatically detect and exclude regions with inconsistent projections across views due to occlusion or noise [S1]. Use default parameters $\lambda_0 = 0.01$ and $\lambda_1 = 0.015$ [S1]. Compute the sparseness loss with scaling parameter $\tau$ [S1].
7.  **Optimization:** Directly optimize the fine-level geometry encoding volume and the SDF network $f_\theta$ using the computed losses [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def relu(x):
    return max(0.0, x)

def dot(a, b):
    return sum(ai * bi for ai, bi in zip(a, b))

def compute_alpha(dirs, normal, dists, sdf, inv_s, cos_anneal_ratio):
    if len(dirs) == 0:
        return [], [], [], [], [], [], []

    inv_s = max(1e-6, min(1e6, inv_s))

    true_cos = dot(dirs, normal)
    iter_cos = -(relu(-true_cos * 0.5 + 0.5) * (1.0 - cos_anneal_ratio) + relu(-true_cos) * cos_anneal_ratio)

    estimated_next_sdf = [s + iter_cos * d * 0.5 for s, d in zip(sdf, dists)]
    estimated_prev_sdf = [s - iter_cos * d * 0.5 for s, d in zip(sdf, dists)]

    prev_sig = [sigmoid(p * inv_s) for p in estimated_prev_sdf]
    next_sig = [sigmoid(n * inv_s) for n in estimated_next_sdf]

    alpha = [(p - n + 1e-5) / (p + 1e-5) for p, n in zip(prev_sig, next_sig)]

    return alpha, dists, estimated_next_sdf, estimated_prev_sdf, sdf, [0.0] * len(sdf), dists

def compute_occ_eval_alpha(sdf, inv_s, render_step_size):
    estimated_next_sdf = [s - render_step_size * 0.5 for s in sdf]
    estimated_prev_sdf = [s + render_step_size * 0.5 for s in sdf]
    p = [sigmoid(p * inv_s) - sigmoid(n * inv_s) for p, n in zip(estimated_prev_sdf, estimated_next_sdf)]
    c = [sigmoid(p * inv_s) for p in estimated_prev_sdf]
    alpha = [(pi + 1e-5) / (ci + 1e-5) for pi, ci in zip(p, c)]
    return alpha

def update_step(grid, grid_prune_occ_thre, n_steps, current_step, inv_s, render_step_size):
    if grid_prune_occ_thre is not None and current_step % n_steps == 0:
        grid = compute_occ_eval_alpha(grid, inv_s, render_step_size)
    return grid
```

**Parameters:**
*   **SDF Network:** 4 hidden layers, hidden size 256 [S1].
*   **Blending Network ($f_c'$):** 3 hidden layers, hidden size 256 [S1].
*   **Positional Encoding:** 6 frequencies for 3D locations, 4 frequencies for view directions [S1].
*   **Sampling:** 64 coarse samples, 64 fine samples [S1].
*   **Loss Weights:** $\alpha = 0.1$, $\beta = 0.02$ for total loss [S1].
*   **SDF Scaling ($\tau$):** 100 for sparseness loss [S1].
*   **Consistency-Aware Color Loss:** $\lambda_0 = 0.01$, $\lambda_1 = 0.015$ by default [S1].
*   **Data Preparation:** Threshold $\tau = 10$ for detecting invalid black regions in images, followed by dilation and erosion [S1].
*   **Variance Modulation:** `init_val` initializes the variance parameter; `modulate` enables modulation of `inv_s`, starting at `mod_start_steps` and reaching `max_inv_s` at `reach_max_steps` [S2, unofficial].
*   **Shading Annealing:** Cosine annealing for the shading term ends at `cos_anneal_end` (0 disables it) [S2, unofficial].
*   **Grid Pruning:** `grid_prune_occ_thre` (default 0.01) and `grid_prune_occ_thre_bg` (default 0.01) control occupancy grid updates [S2, unofficial].
*   **Scene Bounds & Step Size:** `radius` defines the AABB half-width; `num_samples_per_ray` sets samples per ray; `render_step_size = 1.732 * 2 * radius / num_samples_per_ray` [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Ratio Tuning:** The ratio $\lambda_0 / \lambda_1$ in the consistency-aware color loss affects surface completeness vs. cleanliness; decreasing the ratio keeps more regions, while increasing it excludes more regions for cleaner surfaces [S1].
*   **Inconsistent Projections:** Regions with inconsistent projections across views (due to occlusion or image noise) can lead to inaccurate and distorted surfaces if not handled by the consistency-aware loss [S1].
*   **Background Noise:** Images may contain large black backgrounds and considerable noise, requiring threshold-based denoising and mask processing [S1].
*   **Empty Rays:** If no samples are generated along a ray, the method returns empty tensors for alpha, midpoints, rgb, normal, sdf, sdf_grad, and dists [S2, unofficial].

## Subtopics

### [Logistic Density Mapping](18708-logistic-density-mapping.md)
Logistic Density Mapping converts TSDF or SDF voxel values into volumetric opacity, creating a thin "opacity shell" concentrated near the surface ($F=0$). It solves the problem of defining surface thickness in differentiable volume rendering by providing a bell-shaped opacity function that is more tightly concentrated around the surface than sigmoid-based mappings. This results in fewer above-threshold voxels and a sparser octree structure at the same pruning threshold.

### [NeuS with Depth-Guided Hierarchical Sampling and Modulated Variance](20011-neus-with-depth-guided-hierarchical-sampling-and-modulated-v.md)
This method is a neural rendering technique that renders volumetric alpha from a signed distance field (SDF) using a learnable inverse temperature (variance) parameter, with hierarchical ray sampling guided by predicted depth from a 3D Gaussian Splatting (3DGS) branch. It differs from standard NeuS by replacing fixed uniform sampling with depth-guided hierarchical sampling, using GS-predicted depth to define adaptive sampling intervals proportional to local SDF magnitude, thereby concentrating samples near surfaces and reducing empty-space queries.

### Zero-Shot Transfer
A variant that deploys the room checkpoint on every scene with no per-scene denoiser training [S3, unofficial]. It neutralizes the scene-specific neural-view payload by setting the trust feature $V_2$ fed to the trust estimator to zero, and makes the spatial filter fall back to a fixed isotropic kernel with parameters $a_x = 2$, $a_y = 2$, $\rho = 0$ [S3, unofficial].

### CasMVSNet Configuration for Sparse Views
Uses depth hypotheses of 192 (coarse), 32 (medium), and 8 (fine) with intervals of 1, 0.5, and 0.5 respectively [S4]. Employs a batch size of 512 rays, optimizes each scene for 100K steps, and processes images at $768 \times 576$ resolution [S4].

## Operating characteristics
*   **Time Complexity:** Faster than generic SparseNeuS inference due to replacing the CNN-based blending network with a smaller MLP [S1].
*   **Memory Complexity:** Reduced memory footprint compared to generic SparseNeuS as the 2D feature extraction and 3D sparse CNN networks are discarded during fine-tuning [S1].
*   **Performance:** Fast convergence to high-quality surfaces due to initialization from the generic network inference [S1].
*   **Strengths:** Handles sparse views effectively; consistency-aware loss improves robustness to noise and occlusion; lightweight blending network speeds up optimization [S1].
*   **Limitations:** Requires per-scene optimization, which is slower than single-shot inference; performance depends on the quality of the generic initialization [S1].
*   **When to Use:** When high-quality surface reconstruction is needed from sparse views and per-scene optimization is feasible [S1].

## Background
The per-scene fine-tuning method discards the 2D feature extraction and 3D sparse CNN networks of the generic framework, directly optimizing the fine-level geometry encoding volume and SDF network [S1]. It is used for high-fidelity 3D reconstruction from limited views, such as on the DTU dataset [S1].

## Sources
[S1] SparseNeuS: Fast Generalizable Neural Surface Reconstruction from Sparse Views, https://doi.org/10.1007/978-3-031-19824-3_13, fetched 2026-10-26
[S2] dehezhang2/RISE-SDF, https://github.com/dehezhang2/RISE-SDF, fetched 2026-10-27 (unofficial)
[S3] Ultra-fast Neural Inference for Stochastic Gaussian Splatting Denoising, https://arxiv.org/abs/2609.25604, fetched 2026-10-29 (unofficial)
[S4] S-VolSDF: Sparse Multi-View Stereo Regularization of Neural Implicit Surfaces, https://doi.org/10.1109/iccv51070.2023.00329, fetched 2026-10-26

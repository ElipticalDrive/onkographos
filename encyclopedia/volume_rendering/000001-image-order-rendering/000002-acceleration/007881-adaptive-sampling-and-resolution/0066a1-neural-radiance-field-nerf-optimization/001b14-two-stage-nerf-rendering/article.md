# Two-stage NeRF Rendering

Also called: Coarse and Fine Sampling, Proposal Network Sampler, Rendering Sampling Strategy

## Overview
Two-stage NeRF Rendering is an acceleration and quality-enhancement technique for Neural Radiance Field (NeRF) volume rendering that splits the sampling process into a coarse pass and a fine pass [S1, S4][S5, unofficial]. It solves the problem of uniformly distributed samples missing thin structures or high-frequency details by first estimating a density distribution with a coarse network, then concentrating additional samples in high-density regions during a fine network pass [S1][S5, unofficial]. It differs from [One-Step NeRF Rendering](17160-one-step-nerf-rendering.md) which uses a single fixed set of samples, and from [Multi-stage Proposal Sampling](18463-multi-stage-proposal-sampling.md) which uses learned proposal networks, by relying on importance sampling derived directly from the coarse pass weights to refine the fine samples [S2, unofficial][S4][S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray bundle (origin and direction for each pixel), coarse network density function $\sigma_c(\mathbf{x})$, fine network density function $\sigma_f(\mathbf{x})$, and optionally a proposal network density function $\sigma_p(\mathbf{x})$ [S1][S3, unofficial][S4].
*   **Outputs:** Rendered RGB color, depth, and optionally opacity/transmittance for each ray [S1][S8, unofficial].

**Data Structures:**
*   **Ray Samples:** A list of 3D points $\mathbf{x}_i$ along the ray, sorted by distance from the camera origin [G].
*   **Weights:** A list of scalar weights $w_i$ representing the contribution of each sample to the final color, derived from the volume rendering integral [G].
*   **Networks:**
    *   Coarse Network: A small MLP or hash-grid based network predicting density $\sigma$ and optionally color [S1, S4].
    *   Fine Network: A larger MLP or hash-grid based network predicting density $\sigma$ and color $\mathbf{c}$ [S1, S4].
    *   Proposal Networks (Optional): Intermediate networks used to generate initial samples for importance sampling [S3, unofficial][S4].

**Numbered Steps:**

1.  **Coarse Sampling:**
    *   Generate $N_c$ samples per ray. In the original NeRF implementation, $N_c = 64$ [S1].
    *   Samples are typically stratified or uniformly distributed between the near and far clipping planes [S1][S8, unofficial].
    *   Query the coarse network (or proposal network) at these points to obtain densities $\sigma_c(\mathbf{x}_i)$ [S1][S3, unofficial].
    *   Compute transmittance and weights using standard volume rendering equations [G]. Use log-space computations or careful clamping to prevent underflow [G].
    *   *Note:* If using proposal networks, this step may involve multiple iterations where the PDF of the next proposal is weighted by the previous stage's density estimates [G].

2.  **Fine Sampling (Importance Sampling):**
    *   Generate $N_f$ additional samples per ray [S1]. In the original NeRF implementation, the fine network samples 192 points per ray (64 initial + 128 additional) [S1].
    *   Samples are drawn using probability density sampling based on the coarse weights [S4].
    *   Query the fine network at these new points to obtain densities $\sigma_f(\mathbf{x}_k)$ and colors $\mathbf{c}_f(\mathbf{x}_k)$ [S1, S4].

3.  **Volume Rendering:**
    *   Combine the coarse and fine samples. The coarse samples are often discarded or used only for the initial density estimation, while the fine samples are used for the final color computation [S1][S8, unofficial].
    *   Compute the final color $\mathbf{C}(\mathbf{r})$ for a ray $\mathbf{r}$ using the fine samples:
        $$ \mathbf{C}(\mathbf{r}) = \sum_{k=1}^{N_f} T_k (1 - \exp(-\sigma_f(\mathbf{x}_k) \Delta_k)) \mathbf{c}_f(\mathbf{x}_k) $$
        where $T_k = \exp(-\sum_{j < k} \sigma_f(\mathbf{x}_j) \Delta_j)$ [G].
    *   *Note:* Some variants (e.g., NeRSTF) include coarse results in the output dictionary if `separate_shared_samples` is true [S8, unofficial].

**Parameters with Typical Values:**
*   $N_c$ (Coarse samples per ray): 64 [S1].
*   $N_f$ (Fine samples per ray): 192 total (64 initial + 128 additional) [S1].
*   Total samples per ray: 256 (64 coarse + 192 fine) in the original NeRF [S1].
*   Proposal 1 samples: 128 linearly spaced [S4].
*   Proposal 2 samples: 96 samples using probability density sampling [S4].
*   Final NeRF samples: 48 using probability density sampling during training, increased to 192 at test time for higher quality [S4].
*   `single_jitter`: Boolean flag for stratified sampling jittering [S3, unofficial].
*   `update_sched`: Function determining how often proposal networks are updated [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The exponential decay in transmittance can lead to underflow if densities are high or intervals are large. Use log-space computations or careful clamping [G].
*   **Boundaries:** The near and far clipping planes must be set correctly to avoid sampling empty space or missing geometry. Adaptive near/far planes based on depth estimates can mitigate this [G].
*   **Degenerate Input:** If the coarse network predicts zero density everywhere, importance sampling fails. A fallback to uniform sampling or a small epsilon density is required [G].
*   **Quality Trade-off:** Removing hierarchical volume sampling (as in HeadNeRF) speeds up inference but may reduce quality [S6].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def two_stage_nerf_rendering(rays, coarse_net, fine_net, n_coarse=64, n_fine=128):
    """
    Render a batch of rays using two-stage NeRF sampling.
    
    Args:
        rays: Tuple of (origins, directions) arrays of shape (N, 3).
        coarse_net: Function returning (sigma, color) for coarse samples.
        fine_net: Function returning (sigma, color) for fine samples.
        n_coarse: Number of coarse samples per ray.
        n_fine: Number of additional fine samples per ray.
        
    Returns:
        rgb: Rendered RGB images of shape (N, 3).
        depth: Rendered depth images of shape (N, 1).
    """
    origins, directions = rays
    # 1. Coarse Sampling
    t_coarse = stratified_sampling(n_coarse)
    x_coarse = origins[:, None, :] + t_coarse[None, :, None] * directions[:, None, :]
    
    # Query coarse network
    sigma_coarse, _ = coarse_net(x_coarse) # Shape: (N, n_coarse)
    
    # Compute coarse weights for importance sampling
    deltas = np.diff(t_coarse, axis=0)
    deltas = np.append(deltas, 1e-10)
    alpha_coarse = 1.0 - np.exp(-sigma_coarse * deltas)
    T_coarse = np.cumprod(1.0 - alpha_coarse + 1e-10, axis=1)
    weights_coarse = alpha_coarse * T_coarse
    pdf_coarse = weights_coarse / (np.sum(weights_coarse, axis=1, keepdims=True) + 1e-10)
    
    # 2. Fine Sampling (Importance Sampling)
    cdf = np.cumsum(pdf_coarse, axis=1)
    u = np.random.rand(cdf.shape[0], n_fine)
    indices = np.searchsorted(cdf, u, side='right')
    t_fine = t_coarse[indices]
    
    x_fine = origins[:, None, :] + t_fine[None, :, None] * directions[:, None, :]
    
    # Query fine network
    sigma_fine, color_fine = fine_net(x_fine) # Shape: (N, n_fine)
    
    # 3. Volume Rendering
    deltas_fine = np.diff(t_fine, axis=1)
    deltas_fine = np.append(deltas_fine, 1e-10, axis=1)
    alpha_fine = 1.0 - np.exp(-sigma_fine * deltas_fine)
    T_fine = np.cumprod(1.0 - alpha_fine + 1e-10, axis=1)
    weights_fine = alpha_fine * T_fine
    
    # Compute final color
    rgb = np.sum(weights_fine[:, :, None] * color_fine, axis=1)
    
    # Compute final depth
    depth = np.sum(weights_fine * t_fine, axis=1)
    
    return rgb, depth

def stratified_sampling(n_samples):
    """Generate stratified samples between 0 and 1."""
    return np.linspace(0, 1, n_samples + 1)[:-1] + np.random.rand(n_samples) / n_samples
```

## Subtopics

### [Combined Sampling (Occupancy Grid + Proposal Network)](1626-combined-sampling-occupancy-grid-proposal-network.md)
Combined sampling is a two-stage acceleration technique for neural radiance fields that stacks an occupancy grid on top of a proposal network to reduce the number of rays processed and shrink the near-far plane for remaining rays. It leverages transmittance estimation from both structures to skip empty space more effectively than either method alone. It differs from [VF-NeRF Rendering Pipeline](3302-vf-nerf-rendering-pipeline.md) by using a learned proposal network for initial density estimation rather than a fixed grid, and from [Coarse-Fine Sampling](8172-coarse-fine-sampling.md) by explicitly combining a sparse spatial index with a neural density prior to prune rays before the final fine sampling stage.

### [VF-NeRF Rendering Pipeline](3302-vf-nerf-rendering-pipeline.md)
The VF-NeRF rendering pipeline is a two-stage volume rendering method that uses a vector field network to predict surface normals, features, and Jacobians for density estimation and shading. It differs from standard NeRF by deriving density from the directional derivative of the vector field rather than a direct scalar field prediction, enabling explicit surface representation within the implicit volume. It builds on [Two-stage NeRF Rendering](925-two-stage-nerf-rendering.md) by integrating vector field-based density computation into the coarse and fine sampling passes.

### [Coarse-Fine Sampling](8172-coarse-fine-sampling.md)
Coarse-Fine Sampling is a hierarchical ray-marching strategy for Neural Radiance Field (NeRF) rendering that balances computational efficiency with geometric accuracy by splitting sample generation into two sequential stages. It solves the problem of uniformly distributed samples missing thin structures or high-frequency details by first estimating a density distribution with a coarse pass, then concentrating additional samples in high-density regions during a fine pass. Unlike [One-Step NeRF Rendering](17160-one-step-nerf-rendering.md) which uses a single fixed set of samples, or [Multi-stage Proposal Sampling](18463-multi-stage-proposal-sampling.md) which uses learned proposal networks, Coarse-Fine Sampling relies on importance sampling derived directly from the coarse pass weights.

### [Semantic Loss Computation](15616-semantic-loss-computation.md)
Semantic Loss Computation is a multi-class cross-entropy training objective used to encourage rendered semantic labels to be consistent with provided ground-truth, noisy, or partial 2D labels. It aligns 3D semantic fields with weak supervision by minimizing the cross-entropy difference between ground-truth semantic probabilities and volume-rendered semantic predictions.

### [One-Step NeRF Rendering](17160-one-step-nerf-rendering.md)
One-Step NeRF Rendering is a volume rendering method that uses only stratified sampling without a fine-stage or importance sampling refinement. It supports background rendering via an outer volume, similar to the NeRF++ setup.

### [Multi-stage Proposal Sampling](18463-multi-stage-proposal-sampling.md)
Multi-stage proposal sampling is a hierarchical ray sampling strategy that iteratively refines ray samples using a sequence of proposal networks. It starts with uniform sampling and subsequently uses PDF sampling weighted by the previous stage's density estimates to concentrate samples near surfaces.

### Base-NeRF Sampling & Architecture
Uses a hierarchical proposal network structure [S3, unofficial]. Proposal 1 queries 128 linearly spaced samples [S4]. Proposal 2 queries 96 samples using probability density sampling [S4]. The final NeRF model queries 48 samples using probability density sampling during training, increased to 192 at test time for higher quality [S4]. Architecture details: Proposal 1 uses Hash Grid 5/17/16/64 and MLP 1/16 [S4]. Proposal 2 uses Hash Grid 5/17/16/256 and MLP 1/16 [S4]. NeRF uses Hash Grid 5/19/16/2048 and MLP 1/64 [S4]. Positional embedding uses standard encoding [S4]. Directional embedding uses spherical harmonics [S4]. Sigma MLP: 1/64. Color MLP: 2/64 [S4].

### Speedup via importance thresholding
On Blender dataset, rays corresponding to background can be heavily pruned, yielding large speedups [S5, unofficial]. NeRF-ID renders views up to 50% faster while achieving better results than NeRF† [S5, unofficial].

### HeadNeRF Volume Rendering
A volume rendering strategy that computes a low-resolution 2D feature map $I_F$ from ray samples to serve as input for a subsequent 2D neural rendering module [S6]. Number of points sampled per ray: 64 [S6]. Output feature map $I_F$ dimensions: $R^{256 \times 32 \times 32}$ [S6]. Hierarchical volume sampling is removed to speed up inference, accepting potential quality trade-offs for real-time performance [S6].

### Two-Phase Patch Selection Method
A method to balance appearance and geometric continuity in NeRF synthesis by searching patches in two phases, significantly enhancing speed [S7]. In the first phase, search patches for density only [S7]. Speedup comparison: For 100^2 size, Baseline 163.47s vs Two-phase 14.99s (10.90x); for 200^2, 270.70s vs 23.62s (11.46x); for 300^2, 454.41s vs 38.46s (11.82x); for 400^2, 714.64s vs 59.57s (12.00x) [S7].

### NeRSTF Rendering
A renderer that combines Signed Distance Fields (SDF) and Texture Fields (TF) or a combined NeRSTF model, using a two-pass rendering approach (coarse stratified, fine importance) to produce backpropagable views [S8, unofficial]. Steps: 1. Query the model (sdf/tf or nerstf) for density, signed distance, and channels at query points [S8, unofficial]. 2. Render rays with coarse, stratified samples using StratifiedRaySampler [S8, unofficial]. 3. Render rays with fine, importance-weighted samples using the sampler from the coarse pass [S8, unofficial]. 4. Scale output channels by channel_scale (default 255.0) [S8, unofficial]. 5. If separate_shared_samples is true, include coarse results in the output dictionary [S8, unofficial]. Parameters: n_coarse_samples, n_fine_samples, separate_shared_samples [S8, unofficial].

## Operating characteristics
*   **Time Complexity:** The method reduces the number of network queries required for high-quality rendering compared to uniform sampling [S1]. The original NeRF implementation requires 256 network queries per ray (64 coarse + 192 fine) [S1]. For a 640k ray image, this results in 150-200 million network queries per image [S1].
*   **Memory Complexity:** Requires storing the coarse and fine network parameters, as well as the intermediate densities and weights for each ray during rendering [S1][S3, unofficial].
*   **Measured Performance:** On an NVIDIA V100, rendering a realistic synthetic dataset (640k rays/image) or real scenes (762k rays/image) takes approximately 30 seconds per frame [S1].
*   **Scaling:** The method scales well with the number of proposal networks, allowing for further refinement at the cost of additional queries [S3, unofficial][S4].
*   **Strengths:** Improves rendering quality by concentrating samples in high-density regions, reducing artifacts from thin structures [S1][S5, unofficial]. Allows for real-time rendering on moving humans and static objects with multi-view images [S2, unofficial].
*   **Limitations:** Requires training two networks (or a network with multiple heads) and managing the sampling schedule. The coarse network must be trained to provide accurate density estimates for effective importance sampling [S1][S3, unofficial].
*   **When to use:** When high-quality novel view synthesis is required and computational resources allow for multiple network queries per ray [G].
*   **When not to use:** Not given in the sources [G].

## Background
Two-stage NeRF Rendering was introduced in the original NeRF paper by Mildenhall et al. in 2020 [S1]. It was designed to address the inefficiency of uniform sampling in volume rendering, which wastes queries on empty space and misses fine details [S1][S5, unofficial]. The method has since become a standard component in many NeRF variants, including those using proposal networks [S3, unofficial][S4]. It is widely used in academic research and applications requiring high-fidelity 3D scene reconstruction and novel view synthesis [S2, unofficial].

## Sources
[S1] NeRF: Representing scenes as neural radiance fields for view synthesis, http://www.matthewtancik.com/nerf, fetched 2026-10-27
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
[S4] PlaNeRF: SVD Unsupervised 3D Plane Regularization for NeRF Large-Scale Urban Scene Reconstruction, https://doi.org/10.1109/3dv62453.2024.00114, fetched 2026-11-04
[S5] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
[S6] HeadNeRF: A Realtime NeRF-based Parametric Head Model, https://doi.org/10.1109/cvpr52688.2022.01973, fetched 2026-10-26
[S7] NeRF Synthesis with Shading Guidance, https://link.springer.com/chapter/10.1007/978-981-99-9666-7_16, fetched 2026-10-26
[S8] gsgen3d/gsgen, https://github.com/gsgen3d/gsgen, fetched 2026-10-27 (unofficial)

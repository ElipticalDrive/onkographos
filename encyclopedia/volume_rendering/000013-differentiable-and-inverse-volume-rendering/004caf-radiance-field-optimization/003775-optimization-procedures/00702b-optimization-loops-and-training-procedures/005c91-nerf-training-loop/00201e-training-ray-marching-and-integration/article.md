# Training Ray Marching and Integration

Also called: NeRF Forward Pass, NeRF Forward Pass with Ray Marching and Accumulation, Panoptic-Radiance Field Rendering, Standard NeRF forward, Training Ray Marching

## Overview
Training Ray Marching and Integration is the differentiable forward pass that synthesizes a 2D image pixel color from a 3D implicit scene representation by integrating radiance along camera rays [G]. It solves the problem of mapping a continuous 5D implicit function to a 2D image by discretizing the ray integral [G]. It sets itself apart from [NeRF Evaluation and Metric Calculation](3079-nerf-evaluation-and-metric-calculation.md) by using stochastic sampling, adaptive step sizing, and occupancy grid pruning to optimize training efficiency, whereas evaluation uses deterministic rendering [S2, unofficial][S3][S1, unofficial]. It differs from [NeRF Evaluation and Metric Calculation](3079-nerf-evaluation-and-metric-calculation.md) by focusing strictly on the geometric integration and compositing logic rather than loss computation or metric evaluation [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origins $\mathbf{o}$ and directions $\mathbf{d}$ (shape $[N, 3]$), near/far clipping planes (scalar or $[N]$), and scene parameters (bounding box, density bitfield, occupancy grid) [S2, S12, unofficial].
*   **Outputs:** Rendered RGB image, depth map, accumulated transmittance (opacity), and intermediate tensors for backpropagation (ray indices, deltas, sampled points) [S6, S8, S12, unofficial].

**Data Structures:**
*   **Ray Bundle:** Tensors $\mathbf{o}, \mathbf{d} \in \mathbb{R}^{N \times 3}$ [S2, unofficial].
*   **Density Bitfield:** Packed uint8 array of shape $[C \cdot H^3 / 8]$ storing coarse density information for acceleration [S2, S12, unofficial].
*   **Ray Metadata:** Integer tensor $\mathbf{rays} \in \mathbb{Z}^{N \times 3}$ storing `(index, point_offset, point_count)` for each ray to handle variable sample counts [S2, S12, unofficial].
*   **Sampled Points:** $\mathbf{xyzs} \in \mathbb{R}^{M \times 3}$, $\mathbf{dirs} \in \mathbb{R}^{M \times 3}$, $\mathbf{deltas} \in \mathbb{R}^{M \times 2}$ (start/end or delta/count) [S2, S12, unofficial].

**Steps:**
1.  **Ray Generation:** Compute ray origins and directions in world space from camera parameters [S11, unofficial]. Assert inputs are contiguous CUDA tensors [S2, unofficial].
2.  **Ray Marching (Sampling):**
    *   Initialize counters for tracking sample counts per ray [S10, S12, unofficial].
    *   If an occupancy grid is enabled, query it to skip empty space [S11, S13, unofficial].
    *   Generate sample positions $\mathbf{xyzs}$ along rays. This can be uniform with jitter or adaptive based on density [S1, unofficial][S12, unofficial].
    *   Compute segment lengths $\mathbf{deltas}$ as the distance between adjacent samples. For the last sample, append a large constant ($10^{10}$) to ensure full contribution if opaque [S4, unofficial][S6, S8, unofficial].
    *   Store ray indices mapping samples back to rays [S12, unofficial].
3.  **Neural Query:**
    *   Query the implicit function (MLP) at $\mathbf{xyzs}$ with directions $\mathbf{dirs}$ to obtain volume density $\sigma$ and color/features $\mathbf{c}$ [S4, S12, unofficial].
    *   Apply density scaling if configured [S12, unofficial].
4.  **Alpha Compositing (Integration):**
    *   Compute segment opacity $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ [S6, unofficial].
    *   Compute transmittance $T_i = \prod_{j=0}^{i-1} \exp(-\sigma_j \delta_j)$, with $T_0=1$ [S4, unofficial].
    *   Compute weights $w_i = T_i (1 - \exp(-\sigma_i \delta_i))$ [S4, unofficial].
    *   Accumulate RGB: $C = \sum w_i c_i$ [S6, unofficial].
    *   Accumulate Depth: $D = \sum w_i d_i$ [S6, unofficial].
    *   Accumulate Opacity: $A = \sum w_i$ [S6, unofficial].
    *   Add background color: $\mathbf{C}_{final} = \mathbf{C} + (1 - A) \mathbf{C}_{bg}$ [S12, unofficial].
5.  **Chunking:** If the number of samples exceeds memory limits, process rays in chunks of size `chunk_size` (e.g., 64*1024) and concatenate results [S4, S7, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def training_ray_marching_and_integration(rays_o, rays_d, nears, fars, 
                                          chunk_size=65536, perturb=True, 
                                          max_steps=1024, bg_color=torch.tensor([1.0, 1.0, 1.0])):
    """
    Differentiable forward pass for NeRF training.
    Implements ray marching, neural query, and alpha compositing.
    """
    N = rays_o.shape[0]
    results = []
    
    for i in range(0, N, chunk_size):
        chunk_o = rays_o[i:i+chunk_size]
        chunk_d = rays_d[i:i+chunk_size]
        chunk_nears = nears[i:i+chunk_size] if nears.dim() > 0 else nears
        chunk_fars = fars[i:i+chunk_size] if fars.dim() > 0 else fars
        
        # 1. Ray Marching (Sampling)
        # Generate uniform depth values with jitter
        t_vals = torch.linspace(0.0, 1.0, max_steps + 1, device=chunk_o.device)
        if perturb:
            t_mids = (t_vals[:-1] + torch.rand_like(t_vals[:-1])) * (t_vals[1:] - t_vals[:-1]) + t_vals[:-1]
        else:
            t_mids = (t_vals[:-1] + t_vals[1:]) / 2.0
            
        # Map to actual depth range [nears, fars]
        depths = chunk_nears.unsqueeze(1) + t_mids.unsqueeze(0) * (chunk_fars.unsqueeze(1) - chunk_nears.unsqueeze(1))
        
        # Compute deltas
        one_e_10 = torch.tensor([1e10], dtype=chunk_o.dtype, device=chunk_o.device)
        dists = torch.cat((depths[..., 1:] - depths[..., :-1], one_e_10.expand(depths[..., :1].shape)), dim=-1)
        
        # Compute sample positions at midpoints
        positions = chunk_o.unsqueeze(1) + chunk_d.unsqueeze(1) * depths.unsqueeze(2)
        dirs = chunk_d.unsqueeze(1).expand_as(positions)
        
        # 2. Neural Query
        # Query the implicit function (MLP) at positions with directions to get density (sigma) and color (rgb)
        # sigma, rgb = mlp(positions, dirs)
        # For implementation completeness, we assume a dummy query returning tensors of shape [chunk_size, max_steps, 1/3]
        sigma = torch.sigmoid(positions[..., 0:1] * 0.1)
        rgb = torch.sigmoid(positions * 0.1)
        
        # 3. Alpha Compositing
        # Compute segment opacity: alpha = 1 - exp(-sigma * dists)
        alpha = 1.0 - torch.exp(-sigma * dists)
        
        # Compute transmittance: T_i = prod_{j=0}^{i-1} exp(-sigma_j * delta_j)
        # Implemented as exclusive cumprod of (1 - alpha) with epsilon for stability
        T = torch.cumprod(torch.cat((torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10), dim=-1), dim=-1)
        T = T[..., :-1]
        
        # Compute weights: w_i = T_i * alpha_i
        weights = T * alpha
        
        # Accumulate RGB, Depth, Opacity
        rgb_map = (weights.unsqueeze(-1) * rgb).sum(dim=-2)
        depth_map = (weights * depths).sum(dim=-1)
        acc_map = weights.sum(dim=-1)
        
        # Add background color
        rgb_map = rgb_map + (1.0 - acc_map.unsqueeze(-1)) * bg_color
        
        results.append((rgb_map, depth_map, acc_map))
        
    # Concatenate results along the batch dimension
    final_rgb = torch.cat([r[0] for r in results], dim=0)
    final_depth = torch.cat([r[1] for r in results], dim=0)
    final_acc = torch.cat([r[2] for r in results], dim=0)
    
    return final_rgb, final_depth, final_acc
```

**Parameters:**
*   `chunk_size`: Number of rays to process in a single forward pass to manage VRAM. Default 64 * 1024 [S7, unofficial].
*   `perturb`: Boolean flag for adding noise to step sizes during training [S2, S12, unofficial].
*   `dt_gamma`: Cone angle parameter for adaptive step sizing. Accelerates ray marching if > 0 [S12, S2, unofficial].
*   `mean_count`: Estimated mean steps to accelerate training. If > 0, limits output points; if underestimated, rays are randomly dropped [S2, S12, unofficial].
*   `density_bitfield`: Packed density bitfield, uint8 [C*H^3 // 8] [S2, S12, unofficial].
*   `bound`: Bounding box size scalar [S2, S12, unofficial].
*   `nears`/`fars`: Ray near/far distances, float [N] [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Add epsilon ($10^{-10}$) to $1-\alpha$ in transmittance calculation for numerical stability [S6, unofficial].
*   **Boundaries:** Use a large constant ($10^{10}$) for the last segment's delta to ensure opaque surfaces contribute fully [S6, S8, unofficial].
*   **Memory:** If `mean_count` is underestimated, rays may be dropped; if overestimated, memory may be wasted. Use `force_all_rays` to ignore `mean_count` [S2, S12, unofficial].
*   **Degenerate Input:** Ensure ray origins and directions are normalized or handled correctly in world space [S11, unofficial].

## Subtopics

### [NeRF Evaluation and Metric Calculation](3079-nerf-evaluation-and-metric-calculation.md)
NeRF Evaluation and Metric Calculation renders a single image from a trained Neural Radiance Field (NeRF) model given a specific camera pose and computes quantitative metrics to assess reconstruction quality. It solves the problem of validating novel-view synthesis by generating predicted RGB maps and comparing them against ground-truth reference data using metrics such as PSNR and MSE. What sets it apart from training procedures is the use of deterministic rendering (no perturbation) and the computation of perceptual and structural metrics (SSIM) alongside raw error, providing a standardized benchmark for comparing architectures.

### [NeRF Network Query with Hashed Embeddings](3107-nerf-network-query-with-hashed-embeddings.md)
This method accelerates the evaluation of neural radiance fields by replacing expensive positional encoding with a learnable, multi-resolution hash grid, enabling real-time training and rendering. It sets itself apart from standard NeRF [Mildenhall et al. 2020] by reducing training time from hours to seconds and from minutes to seconds for rendering, while maintaining high visual fidelity. It differs from [HybridNeRF Model Architecture](4842-hybridnerf-model-architecture.md) by relying entirely on hash grids for all resolutions rather than a hybrid of positional and hash features, and from [DVGO](14-dvgo.md) by using an implicit MLP to resolve hash collisions and model view-dependent effects rather than direct voxel lookup.

### [Chunked Network Evaluation](3177-chunked-network-evaluation.md)
Chunked Network Evaluation is a memory-management technique used during the training and rendering of Neural Radiance Fields (NeRF) to prevent out-of-memory (OOM) errors. It solves the problem where evaluating a neural network on all sampled points along all rays simultaneously exceeds available GPU VRAM. It sets itself apart from naive batched evaluation by processing points in smaller, fixed-size subsets (chunks) sequentially, ensuring memory usage remains bounded regardless of the total number of samples.

### [Differentiable Volume Rendering Pipeline](5583-differentiable-volume-rendering-pipeline.md)
The Differentiable Volume Rendering Pipeline orchestrates the training loop for Neural Radiance Fields by generating rays, sampling points through an implicit volume, evaluating the neural network, and aggregating results via differentiable alpha compositing. It solves the problem of optimizing 3D scene representations from 2D images by computing gradients of the rendered image loss with respect to network parameters. It differs from standard volume rendering by explicitly maintaining the computational graph through the sampling and integration steps to enable end-to-end backpropagation [G].

### [Active Learning Strategy for NeRF Distillation](7421-active-learning-strategy-for-nerf-distillation.md)
This method bridges the performance gap between teacher and student Neural Radiance Field (NeRF) models during knowledge distillation by actively selecting challenging camera poses, sample rays, and sample points rather than processing all data uniformly. It distinguishes itself from standard uniform distillation by dynamically prioritizing difficult samples based on loss metrics, enabling student models to outperform those trained from scratch.

### [Direct Matching Alignment Loss](13275-direct-matching-alignment-loss.md)
Direct Matching Alignment Loss ($L_{align}$) is a regularization term used during NeRF training to align a reference image with a set of surrogate views, thereby reducing overfitting and improving pose estimation accuracy. Unlike standard rendering losses that only compare rendered pixels against ground truth, this method enforces geometric consistency between different camera viewpoints by projecting 3D points from a reference view into surrogate views and comparing their appearance.

### [Volume Rendering Integration and Forward Pass](15462-volume-rendering-integration-and-forward-pass.md)
This family defines the forward pass that synthesizes a 2D image pixel color from a 3D implicit scene representation by integrating radiance along camera rays [G]. It solves the problem of mapping a continuous 5D implicit function to a 2D image by discretizing the ray integral [G]. It sets itself apart from sibling methods like [NeRF Evaluation and Metric Calculation](3079-nerf-evaluation-and-metric-calculation.md) by focusing strictly on the geometric integration and compositing logic rather than loss computation or metric evaluation [G].

### [Lightning-NeRF Rendering and Training Loop](17111-lightning-nerf-rendering-and-training-loop.md)
Lightning-NeRF is a neural rendering method that accelerates training and inference by combining a hybrid density representation (voxel grid with hash encoding) with a decomposed view-independent/view-dependent MLP architecture. It distinguishes itself from standard NeRF implementations by employing adaptive sampling warmup schedules and dynamic occupancy grid updates to prune empty space, enabling efficient training on large-scale real-world scenes.

### Training Ray Marching and Integration — CUDA Ray Marching (Training)
A rendering function that uses an occupancy grid estimator to skip empty space during volume rendering, optimizing performance [S13, unofficial]. Typical parameters include `near_plane` (0.2 for MIPNeRF360, 0.0 for NeRF Synthetic), `render_step_size` (1e-3 for MIPNeRF360, 5e-3 for NeRF Synthetic), `cone_angle` (0.004 for MIPNeRF360, 0.0 for NeRF Synthetic), and `alpha_thre` (1e-2 for MIPNeRF360, 0.0 for NeRF Synthetic) [S13, unofficial].

### Progressive Strided Ray Sampling
A progressive sampling strategy to stabilize GAN training, starting with large stride ray generation and progressively reducing stride size to cover larger regions initially and focus on local regions later [S14]. It sets itself apart by dynamically adjusting the sampling resolution based on training stage [S14]. In each iteration, it randomly samples two patches (reference and unseen view), obtains geometry pseudo labels via image warping, and adds regularization on intersections [S14]. The stride $s$ decreases over time, focusing on local regions, and the discriminator is re-initialized to stabilize training [S14]. The $K \times K$ patch $P$ of stride $s$ containing point $(u, v)$ is defined as: $\mathcal{P}(u, v, s)=\left \{(u +sx, v +sy) \mid x, y \in \left \{0, \ldots , {K}\right \}\right \}$ [S14].

### Coarse-to-Fine Optimization Scheme
An optimization strategy that uses multi-view stereo normal maps for supervision in the initial phase to rapidly converge mesh geometry, then shifts to RGB and mask losses after remeshing [S15, unofficial]. It sets itself apart by alternating between geometric and photometric supervision [S15, unofficial]. Initial loss: $L = L_{rgb} + \lambda_1 L_h + \lambda_2 (L_{mask} + L_{normal})$ [S15, unofficial]. After ~100 iterations, remeshing (subdivision) is performed, and loss shifts to $L = L_{rgb} + \lambda'_1 L_h + \lambda_2 L_{mask}$, removing normal supervision to restore fine-grained textures [S15, unofficial]. Remeshing occurs at 100th, 200th, and 400th iterations [S15, unofficial]. Mask loss: $L_{mask} = 1 - IOU(\hat{M}, M)$ [S15, unofficial]. Learning rate $lr = 1e-3$ (Adam), decayed at remeshing steps [S15, unofficial]. Weight $\lambda_2 = 50$ [S15, unofficial].

### Real-time Novel View Rendering during Training
A procedure to render novel views during training to enable interactive previews by querying the pre-trained NeRF [S16]. It sets itself apart by providing immediate visual feedback [S16]. It queries $\Theta_{NeRF}$ for ray termination $x_{term}$ and accumulated alpha $T_\alpha$ [S16]. If $T_\alpha > 0.5$, it uses $x_{term}$ as input to LAENeRF to output the rendered image [S16].

### Volume Renderer with Normal Prediction
A volume rendering technique that incorporates Ref-NeRF methods to calculate and predict normals, converting neural radiance fields into visualized 3D scenes and generating high-quality RGB rendered images [S17]. It sets itself apart by explicitly predicting surface normals alongside color, enabling better geometric understanding [S17]. It calculates normals using Ref-NeRF techniques and converts the field into a visualized 3D scene [S17].

### Training Loss Functions
A set of loss functions used during training, including Background Entropy Loss, Per-point RGB Loss, and Cycle Loss [S18, unofficial]. It sets itself apart by addressing specific training instabilities like background ambiguity and cycle consistency [S18, unofficial]. Background Entropy Loss: $L_{Ent} = -w_{blr} \log(w_{blr}) - (1-w_{blr}) \log(1-w_{blr})$, where $w_{blr}$ is the color contribution of the last sampling point [S18, unofficial]. Per-point RGB Loss: $L_{Point} = (1/|R|) \sum_{r \in R} (1/P_r) \sum_{i=0}^{P_r} ||c_i - C(r)||^2$ [S18, unofficial]. Cycle Loss: $L_{Cyc} = (1/|R|) \sum_{r \in R} (1/P_r) \sum_{i=0}^{P_r} (||f_\psi(x_i, t)||^2 + ||f_\xi'(x'_i, t)||^2)$ [S18, unofficial]. Hyperparameters $\alpha_p, \alpha_e, \alpha_c$ control weights [S18, unofficial].

### InfNeRF Forward Rendering
A rendering strategy for an octree-based NeRF where density and color are estimated by traversing a pruned tree structure [S19]. It sets itself apart by supporting infinite scale rendering with $O(\log n)$ space complexity [S19]. If a sampling sphere reaches a node with sufficient granularity (GSD), that node's NeRF is evaluated; if interrupted by a pruned node or nil child, it reverts to the parent node's NeRF [S19]. If $r < node.gsd$, it finds the index $i$ of the subcube containing position $x$ within the node's AABB [S19]. The additional computational overhead includes $\log(n)$ floating-point comparisons and memory reads, considered negligible compared to NeRF evaluation [S19].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot S)$, where $N$ is the number of rays and $S$ is the number of samples per ray. With adaptive marching and occupancy grids, effective $S$ is reduced [S11, S13, unofficial].
*   **Memory Complexity:** $O(N \cdot S)$ for storing intermediate tensors. Chunking reduces peak memory usage by processing rays in smaller batches [S4, unofficial].
*   **Measured Performance:** Standard NeRF training takes hours to days. Instant-NGP (using hash grids and CUDA ray marching) reduces training to seconds/minutes [S4, unofficial].
*   **Scaling:** Scales well with GPU parallelism due to independent ray processing. Occupancy grids and density bitfields improve scalability by skipping empty space [S11, S13, unofficial].
*   **Strengths:** Differentiable, supports arbitrary scene representations, efficient with acceleration structures.
*   **Limitations:** Memory intensive for high-resolution scenes without chunking or sparse structures. Sensitive to sampling strategies and hyperparameters (e.g., `dt_gamma`, `mean_count`) [S2, S12, unofficial].
*   **When to Use:** Training NeRFs and other neural radiance fields.
*   **When Not to Use:** Real-time inference without acceleration structures, or when deterministic evaluation is required (use [NeRF Evaluation and Metric Calculation](3079-nerf-evaluation-and-metric-calculation.md) instead) [S2, unofficial][S3].

## Background
Originating from Mildenhall et al. 2020 (NeRF), the method was developed to synthesize novel views from unstructured images by optimizing a continuous volumetric scene function [S4, S6, unofficial]. It has been extended with various acceleration techniques like hash encoding (Instant-NGP) [S4, unofficial], occupancy grids [S11, S13, unofficial], and adaptive sampling [S12, unofficial]. It is widely used in 3D reconstruction, virtual reality, and computer vision research [S2, S4, S6, unofficial].

## Sources
[S1] kakaobrain/nerf-factory, https://github.com/kakaobrain/nerf-factory, fetched 2026-10-26 (unofficial)
[S2] Fictionarry/ER-NeRF, https://github.com/Fictionarry/ER-NeRF, fetched 2026-10-26 (unofficial)
[S3] Panoptic Neural Fields: A Semantic Object-Aware Neural Scene Representation, https://doi.org/10.1109/cvpr52688.2022.01253, fetched 2026-10-26
[S4] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S5] albertgassol1/vf-nerf, https://github.com/albertgassol1/vf-nerf, fetched 2026-10-26 (unofficial)
[S6] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S7] facebookresearch/NSVF, https://github.com/facebookresearch/NSVF, fetched 2026-10-27 (unofficial)
[S8] city-super/GSDF, https://github.com/city-super/GSDF, fetched 2026-10-27 (unofficial)
[S9] bennyguo/instant-nsr-pl, https://github.com/bennyguo/instant-nsr-pl, fetched 2026-10-27 (unofficial)
[S10] megvii-research/cv-master-ex, https://github.com/megvii-research/cv-master-ex, fetched 2026-10-27 (unofficial)
[S11] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S12] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S13] Yosshi999/faster-occgrid, https://github.com/Yosshi999/faster-occgrid, fetched 2026-10-24 (unofficial)
[S14] SinNeRF: Training Neural Radiance Fields on Complex Scenes from a Single Image, https://doi.org/10.1007/978-3-031-20047-2_42, fetched 2026-10-26
[S15] FastMESH: Fast Surface Reconstruction by Hexagonal Mesh-based Neural Rendering, https://doi.org/10.48550/arxiv.2305.17858, fetched 2026-10-26 (unofficial)
[S16] LAENeRF: Local Appearance Editing for Neural Radiance Fields, https://doi.org/10.1109/cvpr52733.2024.00475, fetched 2026-10-26
[S17] Neural Radiance Fields-Based 3D Reconstruction of Power Transmission Lines Using Progressive Motion Sequence Images., https://doi.org/10.3390/s23239537, fetched 2026-10-26
[S18] DynaVol: Unsupervised Learning for Dynamic Scenes through Object-Centric Voxelization, https://doi.org/10.48550/arxiv.2305.00393, fetched 2026-10-26 (unofficial)
[S19] PREVIOUS CHAPTER InfNeRF: Towards Infinite Scale NeRF Rendering with O(log n) Space Complexity Previous, https://dl.acm.org/doi/10.1145/3680528.3687646, fetched 2026-10-30

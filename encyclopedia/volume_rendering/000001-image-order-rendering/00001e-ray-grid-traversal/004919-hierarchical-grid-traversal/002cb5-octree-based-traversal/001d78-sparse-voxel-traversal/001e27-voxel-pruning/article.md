# Voxel Pruning

Also called: Importance-based Voxel Pruning

## Overview
Voxel Pruning is a technique to reduce model size and memory usage in volume rendering by omitting voxels with low importance scores, based on the observation that a small percentage of voxels contribute the majority of rendering importance [S1]. It solves the problem of redundant storage and computation in dense volumetric representations (such as Neural Radiance Fields or explicit grids) where many voxels contain little to no scene content or contribute negligibly to the final image [S1, S2]. What sets it apart from sibling methods like [Sparse Voxel Traversal](1525-sparse-voxel-traversal.md) is that pruning is typically a preprocessing or training-phase optimization that modifies the data structure itself, whereas traversal methods optimize the access pattern during rendering [G]. It differs from [Importance-Driven Volume Rendering](7632-importance-driven-volume-rendering.md) by removing data rather than dynamically adjusting opacity during ray marching [G].

## How it works
The method generally follows a two-phase approach: importance estimation and threshold-based removal [G]. Two primary variants are described in the sources: a global grid pruning method based on ray contributions [S1] and a local density-based pruning method [S2].

### Inputs and Outputs
*   **Inputs:** A volumetric representation (grid or feature volume) containing density $\sigma$ and color features; optionally, a set of training views or camera poses [S1, S2].
*   **Outputs:** A pruned volumetric representation where voxels with importance scores below a threshold $\theta_p$ are removed (omitted from storage/traversal) [S1].

### Data Structures
*   **Voxel Grid:** A 3D grid where each voxel $v_l$ stores density and color features [S1].
*   **Importance Map:** A 3D grid of the same dimensions storing the computed importance score $I_l$ for each voxel [S1].
*   **Pruned Grid:** The final structure containing only voxels with $I_l \ge \theta_p$ [S1].

### Algorithm: Global Grid Pruning (Importance-Based)
This method, described in [S1], assigns importance scores to voxels based on their contribution to rendered images.

1.  **Ray Shooting:** Shoot a batch of rays through the images of training views [S1].
2.  **Point Importance Calculation:** For each sampling point $\mathbf{x}_i$ along a ray, calculate its importance score $I_i$:
    $$I_i = T_i \cdot \alpha_i$$
    where $T_i$ is the accumulated transmittance up to point $\mathbf{x}_i$, and $\alpha_i$ is the ray termination probability (opacity) at $\mathbf{x}_i$ [S1].
3.  **Voxel Importance Assignment:** Assign the importance score $I_i$ of each sampling point to its neighboring voxels $\mathcal{N}_l$ proportionally to the distance [S1]. The importance score $I_l$ for a voxel $v_l$ is:
    $$I_l = \sum_{\mathbf{x}_i \in \mathcal{N}_l} (1 - |\mathbf{v}_l - \mathbf{x}_i|) \cdot I_i$$
    where $|\mathbf{v}_l - \mathbf{x}_i| \le 1$ is the distance between the voxel center and the sampling point [S1].
4.  **Threshold Selection:** Sort all voxels by ascending importance score [S1]. Define the cumulative score rate $\theta(\theta)$:
    $$\theta(\theta) = \frac{\sum I_l \cdot \mathbf{1}\{I_l < \theta\}}{\sum I_l}$$
    Select the pruning threshold $\theta_p$ using the quantile function:
    $$\theta_p = F^{-1}(\beta_p)$$
    where $\beta_p$ is a hyperparameter representing the total amount of importance to be pruned (e.g., if $\beta_p=0.1$, 10% of total importance is removed) [S1].
5.  **Pruning:** For all voxels with $I_l < \theta_p$, omit them from the grid model, including their densities and color features [S1].

### Algorithm: Local Density Pruning
This method, described in [S2], prunes voxels based on local density predictions.

1.  **Sampling:** For each voxel $V$, sample $k$ uniformly distributed points $\{v_i\}_{i=1}^k$ inside the voxel [S2].
2.  **Density Prediction:** Predict the density $\sigma(v_i)$ for each sampled point using the radiance field [S2].
3.  **Transmittance Calculation:** Compute $\exp(-\sigma(v_i))$ for each point [S2].
4.  **Thresholding:** Find the minimum value among the sampled points [S2]. If:
    $$\min_{i=1\dots k} \exp(-\sigma(v_i)) > \gamma$$
    then prune voxel $V$. Here $\gamma$ is a pruning threshold [S2].
5.  **Execution:** This step is performed in both the later training phase and the inference phase once the global feature volume is obtained [S2].

### Parameters
*   $\beta_p$: Hyperparameter for the amount of importance to prune in the global method [S1].
*   $\gamma$: Pruning threshold for density-based pruning [S2].
*   $k$: Number of uniformly sampled points inside a voxel for density estimation [S2].

### Edge Cases and Pitfalls
*   **Precision:** The distance factor $(1 - |\mathbf{v}_l - \mathbf{x}_i|)$ requires careful handling of floating-point precision to ensure voxels far from sampling points do not receive negative or erroneous weights [G].
*   **Boundary Conditions:** In the global method, sampling points near the boundary of the grid must be correctly assigned to neighboring voxels [G].
*   **Degenerate Input:** If the scene has no content (empty space), all voxels will have low importance and may be pruned entirely, resulting in an empty model [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_importance_scores(grid_centers, rays, num_samples=100, step_size=0.01):
    """
    Computes importance scores for all voxels in the grid based on ray contributions.
    grid_centers: list of voxel center positions (3D coordinates).
    rays: list of tuples (origin, direction, length).
    """
    import math
    importance_map = [0.0] * len(grid_centers)
    
    for origin, direction, length in rays:
        accumulated_transmittance = 1.0
        for t in range(num_samples):
            sample_pos = [origin[j] + direction[j] * t * step_size for j in range(3)]
            
            # Query density from radiance field or grid [G]
            density = 0.0 
            opacity = 1.0 - math.exp(-density * step_size)
            
            importance = accumulated_transmittance * opacity
            
            # Assign importance to neighboring voxels
            for idx, center in enumerate(grid_centers):
                dist_sq = sum((center[j] - sample_pos[j])**2 for j in range(3))
                dist = math.sqrt(dist_sq)
                if dist <= 1.0:
                    weight = 1.0 - dist
                    importance_map[idx] += weight * importance
            
            accumulated_transmittance *= (1.0 - opacity)
            if accumulated_transmittance < 1e-6:
                break
                
    return importance_map

def prune_voxels(importance_map, beta_p):
    """
    Prunes voxels based on cumulative importance score rate.
    importance_map: list of importance scores.
    beta_p: fraction of total importance to prune.
    """
    total_importance = sum(importance_map)
    if total_importance == 0:
        return []
        
    # Sort indices by importance score ascending
    sorted_indices = sorted(range(len(importance_map)), key=lambda i: importance_map[i])
    
    cumulative_sum = 0.0
    threshold = 0.0
    for idx in sorted_indices:
        cumulative_sum += importance_map[idx]
        if cumulative_sum / total_importance >= beta_p:
            threshold = importance_map[idx]
            break
            
    # Return indices of voxels to keep
    pruned_indices = [idx for idx, score in enumerate(importance_map) if score >= threshold]
    return pruned_indices
```

## Subtopics

### [LightGaussian Pruning Scoring](3213-lightgaussian-pruning-scoring.md)
LightGaussian Pruning Scoring is a 2D projection-based method for ranking 3D Gaussian primitives to determine which ones to prune, based on accumulated ray contributions across multiple synthesized views. It differs from volume-based scoring methods by operating in image space rather than volumetric space, making it less accurate for volumetric data where intensity integration and anisotropy weighting are critical.

### [FA-based Pruning](3236-fa-based-pruning.md)
FA-based pruning reduces model size and rendering cost by omitting voxels with low importance scores, leveraging the observation that a small percentage of voxels contribute the majority of rendering importance [G]. It sets itself apart from intensity-only or scale-only heuristics by incorporating Feature Anisotropy (FA) cues, which yields superior reconstruction quality when combined with intensity and scale [G].

### [Importance-Driven Volume Rendering](7632-importance-driven-volume-rendering.md)
Importance-Driven Volume Rendering (IDVR) is a viewpoint-dependent technique that automatically resolves occlusion in volumetric data by assigning an importance value to each feature, which encodes visibility priority. It solves the problem where interesting structures are hidden by less important surrounding tissue by dynamically adjusting the visual sparseness (opacity/density) of objects based on their occlusion relationships, rather than using fixed global transfer functions [G]. Unlike traditional volume rendering which combines color and opacity regardless of importance, IDVR ensures that high-importance hidden objects are visualized correctly by rendering occluding low-importance objects more sparsely [G].

### [Volume Thinning](7633-volume-thinning.md)
Volume Thinning is a sparseness control technique that reduces volume visibility by progressively dissolving voxels according to their gradient magnitude and surface curvature. It enables interactive rendering of large datasets by trading visual fidelity for performance, reducing the volume to a wireframe-like structure of strong iso-surfaces and high-curvature lines. Unlike opacity modulation, which fades the entire object uniformly, Volume Thinning selectively removes voxels to preserve structural features.

### [Nonuniform Compression on Grid Models](11898-nonuniform-compression-on-grid-models.md)
Nonuniform Compression on Grid Models is a storage optimization technique for explicit volume rendering grids that reduces model size by applying different down-sampling scales to volume density and color features. The method operates on the insight that volume density contributes more critically to rendering quality than color features. It sets itself apart from uniform compression by asymmetrically compressing attributes and combining low-resolution grids with a sparse set of high-fidelity "important" voxels to preserve high-frequency details. This method builds on [Voxel Pruning](1693-voxel-pruning.md) by using importance scores to identify which voxels require full resolution storage.

### [Granularity-Driven Cut](23095-granularity-driven-cut.md)
Granularity-Driven Cut is a voxel selection strategy that ensures geometric consistency and scalability by choosing the coarsest node on each root-to-leaf path of an octree that satisfies a granularity constraint relative to a camera box. It solves the problem of fitting large scenes into fixed GPU memory budgets by keeping the full octree in host memory and placing only a selected subset of voxels on the GPU, ensuring fine voxels near the camera and coarser voxels farther away. It sets itself apart from sibling methods like [LightGaussian Pruning Scoring](3213-lightgaussian-pruning-scoring.md) or [FA-based Pruning](3236-fa-based-pruning.md) by relying on geometric projected size constraints rather than importance scores or algebraic approximations, and from [Importance-Driven Volume Rendering](7632-importance-driven-volume-rendering.md) by explicitly managing the trade-off between resolution and memory via a pixel-span target.

### [Neighborhood-based Voxel Elimination](24093-neighborhood-based-voxel-elimination.md)
Neighborhood-based Voxel Elimination is a preprocessing technique that identifies and discards voxels that do not contribute to the Maximum Intensity Projection (MIP) by examining their direct 26 neighbors. It distinguishes itself from sibling methods by relying solely on local spatial relationships and scalar data values rather than importance scores or compression metrics, effectively removing voxels that are geometrically occluded by higher-valued neighbors from all viewing directions.

### Structure-Aware Pruning
Structure-Aware Pruning is a pruning strategy that computes a structure-aware importance score for each ellipsoid to remove redundant primitives while preserving structural fidelity [S3, unofficial]. A voxel $v$ is considered covered by ellipsoid $i$ if the primitive yields a non-negligible contribution at its center, i.e., $\tilde{P}_i(v) \geq \epsilon$ with $\epsilon = 1/255$ [S3, unofficial]. The importance score is defined as $score_i = |\Omega_i| \cdot I_i \cdot FA_i$, where $i$ is the primitive index, $I_i$ is the learned center intensity, $|\Omega_i|$ is the voxel coverage, and $FA_i$ is the fractional anisotropy [S3, unofficial]. Fractional anisotropy is calculated from the eigenvalues $(\lambda_{1,i}, \lambda_{2,i}, \lambda_{3,i})$ of covariance matrix $\Sigma_i$: $\text{FA}_i = \sqrt{\frac{1}{2}} \frac{\sqrt{(\lambda_{1,i} - \lambda_{2,i})^2 + (\lambda_{2,i} - \lambda_{3,i})^2 + (\lambda_{3,i} - \lambda_{1,i})^2}}{\sqrt{\lambda_{1,i}^2 + \lambda_{2,i}^2 + \lambda_{3,i}^2}}$ [S3, unofficial]. At each pruning iteration, primitives are ranked by $score_i$ and the lowest-scoring ones are removed according to a preset pruning ratio [S3, unofficial].

### Narrow Area Filtering
Narrow Area Filtering is a particle reduction technique applied to AMR volume data to optimize rendering for XR devices by removing redundant particles based on density and depth [S4]. It iterates through each leaf node in the Octree [S4]. For each node, it checks the number of particles $n$ against threshold $T$ and depth $l$ [S4]. If $n > T$, it leaves only 1 particle and removes the rest [S4]. If $n \le T$ and depth $l$ equals $D$ (max depth), it removes 80% of particles [S4]. If $n \le T$ and depth $l$ equals $D-1$, it removes 60% of particles [S4]. If $n \le T$ and count $c \ge 0.5 \cdot T$, it removes 50% of particles [S4]. The threshold $T$ is a parameter for particle count in a leaf node [S4]. On AR devices (iPad), up to 20 filtering iterations are allowed, reducing 48,764 particles to 4,649 [S4]. On MR devices (HoloLens 2), up to 30 iterations are needed, reducing particles to 3,459, with diminishing FPS returns after 30 iterations [S4].

### Voxel Pruning (Hybrid/Mesh-guided)
Voxel Pruning (Hybrid/Mesh-guided) is a training optimization to remove redundant voxels by encouraging the mesh to carry the rendering weight, effectively pruning voxels in regions well-represented by the mesh [S5, unofficial]. It uses a voxel pruning loss: $L_{voxel} = \frac{\lambda_{voxel}}{K} \sum (1 - \exp(w_m - 1))$, where $K$ is the number of samples before hitting the surface, $\lambda_{voxel}$ is the weight of the voxel pruning loss, and $w_m$ is the rendering weight of the mesh [S5, unofficial].

## Operating characteristics
*   **Time Complexity:** The importance estimation phase requires shooting rays and computing densities for all voxels, which is $O(N \cdot R)$ where $N$ is the number of voxels and $R$ is the number of rays. The pruning step is $O(N \log N)$ due to sorting [G].
*   **Memory Complexity:** Reduces memory usage by the fraction of pruned voxels. The importance map requires $O(N)$ additional memory during computation [G].
*   **Measured Performance:** In [S1], pruning reduces model size significantly (e.g., to 1 MB) while maintaining rendering quality. In [S4], Narrow Area Filtering reduces particle count by ~90% on AR devices and ~93% on MR devices, improving FPS.
*   **Scaling:** Scales well with scene size as it removes redundant data. However, the initial importance estimation cost grows with scene complexity [G].
*   **Strengths:** Significant reduction in model size and rendering cost; adaptive to scene content [G].
*   **Limitations:** Requires a training or preprocessing phase; may remove voxels that are important for specific viewpoints if the importance metric is not comprehensive [G].
*   **When to use:** When memory or storage is constrained, and a preprocessing phase is acceptable [G].
*   **When not to use:** When real-time adaptation to dynamic scenes is required without re-computing importance scores [G].

## Background
Voxel Pruning originated as a method to compress Neural Radiance Fields (NeRFs) and other volumetric representations. [S1] introduced importance-based voxel pruning to compress volumetric radiance fields to 1 MB. [S2] applied adaptive pruning to NeRFusion for large-scale scene reconstruction. The technique has since been adapted for various representations, including 3D Gaussians [S1], ellipsoids [S3, unofficial], and hybrid mesh-volume representations [S5, unofficial].

## Sources
[S1] Compressing Volumetric Radiance Fields to 1 MB, https://doi.org/10.1109/cvpr52729.2023.00411, fetched 2026-10-26
[S2] NeRFusion: Fusing Radiance Fields for Large-Scale Scene Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00537, fetched 2026-10-26
[S3] ESVR: 3D Ellipsoid-based Sparse Volume Rendering via Structure-aware Primitive Learning and Per-primitive Ray Sampling, https://arxiv.org/abs/2608.05564v1, fetched 2026-10-26 (unofficial)
[S4] Visualization of AMR Volume Data for Development of Extended Reality Realistic Content, https://doi.org/10.15701/kcgs.2023.29.3.105, fetched 2026-10-26
[S5] Voxel-Mesh Hybrid Representation for Real-Time View Synthesis, https://doi.org/10.48550/arxiv.2403.06505, fetched 2026-10-26 (unofficial)

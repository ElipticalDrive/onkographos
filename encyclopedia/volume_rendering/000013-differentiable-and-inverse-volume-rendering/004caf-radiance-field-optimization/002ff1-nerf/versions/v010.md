# NeRF++


## Overview
NeRF++ generates novel views for unbounded, large-scale scenes by partitioning the 3D volume into a foreground region (inside a unit sphere) and a background region (outside the sphere), training two separate Neural Radiance Field (NeRF) models for each [S1, S14, S15]. It solves the problem that standard NeRF assumes the entire scene fits within a fixed bounding box, which fails for 360-degree or unbounded captures where the background extends to infinity [S1][S6, unofficial][S14]. Unlike its parent [Radiance-field optimization](44-radiance-field-optimization.md) which typically models a single bounded volume, NeRF++ explicitly decouples the geometry and appearance of the foreground and background, using radial inversion to map the infinite exterior into a bounded domain for the background MLP [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ RGB images $\{I_i\}_{i=1}^N$ with known camera poses and intrinsics (assumed identical across images) [S1][S9, unofficial].
*   **Outputs:** Two NeRF models ($F_{fg}$ for foreground, $F_{bg}$ for background) and synthesized novel view images [S1].

**Data Structures:**
1.  **Foreground NeRF ($F_{fg}$):** A Multi-Layer Perceptron (MLP) mapping 3D position $\mathbf{x} \in \mathbb{R}^3$ and viewing direction $\mathbf{d} \in S^2$ to volume density $\sigma$ and color $\mathbf{c}$ [S3, S7].
2.  **Background NeRF ($F_{bg}$):** An MLP mapping a remapped 3D position $\mathbf{x}'$ and viewing direction $\mathbf{d}$ to volume density $\sigma$ and color $\mathbf{c}$ [S1][S2, unofficial].
3.  **Camera Parameters:** Intrinsics defined by focal length $f$ and principal points fixed at image center $(W/2, H/2)$ [S9, unofficial]. Poses defined by rotation matrix $R \in SO(3)$ and translation vector $t \in \mathbb{R}^3$ [S9, unofficial].

**Method Steps:**

1.  **Scene Partitioning:** Define a unit sphere centered at the origin. Points $\mathbf{x}$ with $\|\mathbf{x}\| < 1$ are considered foreground; points with $\|\mathbf{x}\| \ge 1$ are background [S1, S14].
2.  **Background Parameterization (Radial Inversion):** To handle the unbounded background, points outside the unit sphere are mapped into the unit sphere using radial inversion [S1][S2, unofficial]. For a point $\mathbf{x}$ with $\|\mathbf{x}\| \ge 1$, the remapped coordinate $\mathbf{x}'$ is:
    $$ \mathbf{x}' = \frac{\mathbf{x}}{\|\mathbf{x}\|} $$
    Some implementations use contracting functions like $\mathbf{x}' = \mathbf{x} / \|\mathbf{x}\|^2$ or append an inverse radius dimension to preserve depth ordering [S2, unofficial][S21]. The background MLP $F_{bg}$ is queried with $\mathbf{x}'$ instead of $\mathbf{x}$ [S2, unofficial].
3.  **Ray Sampling:** For each pixel in each training image, cast a ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ [S3]. Sample $N$ points along the ray within the near ($t_n$) and far ($t_f$) bounds [S7].
4.  **Neural Query:**
    *   For foreground points $\mathbf{x}_i$ ($\|\mathbf{x}_i\| < 1$), query $F_{fg}(\mathbf{x}_i, \mathbf{d}) \rightarrow (\sigma_i, \mathbf{c}_i)$ [S3, S7].
    *   For background points $\mathbf{x}_i$ ($\|\mathbf{x}_i\| \ge 1$), compute $\mathbf{x}_i' = \mathbf{x}_i / \|\mathbf{x}_i\|$ and query $F_{bg}(\mathbf{x}_i', \mathbf{d}) \rightarrow (\sigma_i, \mathbf{c}_i)$ [S1][S2, unofficial].
5.  **Volume Rendering:** Compute the color $\hat{C}(\mathbf{r})$ for the ray by integrating density and color from near to far, handling the transition at the sphere boundary [S1, S15]. The integral is split into two parts: inside the sphere ($t \in [t_n, t']$) and outside ($t \in [t', t_f]$), where $t'$ is the intersection of the ray with the unit sphere [S15].
    $$ \hat{C}(\mathbf{r}) = \int_{t_n}^{t'} T(t) \sigma_{fg}(\mathbf{r}(t)) \mathbf{c}_{fg}(\mathbf{r}(t), \mathbf{d}) dt + \int_{t'}^{t_f} T(t) \sigma_{bg}(\mathbf{r}(t)) \mathbf{c}_{bg}(\mathbf{r}(t), \mathbf{d}) dt $$
    Discretized form for sample $i$:
    $$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i $$
    where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is the accumulated transmittance, $\delta_i$ is the distance between samples, and $\sigma_i, \mathbf{c}_i$ are obtained from the appropriate MLP based on the sample's location [S3, S10].
6.  **Training:** Minimize the photometric loss between the rendered image $\hat{I}$ and the ground truth image $I$ [S11].
    $$ \mathcal{L} = \sum_{\mathbf{r} \in \mathcal{R}} \| \hat{C}(\mathbf{r}) - C(\mathbf{r}) \|_2^2 $$
    where $\mathcal{R}$ is the set of rays in the batch [S3].

**Parameters:**
*   $N$: Number of samples per ray. Typical value: 128 [S11].
*   Hierarchical Sampling: Uses coarse and fine networks. Typical values: $L_x=10$ (coarse samples), $L_d=4$ (fine samples) [S11].
*   MLP Architecture: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundary Artifacts:** Discontinuities may occur at the sphere boundary if the density and color fields are not smooth across the transition [S14].
*   **Invalid Sampling:** The spherical encapsulation can create many invalid sampling points on the ground plane if the scene is not centered or if the sphere radius is poorly chosen [S14].
*   **Precision:** Radial inversion compresses distant details, potentially losing high-frequency information in the background [S2, unofficial].

**Pseudocode:**
```python
def render_ray_split(o, d, t_n, t_f, fg_mlp, bg_mlp, N_samples):
    # 1. Find sphere intersection
    a = dot(d, d)
    b = 2.0 * dot(o, d)
    c = dot(o, o) - 1.0
    disc = b*b - 4*a*c
    if disc < 0:
        t_sphere = t_f  # Ray misses sphere or stays entirely inside/outside
    else:
        t1 = (-b - sqrt(disc)) / (2*a)
        t2 = (-b + sqrt(disc)) / (2*a)
        t_sphere = max(t1, t2) if t2 > t_n else t_f  # Use closest valid intersection
    
    # 2. Sample points
    t_vals = linspace(t_n, t_f, N_samples + 1)
    t_vals = t_vals[:-1] + uniform(0, 1) / N_samples  # Uniform random sampling
    points = o + t_vals[:, None] * d
    
    # 3. Query MLPs & Accumulate
    T = 1.0
    C = zeros(3)
    for i in range(N_samples):
        x = points[i]
        dist = norm(x)
        
        if dist < 1.0:
            sigma, c = fg_mlp(x, d)
        else:
            x_prime = x / dist  # Radial inversion
            sigma, c = bg_mlp(x_prime, d)
            
        delta = t_vals[i+1] - t_vals[i] if i < N_samples - 1 else t_f - t_vals[i]
        alpha = 1.0 - exp(-sigma * delta)
        weight = T * alpha
        C += weight * c
        T *= (1.0 - alpha)
        
        if T < 1e-4:  # Early exit if ray is fully opaque
            break
            
    return C
```

## Subtopics

### [DoubleNeRF](7391-doublenerf.md)
DoubleNeRF represents a dynamic scene as a superposition of two or more static NeRF models, separating a static background from a moving foreground object. It differs from NeRF++ by separating scenes based on semantic content (background vs. dynamic object) rather than a spherical spatial boundary, and avoids the spherical parameterization entirely. It is chosen when the scene contains distinct moving objects with static shapes against a static background. Link: [DoubleNeRF](7391-doublenerf.md).

### [Background Parameterization and Inversion](19064-background-parameterization-and-inversion.md)
This family of methods enables NeRF to render unbounded scenes by mapping points outside a bounded volume into its interior, avoiding parameterization failure. It sets itself apart from NeRF++ by providing specific mathematical mappings (e.g., Mip-NeRF 360's contraction) for the outer volume, often integrated into a single unified field rather than two separate MLPs. Link: [Background Parameterization and Inversion](19064-background-parameterization-and-inversion.md).

### Density-Guided Scene Representation
A method constructing an explicit 3D geometric space from density points, using rasterization to represent density in 2D, alleviating pressure on the radiance field [S19]. It predicts density points from rays and fuses them into a global scene, differing from NeRF++'s implicit MLP approach for background [S19]. Link: [Density-Guided Scene Representation](#density-guided-scene-representation).

### Near and Far Decoding MLPs
Uses two rendering MLPs ($D_{fg}$ for near, $D_{bg}$ for far) conditioned on the distance of the 3D point from the origin, similar to NeRF++'s spatial split [S21]. It defines a coordinate remapping function to contract points outside the unit sphere and queries a tri-planar representation for uncontracted coordinates, offering a hybrid explicit-implicit approach [S21]. Link: [Near and Far Decoding MLPs](#near-and-far-decoding-mlps).

## Operating characteristics
*   **Time Complexity:** Training time is roughly double that of standard NeRF due to two MLPs, though rendering can be optimized by skipping background queries if occluded [S1][S9, unofficial].
*   **Memory Complexity:** Memory usage is approximately double that of a single NeRF model, storing weights for both foreground and background MLPs [S9, unofficial].
*   **Performance:** Improves view synthesis fidelity for 360-degree unbounded scenes compared to standard NeRF, which blurs or fails to render distant backgrounds [S5, S14].
*   **Strengths:** Handles large-scale, unbounded scenes effectively; separates foreground detail from background context [S1, S14].
*   **Limitations:** Requires careful initialization of the sphere radius; may introduce artifacts at the sphere boundary; assumes the foreground is contained within the sphere [S1, S14].
*   **When to use:** Unbounded scenes (e.g., outdoor environments, 360-degree captures) where the background extends beyond a reasonable bounding box [S1, S5].
*   **When not to use:** Bounded indoor scenes where a single NeRF suffices; scenes with significant transient objects that do not fit the static foreground/background split [S1, S16].

## Background
NeRF++ was introduced by Zhang et al. in October 2020 [S1]. It was developed to address the limitations of the original NeRF (Mildenhall et al., 2020) in handling unbounded scenes, where the assumption of a bounded volume leads to poor rendering of distant backgrounds [S1, S14]. The method builds on the concept of decomposing the scene into manageable parts, a strategy later refined by methods like Mip-NeRF 360 and NeRF-W [S5][S6, unofficial]. It is widely used in novel view synthesis for large-scale environments and 360-degree captures [S5, S14].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S3] F2Plenoxels: fast voxel radiance fields without neural networks for few-shot view synthesis, https://doi.org/10.1007/s44443-026-00491-2, fetched 2026-10-26
[S4] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S5] NeRF-QA: Neural Radiance Fields Quality Assessment Database, https://doi.org/10.1109/qomex58391.2023.10178625, fetched 2026-10-26
[S6] Neural Volume Rendering: NeRF And Beyond, https://arxiv.org/abs/2101.05204v2, fetched 2026-10-26 (unofficial)
[S7] Improving Robustness for Joint Optimization of Camera Pose and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.1609/aaai.v38i2.27859, fetched 2026-10-26
[S8] VaxNeRF: Revisiting the Classic for Voxel-Accelerated Neural Radiance Field, https://doi.org/10.48550/arxiv.2111.13112, fetched 2026-10-26 (unofficial)
[S9] NeRF--: Neural Radiance Fields Without Known Camera Parameters, https://doi.org/10.48550/arxiv.2102.07064, fetched 2026-10-26 (unofficial)
[S10] SqueezeNeRF: Further factorized FastNeRF for memory-efficient inference, https://doi.org/10.1109/cvprw56347.2022.00307, fetched 2026-10-26
[S11] MZEN: Multi-zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses, https://link.springer.com/article/10.1007/s10994-026-07114-x, fetched 2026-10-26
[S12] Geometric implicit neural representations for signed distance functions, https://doi.org/10.1016/j.cag.2024.104085, fetched 2026-10-26
[S13] A field guide to rendering: from triangles to Gaussians, https://www.4rknova.com/blog/2026/07/19/a-field-guide-to-rendering, fetched 2026-10-27 (unofficial)
[S14] Advancement in Neural Radiance Fields Propulsion for SLAM: A Novel Upgrade, https://www.atlantis-press.com/proceedings/icaic-24/126003439, fetched 2026-10-28
[S15] Digging into Depth Priors for Outdoor Neural Radiance Fields, https://doi.org/10.1145/3581783.3612306, fetched 2026-10-30
[S16] Drone-NeRF: Efficient NeRF based 3D scene reconstruction for large-scale drone survey, https://doi.org/10.1016/j.imavis.2024.104920, fetched 2026-10-30
[S17] 什么是3D 重建？ | NVIDIA 术语表, https://www.nvidia.cn/glossary/3d-reconstruction/, fetched 2026-10-30
[S18] NeRF的基础及后续扩展, https://pengsida.net/files/NeRF_Tutorial.pdf, fetched 2026-10-30 (unofficial)
[S19] DGNR: Density-Guided Neural Point Rendering of Large Driving Scenes, https://doi.org/10.1109/tase.2024.3410891, fetched 2026-10-27
[S20] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S21] NeO 360: Neural Fields for Sparse View Synthesis of Outdoor Scenes, https://doi.org/10.1109/iccv51070.2023.00843, fetched 2026-10-26
[S22] Neural Articulated Radiance Field, https://doi.org/10.1109/iccv48922.2021.00571, fetched 2026-10-26

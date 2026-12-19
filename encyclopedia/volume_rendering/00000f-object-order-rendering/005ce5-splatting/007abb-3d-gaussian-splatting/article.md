# 3D Gaussian Splatting

Also called: 3DGS, three-dimensional Gaussian Splatting

## Overview
3D Gaussian Splatting (3DGS) is an explicit scene representation method for novel view synthesis that models a scene as a collection of anisotropic 3D Gaussian primitives, each parameterized by position, covariance, opacity, and view-dependent color [S1, S5, S8]. It solves the computational bottleneck of implicit neural radiance fields (NeRFs) by replacing volumetric ray marching with a differentiable, tile-based rasterization pipeline, enabling real-time rendering speeds while maintaining high photorealistic quality [S1, S6, S8]. Unlike NeRFs, which require iterative per-pixel queries, 3DGS projects 3D Gaussians to 2D screen-space ellipses and composites them via alpha blending, bypassing empty space queries and leveraging GPU hardware acceleration [S1, S8, S28].

## How it works
**Inputs:** A set of posed input images $\{I_i\}$ with known camera intrinsics $K$ and extrinsics (world-to-camera matrices $W$) [S1]. Optionally, a sparse point cloud from Structure-from-Motion (SfM) for initialization [S1][S77, unofficial].
**Outputs:** A rendered image $I_{render}$ and a set of optimized 3D Gaussian parameters $\{G_i\}$ for the scene [S1, S5].

**Data Structures:**
The scene is represented by a list of $N$ 3D Gaussians [S1]. Each Gaussian $i$ is defined by:
*   **Position:** $\boldsymbol{\mu}_i \in \mathbb{R}^3$ [S1].
*   **Covariance:** $\boldsymbol{\Sigma}_i \in \mathbb{R}^{3 \times 3}$, a positive-definite matrix describing shape and orientation [S1]. It is parameterized by a scale vector $\mathbf{s}_i \in \mathbb{R}^3$ and a rotation quaternion $\mathbf{q}_i \in \mathbb{R}^4$ (normalized) such that $\boldsymbol{\Sigma}_i = \mathbf{R}(\mathbf{q}_i) \mathbf{S}(\mathbf{s}_i) \mathbf{S}(\mathbf{s}_i)^T \mathbf{R}(\mathbf{q}_i)^T$, where $\mathbf{R}$ is the rotation matrix and $\mathbf{S}$ is the diagonal scaling matrix [S3, S46, unofficial].
*   **Opacity:** $\alpha_i \in [0, 1]$ [S1].
*   **Color:** Represented by spherical harmonics (SH) coefficients $\mathbf{c}_{i, lm}$ for degree $L$, allowing view-dependent color $\mathbf{c}_i(v)$ based on viewing direction $v$ [S1, S5, S8].

**Rendering Pipeline:**

1.  **Initialization:** Initialize $N$ Gaussians using a sparse SfM point cloud [S1, S74]. Set $\boldsymbol{\mu}_i$ to the point coordinates [S1]. Initialize color $\mathbf{c}_i$ from the average or median pixel color of visible images [S75, unofficial]. Initialize scale and rotation [G]. Initialize opacity $\alpha_i$ to a small value [S1].
2.  **Frustum Culling:** For a given camera pose, discard Gaussians whose bounding boxes do not intersect the camera frustum [S8, S65].
3.  **3D-to-2D Projection (Splatting):**
    *   Transform the 3D Gaussian mean $\boldsymbol{\mu}_i$ and covariance $\boldsymbol{\Sigma}_i$ into camera coordinates using the world-to-camera matrix $W$:
        $$ \boldsymbol{\mu}'_i = W \boldsymbol{\mu}_i, \quad \boldsymbol{\Sigma}'_{3D} = W \boldsymbol{\Sigma}_i W^T $$
        [S1, S8].
    *   Project to 2D screen space using a local affine approximation of the perspective projection [S1]. Let $J$ be the $2 \times 3$ Jacobian of the projective transformation $P_K$ evaluated at $\boldsymbol{\mu}'_i$:
        $$ \boldsymbol{\Sigma}'_{2D} = J \boldsymbol{\Sigma}'_{3D} J^T $$
        [S1, S8]. The 2D mean is $\boldsymbol{\mu}'_{2D} = P_K(\boldsymbol{\mu}'_i)$ [S1].
    *   Compute the 2D Gaussian response (unnormalized density) at pixel $\mathbf{x}$:
        $$ \tilde{\mathcal{G}}_i(\mathbf{x}) = \exp\left(-\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu}'_{2D})^T (\boldsymbol{\Sigma}'_{2D})^{-1} (\mathbf{x} - \boldsymbol{\mu}'_{2D})\right) $$
        [S1].
4.  **Tile-Based Sorting:**
    *   Divide the image into non-overlapping tiles (typically $16 \times 16$ pixels) [S8, S52].
    *   Assign each Gaussian to the tiles it intersects based on its 2D footprint [S8, S65].
    *   Sort the Gaussians within each tile by depth ($z$-coordinate in camera space) from front to back using a GPU-optimized radix sort [S8, S33][S77, unofficial].
5.  **Alpha Compositing (Rasterization):**
    *   For each pixel in a tile, iterate over the sorted Gaussians overlapping that pixel [S7].
    *   Compute the adjusted opacity $\alpha'_i$ for the $i$-th Gaussian at pixel $\mathbf{x}$:
        $$ \alpha'_i = \alpha_i \tilde{\mathcal{G}}_i(\mathbf{x}) $$
        [S3, unofficial][S7, S8].
    *   Accumulate color $C$ and transmittance $T$ from front to back:
        $$ C = \sum_{i=1}^{N_{tile}} \alpha'_i \mathbf{c}_i(v) \prod_{j=1}^{i-1} (1 - \alpha'_j) $$
        [S1][S3, unofficial][S7, S34]. Here $\mathbf{c}_i(v)$ is the view-dependent color evaluated from SH coefficients [S5, S8].

**Optimization (Training):**
*   **Loss Function:** Minimize the difference between rendered image $I_{rend}$ and ground truth $I_{gt}$ using a weighted combination of L1 loss and D-SSIM loss:
    $$ \mathcal{L} = (1 - \lambda) \mathcal{L}_{L1} + \lambda \mathcal{L}_{D-SSIM} $$
    [S5, S23].
*   **Adaptive Density Control:** Periodically (e.g., every 100 iterations) modify the Gaussian set to match scene complexity [S1][S25, S44, unofficial]:
    1.  **Clone:** For Gaussians with large position gradients and small scale, clone the Gaussian to increase density in under-reconstructed areas [S44, unofficial].
    2.  **Split:** For Gaussians with large position gradients and large scale, split the Gaussian into two smaller Gaussians (sampled from the original distribution) to refine detail [S44, unofficial].
    3.  **Prune:** Remove Gaussians with opacity below a threshold $\tau$ or those that are excessively large in screen space [S44, unofficial][S16].
    4.  **Opacity Reset:** Periodically reset opacities to a small value to prune redundant Gaussians that have converged [S44, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_3dgs(gaussians, camera, image_size):
    """
    Render a single view using 3D Gaussian Splatting.
    gaussians: dict with keys 'mu' (N,3), 'alpha' (N,), 'sh_coeffs' (N, C), 'scale' (N,3), 'rot' (N,4)
    camera: dict with keys 'W' (4,4), 'K' (3,3), 'width', 'height'
    image_size: (width, height)
    """
    N = len(gaussians['mu'])
    width, height = image_size
    tile_size = 16
    num_tiles_x = (width + tile_size - 1) // tile_size
    
    # 1. Transform to camera space
    mu_cam = gaussians['mu'] @ camera['W'][:3, :3].T + camera['W'][:3, 3]
    cov_cam = apply_cov_transform(gaussians['cov_3d'], camera['W'])
    
    # 2. Project to 2D screen space
    J = compute_projection_jacobian(mu_cam, camera['K'])
    cov_2d = apply_jacobian_to_cov(cov_cam, J)
    mu_2d = project_to_screen(mu_cam, camera['K'])
    
    # 3. Tile assignment and sorting
    tile_gaussians = {}
    for i in range(N):
        if is_in_frustum(mu_cam[i], camera['W'], image_size):
            tiles = get_intersecting_tiles(mu_2d[i], cov_2d[i], tile_size, image_size)
            for t in tiles:
                if t not in tile_gaussians:
                    tile_gaussians[t] = []
                tile_gaussians[t].append((i, mu_cam[i, 2]))
    
    for t in tile_gaussians:
        tile_gaussians[t].sort(key=lambda x: x[1])
        
    # 4. Rasterization
    color_image = zeros((height, width, 3))
    
    for t, g_list in tile_gaussians.items():
        ty, tx = divmod(t, num_tiles_x)
        y_start, y_end = ty * tile_size, min((ty + 1) * tile_size, height)
        x_start, x_end = tx * tile_size, min((tx + 1) * tile_size, width)
        
        tile_color = zeros((y_end - y_start, x_end - x_start, 3))
        tile_trans = ones((y_end - y_start, x_end - x_start))
        
        for g_idx, depth in g_list:
            mu_2d_g = mu_2d[g_idx]
            cov_2d_g = cov_2d[g_idx]
            alpha_g = gaussians['alpha'][g_idx]
            sh_g = gaussians['sh_coeffs'][g_idx]
            
            radius = compute_2d_radius(cov_2d_g)
            tile_y, tile_x = mu_2d_g[1], mu_2d_g[0]
            
            for y in range(max(0, int(tile_y - radius)), min(height, int(tile_y + radius))):
                for x in range(max(0, int(tile_x - radius)), min(width, int(tile_x + radius))):
                    if not (y_start <= y < y_end and x_start <= x < x_end):
                        continue
                        
                    ly, lx = y - y_start, x - x_start
                    p = array([x, y])
                    dist_sq = mahalanobis_distance(p, mu_2d_g, cov_2d_g)
                    alpha_prime = alpha_g * exp(-0.5 * dist_sq)
                    
                    v = compute_view_direction(camera, p)
                    c_g = evaluate_sh(sh_g, v)
                    
                    T_old = tile_trans[ly, lx]
                    if T_old < 1e-4:
                        continue
                    
                    C_old = tile_color[ly, lx]
                    tile_color[ly, lx] = C_old + c_g * alpha_prime * T_old
                    tile_trans[ly, lx] = T_old * (1 - alpha_prime)
                    
        for y in range(y_start, y_end):
            for x in range(x_start, x_end):
                ly, lx = y - y_start, x - x_start
                color_image[y, x] = tile_color[ly, lx]
                
    return color_image

def apply_cov_transform(cov, W):
    R = W[:3, :3]
    return R @ cov @ R.T

def compute_projection_jacobian(mu_cam, K):
    x, y, z = mu_cam
    fx, fy = K[0, 0], K[1, 1]
    J = zeros((2, 3))
    J[0, 0] = fx / z
    J[0, 2] = -fx * x / (z * z)
    J[1, 1] = fy / z
    J[1, 2] = -fy * y / (z * z)
    return J

def apply_jacobian_to_cov(cov_cam, J):
    return J @ cov_cam @ J.T

def project_to_screen(mu_cam, K):
    x, y, z = mu_cam
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    return array([fx * x / z + cx, fy * y / z + cy])

def is_in_frustum(mu_cam, W, image_size):
    return mu_cam[2] > 0.1 and mu_cam[0]**2 + mu_cam[1]**2 < (mu_cam[2]**2 * 4)

def get_intersecting_tiles(mu_2d, cov_2d, tile_size, image_size):
    radius = compute_2d_radius(cov_2d)
    x, y = mu_2d
    tiles = set()
    for dy in range(-int(radius/tile_size)-1, int(radius/tile_size)+2):
        for dx in range(-int(radius/tile_size)-1, int(radius/tile_size)+2):
            tx = int((x + dx * tile_size) / tile_size)
            ty = int((y + dy * tile_size) / tile_size)
            if 0 <= tx < (image_size[0]+tile_size-1)//tile_size and 0 <= ty < (image_size[1]+tile_size-1)//tile_size:
                tiles.add(ty * ((image_size[0]+tile_size-1)//tile_size) + tx)
    return list(tiles)

def compute_2d_radius(cov_2d):
    return 2.0 * sqrt(max(eigvals(cov_2d)))

def mahalanobis_distance(p, mu, cov):
    diff = p - mu
    return diff @ inv(cov) @ diff

def compute_view_direction(camera, p):
    return array([0.0, 0.0, -1.0])

def evaluate_sh(coeffs, v):
    return clamp(0.5 + coeffs[0] * 0.282, 0.0, 1.0)

def zeros(shape):
    if len(shape) == 1:
        return [0.0] * shape[0]
    return [[0.0]*shape[1] for _ in range(shape[0])]

def ones(shape):
    if len(shape) == 1:
        return [1.0] * shape[0]
    return [[1.0]*shape[1] for _ in range(shape[0])]

def array(lst):
    return lst

def exp(x):
    import math
    return math.exp(x)

def sqrt(x):
    import math
    return math.sqrt(x)

def inv(m):
    import numpy as np
    return np.linalg.inv(m)

def eigvals(m):
    import numpy as np
    return np.linalg.eigvals(m)

def clamp(x, min_val, max_val):
    return max(min_val, min(max_val, x))

def divmod(a, b):
    return a // b, a % b
```

## Subtopics

### [Normalized 3D Gaussian Function](1064-normalized-3d-gaussian-function.md)
Models extinction coefficient with a weight parameter $w$ controlling integrated capacity, separating shape normalization from intensity scaling.

### [Gaussian in the Wild (GS-W)](1386-gaussian-in-the-wild-gs-w.md)
Separates intrinsic material properties from dynamic environmental factors (illumination/weather) per Gaussian, avoiding global latent embeddings to capture local high-frequency changes.

### [3DGUT](1474-3dgut.md)
Uses an unscented transform for affine approximation of projection, evaluating Gaussian response in 3D along camera rays for per-pixel shading.

### [Gaussian Avatar Reconstruction](1575-gaussian-avatar-reconstruction.md)
Binds 3D Gaussians to parametric body/face models (SMPL/FLAME) for animatable avatars, enforcing anatomical plausibility through rig-driven deformation.

### [Transformer-based Reconstruction](1794-transformer-based-reconstruction.md)
Maps 2D images directly to 3D Gaussian primitives via a feed-forward neural network, eliminating iterative per-scene optimization [G].

### [3D Gaussian Ellipsoid Rendering](1869-3d-gaussian-ellipsoid-rendering.md)
Uses ray tracing instead of rasterization to compute volume density distributions, solving occlusion ambiguity in overlapping objects.

### [3D Gaussian Splatting MVP](3410-3d-gaussian-splatting-mvp.md)
A pure-PyTorch implementation using standard loops and alpha blending, serving as a teaching reference for the underlying mathematics.

### [Ghost Ellipsoids for Chunked Training](3559-ghost-ellipsoids-for-chunked-training.md)
Includes ellipsoids from neighboring chunks in loss computation without updating parameters to resolve boundary artifacts in chunked training.

### [Substitutive LOD with K-wise Moment-Matched Merging](4801-substitutive-lod-with-k-wise-moment-matched-merging.md)
Reduces Gaussian count by merging $K$ splats into a single representative Gaussian using moment matching, enabling runtime LOD selection.

### [Dynamic 3D Gaussian Splatting](5703-dynamic-3d-gaussian-splatting.md)
Assigns time-varying position and rotation to Gaussians, enforcing physical plausibility through local-rigid and ARAP constraints.

### [SAGA](6154-saga.md)
A 2D promptable segmentation method lifted to 3D, leveraging SAM to guide 3D Gaussian assignment.

### [Stochastic Gaussian Splatting](6599-stochastic-gaussian-splatting.md)
Replaces deterministic rasterization with probabilistic sampling (Bayesian SGS or Gaussian Point Splatting) to enable uncertainty estimation or render hundreds of millions of Gaussians without sorting.

### [Quantile Rendering](7396-quantile-rendering.md)
A sparse, transmittance-guided sampling strategy for high-dimensional feature maps, reducing complexity from $O(N C)$ to $O(N + K C)$.

### [Taming 3DGS](8058-taming-3dgs.md)
Imposes an explicit cap on the total number of Gaussians to enable high-quality rendering on consumer-grade GPUs by formulating optimization as a mixed-integer problem.

### [3D Convex Splatting](8758-3d-convex-splatting.md)
Replaces Gaussians with smooth convex shapes (polyhedra) to better model flat surfaces and sharp edges.

### [Projection Geometry and Coordinate Systems](9313-projection-geometry-and-coordinate-systems.md)
Defines the mapping from 3D to 2D, including local affine approximation and tangent plane projection [G].

### [Feed-forward 3D Gaussian Splatting](9932-feed-forward-3d-gaussian-splatting.md)
Predicts Gaussian parameters directly via a neural network (e.g., Transformer) for real-time reconstruction from sparse views.

### [Point-Based Ray Tracing for Visibility](10934-point-based-ray-tracing-for-visibility.md)
Uses a BVH of Gaussian proxies to evaluate transmittance along light directions, decoupling visibility from screen-space projection.

### [Primitive Representation](11838-primitive-representation.md)
Defines the 3D Gaussian ellipsoid as the base density function, allowing closed-form integration and fast affine projection [G].

### [Shading and Lighting Models](11924-shading-and-lighting-models.md)
Introduces physically based shading, deferred material buffers, and explicit light-space shadowing, decoupling geometry from material learning [G].

### [3DGS Radiance Caching](12851-3dgs-radiance-caching.md)
Uses 3DGS primitives to store and query cached radiance values for variance reduction in path tracing.

### [Ray-Splat Intersection Algorithms](13401-ray-splat-intersection-algorithms.md)
Evaluates Gaussian contribution by intersecting rays directly with primitives, enabling exact handling of semi-transparency [G].

### [Application-Specific Extensions](13465-application-specific-extensions.md)
Modifies the pipeline for physical property rendering, geometry extraction, and advanced lighting effects [G].

### [Rasterization Pipeline Optimization](15109-rasterization-pipeline-optimization.md)
Optimizes the pipeline with precise intersection checks, row-constant hoisting, and hardware offloading [G].

### [Semantic and Structural Extensions](17384-semantic-and-structural-extensions.md)
Attaches high-dimensional semantic/feature vectors to Gaussians for simultaneous photometric and semantic rasterization [G].

### [Optimization and Training](17385-optimization-and-training.md)
Iteratively adjusts Gaussian parameters using gradient descent and adaptive density control (clone, split, prune).

## Operating characteristics
**Time Complexity:** Rendering time scales linearly with the number of Gaussians $N$, practically bounded by the number of Gaussians per tile and pixel. Sorting is $O(N \log N)$ or $O(N)$ with radix sort [S8, S33]. Training involves iterative optimization, typically requiring thousands of iterations [S23].
**Memory Complexity:** Memory usage scales with the number of Gaussians $N$, which can reach millions, requiring significant VRAM compared to implicit representations [S6].
**Performance:** Enables real-time rendering (30+ FPS) on modern GPUs [S1, S6][S77, unofficial]. Training is significantly faster than NeRFs due to differentiable rasterization instead of ray marching [S2][S3, S4, unofficial].
**Strengths:** High visual fidelity, real-time rendering speed, explicit representation allows for easy editing and integration with graphics pipelines [S1, S6, S8, S28].
**Limitations:** Large storage requirements for the Gaussian set; approximations in projection and sorting can cause artifacts (e.g., popping) in dynamic scenes or with large Gaussians [S2, S24].

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1, S2, S5, S8]. It builds upon EWA (Elliptical Weighted Average) splatting [S2][S4, unofficial] and point-based rendering techniques [S2]. The method was developed to address the computational inefficiencies of NeRFs, which rely on volumetric ray marching and implicit neural representations [S1, S6][S44, unofficial]. By using explicit 3D Gaussians and a differentiable rasterization pipeline, 3DGS achieves a balance between the quality of neural rendering and the speed of traditional graphics [S8, S28].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] Does 3D Gaussian Splatting Need Accurate Volumetric Rendering?, https://doi.org/10.1111/cgf.70032, fetched 2026-10-26
[S3] SparSplat: Fast Multi-View Reconstruction with Generalizable 2D Gaussian Splatting, https://doi.org/10.48550/arXiv.2505.02175, fetched 2026-10-26 (unofficial)
[S4] Advanced illumination and view-selection techniques for volume rendering and its application to medical imaging, http://hdl.handle.net/10803/371154, fetched 2026-10-27 (unofficial)
[S5] Data-driven volumetric reconstruction for optically measured sound field using physics-constrained 3D Gaussian splatting., https://doi.org/10.1121/10.0039344, fetched 2026-10-26
[S6] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S7] Text-to-3D using Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.02022, fetched 2026-10-26
[S8] A Survey on 3D Gaussian Splatting, https://doi.org/10.1145/3807511, fetched 2026-10-27
[S9] Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians, https://doi.org/10.1007/978-3-031-72980-5_10, fetched 2026-10-26
[S10] Splat Regression Models, https://doi.org/10.48550/arxiv.2511.14042, fetched 2026-10-26 (unofficial)
[S11] Improving Gaussian Splatting with Localized Points Management, https://doi.org/10.1109/cvpr52734.2025.02021, fetched 2026-10-26
[S12] 3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52733.2024.01954, fetched 2026-11-01
[S13] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S14] HUGS: Human Gaussian Splats, https://doi.org/10.1109/cvpr52733.2024.00055, fetched 2026-10-26
[S15] Planar Gaussian Splatting, https://doi.org/10.1109/wacv61041.2025.00863, fetched 2026-10-26
[S16] NegGS: Negative Gaussian Splatting, https://doi.org/10.1016/j.ins.2025.121912, fetched 2026-10-26
[S17] SpotLessSplats: Ignoring Distractors in 3D Gaussian Splatting, https://doi.org/10.1145/3727143, fetched 2026-10-27
[S18] Human Gaussian Splatting: Real-Time Rendering of Animatable Avatars, https://doi.org/10.1109/cvpr52733.2024.00081, fetched 2026-10-26
[S19] TemporalGS: Training-Free Plug-and-Play Acceleration for 3D Gaussian Splatting Rendering via Temporal Priors, https://doi.org/10.48550/arxiv.2607.03390, fetched 2026-10-26 (unofficial)
[S20] Tsplat – Run Gaussian splatting in your terminal, https://github.com/darshanmakwana412/tsplat, fetched 2026-10-26 (unofficial)
[S21] RT-Splatting: Joint Reflection-Transmission Modeling with Gaussian Splatting, https://github.com/WoojunePark/splat_papers/issues/71, fetched 2026-10-27 (unofficial)
[S22] Photometric Stereo Using Gaussian Splatting And Inverse Rendering, https://hal.science/hal-05553367v1, fetched 2026-10-26
[S23] Gaussian Frosting: Editable Complex Radiance Fields with Real-Time Rendering, https://doi.org/10.1007/978-3-031-73650-6_24, fetched 2026-10-26
[S24] Refining Gaussian Splatting: A Volumetric Densification Approach, https://doi.org/10.24132/CSRN.2025-6, fetched 2026-10-26
[S25] An Architectural Review of the 3D Gaussian Splatting Rendering Pipeline, https://doi.org/10.5281/zenodo.21739653, fetched 2026-10-26 (unofficial)
[S26] Quantile Rendering: Efficiently Embedding High-dimensional Feature on 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2512.20927, fetched 2026-10-26 (unofficial)
[S27] ADVANCEMENTS IN RADIANCE FIELD TECHNIQUES FOR VOLUMETRIC VIDEO GENERATION: A TECHNICAL OVERVIEW, https://hal.science/hal-05049100v1, fetched 2026-10-26
[S28] Open-World 3D Vision-Language Scene Representation with Gaussian Splatting and Cross-Modal Alignment, https://doi.org/10.66238/jaiec72, fetched 2026-10-26
[S29] 3D Gaussian Splatting | Guest Lecture for "Computer Graphics in the AI Era", https://www.youtube.com/watch?v=MBVmQSA24Yk, fetched 2026-10-27 (unofficial)
[S30] WebSplatter: Enabling Cross-Device Efficient Gaussian Splatting in Web Browsers via WebGPU, https://doi.org/10.48550/arxiv.2602.03207, fetched 2026-10-26 (unofficial)
[S31] XPR: An Extensible Cross-Platform Point-Based Differentiable Renderer, https://doi.org/10.48550/arxiv.2606.11529, fetched 2026-10-26 (unofficial)
[S32] Review of Key Technologies and Application Scenarios of Neural Rendering, https://doi.org/10.54254/2755-2721/2026.36116, fetched 2026-10-26
[S33] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S34] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S35] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
[S36] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S37] 7DGS: Unified Spatial-Temporal-Angular Gaussian Splatting, https://arxiv.org/abs/2503.07946v1, fetched 2026-10-26
[S38] Gaussian-Flow: 4D Reconstruction with Dynamic 3D Gaussian Particle, https://doi.org/10.1109/cvpr52733.2024.01997, fetched 2026-10-26
[S39] Segment Anything in 3D with Radiance Fields, https://doi.org/10.1007/s11263-025-02421-7, fetched 2026-10-26
[S40] Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing, https://doi.org/10.1007/978-3-031-72995-9_5, fetched 2026-10-26
[S41] UltraGauss: Ultrafast Gaussian Reconstruction of 3D Ultrasound Volumes, https://doi.org/10.48550/arXiv.2505.05643, fetched 2026-10-27 (unofficial)
[S42] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S43] RobotFlow-Labs/gsplat-mlx, https://github.com/RobotFlow-Labs/gsplat-mlx, fetched 2026-10-27 (unofficial)
[S44] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S45] thomasantony/splat, https://github.com/thomasantony/splat, fetched 2026-10-27 (unofficial)
[S46] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S47] Work with Gaussian splat layers | ArcGIS Pro documentation, https://doc.esri.com/en/arcgis-pro/latest/help/mapping/layer-properties/work-with-gaussian-splat-layers.html, fetched 2026-10-27
[S48] Introduction to 3D Gaussian Splatting - Hugging Face, https://huggingface.co/blog/gaussian-splatting, fetched 2026-10-27 (unofficial)
[S49] Neural Rendering: Graphics Learned From Images, https://www.ultralytics.com/glossary/neural-rendering, fetched 2026-10-27
[S50] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S51] Gaussian Splatting SLAM, https://arxiv.org/abs/2312.06741, fetched 2026-10-27 (unofficial)
[S52] Gaussian splashing enables direct volumetric rendering underwater, https://doi.org/10.1038/s41598-026-56917-4, fetched 2026-10-27
[S53] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S54] 3D Gaussian Splatting - Paper Explained, Training NeRFStudio, https://learnopencv.com/3d-gaussian-splatting/, fetched 2026-10-28 (unofficial)
[S55] A Mixed-Primitive-based Gaussian Splatting Method for Surface Reconstruction, https://core.ac.uk/works/308836756, fetched 2026-10-30 (unofficial)
[S56] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S57] PDF Lecture 15: Rendering Volumes, Points, and Gaussians, https://gfxcourses.stanford.edu/cs248a/winter25content/media/volumespoints/15_volumespoints.pdf, fetched 2026-10-28 (unofficial)
[S58] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
[S59] Previous Differentiable Rendering Differentiable rendering is a framework that formulates the image synthesis process as a differentiable function of scene parameters, enabling gradient-based optimiza, https://inferensys.com/glossary/neural-radiance-fields-and-spatial-computing/neural-scene-representations/differentiable-rendering, fetched 2026-10-29
[S60] WebGPU Unleashed: A Practical Tutorial, https://shi-yan.github.io/webgpuunleashed/Advanced/gaussian_splatting.html, fetched 2026-10-29 (unofficial)
[S61] What Is a Radiance Field? A Complete Guide, https://radiancefields.com/what-is-a-radiance-field, fetched 2026-10-29 (unofficial)
[S62] On the Error Analysis of 3D Gaussian Splatting and an Optimal Projection Strategy, https://doi.org/10.1007/978-3-031-72643-9_15, fetched 2026-10-29
[S63] From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians, https://doi.org/10.1007/978-3-032-37095-2_4, fetched 2026-10-29
[S64] FreeSplat: Generalizable 3D Gaussian Splatting Towards Free-View Synthesis of Indoor Scenes, https://doi.org/10.48550/arXiv.2405.17958, fetched 2026-10-29
[S65] No Redundancy, No Stall: Lightweight Streaming 3D Gaussian Splatting for Real-time Rendering, https://doi.org/10.1109/iccad66269.2025.11240950, fetched 2026-10-30
[S66] Monte Carlo Energy Aggregation for Mobile 3D Gaussian Splatting, https://doi.org/10.1007/978-3-032-37167-6_17, fetched 2026-10-29
[S67] SparseOIT: Improving Order-Independent Transparency 3DGS via Active Set Method, https://doi.org/10.48550/arXiv.2605.13855, fetched 2026-10-29 (unofficial)
[S68] Mobile-GS: Real-time Gaussian Splatting for Mobile Devices, https://doi.org/10.48550/arXiv.2603.11531, fetched 2026-10-29 (unofficial)
[S69] Prune Wisely, Reconstruct Sharply: Compact 3D Gaussian Splatting via Adaptive Pruning and Difference-of-Gaussian Primitives, https://doi.org/10.48550/arXiv.2602.24136, fetched 2026-10-29 (unofficial)
[S70] Relightable and Dynamic Gaussian Avatar Reconstruction from Monocular Video, https://doi.org/10.1145/3746027.3754851, fetched 2026-11-06
[S71] Differentiable Rendering - 可微渲染：从2D 学习3D, https://www.ultralytics.com/zh/glossary/differentiable-rendering, fetched 2026-10-30
[S72] 什么是3D 重建？ | NVIDIA 术语表, https://www.nvidia.cn/glossary/3d-reconstruction/, fetched 2026-10-30
[S73] 从体渲染到3D Gaussian Splatting：理论与应用, https://www.alphaxiv.org/zh/abs/2510.18101, fetched 2026-10-30 (unofficial)
[S74] Gaussian Splatting - 高斯泼溅：实时3D 渲染, https://www.ultralytics.com/zh/glossary/gaussian-splatting, fetched 2026-10-30
[S75] 众趣分享丨浅谈空间计算技术基础---3D 高斯泼溅, https://www.3dnest.cn/article/1280.html, fetched 2026-10-30 (unofficial)
[S76] Direct Conditional Parameterization for N-Dimensional Splatting, https://arxiv.org/abs/2610.22778, fetched 2026-10-30 (unofficial)
[S77] 3D Gaussian Splatting 徹底解説, https://zenn.dev/tmb0703/articles/e2e7a48bc5bb2c, fetched 2026-10-30 (unofficial)
[S78] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)

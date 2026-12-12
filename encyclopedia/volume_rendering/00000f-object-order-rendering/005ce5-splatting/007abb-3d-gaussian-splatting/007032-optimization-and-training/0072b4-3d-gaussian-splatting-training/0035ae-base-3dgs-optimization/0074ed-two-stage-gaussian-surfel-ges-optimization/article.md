# Two-stage Gaussian-Surfel (GES) Optimization

Also called: 2D-GES optimization, 3D-GES optimization, Gaussian-Surfel Joint Optimization

## Overview
Two-stage Gaussian-Surfel (GES) optimization is a bi-scale training pipeline that first optimizes opaque surfels to establish coarse geometry, then jointly optimizes 2D/3D Gaussians with surfels to enrich appearance and smooth geometry [S1]. It solves the problem of color leakage and order-independent blending artifacts that occur when translucent surfels and 3D Gaussians are optimized simultaneously [S1]. Unlike single-stage approaches where Gaussians dominate image fitting at the expense of surfel coverage, GES first establishes a coarse, opaque surfel backbone, then enriches it with 3D Gaussians for high-frequency details [S1].

## How it works
The method consists of two distinct phases: Surfel Optimization (Stage 1) and Gaussian-Surfel Joint Optimization (Stage 2) [S1].

### Inputs and Outputs
**Inputs:** Training images from $J$ views, camera parameters for each view, and initial surfel primitives [G].
**Outputs:** Optimized surfel primitives (position, opacity, color, normal) and optimized 3D Gaussian primitives (position, covariance, opacity, spherical harmonics) [S1].

### Data Structures
The implementation relies on two sets of primitives [S1]:
1. **Surfels:** Each surfel $i$ stores position $\mathbf{p}_i$, opacity $\alpha_i$, color $c_i$ (RGB or SH coefficients), and normal $\mathbf{n}_i$ [S1].
2. **3D Gaussians:** Each Gaussian $k$ stores position $\mathbf{p}_k$, covariance matrix $\Sigma_k$ (or scale/rotation), opacity $\alpha_k$, and spherical harmonics coefficients [S1].

### Step 1: Surfel Optimization (Stage 1)
The goal is to establish a coarse, opaque geometry [S1].

1. **Initialization:** Initialize surfel positions and properties [G].
2. **Rendering:** Render color, depth, and normal maps using alpha blending. The alpha-blended depth $D(\hat{\mathbf{x}})$ and normal $N(\hat{\mathbf{x}})$ for a pixel $\hat{\mathbf{x}}$ are computed as [S1]:
    $$
    D(\hat{\mathbf{x}}) = \sum_{i=1}^N d_i \alpha_i(\hat{\mathbf{x}}) \prod_{j=1}^{i-1} (1 - \alpha_j(\hat{\mathbf{x}}))
    $$
    $$
    N(\hat{\mathbf{x}}) = \sum_{i=1}^N \mathbf{n}_i \alpha_i(\hat{\mathbf{x}}) \prod_{j=1}^{i-1} (1 - \alpha_j(\hat{\mathbf{x}}))
    $$
    where $d_i$ is the depth of surfel $i$, $\mathbf{n}_i$ is its normal, and $\alpha_i(\hat{\mathbf{x}})$ is its projected opacity. $N$ is the total number of surfels [S1].
3. **Supervision Target Generation:** At the midpoint of the surfel optimization iterations, render the alpha-blended normal maps $N^{supv}$ for all training views. These serve as static supervision targets for normal consistency in later iterations [S1].
4. **Loss Computation:**
    * **RGB Loss:** Standard photometric loss between rendered and ground truth images [S1].
    * **Normal Consistency Loss ($\mathcal{L}_n$):** Aligns the rendered normal map $N(\hat{\mathbf{x}})$ with the normals derived from the rendered depth map $D(\hat{\mathbf{x}})$ or the static target $N^{supv}$. The loss is defined as [S1]:
        $$
        \mathcal{L}_{sn} = \sum_{\hat{\mathbf{x}}} (1 - N^{supv}(\hat{\mathbf{x}}) \cdot N(\hat{\mathbf{x}}))
        $$
        Note: $\mathcal{L}_n$ is effective primarily in early iterations for translucent surfels. In later iterations, opaque regions naturally maintain consistent gradients, making this loss redundant for high-weight surfels [S1].
5. **Surfel Pruning:** Prune surfels with opacity/weight below a threshold ($w_{thresh} = 16$ for real scenes, $4$ for synthetic) [S1].
6. **Sorting Order Adjustment:** During optimization, adjust the per-pixel sorting order of surfels to prevent protrusion and interleaving artifacts, particularly in textureless scenes [S1].

### Step 2: Gaussian-Surfel Joint Optimization (Stage 2)
3D Gaussians are added to refine geometry and appearance [S1].

1. **Gaussian Initialization:** Identify surfels with opacity/weight $w_i < 0.8$ at the 10,000-th iteration of Stage 1 [S1]. Initialize 3D Gaussian positions using the positions of these selected surfels. Discard surfels with $w_i \ge 0.8$ [S1]. Initialize other Gaussian properties (scale, rotation, opacity, SH coefficients) following the standard 3DGS initialization protocol [Kerbl et al. 2023] [S1].
2. **Joint Optimization Loop:**
    * **Rendering:** Render the combined scene (surfels + Gaussians) [S1].
    * **Loss Function:** The total loss is [S1]:
        $$
        \mathcal{L} = \lambda_n \mathcal{L}_n + \lambda_{gd} \mathcal{L}_{gd} + \mathcal{L}_{rgb}
        $$
        where $\lambda_n = 0.05$ and $\lambda_{gd} = 0.1$ [S1].
        * $\mathcal{L}_{rgb}$: Photometric loss [S1].
        * $\mathcal{L}_n$: Normal consistency loss (using the static target $N^{supv}$ from Stage 1) [S1].
        * $\mathcal{L}_{gd}$: Geometry depth loss, constraining the weighted depth of Gaussians to match surfel depth:
            $$
            \mathcal{L}_{gd} = \text{MAE}\left(\frac{D_G}{W_G} - D_s\right)
            $$
            where $D_G$ and $W_G$ are the weighted depth and weight of Gaussians, and $D_s$ is the surfel depth [S1].
    * **Gaussian Densification:** Every 1000 iterations:
        1. Compute the squared error map between ground truth and rendered image across all training views [S1].
        2. Normalize the error map and treat normalized error as sampling probability [S1].
        3. Sample a fixed number of pixels per image based on these probabilities [S1].
        4. Use the corresponding surfel depth map and camera parameters to obtain a point cloud for the initial positions of new 3D Gaussians [S1].
        5. Initialize other Gaussian properties as in [Kerbl et al. 2023] [S1].
    * **Gaussian Pruning:** Compute the contribution score $s_{i,j}$ for each Gaussian $i$ in view $j$ [S1]:
        $$
        s_{i,j} = \max_{\hat{\mathbf{x}}} \frac{c_{i,j} \alpha_{i,j}(\hat{\mathbf{x}})}{W_s + W_G}
        $$
        where $\hat{\mathbf{x}}$ is the pixel covered by the Gaussian, $\alpha_{i,j}(\hat{\mathbf{x}})$ is the Gaussian's opacity, $c_{i,j} = \max_k c_{i,j}^k$ is the maximum channel value of the Gaussian's color, and $W_s, W_G$ are the total weights of surfels and Gaussians respectively [S1]. Prune Gaussians where $\max_j s_{i,j} < 0.02$ across all $J$ views [S1].

### Parameters
* **$\epsilon$ (Truncation/Weighting Parameter):** Controls the weighting of Gaussians near surfel depth. Strategies include:
    * $\epsilon = 0$: Causes color discontinuities by wrongly truncating Gaussians close to surfel depth [S1].
    * $\epsilon = 0.1$ (Fixed): May cause color leakage in fine structures [S1].
    * Adaptive $\epsilon$: Adjusted based on geometry granularity for high-quality rendering [S1].
* **Surfel Weight Threshold ($w_{thresh}$):** 16 for real scenes, 4 for synthetic scenes [S1].
* **Densification Interval:** Every 1000 iterations [S1].
* **Surfel Discard Threshold:** $w_i < 0.8$ at iteration 10,000 [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def two_stage_ges_optimization(training_images, camera_params, initial_surfels, total_iters=20000):
    """
    Implements the Two-stage Gaussian-Surfel Optimization.
    """
    surfels = initial_surfels
    gaussians = []
    mid_point_iter = 10000
    supervision_targets = None
    
    for iter in range(1, total_iters + 1):
        # --- Stage 1: Surfel Optimization ---
        if iter <= mid_point_iter:
            # Standard differentiable splatting render loop [G]
            rendered_color, rendered_depth, rendered_normal = render_surfels(surfels, camera_params)
            
            rgb_loss = np.mean((rendered_color - training_images[iter-1])**2)
            
            if supervision_targets is not None:
                normal_loss = np.mean(1 - np.sum(rendered_normal * supervision_targets, axis=-1))
            else:
                normal_loss = np.mean(1 - np.sum(rendered_normal * rendered_normal, axis=-1))
            
            if iter == mid_point_iter:
                supervision_targets = render_alpha_blended_normals(surfels, camera_params)
            
            # Standard optimizer step (e.g., Adam) [G]
            update_surfels(surfels, rgb_loss, normal_loss)
            
            if iter % 1000 == 0:
                surfels = prune_surfels(surfels, threshold=16) # Real scene threshold [S1]
        
        # --- Stage 2: Joint Optimization ---
        else:
            if len(gaussians) == 0:
                gaussians = initialize_gaussians_from_surfels(surfels, threshold=0.8)
            
            # Standard differentiable splatting render loop for mixed primitives [G]
            rendered_color, rendered_depth, rendered_normal = render_combined(surfels, gaussians, camera_params)
            
            rgb_loss = np.mean((rendered_color - training_images[iter-1])**2)
            normal_loss = np.mean(1 - np.sum(rendered_normal * supervision_targets, axis=-1))
            
            # Compute weighted depth and weight for Gaussians [G]
            gaussians_depth, gaussians_weight = compute_weighted_depth_weight(gaussians, camera_params)
            surfels_depth = compute_surfel_depth(surfels, camera_params) # Not given in sources.
            geo_loss = np.mean(np.abs(gaussians_depth / gaussians_weight - surfels_depth))
            
            total_loss = 0.05 * normal_loss + 0.1 * geo_loss + rgb_loss
            
            # Standard optimizer step [G]
            update_surfels(surfels, total_loss)
            update_gaussians(gaussians, total_loss)
            
            if iter % 1000 == 0:
                error_map = np.mean((rendered_color - training_images[iter-1])**2, axis=-1)
                normalized_error = error_map / (np.sum(error_map) + 1e-8)
                # Sample fixed number of pixels per image based on probabilities [S1]
                sampled_pixels = np.random.choice(error_map.size, size=1000, p=normalized_error.ravel())
                new_gaussians = initialize_gaussians_from_depth_map(sampled_pixels, surfels, camera_params) # Not given in sources.
                gaussians = merge_gaussians(gaussians, new_gaussians)
                gaussians = prune_gaussians(gaussians, surfels, camera_params, threshold=0.02)

    return surfels, gaussians

def render_alpha_blended_normals(surfels, camera_params):
    """
    Renders alpha-blended normal map using Eq. 14 from [S1].
    """
    normal_maps = []
    for cam in camera_params:
        sorted_surfels = sort_surfels_by_depth(surfels, cam)
        img_h, img_w = cam.image_shape
        normal_map = np.zeros((img_h, img_w, 3))
        accumulated_alpha = np.zeros((img_h, img_w))
        
        for surfel in sorted_surfels:
            projected_normal = project_normal(surfel.normal, cam)
            projected_alpha = project_opacity(surfel.opacity, cam)
            
            weight = projected_alpha * (1 - accumulated_alpha)
            normal_map += projected_normal * weight[:, :, np.newaxis]
            accumulated_alpha += weight
            
        normal_maps.append(normal_map)
    return np.mean(normal_maps, axis=0)

def initialize_gaussians_from_surfels(surfels, threshold=0.8):
    """
    Initializes Gaussians from surfels with weight < threshold.
    """
    gaussians = []
    for surfel in surfels:
        if surfel.weight < threshold:
            g = Gaussian()
            g.position = surfel.position
            g.scale, g.rotation, g.opacity, g.sh_coeffs = init_3dgs_properties() # Standard 3DGS init [G]
            gaussians.append(g)
    return gaussians

def prune_gaussians(gaussians, surfels, camera_params, threshold=0.02):
    """
    Prunes Gaussians based on contribution score Eq. 9 from [S1].
    """
    valid_gaussians = []
    for g in gaussians:
        max_score = 0.0
        for cam in camera_params:
            score = 0.0
            covered_pixels = get_covered_pixels(g, cam)
            for px in covered_pixels:
                alpha = g.opacity_at_pixel(px, cam)
                color_val = np.max(g.color_channels(px, cam))
                W_s = total_weight_surfels(surfels, cam)
                W_G = total_weight_gaussians(gaussians, cam)
                
                s_ij = (color_val * alpha) / (W_s + W_G)
                if s_ij > score:
                    score = s_ij
            
            if score > max_score:
                max_score = score
        
        if max_score >= threshold:
            valid_gaussians.append(g)
    return valid_gaussians

# Standard helper definitions (implied by graphics pipeline)
def sort_surfels_by_depth(surfels, cam):
    return sorted(surfels, key=lambda s: s.depth_in_view(cam))

def project_normal(normal, cam):
    return cam.view_matrix @ normal

def project_opacity(opacity, cam):
    return opacity * cam.focal_length / (cam.focal_length + cam.z_near)

def render_surfels(surfels, camera_params):
    # Standard differentiable splatting render loop [G]
    pass

def compute_rgb_loss(rendered, target):
    return np.mean((rendered - target)**2)

def compute_normal_loss(rendered, target):
    return np.mean(1 - np.sum(rendered * target, axis=-1))

def update_surfels(surfels, loss):
    # Standard optimizer step (e.g., Adam) [G]
    pass

def render_combined(surfels, gaussians, camera_params):
    # Standard differentiable splatting render loop for mixed primitives [G]
    pass

def compute_weighted_depth_weight(primitives, camera_params):
    # Returns per-pixel weighted depth and accumulated weight [G]
    pass

def compute_surfel_depth(surfels, camera_params):
    # Returns per-pixel depth from surfels [G]
    pass

def densify_surfels(surfels, images, cameras):
    # Standard densification based on gradient/visibility [G]
    pass

def prune_surfels(surfels, threshold):
    return [s for s in surfels if s.weight >= threshold]

def sample_pixels_from_error_map(error_map):
    # Sample fixed number of pixels proportional to normalized error [S1]
    pass

def initialize_gaussians_from_depth_map(sampled_pixels, surfels, cameras):
    # Use surfel depth map + camera params to get point cloud [S1]
    pass

def merge_gaussians(existing, new):
    return existing + new
```

### Edge Cases and Pitfalls
* **Single-Stage Optimization:** Optimizing translucent surfels and Gaussians together favors Gaussians for image fitting, leaving insufficient surfel coverage. This causes color leakage in novel views due to order-independent Gaussian blending [S1].
* **Sorting Order:** Omitting per-pixel sorting order adjustment during surfel optimization causes surfels to protrude and interleave under z-buffer depth testing, especially in textureless indoor scenes [S1].
* **$\epsilon$ Parameter:** Setting $\epsilon = 0$ causes Gaussians close to surfel depth to be wrongly truncated, resulting in color discontinuities. Setting $\epsilon$ to a fixed small value (e.g., 0.1) may cause color leakage in fine structures [S1].
* **Normal Loss Redundancy:** The normal consistency loss $\mathcal{L}_n$ is only effective for translucent surfels in early iterations. In later iterations, opaque regions naturally maintain consistent depth gradients and normals, making $\mathcal{L}_n$ redundant for those areas [S1].

## Operating characteristics
* **Performance:** 3D-GES achieves 675 fps at 1080p and 233 fps at 2160p on the Mip-NeRF360 dataset [S1]. This is approximately 3.6× faster than 3DGS at 1080p [S1].
* **Storage:** Requires 366MB for Mip-NeRF360 (less than half of 3DGS's 734MB). After pruning, quantization, and hash-grid compression, storage drops to 47MB [S1].
* **Quality:** Two-stage optimization achieves a PSNR of 27.38 on Mip-NeRF360, compared to 27.04 for single-stage optimization [S1].
* **Strengths:** Ultra-fast rendering, low storage, view-consistent rendering without popping artifacts, high-fidelity geometry via surfels [S1].
* **Limitations:** Requires careful tuning of $\epsilon$ and two-stage separation. Single-stage fails to maintain surface coverage [S1].
* **When to use:** When high rendering speed and low storage are critical, and high-fidelity geometry is required. Suitable for real-time applications [S1].

## Background
Two-stage Gaussian-Surfel (GES) optimization was introduced in "When Gaussian Meets Surfel: Ultra-fast High-fidelity Radiance Field Rendering" [S1]. The method builds on 3D Gaussian Splatting [Kerbl et al. 2023] and 2D Gaussian Splatting [Huang et al. 2024], integrating surfel-based rendering to provide robust surface geometry. The two-stage approach was validated to be necessary for preventing color leakage and ensuring sufficient surface coverage [S1].

## Sources
[S1] When Gaussian Meets Surfel: Ultra-fast High-fidelity Radiance Field Rendering, https://doi.org/10.1145/3730925, fetched 2026-10-26

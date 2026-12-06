# Single-view NeRF Training with Depth Map

Also called: Depth-guided Single-view NeRF, Single-view NeRF with Depth Initialization

## Overview
This method addresses the under-constrained optimization problem of single-view NeRF reconstruction by initializing the geometry of visible regions using a 360-degree depth estimation [S1]. It sets itself apart from sibling methods like [Depth Supervision](14220-depth-supervision.md) by explicitly constructing a canonical panorama depth map from multiple perspective projections to handle scale ambiguity and field-of-view limitations, rather than applying depth loss directly to a single view or using dense multi-view inputs [S1].

## How it works
**Inputs:**
- A single input RGB panorama $I_{\text{rgb}}$ [S1].
- A pre-trained monocular depth estimation model [52] (e.g., from 360MonoDepth) [S1].

**Outputs:**
- A trained NeRF network $f_{\text{nerf}}$ parameterized by $\theta$ (density $\sigma$ and color $\mathbf{c}$) that represents the 3D shape and appearance of visible regions [S1].
- A canonical learnable panorama depth map $I_d$ [S1].

**Data Structures:**
- **Perspective Projections:** $K$ perspective images $\{\bar{I}_{\text{rgb}}^k\}_{k=1}^K$ and their corresponding estimated depth maps $\{\bar{I}_d^k\}_{k=1}^K$ [S1].
- **Canonical Depth Map:** $I_d$, a learnable tensor representing the depth of the panorama [S1].
- **Alignment Parameters:** For each perspective view $k$, a global scale factor $w_k$ and a local bias field $\{b_{k,i,j}\}$ [S1].

**Numbered Steps:**

1.  **Perspective Projection:** Project the single input panorama $I_{\text{rgb}}$ into $K$ perspective images $\{\bar{I}_{\text{rgb}}^k\}$ using different viewing directions [S1]. The standard value for $K$ is 20 [S1]. This is necessary because existing monocular depth estimators are trained on limited field-of-view images and fail on 360-degree panoramas warped into rectangular matrices [S1].

2.  **Monocular Depth Estimation:** Pass each perspective image $\bar{I}_{\text{rgb}}^k$ through the depth estimation model to obtain depth maps $\{\bar{I}_d^k\}$ [S1]. Note that due to scale ambiguity in single-view depth estimation, depth values in overlapped regions between different perspectives may differ significantly [S1].

3.  **Deformable Alignment:** Align the perspective depth maps $\{\bar{I}_d^k\}$ to a canonical learnable panorama depth map $I_d$ by optimizing the following objective:
    $$ \sum_{k,i,j} \left\| \bar{v}_{i,j}^k w_k + b_{k,i,j} - v_{M(i,j)} \right\| + \mathcal{L}_s(b_{i,j+1}, b_{i,j}) + \mathcal{L}_s(b_{i+1,j}, b_{i,j}) $$
    where:
    - $\bar{v}_{i,j}^k$ is the pixel value of the perspective depth map $\bar{I}_d^k$ at coordinates $(i,j)$ [S1].
    - $v_{M(i,j)}$ is the pixel value of the canonical panorama depth map $I_d$ at the coordinate mapped from $(i,j)$ via projective operation $M$ [S1].
    - $w_k$ is the scale value for view $k$ [S1].
    - $b_{k,i,j}$ is the local bias value for view $k$ at $(i,j)$ [S1].
    - $\mathcal{L}_s$ is the smooth L1 loss, acting as a total variation term to enforce spatial smoothness on the bias fields [S1].
    - $M$ maps perspective image coordinates to panorama image coordinates [S1].

4.  **NeRF Training:** Train the single-view NeRF using the RGB panorama $I_{\text{rgb}}$ and the aligned depth map $I_d$ [S1]. The network is optimized by minimizing the combined color and depth reconstruction loss $\mathcal{L}_{\text{nerf}}'$:
    $$ \mathcal{L}_{\text{nerf}}' = \sum_{\mathbf{r} \in \mathcal{R}} \left( \|\hat{\mathbf{C}}(\mathbf{r}) - \mathbf{C}(\mathbf{r})\|^2 + \|\hat{D}(\mathbf{r}) - \bar{D}(\mathbf{r})\|^2 \right) $$
    where:
    - $\mathcal{R}$ is the set of rays sampled from the panorama [S1].
    - $\hat{\mathbf{C}}(\mathbf{r})$ is the expected pixel color rendered by the NeRF [S1].
    - $\mathbf{C}(\mathbf{r})$ is the ground-truth pixel color from the panorama [S1].
    - $\hat{D}(\mathbf{r})$ is the expected depth value rendered by the NeRF along ray $\mathbf{r}$ [S1].
    - $\bar{D}(\mathbf{r})$ is the corresponding depth pixel value computed by the depth estimator (derived from $I_d$) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def smooth_l1_loss(x, y):
    diff = x - y
    abs_diff = np.abs(diff)
    return np.sum(np.where(abs_diff <= 1.0, 0.5 * diff * diff / abs_diff, abs_diff - 0.5))

def project_panorama_to_perspective(panorama, view_idx, fov=60):
    """Standard equirectangular to perspective projection."""
    # Returns a 2D array of shape (H, W)
    return panorama  # Placeholder for standard projection math [G]

def sample_rays_from_panorama(panorama, num_rays=1000):
    """Generate random rays from a central camera looking at the panorama."""
    # Returns array of shape (num_rays, 3) for origins and (num_rays, 3) for directions
    return np.random.rand(num_rays, 3), np.random.rand(num_rays, 3)  # Standard sampling [G]

def render_nerf(nerf, origins, directions, t_near=0.1, t_far=10.0, num_samples=128):
    """Standard differentiable volume rendering returning expected color and depth."""
    # Returns expected color C_hat and expected depth D_hat [G]
    return np.zeros_like(origins), np.zeros(num_samples)  # Standard rendering [G]

def get_color_from_panorama(panorama, ray):
    """Sample RGB color at ray intersection on the panorama."""
    return np.zeros(3)  # Standard texture lookup [G]

def get_depth_from_canonical_map(canonical_map, ray):
    """Sample depth value at ray intersection on the canonical depth map."""
    return 0.0  # Standard texture lookup [G]

def single_view_nerf_with_depth(panorama_rgb, depth_estimator, k=20, align_iters=100, train_iters=1000):
    """
    Trains a single-view NeRF using depth initialization from perspective projections.
    
    Args:
        panorama_rgb: Input RGB panorama image.
        depth_estimator: Pre-trained monocular depth estimation model.
        k: Number of perspective projections (default 20).
        align_iters: Number of alignment optimization steps (Not given in the sources).
        train_iters: Number of NeRF training steps (Not given in the sources).
        
    Returns:
        trained_nerf: The trained NeRF network.
    """
    # Step 1: Project panorama to K perspective views
    perspective_images = []
    for view_idx in range(k):
        img = project_panorama_to_perspective(panorama_rgb, view_idx)
        perspective_images.append(img)
        
    # Step 2: Estimate depth for each perspective view
    perspective_depth_maps = []
    for img in perspective_images:
        depth_map = depth_estimator.predict(img)
        perspective_depth_maps.append(depth_map)
        
    # Step 3: Deformable Alignment to canonical panorama depth map
    canonical_depth_map = np.zeros_like(panorama_rgb)  # Initialize learnable map [G]
    scales = np.ones(k)  # w_k
    biases = np.zeros((k,) + panorama_rgb.shape)  # b_{k,i,j}
    
    # Optimization loop for alignment (Eq. 2)
    for align_step in range(align_iters):
        loss_align = 0.0
        for view_idx in range(k):
            v_bar = perspective_depth_maps[view_idx]
            v_aligned = v_bar * scales[view_idx] + biases[view_idx]
            
            # Map to panorama coordinates
            v_pano_coords = project_panorama_to_perspective(np.zeros_like(v_bar), view_idx)  # Coordinate mapping [G]
            v_pano = canonical_depth_map[v_pano_coords]
            
            # Data alignment term
            data_loss = smooth_l1_loss(v_aligned, v_pano)
            loss_align += data_loss
            
            # Total variation term for bias smoothness
            tv_loss = smooth_l1_loss(biases[view_idx][:, 1:], biases[view_idx][:, :-1])
            tv_loss += smooth_l1_loss(biases[view_idx][1:, :], biases[view_idx][:-1, :])
            loss_align += tv_loss
            
        # Gradient update omitted for brevity; standard optimizer step [G]
        
    # Step 4: Train NeRF with RGB and Aligned Depth
    nerf = {}  # Initialize NeRF network parameters [G]
    
    for train_step in range(train_iters):
        loss_nerf = 0.0
        
        # Sample rays from panorama
        origins, directions = sample_rays_from_panorama(panorama_rgb)
        
        for i in range(len(origins)):
            # Render color and depth from NeRF
            c_hat, d_hat = render_nerf(nerf, origins[i:i+1], directions[i:i+1])
            
            # Get ground truth color from panorama
            c_gt = get_color_from_panorama(panorama_rgb, origins[i])
            
            # Get corresponding depth from canonical map
            d_bar = get_depth_from_canonical_map(canonical_depth_map, origins[i])
            
            # Compute loss (Eq. 3)
            color_loss = smooth_l1_loss(c_hat, c_gt)
            depth_loss = smooth_l1_loss(d_hat, d_bar)
            loss_nerf += color_loss + depth_loss
            
        # Gradient update omitted for brevity; standard optimizer step [G]
        
    return nerf
```

**Parameters:**
- $K$: Number of perspective projections. Typical value: 20 [S1].

**Edge Cases and Pitfalls:**
- **Scale Ambiguity:** Monocular depth estimation suffers from scale ambiguity, causing significant discrepancies in overlapped regions between different perspective views [S1]. The deformable alignment step is critical to resolve this [S1].
- **Field of View:** Standard depth estimators fail on 360-degree panoramas [S1]. Direct projection is required to handle the limited field of view of the estimator [S1].
- **Visible Regions Only:** The trained NeRF $f_{\text{nerf}}$ only works for visible regions of the single panorama [S1]. Invisible regions require separate completion methods (e.g., collaborative RGBD inpainting) [S1].

## Operating characteristics
- **Time Complexity:** The method requires an initial alignment optimization phase over $K$ views and a subsequent NeRF training phase [S1]. The alignment involves optimizing $K$ scale factors and bias fields, which adds computational overhead compared to standard NeRF training [S1]. Exact iteration counts are not given in the sources.
- **Memory Complexity:** Requires storing $K$ perspective depth maps and the canonical depth map [S1]. The bias fields $\{b_{k,i,j}\}$ add memory overhead proportional to $K \times \text{resolution}$ [S1].
- **Strengths:** Provides accurate geometry reconstruction for visible regions in single-view scenarios by leveraging 360-degree depth estimation [S1].
- **Limitations:** The method is limited to visible regions; invisible regions are not reconstructed by this step alone [S1]. Performance depends on the accuracy of the underlying monocular depth estimator [S1].

## Background
This method originates from the work on Panoramic Neural Radiance Field (PERF) from a single panorama [S1]. It was developed to address the lack of geometry consistency in single-view NeRF methods, which often rely on random viewpoint generation or perceptual losses without explicit geometric constraints [S1]. The approach builds on 360MonoDepth [51] for depth estimation and integrates it into the NeRF training loop via deformable alignment [S1].

## Sources
[S1] PERF: Panoramic Neural Radiance Field From a Single Panorama, https://doi.org/10.1109/tpami.2024.3387307, fetched 2026-10-26

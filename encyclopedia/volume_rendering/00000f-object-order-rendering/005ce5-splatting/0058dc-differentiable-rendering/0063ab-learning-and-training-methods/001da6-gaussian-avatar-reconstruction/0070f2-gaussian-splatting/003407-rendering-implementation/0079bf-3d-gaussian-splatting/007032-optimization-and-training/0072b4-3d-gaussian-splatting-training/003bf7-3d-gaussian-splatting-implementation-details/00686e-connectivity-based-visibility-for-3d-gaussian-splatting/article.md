# Connectivity-based Visibility for 3D Gaussian Splatting

Also called: 3DGS + Our Connectivity, Connectivity relationship for 3DGS

## Overview
This method replaces the standard depth-ordered blending of all overlapping points in 3D Gaussian Splatting (3DGS) with a visibility filtering step based on a connectivity relationship graph [S1]. By retrieving only visible points from the point cloud for blending, it reduces memory consumption and accelerates rendering, enabling the optimization of large-scale scenes (e.g., autonomous driving sequences with tens of millions of points) that would otherwise exceed GPU memory limits [S1]. It sets itself apart from standard 3DGS by explicitly discarding unseen points during the compositing phase, whereas standard 3DGS blends a set of depth-ordered points including many unseen ones [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point cloud with associated Gaussian attributes (position, covariance, opacity, spherical harmonics coefficients) and a camera pose [S1].
*   **Output:** A rendered image where pixel colors are computed using only the subset of Gaussians determined to be visible via the connectivity graph [S1].

**Data Structures:**
*   **Connectivity Graph:** A graph structure representing the spatial or topological relationships between points in the cloud, used to identify visible points relative to the camera view [S1]. The specific construction algorithm for the graph is not detailed in the sources [G].
*   **Visibility Mask:** A boolean array or list of indices indicating which points from the full cloud are visible [S1].

**Steps:**
1.  **Deactivate Densification:** Disable the standard 3DGS densification (splitting/cloning) process because the accumulated LiDAR point cloud is relatively dense [S1].
2.  **Retrieve Visible Points:** Query the connectivity relationship graph from the whole point cloud to retrieve only the subset of points that are visible from the current camera viewpoint [S1].
3.  **Blend Visible Points:** Perform the standard 3DGS alpha-blending operation using only the retrieved visible points to compute the color for each pixel [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_connectivity_3dgs(points, gaussians, camera_intrinsics, camera_extrinsics, connectivity_graph):
    """
    Render a frame using connectivity-based visibility for 3DGS.
    
    Args:
        points: Array of 3D point positions (N, 3).
        gaussians: Dictionary of Gaussian attributes (covariances, opacities, SH coeffs).
        camera_intrinsics: 3x3 intrinsic matrix.
        camera_extrinsics: 4x4 extrinsic matrix (world to camera).
        connectivity_graph: Object providing get_visible_points(points, camera_extrinsics).
        
    Returns:
        rendered_image: Rendered RGB image (H, W, 3).
    """
    # Step 1: Retrieve visible points using the connectivity graph
    visible_indices = connectivity_graph.get_visible_points(points, camera_extrinsics)
    
    # Filter Gaussian attributes to the visible subset
    visible_covs = gaussians['covariances'][visible_indices]
    visible_opacities = gaussians['opacities'][visible_indices]
    visible_sh = gaussians['sh_coeffs'][visible_indices]
    visible_pos = points[visible_indices]
    
    # Step 2: Project visible points to screen space
    cam_pos = camera_extrinsics[:3, 3]
    rel_pos = visible_pos - cam_pos
    rot = camera_extrinsics[:3, :3]
    view_pos = rot @ rel_pos.T  # (3, M)
    
    # Clip points behind camera
    valid_mask = view_pos[2, :] > 0.01
    view_pos = view_pos[:, valid_mask]
    visible_covs = visible_covs[valid_mask]
    visible_opacities = visible_opacities[valid_mask]
    visible_sh = visible_sh[valid_mask]
    
    # Project covariance to screen space (simplified 3DGS projection)
    tan_fovx = np.tan(camera_intrinsics[0, 0] / 2)
    tan_fovy = np.tan(camera_intrinsics[1, 1] / 2)
    aspect = camera_intrinsics[0, 0] / camera_intrinsics[1, 1]
    
    # Compute screen-space covariance and bounding box for each visible Gaussian
    # (Standard 3DGS projection logic)
    # For brevity, we assume a helper computes screen-space bounds and 2D covariance
    screen_bounds = compute_screen_bounds(view_pos, visible_covs, camera_intrinsics)
    
    # Step 3: Alpha-blend visible Gaussians per pixel
    H, W = 1080, 1920  # Example resolution
    rendered_image = np.zeros((H, W, 3), dtype=np.float32)
    accumulated_opacity = np.zeros((H, W), dtype=np.float32)
    
    for i in range(len(screen_bounds)):
        x0, y0, x1, y1 = screen_bounds[i]
        x0, y0 = int(np.clip(x0, 0, W-1)), int(np.clip(y0, 0, H-1))
        x1, y1 = int(np.clip(x1, 0, W-1)), int(np.clip(y1, 0, H-1))
        
        # Extract 2D covariance and opacity for this Gaussian
        cov2d = compute_2d_covariance(visible_covs[i], view_pos[:, i], camera_intrinsics)
        alpha = visible_opacities[i]
        color = compute_sh_color(visible_sh[i], camera_extrinsics)
        
        # Rasterize this Gaussian to the pixel grid
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                dx, dy = x - view_pos[0, i], y - view_pos[1, i]
                sigma = 0.5 * (dx**2 * cov2d[0,0] + dy**2 * cov2d[1,1] + 2*dx*dy*cov2d[0,1])
                g_alpha = alpha * np.exp(-sigma)
                g_alpha = np.clip(g_alpha, 0, 1)
                
                # Alpha blending
                prev_color = rendered_image[y, x]
                rendered_image[y, x] = prev_color * (1 - g_alpha) + color * g_alpha
                accumulated_opacity[y, x] += g_alpha * (1 - accumulated_opacity[y, x])
                
    return rendered_image

def compute_screen_bounds(pos, covs, intrinsics):
    """Compute bounding box for each Gaussian in screen space."""
    # Standard 3DGS bounding box calculation
    # Returns list of (x0, y0, x1, y1)
    return [(0, 0, 1, 1)]  # Placeholder for standard projection math [G]

def compute_2d_covariance(cov3d, view_pos, intrinsics):
    """Project 3D covariance to 2D screen space."""
    # Standard 3DGS 2D covariance projection
    return np.eye(2)  # Placeholder for standard projection math [G]

def compute_sh_color(sh_coeffs, extrinsics):
    """Evaluate spherical harmonics for a given view direction."""
    # Standard SH evaluation
    return np.array([0.5, 0.5, 0.5])  # Placeholder for standard SH math [G]
```

**Parameters:**
*   **Densification:** Disabled (Boolean: `False`) [S1].
*   **GPU Memory:** The method is designed to fit within limited resources (e.g., 48 GB), whereas standard 3DGS fails on large datasets [S1].

**Edge Cases and Pitfalls:**
*   **Sparse Coverage:** The method may underperform in scenes with sparse coverage (e.g., fast-moving camera paths in autonomous driving) where the connectivity graph might not adequately capture visible structure [S1].
*   **Graph Construction:** The performance depends on the efficiency and accuracy of the connectivity graph. If the graph fails to identify visible points correctly, rendering quality degrades [G].

## Subtopics

### DeSplat
Focuses on reducing the number of Gaussians by merging similar ones, rather than filtering visibility [G]. [Link](12925-desplat.md)

### 360 Gaussian Splatting
Optimizes for omnidirectional scenes, not specifically for large-scale sparse visibility filtering [G]. [Link](12929-360-gaussian-splatting.md)

### Scene Representation and Geometry Constraints
Adds geometric priors, not visibility-based blending [G]. [Link](15421-scene-representation-and-geometry-constraints.md)

### Perceptual Wrapper
Uses perceptual loss functions, not visibility changes [G]. [Link](15438-perceptual-wrapper.md)

### Inverse and Internal Rendering
Handles reflections and internal views, not basic visibility filtering [G]. [Link](15764-inverse-and-internal-rendering.md)

### Gaussian Frosting
Adds a surface layer, not visibility filtering [G]. [Link](15863-gaussian-frosting.md)

### Semantic and Language Integration
Adds semantic labels, not visibility filtering [G]. [Link](15930-semantic-and-language-integration.md)

### 3D Difference-of-Gaussians (3D-DoG)
Uses DoG for feature extraction, not visibility [G]. [Link](16198-3d-difference-of-gaussians-3d-dog.md)

### Pruning and Density Control
Removes Gaussians based on opacity/size, not view-dependent visibility [G]. [Link](16215-pruning-and-density-control.md)

### QuantumGS
Uses quantum computing concepts, not visibility filtering [G]. [Link](16253-quantumgs.md)

### Dynamic and Spacetime Modeling
Handles 4D scenes, not static visibility filtering [G]. [Link](16342-dynamic-and-spacetime-modeling.md)

### Closed-Form Triangle Splatting (CF-Splat)
Uses triangles instead of Gaussians, not visibility filtering [G]. [Link](16773-closed-form-triangle-splatting-cf-splat.md)

### Softmax-GS
Uses softmax for blending, not visibility filtering [G]. [Link](16854-softmax-gs.md)

### Student’s t-Primitive Representation
Uses t-distributions, not visibility filtering [G]. [Link](17072-student-s-t-primitive-representation.md)

### Hierarchical, Graph-Based, and Adaptive Structures
General graph structures, not specifically connectivity-based visibility for 3DGS [G]. [Link](17106-hierarchical-graph-based-and-adaptive-structures.md)

### Variable Basis Mapping (VBM)
Changes basis functions, not visibility [G]. [Link](17312-variable-basis-mapping-vbm.md)

### Human Gaussian Splatting
Specialized for humans, not general visibility [G]. [Link](17349-human-gaussian-splatting.md)

### Uncertainty and Probabilistic Modeling
Adds uncertainty estimates, not visibility filtering [G]. [Link](17380-uncertainty-and-probabilistic-modeling.md)

### SCION
Uses implicit neural representations, not Gaussian visibility [G]. [Link](17424-scion.md)

### On-the-Fly GS
Renders without pre-training, not visibility filtering [G]. [Link](17509-on-the-fly-gs.md)

### View-Dependent and Appearance Modeling
Handles appearance, not visibility [G]. [Link](17617-view-dependent-and-appearance-modeling.md)

### Optimization and Training Loop
General training loop, not visibility [G]. [Link](17791-optimization-and-training-loop.md)

### BAD-Gaussians
Handles bad Gaussians, not visibility filtering [G]. [Link](18036-bad-gaussians.md)

### LiteTex-GS
Uses texture-based representation, not visibility [G]. [Link](18111-litetex-gs.md)

### Virtual Camera Optimization for Mirror Reflections
Handles mirrors, not basic visibility [G]. [Link](18121-virtual-camera-optimization-for-mirror-reflections.md)

### ParetoGS Continuous-Budget Decoding
Manages budget, not visibility [G]. [Link](18388-paretogs-continuous-budget-decoding.md)

### TruncGradGS
Truncates gradients, not visibility [G]. [Link](18675-truncgradgs.md)

### EfficientGS
General efficiency, not visibility [G]. [Link](18681-efficientgs.md)

### Variational 3D Gaussians
Probabilistic approach, not visibility [G]. [Link](18706-variational-3d-gaussians.md)

### EnvMap-GS
Handles environment maps, not visibility [G]. [Link](18915-envmap-gs.md)

### Thermal-Physics-Informed 3D Gaussian Splatting
Adds physics, not visibility [G]. [Link](18935-thermal-physics-informed-3d-gaussian-splatting.md)

### Environment Map Generation from Gaussian Background
Generates env maps, not visibility [G]. [Link](18942-environment-map-generation-from-gaussian-background.md)

### MAC-Splat
Uses MAC for compression, not visibility [G]. [Link](19210-mac-splat.md)

### Heat Kernel Textures (HKTex)
Uses heat kernels, not visibility [G]. [Link](19427-heat-kernel-textures-hktex.md)

### Gaussian Splatting in Style
Style transfer, not visibility [G]. [Link](19431-gaussian-splatting-in-style.md)

### EOGS (Earth-observation Gaussian Splatting)
Specialized for Earth observation, not general visibility [G]. [Link](19449-eogs-earth-observation-gaussian-splatting.md)

### HDR Gaussian Splatting
Handles HDR, not visibility [G]. [Link](19777-hdr-gaussian-splatting.md)

### BoundedGS
Uses bounding boxes, not connectivity visibility [G]. [Link](20068-boundedgs.md)

### Sketch and Patch
Uses sketches, not visibility [G]. [Link](20108-sketch-and-patch.md)

## Operating characteristics
*   **Time Complexity:** Rendering time is significantly reduced. On KITTI-4-reduced (19.4 million points), rendering time decreased from 0.046s (21.6 FPS) to 0.00089s (1114 FPS), an acceleration of more than 50 times [S1].
*   **Memory Complexity:** Reduces GPU memory requirements by only processing visible points. Standard 3DGS failed on full KITTI-4 (approx. 36.3 million points) due to memory constraints, while this method succeeded on the same hardware (48 GB GPU) [S1].
*   **Measured Performance:** On KITTI-4-reduced, PSNR improved from 19.61 to 28.57, SSIM from 0.58 to 0.83, and LPIPS from 0.57 to 0.23 [S1].
*   **Strengths:** Enables optimization and rendering of very large scenes (tens of millions of points) that exceed standard GPU memory. Significantly faster rendering speeds [S1].
*   **Limitations:** Performance may degrade in scenes with sparse coverage (e.g., fast-moving cameras) where the connectivity graph may not accurately capture visible structure [S1].
*   **When to Use:** Large-scale scenes with dense initial point clouds (e.g., LiDAR scans) where standard 3DGS fails due to memory or is too slow [S1].
*   **When Not to Use:** Scenes where the initial point cloud is sparse and requires densification to fill gaps, as the method deactivates densification due to its reliance on dense accumulated LiDAR data [S1].

## Background
The method was introduced in the paper "CE-NPBG: Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes" (2025) [S1]. It addresses the scalability issues of 3D Gaussian Splatting when applied to large-scale autonomous driving datasets like KITTI-360 [S1]. The authors observed that standard 3DGS blends many unseen points, leading to unnecessary computation and memory usage [S1]. By introducing a connectivity relationship graph to filter visible points, they achieved better scene fitting and scalability [S1].

## Sources
[S1] CE-NPBG: Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes, https://doi.org/10.1109/cvprw67362.2025.00240, fetched 2026-10-29

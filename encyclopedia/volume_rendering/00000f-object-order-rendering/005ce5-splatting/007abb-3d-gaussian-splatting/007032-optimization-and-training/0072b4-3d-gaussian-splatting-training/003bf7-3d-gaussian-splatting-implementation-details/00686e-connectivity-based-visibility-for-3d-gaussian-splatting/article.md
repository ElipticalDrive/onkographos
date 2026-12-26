# Connectivity-based Visibility for 3D Gaussian Splatting

Also called: 3DGS + Our Connectivity, Connectivity relationship for 3DGS

## Overview
This method replaces the standard depth-ordered blending of all overlapping points in 3D Gaussian Splatting (3DGS) with a visibility filtering step based on a connectivity relationship graph [S1]. By retrieving only visible points from the point cloud for blending, it reduces memory consumption and accelerates rendering, enabling the optimization of large-scale scenes (e.g., autonomous driving sequences with tens of millions of points) that would otherwise exceed GPU memory limits [S1]. It sets itself apart from standard 3DGS by explicitly discarding unseen points during the compositing phase, whereas standard 3DGS blends a set of depth-ordered points including many unseen ones [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D point cloud with associated Gaussian attributes (position, covariance, opacity, spherical harmonics coefficients) and a camera pose [S1].
*   **Output:** A rendered image where pixel colors are computed using only the subset of Gaussians determined to be visible via the connectivity graph [S1].

**Data Structures:**
*   **Connectivity Graph:** A mechanism to retrieve only visible points from the point cloud for blending, replacing standard depth-ordered blending [S1]. The specific construction algorithm for the graph is not detailed in the sources [G].
*   **Visibility Mask:** A boolean array or list of indices indicating which points from the full cloud are visible [S1].

**Steps:**
1.  **Deactivate Densification:** Disable the standard 3DGS densification (splitting/cloning) process because the accumulated LiDAR point cloud is relatively dense [S1].
2.  **Retrieve Visible Points:** Query the connectivity relationship graph from the whole point cloud to retrieve only the subset of points that are visible from the current camera viewpoint [S1].
3.  **Blend Visible Points:** Perform the standard 3DGS alpha-blending operation using only the retrieved visible points to compute the color for each pixel [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def render_connectivity_3dgs(points, covariances, opacities, sh_coeffs, camera_extrinsics, camera_intrinsics, connectivity_graph):
    """
    Render a frame using connectivity-based visibility for 3DGS.
    
    Args:
        points: Array of 3D point positions (N, 3).
        covariances: Array of 3D covariance matrices (N, 3, 3).
        opacities: Array of opacity values (N,).
        sh_coeffs: Array of spherical harmonics coefficients (N, K, 3).
        camera_extrinsics: 4x4 extrinsic matrix (world to camera).
        camera_intrinsics: 3x3 intrinsic matrix.
        connectivity_graph: Object providing get_visible_points(points, camera_extrinsics).
        
    Returns:
        rendered_image: Rendered RGB image (H, W, 3).
    """
    # Step 1: Retrieve visible points using the connectivity graph
    visible_indices = connectivity_graph.get_visible_points(points, camera_extrinsics)
    
    visible_pos = points[visible_indices]
    visible_covs = covariances[visible_indices]
    visible_opacities = opacities[visible_indices]
    visible_sh = sh_coeffs[visible_indices]
    
    # Step 2: Project visible points to screen space
    cam_pos = camera_extrinsics[:3, 3]
    rel_pos = visible_pos - cam_pos
    rot = camera_extrinsics[:3, :3]
    view_pos = (rot @ rel_pos.T).T  # (M, 3)
    
    # Clip points behind camera
    valid_mask = view_pos[:, 2] > 0.01
    view_pos = view_pos[valid_mask]
    visible_covs = visible_covs[valid_mask]
    visible_opacities = visible_opacities[valid_mask]
    visible_sh = visible_sh[valid_mask]
    
    # Standard 3DGS projection to screen space
    # (Projection math not detailed in sources [G])
    screen_positions, cov2ds, bounds = project_to_screen(view_pos, visible_covs, camera_intrinsics)
    
    # Step 3: Alpha-blend visible Gaussians per pixel
    H, W = 1080, 1920
    rendered_image = np.zeros((H, W, 3), dtype=np.float32)
    accumulated_opacity = np.zeros((H, W), dtype=np.float32)
    
    for i in range(len(bounds)):
        x0, y0, x1, y1 = bounds[i]
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W-1, int(x1)), min(H-1, int(y1))
        
        alpha = visible_opacities[i]
        color = evaluate_sh(visible_sh[i], camera_extrinsics)
        
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                dx, dy = x - screen_positions[i, 0], y - screen_positions[i, 1]
                sigma = 0.5 * (dx**2 * cov2ds[i, 0, 0] + dy**2 * cov2ds[i, 1, 1] + 2*dx*dy*cov2ds[i, 0, 1])
                g_alpha = alpha * np.exp(-sigma)
                g_alpha = max(0.0, min(1.0, g_alpha))
                
                prev_color = rendered_image[y, x]
                rendered_image[y, x] = prev_color * (1 - g_alpha) + color * g_alpha
                accumulated_opacity[y, x] += g_alpha * (1 - accumulated_opacity[y, x])
                
    return rendered_image

# Standard 3DGS projection to screen space
# (Projection math not detailed in sources [G])
def project_to_screen(view_pos, covs, intrinsics):
    pass

# Standard SH evaluation
# (Evaluation math not detailed in sources [G])
def evaluate_sh(sh_coeffs, extrinsics):
    pass
```

**Parameters:**
*   **Densification:** Disabled (Boolean: `False`) [S1].
*   **GPU Memory:** The method is designed to fit within limited resources (e.g., 48 GB), whereas standard 3DGS fails on large datasets [S1].

**Edge Cases and Pitfalls:**
*   **Sparse Coverage:** The method may underperform in scenes with sparse coverage (e.g., fast-moving camera paths in autonomous driving) where standard 3DGS underperforms due to limited scene coverage [S1].
*   **Graph Construction:** The performance depends on the efficiency and accuracy of the connectivity graph [G].

## Subtopics

### DeSplat
Merges similar Gaussians to reduce count rather than filtering visibility [G]. [Link](12925-desplat.md)

### 360 Gaussian Splatting
Optimizes for omnidirectional scenes rather than large-scale sparse visibility filtering [G]. [Link](12929-360-gaussian-splatting.md)

### Scene Representation and Geometry Constraints
Adds geometric priors rather than visibility-based blending [G]. [Link](15421-scene-representation-and-geometry-constraints.md)

### Perceptual Wrapper
Uses perceptual loss functions rather than visibility changes [G]. [Link](15438-perceptual-wrapper.md)

### Inverse and Internal Rendering
Handles reflections and internal views rather than basic visibility filtering [G]. [Link](15764-inverse-and-internal-rendering.md)

### Gaussian Frosting
Adds a surface layer rather than visibility filtering [G]. [Link](15863-gaussian-frosting.md)

### Semantic and Language Integration
Adds semantic labels rather than visibility filtering [G]. [Link](15930-semantic-and-language-integration.md)

### 3D Difference-of-Gaussians (3D-DoG)
Uses DoG for feature extraction rather than visibility [G]. [Link](16198-3d-difference-of-gaussians-3d-dog.md)

### Pruning and Density Control
Removes Gaussians based on opacity/size rather than view-dependent visibility [G]. [Link](16215-pruning-and-density-control.md)

### QuantumGS
Uses quantum computing concepts rather than visibility filtering [G]. [Link](16253-quantumgs.md)

### Dynamic and Spacetime Modeling
Handles 4D scenes rather than static visibility filtering [G]. [Link](16342-dynamic-and-spacetime-modeling.md)

### Closed-Form Triangle Splatting (CF-Splat)
Uses triangles instead of Gaussians rather than visibility filtering [G]. [Link](16773-closed-form-triangle-splatting-cf-splat.md)

### Softmax-GS
Uses softmax for blending rather than visibility filtering [G]. [Link](16854-softmax-gs.md)

### Student’s t-Primitive Representation
Uses t-distributions rather than visibility filtering [G]. [Link](17072-student-s-t-primitive-representation.md)

### Hierarchical, Graph-Based, and Adaptive Structures
Uses general graph structures rather than specifically connectivity-based visibility for 3DGS [G]. [Link](17106-hierarchical-graph-based-and-adaptive-structures.md)

### Variable Basis Mapping (VBM)
Changes basis functions rather than visibility [G]. [Link](17312-variable-basis-mapping-vbm.md)

### Human Gaussian Splatting
Specialized for humans rather than general visibility [G]. [Link](17349-human-gaussian-splatting.md)

### Uncertainty and Probabilistic Modeling
Adds uncertainty estimates rather than visibility filtering [G]. [Link](17380-uncertainty-and-probabilistic-modeling.md)

### SCION
Uses implicit neural representations rather than Gaussian visibility [G]. [Link](17424-scion.md)

### On-the-Fly GS
Renders without pre-training rather than visibility filtering [G]. [Link](17509-on-the-fly-gs.md)

### View-Dependent and Appearance Modeling
Handles appearance rather than visibility [G]. [Link](17617-view-dependent-and-appearance-modeling.md)

### Optimization and Training Loop
General training loop rather than visibility [G]. [Link](17791-optimization-and-training-loop.md)

### BAD-Gaussians
Handles bad Gaussians rather than visibility filtering [G]. [Link](18036-bad-gaussians.md)

### LiteTex-GS
Uses texture-based representation rather than visibility [G]. [Link](18111-litetex-gs.md)

### Virtual Camera Optimization for Mirror Reflections
Handles mirrors rather than basic visibility [G]. [Link](18121-virtual-camera-optimization-for-mirror-reflections.md)

### ParetoGS Continuous-Budget Decoding
Manages budget rather than visibility [G]. [Link](18388-paretogs-continuous-budget-decoding.md)

### TruncGradGS
Truncates gradients rather than visibility [G]. [Link](18675-truncgradgs.md)

### EfficientGS
General efficiency rather than visibility [G]. [Link](18681-efficientgs.md)

### Variational 3D Gaussians
Probabilistic approach rather than visibility [G]. [Link](18706-variational-3d-gaussians.md)

### EnvMap-GS
Handles environment maps rather than visibility [G]. [Link](18915-envmap-gs.md)

### Thermal-Physics-Informed 3D Gaussian Splatting
Adds physics rather than visibility [G]. [Link](18935-thermal-physics-informed-3d-gaussian-splatting.md)

### Environment Map Generation from Gaussian Background
Generates env maps rather than visibility [G]. [Link](18942-environment-map-generation-from-gaussian-background.md)

### MAC-Splat
Uses MAC for compression rather than visibility [G]. [Link](19210-mac-splat.md)

### Heat Kernel Textures (HKTex)
Uses heat kernels rather than visibility [G]. [Link](19427-heat-kernel-textures-hktex.md)

### Gaussian Splatting in Style
Style transfer rather than visibility [G]. [Link](19431-gaussian-splatting-in-style.md)

### EOGS (Earth-observation Gaussian Splatting)
Specialized for Earth observation rather than general visibility [G]. [Link](19449-eogs-earth-observation-gaussian-splatting.md)

### HDR Gaussian Splatting
Handles HDR rather than visibility [G]. [Link](19777-hdr-gaussian-splatting.md)

### BoundedGS
Uses bounding boxes rather than connectivity visibility [G]. [Link](20068-boundedgs.md)

### Sketch and Patch
Uses sketches rather than visibility [G]. [Link](20108-sketch-and-patch.md)

## Operating characteristics
*   **Time Complexity:** Rendering time is significantly reduced [S1]. On KITTI-4-reduced (19.4 million points), rendering time decreased from 0.046s (21.6 FPS) to 0.00089s (1114 FPS), an acceleration of more than 50 times [S1].
*   **Memory Complexity:** Reduces GPU memory requirements by only processing visible points [S1]. Standard 3DGS failed on full KITTI-4 (approx. 36.3 million points) due to memory constraints, while this method succeeded on the same hardware (48 GB GPU) [S1].
*   **Measured Performance:** On KITTI-4-reduced, PSNR improved from 19.61 to 28.57, SSIM from 0.58 to 0.83, and LPIPS from 0.57 to 0.23 [S1].
*   **Strengths:** Enables optimization and rendering of very large scenes (tens of millions of points) that exceed standard GPU memory [S1]. Significantly faster rendering speeds [S1].
*   **Limitations:** Performance may degrade in scenes with sparse coverage (e.g., fast-moving cameras) where standard 3DGS underperforms due to limited scene coverage [S1].
*   **When to Use:** Large-scale scenes with dense initial point clouds (e.g., LiDAR scans) where standard 3DGS fails due to memory or is too slow [S1].
*   **When Not to Use:** Scenes where the initial point cloud is sparse and requires densification to fill gaps, as the method deactivates densification due to its reliance on dense accumulated LiDAR data [S1].

## Background
The method was introduced in the paper "CE-NPBG: Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes" (2025) [S1]. It addresses the scalability issues of 3D Gaussian Splatting when applied to large-scale autonomous driving datasets like KITTI-360 [S1]. The authors observed that standard 3DGS blends many unseen points, leading to unnecessary computation and memory usage [S1]. By introducing a connectivity relationship graph to filter visible points, they achieved better scene fitting and scalability [S1].

## Sources
[S1] CE-NPBG: Connectivity Enhanced Neural Point-Based Graphics for Novel View Synthesis in Autonomous Driving Scenes, https://doi.org/10.1109/cvprw67362.2025.00240, fetched 2026-10-29

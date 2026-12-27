# CADSplat

Also called: Sparse-View 3D Gaussian Splatting Aided by CAD Models

## Overview
CADSplat reconstructs photorealistic, geometrically accurate digital twins from sparse (< 15 views), wide-baseline posed images by regularizing 3D Gaussian Splatting with an explicit CAD shape prior [S1, unofficial]. Unlike methods relying on learned generative priors (e.g., InstantSplat, pixelSplat) or sibling geometry-constrained approaches, it anchors Gaussians to a parametric CAD surface and jointly optimizes a non-rigid deformation field to bridge CAD-to-physical mismatches [S1, unofficial].

## How it works
**Inputs:**
1. A set of $N$ input images ($N < 15$), assumed to be wide-baseline and posed (relative geometry approximately known or recovered) [S1, unofficial].
2. A library of CAD models (meshes) [S1, unofficial].
3. Segmented object silhouettes for each input image [S1, unofficial].

**Outputs:**
1. A set of 3D Gaussians $\{G_i\}$ anchored to a deformed CAD surface [S1, unofficial].
2. Optimized camera-to-object poses [S1, unofficial].
3. A non-rigid deformation field mapping the canonical CAD shape to the physical object [S1, unofficial].

**Data Structures:**
*   **CAD Mesh:** A triangular mesh $\mathcal{M}$ with vertices $\mathbf{V}$ and faces $\mathcal{F}$ [S1, unofficial].
*   **Gaussian Primitives:** A fixed set of Gaussians $\{G_i\}_{i=1}^M$ initialized on the surface of $\mathcal{M}$, retaining standard 3DGS parameters: mean $\boldsymbol{\mu}_i$, covariance $\boldsymbol{\Sigma}_i$ (rotation $\mathbf{R}_i$, scale $\mathbf{S}_i$), opacity $\alpha_i$, and spherical harmonic coefficients $\mathbf{c}_i$ for color [S1, unofficial].
*   **Deformation Network:** A neural network $D_\theta$ that takes a point on the CAD surface and returns a displacement vector [S1, unofficial].
*   **Pose Parameters:** A global Sim(3) transformation (scale, rotation, translation) or per-camera corrections [S1, unofficial].

**Algorithm Steps:**

1.  **CAD Retrieval and Silhouette Registration:** Render silhouettes from all CAD models in the library from various viewpoints, match the segmented silhouettes of the input images against the rendered CAD silhouettes, and select the best-matching CAD model with its associated camera-to-object poses [S1, unofficial]. This step provides only coarse accuracy (median rotation error ~6.2°, position error ~18.6% on SCO-CAD) [S1, unofficial].
2.  **Initialization:** Position the selected CAD mesh at the intersection of the cameras' viewing directions and rescale it to cover the same surface area as the ground-truth silhouettes [S1, unofficial]. Anchor the initial set of 3D Gaussians to the surface of this CAD mesh [S1, unofficial].
3.  **Geometric Warmup (Mask Alignment):** Optimize the camera-to-object pose and the deformation field $D_\theta$ using only silhouette (mask) alignment loss [S1, unofficial]. This prevents the appearance optimization from fitting texture to a misregistered surface, which causes reconstruction collapse [S1, unofficial].
4.  **Joint Optimization:** Optimize three components simultaneously: (1) 3DGS parameters ($\boldsymbol{\mu}_i, \mathbf{R}_i, \mathbf{S}_i, \alpha_i, \mathbf{c}_i$), (2) camera-to-object registration via a global Sim(3) transformation (or per-camera corrections for datasets with inaccurate calibration like MVMC), and (3) the deformation field $D_\theta$ to account for machining tolerances, wear, or design differences [S1, unofficial].
5.  **Regularization:** Apply SH neighbor smoothness by pulling each splat's spherical harmonic coefficients toward those of its 20 canonical-neighbor splats to remove high-frequency color changes in unobserved views [S1, unofficial]. Apply splat dropout to ensure splats occluded in training views but visible in held-out views still receive an optimization signal [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def CADSplat_Training(input_images, silhouettes, cad_library):
    # 1. Retrieval & Coarse Registration
    best_cad_mesh, initial_poses = match_silhouettes(input_images, silhouettes, cad_library)
    
    # 2. Initialization
    best_cad_mesh = position_at_center(best_cad_mesh, input_images)
    best_cad_mesh = rescale_to_mask_area(best_cad_mesh, silhouettes)
    gaussians = anchor_gaussians_to_mesh(best_cad_mesh)
    deformation_net = init_deformation_network()
    pose_params = init_pose_params(initial_poses)
    
    # 3. Geometric Warmup (Mask Alignment)
    for step in range(WARMUP_STEPS):
        deformed_mesh = deform_mesh(best_cad_mesh, deformation_net)
        rendered_silhouettes = render_silhouettes(deformed_mesh, pose_params)
        loss_mask = compute_silhouette_loss(rendered_silhouettes, silhouettes)
        update_params(deformation_net, pose_params, loss_mask)
        
    # 4. Joint Optimization
    for step in range(TOTAL_STEPS):
        deformed_mesh = deform_mesh(best_cad_mesh, deformation_net)
        gaussians = update_gaussian_positions(gaussians, deformed_mesh)
        rendered_image = render_3dgs(gaussians, pose_params)
        loss_photo = compute_photo_loss(rendered_image, input_images)
        neighbors = find_canonical_neighbors(gaussians, k=20)
        loss_sh_smooth = compute_sh_smoothness_loss(gaussians, neighbors)
        active_gaussians = apply_splat_dropout(gaussians)
        loss = loss_photo + LAMBDA_SH * loss_sh_smooth
        update_params(gaussians, pose_params, deformation_net, loss)
        
    return gaussians, pose_params, deformation_net

def match_silhouettes(input_images, silhouettes, cad_library):
    # Render silhouettes from CAD library viewpoints, match against input silhouettes, return best CAD mesh and initial poses
    pass

def position_at_center(mesh, input_images):
    # Translate mesh to intersection of camera viewing directions
    pass

def rescale_to_mask_area(mesh, silhouettes):
    # Scale mesh uniformly to match ground-truth mask surface area
    pass

def anchor_gaussians_to_mesh(mesh):
    # Sample points on mesh surface, initialize Gaussian means and covariances (based on surface normal/tangent)
    pass

def init_deformation_network():
    # Initialize neural network D_theta
    pass

def init_pose_params(initial_poses):
    # Initialize Sim(3) or per-camera pose parameters
    pass

def deform_mesh(mesh, net):
    # For each vertex v, compute v' = v + net(v), return new mesh
    pass

def update_gaussian_positions(gaussians, deformed_mesh):
    # Move Gaussian means to corresponding points on deformed mesh
    pass

def render_silhouettes(mesh, pose_params):
    # Render binary silhouettes of mesh using pose parameters
    pass

def compute_silhouette_loss(rendered, target):
    # Compute IoU or BCE loss between rendered and target silhouettes
    pass

def update_params(*networks, loss):
    # Perform gradient descent step on all provided networks/parameters [G]
    pass

def render_3dgs(gaussians, pose_params):
    # Standard 3DGS alpha-blending rasterization using Gaussians and pose parameters [G]
    pass

def compute_photo_loss(rendered, target):
    # Compute L1/SSIM loss between rendered and target images [G]
    pass

def find_canonical_neighbors(gaussians, k):
    # Find k nearest neighbors in canonical (undeformed) space
    pass

def compute_sh_smoothness_loss(gaussians, neighbors):
    # Compute MSE between SH coefficients of each splat and its neighbors
    pass

def apply_splat_dropout(gaussians):
    # Randomly mask out a subset of splats for this training step
    pass
```

**Parameters:**
*   **Input View Count:** $< 15$ views. Performance degrades gracefully to as few as 3 views [S1, unofficial].
*   **SH Neighbor Count:** 20 canonical neighbors [S1, unofficial].
*   **Camera Calibration:** Wide-baseline, posed. Not necessarily perfectly pre-calibrated [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **CAD Mismatch:** The matched CAD model rarely matches the physical object perfectly due to tolerances or wear. Without the deformation field, this causes ghosting [S1, unofficial].
*   **Misregistration:** Silhouette-based registration is coarse. Without the geometric warmup phase, texture fitting to a misregistered surface causes reconstruction collapse (PSNR drops to ~18.88) [S1, unofficial].
*   **Pose Accuracy:** For datasets with inaccurate calibration (e.g., MVMC), per-camera pose corrections are necessary in addition to global Sim(3) [S1, unofficial].
*   **View Count Dependency:** CAD initialization is superior to sphere initialization in sparse regimes (3 views). However, with 9-13 views, sphere initialization becomes competitive or slightly superior, as photometric signals are rich enough for the deformation field to carve the object [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** On SCO-CAD with 3 views, CAD initialization yields PSNR 20.710 vs 19.312 for sphere, and IoU 0.929 vs 0.879 [S1, unofficial]. On SCO-CAD full budget, sphere initialization yields PSNR 23.535 vs 23.239 for CAD, and IoU 0.946 vs 0.942 [S1, unofficial]. Deformation alone (no pose opt) achieves PSNR 22.92 and IoU 0.941, within 0.3 dB of the full method [S1, unofficial]. Pose optimization alone (no deformation) achieves PSNR 22.67 [S1, unofficial]. Without mask alignment, reconstruction collapses to PSNR 18.88 and IoU 0.784 [S1, unofficial]. SH neighbor smoothness increases PSNR from 22.93 to 23.13 and reduces mLPIPS from 0.039 to 0.032 [S1, unofficial]. On NeRS MVMC dataset, CADSplat achieves PSNR 18.7, SSIM 0.767, LPIPS 0.157, outperforming NeRS (PSNR 16.5) and CADSim (PSNR 17.7) [S1, unofficial].
*   **Scaling:** The method is designed for sparse views. It degrades gracefully to 3 views [S1, unofficial].
*   **Strengths:** Provides geometric disambiguation under occlusion; enables applications like markerless AR registration and part label transfer; robust to sparse inputs [S1, unofficial].
*   **Limitations:** Requires access to a CAD model library; relies on silhouette segmentation; deformation field may struggle if the CAD model is categorically wrong (e.g., a bottle instead of a fire hydrant), though it can bridge category-level gaps [S1, unofficial].

## Background
CADSplat was introduced in 2026 by researchers from the Digital Future Lab, Flanders Make, and Hasselt University [S1, unofficial]. It addresses the problem of reconstructing digital twins from sparse, wide-baseline images where traditional 3DGS fails due to lack of geometric constraints [S1, unofficial]. It builds on [Scene Representation and Geometry Constraints](15421-scene-representation-and-geometry-constraints.md) by introducing an explicit CAD prior [S1, unofficial]. It differs from generative priors (pixelSplat, MVSplat) and learned priors (InstantSplat) by using an explicit, object-specific CAD model [S1, unofficial]. Applications include markerless augmented reality registration, per-image object pose estimation, physical simulations, and transfer of part labels from design to reconstruction [S1, unofficial].

## Sources
[S1] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)

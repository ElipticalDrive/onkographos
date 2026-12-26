# Camera Group Optimization Pipeline
## Overview
The Camera Group Optimization Pipeline partitions a camera dataset into spatially coherent groups to optimize geometry and appearance in parallel [S1]. It minimizes mutual occlusion during gradient computation by heuristically gathering cameras that are close to each other [S1]. The method applies specialized loss functions and regularization schedules tailored to specific geometric priors, such as CAD models [S2, unofficial], mirror planes [S3, unofficial], or texture-degraded surfaces [S4, unofficial].

## How it works
The pipeline partitions cameras into groups and optimizes them in parallel or sequence, applying domain-specific regularization and loss terms [S1]. It builds on the shared principles of [Domain-Specific Optimization Pipelines](22012-domain-specific-optimization-pipelines.md).

### Inputs and Outputs
*   **Inputs:** A set of $N$ images $\{I_j\}_{j=1}^N$ with associated intrinsics/extrinsics (or initial estimates), and a scene representation (e.g., 3D Gaussians or signed ray distance functions) [S1][S2, unofficial].
*   **Outputs:** Optimized scene parameters (positions, colors, opacities, or depth maps) and refined camera poses/intrinsics [S1][S2, S3, unofficial].

### Data Structures
*   **Camera Groups:** A partitioning of the camera set $\{1, \dots, N\}$ into $G$ groups $\mathcal{G}_1, \dots, \mathcal{G}_G$ [S1].
*   **Scene Representation:**
    *   *SRDF-based:* Depth maps $d_{ij}$ for each ray $r_{ji}$ [S1].
    *   *3DGS-based:* Gaussian primitives $g_i$ defined by center $\mu_i \in \mathbb{R}^3$, scaling $s_i \in \mathbb{R}^3$, rotation quaternion $q_i \in \mathbb{R}^4$, opacity $\alpha_i \in \mathbb{R}$, and spherical harmonic coefficients for color [S2, unofficial].
*   **Auxiliary Statistics (Optional):**
    *   *VTC/Local-PCA:* Pre-computed statistics for texture consistency [S4, unofficial].
    *   *Mirror Plane:* Estimated plane equation and virtual camera poses [S3, unofficial].

### Algorithm Steps
1.  **Group Formation:** Partition cameras into $G$ groups. Heuristically gather cameras that are spatially close to each other to minimize occlusions during joint optimization [S1].
2.  **Initialization:** Initialize scene parameters based on the variant: 3D Gaussians sampled on a retrieved CAD mesh [S2, unofficial], or a scene initialized with standard 3D-GS regularization on the full training image dataset [S3, unofficial].
3.  **Optimization Loop:** Iterate through epochs or stages. For each stage:
    *   **Group Iteration:** Iterate over camera groups $\mathcal{G}_g$.
    *   **Ray Sampling:** For each ray $r_{ji}$ in foreground pixels (defined by silhouettes or masks), sample points along the ray [S1]. *SRDF Variant:* Sample around current depth $d_{ij}$ with offset $o$ and density [S1]. *3DGS Variant:* Project Gaussians and splat to screen [S2, unofficial].
    *   **Rendering:** Compute rendered image $\hat{C}$ and/or alpha channel $\hat{\alpha}$ [S1][S2, unofficial].
    *   **Loss Computation:** Compute domain-specific loss (see Subtopics) [S1][S2, S3, S4, unofficial].
    *   **Gradient Update:** Back-propagate gradients using autodiff (e.g., PyTorch) to update scene parameters and/or camera poses [S1][S2, unofficial].
    *   **Regularization:** Apply geometric or physical constraints (e.g., depth/normal regularization, mirror plane consistency) [S3, S4, unofficial].
4.  **Progressive Refinement:** Enable or disable specific parameters (e.g., deformation networks, virtual cameras) based on iteration count or convergence [S2, S3, unofficial].

### Formulas
*   **SRDF Shape Energy:** Combines SRDF consistency and photo-consistency [S1].
*   **Mirror Plane Prediction Loss ($L_{mpp}$):**
    $$ L_{mpp} = L_{rgb}(\hat{C}_{pred,r}, C'_{gt}) + \lambda_n L_n + \lambda_s L_{smooth} + \lambda_{pc} L_{pc} $$
    where $L_{rgb}$ is RGB loss, $L_n$ is normal loss, $L_{smooth}$ is smoothness loss, and $L_{pc}$ is photo-consistency loss [S3, unofficial].
*   **Virtual Camera Optimization Loss ($L_{vco}$):** Used to refine mirror plane via virtual camera pose [S3, unofficial]. The exact formula is not given in the sources.

### Parameters
*   **Group Size ($K$):** Number of cameras per group. Typical values: $K \in [4, 10]$ [S1].
*   **Sampling Offset ($o$):** Interval $[d_{ij} - o, d_{ij} + o]$ for ray sampling [S1].
*   **Regularization Weights:** $\lambda_s = 0.01, \lambda_n = 0.005$ (typical for mirror optimization) [S3, unofficial].
*   **Warmup Iterations:** 3,000–6,000 iterations for geometric warmup before enabling deformation/photometric stages [S2, unofficial].

### Edge Cases and Pitfalls
*   **Occlusion:** If groups are not spatially coherent, mutual occlusion can lead to incorrect gradient directions [S1].
*   **Degenerate Input:** Low-texture or dark occlusions (e.g., drumheads) may require specific regularization or texture-consensus constraints [S4, unofficial].
*   **Mirror Ambiguity:** Incorrect mirror plane estimation can lead to artifacts; requires progressive training to converge [S3, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def camera_group_optimization(cameras, scene_type, groups, stages):
    # Initialization based on variant
    if scene_type == "3DGS":
        gaussians = [Gaussian(center=[0.0]*3, scale=[1.0]*3, rot=[1.0,0,0,0], alpha=0.5, sh=[0.0]*9) for _ in range(1000)] # [S2, unofficial]
    elif scene_type == "SRDF":
        depth_maps = {cam.id: [0.0] * (cam.width * cam.height) for cam in cameras} # [S1]
    else:
        gaussians = [Gaussian() for _ in range(1000)] # [G]

    for stage in stages:
        warmup_end = 3000 if stage.name == "Geometric_Warmup" else 0 # [S2, unofficial]
        for epoch in range(stage.epochs):
            for group in groups:
                for cam_idx in group:
                    camera = cameras[cam_idx]
                    rays = get_foreground_rays(camera, stage.mask)
                    sample_points = []
                    for r in rays:
                        if scene_type == "SRDF":
                            d = depth_maps[cam_idx][r.pixel]
                            sample_points.extend(sample_interval(r, d, stage.offset, stage.density)) # [S1]
                        else:
                            sample_points.append([r.origin[j] + r.direction[j] * stage.sample_distance for j in range(3)])

                    rendered_image, rendered_alpha = render_splats(gaussians, sample_points, camera)

                    loss = compute_stage_loss(rendered_image, rendered_alpha, camera, stage)

                    # Gradient update
                    loss.backward()
                    optimizer_step(gaussians, lr=stage.lr)
                    optimizer_zero_grad()

                    # Regularization & Constraints
                    if stage.apply_regularization:
                        apply_depth_normal_regularization(gaussians, stage.lambda_n, stage.lambda_s) # [S3, unofficial]
                    if stage.enable_mirror:
                        apply_mirror_plane_consistency(gaussians, stage.mirror_plane) # [S3, unofficial]
                    if stage.enable_texture:
                        apply_vtc_local_pca_constraints(gaussians, stage.vtc_stats, stage.pca_stats) # [S4, unofficial]
                    if stage.enable_shrinkage:
                        apply_candidate_residual_shrinkage(gaussians, stage.mask) # [S4, unofficial]
                    if stage.enable_consensus:
                        apply_consensus_inheritance_extension(gaussians) # [S4, unofficial]

# Helper definitions
class Gaussian:
    def __init__(self, center=[0,0,0], scale=[1,1,1], rot=[1,0,0,0], alpha=0.5, sh=[0]*9):
        self.center = center; self.scale = scale; self.rot = rot; self.alpha = alpha; self.sh = sh
class Ray:
    def __init__(self, origin, direction, pixel):
        self.origin = origin; self.direction = direction; self.pixel = pixel
def get_foreground_rays(camera, mask):
    return [Ray(camera.origin, camera.direction, i) for i in range(len(mask)) if mask[i] > 0] # [G]
def sample_interval(ray, depth, offset, density):
    points = []
    for t in [depth - offset + i*(2*offset)/(density-1) for i in range(density)]:
        points.append([ray.origin[j] + ray.direction[j]*t for j in range(3)])
    return points # [G]
def render_splats(gaussians, points, camera):
    return [0.0]*3, 0.5 # [G]
def compute_stage_loss(rendered, alpha, camera, stage):
    return sum((r - t)**2 for r, t in zip(rendered, camera.target)) # [G]
def optimizer_step(params, lr):
    for p in params: p.center = [c - lr*0.1 for c in p.center] # [G]
def optimizer_zero_grad(): pass # [G]
def apply_depth_normal_regularization(params, ln, ls): pass # [G]
def apply_mirror_plane_consistency(params, plane): pass # [G]
def apply_vtc_local_pca_constraints(params, vtc, pca): pass # [G]
def apply_candidate_residual_shrinkage(params, mask): pass # [G]
def apply_consensus_inheritance_extension(params): pass # [G]
```

## Subtopics

### [Photometric Camera Optimization](23131-photometric-camera-optimization.md)
Photometric Camera Optimization refines camera poses and focal lengths by minimizing a direct photometric objective between rendered and observed RGB images. It distinguishes itself from pose-only methods by jointly optimizing focal parameters and employing robust kernels to regularize updates around initialized values.

### Optimization Pipeline
This variant uses a two-stage approach: Stage 1 (Geometric Warmup) optimizes deformation field, camera correction, and 3DGS parameters using only alpha channel loss against ground truth masks [S2, unofficial]. Stage 2 (Photometric Finetuning) recovers view-dependent appearance by optimizing 3DGS attributes using RGB loss against masked photographs [S2, unofficial]. The deformation network is enabled after 3,000–6,000 iterations to refine geometry [S2, unofficial].

### Progressive Training Schedule
This variant partitions training into four stages: Stage 1 initializes the scene with standard 3DGS regularization [S3, unofficial]. Stage 2 activates depth/normal regularization and mirror plane prediction loss [S3, unofficial]. Stage 3 estimates the mirror plane and optimizes virtual camera poses while disabling Gaussian attribute gradients [S3, unofficial]. Stage 4 fine-tunes Gaussian attributes for both reflective and non-reflective regions [S3, unofficial].

### Joint Optimization Procedure
This variant pre-computes VTC and local-PCA statistics for texture consistency [S4, unofficial]. The iteration loop back-propagates joint loss, applies a Center-Gradient Direction Operator, and handles outside-mask leakage with a candidate residual-shrinkage module [S4, unofficial]. It enables a Consensus-Inheritance Extension on the densification backend [S4, unofficial].

## Operating characteristics
*   **Pre-computation Overhead:** $O(N N_v)$ for VTC and $O(N K d^2)$ for local-PCA statistics [S4, unofficial].
*   **Training-stage Overhead:** Per-Gaussian weight lookups and 3x3 matrix multiplications [S4, unofficial].
*   **Strengths:** Minimizes occlusion during gradient computation [S1]. Handles CAD alignment [S2, unofficial], mirror reflections [S3, unofficial], and texture degradation [S4, unofficial].
*   **Limitations:** Requires heuristic grouping by proximity [S1]. Requires stage-specific activation schedules for deformation networks or virtual cameras [S2, S3, unofficial].

## Background
The concept of grouping cameras for optimization originates from multi-view reconstruction techniques that seek to minimize occlusion effects [S1]. It has been adapted to differentiable rendering and 3D Gaussian Splatting to handle specific challenges such as CAD model alignment [S2, unofficial], mirror reflections [S3, unofficial], and texture degradation [S4, unofficial].

## Sources
[S1] Multi-View Reconstruction Using Signed Ray Distance Functions (SRDF), https://doi.org/10.1109/cvpr52729.2023.01602, fetched 2026-10-26
[S2] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
[S3] Gaussian Splatting in Mirrors: Reflection-Aware Rendering via Virtual Camera Optimization, https://doi.org/10.48550/arxiv.2410.01614, fetched 2026-10-26 (unofficial)
[S4] Visibility-Aware Texture Consensus and Local Structural Constraints for 3D Gaussian Reconstruction in Texture- Degraded Scenes, https://doi.org/10.21203/rs.3.rs-10727268/v1, fetched 2026-10-26 (unofficial)

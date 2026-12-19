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
*   **Virtual Camera Optimization Loss ($L_{vco}$):** Used to refine mirror plane via virtual camera pose [S3, unofficial].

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
def camera_group_optimization(cameras, scene, groups, stages):
    # Initialization based on variant
    if scene.representation == "3DGS":
        scene.gaussians = sample_gaussians_on_mesh(scene.cad_mesh) # [S2, unofficial]
    elif scene.representation == "SRDF":
        scene.depth_maps = initialize_depth_maps(cameras) # [S1]
    else:
        scene = initialize_standard_3dgs(cameras) # [G]

    for stage in stages:
        # Stage configuration (e.g., enable deformation network after warmup)
        warmup_end = 3000 if stage.name == "Geometric_Warmup" else 0 # [S2, unofficial]
        for epoch in range(stage.epochs):
            for group in groups:
                for cam_idx in group:
                    camera = cameras[cam_idx]
                    # Ray sampling for foreground pixels
                    rays = get_foreground_rays(camera, scene.mask)
                    sample_points = []
                    for r in rays:
                        if scene.representation == "SRDF":
                            d = scene.depth_maps[cam_idx][r.pixel]
                            # Sample around current depth with offset o and density
                            sample_points.extend(sample_interval(r, d, offset=stage.offset, density=stage.density)) # [S1]
                        else:
                            sample_points.append(r.origin + r.direction * stage.sample_distance)

                    # Rendering
                    rendered_image, rendered_alpha = render_splats(scene, sample_points, camera)

                    # Loss computation
                    loss = compute_stage_loss(rendered_image, rendered_alpha, camera, stage)

                    # Gradient update
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()

                    # Regularization & Constraints
                    if stage.apply_regularization:
                        apply_depth_normal_regularization(scene, stage.lambda_n, stage.lambda_s) # [S3, unofficial]
                    if stage.enable_mirror:
                        apply_mirror_plane_consistency(scene, stage.mirror_plane) # [S3, unofficial]
                    if stage.enable_texture:
                        apply_vtc_local_pca_constraints(scene, stage.vtc_stats, stage.pca_stats) # [S4, unofficial]
                    if stage.enable_shrinkage:
                        apply_candidate_residual_shrinkage(scene, stage.mask) # [S4, unofficial]
                    if stage.enable_consensus:
                        apply_consensus_inheritance_extension(scene) # [S4, unofficial]

# Helper definitions
def sample_gaussians_on_mesh(mesh):
    return [Gaussian(center=mesh.sample_point()) for _ in range(N)] # [G]

def initialize_depth_maps(cameras):
    return {cam.id: np.zeros(cam.resolution) for cam in cameras} # [G]

def initialize_standard_3dgs(cameras):
    return Scene(representation="3DGS", gaussians=standard_initialization(cameras)) # [G]

def get_foreground_rays(camera, mask):
    return [camera.generate_ray(i, j) for i, j in zip(*np.where(mask > 0))] # [G]

def sample_interval(ray, depth, offset, density):
    points = []
    for t in np.linspace(depth - offset, depth + offset, density):
        points.append(ray.origin + ray.direction * t)
    return points # [G]

def render_splats(scene, points, camera):
    return camera.project_and_blend(scene, points) # [G]

def compute_stage_loss(rendered, target, camera, stage):
    return stage.loss_function(rendered, target) # [G]

def apply_depth_normal_regularization(scene, lambda_n, lambda_s):
    scene.apply_gradient_penalty(lambda_n, lambda_s) # [G]

def apply_mirror_plane_consistency(scene, mirror_plane):
    scene.enforce_plane_constraints(mirror_plane) # [G]

def apply_vtc_local_pca_constraints(scene, vtc_stats, pca_stats):
    scene.apply_texture_consensus(vtc_stats, pca_stats) # [G]

def apply_candidate_residual_shrinkage(scene, mask):
    scene.shrink_outside_mask_residuals(mask) # [G]

def apply_consensus_inheritance_extension(scene):
    scene.update_consensus_statistics() # [G]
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
*   **Time Complexity:** Grouping reduces the effective batch size per gradient step [S1]. Pre-computation of statistics adds $O(N N_v)$ for VTC and $O(N K d^2)$ for local-PCA overhead [S4, unofficial].
*   **Memory Complexity:** Scales with the scene representation (e.g., number of Gaussians) [S2, unofficial]. Grouping does not significantly increase memory compared to full-batch optimization [S1].
*   **Performance:** Optimizes geometry and appearance in parallel [S1].
*   **Strengths:** Minimizes occlusion during gradient computation [S1]. Handles CAD alignment [S2, unofficial], mirror reflections [S3, unofficial], and texture degradation [S4, unofficial].
*   **Limitations:** Requires heuristic grouping by proximity [S1]. Requires progressive stage transitions [S2, S3, unofficial].

## Background
The concept of grouping cameras for optimization originates from multi-view reconstruction techniques that seek to minimize occlusion effects [S1]. It has been adapted to differentiable rendering and 3D Gaussian Splatting to handle specific challenges such as CAD model alignment [S2, unofficial], mirror reflections [S3, unofficial], and texture degradation [S4, unofficial].

## Sources
[S1] Multi-View Reconstruction Using Signed Ray Distance Functions (SRDF), https://doi.org/10.1109/cvpr52729.2023.01602, fetched 2026-10-26
[S2] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
[S3] Gaussian Splatting in Mirrors: Reflection-Aware Rendering via Virtual Camera Optimization, https://doi.org/10.48550/arxiv.2410.01614, fetched 2026-10-26 (unofficial)
[S4] Visibility-Aware Texture Consensus and Local Structural Constraints for 3D Gaussian Reconstruction in Texture- Degraded Scenes, https://doi.org/10.21203/rs.3.rs-10727268/v1, fetched 2026-10-26 (unofficial)

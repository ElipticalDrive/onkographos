# TetWeave Optimization Pipeline

Also called: TetWeave implicit surface reconstruction, TetWeave training

## Overview
The TetWeave Optimization Pipeline is a gradient-based mesh optimization method that extracts isosurfaces from on-the-fly Delaunay tetrahedral grids using differentiable rasterization to compute image-space loss and automatic differentiation to optimize point positions and spherical harmonic coefficients [S1][S2, unofficial]. It reconstructs a target 3D mesh from 2D multi-view images (mask, depth, normals) by jointly optimizing a set of 3D points, their scalar field (SDF) values, and spherical harmonic coefficients [S2, unofficial]. Unlike its sibling [TetWeave Late-Stage Optimization](2583-tetweave-late-stage-optimization.md), which fixes the grid topology and point positions to refine only SDF and SH coefficients, the main pipeline dynamically updates the tetrahedral grid topology via periodic re-tetrahedralization during the optimization process [S1][S2, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   Multi-view target images containing mask ($M_{\text{gt}}$), depth ($D_{\text{gt}}$), and normal maps ($N_{\text{gt}}$) [S1][S2, unofficial].
*   Camera parameters for each view [S2, unofficial].
*   Configuration parameters: `spherical_harmonics.degree`, `accumulation_delaunay`, `resampling_dict`, `sampling_method`, and loss weights [S2, unofficial].

**Outputs:**
*   Optimized 3D point positions ($x_{\text{nx3}}$) [S2, unofficial].
*   Optimized SDF values ($sdf$) [S2, unofficial].
*   Optimized spherical harmonic coefficients ($sh\_coefficients$) [S2, unofficial].
*   Final mesh geometry extracted via Marching Tetrahedra [S2, unofficial].

### Data Structures
The optimization maintains three primary learnable parameters, all implemented as `torch.nn.Parameter` with `requires_grad=True` [S2, unofficial]:

1.  **Point Positions ($x_{\text{nx3}}$):**
    *   Shape: $(N, 3)$
    *   Content: 3D coordinates of $N$ points.
    *   Initialization: Random points in a ball of radius $\sqrt{3}$ [S2, unofficial].

2.  **SDF Values ($sdf$):**
    *   Shape: $(N,)$
    *   Content: Scalar field values at each point.
    *   Initialization: Random values [S2, unofficial].

3.  **Spherical Harmonic Coefficients ($sh\_coefficients$):**
    *   Shape: $(N, \text{num\_coeff})$
    *   Content: SH coefficients per point for shading/color encoding.
    *   $\text{num\_coeff} = (\text{degree} + 1)^2$, where `degree` is between 0 and 4 [S2, unofficial].
    *   Initialization: Random values [S2, unofficial].

### Algorithm Steps

1.  **Initialization:**
    *   Initialize $x_{\text{nx3}}$, $sdf$, and $sh\_coefficients$ as described above [S2, unofficial].
    *   Create AdamW optimizers for each parameter set with learning rates `lr_sdf`, `lr_x_nx3`, and `lr_sh` [S2, unofficial].
    *   Initialize tetrahedral grid by calling `self.tetweave(x_nx3, sdf, sh_coefficients, degree)` to obtain initial vertices, faces, and tetrahedra [S2, unofficial].

2.  **Main Stage Optimization:**
    *   Iterate for `conf.optimization.main_stage.iter` iterations [S2, unofficial].
    *   **Topological Update:** If `iter % accumulation_delaunay == 0`, re-tetrahedralize the points by calling `self.tetweave(x_nx3, sdf, sh_coefficients, degree)` which updates the mesh topology [S2, unofficial].
    *   **Mesh Extraction:** Compute the mesh vertices and faces using Marching Tetrahedra: `vertices, faces = self.tetweave.marching_tetrahedra(x_nx3, tetrahedra, sdf, sh_coefficients, degree)` [S2, unofficial].
    *   **Rendering:** Render the mesh using a differentiable rasterizer (e.g., Nvdiffrast) to obtain rendered buffers: mask ($M$), depth ($D$), and normals ($N$) [S1][S2, unofficial].
    *   **Loss Computation:** Compute the total loss as the sum of reconstruction and regularization terms [S1][S2, unofficial]:
        $$ \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recons}} + \mathcal{L}_{\text{reg}} $$
        
        **Reconstruction Loss ($\mathcal{L}_{\text{recons}}$):**
        $$ \mathcal{L}_{\text{recons}} = \lambda_M \|M - M_{\text{gt}}\| + \lambda_D \|M_{\text{gt}}(D - D_{\text{gt}})\|^2 + \lambda_N \|M_{\text{gt}}(N - N_{\text{gt}})\|^2 $$
        Where $\lambda_M, \lambda_D, \lambda_N$ are weights [S1]. In implementation, these are computed as:
        *   `mask_loss`: `(buffers['mask'] - target_mask).abs().mean() * mask_reg` [S2, unofficial].
        *   `depth_loss`: `(((buffers["depth"] - (target_depth)) * target_mask)**2 + 1e-8).sum(-1).sqrt().mean() * depth_reg` [S2, unofficial].
        *   `normal_loss`: `(((buffers['normals_face'] - (target_normals)) * target_mask)**2 + 1e-8).sum(-1).sqrt().mean() * normal_reg` [S2, unofficial].
        Note: $10^{-8}$ is added before square root in depth and normal losses to prevent NaN/inf [S2, unofficial].

        **Regularization Loss ($\mathcal{L}_{\text{reg}}$):**
        $$ \mathcal{L}_{\text{reg}} = \mathcal{L}_{\text{sdf\_reg}} + \mathcal{L}_{\text{ODT}} + \mathcal{L}_{\text{fairness}} $$
        *   **SDF Regularization:** Encourages smooth SDF fields [S2, unofficial]. The weight decays over time:
            $$ \text{sdf\_weight} = \text{sdf\_reg} - (\text{sdf\_reg} - \text{sdf\_reg}/20) \cdot \min(1.0, 4.0 \cdot t_{\text{iter}}) $$
            where $t_{\text{iter}} = \text{iter} / \text{total\_iter}$ [S2, unofficial].
            $$ \mathcal{L}_{\text{sdf\_reg}} = \text{loss.sdf\_reg\_loss}(sdf, \text{edges}) \cdot \text{sdf\_weight} $$
            [S2, unofficial].
        *   **ODT (Optimal Delaunay Triangulation) Loss:** Improves edge chamfer distance and triangle quality [S1].
            $$ \mathcal{L}_{\text{ODT}} = \text{loss.E\_ODT}(x_{\text{nx3}}, \text{tetrahedra}) \cdot \text{ODT\_reg} $$
            [S2, unofficial].
        *   **Triangle Angle Fairness:** Reduces small-angle percentages and improves aspect ratio [S1].
            $$ \mathcal{L}_{\text{fairness}} = \text{loss.triangle\_angle\_fairness}(vertices, faces) \cdot \text{triangle\_angle\_fairness\_reg} $$
            [S2, unofficial].

    *   **Backpropagation:** Compute gradients w.r.t. $x_{\text{nx3}}$, $sdf$, and $sh\_coefficients$ using autograd [S1]. Update parameters using their respective AdamW optimizers [S2, unofficial].
    *   **Resampling:** If `iter` is in `resampling_dict`, resample points to increase density based on `sampling_method` ("functional_density" or "error_density_gt") [S2, unofficial]. This involves concatenating new points to existing tensors and reassigning optimizer param groups to avoid stale gradients [S2, unofficial].

3.  **Late Stage Optimization:**
    *   Iterate for the remaining iterations [S2, unofficial].
    *   Fix point positions ($x_{\text{nx3}}$) and tetrahedral grid topology [S2, unofficial].
    *   During the late stage, only $sdf$ and $sh\_coefficients$ are optimized [S2, unofficial].
    *   Compute mesh via `MarchingTetrahedra` and render for loss computation [S2, unofficial].
    *   Backpropagate and update only SDF and SH coefficients [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def tetweave_optimization_pipeline(points_init, sdf_init, sh_coeff_init, 
                                   target_masks, target_depths, target_normals, 
                                   cameras, config):
    # 1. Initialization
    x_nx3 = torch.nn.Parameter(points_init)  # Shape (N, 3)
    sdf = torch.nn.Parameter(sdf_init)       # Shape (N,)
    sh_coefficients = torch.nn.Parameter(sh_coeff_init)  # Shape (N, num_coeff)
    
    # Create optimizers
    opt_x = torch.optim.AdamW([x_nx3], lr=config.lr_x_nx3)
    opt_sdf = torch.optim.AdamW([sdf], lr=config.lr_sdf)
    opt_sh = torch.optim.AdamW([sh_coefficients], lr=config.lr_sh)
    
    # Initial tetrahedralization using the main TetWeave function [S2, unofficial]
    vertices, faces, tetrahedra = tetweave(x_nx3, sdf, sh_coefficients, config.spherical_harmonics.degree)
    
    num_main_iters = config.optimization.main_stage.iter
    num_late_iters = config.optimization.late_stage.iter
    total_iters = num_main_iters + num_late_iters
    
    for iter in range(total_iters):
        # Fetch target data for current view(s)
        target_mask = target_masks[iter % len(target_masks)]
        target_depth = target_depths[iter % len(target_depths)]
        target_normals = target_normals[iter % len(target_normals)]
        camera = cameras[iter % len(cameras)]
        
        # Main Stage: Update topology periodically [S2, unofficial]
        if iter < num_main_iters:
            if iter % config.accumulation_delaunay == 0:
                vertices, faces, tetrahedra = tetweave(x_nx3, sdf, sh_coefficients, config.spherical_harmonics.degree)
            
            # Resampling if configured [S2, unofficial]
            if iter in config.resampling_dict:
                x_nx3, sdf, sh_coefficients = resample_points(
                    x_nx3, sdf, sh_coefficients, tetrahedra, 
                    config.sampling_method, config.resampling_dict[iter]
                )
                # [G]: Reassign optimizer param groups to new tensors to avoid stale gradients.
        else:
            # Late Stage: Fix point positions [S2, unofficial]
            x_nx3.requires_grad = False
            
        # Mesh Extraction [S2, unofficial]
        vertices, faces = marching_tetrahedra(x_nx3, tetrahedra, sdf, sh_coefficients, config.spherical_harmonics.degree)
        
        # Rendering [S1][S2, unofficial]
        buffers = render_mesh(vertices, faces, camera, config.resolution)
        rendered_mask = buffers['mask']
        rendered_depth = buffers['depth']
        rendered_normals = buffers['normals_face']
        
        # Loss Computation [S1][S2, unofficial]
        mask_loss = (rendered_mask - target_mask).abs().mean() * config.mask_reg
        depth_loss = (((rendered_depth - target_depth) * target_mask)**2 + 1e-8).sum(-1).sqrt().mean() * config.depth_reg
        normal_loss = (((rendered_normals - target_normals) * target_mask)**2 + 1e-8).sum(-1).sqrt().mean() * config.normal_reg
        
        t_iter = iter / total_iters
        sdf_weight = config.sdf_reg - (config.sdf_reg - config.sdf_reg/20) * min(1.0, 4.0 * t_iter)
        sdf_reg_loss = compute_sdf_regularization(sdf, tetrahedra) * sdf_weight
        
        odt_loss = compute_odt_energy(x_nx3, tetrahedra) * config.ODT_reg
        fairness_loss = compute_triangle_angle_fairness(vertices, faces) * config.fairness_reg
        
        total_loss = mask_loss + depth_loss + normal_loss + sdf_reg_loss + odt_loss + fairness_loss
        
        # Backpropagation [S1]
        opt_x.zero_grad()
        opt_sdf.zero_grad()
        opt_sh.zero_grad()
        
        total_loss.backward()
        
        opt_x.step()
        opt_sdf.step()
        opt_sh.step()

def tetweave(points, sdf, sh_coeffs, degree):
    # Computes Delaunay tetrahedra and extracts initial mesh [S2, unofficial]
    tetrahedra = compute_delaunay_tetrahedra(points)
    vertices, faces = marching_tetrahedra(points, tetrahedra, sdf, sh_coeffs, degree)
    return vertices, faces, tetrahedra

def marching_tetrahedra(points, tetrahedra, sdf, sh_coeffs, degree):
    # Extracts vertices and faces from tetrahedra using SDF and SH coefficients [G]
    return vertices, faces

def render_mesh(vertices, faces, camera, resolution):
    # Differentiable rasterization (e.g., Nvdiffrast) to render mask, depth, normals [S1]
    return buffers

def resample_points(points, sdf, sh_coeffs, tetrahedra, method, target_count):
    # Resamples points based on importance function or error density [S2, unofficial]
    return new_points, new_sdf, new_sh_coeffs

def compute_sdf_regularization(sdf, tetrahedra):
    # Computes SDF regularization loss based on edge differences [S2, unofficial]
    return loss_value

def compute_odt_energy(points, tetrahedra):
    # Computes Optimal Delaunay Triangulation energy [S2, unofficial]
    return loss_value

def compute_triangle_angle_fairness(vertices, faces):
    # Computes triangle angle fairness loss [S2, unofficial]
    return loss_value
```

### Parameters
*   **`accumulation_delaunay`**: Integer. Frequency (in iterations) to re-tetrahedralize points. Controls how often the mesh topology is updated [S2, unofficial].
*   **`spherical_harmonics.degree`**: Integer. Degree of SH used for color/feature encoding. Must be between 0 and 4. Determines `num_coeff = (degree + 1)**2` [S2, unofficial].
*   **`resampling_dict`**: Dictionary mapping iteration numbers to target point counts. Triggers resampling when `iter` matches a key [S2, unofficial].
*   **`sampling_method`**: String. Resampling strategy. Options: "functional_density" or "error_density_gt" [S2, unofficial].
*   **`mask_reg`, `depth_reg`, `normal_reg`**: Floats. Weights for mask, depth, and normal losses [S2, unofficial].
*   **`sdf_reg`, `ODT_reg`, `fairness_reg`**: Floats. Weights for SDF regularization, ODT, and triangle angle fairness losses [S2, unofficial].
*   **`lr_sdf`, `lr_x_nx3`, `lr_sh`**: Floats. Learning rates for SDF, point positions, and SH coefficients [S2, unofficial].

### Edge Cases and Pitfalls
*   **NaN/Inf in Losses:** Depth and normal losses add $10^{-8}$ before square root to prevent NaN/inf from zero denominators or negative values [S2, unofficial].
*   **Stale Gradients during Resampling:** Resampling dynamically increases point count by concatenating new tensors. Optimizer param groups must be updated to avoid stale gradients [S2, unofficial].
*   **Co-planarity:** Unconverged SDF representations frequently produce co-planar configurations in the final site distribution, which are not supported by some Delaunay libraries (e.g., gDel3D) [S3]. A small CVT regularization term can prevent this [S3].
*   **Local Minima:** For symmetric shapes (e.g., torus), a rotated camera view may be necessary to break symmetry and avoid local minima [S4].
*   **Artifacts from High Point Count:** Increasing the number of points to achieve more detailed meshes can lead to artifacts [S1].
*   **Underconstrained Problems:** Underconstrained reconstruction problems produce noisy geometry; TetWeave's high adaptivity prioritizes local detail over global regularization [S1].

## Subtopics

### Voromesh Co-planarity Prevention
A variant that applies a very small Centroidal Voronoi Tessellation (CVT) regularization term during mesh extraction to prevent co-planarity of sites [S3]. This is necessary because unconverged SDF representations frequently produce co-planar configurations that are not supported by gDel3D [S3]. This increases runtime because Delaunay triangulation must be recomputed at every iteration [S3]. As an alternative, CGAL can be used for mesh extraction to handle co-planar configurations [S3].

### Implicit Surface Optimization
A method for fitting an image of a torus using an implicit surface parameterized by spheres, demonstrating handling of topology changes [S4]. It supports two parameterizations: Swept Sphere (ring radius $r_2$, sphere radius $r_1$) and Random Spheres (union of 200 spheres with individual radii and 2-D positions) [S4]. The loss is mean-absolute error between rendering and target, optimized with Adam for 400 iterations [S4]. Unlike MeshSDF, which uses a deep neural network latent code, this method does not rely on a DNN to compute gradients, allowing any implicit surface parameterization evaluable on a grid [S4]. A rotated camera view is required for the swept sphere to break symmetry [S4].

### Photogrammetry multi-stage optimization
A three-stage gradient-based reconstruction pipeline for photogrammetry that progressively refines geometry and background grids to handle ambiguous inversion problems [S1]. It initializes TetWeave's point cloud using precomputed blue noise sampling and constructs a tetrahedral grid via Delaunay triangulation [S1]. The main stage updates point positions and SDF values to extract a coarse mesh [S1]. An adaptive grid of 8K points is then fitted around the coarse mesh [S1]. The late stage optimizes only SDF values to refine high-frequency details and eliminate artifacts, with a gentle introduction of background grid optimization [S1]. Spherical harmonics are disabled to reduce degrees of freedom [S1]. Increasing point count can lead to artifacts [S1].

### Adaptive Meshing / Resampling
A resampling strategy that computes an importance function $h$ over a voxel grid decomposition of the current reconstructed shape [S1]. If adaptive, $h$ is based on rendering errors of the normal map [S1]. Points are resampled according to $h$ [S1]. Configurations include: $h: p \to 1$ (uniform), $h: p \to |p_z - 1|$ (axis-wise variation), and $h: p \to |p|$ (radial) [S1]. Uniform sampling underperforms on sharp features, yielding worse ECD, EF1, and higher percentages of inaccurate normals compared to adaptive sampling [S1].

### Shading-based Refinement
A refinement step that optimizes vertex colors and lighting models to recover realistic surface textures using a differentiable deferred shading pipeline [S5]. It rasterizes the mesh to yield per-pixel triangle indices and barycentric coordinates, then interpolates vertex albedo and vertex spherical harmonics [S5]. The irradiance equation is $B(i, \mathbf{n}) = \rho(i)S(\mathbf{n}) + \beta(i)$, where $\beta(i)=0$ [S5]. Shading is modeled as $S(\mathbf{n}) = \sum_{k=1}^4 l_k \mathbf{n}$, using four first-order SH coefficients [S5]. The loss is $\mathcal{L}_{shading} = \|B(i, \mathbf{n}) - I\|_2^2$ [S5]. Learning rates are 0.01 for vertex colors and 0.001 for spherical harmonics [S5].

## Operating characteristics

*   **Time Complexity:** The main bottleneck is the Delaunay tetrahedralization, which must be recomputed every `accumulation_delaunay` iterations [S2, unofficial]. This increases runtime, especially if resampling is frequent [S3].
*   **Memory Complexity:** Memory usage scales with the number of points $N$ and tetrahedra $T$ [G]. Resampling increases $N$, requiring more memory for parameters and gradients [S2, unofficial].
*   **Measured Performance:** TetWeave achieves better quality regarding novel lighting and novel view synthesis compared to methods like NVDiffRec [S1]. It reduces vertex count by 36% while preserving reconstruction quality due to triangle fairness regularization [S1]. ODT energy improves edge chamfer distance by over 10% [S1].
*   **Scaling:** The method scales with the number of views and resolution. Adaptive sampling allows concentrating points in high-curvature regions, improving efficiency for detailed features [S1].
*   **Strengths:** High adaptivity, ability to handle topology changes, good reconstruction quality, and flexibility in importance function design [S1, S4].
*   **Limitations:** Computationally expensive due to frequent Delaunay triangulation and differentiable rendering. Prone to artifacts in underconstrained problems or with excessive point counts [S1]. Requires careful tuning of regularization weights and learning rates [S2, unofficial].
*   **When to Use:** Suitable for high-quality 3D reconstruction from multi-view images where geometry and shading accuracy are critical, and computational resources are available [S1][S2, unofficial].
*   **When Not to Use:** Not suitable for real-time applications or when computational efficiency is paramount [G]. May produce noisy results in highly ambiguous inversion problems without multi-stage refinement [S1].

## Background

The TetWeave Optimization Pipeline was introduced in the paper "TetWeave: Isosurface Extraction using On-The-Fly Delaunay Tetrahedral Grids for Gradient-Based Mesh Optimization" [S1]. It builds on the concept of using on-the-fly Delaunay tetrahedral grids for gradient-based mesh optimization, allowing for flexible point positions while ensuring the grid is embedded [S1]. The method was developed to address limitations in existing differentiable rendering pipelines, such as NVDiffRec and DMTet, particularly in handling ambiguous inversion problems and achieving high-quality novel view synthesis [S1]. The pipeline has been applied to photogrammetry and other 3D reconstruction tasks, demonstrating its effectiveness in refining high-frequency details and eliminating artifacts [S1].

## Sources

[S1] TetWeave: Isosurface Extraction using On-The-Fly Delaunay Tetrahedral Grids for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2505.04590v2, fetched 2026-10-26
[S2] AlexandreBinninger/TetWeave, https://github.com/AlexandreBinninger/TetWeave, fetched 2026-10-27 (unofficial)
[S3] DCCVT: Differentiable Clipped Centroidal Voronoi Tessellation, https://arxiv.org/abs/2601.13603v1, fetched 2026-10-26
[S4] Differentiable Surface Rendering via Non-Differentiable Sampling, https://doi.org/10.1109/iccv48922.2021.00603, fetched 2026-10-26
[S5] HVOFusion: Incremental Mesh Reconstruction Using Hybrid Voxel Octree, https://doi.org/10.24963/ijcai.2024/757, fetched 2026-10-26
[S6] Tetrahedron Splatting for 3D Generation, https://arxiv.org/abs/2406.01579v2, fetched 2026-10-27

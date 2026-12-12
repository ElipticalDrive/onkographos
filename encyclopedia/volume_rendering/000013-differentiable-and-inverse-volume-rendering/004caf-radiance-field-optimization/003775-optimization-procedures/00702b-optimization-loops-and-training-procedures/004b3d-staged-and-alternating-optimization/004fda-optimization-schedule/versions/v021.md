# Optimization Schedule

Also called: Staged Optimization, Multi-Stage Training Schedule

## Overview
Optimization schedules in differentiable volume rendering decompose inverse problems into sequential stages to improve convergence stability and final reconstruction quality [S1, S2, S3, S4]. Unlike single-stage optimization which attempts to fit all scene parameters simultaneously, these methods progressively introduce degrees of freedom or adjust learning dynamics [S2]. This approach distinguishes itself from naive gradient descent by mitigating local minima in geometry and material estimation [S2] and handling ill-posed problems such as uncalibrated camera poses or dynamic scene reconstruction where global transport effects are present [S1, S3].

## How it works
The specific implementation of the optimization schedule varies significantly depending on the scene representation (e.g., 3D Gaussians, volumetric density, or displacement maps) and the target application (e.g., static novel view synthesis, fluid reconstruction, or dynamic driving scenes) [S1, S2, S3, S4]. The following sections detail the distinct schedules defined in the source literature.

### Gaussian Optimization Schedule
This schedule is designed for jointly estimating camera poses, geometry, and illumination from unconstrained real-world image collections [S1]. It addresses the problem of decomposing complex scenes captured under varying backgrounds and illuminations where ground-truth poses are unavailable or noisy [S1].

**Inputs and Outputs:**
*   **Inputs:** Unconstrained image collection, initial coarse camera pose estimates, initial Gaussian primitives [S1].
*   **Outputs:** Optimized camera poses, Gaussian parameters (position, scale, rotation, opacity, color), and illumination parameters [S1].

**Data Structures:**
*   **Gaussian Primitives:** Each primitive $i$ has position $\mathbf{p}_i$, scale $\mathbf{s}_i$, rotation $\mathbf{R}_i$, opacity $\alpha_i$, and spherical harmonics coefficients for color [S1].
*   **Optimizer:** Adam [S1].

**Steps:**
1.  **Coarse Alignment (1,000 iterations):**
    *   Initialize the scene with coarse camera poses and Gaussian primitives [S1].
    *   Optimize the initial parameters to align the scene roughly with the input images [S1].
    *   Set the initial opacity of Gaussians based on the number of views $N_v$: $\alpha = 0.6$ for $N_v=2$, $\alpha = 0.5$ for $N_v=3$, and $\alpha = 0.35$ for $N_v=4$ [S1]. This decrease ensures gradient propagation and better alignment [S1].
2.  **Regularized Optimization (13,000 iterations total):**
    *   **Phase 1 (First 8,000 iterations):**
        *   Keep the rotation matrix $\mathbf{R}$ of all Gaussians fixed as the identity matrix [S1].
        *   Optimize scale $\mathbf{s}$ according to Equation 9 in [S1] (Note: Equation 9 is not provided in the source text, but the constraint is explicit) [S1].
        *   Optimize position and other parameters [S1].
    *   **Phase 2 (Remaining 5,000 iterations):**
        *   Freely optimize both rotation $\mathbf{R}$ and scale $\mathbf{s}$ using the objective function [S1].
        *   Continue optimizing position, opacity, and color parameters [S1].

**Parameters:**
*   **Optimizer:** Adam [S1].
*   **Iterations:** 1,000 (Coarse) + 13,000 (Regularized) = 14,000 total [S1].
*   **Opacity Initialization:** Based on the number of views as described above [S1].

**Edge Cases and Pitfalls:**
*   **Noisy Initialization:** The schedule is specifically designed to handle high-frequency texture reconstruction and coarse pose initialization where methods like BARF fail due to excessive noise [S1].
*   **Gradient Propagation:** Initial opacity must be decreased with the number of views to ensure gradients propagate effectively during the coarse alignment phase [S1].

### Multi-scale Shape Optimization
This schedule is used for inverse rendering problems involving the reconstruction of geometry and materials (displacement maps and reflectance textures) from a set of photographs [S2]. It avoids local minima by progressively increasing the degrees of freedom [S2].

**Inputs and Outputs:**
*   **Inputs:** Set of calibrated photographs (4-7 views), initial mesh with similar shape/topology [S2].
*   **Outputs:** Optimized displacement map, reflectance texture, and potentially camera parameters if uncalibrated [S2].

**Data Structures:**
*   **Mesh:** Base mesh with topology similar to the target object [S2].
*   **Displacement Map:** Scalar field representing height deviations from the base mesh [S2].
*   **Reflectance Texture:** Color/BRDF map representing surface appearance [S2].

**Steps:**
1.  **Initialization:**
    *   Initialize the scene with a mesh whose shape and topology are similar to the target object [S2].
    *   Assign a constant displacement map (zero displacement) and a constant texture [S2].
2.  **Gradient Descent with Progressive Refinement:**
    *   Perform gradient descent using momentum, learning rate decay, and a maximum step size in parameter space [S2].
    *   Use the CIELAB $\Delta E$ distance metric for the loss function [S2].
    *   **Progression:** Every 40 steps, transition to finer resolutions of the displacement and reflectance textures [S2].
    *   **Constraint:** Ensure that the reflectance texture resolution is below that of the displacement maps at the beginning of the optimization [S2]. This prioritizes shape reconstruction over texture details, reducing ambiguities where incorrect shapes could be explained by high-resolution reflectance textures [S2].
3.  **Termination:**
    *   Stop after 300 to 500 optimization steps [S2].

**Parameters:**
*   **Optimization Steps:** 300 to 500 [S2].
*   **Resolution Update Frequency:** Every 40 steps [S2].
*   **Samples per Pixel:** 16 for optimization rendering [S2].
*   **Path Pairs per Pixel:** 8 [S2].
*   **Number of Views:** 4 to 7 [S2].
*   **Loss Metric:** CIELAB $\Delta E$ [S2].
*   **Optimizer Settings:** Momentum, learning rate decay, max step size [S2].

**Edge Cases and Pitfalls:**
*   **Local Minima:** Naive gradient descent gets stuck in local minima; the multi-scale approach is required to find good solutions for inherently ambiguous problems [S2].
*   **Texture/Shape Ambiguity:** If reflectance resolution is too high too early, the optimizer may fit texture noise instead of correct geometry [S2].

### Hyperparameter Schedule
This schedule is applied to fluid reconstruction using global transport, specifically handling the optimization of density and velocity fields [S3].

**Inputs and Outputs:**
*   **Inputs:** Sequence of images (e.g., 120 frames), background subtraction masks [S3].
*   **Outputs:** Optimized density fields $\rho_t, \rho_{t+1}$ and velocity fields [S3].

**Data Structures:**
*   **Density Field:** Voxel grid representing density $\rho$ [S3].
*   **Velocity Field:** Voxel grid representing velocity [S3].

**Steps:**
1.  **Pre-optimization:**
    *   Optimize the velocity of the first frame [S3].
    *   Scale the velocity parameters 4 times through the sequence: $14 \rightarrow 18 \rightarrow 21 \rightarrow 25 \rightarrow 30$ [S3].
2.  **Coupled Phase:**
    *   Synchronize the optimization of density and velocity [S3].
    *   Scale the parameters an additional 8 times through the sequence: $30 \rightarrow 36 \rightarrow 43 \rightarrow 51 \rightarrow 62 \rightarrow 74 \rightarrow 88 \rightarrow 106 \rightarrow 128$ [S3].
3.  **Resolution Handling:**
    *   The first frame velocity optimization operates on a lower resolution than the densities $\rho_t, \rho_{t+1}$ [S3].
    *   Densities are temporarily down-sampled (with filtering) to match the resolution of the velocity during this phase [S3].

**Parameters:**
*   **Velocity Scaling Sequence (Pre):** 14, 18, 21, 25, 30 [S3].
*   **Velocity/Density Scaling Sequence (Coupled):** 30, 36, 43, 51, 62, 74, 88, 106, 128 [S3].
*   **Regularization:** No smoothness regularization is used for density or velocity [S3].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Naive back-propagation of a full sequence requires significant memory; this schedule helps manage the optimization dynamics, though memory reduction techniques (like checkpointing) are still relevant [S3].
*   **Background Color:** A colored background (e.g., RGB(0,127,255)) helps recover correct density in shadowed regions compared to a black background [S3].

### Adaptive Optimization Schedule
This schedule is used in compositional sparse voxel rasterization (e.g., DrivingVoxels) to dynamically manage octree subdivision and pruning based on convergence metrics [S4].

**Inputs and Outputs:**
*   **Inputs:** Dynamic driving scene images, initial multi-octree structure (foreground assets $\{O_i\}$ and background $O_{bg}$) [S4].
*   **Outputs:** Optimized voxel densities, colors, and octree structure [S4].

**Data Structures:**
*   **Foreground Octrees $\{O_i\}$:** Active throughout training, subdividing independently [S4].
*   **Background Octree $O_{bg}$:** Subject to deactivation and pruning [S4].

**Steps:**
1.  **Convergence Monitoring:**
    *   Monitor structural rendering improvements every 1,000 iterations using $\Delta SSIM = SSIM_t - SSIM_{t-1000}$ [S4].
2.  **Background Deactivation:**
    *   Once $\Delta SSIM$ falls below a threshold $\epsilon$, deactivate background octree ($O_{bg}$) subdivision [S4].
3.  **Pruning Cycles:**
    *   Perform two pruning cycles on the background octree, totaling 2,000 iterations, to eliminate residual low-density voxels [S4].
4.  **Refinement Phase:**
    *   Execute a final 3,000-iteration refinement phase with frozen subdivision and pruning for the background [S4].
5.  **Foreground Maintenance:**
    *   Keep foreground asset octrees $\{O_i\}$ active, bypassing early deactivation, and allow them to subdivide independently throughout training to accommodate their longer optimization window [S4].

**Parameters:**
*   **Monitoring Interval:** 1,000 iterations [S4].
*   **Pruning Duration:** 2,000 iterations (2 cycles) [S4].
*   **Refinement Duration:** 3,000 iterations [S4].
*   **Convergence Threshold:** $\epsilon$ (value not specified in sources) [S4].

**Edge Cases and Pitfalls:**
*   **Sky Boundary:** Enforce maximum global ray transmittance via a mean squared error (MSE) objective: $\mathcal {L}_{\text {sky}} = \frac {1}{|\mathcal {M}_{\text {sky}}|} \sum _{i \in \mathcal {M}_{\text {sky}}} (T_{\text {final}, i} - 1)^2$ [S4]. This ensures background primitives are penalized within the sky dome, routing background color generation exclusively through the 2D environment map [S4].

## Subtopics

### [SAMURAI Optimization Schedule](18655-samurai-optimization-schedule.md)
The SAMURAI optimization schedule is a staged training procedure for jointly estimating camera poses, geometry (shape), Bidirectional Reflectance Distribution Functions (BRDF), and illumination from unconstrained real-world image collections. It solves the problem of decomposing complex scenes captured under varying backgrounds and illuminations where ground-truth poses are unavailable or noisy. It distinguishes itself from alternatives like BARF by using a camera multiplexing strategy and specific fading weights ($\lambda$) to handle coarse pose initialization and high-frequency texture reconstruction, which BARF fails to do accurately when initialization is too noisy.

### Multi-scale shape optimization
A schedule for inverse rendering that reconstructs geometry and materials from photographs by progressively increasing the resolution of displacement and reflectance textures every 40 steps [S2]. It is chosen when naive gradient descent gets stuck in local minima due to ambiguities between shape and texture [S2]. It differs from other schedules by explicitly decoupling the resolution of shape (displacement) and material (reflectance) parameters to prioritize geometry reconstruction [S2].

### Hyperparameter Schedule
A schedule for fluid reconstruction using global transport that scales velocity and density parameters through specific sequences (14→30 for pre-optimization, 30→128 for coupled phase) [S3]. It is chosen for dynamic fluid scenes where density and velocity must be synchronized [S3]. It differs from other schedules by using explicit scaling sequences for parameters rather than learning rate decay, and by temporarily down-sampling densities to match velocity resolution [S3].

### Adaptive Optimization Schedule
A schedule that dynamically determines convergence to deactivate background octree subdivision and prune low-density voxels, while keeping foreground asset octrees active [S4]. It is chosen for dynamic driving scene reconstruction using compositional sparse voxel rasterization [S4]. It differs from other schedules by using $\Delta SSIM$ monitoring to trigger structural changes (pruning/deactivation) rather than fixed iteration counts for all components [S4].

## Operating characteristics
*   **Time Complexity:** Varies by schedule. The Gaussian schedule takes 14,000 iterations [S1]. Multi-scale shape optimization takes 300-500 steps [S2]. The hyperparameter schedule scales with frame count (e.g., 120 frames) [S3]. The adaptive schedule includes dynamic pruning phases [S4].
*   **Memory Complexity:** Multi-scale shape optimization uses 16 samples per pixel and 8 path pairs per pixel [S2]. The hyperparameter schedule notes that naive back-propagation requires significant memory, implying the schedule helps manage but does not eliminate this cost [S3].
*   **Strengths:** Improves convergence in non-convex optimization problems [S1, S2]. Handles noisy initialization [S1]. Reduces shape/texture ambiguity [S2]. Manages dynamic scene complexity [S4].
*   **Limitations:** Requires careful tuning of schedule parameters (iterations, scaling sequences, thresholds) [S1, S2, S3, S4]. May increase total training time due to staged nature [S1, S4].
*   **When to Use:** Use when naive optimization fails to converge or produces poor quality results [S2]. Use when camera poses are uncalibrated [S1]. Use when reconstructing dynamic scenes with distinct foreground/background components [S4].
*   **When Not to Use:** Use for simple, well-initialized static scenes where single-stage optimization suffices.

## Background
*   **Gaussian Optimization:** Originated from the CoherentGS paper [S1]. It addresses the limitations of existing NeRF-based approaches for sparse view synthesis [S1].
*   **Multi-scale Shape Optimization:** Originated from the paper "Reparameterizing discontinuous integrands for differentiable rendering" [S2]. It addresses the problem of inverse rendering getting stuck in local minima [S2].
*   **Hyperparameter Schedule:** Originated from the paper "Global Transport for Fluid Reconstruction with Learned Self-Supervision" [S3]. It addresses the memory and convergence challenges of optimizing full sequences via back-propagation [S3].
*   **Adaptive Optimization Schedule:** Originated from the DrivingVoxels paper [S4]. It builds on the ascending loss schedule of SVRaster [S4]. It addresses the need for dynamic scene reconstruction with compositional sparse voxel rasterization [S4].

## Sources
[S1] CoherentGS: Sparse Novel View Synthesis with Coherent 3D Gaussians, https://doi.org/10.1007/978-3-031-73404-5_2, fetched 2026-10-27
[S2] Reparameterizing discontinuous integrands for differentiable rendering, https://doi.org/10.1145/3355089.3356510, fetched 2026-10-26
[S3] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
[S4] DrivingVoxels: Compositional Sparse Voxel Rasterization for Dynamic Driving Scene Reconstruction, https://doi.org/10.48550/arxiv.2606.23031, fetched 2026-10-26

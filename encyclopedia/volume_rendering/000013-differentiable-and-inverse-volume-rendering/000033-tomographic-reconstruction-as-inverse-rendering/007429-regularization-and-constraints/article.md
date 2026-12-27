# Regularization and Constraints


## Overview
Regularization and Constraints are techniques applied during tomographic reconstruction and inverse rendering to stabilize the optimization process, suppress noise, and enforce physical or geometric plausibility when the problem is ill-posed or under-constrained [G]. Builds on [Tomographic reconstruction as inverse rendering](45-tomographic-reconstruction-as-inverse-rendering.md). They address the ambiguity inherent in recovering 3D structure from limited or noisy 2D projections by incorporating prior knowledge directly into the optimization objective [G]. What sets this family apart from standard iterative solvers is the explicit incorporation of priors—such as sparsity, smoothness, visual hulls, or physical laws—directly into the energy minimization objective, rather than relying solely on data fidelity [G].

## Shared principles
All methods in this family rely on the differentiability of the forward projection operator $\mathcal{P}$ and its adjoint (back-projection) $\mathcal{P}^T$ [G]. The core optimization problem is generally formulated as minimizing a loss function $\mathcal{L}$ between the measured sinogram $p$ and the rendered projection $\hat{p} = \mathcal{P}(x)$ of the current volume estimate $x$:

$$
\min_x \mathcal{L}(\mathcal{P}(x), p) + \lambda R(x)
$$

where $R(x)$ denotes a regularization term and $\lambda$ is a weighting factor [G].

The gradient of the loss with respect to the volume $x$ is computed via the chain rule:

$$
\frac{\partial \mathcal{L}}{\partial x} = \mathcal{P}^T \left( \frac{\partial \mathcal{L}}{\partial \hat{p}} \right)
$$

The term $\frac{\partial \mathcal{L}}{\partial \hat{p}}$ is the residual gradient in projection space (e.g., $p - \hat{p}$ for MSE), and $\mathcal{P}^T$ is the back-projection operator [G].

Key shared components include:
1.  **Forward Projection:** Ray marching through the volume representation (voxels, octrees, or neural fields) to compute line integrals of density/absorption coefficients [G].
2.  **Backward Projection (Adjoint):** Distributing the error from the 2D detector plane back into the 3D volume [G].
3.  **Optimization Loop:** An iterative process (e.g., gradient descent) that updates model parameters to minimize the combined loss function [G].

## Subtopics

### [Weighted Prior Based Reconstruction](17313-weighted-prior-based-reconstruction.md)
Weighted Prior Based Reconstruction is a tomographic reconstruction method that uses spatially varying weights to moderate the local influence of prior templates, allowing for the detection and accurate reconstruction of new structures in longitudinal scans while suppressing prior dominance in unchanged regions. Unlike existing prior-based methods that impose an inflexible constant weight, this method computes regional weights that temper the role of priors, preventing the suppression of new features in the test object. See [Weighted Prior Based Reconstruction](17313-weighted-prior-based-reconstruction.md).

### [FreeNeRF](17644-freenerf.md)
FreeNeRF is a NeRF variant that improves rendering performance with few training views by applying frequency regularization to control visible input frequencies and penalizing high-density regions near the camera to reduce floating artifacts. It achieves state-of-the-art performance on sparse-view datasets with minimal modifications to the standard NeRF architecture, without requiring additional pre-training, supervised signals, or computational overhead. See [FreeNeRF](17644-freenerf.md).

### [InfoNeRF](17849-infonerf.md)
InfoNeRF is an information-theoretic regularization technique for few-shot novel view synthesis that minimizes reconstruction inconsistency by imposing an entropy constraint on the density distribution along individual rays. It addresses two primary failures in few-shot neural rendering: noise and artifacts caused by insufficient viewpoints, and degenerate overfitting to seen views when training images are redundant. Unlike methods that rely on external data structures (voxels, meshes) or pretrained encoders, InfoNeRF is a generic plug-in regularizer that enforces scene compactness along rays and spatial smoothness across neighboring viewpoints without adding learnable parameters. See [InfoNeRF](17849-infonerf.md).

### [Per-voxel Per-material Offset Regularization](22909-per-voxel-per-material-offset-regularization.md)
Per-voxel Per-material Offset Regularization is a technique for discrete volume reconstruction that introduces continuous, per-voxel, per-material offset parameters to absorb local density variations and measurement errors in real-world CT data. It solves the problem of overlapping attenuation ranges caused by fabrication artifacts (e.g., in 3D-printed phantoms), allowing the optimizer to maintain correct discrete material assignments despite these variations. Unlike standard inverse path tracing with Total Variation (TV) regularization, which struggles to refine boundaries and produces intermediate material rings at non-adjacent attenuation transitions, this method absorbs local density variations without blurring boundaries, enabling crisp transitions between materials with overlapping or non-adjacent attenuation ranges. See [Per-voxel Per-material Offset Regularization](22909-per-voxel-per-material-offset-regularization.md).

### Normal Smoothness Constraint
- **Definition:** [S1] An adaptive constraint that ensures continuity of estimated surface normals in flat regions while preserving sharp features by weighting the normal difference based on albedo similarity.
- **Step:** [S1] Sample a perturbed point by adding uniform noise in the normalized 3D space with magnitude 0.01 to generate the neighbor point for $N_{near}$. [S1] Compute the edge-aware weight mask $M_i$ from the albedo color difference $\tau = \| c_i - c_j \|_2$. If $\tau \le \tau_n = 0.15$, set $M_i = 1.0$; otherwise, set $M_i = 0.05$ [S1].
- **Formula:** [S1] $L_{normalSM} = \frac{1}{N} \sum_{i=1}^{N} M_i \cdot \| N_{pi} - N_{near} \|$, where $N_{pi}$ is the surface normal at point $p$, $N_{near}$ is the normal at a randomly perturbed neighboring point, and $M_i$ is the edge-aware weight mask.
- **Parameter:** [S1] $\gamma_{sm}$: Weight for the normal smoothness term in the final objective function. Selected from {0.001, 0.005, 0.01}.
- **Pitfall:** [S1] Over-smoothing across edges: The mask $M_i$ weakens the constraint when local albedo differences indicate an edge (e.g., roofs, walls), preventing undesired smoothing across structural breaks.

### Visual Hull Constraint
- **Definition:** [S2] A hard constraint restricting density to the visual hull $H$ constructed from target views to avoid residual density and tomography artifacts in outer regions.
- **Step:** [S2] For single-view reconstruction, construct the hull using auxiliary image hulls created by rotating the original view around a symmetry axis of the physical setup. [S2] Allow free motions via Neumann boundary conditions for velocity $u$ in inflow regions.

### Plane Wave Expansion (PWE)
- **Definition:** [S3] A physical-model-based sound field reconstruction method implemented in MATLAB, optimized using Tikhonov regularization.
- **Step:** [S3] Sample plane wave directions at 2500 points distributed on a spherical surface in the wavenumber domain. [S3] Fix the magnitude of each wave vector to the wavenumber.
- **Parameter:** [S3] Regularization parameter for Tikhonov regularization: 50.

## Background
Regularization in tomography originated from the need to stabilize inverse problems, such as the Radon transform inversion, where noise amplification is a fundamental issue [G]. Early methods relied on analytical filters (e.g., Ram-Lak) which act as implicit high-frequency dampeners [G]. Iterative methods introduced explicit regularization terms like Total Variation (TV) to promote piecewise constant solutions [G]. In differentiable rendering and neural representations, regularization incorporates neural priors (e.g., frequency masking, entropy constraints) and physical constraints (e.g., visual hulls, transport equations) to handle sparse views and complex physics [G].

## Sources
[S1] Shading and Geometric Constraint Neural Radiance Field for DSM Reconstruction from Multi-View Satellite Images, https://doi.org/10.3390/rs18071091, fetched 2026-11-05
[S2] Global Transport for Fluid Reconstruction with Learned Self-Supervision, https://doi.org/10.1109/cvpr46437.2021.00168, fetched 2026-10-30
[S3] Data-driven volumetric reconstruction for optically measured sound field using physics-constrained 3D Gaussian splatting., https://doi.org/10.1121/10.0039344, fetched 2026-10-26

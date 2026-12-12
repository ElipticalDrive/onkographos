# Smoothness Priors

Also called: Geometric Smoothness Regularization, Gradient Smoothness Loss, SDF Total Variation Loss, Scene flow smoothness loss, Spatial and temporal smoothness priors

## Overview
Smoothness priors are regularization terms applied during training and inference to reduce surface noise and improve geometric smoothness in neural radiance fields and implicit surface representations [S1, unofficial][S2].

## Shared principles

## Subtopics

### Spatial and Temporal Smoothness Priors
A method used to regularize scene flow in dynamic scene representations [S2]. It enforces consistency of motion between neighboring points along camera rays over time [S2].
- **Definition**: Regularizes the scene flow field $s_t^0(x, t)$ by penalizing differences between neighboring points $x$ and $x_0$ along a ray $r$, weighted by their spatial proximity [S2].
- **Formula**: The smoothness loss for a ray $r$ is computed as:
  $$L_{sm}(r) = \sum_t \sum_x \exp\left(-2 \frac{|x - x_0|}{\sigma}\right) \left(s_t^0(x, t) - s_t^0(x_0, t)\right)^2$$
  where $x$ and $x_0$ are neighboring points along the camera ray $r$, $t$ indexes time steps, and $\sigma$ is a scaling factor [S2].
- **Usage**: Applied in dynamic scene reconstruction (e.g., SUDS) to ensure physically plausible motion [S2].

### Opacity and Normal Regularization Priors
Two loss terms applied during training to enforce physical plausibility of the learned occupancy and normal fields [S3, unofficial].
- **Definition**: $L_{opacity}$ constrains the opacity distribution, while $L_{normal}$ constrains the surface normals [S3, unofficial].
- **Pitfalls**: Removing $L_{opacity}$ causes smoke-like artifacts around cheeks and makes faces too flat/unatural. Removing $L_{normal}$ causes specular highlights, hollows, and messy checkerboard-like normal maps [S3, unofficial].

### Surface Fitting Loss (LFit)
A loss term improving surface smoothness by fitting surface points to a plane determined by depth and normal supervision, weighted by gradient-normal alignment confidence [S4].
- **Formula**:
  $$L_{Fit} = \sum_{p'_j \in s} w_j \times \eta_j \times ||\alpha x_j + \beta y_j + \gamma z_j + \mu||^2$$
  where $\alpha x + \beta y + \gamma z + \mu = 0$ is the equation of the plane representing the surface [S4].
- **Parameters**:
  - $[\alpha, \beta, \gamma, \mu]$: Plane parameters solved using Ground Truth (GT) depth $D_{kGT}(r)$ and GT normal $N_{kGT}(r)$ of ray $r$ [S4].
  - $\eta_j$: Confidence weight based on cosine distance between the SDF gradient and GT normal: $\eta_j = \cos(\nabla f_\theta(p'_j, e(p'_j)), N_{kGT}(r))$ [S4].
  - $w_j$: Mask from Depth Consistency loss (Eq. 10 in [S4]), ruling out points with large depth errors or out-of-view projections [S4].
- **Comparison**: Pushes points onto the plane more strongly if their gradient is well aligned with the GT normal [S4].

### Surface Tightness Regularization
A regularization term to ensure the surface is tight by minimizing the rendered variance image [S5].
- **Definition**: Replaces radiance $c_i$ with variance $\beta_i$ in the volume rendering integral to compute a scalar image $B$. The loss minimizes $B$ to be small, tightening the surface [S5].
- **Formula**:
  $$L_{surface} = \sum_{hw} (B_{hw} - B_{target})^2$$
  where $B_{target}$ is a target value (typically zero or small) [S5].
- **Usage**: Used in 3D GANs to enforce sharp, tight surfaces [S5].

### SDF Sharpness Regularization
A regularization term on the sigmoid sharpness parameter $s$ to ensure convergence of the SDF representation in complex urban scenes [S6].
- **Formula**:
  $$L_s = \frac{1}{s + \epsilon}$$
  where $s$ is the sharpness parameter and $\epsilon$ is a small constant [S6].
- **Comparison**: Unlike methods that manually fix $s$ to increment linearly, this uses a learnable $s$ with regularization to prevent non-convergence in large-scale scenes [S6].
- **Usage**: Applied in ViiNeuS for urban scene reconstruction [S6].

### Smoothness Loss
Applies a Laplacian loss in world coordinates to encourage smoothness [S7, unofficial].
- **Formula**: The Laplacian approximation is:
  $$\nabla^2 f(p'_i) \approx \frac{f(x'_i + 1, y'_i, z'_i) - 2f(p'_i) + f(x'_i - 1, y'_i, z'_i)}{h_L^2} + \partial_{yy} f + \partial_{zz} f$$
  The final smoothness loss is:
  $$L_{smooth} = \frac{1}{N_{samples}} \sum_{i=1}^{N_{samples}} \nabla^2 f(p'_i)^2$$
  where $h_L$ is the voxel size [S7, unofficial].
- **Parameters**:
  - Base weight $\lambda_s = 10^{-10}$ [S7, unofficial].
  - Decays by a factor of 0.25 every 2,000 iterations during coarse levels [S7, unofficial].
  - After resolution level 29 (iterations $\tau = 6,000$ to $8,000$), stop decaying and keep $\lambda_s$ fixed while applying the loss in the parent–child hierarchy [S7, unofficial].
  - For Tanks-and-Temples datasets, $L_{smooth}$ is kept active until $\tau = 10,000$ without further decay [S7, unofficial].
- **Usage**: Applied in voxel-based SDF reconstruction methods [S7, unofficial].

### Gradient Noise (GN) Metric
A metric quantifying the magnitude of noise reduction achieved by gradient smoothing during optimization [S8].
- **Formula**:
  $$GN = \frac{1}{N} \sum_{t=1}^{T} \| g_t^{smoothed} - g_t^{unsmoothed} \|_2^2$$
  where $g_t^{smoothed}$ is the gradient at iteration $t$ after applying smoothing algorithms, and $g_t^{unsmoothed}$ is the raw gradient [S8].
- **Usage**: Used to evaluate the effectiveness of gradient smoothing in physics-based differentiable rendering [S8].

### Geometry-Aware Smoothness Regularization
A regularization term applied across face-adjacent voxels that penalizes the difference between their local density-gradient normals, weighted by shared face area and distance [S9, unofficial].
- **Formula**:
  $$\mathcal{L}_{\text{smooth}} = \sum_{(\alpha, \beta) \in \mathcal{N}} \omega_{\alpha\beta} \|\nabla \sigma_\alpha - \nabla \sigma_\beta\|_2^2$$
  where $\mathcal{N}$ is the set of face-neighbor voxel pairs, $\nabla \sigma_\alpha$ and $\nabla \sigma_\beta$ are the normalized density gradients of the two neighboring voxels, and $\omega_{\alpha\beta}$ is a geometry-aware edge weight determined by the shared face area and the distance between voxel centers [S9, unofficial].
- **Usage**: Applied in LiDAR-visual mapping methods [S9, unofficial].

### SVO Priors
A set of regularization losses applied to SVO (Sparse Voxel Octree) node parameters to enforce local smoothness in 3D space, smoothness along the Level-of-Detail (LoD) dimension, and zero opacity/radiance for sparse models to prevent clutter [S10, unofficial].
- **Formulas**:
  - Local 3D smoothness:
    $$l_{3D}(\{n_j\}) = \lambda_{3D} \cdot \sum_{n_j} \sum_{n_k \in N_6(n_j)} l_1(f(\mathbf{x}_j, d_j) - f(\mathbf{x}_k, d_j))$$
    where $l_1$ is the smooth Huber loss function, $N_6(n_j)$ are the six axis-aligned neighbors of node $n_j$, $\mathbf{x}_j$ is the center of node $n_j$, and $d_j$ is its depth within the tree [S10, unofficial].
  - LoD smoothness:
    $$l_{\text{LOD}}(\{n_j\}) = \lambda_{\text{LOD}} \cdot \sum_{n_j} l_1(f(\tilde{\mathbf{x}}_j, d_j) - f(\tilde{\mathbf{x}}_j, d_j + 1))$$
    where $\tilde{\mathbf{x}}_j$ is a random 3D position within the scope of node $n_j$ [S10, unofficial].
  - Zero opacity/radiance (sparsity):
    $$l_0(\{n_j\}) = \lambda_0 \cdot \sum_{n_j} l_1(\mathbf{f}(\tilde{\mathbf{x}}_j, d_j))$$
    which punishes deranging parameters by preferring zero density and radiance [S10, unofficial].
- **Usage**: Applied in Explicit Radiance Field Reconstruction (ERF) to regularize SVO node parameters for both opacity and radiance fields, and analogously to background cube map texels [S10, unofficial].

## Background
Early works like Voxurf introduced 3D convolution with Gaussian kernels and SDF total variation losses to stabilize voxel-based reconstructions [S1, unofficial]. Dynamic scene representations like SUDS adapted these concepts to scene flow fields, using spatial and temporal smoothness to ensure consistent motion [S2]. In generative models, opacity and normal priors were introduced to enforce physical plausibility of surfaces [S3, unofficial]. Tree-based representations like SVO in ERF extend these concepts to hierarchical structures, enforcing smoothness across neighbors and levels of detail [S10, unofficial].

## Sources
[S1] Voxurf: Voxel-based Efficient and Accurate Neural Surface Reconstruction, https://doi.org/10.48550/arxiv.2208.12697, fetched 2026-10-26 (unofficial)
[S2] SUDS: Scalable Urban Dynamic Scenes, https://doi.org/10.1109/cvpr52729.2023.01191, fetched 2026-10-26
[S3] Generative Occupancy Fields for 3D Surface-Aware Image Synthesis, https://doi.org/10.48550/arxiv.2111.00969, fetched 2026-10-29 (unofficial)
[S4] Sensing Surface Patches in Volume Rendering for Inferring Signed Distance Functions, https://doi.org/10.1609/aaai.v39i4.32426, fetched 2026-10-26
[S5] What You See is What You GAN: Rendering Every Pixel for High-Fidelity Geometry in 3D GANs, https://doi.org/10.1109/cvpr52733.2024.02148, fetched 2026-10-26
[S6] ViiNeuS: Volumetric Initialization for Implicit Neural Surface reconstruction of urban scenes with limited image overlap, https://hal.science/hal-05104965v1, fetched 2026-10-26
[S7] SVRecon: Sparse Voxel Rasterization for Surface Reconstruction, https://doi.org/10.48550/arxiv.2511.17364, fetched 2026-10-26 (unofficial)
[S8] Physics Based Differentiable Rendering for Inverse Problems and Beyond, https://doi.org/10.52783/jes.7210, fetched 2026-10-26
[S9] SpaRV: Sparse Radiance Voxels for Scalable Geometrically Consistent LiDAR-Visual Mapping and Rendering, https://doi.org/10.48550/arxiv.2610.25665, fetched 2026-10-26 (unofficial)
[S10] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)

# Surface and SDF-Based Representations

Also called: SDF-NeRF, Neural Implicit Surface, Signed Distance Field NeRF

## Overview
Surface and SDF-based representations replace the standard volume density $\sigma$ of NeRF with a Signed Distance Function (SDF) $s(\mathbf{x})$ or Unsigned Distance Function (UDF) $f_u(\mathbf{x})$ to explicitly model scene geometry as a zero-level set [S1, unofficial][S2]. This approach enables high-fidelity surface extraction and disentanglement of geometry from appearance, distinguishing it from sibling methods that rely on volumetric integration of neural densities [18458-explicit-mesh-and-surface-reconstruction.md].

## Shared principles
The core mechanism involves three steps: (1) predicting an SDF/UDF value from a neural network, (2) mapping this value to volume density $\sigma(\mathbf{x})$ or opacity $\alpha$, and (3) rendering via standard volumetric integration [18458-explicit-mesh-and-surface-reconstruction.md].

**SDF to Density Mapping**
The SDF $s(\mathbf{x})$ is transformed into density $\sigma$ such that high density occurs near $s(\mathbf{x}) \approx 0$ [G]. Common mappings include:
1.  **CDF-based (VolSDF/NeuS):** Uses the Cumulative Distribution Function of a Laplace or Gaussian distribution [G]. For NeuS, the transmittance is reparameterized to maximize slope at the zero-crossing [G]. VolSDF uses a specific mapping to bound quadrature error [S1, unofficial].
2.  **Softplus/Exponential (IDR/General):** $\sigma(\mathbf{x}) = \text{softplus}(-s(\mathbf{x})/\beta)$ or similar exponential forms, where $\beta$ controls the sharpness [G].
3.  **Piecewise Exponential (I2-SDF):**
    $$
    \sigma(\mathbf{x}) = 
    \begin{cases} 
    \frac{1}{\beta} \left( 1 - \exp\left(\frac{d(\mathbf{x})}{\beta}\right) \right) & \text{if } d(\mathbf{x}) < 0 \\
    \frac{1}{2\beta} \exp\left(-\frac{d(\mathbf{x})}{2\beta}\right) & \text{if } d(\mathbf{x}) \ge 0
    \end{cases}
    $$
    where $d(\mathbf{x})$ is the SDF and $\beta$ is a learnable sparsity parameter [18170-i2-sdf.md].

**Rendering**
The rendered color $\hat{C}(\mathbf{r})$ is computed using standard volume rendering:
$$ \hat{C}(\mathbf{r}) = \sum_{i=1}^{N} T_i \alpha_i \mathbf{c}_i $$
where $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [G].

**Geometry Regularization**
To ensure $s(\mathbf{x})$ is a true distance function, the Eikonal equation $\|\nabla s(\mathbf{x})\| = 1$ is enforced via a regularization loss $L_{eik}$ [18458-explicit-mesh-and-surface-reconstruction.md].

## Subtopics

### [I2-SDF](18170-i2-sdf.md)
A framework that jointly recovers shape, radiance, and material fields using a two-stage training scheme and surface-based differentiable Monte Carlo raytracing for intrinsic decomposition [18170-i2-sdf.md].

### [SDF-based Volume Rendering with Laplacian CDF](18174-sdf-based-volume-rendering-with-laplacian-cdf.md)
Renders geometry by predicting SDF $s$ and variance $\beta$, transforming $s$ to opacity via Laplacian CDF, and using inverse CDF sampling for tight surface extraction [18174-sdf-based-volume-rendering-with-laplacian-cdf.md].

### [Explicit Mesh and Surface Reconstruction](18458-explicit-mesh-and-surface-reconstruction.md)
Extracts explicit polygonal meshes from implicit fields, bypassing ray marching by mapping neural outputs to triangles, often using distillation or density thresholding [18458-explicit-mesh-and-surface-reconstruction.md].

### [NeuralUDF](20281-neuraludf.md)
Reconstructs surfaces with arbitrary topologies using an Unsigned Distance Function (UDF), avoiding closed-surface limitations of SDFs by enforcing color consistency and using probabilistic models for surface intersection [20281-neuraludf.md].

### [IDR (Implicit Differentiable Renderer)](20341-idr-implicit-differentiable-renderer.md)
Reconstructs 3D geometry and appearance by learning an SDF and view-dependent renderer, explicitly modeling surface normals to disentangle geometry and appearance, and jointly optimizing camera poses [20341-idr-implicit-differentiable-renderer.md].

### SDF-based NeRF
- **Definition**: Uses an SDF representation instead of volume densities to reconstruct scenes from RGB-D data, converting SDF values to densities for the NeRF formulation [S1, unofficial].
- **Step**: Use an SDF representation instead of volume densities to reconstruct scenes from RGB-D data. Convert the SDF values to densities that can be used in the NeRF formulation [S1, unofficial].

### NeuS (Neural Implicit Surface)
- **Definition**: A scene representation using two neural implicit functions encoded by MLPs to model accurate surface geometry and appearance from unconstrained Internet photos with varying lighting [S2].
- **Formula**: $d = \text{MLP}_{SDF}(x)$, where $x$ is a point in $\mathbb{R}^3$. $d$ approximates the signed distance to the true surface $S$ [S2].

### Signed Surface Approximation Network
- **Definition**: A versatile architecture for 3D surface reconstruction introduced by Rakotosaona et al. that distills volumetric representations from NeRF-driven approaches [S3].

## Background
Originating from the need to extract explicit geometry from neural radiance fields, SDF-based methods were introduced to address the ambiguity of volume density near surfaces [G]. Azinovic et al. [AMBG* 21] proposed using SDFs for RGB-D reconstruction [S1, unofficial]. NeuS [WLL* 21] tied volume density to an SDF and reparameterized transmittance to achieve maximal slope at the zero-crossing, allowing unbiased surface estimation [S1, unofficial]. VolSDF [YGKL21b] provided an alternative mapping to bound quadrature error [S1, unofficial]. IDR [20341-idr-implicit-differentiable-renderer.md] extended this by jointly optimizing camera poses and using surface normals for appearance. NeuralUDF [20281-neuraludf.md] later generalized this to open surfaces using unsigned distances.

## Sources
[S1] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
[S2] Neural 3D Reconstruction in the Wild, https://doi.org/10.1145/3528233.3530718, fetched 2026-10-29
[S3] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26

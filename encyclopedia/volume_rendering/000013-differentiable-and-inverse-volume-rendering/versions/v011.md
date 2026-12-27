# Differentiable and inverse volume rendering


## Overview
Differentiable and inverse volume rendering treats the rendering process as a differentiable function, enabling the computation of gradients from 2D image observations back to 3D scene parameters . This family solves the inverse problem of reconstructing volumetric geometry, density, materials, or camera poses by optimizing scene representations to minimize photometric or projection errors [G]. It sets itself apart from standard volume rendering by integrating the rendering operator into a computational graph for backpropagation, and from [Differentiable Rasterization](18784-differentiable-rasterization.md) by relying on volumetric fields and numerical integration rather than explicit geometry .

## Shared principles
All methods in this family rely on the differentiability of the forward operator and the propagation of gradients through the integration steps . The core mechanism involves evaluating the forward rendering equation and computing gradients with respect to scene parameters such as density, geometry, transfer functions, and camera poses .

The standard emission-absorption model computes the color $\hat{C}(\mathbf{r})$ for a ray $\mathbf{r}$ as :

$$
\hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
$$

where $\sigma_i$ is the density, $\delta_i$ is the step size, $\mathbf{c}_i$ is the color, and $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ is the transmittance .

Differentiation strategies generally fall into three categories :
1.  **Reverse-Mode Automatic Differentiation (AD):** Standard backpropagation through the computational graph . This requires storing $O(kn)$ intermediate states (where $n$ is pixels and $k$ is samples), leading to high memory usage .
2.  **Adjoint Method:** Computes gradients by propagating adjoint variables backward through the rendering algorithm, evaluating the chain rule from output to input . This has computational complexity largely constant in the number of parameters, making it preferable for optimizing many parameters like the transfer function .
3.  **Analytic Inversion / Explicit Gradients:** Uses a-priori knowledge of the DVR operations to invert the order of operations or derive closed-form gradients, reducing memory consumption to $O(n)$ by avoiding the storage of intermediate results .

## Subtopics

### [Differentiable volume rendering](43-differentiable-volume-rendering.md)
Computes gradients of rendered images with respect to 3D scene parameters, enabling gradient-based optimization of volume density, geometry, materials, and camera poses from 2D observations. It sets itself apart by treating the rendering operator as a differentiable function within a computational graph, allowing backpropagation through integration steps. Unlike [Differentiable Rasterization](18784-differentiable-rasterization.md), it uses volumetric fields and numerical integration. Choose this when optimizing appearance or geometry from images.

### [Radiance-field optimization](44-radiance-field-optimization.md)
A family of differentiable inverse rendering methods that reconstruct 3D scene representations by minimizing photometric error between rendered images and ground-truth observations. It solves the problem of learning continuous volumetric or geometric scene descriptions from sparse or multi-view 2D inputs. What sets this family apart is its focus on optimizing the scene representation itself (e.g., neural weights, voxel features, Gaussian attributes) rather than just the transfer function or camera poses [G]. Choose this for neural radiance field reconstruction.

### [Tomographic reconstruction as inverse rendering](45-tomographic-reconstruction-as-inverse-rendering.md)
Treats the reconstruction of a 3D volume from 2D projections as an optimization problem where the forward projection operator is differentiable [G]. It solves the inverse problem by minimizing the discrepancy between measured sinograms and simulated projections via gradient descent, enabling recovery from limited, noisy, or coded data. Unlike analytical methods like Filtered Backprojection, it allows complex physical models and regularization priors [G]. It sets itself apart by focusing on internal density/attenuation fields from external line integrals (Radon transform) rather than surface appearance [G]. Choose this for CT/MRI-like reconstruction from projections.

## Background
The field emerged from the need to optimize 3D scene representations from 2D data, bridging computer graphics and tomography [G]. Early work focused on differentiable volume rendering to enable gradient-based optimization of scene parameters [G]. The integration of automatic differentiation into rendering pipelines allowed for the optimization of complex volumetric fields [G]. Radiance-field optimization gained prominence with the rise of neural radiance fields (NeRF), focusing on learning continuous scene descriptions [G]. Tomographic reconstruction as inverse rendering leverages the mathematical equivalence between forward projection and volume rendering, applying adjoint methods to iterative reconstruction algorithms [G].


# Rendering Pipelines and Extensions


## Overview
This family defines extensions to the 3D Gaussian Splatting rendering pipeline to support advanced effects such as order-independent transparency, explicit geometry, volumetric lighting, inverse rendering, and physically-based dynamic relighting [G]. While standard 3DGS uses view-dependent spherical harmonic colors and simple alpha blending, these methods diverge by introducing physical parameters (extinction, albedo), explicit primitives (polyhedra), or multi-stage training to decouple geometry from lighting [G].

## Shared principles
All extensions in this family retain the core 3D Gaussian primitive representation defined in [3D Gaussian Splatting](2812-3d-gaussian-splatting.md) [G]. A scene is represented as a set of $M$ anisotropic 3D Gaussian kernels $\mathcal{G} = \{G_i\}_{i=1}^M$ [G]. Each kernel $G_i$ is defined by:
*   $\mathbf{p}_i \in \mathbb{R}^3$: Position (mean).
*   $\mathbf{R}_i \in \mathbb{R}^{3 \times 3}$: Rotation matrix.
*   $\mathbf{S}_i \in \mathbb{R}^{3 \times 3}$: Scale matrix.
*   The covariance matrix is $\mathbf{\Sigma}_i = \mathbf{R}_i \mathbf{S}_i \mathbf{S}_i^\top \mathbf{R}_i^\top$ [G].

The geometric projection pipeline remains consistent for ray-based methods: 3D Gaussians are transformed into ray space, and the projected 2D covariance $\mathbf{\hat{\Sigma}}_i$ is computed using the Jacobian $J$ of the affine approximation of the projection and the rotation part $W$ of the extrinsic matrix:
$$ \mathbf{\hat{\Sigma}}_i = J W \mathbf{\Sigma}_i W^T J^T $$ [G].

However, the attribute representation and loss functions diverge significantly from the standard RGB opacity/color model [G]. Standard 3DGS uses view-dependent color $\mathbf{c}_i(\mathbf{d})$ [G]. In these extensions, this is replaced by view-independent scalar attributes, feature vectors, or physical parameters (e.g., density, albedo, extinction) depending on the specific application [G].

## Subtopics

### [Gaussian Splatting Volume Rendering](2063-gaussian-splatting-volume-rendering.md)
Gaussian Splatting Volume Rendering is a differentiable rendering technique that synthesizes images from a set of 3D Gaussian primitives by projecting them onto the image plane and alpha-compositing them along viewing rays. It solves the problem of high-fidelity, real-time novel view synthesis by replacing traditional triangle meshes or voxel grids with explicit, anisotropic Gaussian kernels. Unlike sibling methods that may rely on implicit neural fields or complex scattering models, this approach rasterizes Gaussians volumetrically, avoiding the computational overhead of iterative ray marching. It sets itself apart by using a tile-based rasterization strategy for parallelization and an emission-absorption model, which bakes lighting into spherical harmonics coefficients, limiting its ability to handle dynamic lighting or highly reflective surfaces compared to physically based rendering pipelines.

### [Rendering and Lighting Pipelines](4135-rendering-and-lighting-pipelines.md)
This family defines extensions to the 3D Gaussian Splatting rendering pipeline to support advanced effects such as order-independent transparency, explicit geometry, volumetric lighting, inverse rendering, and physically-based dynamic relighting [G]. While standard 3DGS uses view-dependent spherical harmonic colors and simple alpha blending, these methods diverge by introducing physical parameters (extinction, albedo), explicit primitives (polyhedra), or multi-stage training to decouple geometry from lighting [G].

### [Volume Encoding Gaussians](6093-volume-encoding-gaussians.md)
Volume Encoding Gaussians adapts 3D Gaussian Splatting for volume data visualization by decoupling geometric representation from material appearance. It removes the standard view-dependent color and opacity attributes, training only scalar density values to enable interactive, transfer-function-agnostic rendering post-training.

### [BRDF and Relighting Extensions](6227-brdf-and-relighting-extensions.md)
BRDF and Relighting Extensions modify the standard 3D Gaussian Splatting [2812-3d-gaussian-splatting.md] rendering pipeline to support physically based rendering (PBR) and dynamic relighting [G]. Standard 3DGS bakes lighting into view-dependent spherical harmonic coefficients, limiting performance on reflective surfaces and preventing novel illumination. These extensions decompose geometry, material, and lighting, allowing for the synthesis of dynamic specular shading and the regression of physical attributes or light reflection weights. They address the limitation of emission-absorption models by assigning per-Gaussian physical attributes (albedo, roughness, normal) and evaluating BRDFs at render time.

### [XPR Rendering Pipeline](17626-xpr-rendering-pipeline.md)
XPR is a framework for point-based differentiable rendering that decouples method-specific logic from the shared rendering pipeline, allowing new rendering methods to be implemented in a few hundred lines of code. It separates the core rasterization mechanics—parallelization, data layout, tiling, and differentiation—from the primitive evaluation logic, enabling portable execution across GPUs, TPUs, and CPUs via the XLA compiler. Unlike traditional CUDA/Vulkan implementations that require thousands of lines and manual backward passes for each new primitive type, XPR exposes a four-function interface that captures only the method-specific math, while the framework handles the rest.

## Background
Not given in the sources.

## Sources
Not given in the sources.

# Rasterization Pipeline Optimization
## Overview
Rasterization Pipeline Optimization refers to the family of techniques that accelerate the rendering of 3D Gaussian Splatting (3DGS) scenes by replacing volumetric ray marching with a tile-based, screen-space rasterization approach [G]. It solves the problem of high computational cost and lack of differentiability in standard neural radiance field rendering by projecting 3D Gaussians into 2D elliptical kernels and compositing them via alpha blending in screen space [G]. It sets itself apart from NeRF’s volumetric ray marching by offering significantly higher rendering speeds through parallelizable tile-based processing, and from hardware-specific acceleration by encompassing software-level algorithmic optimizations such as row-constant hoisting and adaptive culling [G].
## Shared principles
All methods in this family share the core mechanism of projecting 3D Gaussian primitives into 2D screen space and rendering them using alpha compositing within fixed-size tiles (typically $16 \times 16$ pixels) [G].

**Projection:**
Each 3D Gaussian $i$ with mean $\boldsymbol{\mu}_i$ and covariance $\boldsymbol{\Sigma}_i$ is projected to 2D screen space [G]. The mean is transformed to camera space $\boldsymbol{\mu}_{cam} = \mathbf{W} \boldsymbol{\mu}_i$ [G]. The 2D covariance $\boldsymbol{\Sigma}_{2D}$ is computed using the Jacobian $\mathbf{J}$ of the perspective projection:
$$
\boldsymbol{\Sigma}_{2D} = \mathbf{J} \mathbf{W}_{view} \boldsymbol{\Sigma}_i \mathbf{W}_{view}^\top \mathbf{J}^\top
$$
where $\mathbf{W}_{view}$ is the upper-left $3 \times 3$ rotation part of the view matrix $\mathbf{W}$ [G]. The Jacobian $\mathbf{J}$ at $\boldsymbol{\mu}_{cam} = (x, y, z)^\top$ is:
$$
\mathbf{J} = \begin{bmatrix} \frac{f_x}{z} & 0 & -\frac{x f_x}{z^2} \\ 0 & \frac{f_y}{z} & -\frac{y f_y}{z^2} \end{bmatrix}
$$
where $f_x, f_y$ are focal lengths [G]. The 2D mean in pixel coordinates is:
$$
\boldsymbol{\mu}_{2D} = \left( \frac{f_x \mu_{cam,x}}{\mu_{cam,z}} + c_x, \frac{f_y \mu_{cam,y}}{\mu_{cam,z}} + c_y \right)
$$
[G].

**Culling and Binning:**
Gaussians are assigned to tiles based on their screen-space extent [G]. Standard methods use an Axis-Aligned Bounding Box (AABB) derived from the 99th percentile ellipse (3 standard deviations) of $\boldsymbol{\Sigma}_{2D}$ [G]. Gaussians whose AABB does not intersect the image frustum or tile are culled [G].

**Sorting:**
Within each tile, Gaussians are sorted by their camera-space depth ($z$ coordinate of $\boldsymbol{\mu}_{cam}$) to ensure correct front-to-back alpha compositing [G].

**Rasterization (Alpha Compositing):**
For each pixel in a tile, the accumulated color $C$ and transmittance $T$ are updated by iterating through the sorted Gaussians covering that pixel [G]. The alpha value $\alpha_i$ for Gaussian $i$ at pixel $p$ is:
$$
\alpha_i = o_i \cdot \exp\left( -\frac{1}{2} \mathbf{d}^\top \boldsymbol{\Sigma}_{2D}^{-1} \mathbf{d} \right)
$$
where $\mathbf{d} = p - \boldsymbol{\mu}_{2D}$ and $o_i$ is the opacity [G]. The color and transmittance are updated as:
$$
T_{new} = T_{old} \cdot (1 - \alpha_i)
$$
$$
C_{new} = C_{old} + c_i \cdot \alpha_i \cdot T_{old}
$$
where $c_i$ is the Gaussian color [G]. The process stops if $T_{new}$ falls below a threshold or all covering Gaussians are processed [G].
## Subtopics

### [Row-constant hoisting for Gaussian Splatting Rasterization](1195-row-constant-hoisting-for-gaussian-splatting-rasterization.md)
Optimizes the inner pixel loop by precomputing terms dependent only on the vertical offset ($dy$) once per row, reducing per-pixel arithmetic cost. It sets itself apart from standard rasterization by evaluating the Gaussian exponent as a quadratic function of horizontal offset ($dx$) using hoisted coefficients, rather than recomputing the full quadratic form for every pixel. Choose this when maximizing throughput in the pixel shader is critical.

### [3D Gaussian Splatting Differentiable Rasterizer](2813-3d-gaussian-splatting-differentiable-rasterizer.md)
Renders 3D Gaussians into 2D images while maintaining full differentiability with respect to all Gaussian parameters (position, scale, rotation, opacity, color). It solves the problem of efficient novel view synthesis with gradient-based optimization, unlike NeRF’s ray marching which is less efficient. Choose this for training 3DGS models.

### [Speedy-Splat Rendering Pipeline](3543-speedy-splat-rendering-pipeline.md)
Replaces coarse AABB culling with precise tile intersection checks and uses sparse data structures for sorting. It addresses the overestimation of Gaussian extents and heavy overparameterization. It sets itself apart from standard pipelines by computing exact Gaussian-tile intersections to generate a sparse mapping, reducing unnecessary processing. Choose this when rendering large-scale scenes with significant empty space.

### [Rendering Implementation](7155-rendering-implementation.md)
Renders 3DGS scenes by projecting Gaussians to 2D quads, sorting them by depth on the CPU, and compositing using hardware-instanced drawing with standard alpha blending [G]. It solves the problem of visualizing large-scale scenes on general-purpose hardware (mobile/web) without specialized GPU compute shaders [G]. It sets itself apart from tiled rasterizers by performing expensive sorting on the CPU and from screen-space quad methods by explicitly defining the TBO architecture [G]. Choose this for compatibility with standard graphics APIs (OpenGL/Vulkan) on non-GPU-accelerated rasterizers.

### [Hardware-Accelerated Gaussian Rasterization](7329-hardware-accelerated-gaussian-rasterization.md)
Augments standard triangle rasterizers or dedicated silicon with specialized units for Gaussian projection, sorting, and blending. It isolates specific pipeline stages into dedicated hardware blocks to maximize throughput. It differs from software rasterizers by focusing on fixed-function acceleration rather than differentiability. Choose this for maximum performance on specialized hardware.

### [AdR-Gaussian](8365-adr-gaussian.md)
Optimizes the pipeline by moving serial culling to a parallel preprocessing stage and balancing computational loads across pixel threads. It achieves speedups without reducing Gaussian count, avoiding quality degradation from pruning. It sets itself apart by introducing adaptive radius culling based on a minimum opacity threshold ellipse equation and load balancing. Choose this when rendering speed stability is required without sacrificing visual fidelity.

### [Contribution-based ordering](8748-contribution-based-ordering.md)
Prioritizes Gaussians based on their visual importance (contribution) to the scene, enabling progressive rendering. It differs from viewport-independent baselines by calculating metrics derived from actual rendering contribution across training views. Choose this for bandwidth-constrained streaming or progressive loading.

### Temporal Marginal Probability Filtering

### definition
- [S1, unofficial] Pre-rasterization culling step that removes 4D Gaussians with negligible temporal support at the current frame timestamp, stabilizing rendering speed across video length.

### step
- [S1, unofficial] Compute the marginal probability $p_i(t)$ for each 4D Gaussian $i$ at the current frame's timestamp $t$. Discard Gaussians with negligible $p_i(t)$ before executing standard frustum culling. [S1, unofficial]

### comparison
- [S1, unofficial] Unlike methods where Gaussian count scales with video length, this filtering keeps active Gaussians constant, making the approach friendly to long videos in terms of rendering speed.

### Splat TBO Upload & Layout

### definition
- [S2, unofficial] Packs per-splat data (center, covariance, DC color/alpha, optional SH) into Texture Buffer Objects (TBOs) for GPU consumption.

### step
- [S2, unofficial] Iterate over splats. For each splat, copy center.xyz as raw float bits to d[0..2]. [S2, unofficial] Pack covariance upper-triangle to d[3..5] using packHalf2x16: d[3]=covA[0],covA[1]; d[4]=covA[2],covB[0]; d[5]=covB[1],covB[2]. [S2, unofficial] Pack DC color/alpha to d[6] using packDCColor. [S2, unofficial] Set d[7]=0. Create GL_TEXTURE_BUFFER buffer with GL_RGBA32UI format. [S2, unofficial] Bind to tbo_tex_. For non-DC SH coefficients, pack each coefficient's RGB into RGBA16F texels (B=0), layout is [splat0_c1, splat0_c2, …, splat1_c1, splat1_c2, …]. [S2, unofficial] Create SH TBO with GL_RGBA16F format.

### parameter
- [S2, unofficial] sh_coeffs_per_splat_ = (active_sh_degree_ + 1)^2 - 1 (excludes DC)

### layout
- [S2, unofficial] Base TBO: 2 uvec4 texels per splat (32 B). Texel 0: center.xyz (float bits), packHalf2x16(cov00, cov01). [S2, unofficial] Texel 1: packHalf2x16(cov02, cov11), packHalf2x16(cov12, cov22), packUnorm4x8(DC-baked RGBA), reserved. [S2, unofficial] SH TBO: GL_RGBA16F, 8 B per non-DC SH coefficient per splat. [S2, unofficial] Layout: [splat0_c1, splat0_c2, …, splat1_c1, splat1_c2, …].

### complexity
- [S2, unofficial] Memory: 32 B/splat for base TBO + 8 B × sh_coeffs_per_splat_ × splat_count_ for SH TBO.

### Single-Pass Color and Depth Rasterization
- [S3] A rendering optimization where color and depth are rendered in a single rasterization process, reducing runtime compared to separate passes.

## Background
The 3D Gaussian Splatting (3DGS) method, introduced by Kerbl et al. in 2023, popularized the use of differentiable tile-based rasterization for real-time novel view synthesis [G]. Prior methods like NeRF relied on volumetric ray marching, which is computationally expensive [G]. The rasterization pipeline optimization family emerged to address the computational bottlenecks of the initial 3DGS implementation, focusing on culling efficiency, sorting speed, and hardware acceleration. [G] Subsequent works have extended this pipeline to handle dynamic scenes (4DGS) [S1, unofficial] and specialized hardware [S2, unofficial][S3].
## Sources
[S1] “Real-time Photorealistic Dynamic Scene Representation and Rendering with 4D Gaussian Splatting”, https://radiancefields.com/papers/real-time-photorealistic-dynamic-scene-representation-and-rendering-with-4d-gaussian-splatting, fetched 2026-10-30 (unofficial)
[S2] splat-ros/RVizSplat, https://github.com/splat-ros/RVizSplat, fetched 2026-10-27 (unofficial)
[S3] High-Fidelity SLAM Using Gaussian Splatting with Rendering-Guided Densification and Regularized Optimization, https://core.ac.uk/download/685139838.pdf, fetched 2026-10-31

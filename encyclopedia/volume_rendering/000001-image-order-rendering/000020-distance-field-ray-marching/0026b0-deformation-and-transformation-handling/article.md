# Deformation and Transformation Handling

Also called: Dynamic SDF Handling, Volume Deformation, Spatial Transformation

## Overview
This family of methods handles the application of spatial transformations (rigid, non-rigid, or scaling) to volume data or Signed Distance Fields (SDFs) during rendering or processing [G]. It solves the problem of rendering dynamic objects or animated volumes without the computational cost of regenerating geometry or voxel grids for every frame [G]. Unlike static rendering, these techniques map query points or voxel coordinates between world, local, and deformed spaces on-the-fly, either via inverse matrix multiplication, analytical deformation functions, or motion-compensated prediction [G].

## Shared principles
The core principle across all methods is the decoupling of geometry definition from its spatial position or shape [G]. Instead of modifying the underlying data structure (voxel grid or SDF primitive definition), the rendering or processing pipeline applies a coordinate transformation $T$ to the query point $\mathbf{p}$ or the voxel indices [G].

For rigid transformations, the relationship between world space $\mathbf{p}$ and local space $\mathbf{q}$ is defined by a model matrix $M$:
$$ \mathbf{q} = M^{-1} \mathbf{p} $$
where $M$ encodes translation, rotation, and uniform scaling [Inverse Model Matrix Transformation for Distance Fields](1962-inverse-model-matrix-transformation-for-distance-fields.md). The distance value $d$ returned by the base SDF $f_{base}(\mathbf{q})$ must be scaled by the uniform scale factor $s$ to preserve the Euclidean distance metric: $d_{final} = s \cdot d$ [Inverse Model Matrix Transformation for Distance Fields](1962-inverse-model-matrix-transformation-for-distance-fields.md).

For non-rigid or analytical deformations, the position is mapped via a deformation function $\mathbf{p}' = \mathbf{p} + \mathbf{d}(\mathbf{p})$, where $\mathbf{d}$ is an offset computed from uniforms, textures, or parametric fields [Per-fragment Deformation Evaluation](9846-per-fragment-deformation-evaluation.md)[S4][S5, unofficial].

For temporal sequences, motion compensation predicts the current state from the previous frame using an estimated rigid transform, reducing the residual energy to be encoded or processed [Motion-Compensated Block Warping](4613-motion-compensated-block-warping.md).

## Subtopics

### [Inverse Model Matrix Transformation for Distance Fields](1962-inverse-model-matrix-transformation-for-distance-fields.md)
This method applies rigid transformations to SDF primitives by evaluating the base distance function in the primitive's local coordinate space. It enables animating or positioning individual scene objects without modifying the underlying geometric definitions. Unlike approaches that modify geometry data, this technique transforms the query point using the inverse of the object's model matrix. It is the standard approach for static or rigidly moving SDF primitives in ray marching.

### [Motion-Compensated Block Warping](4613-motion-compensated-block-warping.md)
Motion-Compensated Block Warping is a technique for compressing temporal sequences of Truncated Signed Distance Fields (TSDF) by predicting the current frame's geometry from the previous frame using estimated rigid body motion. It solves the problem of high residual energy in dynamic scenes where objects move between frames, allowing the encoder to transmit only the motion parameters and the small residual differences rather than the full geometry. It differs from static deformation handling by explicitly estimating and transmitting a per-block 6-DoF transform to align the previous frame's data with the current frame's target block.

### [Mesh Transformation via Embree RTC](5669-mesh-transformation-via-embree-rtc.md)
This method applies a 4x4 transformation matrix to mesh vertices within an Embree ray tracing scene buffer while preserving the original positions in the source mesh. It updates the geometry in place to handle dynamic scene transformations [G]. It is specific to the Embree API and involves updating bounding volumes after vertex transformation.

### [Incremental Scaling Algorithm](7792-incremental-scaling-algorithm.md)
The Incremental Scaling Algorithm applies uniform or non-uniform scaling transformations to voxel grids by computing destination coordinates through iterative addition rather than full matrix multiplication. It solves the computational bottleneck of per-voxel scaling in large volumes by exploiting spatial coherence between neighboring voxels, reducing the arithmetic cost of coordinate transformation to simple additions. It requires back-scaling or parallel stepping to prevent holes when scaling up.

### [Per-fragment Deformation Evaluation](9846-per-fragment-deformation-evaluation.md)
Per-fragment deformation evaluation is a volume rendering technique that applies deformation functions directly within the fragment shader for every sample point along a ray, rather than deforming proxy geometry on a per-vertex basis. It solves the problem of rendering dynamically deforming volumes, such as those driven by interactive volume widgets, without the retessellation overhead required by per-vertex approaches. It supports analytical deformations (Shader Shift, Shader Sine) and texture-based deformations (HBSpline).

### NTSL Marching
#### definition
- [S1, unofficial] A ray marching technique that integrates a deformed scene by marching in the undeformed space and mapping positions/normals to the deformed space using a Jacobian estimate.
#### step
- [S1, unofficial] Initialize s_sum to start and pos to ipos.
- [S1, unofficial] Loop up to MAX_MARCHING_STEPS: Calculate inv_jacobian by inverting the Jacobian estimated at pos with force.
- [S1, unofficial] Calculate s_undeformed as the absolute value of the scene SDF at pos.
- [S1, unofficial] Accumulate s_undeformed to s_sum.
- [S1, unofficial] Calculate u_epsilon as s_sum * (s_sum * rad_pixel * determinant(inv_jacobian)).
- [S1, unofficial] If s_undeformed < u_epsilon, return vec4(pos, 1) indicating a hit.
- [S1, unofficial] If s_sum >= end, return vec4(0) indicating no hit (marched too far).
- [S1, unofficial] If s_undeformed < 3 * u_epsilon, advance pos by s_undeformed * normalized(inv_jacobian * w).
- [S1, unofficial] Otherwise (s_undeformed >= 3 * u_epsilon), advance pos by s_undeformed * normalized(inv_jacobian * w) (same step as the if branch).
- [S1, unofficial] If the loop completes without returning, return vec4(0).
#### parameter
- [S1, unofficial] MAX_MARCHING_STEPS: The maximum number of iterations for the marching loop.
- [S1, unofficial] rad_pixel: A constant used in the epsilon calculation for stopping criteria.
#### pitfall
- [S1, unofficial] The ODE solver (ode23) is commented out in the main loop, so the fallback to simple stepping is always used.

### Incremental Translation Algorithm
#### step
- [S2] To avoid overlapping where destination voxels overwrite source voxels before translation, the algorithm sets the Orient register so that translation starts from the source corner that is also situated in the destination primitive range.
#### formula
- [S2] The relative translation is characterized by a vector $(T_x, T_y, T_z)$. The position of the next voxel along the X-axis to be translated $(X_{dest}, Y_{dest}, Z_{dest})$ is determined by incrementing the appropriate coordinate of the last voxel without performing an addition for every voxel [S2].

### Tornado Model
#### definition
- [S3, unofficial] An animated tornado composed of a single Bezier segment. Radius increases with height (cone-like) [S3, unofficial]. Control points move in circular motion with different frequencies [S3, unofficial]. No stretching. Rotation adds twisting. Angle changes with time. Density field moves up. Perlin noise creates cloud-like density.

### Landmark Deformation
#### definition
- [S4] A deformation method using user-specified point pairs (source in undeformed space, target in deformed space) to find a mapping between them.
#### step
- [S4] Use a ray picker to allow the user to specify significant surface feature points by holding down the mouse and moving a point along the volume surface.
- [S4] Manipulate control points by dragging them along a specified surface or in view-aligned planes.
#### comparison
- [S4] Thin Plate Splines and Hierarchical B-Splines are examples of deformations used as landmark deformation functions.

### Shader-based Deformation Widgets
#### definition
- [S4] Implementing interactive widgets (e.g., leafer widget) as deformations directly in the shader.
#### pitfall
- [S4] Discontinuities in deformation functions representing widgets require conditional branches, which are inefficient on some hardware.

### Gaussian Deformation Field
#### definition
- [S5, unofficial] A simulated deformation field parametrized by amplitudes, lengthscales, and centers, mapping undeformed coordinates (X,Y,Z) to deformed coordinates (x,y,z).
#### formula
- [S5, unofficial] Deformed x-coordinate: $x = X + A_0 \exp(-r^2 / (2\sigma_0^2))$.
- [S5, unofficial] Deformed y-coordinate: $y = Y + A_1 \exp(-r^2 / (2\sigma_1^2))$.
- [S5, unofficial] Deformed z-coordinate: $z = Z + A_2 \exp(-r^2 / (2\sigma_2^2))$.
- [S5, unofficial] Squared distance $r^2$ from center $c$: $r^2 = (X - c_0)^2 + (Y - c_1)^2 + (Z - c_2)^2$.

### Articulation-aware Volume Rendering
#### definition
- [S6] A modified volume rendering procedure that deforms rays based on user-specified articulated poses to render objects at unseen poses.
#### step
- [S6] Given an input articulated pose $a$, construct deformation matrices $\{D_i(a, J)\}_{i=1}^{P+1}$ describing the rigid transformation between part $i$ and the root part.
- [S6] Merge outputs by weighting fields with predicted part segmentation probabilities $\hat{p}_i$. Compute predicted color $\hat{C}(r)$ as a weighted sum [S6].
#### formula
- [S6] $\hat{C}(r) = \sum_{k=1}^K \hat{T}(t_k) \sum_{i=1}^{P+1} \hat{p}_i(t_k)(1 - \exp(-\sigma_{ki}(t_{k+1} - t_k))) c_i(t_k)$ where $\hat{T}(t_k)$ is accumulated transmittance.
- [S6] $\hat{S}(r) = \sum_{k=1}^K \hat{T}(t_k) \sum_{i=1}^{P+1} \hat{p}_i(t_k)(1 - \exp(-\sigma_{ki}(t_{k+1} - t_k))) s_i(t_k)$ where $s_i(t_k)$ is the segmentation logit for part $i$.
- [S6] $\hat{T}_k = \exp(- \sum_{k'<k} \sum_{i=1}^{P+1} \hat{p}_i(t_k) \sigma_{ki'}(t_{k'+1} - t_{k'}))$ where the accumulated transmittance accounts for weighted density of all parts.

### Brick Map Transformation Handling
#### step
- [S7] Baked data of type point, vector, and normal are transformed to world space at baking time. At lookup and shading time, these data types are transformed to the current camera space to ensure consistency with other geometric primitives [S7].
#### pitfall
- [S7] If transformation of baked point/vector/normal data is not desired, assign these data types to colors or three floats, as those are not transformed.

## Background
The handling of deformations in volume rendering and SDFs has evolved from simple rigid transformations to complex, real-time non-rigid deformations [G]. Early voxel-based systems introduced incremental algorithms for translation and scaling to optimize performance on hardware with limited floating-point capabilities [S2]. The introduction of GPU shaders enabled per-fragment deformation evaluation, allowing for interactive volume widgets and analytical deformations like Shader Shift and Shader Sine [S4]. More recent developments include motion-compensated compression for dynamic TSDFs [Motion-Compensated Block Warping](4613-motion-compensated-block-warping.md), Jacobian-based marching for deformed SDFs [S1, unofficial], and articulation-aware rendering for neural radiance fields [S6]. These methods address the computational costs of dynamic scenes, ranging from simple object animation to complex fluid-like deformations and articulated body synthesis [G].

## Sources
[S1] tink-expo/ntsl-graphics, https://github.com/tink-expo/ntsl-graphics, fetched 2026-10-26 (unofficial)
[S2] The voxblt Engine: A Voxel Frame Buffer Processor, https://doi.org/10.2312/eggh/eggh88/085-102, fetched 2026-10-26
[S3] Sculpting procedural noise: real-time rendering of interstellar dust clouds and solar flares, https://openalex.org/W4293584834, fetched 2026-10-26 (unofficial)
[S4] Integrating Dynamic Deformations into Interactive Volume Visualization, https://doi.org/10.2312/vissym.eurovis06.219-226, fetched 2026-10-31
[S5] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
[S6] CLA-NeRF: Category-Level Articulated Neural Radiance Field, https://doi.org/10.1109/icra46639.2022.9812272, fetched 2026-10-29
[S7] The Brick Map Geometric Primitive - smartcg.com, https://smartcg.com/tech/cg/refs/man/RMS_1.0/rman/prman_technical_rendering/AppNotes/brickmapgprim.html, fetched 2026-10-28

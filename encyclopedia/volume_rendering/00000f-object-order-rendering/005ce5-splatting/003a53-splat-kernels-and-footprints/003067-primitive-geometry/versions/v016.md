# Primitive Geometry


## Overview
Primitive Geometry defines the class of object-order volume rendering techniques that represent volumetric data elements as explicit 2D screen-space geometric primitives (footprints) rather than ray-casting through a volume or using discrete polygonal approximations [G]. It solves the problem of efficient, anti-aliased rendering of large datasets by projecting individual data elements (voxels, points, or tetrahedra) into screen space and rasterizing their influence areas [G]. It differs from [EWA Splatting](1069-ewa-splatting.md) by focusing on the specific geometric shape of the primitive (e.g., circle, capsule, tetrahedron) rather than just the elliptical weighting function, and from [Ray-driven splatting with summed area footprint tables](23920-ray-driven-splatting-with-summed-area-footprint-tables.md) by using object-order rasterization of explicit primitives rather than screen-order accumulation [G].

## Shared principles
The family shares the following mechanism:
1. **Primitive Definition:** Each data element is mapped to a geometric primitive $P_i$ defined by position $\mathbf{p}_i$, shape parameters (radius, orientation, scale), and attributes (color $C_i$, opacity $\alpha_i$) [G].
2. **Projection:** The primitive is transformed from object space to screen space using the Model-View-Projection (MVP) matrix and perspective division [G].
3. **Footprint Evaluation:** For each pixel $(u,v)$ within the primitive's bounding region, a footprint function $F(u,v)$ is evaluated. This function represents the spatial weight or contribution of the primitive at that pixel. Common forms include radial decay (Gaussian, linear) or analytic distance profiles [G].
4. **Rasterization:** The footprint is rasterized, typically by iterating over an axis-aligned bounding box (AABB) or using hardware rasterization of the primitive's mesh approximation [G].
5. **Compositing:** The primitive's contribution is accumulated into the image buffer using front-to-back alpha blending:
   $$ C_{out} = C_{in} \cdot (1 - \alpha_{splat}) + C_{splat} \cdot \alpha_{splat} $$
   $$ \alpha_{out} = \alpha_{in} \cdot (1 - \alpha_{splat}) + \alpha_{splat} $$
   where $\alpha_{splat} = \alpha_i \cdot F(u,v)$ and $C_{splat} = C_i \cdot F(u,v)$ (or similar weighting) [G].

## Subtopics

### [Circle Splat Rendering](2981-circle-splat-rendering.md)
Projects voxels as axis-aligned quads in screen space. Chosen for simplicity and fast rasterization, but requires careful frustum culling to prevent gaps.

### [Line Capsule Primitive](3131-line-capsule-primitive.md)
Renders 1D segments as 2D footprints with rotational symmetry. Chosen for gap-free line rendering, avoiding artifacts of discrete polygons.

### [Tetrahedral Splatting](3181-tetrahedral-splatting.md)
Approximates tetrahedra as spherical/ellipsoidal splats. Chosen for real-time visualization of static tetrahedral meshes, leveraging hierarchical culling.

### [Voxel Splat Rendering](3730-voxel-splat-rendering.md)
Projects voxels into blurred 2D footprints to mitigate aliasing. Chosen for general volume rendering, differing from point splats by using volumetric primitives.

### [Decomposition](7254-decomposition.md)
Converts volumes into spheres or slices. Chosen for flexible data representation and segmentation compatibility.

### [Triangle Mesh Splatting](8109-triangle-mesh-splatting.md)
Approximates splat kernels as triangle meshes. Chosen to leverage standard graphics hardware for rapid scan conversion.

### [Resonant Brane Splatting](9845-resonant-brane-splatting.md)
Uses Gaussian-Hermite modes to emit spatially varying colors. Chosen for arbitrary-scale super-resolution, modeling complex textures with fewer primitives.

### [Brick Map Geometric Primitive](20510-brick-map-geometric-primitive.md)
Renders brick map voxels as disks. Chosen for efficient rendering of large-scale surface/volume data with hierarchical LOD.

## Background
The concept of splatting originated in the early 1990s as a method for volume visualization [G]. It was introduced as an alternative to ray casting, offering faster rendering by processing data elements individually [G]. The term "splat" refers to the 2D footprint projected into screen space [G]. Early implementations used simple Gaussian kernels [G]. The field has since expanded to include various primitive geometries (circles, capsules, tetrahedra) and advanced techniques like [Resonant Brane Splatting](9845-resonant-brane-splatting.md) for super-resolution [G].

## Sources

# Primitive Geometry
## Overview
Primitive Geometry defines the class of object-order volume rendering techniques that represent volumetric data elements as explicit 2D screen-space geometric primitives (footprints) rather than ray-casting through a volume or using discrete polygonal approximations [G]. It solves the problem of efficient, anti-aliased rendering of large datasets by projecting individual data elements (voxels, points, or tetrahedra) into screen space and rasterizing their influence areas [G]. It differs from [EWA Splatting](1069-ewa-splatting.md) by focusing on the specific geometric shape of the primitive (e.g., circle, capsule, tetrahedron) rather than just the elliptical weighting function, and from [Ray-driven splatting with summed area footprint tables](23920-ray-driven-splatting-with-summed-area-footprint-tables.md) by using object-order rasterization of explicit primitives rather than screen-order accumulation [G].

## Shared principles
The family shares the following mechanism:
1. **Primitive Definition:** Each data element is mapped to a geometric primitive $P_i$ defined by position $\mathbf{p}_i$, shape parameters (radius, orientation, scale), and attributes (color $C_i$, opacity $\alpha_i$) [G].
2. **Projection:** The primitive is transformed from object space to screen space using the Model-View-Projection (MVP) matrix and perspective division [G].
3. **Footprint Evaluation:** For each pixel $(u,v)$ within the primitive's bounding region, a footprint function $F(u,v)$ is evaluated [G]. This function represents the spatial weight or contribution of the primitive at that pixel [G].
4. **Rasterization:** The footprint is rasterized, typically by iterating over an axis-aligned bounding box (AABB) or using hardware rasterization of the primitive's mesh approximation [G].
5. **Compositing:** The primitive's contribution is accumulated into the image buffer using front-to-back alpha blending:
   $$ C_{out} = C_{in} \cdot (1 - \alpha_{splat}) + C_{splat} \cdot \alpha_{splat} $$
   $$ \alpha_{out} = \alpha_{in} \cdot (1 - \alpha_{splat}) + \alpha_{splat} $$
   where $\alpha_{splat} = \alpha_i \cdot F(u,v)$ and $C_{splat} = C_i \cdot F(u,v)$ (or similar weighting) [G].

## Subtopics

### [Circle Splat Rendering](2981-circle-splat-rendering.md)
Projects voxels as 2D axis-aligned quads in screen space. Differs from radial splats by using a square footprint, which simplifies vertex generation and rasterization but requires careful frustum culling expansion to prevent gaps. Choose for simple, fast rasterization of volumetric data.

### [Line Capsule Primitive](3131-line-capsule-primitive.md)
Renders 1D line segments as 2D screen-space footprints defined by the rotational symmetry of the point-to-segment distance. Distinguished by its elongated footprint and use of a 2D analytic distance profile rather than fully modeled 3D tubes. Choose for continuous, gap-free line rendering in object-order splatting.

### [Tetrahedral Splatting](3181-tetrahedral-splatting.md)
Approximates each tetrahedron as a single spherical or ellipsoidal splat, leveraging hierarchical data structures for efficient culling. Differs from voxel splatting by operating directly on the volumetric primitive rather than regular grids. Choose for real-time visualization of large, static tetrahedral meshes.

### [Voxel Splat Rendering](3730-voxel-splat-rendering.md)
Projects voxels into blurred 2D footprints to spread their energy across multiple pixels, mitigating aliasing and sampling holes. Differs from ray casting by processing data elements individually rather than per-pixel. Choose for general volume rendering to handle volumetric voxel primitives.

### [Decomposition](7254-decomposition.md)
Converts a volumetric data set into geometric primitives, such as spheres or slices, which are placed in space, scaled, and colored based on a mapping. Differs by explicit data conversion and user-defined mapping functions. Choose for flexible data representation and segmentation compatibility.

### [Triangle Mesh Splatting](8109-triangle-mesh-splatting.md)
Approximates continuous splat kernels as triangle meshes to leverage standard graphics hardware for rapid scan conversion. Differs by converting analytic kernels into explicit polygonal geometry. Choose for rapid rasterization of complex kernel shapes.

### [Resonant Brane Splatting](9845-resonant-brane-splatting.md)
Replaces flat, single-color 2D Gaussians with 'Branes' that emit spatially varying colors by augmenting a Gaussian envelope with internal Gaussian-Hermite modes. Differs by modeling local contrast, sharp edges, and complex textures within a single primitive. Choose for arbitrary-scale super-resolution (ASR) frameworks.

### [Brick Map Geometric Primitive](20510-brick-map-geometric-primitive.md)
Renders brick map voxels as disks using hierarchical, compressed storage. Distinguished by its dual capability to handle both opaque surface data (with baked position/normal) and semitransparent volume data via alpha compositing. Choose for efficient rendering of large-scale surface and volume data.

## Background
Not given in the sources.

## Sources

# Voxelization via Rasterization

## Overview
Voxelization via Rasterization converts 3D scene geometry into a discrete 3D occupancy grid by projecting primitives onto 2D planes and rasterizing them into a 3D texture or buffer using standard graphics pipeline operations [S1, unofficial]. It sets itself apart from sibling methods like [Triangle Projection Voxelization](5432-triangle-projection-voxelization.md) and [DX11.1 Forced Sample Count Optimization](8063-dx11-1-forced-sample-count-optimization.md) by relying on standard fixed-function rasterization for coverage determination rather than custom union-based or MSAA-specific pipeline configurations [G].

## Shared principles
The family shares the fundamental mechanism of converting scalar field data into geometric primitives that are submitted to the graphics pipeline [G].

## Subtopics

### [3-axis rasterization voxelization](2480-3-axis-rasterization-voxelization.md)
This method produces a 6-separating voxelization of two-dimensional input geometry by rasterizing primitives along three axis-aligned projection directions in three separate passes. It is distinguished from sibling methods like [Triangle Projection Voxelization](5432-triangle-projection-voxelization.md) by its reliance on point-depth evaluation at pixel centers rather than full geometric intersection tests, and from [Chunked UV Rasterization with Face ID Storage](2598-chunked-uv-rasterization-with-face-id-storage.md) by its specific 3-pass axis-aligned structure [G]. Choose it when ray marching follows 6-connected paths and a sparser voxel set than 26-separating methods is required.

### [Chunked UV Rasterization with Face ID Storage](2598-chunked-uv-rasterization-with-face-id-storage.md)
This method rasterizes a 3D mesh in UV space in memory-friendly chunks, storing the face ID in the alpha channel to enable per-texel face identification and subsequent 3D position interpolation. It builds on [Voxelization via Rasterization](6352-voxelization-via-rasterization.md) [G]. Choose it when memory bandwidth is constrained and per-texel face identification is needed for position interpolation.

### [Triangle Projection Voxelization](5432-triangle-projection-voxelization.md)
Triangle Projection Voxelization renders triangle meshes into a voxel grid using a union-based approach to resolve coverage overlaps. It differs from sibling rasterization methods by binding a dedicated pipeline layout and using a fixed `instanceCount` of 3 per triangle during the draw call to populate the voxel unordered access views (UAVs) [G]. Choose it when union-based coverage overlap resolution is required for triangle meshes.

### [DX11.1 Forced Sample Count Optimization](8063-dx11-1-forced-sample-count-optimization.md)
This method enables Multi-Sample Anti-Aliasing (MSAA) rasterization for voxelization without requiring an MSAA render target to be bound to the output merger stage. It reduces video memory (vidmem) overhead compared to standard MSAA voxelization, which requires allocating an MSAA render target. It is distinguished from standard MSAA voxelization by its reduced memory footprint, while remaining an aggressive approximation that may produce holes compared to genuine conservative rasterization [G]. Choose it when reducing video memory overhead is critical and approximate conservative rasterization is acceptable.

### [Bone-Animated Voxel Skinning with Skeletal Mesh Voxelization](12565-bone-animated-voxel-skinning-with-skeletal-mesh-voxelization.md)
This method enables real-time rendering of bone-animated voxel characters by converting a skeletal mesh into voxel data at editor time and switching between static and bone-driven voxel chunks at runtime based on asset data. It differs from sibling methods by baking bone weights and group assignments into the voxel structure during offline voxelization, allowing runtime assembly of per-bone chunk components attached to a hidden skeleton, rather than computing skinning or deformation on the GPU during rasterization [G]. Choose it when real-time rendering of bone-animated voxel characters is needed, offloading skinning to offline baking.

### [Cascaded Voxel Cone Tracing Voxelization](13853-cascaded-voxel-cone-tracing-voxelization.md)
Cascaded Voxel Cone Tracing Voxelization is a technique that renders scene geometry into a 3D texture (Geometry Volume, GV) using an orthographic camera aligned with the light direction, organized into cascades to handle varying distances and resolutions. It differs from sibling methods by explicitly managing spatial coherence through a cascade hierarchy where each level covers a volume twice as large as the previous one, enabling efficient indirect lighting computation via cone tracing [G]. Choose it when efficient indirect lighting computation via cone tracing is required across varying distances.

### [Voxelization by Rasterization](14850-voxelization-by-rasterization.md)
This method generates a 3D occupancy grid (voxel proxy) by rasterizing scene geometry into a 3D texture using a single-pass orthographic projection. It solves the problem of capturing geometry outside the view frustum or occluded by front-facing objects for downstream applications like Hybrid Ambient Occlusion (HAO). It differs from standard screen-space techniques by operating in object space, allowing it to consider occluders that are not currently visible on the screen [G]. Choose it when capturing geometry outside the view frustum or occluded by front-facing objects is necessary for applications like Hybrid Ambient Occlusion.

### Conservative Rasterization via Edge Expansion
- **Definition**: A technique to fix 'holes' introduced by switching projection directions in different primitives. Standard rasterization invokes the pixel shader only if a primitive covers the pixel center; this method expands primitive edges to ensure all pixels touched by the primitive are covered [S1, unofficial].
- **Step**: Expand primitive edges in the Geometry Shader to ensure all pixels touched by the primitive are covered by the rasterizer [S1, unofficial].
- **Pitfall**: Edge expansion causes extra pixels to be shaded (yellow pixels in Figure 9), particularly for thin triangles, leading to unnecessary pixel shader calls. These extra voxels must be culled later using voxel-primitive intersection tests [S1, unofficial].

### Hardware Conservative Rasterization
- **Definition**: Using hardware-supported conservative rasterization available on Maxwell base chipsets or higher via NVAPI. It avoids artifacts from manual edge expansion and eliminates the need for subsequent voxel-primitive intersection tests [S1, unofficial].
- **Parameter**: Hardware Requirement: Maxwell base chip set or higher [S1, unofficial].
- **Comparison**: Unlike manual edge expansion, hardware conservative rasterization does not produce extra shaded pixels, so voxel-primitive intersection tests are not needed [S1, unofficial].

### Orthogonal Fill
- **Definition**: Find all outer voxels visible from the outside along six orthogonal directions (+x, +y, +z, -x, -y, -z) to serve as seeds for flood fill [S2].
- **Step**: Render the VBO six times, once for each orthogonal direction, using an appropriate depth test [S2]. For a given axis direction, rotate the unculled primitives (VBO) such that the axis aligns with the original +z direction [S2]. Clear the depth buffer to maximum depth value 1.0 and set depth test to GL_LESS [S2]. Render the VBO to a depth texture attached to a framebuffer object for offscreen rendering [S2]. Identify voxels with depth (at their centers) no larger than the stored value in the depth texture as outer voxels [S2]. Write an appropriate RGBA color to a 3D texture for each pixel representing the outer voxel (1 for outer, 0 otherwise) [S2]. Use three 3D textures for orthogonal fill, where each pair of opposite directions shares the same texture [S2]. Composite the three directional 3D textures using the same composition shader program used for primitive voxelization [S2].

## Background
Early implementations relied on manual edge expansion in geometry shaders to achieve conservative rasterization, as documented in GPU Gems 3 [S1, unofficial]. The introduction of hardware-supported conservative rasterization on NVIDIA Maxwell architecture provided an artifact-free alternative [S1, unofficial].

## Sources
[S1] https://developer.nvidia.com/content/basics-gpu-voxelization, fetched 2026-10-28 (unofficial)
[S2] A GPU-based voxelization approach to 3D Minkowski sum computation, https://doi.org/10.1145/1839778.1839783, fetched 2026-11-05

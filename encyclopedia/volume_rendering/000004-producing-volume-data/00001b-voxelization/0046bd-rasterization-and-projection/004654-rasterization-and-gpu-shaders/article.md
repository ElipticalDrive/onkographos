# Rasterization and GPU Shaders


## Overview
Rasterization and GPU Shaders is a family of techniques that converts continuous 3D geometry into discrete volumetric data (voxels) by leveraging the GPU's fixed-function rasterization pipeline and programmable shaders [G]. It solves the problem of efficiently generating voxel grids from triangle meshes or other geometric primitives for real-time applications [G]. It differs from [Multi-Plane Projection Voxelization and Aggregation](12100-multi-plane-projection-voxelization-and-aggregation.md) by typically using a single pass or fewer passes with direct shader-based grid mapping, and from [Simplicial Covering Voxelization](14628-simplicial-covering-voxinization.md) by relying on standard rasterization coverage or explicit shader logic rather than explicit simplicial decomposition [G].

## Shared principles
The core mechanism shared by all methods in this family involves mapping 3D geometry to a 3D grid using the GPU's fixed-function rasterizer or programmable shaders [G].

1.  **Projection and Rasterization**: Geometric primitives (triangles) are transformed into clip space and rasterized onto a 2D viewport or a set of 2D slices [G]. The rasterizer determines which pixels (or voxels) are covered by the primitive [G].
2.  **Grid Mapping**: Fragment shader outputs (clip-space coordinates) are scaled and converted into integer grid indices $(i, j, k)$ [G]. This often involves mapping normalized device coordinates (NDC) to the voxel grid resolution [G].
3.  **Depth Handling**: Methods must handle the Z-axis (depth) correctly [G]. Some methods use conservative rasterization or explicit Z-axis intersection tests to ensure all voxels intersected by a triangle along the depth axis are marked, as standard rasterization may miss voxels behind the front-most surface [G].

## Subtopics

### [Rasterization-based Voxelization](908-rasterization-based-voxelization.md)
Rasterization-based Voxelization converts a triangle mesh into a discrete 3D voxel representation by projecting the geometry onto a grid and determining occupancy via rasterization primitives. It solves the problem of generating a volumetric or surface mesh from a tessellated polygon model (e.g., STL, OBJ) efficiently, avoiding the computational cost of serial ray-tracing or complex geometric intersection tests. It differs from [Conservative Voxelization](3247-conservative-voxelization.md) by relying on standard rasterization coverage rather than exact geometric containment, and from [GPU Volume Kernel Voxelization](1496-gpu-volume-kernel-voxinization.md) by using hash tables or direct mesh generation rather than parallel grid iteration kernels.

### [Mesh-to-Voxel Geometry Shader](2800-mesh-to-voxel-geometry-shader.md)
The Mesh-to-Voxel Geometry Shader is a real-time DirectX technique that converts mesh objects into voxel-like cubes by iterating over integer grid positions within a triangle's bounding box and emitting explicit cube geometry for grid cells close to the triangle plane. Unlike rasterization-based voxelization which fills pixels or depth buffers, this method explicitly generates 3D cube primitives for every grid cell intersecting the triangle, resulting in significantly higher vertex and triangle counts but allowing for direct lighting calculations per voxel face.

### [Scanline and Geometric Primitives](10941-scanline-and-geometric-primitives.md)
This family covers methods that convert continuous geometric primitives (polygons, lines, planes, implicit surfaces) into discrete volumetric datasets (voxels) for integration with existing volume data. It differs from [Rasterization-based Voxelization](908-rasterization-based-voxinization.md) and [Mesh-to-Voxel Geometry Shader](2800-mesh-to-voxel-geometry-shader.md) by explicitly combining geometric contributions with volumetric data using volume rendering techniques to avoid aliasing artifacts. Unlike 2D rasterization which draws directly to a screen, this process generates a database of discrete digitization rather than a final image [1895-3d-scan-conversion].

### [Mesh Rasterization and Triangle Intersection](11783-mesh-rasterization-and-triangle-intersection.md)
This family covers methods that convert continuous polygonal meshes into discrete 3D voxel grids by explicitly testing geometric primitives (triangles) against voxel volumes or grid cells. It solves the problem of translating boundary representations (BREP) into volumetric data for simulation, rendering, or 3D printing. It differs from [Rasterization-based Voxelization](908-rasterization-based-voxinization.md) by relying on explicit geometric intersection tests (e.g., AABB-triangle, ray-casting) rather than GPU rasterization pipelines, and from [Template-based Voxelization](7964-template-based-voxinization.md) by not necessarily enforcing topological separation constraints via predefined templates.

### [Rasterization-based Voxelization Shader](13854-rasterization-based-voxelization-shader.md)
A fragment shader that rasterizes 3D geometry directly into a 3D voxel grid by mapping clip-space coordinates to integer grid indices and writing occupancy or shading data to a structured buffer. It differs from standard 2D rasterization by projecting geometry onto a 3D volume, often using atomic operations to handle overlapping fragments. Unlike geometric voxelization methods that rely on conservative rasterization or explicit intersection tests, this method leverages the GPU's fixed-function rasterizer combined with shader-based coordinate mapping.

### [Rasterization](15310-rasterization.md)
Rasterization is an object-order rendering technique that projects 3D geometric primitives (typically triangles) onto a 2D image plane to determine which pixels they cover, then writes color and depth to those pixels. It is distinguished from image-order methods like ray tracing by its bounded work per primitive and high parallelizability on GPUs, making it the dominant method for real-time rendering, though it lacks native global scene knowledge for effects like reflections and shadows.

### [LPV Voxelization Sampling](15815-lpv-voxelization-sampling.md)
LPV Voxelization Sampling is a method to improve the simulation of direct illumination from area light sources within the Light Propagation Volumes (LPV) technique by voxelizing the area light source mesh geometry into a voxel volume of the same resolution as the LPV grid. It solves the problem of inefficient or inaccurate sampling of area lights in real-time global illumination, where dense sampling is computationally expensive and sparse sampling leads to visual artifacts. It sets itself apart from dense sampling approaches by generating a single Virtual Point Light (VPL) per intersected LPV cell, ensuring optimal coverage of the light source surface while minimizing the number of samples processed per frame.

### [Proxy-GS Cluster Rasterizer](19873-proxy-gs-cluster-rasterizer.md)
The Proxy-GS Cluster Rasterizer is a GPU-accelerated rasterization pipeline for clustered 3D primitives that uses Vulkan mesh shaders and compute shaders for traversal and culling. It serves as the rendering backend for the Proxy-GS method, which applies unified occlusion priors to structured 3D Gaussian Splatting. The pipeline organizes geometry into clusters to enable coarse-grained culling, building on the general principles of [Rasterization and GPU Shaders](11755-rasterization-and-gpu-shaders.md).

#### Instanced Voxelization
- **Definition**: A technique to draw all voxelization slices in a single draw call using instancing [S1, unofficial].
- **Step**: Use instancing to draw all slices in a single draw call. Use the instance ID to specify the target slice [S1, unofficial].

#### Histogram Computation via Compute Shader
- **Step**: Initialize a 256-entry uint32 histogram array to zero and create a Shader Storage Buffer Object (SSBO) of size 256 * sizeof(uint32_t) with GL_DYNAMIC_COPY usage, binding it to base 1 [S2, unofficial].
- **Step**: Bind the histogram compute shader, bind the volume texture (GL_R8UI) to image unit 0 as read-only, bind the histogram SSBO to buffer base 1, dispatch compute with 1x1x1 threads, and insert a shader storage barrier [S2, unofficial].
- **Step**: Map the SSBO for writing, copy the 256 uint32 values to histogramData, unmap the SSBO, find the maximum value in the histogram, and normalize each bin by dividing by the max value to produce the final float histogram [S2, unofficial].

## Background
The use of GPU shaders for voxelization emerged with the advent of programmable graphics pipelines, allowing for real-time conversion of geometry to volumetric data [G]. Early implementations utilized stream output to cache transformed vertices for deforming meshes, avoiding recomputation for each slice [S1, unofficial]. The technique became integral to real-time fluid simulation and rendering, where obstacles needed to be voxelized every frame with minimal performance cost, often using simplified low-poly models [S1, unofficial]. It is widely used in real-time global illumination (LPV), shadow mapping, and physics simulations where a discrete volumetric representation is required for efficient spatial queries or ray marching [G].

## Sources
[S1] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] jose-villegas/StyleTransferFunction, https://github.com/jose-villegas/StyleTransferFunction, fetched 2026-10-27 (unofficial)

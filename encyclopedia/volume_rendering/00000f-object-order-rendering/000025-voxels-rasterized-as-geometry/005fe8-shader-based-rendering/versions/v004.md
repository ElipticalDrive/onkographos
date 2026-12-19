# Shader-based Rendering
## Overview
Shader-based Rendering executes voxel geometry processing and shading logic directly within the GPU vertex and fragment shaders [G]. It addresses the performance bottleneck of transferring large voxel meshes to the GPU by computing face connectivity, normals, and lighting on-the-fly [G]. It differs from sibling methods like [Voxel Fragment Shader Rendering](5849-voxel-fragment-shader-rendering.md) by deferring attribute lookup to the vertex stage (ClearView) or performing ray-AABB intersection in screen space (Fragment), rather than relying on pre-generated vertex buffers or display lists [G].
## Shared principles
This family builds on [Voxels rasterized as geometry](27-voxels-rasterized-as-geometry.md) for shared details.
## Subtopics

### [ClearView Vertex Shader](2468-clearview-vertex-shader.md)
- **What it is**: A vertex-shader-based technique that reconstructs face geometry and attributes from texture buffers using `gl_VertexID`, avoiding vertex attribute buffers [G].
- **Difference**: It differs from [Voxel Fragment Shader Rendering](5849-voxel-fragment-shader-rendering.md) by deferring attribute lookup to the vertex stage and relying on explicit face indexing rather than implicit voxel topology [G].
- **When to choose**: Use when vertex attribute buffer bandwidth is a bottleneck and face connectivity can be packed into texture buffers [G].
- **Link**: [ClearView Vertex Shader](2468-clearview-vertex-shader.md)

### [Voxel Fragment Shader Rendering](5849-voxel-fragment-shader-rendering.md)
- **What it is**: A fragment-shader-based technique that renders voxels as solid cubes by performing ray-AABB intersection in screen space [G].
- **Difference**: It computes surface normals, samples colors, and applies fog effects entirely within the fragment shader, avoiding vertex-level geometric reconstruction [G].
- **When to choose**: Use when per-fragment geometric precision is required or when vertex shader complexity needs to be minimized [G].
- **Link**: [Voxel Fragment Shader Rendering](5849-voxel-fragment-shader-rendering.md)

### Static Shader with Attribute-Based Rendering
- **Definition**: Not given in the sources.
- **Parameters**: Not given in the sources.

## Background
The specific implementations described (ClearView, Fragment Shader, Static Attribute) originate from the `knaxel/Voxel-Engine-Example` repository, an unofficial voxel engine example [S1, unofficial]. The techniques leverage modern OpenGL features to optimize voxel rendering performance [G].

## Sources
[S1] knaxel/Voxel-Engine-Example, https://github.com/knaxel/Voxel-Engine-Example, fetched 2026-10-26 (unofficial)

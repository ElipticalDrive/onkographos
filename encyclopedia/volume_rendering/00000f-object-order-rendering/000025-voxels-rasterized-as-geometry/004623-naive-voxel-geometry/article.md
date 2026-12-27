# Naive Voxel Geometry
## Overview
Naive Voxel Geometry is a family of object-order rendering techniques that represent scalar field data as explicit geometric primitives (typically cubes or quads) and submit them directly to the graphics pipeline for rasterization [G]. It solves the problem of visualizing discrete volumetric data by treating each occupied voxel as an independent drawable entity [G]. Unlike [Chunk-based Voxel Rendering Pipeline](14105-chunk-based-voxel-rendering-pipeline.md) which merges adjacent faces to reduce draw calls, or [Front-to-Back Object-Order Projection](11222-front-to-back-object-order-projection.md) which sorts voxels for alpha blending, this method renders every filled voxel individually, often resulting in one draw call per voxel [G].

## Shared principles
The family shares the fundamental mechanism of converting scalar field data into geometric primitives that are submitted to the graphics pipeline [G].

## Subtopics

### [Naive Voxel Rendering](1103-naive-voxel-rendering.md)
A brute-force object-order technique that represents every active voxel in a volume as an individual geometric primitive (typically a cube) and submits it to the graphics pipeline for rasterization. It differs from chunk-based approaches by rendering every filled voxel individually, often resulting in one draw call per voxel.

### [Base Renderer Geometry](3902-base-renderer-geometry.md)
Explicitly manages vertex buffers and index layouts for geometric primitives, supporting both full cube edge definitions and simplified square face definitions depending on orientation and culling requirements.

### [Cube Geometry for Volume Rendering](10885-cube-geometry-for-volume-rendering.md)
Represents a simple axis-aligned cube as a fixed bounding primitive for the entire volume, contrasting with chunk-based or isometric approaches that subdivide or project the geometry.

### [Chunk-based Voxel Rendering Pipeline](14105-chunk-based-voxel-rendering-pipeline.md)
Aggregates individual voxel cubes into larger static mesh batches (chunks) and uploads them to GPU Vertex Buffer Objects (VBOs) to overcome the high overhead of instancing small, per-cube geometry.

### [Isometric Voxel Rendering](16660-isometric-voxel-rendering.md)
Renders a voxel model into an isometric projection by iterating over a 2D pixel grid and determining which voxels contribute to each pixel's visible surface, using a tiling system to draw triangles for exposed faces.

## Background
Not given in the sources.

## Sources

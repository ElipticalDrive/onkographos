# Geometry Definition and Assembly


## Overview
This family defines the static geometric primitives used to represent voxel boundaries [2374-block-face-vertex-layout.md] and assembles them into coherent meshes by culling internal faces between adjacent solid voxels [11724-voxel-face-and-geometry-generation.md]. It differs from topology-based methods by using fixed, axis-aligned geometry rather than interpolating vertices on cell edges, and from shared-vertex optimizations by often duplicating vertices per face to simplify attribute mapping [G].

## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid (Cartesian, octree, or tetrahedral) where each cell contains scalar values or occupancy states at its vertices or centers [G]. The core mechanism involves traversing the grid cells and evaluating the data to determine which parts of the domain constitute the surface [G].
1. **Domain Traversal**: The algorithm iterates over the volume data structure [G]. For regular grids, this often involves checking each cell or voxel [G].
2. **Surface Determination**: A criterion is applied to identify surface locations [G]. In [Isosurface extraction](30-isosurface-extraction.md), this involves comparing scalar values against a threshold (isovalue) to detect sign changes or equality [G]. In [Blocky meshing](31-blocky-meshing.md), this involves checking occupancy states or material IDs to identify exposed boundaries [G].
3. **Primitive Generation**: Geometric primitives (vertices, edges, faces) are generated based on the determined surface locations [G].
4. **Mesh Coherence**: Adjacent primitives are merged or connected to form a coherent mesh, often requiring vertex merging to avoid duplicates and ensure watertightness [G].

## Subtopics

### [Block face vertex layout](2374-block-face-vertex-layout.md)
Defines the static geometric primitive (a unit cube) used as the building block for voxel-based surface extraction methods. It specifies the exact positions, attributes, and connectivity of the vertices and triangles that constitute a single voxel's bounding volume. It differs from topology-based methods by using a fixed, axis-aligned geometry rather than interpolating vertices on cell edges, and from shared-vertex optimizations by often duplicating vertices per face to simplify attribute mapping [G].

### [Mesh Assembly and Data Structure](6268-mesh-assembly-and-data-structure.md)
Responsible for aggregating geometric primitives (faces, vertices, indices) generated from voxel data into contiguous, GPU-ready buffers. It solves the problem of organizing fragmented face data into efficient draw calls by packing attributes and managing memory layouts. It differs from sibling methods by focusing on the final buffer packing and mesh object construction rather than geometric traversal or triangle emission [G].

### [Voxel Face and Geometry Generation](11724-voxel-face-and-geometry-generation.md)
Converts a 3D occupancy grid or density field into a triangular mesh by emitting geometry only for voxel faces exposed to empty space or chunk boundaries. It solves the problem of efficiently rendering large voxel worlds by culling internal faces between adjacent solid voxels, thereby reducing vertex and index counts compared to rendering full cubes [G].

### [Topology-based Mesh Initialization](14744-topology-based-mesh-initialization.md)
Generates initial 3D meshes for shape-from-projections optimization by parsing topology type and component/material counts from a dataset name string. It differs from voxel-based blocky meshing methods by constructing parametric primitives (tori, icospheres) rather than extracting geometry from a density field [G].

### Box Geometry Definition
- **Definition**: A command to add or remove a box-shaped geometry from a scene or volume, optionally styling the resulting surfaces [S1, unofficial].
- **Parameters**:
    - `position`: Array of three numbers `[x, y, z]` specifying the box's position [S1, unofficial].
    - `size`: Array of three numbers `[width, height, depth]` or a single number for uniform size [S1, unofficial].
    - `style`: Optional object to style the carved walls, e.g., `{ default: { fill: '#222' } }` [S1, unofficial].

## Background
The concept of defining voxel geometry as static primitives and assembling them via face culling is foundational to voxel-based rendering engines [G]. Specific historical origins and the exact evolution of coordinate space conventions (`[0,1]` vs `[-0.5,0.5]`) are not given in the sources [G].

## Sources
[S1] meodai/heerich, https://github.com/meodai/heerich, fetched 2026-10-26 (unofficial)

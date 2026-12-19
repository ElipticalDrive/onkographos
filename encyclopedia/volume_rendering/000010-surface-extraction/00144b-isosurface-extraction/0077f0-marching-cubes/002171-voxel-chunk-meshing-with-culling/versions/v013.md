# Voxel Chunk Meshing with Culling

Also called: Face Culling Meshing, Block Face Culling

## Overview
Voxel Chunk Meshing with Culling is a surface extraction technique that generates a triangle mesh from a 3D voxel grid by iterating through every voxel and emitting geometry only for faces adjacent to empty space or non-solid materials . It solves the problem of rendering invisible internal faces by culling geometry where a solid voxel touches another solid voxel . Unlike [Naive Voxel Meshing](2376-naive-voxel-meshing.md) which emits all 6 faces per voxel regardless of occlusion, this method explicitly checks neighbors to hide internal faces . Unlike [Greedy Meshing](3670-gpu-voxel-mesh-generation.md), which merges adjacent coplanar quads into larger rectangles, Face Culling emits one unit quad per exposed face, resulting in a higher vertex count but significantly faster generation time .

## Shared principles
The method operates on a 3D voxel grid of dimensions $W \times H \times D$ [G]. It assumes a material ID system where $0$ represents empty/air and non-zero values represent solid materials [G]. The core mechanism involves iterating through every voxel $(x, y, z)$ in the chunk [G]. For each solid voxel, the algorithm checks all six adjacent neighbors along the axes $\pm X, \pm Y, \pm Z$ [G].

A face is exposed (and thus generated) if and only if the neighbor in that direction is empty (material ID $0$) [G]. If the neighbor is solid (non-zero), the face is internal and is culled (not generated) [G].

Boundary conditions are handled via a `boundary_policy` parameter [G]. When a neighbor coordinate falls outside the chunk bounds ($<0$ or $\ge$ dimension), the policy determines the neighbor's material:
*   **"air"**: The neighbor is treated as empty ($0$), exposing the face [G].
*   **"solid"**: The neighbor is treated as solid (non-zero), culling the face [G].

The output is a list of quads, where each quad represents a single unit face ($1 \times 1$) [G]. Each quad is defined by:
*   `axis`: The normal axis ($0=\text{X}, 1=\text{Y}, 2=\text{Z}$) [G].
*   `dir`: The direction sign ($+1$ for positive axis, $-1$ for negative axis) [G].
*   `slice`: The integer coordinate along the `axis` where the face lies [G].
*   `u, v`: The starting coordinates on the plane's local axes [G].
*   `material`: The ID of the voxel material [G].

The local axes $u$ and $v$ for a given `axis` are determined by:
$$ u = (\text{axis} + 1) \pmod 3 $$
$$ v = (\text{axis} + 2) \pmod 3 $$
This order ensures the cross product $\hat{u} \times \hat{v}$ results in $+\hat{\text{axis}}$ [G].

## Subtopics

### [Voxel Mesh Rendering with Texture Atlas & Per-Vertex Lighting](2185-voxel-mesh-rendering-with-texture-atlas-per-vertex-lighting.md)
This method renders voxel chunks as triangle meshes by mapping block faces to a horizontal texture atlas and applying per-vertex lighting with ambient occlusion (AO) in the fragment shader. It builds on [Voxel Chunk Meshing with Culling](2523-voxel-chunk-meshing-with-culling.md) to generate geometry, but distinguishes itself by packing multiple block textures into a single atlas strip and computing lighting factors per vertex rather than per-pixel, reducing fragment shader complexity. Unlike [Voxel Mesh Triangulation and Rendering](2230-voxel-mesh-triangulation-and-rendering.md) which may use separate textures or different lighting models, this approach optimizes texture sampling and supports smooth lighting transitions for blocks like cacti.

### [Voxel Mesh Triangulation and Rendering](2230-voxel-mesh-triangulation-and-rendering.md)
This method generates a triangle mesh from a 3D voxel grid of density values using the Marching Cubes algorithm. It converts a scalar field into a surface by iterating over cubes, determining intersection cases via a lookup table, and interpolating vertex positions on cube edges. It is chosen when a smooth isosurface is required from voxel data [G].

### [Face Culling Voxel Meshing](2268-face-culling-voxel-meshing.md)
Face Culling Voxel Meshing is a surface extraction technique that generates a triangle mesh for a 3D voxel chunk by iterating through every voxel and emitting a quad only for faces adjacent to empty space or non-solid materials. It solves the problem of rendering invisible internal faces by culling geometry where a solid voxel touches another solid voxel. Unlike [Greedy Meshing](3670-gpu-voxel-mesh-generation.md), which merges adjacent coplanar quads into larger rectangles, Face Culling emits one unit quad per exposed face, resulting in a higher vertex count but significantly faster generation time. It differs from [Naive Voxel Meshing](2376-naive-voxel-meshing.md) by explicitly checking neighbors to hide internal faces, whereas Naive Meshing emits all 6 faces per voxel regardless of occlusion.

### [Naive Voxel Meshing](2376-naive-voxel-meshing.md)
Naive Voxel Meshing is a brute-force surface extraction technique that generates a mesh by iterating through every voxel in a chunk and creating geometry for all six faces of every solid voxel, without checking for occlusion or adjacency. Unlike its sibling [Face Culling Voxel Meshing](2268-face-culling-voxel-meshing.md), which omits faces shared between adjacent solid voxels, Naive Voxel Meshing emits all six faces regardless of neighbors, resulting in high vertex redundancy and duplicate geometry for internal surfaces. It builds on the shared principles of [Voxel Chunk Meshing with Culling](2523-voxel-chunk-meshing-with-culling.md) but explicitly ignores the culling step.

### [GPU Marching Cubes (Face-based)](3674-gpu-marching-cubes-face-based.md)
A GPU-based surface extraction method that generates a triangle mesh from a voxel grid by processing each voxel independently on the GPU. It outputs vertices and indices into global buffers using atomic counters for parallel write safety. It differs from its parent, [Voxel Chunk Meshing with Culling](2523-voxel-chunk-meshing-with-culling.md), by operating on fixed-size chunks processed in parallel compute workgroups with explicit vertex and index buffer management, rather than returning a simple list of quads. It differs from [Chunked Marching Cubes Terrain Generation](21462-chunked-marching-cubes-terrain-generation.md) by using a face-based extraction that generates quads for exposed faces, rather than the classic Marching Cubes algorithm which interpolates vertices along edges to create triangles.

### [Marching Cubes Revisited](10126-marching-cubes-revisited.md)
Marching Cubes Revisited is a topologically correct variant of the standard Marching Cubes algorithm that eliminates surface ambiguities and holes in meshed implicit surfaces. Unlike the original Lorensen and Cline implementation, which relies on heuristic disambiguation tables that can fail under certain sign configurations, this method enforces strict interval constraints on the implicit function's gradient to guarantee that the resulting mesh is isotopic to the true surface. It operates by first approximating the surface on a regular grid and then refining the structure using a balanced octree.

### [Chunked Marching Cubes Terrain Generation](21462-chunked-marching-cubes-terrain-generation.md)
Chunked Marching Cubes Terrain Generation is a parallel, chunk-based Marching Cubes algorithm designed for infinite, destructible voxel terrain generation. It processes volumetric density data into triangle meshes using Unity's Job System and Burst Compiler to enable real-time modification and destruction. Unlike standard static Marching Cubes, it divides the terrain into independent chunks, allowing for dynamic updates and infinite world generation by regenerating only affected chunks. It differs from [Voxel Chunk Meshing with Culling](2523-voxel-chunk-meshing-with-culling.md) by using a continuous density field and isosurface extraction rather than discrete face culling, and from [GPU Marching Cubes (Face-based)](3674-gpu-marching-cubes-face-based.md) by relying on CPU-side parallel jobs for mesh generation.

### Convex Collision Mesh Generation
*   **Step**: Asynchronously collect voxel data around the player. Store solid/non-solid status in a single bit per voxel. On the CPU, build a convex collision mesh using a culling algorithm that generates a single quad for every face separating solid from non-solid data [S1, unofficial].
*   **Parameter**: Collider rebuild frequency: A couple of times per second [S1, unofficial].

## Background
The technique is commonly used in voxel-based games (e.g., Minecraft clones) to optimize rendering performance by reducing the number of draw calls and vertices sent to the GPU. By only rendering visible faces, the vertex count is reduced from $6 \times N$ (where $N$ is the number of solid voxels) to approximately $2 \times N$ to $4 \times N$ depending on the complexity of the shape . The "air" boundary policy is standard for chunked worlds to ensure the outer surface of a chunk is rendered, preventing gaps if adjacent chunks are not synchronized .

## Sources
[S1] Ray-Marched Voxel Simulation - Joris Rijsdijk, https://www.jorisar.nl/blog/VoxelPlayground/, fetched 2026-10-25 (unofficial)

# Trimesh Mesh Voxelization & Texture Color Mapping

Also called: Proximity-based Texture Mapping to Voxels, Schwarz and Seidel Voxelization, Voxel Density Field Generation from Mesh, Voxelization and Attribute Creation

## Overview
This method converts a triangle mesh into a 3D volumetric density field while simultaneously mapping surface attributes (such as vertex colors or texture coordinates) to the resulting voxels [S2, S3, unofficial]. It solves the problem of generating a structured volumetric representation from unstructured polygonal geometry for use in volume rendering or global illumination [S2, unofficial]. Unlike grid-based parallel voxelization that requires atomic operations for collision resolution, this approach uses per-triangle memory ranges and parallel stream compaction to build a sparse voxel octree (SVO) or hollow grid without contention [S1]. It is distinguished from sibling methods by its explicit handling of texture attribute mapping via barycentric projection and proximity queries, rather than simple binary occupancy [S1][S3, unofficial].

## How it works
The method operates in two primary modes depending on the target data structure: a GPU-based sparse voxel octree construction (Schwarz and Seidel) [S1] and a CPU-based hollow grid generation with proximity-based color mapping [S3, unofficial]. Both modes share the core logic of determining voxel occupancy via distance to the mesh surface and mapping attributes via barycentric coordinates.

### Inputs and Outputs
**Inputs:**
*   Triangle mesh $M$ with vertices $V = \{v_0, v_1, \dots, v_n\}$ and faces $F$.
*   Optional vertex colors or texture maps associated with $M$.
*   Voxel size $\delta$ (side length of a voxel) [S2, unofficial].
*   Grid resolution parameters (if fixed grid is used) [S3, unofficial].

**Outputs:**
*   A 3D density field (binary or sparse) where voxels near the mesh surface are marked as occupied [S2, unofficial].
*   A color/attribute array $C$ of shape $(X, Y, Z, 4)$ mapping RGBA values to each voxel [S3, unofficial].
*   (GPU variant) A Morton queue of valid voxel-attribute pairs for SVO construction [S1].

### Data Structures
1.  **Voxel Grid (Hollow):** A 3D array or sparse structure representing the voxel space. In the CPU implementation, it is initialized as a "hollow" grid containing only surface points [S3, unofficial].
2.  **Color Array:** A NumPy array or equivalent buffer of shape $(X, Y, Z, 4)$, where $X, Y, Z$ are the grid dimensions and 4 represents RGBA components [S3, unofficial].
3.  **Morton Queue (GPU):** A list of tuples `(morton_index, attributes)` storing valid voxel-attribute pairs, sorted by Morton index to facilitate hierarchical tree construction [S1].
4.  **Proximity Query Structure:** A spatial index (e.g., KD-tree or brute-force list) enabling fast distance queries between voxel points and mesh vertices [S3, unofficial].

### Steps

#### Phase 1: Grid Initialization and Bounding Box
1.  Calculate the axis-aligned bounding box (AABB) of the mesh $M$. Let the bounds be $[x_{min}, x_{max}] \times [y_{min}, y_{max}] \times [z_{min}, z_{max}]$ [S2, unofficial].
2.  Determine grid dimensions $(N_x, N_y, N_z)$ by dividing the box size by the voxel size $\delta$ and adding 1 to ensure full coverage:
    $$ N_x = \lfloor \frac{x_{max} - x_{min}}{\delta} \rfloor + 1 $$
    (Analogous for $N_y, N_z$) [S2, unofficial].
3.  Initialize the voxel grid. For the hollow grid approach, create a list of voxel centers or a sparse representation [S3, unofficial]. For the GPU approach, allocate per-triangle voxel memory ranges [S1].

#### Phase 2: Voxelization (Occupancy)
For each triangle $T \in F$ with vertices $v_0, v_1, v_2$:

1.  Compute the triangle normal $\mathbf{n}$:
    $$ \mathbf{n} = \frac{(v_1 - v_0) \times (v_2 - v_0)}{\|(v_1 - v_0) \times (v_2 - v_0)\|} $$
    [S2, unofficial].
2.  Determine the range of grid cells $(minCell_x, maxCell_x, minCell_y, maxCell_y, minCell_z, maxCell_z)$ that overlap with the triangle's bounding box [S1].
3.  Iterate through each voxel index $(i, j, k)$ in the overlapping range.
4.  Compute the voxel center position $\mathbf{p}_{vox}$:
    $$ \mathbf{p}_{vox}[axis] = box_{lo}[axis] + (index + 0.5) \cdot \delta $$
    where $box_{lo}$ is the minimum corner of the bounding box [S2, unofficial].
5.  Calculate the signed distance from the voxel center to the triangle plane:
    $$ d_{plane} = | \mathbf{n} \cdot (\mathbf{p}_{vox} - v_0) | $$
    [S2, unofficial].
6.  Check if the voxel is close enough to the plane using the threshold $\delta \cdot \frac{\sqrt{3}}{2} \approx \delta \cdot 0.87$:
    $$ \text{If } d_{plane} < \delta \cdot 0.87 \text{, proceed to projection.} $$
    [S2, unofficial].
7.  Project the voxel center onto the triangle plane:
    $$ \mathbf{p}_{proj} = \mathbf{p}_{vox} - \mathbf{n} \cdot (\mathbf{n} \cdot (\mathbf{p}_{vox} - v_0)) $$
    [S2, unofficial].
8.  Compute barycentric coordinates $(u, v)$ of $\mathbf{p}_{proj}$ relative to $v_0, v_1, v_2$ using the standard dot-product method [S2, unofficial].
9.  Check if the projected point is inside or near the triangle using relaxed barycentric bounds:
    $$ u \ge -0.5, \quad v \ge -0.5, \quad u + v \le 1.5 $$
    [S2, unofficial].
10. If the condition is true, mark the voxel as occupied (density = 1.0) [S2, unofficial].

#### Phase 3: Attribute Mapping (Color/Texture)
Attributes are mapped simultaneously with voxelization in the GPU implementation [S1] or via proximity queries in the CPU implementation [S3, unofficial].

**GPU Implementation (Barycentric Projection):**
1.  During the voxelization step (Step 2.9 above), if the voxel is marked occupied:
2.  Determine texture coordinates $(u, v)$ from the barycentric coordinates computed in Step 2.8.
3.  If the voxel center was not projected onto the triangle (i.e., the barycentric check failed or the point is outside), clamp the $(u, v)$ coordinates to the nearest edge of the triangle [S1].
4.  Perform a texture lookup using the clamped or computed $(u, v)$ to retrieve the color/attribute value [S1].
5.  Store the pair `(morton_index, attribute)` in the per-triangle memory [S1].
6.  After processing all triangles, perform parallel stream compaction to remove empty slots from the per-triangle voxel memory [S1].
7.  Copy the list of valid voxel-attribute pairs into the Morton queue [S1].

**CPU Implementation (Proximity Query):**
1.  Create a proximity query object for the mesh: $Q = \text{ProximityQuery}(M)$ [S3, unofficial].
2.  For each point $\mathbf{p}$ in the hollow voxel grid:
    a. Query $Q$ to find the closest mesh vertex $v_{closest}$ and its distance [S3, unofficial].
    b. Extract the color of $v_{closest}$ from the mesh's vertex colors (e.g., `mesh.visual.vertex_colors`) [S3, unofficial].
    c. Map this color to the corresponding position in the color array $C$ of shape $(X, Y, Z, 4)$ [S3, unofficial].
3.  Convert the voxel grid to a mesh with colors using the mapped array: $M_{vox} = \text{voxel\_grid.as\_boxes}(colors=C)$ [S3, unofficial].

### Parameters
*   **voxel_size ($\delta$):** The side length of each voxel. Determines the resolution of the density field. Typical values depend on the scene scale; smaller $\delta$ increases accuracy but memory usage [S2, unofficial].
*   **Relaxed Barycentric Threshold:** The constant $0.5$ in the bounds $u \ge -0.5$, etc., allows for voxels slightly outside the triangle boundary to be filled, ensuring a continuous surface representation [S2, unofficial].

### Edge Cases and Pitfalls
*   **Non-Watertight Meshes:** If the input mesh is not perfectly watertight (common in Structure from Motion reconstructions), the voxelized mesh may exhibit holes [S3, unofficial].
*   **Precision:** Floating-point precision in barycentric coordinate calculation can lead to artifacts at very small voxel sizes.
*   **Boundary Conditions:** The bounding box calculation must include a margin or the "+1" logic to ensure the mesh surface is fully covered by the grid [S2, unofficial].
*   **Clamping:** When projecting outside the triangle, clamping to the nearest edge is critical to avoid undefined texture lookups [S1].

### Pseudocode (CPU Proximity-Based Variant)
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import trimesh

def voxelize_mesh_with_colors(mesh, voxel_size):
    """
    Voxelize a mesh into a hollow grid and map vertex colors to voxels.
    """
    # 1. Extract vertex colors
    # Ensure mesh has vertex colors; if not, default to white
    if not hasattr(mesh.visual, 'vertex_colors'):
        mesh.visual.vertex_colors = np.ones((len(mesh.vertices), 4)) * 255
    
    vertex_colors = mesh.visual.vertex_colors
    
    # 2. Create hollow voxel grid
    # trimesh.voxel.creation.voxelize returns a VoxelGrid object
    voxel_grid = mesh.voxelize(voxel_size=voxel_size, method='hollow')
    
    # 3. Get voxel points (centers)
    voxel_points = voxel_grid.points
    
    # 4. Setup proximity query
    # Find closest vertex for each voxel point
    closest_vertex_indices, distances = trimesh.proximity.closest_point(
        mesh, voxel_points
    )
    
    # 5. Map colors
    # Extract colors of the closest vertices
    mapped_colors = vertex_colors[closest_vertex_indices]
    
    # 6. Reshape colors to grid dimensions
    # voxel_grid.shape gives (nx, ny, nz)
    nx, ny, nz = voxel_grid.shape
    color_array = mapped_colors.reshape(nx, ny, nz, 4)
    
    # 7. Create output mesh with colors
    voxel_mesh = voxel_grid.as_boxes(colors=color_array)
    
    return voxel_mesh, color_array
```

## Subtopics

### [De-Gridified Voxels / Spheres GI](22288-de-gridified-voxels-spheres-gi.md)
Represents triangle meshes as collections of free-floating spheres rather than grid-bound voxels. Unlike grid-bound voxels, spheres allow mesh rotation and translation without re-voxelization because spheres are part of the mesh, not splatted into a grid. Unlike SDFGI, this method avoids cascade leakage issues at higher distances and does not require expensive re-voxelization for dynamic objects upon movement.

## Operating characteristics
*   **Time Complexity:**
    *   CPU (Proximity): $O(N_v \cdot N_{vox})$ for naive distance queries, reducible to $O(N_v \log N_{vox})$ with spatial indexing, where $N_v$ is the number of voxels and $N_{mesh}$ is the number of triangles. The barycentric projection method is $O(N_{tri} \cdot N_{cells\_overlap})$ [S1][S2, unofficial].
    *   GPU (Stream Compaction): Parallel processing of triangles with compaction overhead. Efficient for large meshes but requires significant GPU memory for the Morton queue [S1].
*   **Memory Complexity:**
    *   CPU: $O(X \cdot Y \cdot Z)$ for the color array and grid structure [S3, unofficial].
    *   GPU: $O(N_{occupied\_voxels})$ for the Morton queue and SVO nodes [S1].
*   **Strengths:**
    *   Produces accurate surface attributes (colors/textures) on voxels [S1][S3, unofficial].
    *   Avoids atomic operation contention in GPU implementations [S1].
    *   Simple to implement on CPU using existing libraries like Trimesh [S3, unofficial].
*   **Limitations:**
    *   Holes may appear in non-watertight meshes [S3, unofficial].
    *   Grid-based methods require re-voxelization for dynamic objects (unlike sphere-based variants) [S1].
    *   Resolution is limited by voxel size; small details may be lost if $\delta$ is too large [S2, unofficial].
*   **When to use:** When a volumetric representation with accurate surface attributes is needed for volume rendering or GI, and the mesh is static or can be affordably re-voxelized.
*   **When not to use:** For highly dynamic scenes where re-voxelization is too expensive (use [De-Gridified Voxels](22288-de-gridified-voxels-spheres-gi.md) instead) or when a binary occupancy field without attributes is sufficient (use simpler binary voxelization).

## Background
The method originates from the work of Schwarz and Seidel [2010], who proposed a GPU-based voxelization technique for sparse voxel octrees that avoids atomic operations by using per-triangle memory and stream compaction [S1]. The attribute mapping via barycentric coordinates allows for sophisticated visual attributes to be baked into the voxel grid [S1]. In the CPU domain, the method is commonly implemented using libraries like Trimesh and PyVista, which provide tools for hollow voxelization and proximity-based color mapping [S3, unofficial]. It is widely used in procedural generation (e.g., floating islands) and global illumination precomputation [S2, unofficial][S1].

## Sources
[S1] Grid-free out-of-core voxelization to sparse voxel octrees on GPU, https://doi.org/10.1145/2790060.2790067, fetched 2026-11-05
[S2] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S3] How to Voxelize Meshes and Point Clouds in Python - Medium, https://medium.com/data-science/how-to-voxelize-meshes-and-point-clouds-in-python-ca94d403f81d, fetched 2026-10-28 (unofficial)

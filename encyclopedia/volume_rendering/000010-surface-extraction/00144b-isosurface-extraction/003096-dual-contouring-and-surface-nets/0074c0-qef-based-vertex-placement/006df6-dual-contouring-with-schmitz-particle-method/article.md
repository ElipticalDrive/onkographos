# Dual Contouring with Schmitz Particle Method

Also called: CalculateCellVertex, DC with Schmitz Particles, Schmitz Particle Method, Schmitz Particle Vertex Smoothing, Voxel terrain meshing

## Overview
This method generates a mesh from voxel data by placing a single vertex inside each grid cell intersecting the isosurface, refining its position using a force-based smoothing technique called Schmitz particles [S1, unofficial]. Unlike standard Dual Contouring which solves a global Quadratic Error Function (QEF) to find the optimal vertex position, this approach uses local force accumulation from cell corners to iteratively adjust the vertex [S1, unofficial]. It is primarily designed for GPU-based voxel terrain generation, supporting multiple material indices and smooth texture transitions via geometry shaders [S1, unofficial].

## How it works
The method operates on a regular grid where each cell contains scalar values or occupancy states [G]. It generates a mesh by placing a single vertex inside each grid cell intersecting the isosurface [S1, unofficial]. The vertex position is determined by initializing it at the cell center and then applying iterative force updates derived from the cell's corner intersection data [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   Voxel volume buffer containing scalar values or occupancy states [S1, unofficial].
*   CSG (Constructive Solid Geometry) operations buffer (optional, for boolean operations) [S1, unofficial].
*   Parameters: `VoxelVolumeToWorldSpaceOffset` (Vector3), `maxNumberOfIntersections` (uint, typically 6), `schmitzParticleIterations` (uint), `schmitzParticleStepSize` (float) [S1, unofficial].

**Outputs:**
*   A mesh consisting of vertices and triangles [G].
*   Vertices contain position, normal, and a `materialIndex` (uint) [S1, unofficial].
*   Triangles are generated based on the connectivity of vertices within and between cells [G].

### Data Structures
The implementation uses specific structures for GPU processing:

1.  **Intersection**:
    *   `position`: `float3` (world space or local space intersection point) [S1, unofficial].
    *   `normal`: `float3` (unit normal vector at the intersection) [S1, unofficial].
    *   `materialIndex`: `uint` [S1, unofficial].

2.  **CellVertexInfo**:
    *   `index`: `uint`. Initialized to `nullVertexIndex` (-1). Tracks the generated vertex for the cell [S1, unofficial].

3.  **GPUVoxelVolumeCSGOperation**:
    *   Struct size defined by `GPUVoxelVolumeCSGOperation.SizeInBytes`. Used in the CSG operations buffer [S1, unofficial].

4.  **GPUVertex**:
    *   Contains material index information and other vertex attributes, retrieved via `Mesh.MeshData.GetVertexData<GPUVertex>` [S1, unofficial].

### Algorithm Steps

1.  **Generate Voxel Volume**: Set the world space offset and voxel volume buffer on the compute shader [S1, unofficial]. Dispatch the compute shader with the number of voxels as the thread group count [S1, unofficial].
2.  **Apply CSG Operations** (if applicable): Iterate through the list of CSG operations in chunks limited by buffer capacity (`m_voxelVolumeCSGOperationsBufferCapacity`) [S1, unofficial]. For each chunk, set the operations buffer and count, then dispatch the compute shader [S1, unofficial].
3.  **Request Mesh Generation**: Call the mesh generation request with the voxel volume buffer, current LOD, target LOD, vertex count, triangle count, world position, and a callback delegate [S1, unofficial].
4.  **Initialize Vertex**:
    *   For each cell, identify intersection points and normals [S1, unofficial].
    *   Initialize the vertex position $v$ as the average of the intersection positions [S1, unofficial].
    *   Initialize the vertex normal $n$ as the normalized average of the intersection normals [S1, unofficial].
    *   Determine the dominant material index for the cell by counting occurrences of each material index in the cell corners. Store counts in `uint4` arrays to save registers. Find the material index with the highest count [S1, unofficial].
5.  **Calculate Corner Forces**:
    *   For each of the 8 cell corners, calculate the force exerted by that corner on the vertex [S1, unofficial].
    *   Calculate distance from corner to plane: $d = \text{dot}(normal, corner - position)$ [S1, unofficial].
    *   Calculate voxel corner to plane vector: $F_{corner} = -d \times normal$ [S1, unofficial].
    *   Store the calculated forces for each corner index [S1, unofficial].
6.  **Iterative Smoothing (Schmitz Particles)**:
    *   Iterate `schmitzParticleIterations` times [S1, unofficial].
    *   In each iteration, calculate the combined force acting on the vertex based on its current position using barycentric-like weights [S1, unofficial].
    *   Update the vertex position: $v_{new} = v_{old} + \text{schmitzParticleStepSize} \times F_{combined}(v_{old})$ [S1, unofficial].
7.  **Transform Position**: Transform the final vertex position from local space to voxel volume space: $v_{final} = \text{VoxelToVoxelVolumeSpace}(coordinate, v_{new})$ [S1, unofficial].
8.  **Generate Triangles**: Connect vertices to form triangles [G]. If neighboring vertices have different material indices, duplicate the neighboring vertices, assign the same material index to the duplicates, and form triangles using the current cell's vertex and the neighboring duplicates [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lerp(a, b, t):
    """Linear interpolation between two 3D vectors."""
    return [a[i] + t * (b[i] - a[i]) for i in range(3)]

def dot(v1, v2):
    """Dot product of two 3D vectors."""
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def normalize(v):
    """Normalize a 3D vector."""
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if length < 1e-12:
        return [0.0, 0.0, 0.0]
    return [v[0]/length, v[1]/length, v[2]/length]

def calculate_force(corner, intersection_pos, intersection_normal):
    """
    Calculate the force vector from a cell corner to the intersection plane.
    Formula: distance = dot(normal, corner - position)
             force = -distance * normal
    """
    diff = [corner[i] - intersection_pos[i] for i in range(3)]
    distance = dot(intersection_normal, diff)
    return [-distance * intersection_normal[i] for i in range(3)]

def calculate_combined_force(vertex_pos, forces):
    """
    Interpolate forces between opposite corners of the cell using barycentric-like weights.
    Weights: alpha=x, beta=z, gamma=y.
    Interpolation order: X (0-3, 4-7, 1-2, 5-6) -> Z (03-47, 12-56) -> Y.
    """
    alpha = vertex_pos[0]
    beta = vertex_pos[2]
    gamma = vertex_pos[1]
    
    # Interpolate along X
    f03 = lerp(forces[0], forces[3], alpha)
    f47 = lerp(forces[4], forces[7], alpha)
    f12 = lerp(forces[1], forces[2], alpha)
    f56 = lerp(forces[5], forces[6], alpha)
    
    # Interpolate along Z
    f0347 = lerp(f03, f47, beta)
    f1256 = lerp(f12, f56, beta)
    
    # Interpolate along Y
    return lerp(f0347, f1256, gamma)

def get_dominant_material_index(corner_material_indices):
    """
    Count occurrences of each material index in the cell corners.
    Store counts in uint4 arrays to save registers.
    Find the material index with the highest count.
    """
    counts = {}
    for idx in corner_material_indices:
        counts[idx] = counts.get(idx, 0) + 1
    return max(counts, key=counts.get)

def dual_contouring_schmitz(cell_min, cell_max, intersections, schmitz_particle_iterations, schmitz_particle_step_size):
    """
    Main function for Schmitz Particle Dual Contouring.
    """
    # Handle empty cell
    if not intersections:
        return [(cell_min[i] + cell_max[i]) / 2.0 for i in range(3)], [0.0, 0.0, 0.0]
        
    # Initialize vertex with average intersection data
    avg_pos = [sum(p[i] for p, n in intersections) / len(intersections) for i in range(3)]
    avg_norm = normalize([sum(n[i] for p, n in intersections) for i in range(3)])
    
    vertex_pos = avg_pos
    vertex_norm = avg_norm
    
    # Generate 8 cell corners in local space [0,1]^3
    corners = []
    for i in range(8):
        corners.append([
            (i >> 2) & 1,
            (i >> 1) & 1,
            (i >> 0) & 1
        ])
        
    # Calculate forces for each cell corner
    forces = []
    for corner in corners:
        forces.append(calculate_force(corner, avg_pos, avg_norm))
        
    # Iterate Schmitz particles
    for _ in range(schmitz_particle_iterations):
        combined = calculate_combined_force(vertex_pos, forces)
        vertex_pos = [vertex_pos[i] + schmitz_particle_step_size * combined[i] for i in range(3)]
        
    # Clamp to cell bounds [G]
    clamped_pos = [max(cell_min[i], min(cell_max[i], vertex_pos[i])) for i in range(3)]
    return clamped_pos, vertex_norm
```

### Parameters
*   `schmitzParticleIterations`: Number of iterations for the Schmitz particle optimization [S1, unofficial].
*   `schmitzParticleStepSize`: Step size for each Schmitz particle iteration [S1, unofficial].
*   `maxNumberOfIntersections`: Maximum number of intersections stored per cell. Value: 6 [S1, unofficial].
*   `VoxelVolumeToWorldSpaceOffset`: A vector3 parameter passed to the compute shader to define the world space offset of the voxel volume being generated [S1, unofficial].
*   `NumberOfVoxelVolumeCSGOperations`: An integer parameter indicating the number of CSG operations currently in the buffer [S1, unofficial].

### Edge Cases and Pitfalls
*   **CSG Operation Buffer Capacity**: The number of CSG operations processed per dispatch is limited by the buffer capacity (`m_voxelVolumeCSGOperationsBufferCapacity`) [S1, unofficial]. Operations must be processed in chunks to handle larger lists [S1, unofficial].
*   **Register Usage**: Static arrays (intersections, forces, etc.) are declared globally/statically rather than passed as function parameters to avoid excessive temporary register usage by the compiler [S1, unofficial].
*   **Material Index Duplication**: If neighboring vertices have different material indices, vertices must be duplicated to ensure correct texture mapping [S1, unofficial].
*   **Precision**: The method relies on floating-point arithmetic for force calculations and position updates [G]. Precision issues may arise with very small step sizes or large coordinate values [G].

## Subtopics

### [Dual Contouring with Distance and Hermite Energy Optimization](23404-dual-contouring-with-distance-and-hermite-energy-optimizatio.md)
This method reconstructs a quad mesh from Signed Distance Function (SDF) data on a regular grid by locally updating vertex positions within each cell to minimize a combined energy of distance to SDF samples and Hermite consistency. It avoids global geometric flow by using local updates, which removes the complexity of signed energy treatment required by methods like Sellán et al. [2023] that rely on global optimization. Unlike global approaches, it iteratively corrects initial Hermite data to recover sharp features without requiring exact Hermite data or access to SDF function derivatives.

## Operating characteristics
*   **Time Complexity**: The method performs a fixed number of iterations (`schmitzParticleIterations`) per cell [S1, unofficial]. Each iteration involves calculating combined forces, which is $O(1)$ per cell due to the constant number of corners and interpolations [G]. Thus, the time complexity is $O(N)$ where $N$ is the number of cells [G].
*   **Memory Complexity**: The memory usage is proportional to the number of cells and the number of intersections per cell [G]. The use of static arrays and `uint4` for material counts helps optimize register usage on the GPU [S1, unofficial].
*   **Performance**: The GPU-based approach is designed for high performance, but reading back the mesh to the CPU can be a bottleneck [S1, unofficial].
*   **Strengths**: Supports multiple material indices and smooth texture transitions [S1, unofficial]. Local updates avoid the complexity of global optimization [S1, unofficial].
*   **Limitations**: The method may not recover sharp features as well as QEF-based methods if the Hermite data is not accurate [G]. The step size and iteration count are critical parameters that may require tuning [G].
*   **When to use**: Suitable for voxel terrain generation where multiple materials and smooth texture blending are required, and where global QEF solving is too expensive or complex [G].
*   **When not to use**: Not suitable for scenes requiring high-fidelity sharp feature recovery without additional Hermite data correction [G].

## Background
The method is described in an unofficial GitHub repository by Tantenfisch [S1, unofficial]. The author implemented various voxel terrain algorithms (Marching Cubes, Cubical Marching Squares, Dual Contouring) and noticed that existing implementations often lacked features like level of detail or multiple material support [S1, unofficial]. The Schmitz Particle Method was developed as part of this GPU-based voxel terrain generation project [S1, unofficial]. The project was not released as a complete asset due to lack of motivation and feature completeness, but the code was published for free [S1, unofficial].

## Sources
[S1] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)

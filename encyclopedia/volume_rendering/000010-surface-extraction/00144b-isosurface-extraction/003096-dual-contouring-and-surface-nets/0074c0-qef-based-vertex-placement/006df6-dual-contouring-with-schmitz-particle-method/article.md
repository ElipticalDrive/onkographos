# Dual Contouring with Schmitz Particle Method

Also called: CalculateCellVertex, DC with Schmitz Particles, Schmitz Particle Method, Schmitz Particle Vertex Smoothing, Voxel terrain meshing

## Overview
This method generates a mesh from voxel data by placing a single vertex inside each grid cell intersecting the isosurface and refining its position using a force-based smoothing technique known as Schmitz particles [S1, unofficial]. It avoids global geometric flow and exact Hermite data requirements by using local force accumulation to recover sharp features [S1, unofficial]. Unlike QEF-based methods that minimize quadratic error functions, this approach iteratively updates vertex positions based on forces derived from cell corner distances to intersection planes [S1, unofficial].

## How it works
The method operates on a regular grid where each cell contains scalar values or occupancy states [G]. It generates a mesh by placing a single vertex inside each grid cell intersecting the isosurface [G]. The vertex position is determined by initializing it at the average of intersection points and then refining it through iterative force accumulation from cell corners [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- Voxel volume data (scalar field or occupancy) [G].
- CSG operations buffer (for constructive solid geometry modifications) [S1, unofficial].
- Parameters: `VoxelVolumeToWorldSpaceOffset` (vector3), `maxNumberOfIntersections` (uint, value 6), `schmitzParticleIterations` (uint), `schmitzParticleStepSize` (float) [S1, unofficial].

**Outputs:**
- A mesh with vertices placed inside cells, each associated with a material index [S1, unofficial].
- Triangle connectivity derived from cell vertices [S1, unofficial].

### Data Structures
**GPUVoxelVolumeCSGOperation:** Struct for CSG operations buffer, size defined by `GPUVoxelVolumeCSGOperation.SizeInBytes` [S1, unofficial].
**GPUGenerationGraphNode:** Struct for generation graph nodes buffer, size defined by `GPUGenerationGraphNode.SizeInBytes` [S1, unofficial].
**GPUVertex:** Vertex structure containing material index information, retrieved via `Mesh.MeshData.GetVertexData<GPUVertex>` [S1, unofficial].
**CellVertexInfo:** Struct with `uint index`, initialized to `nullVertexIndex` (-1) [S1, unofficial].
**Intersection:** Struct with `float3 position`, `float3 normal`, `uint materialIndex` [S1, unofficial].

### Steps
1. **Generate Voxel Volume:** Set the world space offset and voxel volume buffer on the compute shader, then dispatch the compute shader with the number of voxels as the thread group count [S1, unofficial].
2. **Apply CSG Operations:** Iterate through the list of CSG operations in chunks of size 'stride' (limited by buffer capacity). For each chunk, set the operations buffer, set the count, and dispatch the compute shader [S1, unofficial].
3. **Request Mesh Generation:** Call `WorldManager.DualContouring.RequestMeshAsync` with the voxel volume buffer, current LOD, target LOD, vertex count, triangle count, world position, and a callback delegate [S1, unofficial].
4. **Initialize Vertex:** For each cell, initialize the vertex with the center position (average of intersection positions) and average normal (normalized). Set the material index via `GetDominantMaterialIndex()` [S1, unofficial].
5. **Calculate Forces for Corners:** For each of the 8 cell corners, calculate the force:
   - Calculate distance from corner to plane: $distance = \text{dot}(normal, corner - position)$ [S1, unofficial].
   - Calculate voxelCornerToPlaneVector: $voxelCornerToPlaneVector = -distance \times normal$ [S1, unofficial].
   - Store forces in `forces[cornerIndex]` [S1, unofficial].
6. **Iterate Schmitz Particles:** Repeat `schmitzParticleIterations` times:
   - Calculate combined force at the current vertex position using barycentric-like weights based on center coordinates (alpha=x, beta=z, gamma=y) [S1, unofficial].
   - Interpolate forces between opposite corners of the cell:
     - First interpolate along X: `force03`, `force47`, `force12`, `force56` [S1, unofficial].
     - Then interpolate along Z: `force0347`, `force1256` [S1, unofficial].
     - Finally interpolate along Y: `final force` [S1, unofficial].
   - Update vertex position: $vertex.SetPosition(vertex.GetPosition() + schmitzParticleStepSize \times CalculateCombinedForce(vertex.GetPosition()))$ [S1, unofficial].
7. **Transform Vertex:** Transform the final vertex position from local space to voxel volume space: $vertex.SetPosition(VoxelToVoxelVolumeSpace(coordinate, vertex.GetPosition()))$ [S1, unofficial].

### Formulas
- **Distance to Plane:** $d = \mathbf{n} \cdot (\mathbf{c} - \mathbf{p})$, where $\mathbf{n}$ is the normal, $\mathbf{c}$ is the corner position, and $\mathbf{p}$ is the intersection point [S1, unofficial].
- **Corner Force:** $\mathbf{F}_c = -d \cdot \mathbf{n}$ [S1, unofficial].
- **Combined Force Interpolation:**
  - Let $\alpha = x$, $\beta = z$, $\gamma = y$ be the barycentric-like weights based on the vertex's position within the cell [S1, unofficial].
  - Interpolate along X: $\mathbf{F}_{03} = (1-\alpha)\mathbf{F}_0 + \alpha\mathbf{F}_3$, $\mathbf{F}_{47} = (1-\alpha)\mathbf{F}_4 + \alpha\mathbf{F}_7$, etc. [S1, unofficial].
  - Interpolate along Z: $\mathbf{F}_{0347} = (1-\beta)\mathbf{F}_{03} + \beta\mathbf{F}_{47}$, etc. [S1, unofficial].
  - Interpolate along Y: $\mathbf{F}_{final} = (1-\gamma)\mathbf{F}_{0347} + \gamma\mathbf{F}_{1256}$ [S1, unofficial].
- **Vertex Update:** $\mathbf{v}_{new} = \mathbf{v}_{old} + \text{schmitzParticleStepSize} \cdot \mathbf{F}_{combined}$ [S1, unofficial].

### Parameters
- `VoxelVolumeToWorldSpaceOffset`: Vector3 defining the world space offset of the voxel volume [S1, unofficial].
- `maxNumberOfIntersections`: Maximum number of intersections stored per cell. Value: 6 [S1, unofficial].
- `schmitzParticleIterations`: Number of iterations for the Schmitz particle optimization [S1, unofficial].
- `schmitzParticleStepSize`: Step size for the Schmitz particle optimization [S1, unofficial].

### Edge Cases and Pitfalls
- **CSG Operation Buffer Capacity:** The number of CSG operations processed per dispatch is limited by the buffer capacity. Operations are processed in chunks to handle larger lists [S1, unofficial].
- **Register Usage:** Static arrays (intersections, forces, etc.) are declared globally/statically rather than passed as function parameters to avoid excessive temporary register usage by the compiler [S1, unofficial].
- **Material Index Mismatch:** If neighboring vertices have different material indices, duplicate the neighboring vertices and assign the same material index to the duplicates to maintain smooth texture transitions [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def lerp(a, b, t):
    return [a[i] + t * (b[i] - a[i]) for i in range(3)]

def calculate_force(corner, intersection_pos, normal):
    distance = dot(normal, [corner[i] - intersection_pos[i] for i in range(3)])
    return [-distance * normal[i] for i in range(3)]

def calculate_combined_force(vertex_pos, forces, cell_size):
    alpha = vertex_pos[0] / cell_size[0]
    beta = vertex_pos[2] / cell_size[2]
    gamma = vertex_pos[1] / cell_size[1]
    alpha = max(0.0, min(1.0, alpha))
    beta = max(0.0, min(1.0, beta))
    gamma = max(0.0, min(1.0, gamma))
    f03 = lerp(forces[0], forces[3], alpha)
    f47 = lerp(forces[4], forces[7], alpha)
    f12 = lerp(forces[1], forces[2], alpha)
    f56 = lerp(forces[5], forces[6], alpha)
    f0347 = lerp(f03, f47, beta)
    f1256 = lerp(f12, f56, beta)
    return lerp(f0347, f1256, gamma)

def get_dominant_material_index(corner_indices):
    counts = [0] * 256
    for idx in corner_indices:
        counts[idx] += 1
    return max(range(256), key=lambda i: counts[i])

def get_corner(corner_idx, cell_min, cell_max):
    x = cell_min[0] if (corner_idx & 1) == 0 else cell_max[0]
    y = cell_min[1] if (corner_idx & 2) == 0 else cell_max[1]
    z = cell_min[2] if (corner_idx & 4) == 0 else cell_max[2]
    return [x, y, z]

def place_vertex_schmitz(cell_min, cell_max, intersections, corner_material_indices, schmitz_particle_iterations, schmitz_particle_step_size):
    cell_size = [cell_max[i] - cell_min[i] for i in range(3)]
    center = [(cell_min[i] + cell_max[i]) / 2.0 for i in range(3)]
    vertex_pos = center[:]
    avg_normal = [0.0, 0.0, 0.0]
    for p, n, _ in intersections:
        avg_normal[0] += n[0]; avg_normal[1] += n[1]; avg_normal[2] += n[2]
    norm_len = math.sqrt(avg_normal[0]**2 + avg_normal[1]**2 + avg_normal[2]**2)
    if norm_len > 1e-12:
        avg_normal = [n / norm_len for n in avg_normal]
    else:
        avg_normal = [0.0, 1.0, 0.0]
    material_index = get_dominant_material_index(corner_material_indices)
    forces = [None] * 8
    for i in range(8):
        corner = get_corner(i, cell_min, cell_max)
        if intersections:
            p, n, _ = intersections[0]
            forces[i] = calculate_force(corner, p, n)
        else:
            forces[i] = [0.0, 0.0, 0.0]
    for _ in range(schmitz_particle_iterations):
        combined = calculate_combined_force(vertex_pos, forces, cell_size)
        vertex_pos = [vertex_pos[i] + schmitz_particle_step_size * combined[i] for i in range(3)]
    vertex_pos = [max(cell_min[i], min(cell_max[i], vertex_pos[i])) for i in range(3)]
    return vertex_pos, material_index
```

## Subtopics

### [Dual Contouring with Distance and Hermite Energy Optimization](23404-dual-contouring-with-distance-and-hermite-energy-optimizatio.md)
This method reconstructs a quad mesh from Signed Distance Function (SDF) data on a regular grid by locally updating vertex positions within each cell to minimize a combined energy of distance to SDF samples and Hermite consistency. It avoids global geometric flow by using local updates, which removes the complexity of signed energy treatment required by methods like Sellán et al. [2023] that rely on global optimization. Unlike global approaches, it iteratively corrects initial Hermite data to recover sharp features without requiring exact Hermite data or access to SDF function derivatives.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of cells, as each cell is processed independently. The Schmitz particle iterations add a constant factor per cell [G].
- **Memory Complexity:** Linear with respect to the number of cells, storing vertex positions, normals, and material indices [G].
- **Scaling:** Scales well on GPU due to parallel processing of cells. Limited by CSG operation buffer capacity, requiring chunked processing for larger lists [S1, unofficial].
- **Measured Performance:** Not given in the sources.
- **When to Use:** Suitable for voxel terrain meshing with multiple materials and smooth texture transitions [S1, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
The method originates from an unofficial implementation by Tantenfisch for voxel terrain meshing in Unity, leveraging compute shaders for GPU acceleration [S1, unofficial]. It was developed to address the lack of features like level of detail and multiple material support in existing voxel terrain algorithms [S1, unofficial]. The Schmitz particle technique is adapted from vertex smoothing methods to refine vertex positions based on forces from cell corners [S1, unofficial].

## Sources
[S1] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)

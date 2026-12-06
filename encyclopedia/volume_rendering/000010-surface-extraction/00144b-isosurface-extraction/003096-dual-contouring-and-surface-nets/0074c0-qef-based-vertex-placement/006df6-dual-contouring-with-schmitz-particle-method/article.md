# Dual Contouring with Schmitz Particle Method

Also called: CalculateCellVertex, DC with Schmitz Particles, Schmitz Particle Method, Schmitz Particle Vertex Smoothing, Voxel terrain meshing

## Overview
A mesh generation and vertex smoothing technique that refines vertex positions within voxel cells by accumulating forces derived from surface intersection data (position and normal) at cell corners [S1, unofficial]. It sets itself apart from standard Dual Contouring by replacing the Quadratic Error Function (QEF) minimization with an iterative force-based optimization using "Schmitz particles," which is particularly suited for GPU compute shaders in voxel terrain generation where material indices and smooth texture transitions are required [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel volume buffer containing CSG operations, world space offset, intersection data (position, normal, material index) at cell corners, and optimization parameters [S1, unofficial].
*   **Output:** A mesh with vertices positioned inside cells, each associated with a dominant material index and smoothed normals [S1, unofficial].

**Data Structures:**
*   `Intersection`: `float3 position`, `float3 normal`, `uint materialIndex` [S1, unofficial].
*   `CellVertexInfo`: `uint index`. Initialized to `nullVertexIndex` (-1) [S1, unofficial].
*   `GPUVertex`: Contains material index information, retrieved via standard mesh data extraction routines [S1, unofficial].
*   `GPUVoxelVolumeCSGOperation`: Struct for CSG operations buffer, size defined by `GPUVoxelVolumeCSGOperation.SizeInBytes` [S1, unofficial].
*   `GPUGenerationGraphNode`: Struct for generation graph nodes buffer, size defined by `GPUGenerationGraphNode.SizeInBytes` [S1, unofficial].

**Parameters:**
*   `VoxelVolumeToWorldSpaceOffset`: `vector3` defining the world space offset of the voxel volume [S1, unofficial].
*   `maxNumberOfIntersections`: Maximum intersections stored per cell. Value: 6 [S1, unofficial].
*   `schmitzParticleIterations`: Number of smoothing iterations [S1, unofficial].
*   `schmitzParticleStepSize`: Step size for each Schmitz particle iteration [S1, unofficial].
*   `NumberOfVoxelVolumeCSGOperations`: Integer indicating the number of CSG operations in the buffer [S1, unofficial].

**Algorithm Steps:**

1.  **Generate Voxel Volume:** Set the `VoxelVolumeToWorldSpaceOffset` and voxel volume buffer on the compute shader. Dispatch the compute shader with the number of voxels as the thread group count [S1, unofficial].
2.  **Apply CSG Operations:** Iterate through the list of CSG operations in chunks of size 'stride' (limited by buffer capacity `m_voxelVolumeCSGOperationsBufferCapacity`). For each chunk, set the operations buffer and count, then dispatch the compute shader [S1, unofficial].
3.  **Request Mesh Generation:** Call `WorldManager.DualContouring.RequestMeshAsync` with the voxel volume buffer, current LOD, target LOD, vertex count, triangle count, world position, and a callback delegate [S1, unofficial].
4.  **Initialize Vertex:** For each cell, initialize the vertex with the center position (average of intersection positions) and average normal (normalized). Determine the `materialIndex` using `GetDominantMaterialIndex()` [S1, unofficial].
5.  **Calculate Corner Forces:** For each of the 8 cell corners, calculate the force vector:
    *   Calculate distance from corner to plane: $d = \text{dot}(\text{normal}, \text{corner} - \text{position})$ [S1, unofficial].
    *   Calculate voxel corner to plane vector: $\vec{v} = -d \times \text{normal}$ [S1, unofficial].
    *   Store these as `forces[cornerIndex]` [S1, unofficial].
6.  **Calculate Combined Force:** Interpolate forces between opposite corners of the cell using barycentric-like weights based on the vertex's center coordinates $(x, y, z)$, mapped to $(\alpha, \beta, \gamma)$ for interpolation order:
    *   Interpolate along X:
        *   $F_{03} = (1-\alpha)F_0 + \alpha F_3$ [S1, unofficial].
        *   $F_{47} = (1-\alpha)F_4 + \alpha F_7$ [S1, unofficial].
        *   $F_{12} = (1-\alpha)F_1 + \alpha F_2$ [S1, unofficial].
        *   $F_{56} = (1-\alpha)F_5 + \alpha F_6$ [S1, unofficial].
    *   Interpolate along Z:
        *   $F_{0347} = (1-\beta)F_{03} + \beta F_{47}$ [S1, unofficial].
        *   $F_{1256} = (1-\beta)F_{12} + \beta F_{56}$ [S1, unofficial].
    *   Interpolate along Y:
        *   $\vec{F}_{final} = (1-\gamma)F_{0347} + \gamma F_{1256}$ [S1, unofficial].
    *   Where $\alpha=x, \beta=z, \gamma=y$ [S1, unofficial].
7.  **Iterative Smoothing:** Iterate `schmitzParticleIterations` times:
    *   Update vertex position: $\text{vertex}.SetPosition(\text{vertex}.GetPosition() + \text{schmitzParticleStepSize} \times \vec{F}_{final})$ [S1, unofficial].
8.  **Transform Position:** Transform the final vertex position from local space to voxel volume space: $\text{vertex}.SetPosition(\text{VoxelToVoxelVolumeSpace}(\text{coordinate}, \text{vertex}.GetPosition()))$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Constants
NULL_VERTEX_INDEX = -1
MAX_INTERSECTIONS = 6

# Data Structures
class Intersection:
    def __init__(self, position: list[float], normal: list[float], materialIndex: int):
        self.position = position
        self.normal = normal
        self.materialIndex = materialIndex

class CellVertexInfo:
    def __init__(self):
        self.index = NULL_VERTEX_INDEX

class GPUVertex:
    def __init__(self, materialIndex: int):
        self.materialIndex = materialIndex

# Helper: Linear interpolation
def lerp(a: list[float], b: list[float], t: float) -> list[float]:
    return [a[i] + t * (b[i] - a[i]) for i in range(3)]

# Helper: Get Dominant Material Index
def GetDominantMaterialIndex(intersections: list[Intersection], num_intersections: int) -> int:
    # Count occurrences of each material index in the cell corners.
    # Store counts in uint4 arrays to save registers [S1, unofficial].
    counts = [0] * 256
    for i in range(num_intersections):
        mat_idx = intersections[i].materialIndex
        counts[mat_idx] += 1
    
    max_count = 0
    dominant_idx = 0
    for i in range(256):
        if counts[i] > max_count:
            max_count = counts[i]
            dominant_idx = i
    return dominant_idx

# Helper: Calculate Force for a single corner
def CalculateForce(corner_pos: list[float], intersection: Intersection) -> list[float]:
    # distance = dot(normal, corner - position)
    distance = sum(intersection.normal[i] * (corner_pos[i] - intersection.position[i]) for i in range(3))
    # voxelCornerToPlaneVector = -distance * normal
    return [-distance * intersection.normal[i] for i in range(3)]

# Helper: Transform local position to voxel volume space
def VoxelToVoxelVolumeSpace(cell_origin: list[float], local_pos: list[float]) -> list[float]:
    return [cell_origin[i] + local_pos[i] for i in range(3)]

# Helper: Calculate Combined Force via barycentric-like interpolation
def CalculateCombinedForce(forces: list[list[float]], alpha: float, beta: float, gamma: float) -> list[float]:
    # Interpolate along X (alpha)
    f03 = lerp(forces[0], forces[3], alpha)
    f47 = lerp(forces[4], forces[7], alpha)
    f12 = lerp(forces[1], forces[2], alpha)
    f56 = lerp(forces[5], forces[6], alpha)
    # Interpolate along Z (beta)
    f0347 = lerp(f03, f47, beta)
    f1256 = lerp(f12, f56, beta)
    # Interpolate along Y (gamma)
    return lerp(f0347, f1256, gamma)

# Main Vertex Generation Kernel
def GenerateCellVertex(cell_corners: list[list[float]], cell_intersections: list[Intersection], num_intersections: int, 
                       center_pos: list[float], center_normal: list[float], alpha: float, beta: float, gamma: float,
                       schmitzParticleIterations: int, schmitzParticleStepSize: float) -> GPUVertex:
    
    # Initialize vertex
    vertex_pos = center_pos
    vertex_normal = [n / sum(n**2 for n in center_normal)**0.5 for n in center_normal]
    vertex_mat_idx = GetDominantMaterialIndex(cell_intersections, num_intersections)
    
    # Calculate forces for each cell corner
    forces = [CalculateForce(cell_corners[i], cell_intersections[i]) for i in range(8)]
    
    # Iterative Schmitz Particle Smoothing
    for _ in range(schmitzParticleIterations):
        # Calculate Combined Force using barycentric-like weights
        combined_force = CalculateCombinedForce(forces, alpha, beta, gamma)
        
        # Update position
        vertex_pos = [vertex_pos[i] + schmitzParticleStepSize * combined_force[i] for i in range(3)]
        
    # Transform to voxel volume space
    vertex_pos = VoxelToVoxelVolumeSpace(cell_corners[0], vertex_pos)
    
    return GPUVertex(materialIndex=vertex_mat_idx)

# CSG Operation Chunking
def ApplyCSGOperations(csg_ops: list[dict], buffer_capacity: int):
    stride = buffer_capacity
    num_ops = len(csg_ops)
    for i in range(0, num_ops, stride):
        chunk = csg_ops[i : i + stride]
        # Set operations buffer and count, then dispatch compute shader [S1, unofficial]
        pass
```

**Edge Cases and Pitfalls:**
*   **CSG Operation Buffer Capacity:** The number of CSG operations processed per dispatch is limited by the buffer capacity. Operations must be processed in chunks to handle larger lists [S1, unofficial].
*   **Register Usage:** Static arrays (intersections, forces, etc.) should be declared globally/statically rather than passed as function parameters to avoid excessive temporary register usage by the compiler [S1, unofficial].
*   **Material Index Handling:** If neighboring vertices have different material indices, duplicate the neighboring vertices, assign the same material index to the duplicates, and form the triangle using the current cell's vertex and the neighboring duplicates [S1, unofficial].

## Subtopics

### [Dual Contouring with Distance and Hermite Energy Optimization](23404-dual-contouring-with-distance-and-hermite-energy-optimizatio.md)
*   **What it is:** A method that reconstructs a quad mesh from Signed Distance Function (SDF) data on a regular grid by locally updating vertex positions within each cell to minimize a combined energy of distance to SDF samples and Hermite consistency.
*   **Difference:** Unlike the parent method, which uses a Schmitz particle approach for initial vertex placement, this method iteratively corrects Hermite data to recover sharp features without requiring exact Hermite data or access to the SDF function derivatives.
*   **When to choose:** When preserving sharp features is critical and exact Hermite data or SDF derivatives are unavailable.
*   **Link:** [Dual Contouring with Distance and Hermite Energy Optimization](23404-dual-contouring-with-distance-and-hermite-energy-optimizatio.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Performance is heavily dependent on GPU compute shader efficiency and register usage [S1, unofficial]. Processing CSG operations in chunks is necessary to avoid buffer overflow [S1, unofficial].
*   **Scaling:** Scales well with GPU parallelism, but readback to CPU can be a bottleneck [S1, unofficial].
*   **Strengths:** Suitable for GPU implementation, handles material indices and smooth texture transitions via geometry shaders [S1, unofficial].
*   **Limitations:** Requires careful management of buffer capacities and register usage. Readback to CPU may be suboptimal [S1, unofficial].
*   **When to use:** Voxel terrain generation with multiple materials and smooth texture blending [S1, unofficial].
*   **When not to use:** When strict QEF-based accuracy is required or when CPU-side processing is preferred [G].

## Background
The Schmitz Particle Method is an implementation detail from a GPU-based voxel terrain generation project, specifically designed to handle multiple materials and smooth texture transitions in Unity [S1, unofficial]. It was developed as part of a broader effort to implement various voxel terrain algorithms, including Marching Cubes and Cubical Marching Squares, with a focus on performance and feature completeness like Level of Detail (LOD) [S1, unofficial]. The method was published as an open-source project on GitHub, though the author noted that the implementation might be suboptimal due to the need for CPU readback and lack of complete feature set [S1, unofficial].

## Sources
[S1] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)

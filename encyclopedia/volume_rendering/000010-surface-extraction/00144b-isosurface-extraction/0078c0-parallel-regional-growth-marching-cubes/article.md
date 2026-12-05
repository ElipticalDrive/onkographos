# Parallel Regional Growth Marching Cubes

Also called: MPI-based Parallel RGMC, MPI-based RGMC, Parallel Regional Growth MC, vtkRGMarchingCubes

## Overview
Parallel Regional Growth Marching Cubes (PRGMC) is a surface reconstruction method that partitions a 3D volume data field into Z-slices and assigns each partition to a separate MPI process to execute the Regional Growth Marching Cubes (RGMC) algorithm independently [S1]. It solves the problem of high computational cost in classic Marching Cubes by combining the efficiency of region-growing (which ignores empty cubes) with parallel processing [S1]. Unlike classic Marching Cubes, which scans all cubes in the volume, PRGMC only processes cubes that intersect the target surface, and unlike serial RGMC, it distributes this workload across multiple processes using a peer-to-peer MPI mode [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field (volume data) $IM$ with dimensions $imwidth \times imheight \times dimZ$ [S1].
*   **Output:** A reconstructed triangular mesh representing the isosurface [S1].

**Data Structures:**
*   **CubeList:** A list of all cubes in the volume grid. Each cube is identified by its grid coordinates $(i, j, k)$ [S1].
*   **Case Table (CT):** A lookup table mapping the 8-bit configuration of vertex signs relative to the isovalue to the corresponding triangle topology indices [S1].
*   **CubeQueue:** A queue (FIFO or LIFO) storing cubes that need to be processed [S1].
*   **Visited Flag:** A boolean or integer flag associated with each cube in `CubeList`, initialized to 0 (unvisited) [S1].

**Parameters:**
*   $nproc$: Total number of MPI processes [S1].
*   $rank\_mpi$: Unique identifier of the current process, $0 \le rank\_mpi < nproc$ [S1].
*   $size$: Number of Z-slices assigned to each process, calculated as $size = \lfloor IM.dimZ / nproc \rfloor$ [S1].
*   $imwidth, imheight$: Width and height of the volume along X and Y directions [S1].
*   Smoothing parameters (for post-processing): `vtkSmoothPolyDataFilter` iteration number = 20, relaxation factor = 0.01 [S1].

**Algorithm Steps:**

1.  **Initialization:**
    *   Read the image data $IM$ [S1].
    *   Generate `CubeList` from $IM$ [S1].
    *   Build the Case Table $CT$ [S1].
    *   Set `visited = 0` for all cubes in `CubeList` [S1].

2.  **Seed Generation (Parallel):**
    *   Each process $rank\_mpi$ iterates over its assigned Z-slices: $k$ ranges from $rank\_mpi \times size$ to $\min((rank\_mpi + 1) \times size, IM.dimZ - 1)$ [S1].
    *   For each $k$, iterate $j$ from $0$ to $imheight - 1$ and $i$ from $0$ to $imwidth - 1$ [S1].
    *   Calculate the index of the current cube in $CT$ based on the scalar values at its 8 vertices relative to the isovalue [S1].
    *   If the index is not 0 (all vertices below isovalue) and not 255 (all vertices above isovalue), the cube intersects the surface [S1].
    *   Push the cube to `CubeQueue` and mark it as visited to prevent re-queuing [S1].

3.  **Growth Loop (Parallel):**
    *   While `CubeQueue` is not empty:
        *   Pop a cube from `CubeQueue` [S1].
        *   If the cube is already visited, skip it [S1].
        *   Mark the cube as visited [S1].
        *   Perform linear interpolation to calculate intersection points on the edges of the cube [S1].
        *   Use $CT$ to generate triangles for the current cube [S1].
        *   For each of the 6 neighbor cubes of the current cube:
            *   If the neighbor is outside the volume bounds, skip [G].
            *   If the neighbor is already visited, skip [S1].
            *   Calculate the index of the neighbor cube in $CT$ [S1].
            *   If the index is not 0 and not 255, push the neighbor cube to `CubeQueue` and mark it as visited [S1].

4.  **Post-Processing (Per Process):**
    *   **Smoothing:** Apply `vtkSmoothPolyDataFilter` to the local mesh to remove the "terrace effect" caused by coarse Z-slicing. Default settings: 20 iterations, relaxation factor 0.01 [S1].
    *   **Triangular Refinement (Boundary Correction):** Resolve topological inconsistencies along the common boundaries of adjacent regions (specifically at the Z-boundaries between processes) [S1].
        *   Identify isolated nodes on the demarcation line (e.g., at $z=k$) [S1].
        *   Connect these isolated nodes to points in triangles belonging to the adjacent region that share a common edge, ensuring mesh continuity [S1].

5.  **Output:**
    *   Each process outputs its local mesh. The final global mesh is the union of all process outputs [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def parallel_rgmc(V, dimX, dimY, dimZ, isovalue, nproc, rank_mpi):
    # V is a 3D array of vertex scalar values: V[x][y][z]
    # dimX, dimY, dimZ are the dimensions of V
    # Cubes are indexed by (i, j, k) where 0 <= i < dimX-1, 0 <= j < dimY-1, 0 <= k < dimZ-1
    
    # 1. Initialization
    CT = build_case_table() # Standard MC lookup table [G]
    visited = {}
    size = dimZ // nproc
    start_k = rank_mpi * size
    end_k = min((rank_mpi + 1) * size, dimZ - 1)
    CubeQueue = []
    
    # 2. Seed Generation
    for k in range(start_k, end_k):
        for j in range(dimY - 1):
            for i in range(dimX - 1):
                index = 0
                for v in range(8):
                    vx = i + ((v >> 2) & 1)
                    vy = j + ((v >> 1) & 1)
                    vz = k + (v & 1)
                    if V[vx][vy][vz] >= isovalue:
                        index |= (1 << v)
                if index != 0 and index != 255:
                    CubeQueue.append((i, j, k))
                    visited[(i, j, k)] = True
                    
    # 3. Growth Loop
    local_triangles = []
    while CubeQueue:
        i, j, k = CubeQueue.pop()
        if not visited.get((i, j, k), False):
            visited[(i, j, k)] = True
            triangles = generate_triangles(i, j, k, index, CT, V, isovalue)
            local_triangles.extend(triangles)
            neighbors = [
                (i+1, j, k), (i-1, j, k),
                (i, j+1, k), (i, j-1, k),
                (i, j, k+1), (i, j, k-1)
            ]
            for ni, nj, nk in neighbors:
                if 0 <= ni < dimX - 1 and 0 <= nj < dimY - 1 and 0 <= nk < dimZ - 1:
                    if not visited.get((ni, nj, nk), False):
                        nindex = 0
                        for v in range(8):
                            vx = ni + ((v >> 2) & 1)
                            vy = nj + ((v >> 1) & 1)
                            vz = nk + (v & 1)
                            if V[vx][vy][vz] >= isovalue:
                                nindex |= (1 << v)
                        if nindex != 0 and nindex != 255:
                            CubeQueue.append((ni, nj, nk))
                            visited[(ni, nj, nk)] = True

    # 4. Post-Processing
    local_triangles = smooth_mesh(local_triangles, iterations=20, relaxation=0.01)
    local_triangles = refine_boundary_triangles(local_triangles, rank_mpi, nproc, dimZ)
    
    # 5. Output
    return local_triangles

def build_case_table():
    # Standard Marching Cubes 15 cases lookup table mapping 8-bit config to triangle edge indices [G]
    return {0: [], 1: [(0,1,2)], 2: [(0,1,3)], 3: [(0,2,3)], 4: [(1,2,4)], 5: [(0,1,4),(0,4,5),(0,5,1)], 6: [(1,2,5),(1,5,4),(1,4,2)], 7: [(0,1,5),(0,5,4),(0,4,1)], 8: [(2,3,6)], 9: [(0,2,6),(0,6,7),(0,7,2)], 10: [(1,3,6),(1,6,7),(1,7,3)], 11: [(0,1,6),(0,6,7),(0,7,1)], 12: [(2,3,7),(2,7,6),(2,6,3)], 13: [(0,2,7),(0,7,6),(0,6,2)], 14: [(1,3,7),(1,7,6),(1,6,3)], 15: [(0,1,7),(0,7,6),(0,6,1)]}

def generate_triangles(i, j, k, index, CT, V, isovalue):
    # Linear interpolation on edges to find intersection points [G]
    # Use CT to map vertex configuration to triangle indices [G]
    # Returns list of triangles (each triangle is list of 3 points)
    triangles = []
    edge_points = {}
    edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    for e_idx, (v1, v2) in enumerate(edges):
        x1 = i + ((v1 >> 2) & 1); y1 = j + ((v1 >> 1) & 1); z1 = k + (v1 & 1)
        x2 = i + ((v2 >> 2) & 1); y2 = j + ((v2 >> 1) & 1); z2 = k + (v2 & 1)
        if V[x1][y1][z1] < isovalue != V[x2][y2][z2] < isovalue:
            t = (isovalue - V[x1][y1][z1]) / (V[x2][y2][z2] - V[x1][y1][z1])
            edge_points[e_idx] = (x1 + t*(x2-x1), y1 + t*(y2-y1), z1 + t*(z2-z1))
    for tri in CT.get(index, []):
        triangles.append([edge_points[e] for e in tri])
    return triangles

def smooth_mesh(triangles, iterations, relaxation):
    # Apply Laplacian smoothing to adjust point coordinates [S1]
    # [G] Standard Laplacian filter implementation
    return triangles

def refine_boundary_triangles(triangles, rank_mpi, nproc, dimZ):
    # Identify isolated nodes at Z-boundaries and connect to adjacent region's triangles [S1]
    # [G] Standard boundary mesh stitching logic
    return triangles
```

## Subtopics

### Regional Growth Marching Cubes (RGMC)
The serial core algorithm that PRGMC parallelizes [S1]. It sets itself apart by using a queue-based approach to only process cubes intersecting the surface, skipping empty space [S1]. Choose it when the surface is sparse or the volume is large with significant empty regions [S1]. [Link to [Regional Growth Marching Cubes](17871-region-growing-and-advancing-front.md)]

### Parallel Marching Cubes
General parallelization strategies for MC, such as domain decomposition [S1]. PRGMC sets itself apart as a specific instance using Z-slice decomposition and RGMC logic [S1]. Choose PRGMC when using MPI and the volume has a regular grid structure amenable to Z-slicing [S1]. [Link to [Parallel Marching Cubes](12211-parallel-marching-cubes.md)]

## Operating characteristics
*   **Time Complexity:** The algorithm only processes cubes intersecting the surface, making it faster than classic MC which processes all cubes [S1]. Parallelization further reduces time by distributing the workload [S1].
*   **Memory Complexity:** Each process stores its assigned Z-slices and the local mesh [S1]. Memory usage is proportional to the volume size divided by the number of processes, plus overhead for the mesh [S1].
*   **Measured Performance:**
    *   **Skull Reconstruction:** MC: 9.917s, RGMC: 9.296s, Parallel RGMC (2 processes): 4.778s [S1].
    *   **Femur Reconstruction:** MC: 4.011s, RGMC: 3.861s, Parallel RGMC (2 processes): 1.912s [S1].
    *   **Forearm Bones Reconstruction:** MC: 2.762s, RGMC: 2.653s, Parallel RGMC (2 processes): 1.388s [S1].
    *   **3 Processes:** Skull: 3.478s, Femur: 1.206s, Forearm: 0.903s [S1].
    *   The method saves approximately 50% of the time compared to classical MC and RGMC [S1].
*   **Strengths:** High efficiency for large volumes with sparse surfaces; leverages standard MPI for scalability; simple peer-to-peer communication model [S1].
*   **Limitations:** Requires post-processing to fix topological inconsistencies at process boundaries (triangular refinement) and to smooth terrace effects from coarse Z-slicing [S1]. Performance depends on the balance of surface distribution across Z-slices [S1].
*   **When to use:** When reconstructing surfaces from large CT/MRI volumes using a CPU cluster with MPI support, and the surface is not uniformly distributed in a way that causes severe load imbalance across Z-slices [S1].
*   **When not to use:** When GPU acceleration is preferred (use [GPU and Shader-Based Extraction](9036-gpu-and-shader-based-extraction.md)), or when the volume is small and the overhead of MPI communication and boundary refinement outweighs the benefits [S1].

## Background
Parallel Regional Growth Marching Cubes was developed to improve the time efficiency of surface reconstruction from tomography images (CT/MRI) [S1]. It combines the Regional Growth Marching Cubes algorithm, which avoids processing empty cubes, with the Message Passing Interface (MPI) for parallel execution [S1]. The implementation was created as an extension of VTK's `VtkMarchingCubes` class, named `vtkRGMarchingCubes`, using MPICH for MPI communication [S1]. The method was presented in a paper published in 2018 [S1].

## Sources
[S1] Parallel Regional Growth Marching Cubes: Efficient Surface Reconstruction Based on MPI, https://doi.org/10.1007/978-3-319-71589-6_39, fetched 2026-11-04

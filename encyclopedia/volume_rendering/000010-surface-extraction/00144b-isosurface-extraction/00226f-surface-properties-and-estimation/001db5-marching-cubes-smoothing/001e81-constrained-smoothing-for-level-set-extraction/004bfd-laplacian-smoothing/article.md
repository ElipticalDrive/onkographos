# Laplacian Smoothing

Also called: Isotropic spatial filter, Laplacian Relaxation, Laplacian Smooth, Standard Laplacian smoothing, Surface Smoothing, Weighted Laplacian smoothing

## Overview
Laplacian smoothing is a post-processing technique applied to polygonal meshes (typically extracted from volume data) to reduce geometric noise, jaggedness, and the "blocky" appearance caused by underlying image geometry [S3][S5, unofficial][S8]. It operates by iteratively moving each vertex toward the average position of its immediate neighbors, effectively acting as an isotropic spatial filter that dampens high-frequency surface variations [S2][S5, unofficial][S6]. Unlike constrained variants that preserve volume or topology strictly, standard Laplacian smoothing prioritizes local smoothness, which can lead to mesh shrinkage and detail loss if over-applied [S6].

## How it works

### Inputs and Outputs
- **Input**: A polygonal mesh defined by a vertex array $V$ and a connectivity structure (e.g., triangle indices or an adjacency list). Optional: a scalar field $f$ and threshold $t$ for voxel-based variants.
- **Output**: A modified vertex array $V'$ where positions are smoothed. The mesh topology (connectivity) remains unchanged [S6].

### Data Structures
- **Vertices**: An array of 3D points $v_i \in \mathbb{R}^3$.
- **Adjacency List**: A list of lists `neighbors`, where `neighbors[i]` contains the indices of all vertices connected to vertex $i$ by an edge. Duplicates are removed to ensure each neighbor is counted once [S5, unofficial].

### Parameters
- **smoothingIterations** ($N$): The number of smoothing passes. Default is 2 [S3].
- **smoothingFactor** ($\alpha$): The fraction of the distance toward the neighbor average that a vertex moves per iteration. Range: $[0.0, 1.0]$. Default is 0.3 [S3].
- **alpha/beta**: In some implementations (e.g., `laplacian_smoothHC`), fixed parameters $\alpha=0.1$ and $\beta=0.5$ are used alongside iteration counts [S1, unofficial].
- **Weights**: For mixed meshes, weights $\omega$ may be assigned based on the types of faces sharing a node [S6].

### Algorithm Steps

1. **Build Adjacency List**:
   Iterate through all triangles in the mesh. For each triangle with vertices $a, b, c$, add bidirectional edges to the adjacency list: add $b$ to `neighbors[a]` and $a$ to `neighbors[b]`, and so on. Ensure no duplicate neighbors are added for any vertex [S5, unofficial].

2. **Iterative Smoothing**:
   For $k = 1$ to $N$ (smoothingIterations):
   a. **Store Old Positions**: Copy all current vertex positions into a temporary array `old_pos` to ensure updates in one iteration do not affect the calculation of neighbors in the same iteration [S5, unofficial].
   b. **Update Vertices**: For each vertex $i$:
      i. If `neighbors[i]` is empty, skip vertex $i$ (prevents division by zero) [S5, unofficial].
      ii. Calculate the average position of neighbors:
          $$ \text{avg}_i = \frac{1}{|\text{neighbors}[i]|} \sum_{j \in \text{neighbors}[i]} \text{old\_pos}_j $$
      iii. Update the vertex position using the smoothing factor $\alpha$:
          $$ v_i^{\text{new}} = (1 - \alpha) v_i^{\text{old}} + \alpha \cdot \text{avg}_i $$
          *Note: Some variants use a fixed blend, e.g., 60% original and 40% average [S5, unofficial].*

3. **Weighted Smoothing (Mixed Meshes)**:
   If the mesh contains mixed element types (triangles and quadrilaterals), standard averaging may deteriorate element quality by pulling nodes toward triangles [S6]. Use weighted Laplacian smoothing:
   a. For each node, count $q$ (number of quadrilaterals sharing the node) and $t$ (number of triangles sharing the node) [S6].
   b. Calculate the weight $\omega$:
      $$ \omega = 3 - \frac{3q + 2t}{12(q + t)} $$
   c. Apply weights during the neighbor averaging step to balance forces [S6].

4. **Voxel Mesh Smoothing via Scalar Field Interpolation** (Variant):
   For voxel meshes where vertices are shared between cubes touching at corners/edges, normal calculation is difficult [S9, unofficial].
   a. For each vertex, define two candidate positions:
      $$ P_0 = v + n, \quad P_1 = v - n $$
      where $n$ is the vertex normal (average of adjacent face normals or scalar field gradient) [S9, unofficial].
   b. Evaluate the scalar field $f$ at $P_0$ and $P_1$. Compute distances to the surface threshold $t$:
      $$ S_0 = |f(P_0) - t|, \quad S_1 = |f(P_1) - t| $$
   c. Interpolate the new position:
      $$ v_{\text{new}} = \frac{P_0 S_1 + P_1 S_0}{S_0 + S_1} $$
   d. Recalculate normals after smoothing [S9, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def laplacian_smooth(vertices, triangles, smoothing_iterations=2, smoothing_factor=0.3):
    """
    Standard Laplacian smoothing for a triangle mesh.
    
    Args:
        vertices: List of Vec3, vertex positions.
        triangles: List of tuples (i, j, k), triangle indices.
        smoothing_iterations: Number of passes.
        smoothing_factor: Alpha value for blending.
        
    Returns:
        List of Vec3, smoothed vertex positions.
    """
    n_vertices = len(vertices)
    
    # 1. Build Adjacency List
    neighbors = [[] for _ in range(n_vertices)]
    for (i, j, k) in triangles:
        # Add bidirectional edges, avoiding duplicates
        if j not in neighbors[i]: neighbors[i].append(j)
        if i not in neighbors[j]: neighbors[j].append(i)
        if k not in neighbors[j]: neighbors[j].append(k)
        if j not in neighbors[k]: neighbors[k].append(j)
        if i not in neighbors[k]: neighbors[k].append(i)
        if k not in neighbors[i]: neighbors[i].append(k)
        if i not in neighbors[i]: neighbors[i].append(i) # Self-loop check if needed, usually skipped

    # 2. Iterative Smoothing
    for iteration in range(smoothing_iterations):
        old_positions = [v.copy() for v in vertices]
        
        for i in range(n_vertices):
            if not neighbors[i]:
                continue # Skip isolated vertices
            
            # Calculate average of neighbors
            avg_pos = Vec3(0, 0, 0)
            for neighbor_idx in neighbors[i]:
                avg_pos += old_positions[neighbor_idx]
            avg_pos /= len(neighbors[i])
            
            # Update position: blend old position with neighbor average
            vertices[i] = old_positions[i] * (1.0 - smoothing_factor) + avg_pos * smoothing_factor
            
    return vertices
```

### Edge Cases and Pitfalls
- **Isolated Vertices**: Vertices with no neighbors cause division by zero. The algorithm must skip these or handle them separately [S5, unofficial].
- **Mesh Shrinkage**: Standard Laplacian smoothing moves the surface toward the centroid, reducing volume and high-frequency details. This "shrinkage" artifact is inherent to the method [S6].
- **Mixed Meshes**: On meshes with both triangles and quadrilaterals, standard smoothing pulls nodes toward triangles, deteriorating element quality. Weighted smoothing is required [S6].
- **Oversmoothing**: High values of `smoothingFactor` or excessive iterations can erase fine details and edges, converging slowly near sharp features [S2].

## Subtopics

### [Volume-Adaptive Active Interface Model](13766-volume-adaptive-active-interface-model.md)
The Volume-Adaptive Active Interface Model is a mesh smoothing technique that reconstructs piecewise linear material interfaces from volume fraction data by iteratively balancing internal Laplacian smoothing forces with external volume-adaptive forces. It solves the problem of accurately representing multi-material junctions and complex topologies in volume-of-fluid (VOF) or embedded boundary simulations, where traditional methods like Piecewise Linear Interface Calculation (PLIC) fail due to manifold binary segmentation constraints. Unlike standard Laplacian smoothing, which only reduces noise, this method adaptively pushes the interface to match known material volumes, preventing the shrinkage artifact inherent in pure Laplacian smoothing.

### [Constrained Laplacian Fairing](14502-constrained-laplacian-fairing.md)
Constrained Laplacian Fairing is a mesh smoothing technique for isosurfaces extracted from segmented volumes, specifically designed to reduce geometric noise while strictly bounding positional error relative to the source grid. It differs from standard Laplacian smoothing by constraining vertex movement to the dual-grid cell of origin, preventing the mesh from drifting arbitrarily far from the extracted topology. It serves as the primary smoothing step for the SurfaceNet extraction method, addressing the jaggedness inherent in non-manifold mesh extraction from multi-material volumes.

### [Revised Laplacian Smoothing](21503-revised-laplacian-smoothing.md)
Revised Laplacian Smoothing is a post-processing technique applied to polygonal meshes (typically generated by Marching Cubes) to mitigate volume shrinkage and detail loss inherent in standard Laplacian smoothing. While standard smoothing reduces high-frequency noise, it often causes the mesh to contract inward, distorting the original geometry. This method differs from its siblings by explicitly constructing a cost function based on the distance between the smoothed mesh and the original source data, minimizing this error to recover lost details while maintaining structural integrity.

### Conservative Mesh Smoothing
Conservative Mesh Smoothing is a variant that uses a fixed weighted blend to preserve the original geometry more strictly. It builds an adjacency list and, for each vertex, computes the average position of neighbors. Instead of a configurable factor, it updates the vertex position using a fixed 60% weight for the original position and 40% for the averaged neighbor position [S5, unofficial]. This reduces the aggressiveness of the smoothing, limiting shrinkage [S5, unofficial].

### Voxel Mesh Smoothing via Scalar Field Interpolation
Voxel Mesh Smoothing via Scalar Field Interpolation addresses the issue of shared vertices in voxel meshes (where cubes touch at corners/edges) by projecting vertices onto a scalar field isosurface [S9, unofficial]. It calculates candidate positions along the vertex normal, evaluates the scalar field at these points, and interpolates the new position based on the inverse distance to the surface threshold [S9, unofficial]. This method avoids normal calculation errors and ensures the smoothed mesh remains consistent with the underlying scalar field [S9, unofficial].

## Operating characteristics

- **Time Complexity**: $O(N \cdot I \cdot D)$, where $N$ is the number of vertices, $I$ is the number of iterations, and $D$ is the average degree (number of neighbors) of the mesh. Building the adjacency list takes $O(E)$, where $E$ is the number of edges [S5, unofficial].
- **Memory Complexity**: $O(N + E)$ to store vertices and the adjacency list [S5, unofficial].
- **Performance**: The method is computationally inexpensive and fast to implement. It converges rapidly for smooth targets but slowly near edges if used as a gradient preconditioner [S2].
- **Strengths**: Simple to implement; effective at removing high-frequency noise and jaggedness from voxel-based meshes; isotropic smoothing preserves local shape reasonably well for small factors [S3][S5, unofficial].
- **Limitations**: Causes mesh shrinkage and loss of fine details; does not preserve volume or topology; struggles with mixed-element meshes without weighting; can oversmooth sharp features [S2, S6].
- **When to Use**: Post-processing for visualization to reduce "blockiness" in isosurfaces; initial smoothing before more complex constrained methods; when computational cost is low priority and visual smoothness is high priority [S3, S8].
- **When Not to Use**: When volume preservation is critical; when sharp features must be retained; when working with mixed-element meshes without weighted variants; when precise geometric fidelity to the source data is required [S6].

## Background

Laplacian smoothing originated as a standard technique in mesh processing and computer graphics for improving mesh quality and visual appearance. It is widely used in volume rendering pipelines to smooth isosurfaces extracted via algorithms like Marching Cubes, which often produce jagged, voxel-aligned surfaces [S6, S8]. The method is implemented in various visualization tools, such as UCSF ChimeraX (via `surfaceSmoothing` options) and DREAM.3D (via SurfaceMeshing filters) [S3, S8]. In inverse rendering, it has been adapted as a gradient preconditioner to smooth sparse gradients, though it is noted to oversmooth edges compared to edge-aware filters [S2]. The "Revised Laplacian Smoothing" variant was specifically developed for 3D liver reconstruction to address volume shrinkage issues [S6].

## Sources

[S1] neurolabusc/nii2mesh, https://github.com/neurolabusc/nii2mesh, fetched 2026-10-26 (unofficial)
[S2] Spatiotemporal Bilateral Gradient Filtering for Inverse Rendering, https://doi.org/10.1145/3680528.3687606, fetched 2026-10-29
[S3] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27
[S4] TRTUZ8/TRTUZ8.github.io, https://github.com/TRTUZ8/TRTUZ8.github.io, fetched 2026-10-28 (unofficial)
[S5] elyssov/prometheus-engine, https://github.com/elyssov/prometheus-engine, fetched 2026-10-28 (unofficial)
[S6] Three-Dimensional Liver Reconstruction Based on Marching Cube and Revised Laplacian Smoothing, https://www.atlantis-press.com/proceedings/icca-16/25847717, fetched 2026-10-28
[S7] VolumeModel | LightningChart .NET Docs, https://lightningchart.com/net-charts/docs/inDetail/volumetric-rendering/, fetched 2026-10-29
[S8] SurfaceMeshing - DREAM.3D, https://dream3d.bluequartz.net/Help/2_Tutorials/SurfaceMeshing/, fetched 2026-10-30
[S9] How to smooth a voxel mesh?, https://gamedev.stackexchange.com/questions/185219/how-to-smooth-a-voxel-mesh, fetched 2026-10-28 (unofficial)

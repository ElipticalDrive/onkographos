# Marching Cubes Vertex List Generation

Also called: Edge Vertex Calculation, GenerateInnerCellVertices, GenerateOuterCellVertices, Marching Cubes Vertex Interpolation, Vertex Interpolation for Marching Cubes, Voxel Marching Cubes Vertex Generation

## Overview
This method computes the 3D positions of vertices on an isosurface within a voxel grid by identifying grid edges that cross the isosurface and calculating their intersection points via linear interpolation [S1, unofficial]. It serves as the geometric refinement step in the Marching Cubes pipeline, transforming the topological connectivity defined by the parent's lookup tables into precise geometric coordinates [S1, unofficial]. Unlike sibling methods that optimize vertex positions using quadratic error functions or Laplacian smoothing [3831-marching-cubes-with-qef-vertex-optimization.md], this method relies strictly on linear interpolation between cell corner values, prioritizing computational efficiency and simplicity over geometric accuracy [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid of scalar values (e.g., density, material index), a specified isolevel threshold, and lookup tables defining cube corner positions and edge connectivity [S1, unofficial].
*   **Output:** A list of 3D vertex positions corresponding to the intersections of the isosurface with the voxel edges [S1, unofficial].

**Data Structures:**
*   `EdgeIndexTable`: An array of integers where entries at indices $2i$ and $2i+1$ give the indices of the two corners forming edge $i$ (for $i=0..11$) [S1, unofficial].
*   `CubeCorners`: An array of 8 `int3` vectors representing the local coordinates of the 8 corners of a unit cube, indexed 0 to 7 [S1, unofficial].
*   `CellVertexInfo`: A struct containing a `uint index`, stored in a lookup table indexed by cell ID [S2, unofficial].

**Numbered Steps:**
1.  Initialize an empty `VertexList` [S1, unofficial].
2.  Iterate $i$ from 0 to 11 (representing the 12 edges of a cube) [S1, unofficial].
3.  Check if the $i$-th bit of the `edgeIndex` (derived from the cube configuration) is set [S1, unofficial].
4.  Retrieve the start and end corner indices from `EdgeIndexTable` at positions $2i$ and $2i+1$ [S1, unofficial].
5.  Calculate the world positions of these corners by adding the voxel's local position to `LookupTables.CubeCorners[startIndex]` and `LookupTables.CubeCorners[endTime]` [S1, unofficial].
6.  Retrieve the densities for the two corners of the edge from the voxel data and normalize them to $[0, 1]$ (e.g., dividing by 255 for byte data) [S1, unofficial].
7.  Calculate the intersection vertex position using linear interpolation between the two corners based on the normalized isolevel [S1, unofficial].
8.  Store the result in `vertexList[i]` [S1, unofficial].

**Formulas:**
The vertex position $p$ on an edge is calculated using linear interpolation:
$$ p = p_1 + \frac{(isolevel - v_1)}{(v_2 - v_1)} (p_2 - p_1) $$
where:
*   $p_1, p_2$ are the 3D positions of the two corners of the edge [S1, unofficial].
*   $v_1, v_2$ are the normalized scalar values (densities) at the two corners, scaled to $[0, 1]$ [S1, unofficial].
*   $isolevel$ is the raw threshold density (e.g., 0–255), not normalized [S1, unofficial]. The normalized threshold passed to the interpolant is $isolevel / 255.0$.

In GPU implementations using compute shaders, the interpolant may be calculated as:
$$ \text{interpolant} = \frac{-\text{sampleA}.\text{GetValue}()}{\text{sampleB}.\text{GetValue}() - \text{sampleA}.\text{GetValue}()} $$
$$ \text{Position} = \text{lerp}(cellCornerA, cellCornerB, \text{interpolant}) $$
$$ \text{Normal} = \text{normalize}(\text{lerp}(\text{sampleA}.\text{GetGradient}(), \text{sampleB}.\text{GetGradient}(), \text{interpolant})) $$
$$ \text{Material Index} = \text{sampleA}.\text{materialIndex} \text{ if } \neg\text{sampleA}.\text{IsSolid}(), \text{ else } \text{sampleB}.\text{materialIndex} $$ [S2, unofficial].
This compute shader variant assumes an isolevel of 0 [S2, unofficial].

**Parameters:**
*   `isolevel`: The density level where a surface is created. Densities below this are inside (solid), above are outside (air) [S1, unofficial]. Typical values depend on the data range (e.g., 128 for 8-bit unsigned integer data) [G].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $v_1 = v_2$, the denominator in the interpolation formula becomes zero. The source code does not explicitly handle this, implying inputs are assumed distinct or the case is degenerate/unhandled [S1, unofficial]. Implementers should add a guard for this condition [G].
*   **Boundary Checks:** When processing inner and outer cells in a voxel grid, boundary checks are required to prevent out-of-bounds access [S2, unofficial]. For inner cells, return if `cellID > numberOfVoxels - 3` [S2, unofficial]. For outer cells, return if `cellID > numberOfVoxels - 2` or if the cell is not an outer voxel [S2, unofficial].
*   **Non-Unit Cell Size:** The `CubeCorners` table assumes a unit cube. If the voxel grid uses a non-unit cell size, `cube_corners` must be scaled by the voxel dimensions before addition to `voxel_local_position` [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_vertex_list(voxel_densities, isolevel, edge_index_table, cube_corners, voxel_local_position, edge_index):
    """
    Generates vertex positions for a single voxel cell based on Marching Cubes logic.
    
    Args:
        voxel_densities: Array of 8 scalar values for the cell corners.
        isolevel: The raw threshold density for surface extraction (e.g., 0-255).
        edge_index_table: Array mapping edge index to corner indices.
        cube_corners: Array of 8 corner positions relative to voxel origin.
        voxel_local_position: 3D position of the voxel origin in world space.
        edge_index: 12-bit integer where the i-th bit indicates if edge i is intersected.
        
    Returns:
        List of 3D vertex positions for intersected edges.
    """
    vertex_list = []
    
    # Iterate through all 12 edges of the cube
    for i in range(12):
        # Check if the i-th bit of edge_index is set
        if (edge_index >> i) & 1:
            # Get corner indices for this edge
            start_idx = edge_index_table[2 * i]
            end_idx = edge_index_table[2 * i + 1]
            
            # Get corner positions in world space
            p1 = voxel_local_position + cube_corners[start_idx]
            p2 = voxel_local_position + cube_corners[end_idx]
            
            # Get corner densities and normalize to [0, 1]
            v1 = voxel_densities[start_idx] / 255.0
            v2 = voxel_densities[end_idx] / 255.0
            iso = isolevel / 255.0
            
            # Handle degenerate case where v1 == v2 to avoid division by zero
            if v1 == v2:
                # [G] Using midpoint as a safe fallback for degenerate edges.
                vertex = (p1 + p2) / 2.0
            else:
                # Linear interpolation formula
                t = (iso - v1) / (v2 - v1)
                vertex = p1 + t * (p2 - p1)
                    
            vertex_list.append(vertex)
                
    return vertex_list
```

## Subtopics

### [Marching Cubes Surface Point Extraction](6417-marching-cubes-surface-point-extraction.md)
This method computes the 3D position of points on an isosurface (value 0) within a voxel grid by identifying grid edges that cross the isosurface and calculating their intersection points. It operates as a compute shader kernel that extracts surface points for a voxel grid by determining which edges of a cube are intersected and calculating the intersection point using one of three strategies: Quadratic Error Function (QEF), Centroid, or Blocky (cube center). It aggregates intersections into a single point per voxel, prioritizing computational efficiency on the GPU over topological correctness.

### Vertex-centered Data Interpolation
A technique to transition from cell-centered to vertex-centered data by 'diffusing' data values from cells to vertices using interpolation, preparing data for Marching Cubes [S3]. A vertex's value is derived from its adjacent cells using bi-linear or tri-linear interpolation, contingent on the data's dimensionality [S3]. For example, a vertex with value 6 is calculated using neighbors 8, 6, 6, and 4 [S3]. After interpolation, the size of each dimension of the vertex data increases by one relative to the original cell-centered data [S3]. A pitfall is that re-sampled vertex-centered data leads to conflicts between AMR levels, specifically dangling nodes, resulting in discontinuities or cracks in the iso-surfaces [S3].

### Iso-application vertex placement
Unlike standard Marching Cubes which places vertices at fixed interpolation points on edges, this method allows vertices to be placed anywhere on their segment based on gray levels, resulting in smoother surfaces essential for visualization [S4, unofficial]. The mapping function is linear with respect to the gray levels of the bounding voxels [S4, unofficial]. Visual improvement is shown in Figure 3.16 comparing midpoint placement vs free position interpolation on a 15^3 image sphere [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Highly efficient on GPU due to the parallelizable nature of voxel processing. The compute shader dispatch (e.g., `[numthreads(4, 4, 4)]`) allows for high throughput [S2, unofficial].
*   **Strengths:** Simple to implement, computationally inexpensive, and produces manifold meshes if the parent's lookup tables are correct [G].
*   **Limitations:** Linear interpolation can result in geometric inaccuracies, especially for high-curvature surfaces. It does not account for the global shape of the isosurface within the cell [G].
*   **When to use:** When computational speed is critical and the scalar field is relatively smooth or low-resolution [G].
*   **When not to use:** When high geometric fidelity is required, or when the scalar field has significant variations within a single voxel [G]. In such cases, consider sibling methods like [Marching Cubes with QEF Vertex Optimization](3831-marching-cubes-with-qef-vertex-optimization.md) or [Position Error Minimized Marching Cubes](7435-position-error-minimized-marching-cubes.md) [G].

## Background
The Marching Cubes algorithm was introduced by William E. Lorensen and Harvey E. Cline in 1987 [G]. It is a foundational method for extracting iso-surfaces from 3D scalar data [S3]. The vertex generation step relies on linear interpolation between cell corner values, a standard phase in Marching Cubes implementations [S1, unofficial]. While re-sampling techniques exist to transition from cell-centered to vertex-centered data [S3], they are not part of this method and can introduce artifacts like dangling nodes [S3]. It has been widely adopted in scientific visualization and medical imaging [S3]. Modern implementations often adapt this method for GPU compute shaders to handle large voxel datasets efficiently [S2, unofficial].

## Sources
[S1] Eldemarkki/Marching-Cubes-Terrain, https://github.com/Eldemarkki/Marching-Cubes-Terrain, fetched 2026-10-26 (unofficial)
[S2] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
[S3] Analyzing Impact of Data Reduction Techniques on Visualization for AMR Applications Using AMReX Framework, https://doi.org/10.1145/3624062.3625123, fetched 2026-10-27
[S4] Extraction de surfaces à partir d'images tridimensionnelles : approche discrète et approche par modèle déformable, https://theses.hal.science/tel-00004892v1, fetched 2026-10-26 (unofficial)

# Transvoxel (Transition Cell)

Also called: Transition Cell

## Overview
Transvoxel is a surface extraction method designed to fill geometric holes at Level of Detail (LOD) boundaries in sparse hierarchical grids [S1, unofficial]. It replaces voxels along a lower-resolution LOD boundary with a hybrid cell that bridges the gap between the coarse and fine grids [S1, unofficial]. Unlike standard Marching Cubes, which assumes a uniform grid, Transvoxel adapts the topology to handle the discontinuity in sampling density, ensuring a watertight mesh without manual hole-filling [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A hierarchical grid structure with multiple LOD levels [G]. A voxel $V$ located on the boundary between a lower-resolution LOD (coarse) and a higher-resolution LOD (fine) [S1, unofficial].
*   **Output:** A set of triangle vertices and indices that form a continuous surface across the LOD boundary [G].

**Data Structures:**
A standard voxel has 8 corner samples [G]. A Transvoxel (Transition Cell) has 13 sample points [S1, unofficial].
*   **High-Resolution Face:** 9 points arranged in a $3 \times 3$ grid [S1, unofficial].
*   These correspond to the samples from the higher-resolution LOD [S1, unofficial].
*   **Low-Resolution Face:** 4 points [S1, unofficial].
*   These correspond to the samples from the lower-resolution LOD [S1, unofficial].
*   **Constraint:** The 4 points on the low-resolution face share the exact same isovalues as the 4 corners of the high-resolution face [S1, unofficial].
*   This constraint reduces the number of possible inside/outside configurations from $2^{13}$ to $2^9 = 512$ [S1, unofficial].

**Steps:**
1.  **Identify Boundary Voxels:** Detect voxels in the lower-resolution LOD that are adjacent to the higher-resolution LOD region [S1, unofficial].
2.  **Split the Voxel:** Replace any voxel along a lower resolution LOD boundary with $1 + \text{\#sides}$ voxels depending on how many sides were surrounded by higher resolution LOD [S1, unofficial].
    *   The **Original Voxel** occupies half the space in the dimension of the LOD boundary (typically the deeper half) [S1, unofficial].
    *   It generates vertices using standard Modified Marching Cubes logic on its 8 corners [S1, unofficial].
    *   The **Transvoxel** occupies the other half of the space (the half closer to the higher-resolution LOD) [S1, unofficial].
3.  **Configure Transvoxel Geometry:**
    *   Map the 9 high-resolution samples to the top face of the transvoxel [S1, unofficial].
    *   Map the 4 low-resolution samples to the bottom face of the transvoxel [S1, unofficial].
    *   Ensure the 4 bottom corners match the isovalues of the 4 top corners to maintain continuity [S1, unofficial].
4.  **Lookup Triangulation:**
    *   Determine the inside/outside state of the 9 high-resolution samples [S1, unofficial].
    *   Use a precomputed lookup table (analogous to Marching Cubes) to determine the triangle connectivity for the 13-point cell [S1, unofficial].
    *   The table accounts for the 512 possible configurations [S1, unofficial].
5.  **Generate Vertices:**
    *   Interpolate vertex positions on the edges of the transvoxel based on the isovalue threshold [G].
    *   The recommended spatial split is 0.5 (half the volume) to ensure normal shading and avoid harsh elevation changes [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_transvoxel(voxel_center, lod_boundary_normal, high_res_samples, low_res_samples, iso_value, voxel_size):
    """
    Extracts triangles for a transition cell at an LOD boundary.
    
    Args:
        voxel_center: Center of the original coarse voxel (x, y, z).
        lod_boundary_normal: Normal vector indicating the direction of the LOD transition.
        high_res_samples: 3x3x3 array of scalar values from the higher LOD.
        low_res_samples: 2x2x2 array of scalar values from the lower LOD.
        iso_value: The threshold for surface extraction.
        voxel_size: Physical size of a single coarse voxel.
        
    Returns:
        List of triangles (each triangle is a list of 3 vertices).
    """
    # transvoxel_lookup_table is a precomputed array mapping config index (0-511) to triangle indices [S1, unofficial]
    transvoxel_lookup_table = {} # Precomputed table provided by source
    
    # 1. Define the 13 points of the transvoxel
    # The transvoxel occupies the half of the voxel closer to the high-res LOD.
    # High-res face is at Z = 0.5 * voxel_size relative to voxel center.
    # Low-res face is at Z = -0.5 * voxel_size relative to voxel center.
    
    high_res_points = []
    for i in range(3):
        for j in range(3):
            val = high_res_samples[i][j][0]
            x = voxel_center.x + (i - 1) * (voxel_size / 2.0)
            y = voxel_center.y + (j - 1) * (voxel_size / 2.0)
            z = voxel_center.z + 0.5 * voxel_size
            high_res_points.append((x, y, z, val))

    low_res_points = []
    corner_indices = [(0,0), (0,2), (2,0), (2,2)]
    for idx in corner_indices:
        val = high_res_samples[idx[0]][idx[1]][0]
        x = voxel_center.x + (idx[0] - 1) * voxel_size
        y = voxel_center.y + (idx[1] - 1) * voxel_size
        z = voxel_center.z - 0.5 * voxel_size
        low_res_points.append((x, y, z, val))

    # 2. Determine the configuration index
    config_index = 0
    for i, p in enumerate(high_res_points):
        if p[3] > iso_value:
            config_index |= (1 << i)
            
    # 3. Lookup triangles from the Transvoxel Table
    triangles = transvoxel_lookup_table.get(config_index, [])
    
    # 4. Generate vertex positions for the triangles
    result_triangles = []
    for tri in triangles:
        vertices = []
        for point_idx in tri:
            if point_idx < 9:
                point = high_res_points[point_idx]
            else:
                point = low_res_points[point_idx - 9]
            vertices.append(point)
        result_triangles.append(vertices)
        
    return result_triangles
```

**Parameters:**
*   **Split Ratio:** The fraction of the voxel volume occupied by the transvoxel [G].
*   Eric Lengyel recommends 0.5 [S1, unofficial].

**Edge Cases:**
*   **Concavities:** Even with transvoxels correctly filling the holes, artifacts such as concavities may appear [S1, unofficial].
*   Additional concavity fixing steps may be required [S1, unofficial].
*   **Degenerate Cases:** If the isovalue exactly matches a sample value, the topology may become degenerate [G].
*   Standard Marching Cubes tie-breaking rules apply [G].

## Subtopics

### [Transition Cell Equivalence Class Enumeration](23887-transition-cell-equivalence-class-enumeration.md)
A method to classify the 512 possible inside/outside states of a transition cell's sample values into 73 distinct equivalence classes using group theory to reduce triangulation cases. It reduces the number of distinct triangulation configurations required for transition cells by grouping symmetric and inverted states together.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per boundary voxel, as it uses a lookup table [G].
*   **Memory Complexity:** Requires storage for the transvoxel lookup table [G].
*   The table size is smaller than a full $2^{13}$ table due to the 512 configuration constraint [S1, unofficial].
*   **Strengths:** Seamlessly fills holes at LOD boundaries without manual intervention [S1, unofficial].
*   Maintains watertightness [G].
*   **Limitations:** Requires a hierarchical grid structure [G].
*   May introduce artifacts if the split ratio is not chosen carefully or if concavities are not handled [S1, unofficial].
*   **When to use:** When rendering large datasets with multiple LOD levels and needing a continuous surface [G].
*   **When not to use:** When using a uniform grid or when LOD transitions are not present [G].

## Background
Transvoxels were introduced by Eric Lengyel to address the problem of holes in isosurfaces generated by multi-resolution volume rendering [S1, unofficial]. The method leverages the symmetry and constraints of the transition cell to reduce the complexity of the triangulation lookup table [S1, unofficial].

## Sources
[S1] Transvoxel, http://users.csc.calpoly.edu/~zwood/teaching/csc572/final17/tcdahl/index.html, fetched 2026-10-28 (unofficial)

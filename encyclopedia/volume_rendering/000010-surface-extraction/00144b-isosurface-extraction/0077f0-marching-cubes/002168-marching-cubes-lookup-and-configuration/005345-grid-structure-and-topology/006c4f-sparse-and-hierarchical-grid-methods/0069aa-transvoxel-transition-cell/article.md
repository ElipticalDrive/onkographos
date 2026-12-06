# Transvoxel (Transition Cell)

Also called: Transition Cell

## Overview
Transvoxel is a surface extraction method designed to fill topological holes created by Level of Detail (LOD) transitions in hierarchical grid structures [S1, unofficial]. It replaces voxels located along a lower-resolution LOD boundary with a specialized transition cell that bridges the gap between coarse and fine resolutions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A hierarchical scalar field with multiple LOD levels; a scalar threshold for isosurface extraction. [G]
*   **Output:** A manifold triangle mesh representing the isosurface, including transition triangles at LOD boundaries. [G]

**Data Structures:**
The core data structure is the **Transvoxel**, a specialized cell containing 13 vertices [S1, unofficial].
*   **Geometry:** The transvoxel consists of 13 unique vertices: 9 lie on the face adjacent to the higher-resolution LOD, and 4 lie on the face adjacent to the lower-resolution LOD [S1, unofficial].
*   **Topology Constraint:** The 4 vertices on the lower-resolution face share identical isovalues with the 4 corners of the higher-resolution face [S1, unofficial]. This constraint reduces the number of possible inside/outside configurations to 512, allowing for a precomputed lookup table identical in structure to Modified Marching Cubes [S1, unofficial].

**Algorithm Steps:**
1.  **Identify Boundary Voxels:** Traverse the hierarchical grid to identify voxels that lie on the boundary between a lower-resolution LOD and a higher-resolution LOD [G].
2.  **Replace with Transvoxels:** For each boundary voxel, replace it with $1 + N$ voxels, where $N$ is the number of sides surrounded by higher-resolution LOD [S1, unofficial]. The original voxel generates triangle vertices like normal but occupies half the space in the dimension of the LOD boundary [S1, unofficial]. The remaining half (closer to the higher resolution) is filled by the transvoxel [S1, unofficial]. Eric Lengyel recommends the transvoxel occupy exactly 0.5 of the original voxel's space in that dimension to ensure normal shading and prevent harsh elevation changes [S1, unofficial].
3.  **Sample Values:** Assign scalar values to the 13 vertices of the transvoxel [S1, unofficial]. The 4 lower-resolution face vertices inherit values from the coarse grid corners [S1, unofficial]. The 9 higher-resolution face vertices are sampled from the fine grid [S1, unofficial].
4.  **Lookup and Triangulate:** Calculate the case index based on the inside/outside status of the 13 vertices relative to the threshold [S1, unofficial]. Use the precomputed Transvoxel Lookup Table to determine the triangle connectivity [S1, unofficial]. Interpolate vertex positions along the edges of the transvoxel based on the scalar values, identical to the Modified Marching Cubes process [S1, unofficial].
5.  **Handle Concavities:** Post-process or adjust vertex placement if concavity artifacts appear at the transition, as standard linear interpolation may not perfectly capture surface curvature across the resolution jump [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_transvoxel_mesh(grid, threshold):
    triangles = []
    for voxel in grid.active_voxels:
        if voxel.is_on_lod_boundary():
            # Transvoxel has 13 vertices: 4 low-res face, 9 high-res face
            values = [0.0] * 13
            # 4 low-res face vertices share isovalues with coarse corners
            for i in range(4):
                values[i] = voxel.coarse_corner_values[i]
            # 9 high-res face vertices sampled from fine grid
            for i in range(4, 13):
                values[i] = voxel.fine_grid_samples[i - 4]
            
            # Compute case index: bitmask of inside/outside status
            case_index = 0
            for i, v in enumerate(values):
                if v < threshold:
                    case_index |= (1 << i)
            
            # Lookup precomputed transvoxel table (512 entries)
            # Table maps case_index to list of triangle edge indices
            tri_indices = transvoxel_table[case_index]
            
            # Interpolate vertices and add triangles
            for tri in tri_indices:
                v1 = interpolate_vertex(values, tri.v1, threshold)
                v2 = interpolate_vertex(values, tri.v2, threshold)
                v3 = interpolate_vertex(values, tri.v3, threshold)
                triangles.append([v1, v2, v3])
        else:
            # Standard Marching Cubes for non-boundary voxels
            # Implementation details delegated to parent article
            pass
    return triangles

def interpolate_vertex(values, edge_index, threshold):
    # Standard linear interpolation along a transvoxel edge
    # edge_index maps to two vertex indices in the 13-vertex layout
    v_a, v_b = transvoxel_edge_map[edge_index]
    val_a, val_b = values[v_a], values[v_b]
    t = (threshold - val_a) / (val_b - val_a) if val_b != val_a else 0.5
    return values[v_a] + t * (values[v_b] - values[v_a])
```

**Edge Cases and Pitfalls:**
*   **Concavity Artifacts:** Even with correct topology, linear interpolation across the transvoxel may produce visual artifacts if the surface is highly concave near the LOD boundary [S1, unofficial].
*   **Precision:** The constraint that low-res face vertices share values with high-res corners must be strictly maintained to ensure the lookup table remains valid. [G]

## Subtopics

### [Transition Cell Equivalence Class Enumeration](23887-transition-cell-equivalence-class-enumeration.md)
A method to classify the 512 possible inside/outside states of a transition cell's sample values into 73 distinct equivalence classes using group theory to reduce triangulation cases. It sets itself apart from standard Marching Cubes by handling the specific topology of the 3x3x3 transition cell grid, where ambiguous faces and quadrants require a more complex symmetry group than the cube's $D_4$ symmetry. [G]

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of active voxels, but with a higher constant factor due to the larger 13-vertex sampling and lookup table traversal. [G]
*   **Memory Complexity:** Requires storage for the Transvoxel lookup table. The table size is smaller than a full 3x3x3 MC table due to the 512-case constraint. [S1, unofficial]
*   **Strengths:** Guarantees manifold topology across LOD boundaries; simple to implement if lookup tables are available. [G]
*   **Limitations:** Limited to hierarchical grids with uniform refinement ratios; may require post-processing for concavity artifacts. [S1, unofficial]
*   **When to use:** When rendering hierarchical voxel data (e.g., terrain, medical imaging) with LOD transitions. [G]
*   **When not to use:** For uniform grids or non-hierarchical sparse grids where standard Marching Cubes suffices. [G]

## Background
Transvoxels were introduced by Eric Lengyel to address the topological holes generated by Level of Detail transitions in voxel-based rendering [S1, unofficial]. The method leverages the symmetry and constraints of the transition cell to reuse the efficient lookup table approach of Modified Marching Cubes [S1, unofficial].

## Sources
[S1] Transvoxel, http://users.csc.calpoly.edu/~zwood/teaching/csc572/final17/tcdahl/index.html, fetched 2026-10-28 (unofficial)

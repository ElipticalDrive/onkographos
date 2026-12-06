# Transition Cell Stitching

Also called: Stitching technique for multiresolution voxel terrain, Transition Cell Stitching for Multiresolution Voxel Terrain

## Overview
Transition Cell Stitching eliminates cracks between adjacent voxel terrain blocks of differing resolutions during isosurface extraction [S1, unofficial]. It solves the problem where standard Marching Cubes produces visible gaps along block boundaries because the coarse mesh fails to capture topological features present in the fine mesh [S1, unofficial]. Unlike height-based terrain stitching, which is robust, voxel-based stitching must handle arbitrary volumetric topographies [S1, unofficial]. The method sets itself apart by reducing the complexity of handling the interface from ~1.2 million cases to 512 cases per transition cell, avoiding the need for massive lookup tables [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A structured 3D voxel grid containing data at multiple resolutions, specifically a boundary between a full-resolution block and a half-resolution block [S1, unofficial].
*   **Output:** A watertight triangle mesh connecting the two blocks without cracks [S1, unofficial].

**Data Structures:**
The method operates on a specific cell type called a **transition cell** [S1, unofficial].
*   **Regular Cell:** Influenced by 8 corner voxels and triangulated using the modified Marching Cubes algorithm [S1, unofficial].
*   **Transition Cell:** A cell within the half-resolution block located along the border with the full-resolution block [S1, unofficial].
    *   **Geometry:** Topologically equivalent to a cube [S1, unofficial].
    *   **Full-Resolution Face:** One face of the cube is divided into four quadrants, corresponding to four full-resolution regular cells [S1, unofficial]. This face contains 9 sample values (the 4 corners plus the center of each quadrant, or effectively the grid points of the finer resolution projected onto this face) [S1, unofficial].
    *   **Half-Resolution Face:** The face opposite the full-resolution face [S1, unofficial]. Its 4 corner sample values are identical to the 4 corner sample values of the full-resolution face [S1, unofficial].
    *   **Lateral Faces:** The remaining 4 faces connect the full-resolution face to the half-resolution face [S1, unofficial].
    *   **Total Samples:** 9 distinct sample values influence the transition cell [S1, unofficial].

**Parameters:**
*   **Transition Cell Width:** The distance between the full-resolution face and the half-resolution face [S1, unofficial]. This is a global parameter, normally chosen as a large fraction of a full-resolution cell size [S1, unofficial]. A width of zero causes severe shading problems [S1, unofficial].

**Algorithm Steps:**
1.  **Identify Transition Cells:** Locate cells in the half-resolution block that lie along the border with the full-resolution block [S1, unofficial].
2.  **Divide Transition Cell:** Split the transition cell into two smaller cells along a plane parallel to the boundary face between the full-resolution and half-resolution blocks [S1, unofficial].
    *   **Left Cell:** The cell adjacent to the full-resolution block [S1, unofficial].
    *   **Right Cell:** The cell adjacent to the interior of the half-resolution block [S1, unofficial].
3.  **Triangulate Left Cell:**
    *   Use sample values only from the face bordering the full-resolution block [S1, unofficial].
    *   Duplicate the four corner values (A, B, C, D) from this full-resolution face onto the opposite face of the left cell [S1, unofficial].
    *   This results in a cell with 9 sample values (the 9 from the full-resolution face, with corners duplicated to form the opposite face) [S1, unofficial].
    *   Triangulate this 9-sample cell [S1, unofficial].
4.  **Triangulate Right Cell:**
    *   Use the conventional modified Marching Cubes algorithm [S1, unofficial].
    *   Use only the 8 sample values from the half-resolution data [S1, unofficial].
5.  **Handle Equivalence Classes for 9-Sample Cell:**
    *   The 9 sample values lie in a square region (the full-resolution face) [S1, unofficial].
    *   Determine equivalence classes using the dihedral group $D_8$ (rotations and reflections of a square) acting on the sample locations [S1, unofficial].
    *   Cases related by $D_8$ are equivalent [S1, unofficial]. The size of an equivalence class is the index of the stabilizer subgroup of the case in $D_8$ [S1, unofficial].
    *   If a case does not have an ambiguous half-resolution face and no ambiguous quadrants on the full-resolution face, add an inversion operation (reversing the inside/outside state of all 9 samples) [S1, unofficial]. The group becomes isomorphic to $D_8 \times \mathbb{Z}_2$, doubling the size of equivalence classes [S1, unofficial].
    *   This reduces the 512 possible cases ($2^9$) to 73 distinct equivalence classes [S1, unofficial].
6.  **Generate Triangles:** For each transition cell, generate triangles for the left cell (using the 9-sample lookup/table logic) and the right cell (using standard 8-sample Marching Cubes) [S1, unofficial]. The triangles from the left cell seamlessly connect to the triangles from the full-resolution block and the right cell [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_transition_cell(full_res_face_samples, half_res_samples, isovalue):
    """
    Processes a transition cell between full and half resolution blocks.
    
    Args:
        full_res_face_samples: List of 9 sample values from the full-resolution face (3x3 grid).
        half_res_samples: List of 8 sample values from the half-resolution block interior.
        isovalue: Scalar threshold for inside/outside classification [G].
        
    Returns:
        List of triangles for the left and right sub-cells.
    """
    # Step 1 & 2: Divide transition cell into left and right sub-cells
    # Left cell uses the 9 samples from the full-resolution face.
    # The 4 corner values are duplicated to the opposite face of the left cell.
    # Right cell uses the 8 half-resolution samples.
    
    # Step 3: Triangulate Left Cell (9 samples)
    left_triangles = triangulate_9_sample_cell(full_res_face_samples, isovalue)
    
    # Step 4: Triangulate Right Cell (8 samples)
    right_triangles = triangulate_8_sample_cell(half_res_samples, isovalue)
    
    # Step 6: Combine
    return left_triangles + right_triangles

def triangulate_9_sample_cell(samples, isovalue):
    """
    Triangulates a cell with 9 samples using D8 equivalence classes.
    """
    # Compute binary case index from 9 samples
    case_index = 0
    for i, s in enumerate(samples):
        if s > isovalue:
            case_index |= (1 << i)
            
    # Find canonical representative under D8 symmetry [G]
    canonical_index = find_canonical_9_sample_case(case_index)
    
    # Retrieve triangulation from the precomputed table of 73 equivalence classes.
    # The sources do not provide the exact triangulation data for all 73 classes.
    triangles = get_9_sample_triangles(canonical_index)
    return triangles

def find_canonical_9_sample_case(case_index):
    """
    Applies D8 symmetries to a 3x3 grid case index and returns the minimum.
    """
    grid = [(case_index >> i) & 1 for i in range(9)]
    # D8 permutations for 3x3 grid indices [0..8] [G]
    symmetries = [
        [0,1,2,3,4,5,6,7,8], # identity
        [2,1,0,5,4,3,8,7,6], # reflect x
        [6,7,8,3,4,5,0,1,2], # reflect y
        [8,7,6,5,4,3,2,1,0], # reflect xy
        [2,5,8,1,4,7,0,3,6], # rotate 90
        [6,3,0,7,4,1,8,5,2], # rotate 180
        [8,5,2,7,4,1,6,3,0], # rotate 270
        [0,3,6,1,4,7,2,5,8]  # reflect main diag
    ]
    min_index = case_index
    for perm in symmetries:
        new_index = 0
        for i, p in enumerate(perm):
            if grid[p]:
                new_index |= (1 << i)
        if new_index < min_index:
            min_index = new_index
    return min_index

def get_9_sample_triangles(canonical_index):
    """
    Returns triangles for the 73 equivalence classes.
    Sources do not provide the exact lookup table data.
    """
    # Implementation detail: a lookup table mapping canonical indices (0..72) to triangle lists.
    # The sources do not provide the exact triangulation data for all 73 classes.
    return []

def triangulate_8_sample_cell(samples, isovalue):
    """
    Standard modified Marching Cubes for 8 samples.
    """
    case_index = 0
    for i, s in enumerate(samples):
        if s > isovalue:
            case_index |= (1 << i)
    # Standard MC lookup would go here. Sources do not provide the exact table.
    return []
```

**Edge Cases and Pitfalls:**
*   **Cracks:** Rendering blocks of differing resolutions produces cracks along mesh boundaries even if boundary vertices coincide [S1, unofficial].
*   **Topological Freedom:** Voxel data allows topographies (e.g., holes where surface is tangent to block boundary) that cannot exist in height-based terrain, making stitching significantly more complex [S1, unofficial].
*   **Lookup Table Size:** A direct 13-bit/17-bit/20-bit lookup table for transition cells would require dozens of megabytes of storage and cause high data cache misses [S1, unofficial].
*   **Shading:** A transition cell width of zero causes severe shading problems [S1, unofficial].

## Operating characteristics
*   **Complexity:** The method reduces the problem from ~1.2 million cases ($2^{13} + 2^{17} + 2^{20}$) to 512 cases ($2^9$) per transition cell [S1, unofficial].
*   **Memory:** By reducing the case space to 512 (and further to 73 equivalence classes), the method avoids the need for large lookup tables, reducing memory footprint and cache misses [S1, unofficial].
*   **Performance:** The reduction in case complexity and lookup table size improves performance on platforms with limited memory or cache [S1, unofficial].
*   **Strengths:** Handles arbitrary voxel topologies, including holes and tangent surfaces, which simpler stitching methods fail to address [S1, unofficial].
*   **Limitations:** Requires specific handling of transition cells at block boundaries. The method is designed for multiresolution voxel terrain with a specific hierarchy (e.g., half-resolution vs. full-resolution) [S1, unofficial].

## Background
*   **Origin:** The method was introduced in the paper "Voxel-Based Terrain for Real-Time Virtual Simulations" by Eric Lengyel [S1, unofficial].
*   **History:** It was developed to solve the crack-filling problem for multiresolution voxel-based surface meshes, which was previously limited to height-based terrain or restricted voxel conditions [S1, unofficial].
*   **Usage:** Used in voxel-based terrain rendering for real-time virtual simulations, particularly where multiresolution LOD (Level of Detail) is employed [S1, unofficial].

## Sources
[S1] Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)

# Transition Mesh Generation

Also called: 2D Marching Cubes for transition cells, Face mesh generation

## Overview
Transition Mesh Generation constructs a triangle mesh for the layer of transition cells situated on each of the six block faces for blocks with voxel sampling resolution less than the highest level of detail (LOD) [S1, unofficial]. It solves the problem of geometric continuity between adjacent blocks of different resolutions in an octree-based terrain system by stitching the boundary of a lower-resolution block to the interior of a higher-resolution neighbor [S1, unofficial]. Unlike the three-dimensional modified Marching Cubes used for regular interior cells, this method is strictly two-dimensional because the transition layer is one cell thick [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Voxel scalar values for a block face of size $16 \times 16$ cells, including both full-resolution and half-resolution sample locations [S1, unofficial].
*   **Output:** A set of triangles forming the transition mesh for that face [S1, unofficial].

**Data Structures:**
*   **History Buffer:** A memory buffer storing reusable vertex positions for two rows: the current row and the preceding row [S1, unofficial].
*   **Lookup Table:** A 512-entry table mapping 9-bit case indices to equivalence class indices [S1, unofficial]. The high bit of the entry indicates if the case is inverted relative to the representative case [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Generate the transition mesh for a block either in parallel with the interior mesh or immediately after, ensuring voxel data is in memory [S1, unofficial].
2.  **Traversal:** On a single block face (e.g., positive z face, parallel to the x-y plane), visit each of the 256 transition cells in order of increasing local x coordinate, followed by increasing y coordinate [S1, unofficial].
3.  **Voxel Numbering:** Within a transition cell, number voxel sample locations separately for the full-resolution face and the half-resolution face [S1, unofficial]. Corresponding voxel values are equal at specific pairs: locations 0 and 9, 2 and A, 6 and B, and 8 and C [S1, unofficial].
4.  **Case Index Assembly:** Assemble a 9-bit case index from the sign bits of the voxel values at the nine locations on the full-resolution face [S1, unofficial]. Sum the hexadecimal quantities from Figure 4.17 for locations where voxel values are negative [S1, unofficial].
5.  **Empty Check:** If the case index is 0 or 511, the transition cell contains no triangles [S1, unofficial].
6.  **Lookup:** Otherwise, use the case index to fetch the equivalence class index from the 512-entry lookup table [S1, unofficial].
7.  **Winding Check:** Check if the case is inverted relative to the representative case for its class [S1, unofficial]. If so, wind the triangles in the reverse direction [S1, unofficial]. This property is indicated by setting the high bit of the equivalence class index in the lookup table [S1, unofficial].
8.  **Vertex Management:** Limit new vertex creation to reuse vertices from preceding cells [S1, unofficial]. Vertex creation is permitted everywhere except along the minimal edges of the full-resolution and half-resolution faces with respect to the local coordinate system [S1, unofficial].
9.  **Vertex Reuse:** Vertices at ten specific locations (shown in Figures 4.18a and 4.18b) can be reused by adjacent cells in the same row or the succeeding row [S1, unofficial]. Vertices on the four interior edges or at the center location are never reused [S1, unofficial].
10. **Edge Matching:** Ensure edges on regular cells adjacent to a transition cell match on both full-resolution and half-resolution faces to maintain a continuous mesh [S1, unofficial]. For lateral faces, any open edge must be matched by an edge with the same endpoints on the coincident lateral face of an adjacent transition cell, with the opposite winding direction [S1, unofficial].

**Formulas:**
The case index $C$ is calculated as:
$$ C = \sum_{i \in \text{Negative}} H_i $$
where $H_i$ is the hexadecimal quantity associated with location $i$ on the full-resolution face (from Figure 4.17 in [S1, unofficial]), and the sum is taken over all locations $i$ where the voxel value is negative.

**Parameters:**
*   Block face size: $16 \times 16$ cells [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Saddle Surfaces:** Four specific classes (Table 4.7 in [S1, unofficial]) are exceptions to the standard pattern [S1, unofficial]. They contain internal edges connecting triangles in the full-resolution face with triangles spanning the width of the transition cell, forming a saddle-like surface [S1, unofficial].
*   **Lateral Face Alternation:** In lateral face configurations where sample states alternate (inside-outside-inside or outside-inside-outside), a mesh edge is placed on the boundary edge between the lateral face and the full-resolution face [S1, unofficial]. This edge is not connected to the half-resolution face [S1, unofficial].
*   **Precision:** The method relies on exact sign bits of voxel values [G]. Degenerate cases where values are exactly zero must be handled consistently with the sign-bit convention used in the parent [Isosurface extraction](30-isosurface-extraction.md) method [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_transition_mesh(voxel_grid, face_size=16):
    """
    Generates a transition mesh for a 16x16 block face.
    voxel_grid: 2D array of voxel values for the face.
    face_size: dimensions of the block face.
    Returns: List of triangles, each a tuple of three vertex coordinates.
    """
    triangles = []
    # Hexadecimal weights for the 9 locations on the full-resolution face (from Figure 4.17 in [S1, unofficial])
    # Not given in the sources.
    hex_weights = [0x1, 0x2, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0x100]
    
    # 512-entry lookup table mapping case index to (equivalence_class, is_inverted)
    # The high bit of the entry indicates inversion.
    # Not given in the sources.
    lookup_table = [(0, False)] * 512  
    
    # History buffer for vertex reuse: stores vertices for the current and preceding rows
    history_buffer = [[None] * face_size for _ in range(2)]
    
    for y in range(face_size):
        for x in range(face_size):
            # Sample 9 voxel values from the full-resolution face of the transition cell
            voxel_values = []
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    gx, gy = x + dx, y + dy
                    if 0 <= gx < face_size and 0 <= gy < face_size:
                        voxel_values.append(voxel_grid[gy][gx])
                    else:
                        voxel_values.append(0.0)
            
            # Calculate case index by summing weights for negative voxel values
            case_index = 0
            for i in range(9):
                if voxel_values[i] < 0:
                    case_index += hex_weights[i]
            
            # Check for empty cell
            if case_index == 0 or case_index == 511:
                continue
            
            # Fetch equivalence class and inversion flag
            eq_class, is_inverted = lookup_table[case_index]
            
            # Generate triangles based on equivalence class
            # The exact triangulation rules depend on quadrant and lateral face configurations [S1, unofficial]
            # Not given in the sources.
            cell_triangles = [(0, 1, 2)]
            
            for tri in cell_triangles:
                processed_verts = []
                for vert_loc in tri:
                    # Determine if vertex can be reused from history buffer
                    # Reuse allowed for 10 specific locations per row, not for interior/center/minimal edges [S1, unofficial]
                    # Not given in the sources.
                    can_reuse = False
                    if can_reuse:
                        vert = history_buffer[0][vert_loc]
                    else:
                        # Create new vertex position based on voxel values and location
                        # Not given in the sources.
                        vert = (0.0, 0.0, 0.0)
                        history_buffer[0][vert_loc] = vert
                    processed_verts.append(vert)
                
                # Reverse winding if inverted
                if is_inverted:
                    processed_verts.reverse()
                
                triangles.append(tuple(processed_verts))
        
        # Shift history buffer for next row
        history_buffer[0] = history_buffer[1]
        history_buffer[1] = [None] * face_size
        
    return triangles
```

## Subtopics

### Transition Cell Triangulation Rules
This variant defines the specific edge placement logic for lateral faces of transition cells [S1, unofficial]. There are four possible nontrivial configurations based on the inside/outside state of the three voxel sample values affecting the lateral face [S1, unofficial]. For any nontrivial quadrant of the full-resolution face, open edges are placed within the quadrant at locations specified by Figure 3.5 [S1, unofficial]. The same applies to the half-resolution face if nontrivial [S1, unofficial]. In lateral face configurations where sample states alternate (inside-outside-inside or outside-inside-outside), a mesh edge is placed on the boundary edge between the lateral face and the full-resolution face, and it is not connected to the half-resolution face [S1, unofficial]. Any open edge on a lateral face must be matched by an edge with the same endpoints on the coincident lateral face of an adjacent transition cell, with the opposite winding direction [S1, unofficial]. The four classes in Table 4.7 are exceptions, containing internal edges that connect triangles in the full-resolution face with triangles spanning the width of the transition cell, forming a saddle-like surface [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of transition cells on the block face ($O(N)$ where $N$ is the number of cells, typically $16 \times 16 = 256$) [S1, unofficial].
*   **Memory Complexity:** Constant per block face, dominated by the history buffer storing vertex positions for two rows and the 512-entry lookup table [S1, unofficial].
*   **Performance:** Efficient for real-time terrain rendering as it is a 2D process, significantly simpler than the 3D modified Marching Cubes for interior cells [S1, unofficial].
*   **Strengths:** Ensures geometric continuity between LOD levels; avoids artifacts like gaps or overlaps in shadow casting [S1, unofficial].
*   **Limitations:** Only applicable to block-based hierarchical structures (octrees); requires careful handling of lateral face edge matching to maintain manifold topology [S1, unofficial].
*   **When to use:** When rendering voxel-based terrain with multiple levels of detail where adjacent blocks have different resolutions [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Transition Mesh Generation is part of the Transvoxel algorithm family, designed to address the discontinuities that arise when rendering adjacent blocks of different resolutions in an octree structure [S1, unofficial]. The method adapts the topological rules of Marching Cubes to the specific constraints of block boundaries, ensuring a watertight mesh across LOD transitions [S1, unofficial].

## Sources
[S1] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)

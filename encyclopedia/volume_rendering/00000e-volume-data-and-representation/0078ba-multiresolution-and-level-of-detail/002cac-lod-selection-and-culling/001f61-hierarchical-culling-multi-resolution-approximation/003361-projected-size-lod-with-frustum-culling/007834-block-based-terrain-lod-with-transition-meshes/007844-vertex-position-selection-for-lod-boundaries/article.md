# Vertex Position Selection for LOD Boundaries

Also called: Primary/Secondary Vertex Position Selection, Transition cell vertex selection, Vertex position selection

## Overview
A procedure to select between primary and secondary vertex positions based on the rendering status of adjacent blocks to ensure smooth surface stitching at Level of Detail (LOD) boundaries [S1, unofficial]. It resolves geometric discontinuities at transition regions by determining the correct vertex position based on neighbor rendering status [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Per-vertex face proximity data and six boolean flags indicating whether adjacent blocks at the same LOD are being rendered [S1, unofficial].
*   **Output:** A selection of either the primary or secondary vertex position [S1, unofficial].

**Data Structures:**
1.  **Neighbor Status Flags:** Six boolean values calculated when a block is selected for rendering, indicating whether each adjacent block at the same LOD is also being rendered [S1, unofficial].
2.  **Vertex Face Proximity:** Each vertex stores a three-component value indicating which faces of the block the vertex is near [S1, unofficial]. Each component corresponds to one of three states for the coordinate of the primary vertex position: near the positive face, near the negative face, or near neither of those faces [S1, unofficial].

**Algorithm:**
1.  Calculate six boolean values indicating whether the adjacent block at the same LOD is also being rendered, and make these values available to the vertex program [S1, unofficial].
2.  For each vertex, determine which faces of the block it is near using the stored three-component value [S1, unofficial].
3.  Check if any of the adjacent blocks adjacent to the faces for which the vertex is near are being rendered at the same LOD as the block owning the vertex [S1, unofficial].
4.  If none of the adjacent blocks adjacent to the faces for which the vertex is near are being rendered at the same LOD, select the secondary vertex position because all transition cells affecting the vertex are being rendered [S1, unofficial].
5.  If any of the adjacent blocks adjacent to the faces for which the vertex is near are being rendered at the same LOD as the block owning the vertex, select the primary position [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def select_vertex_position(face_proximity, neighbor_rendered_flags):
    """
    face_proximity: tuple of 3 components, each in {'positive', 'negative', 'neither'}
    neighbor_rendered_flags: list of 6 booleans, ordered as [+x, -x, +y, -y, +z, -z]
    Returns: 'primary' or 'secondary'
    """
    # Map proximity states to neighbor flag indices based on standard axis ordering [G]
    # The exact ordering of the 6 flags is not specified in the sources [S1, unofficial]
    proximity_to_flag_index = {
        'positive': [0, 2, 4],
        'negative': [1, 3, 5],
        'neither': []
    }
    
    adjacent_rendered = False
    for axis_idx, state in enumerate(face_proximity):
        if state in proximity_to_flag_index:
            flag_idx = proximity_to_flag_index[state][axis_idx]
            if neighbor_rendered_flags[flag_idx]:
                adjacent_rendered = True
                break
                
    return 'secondary' if not adjacent_rendered else 'primary'
```

**Edge Cases and Pitfalls:**
*   **Corner Cases:** At corners where four blocks meet, if not all adjacent blocks are rendered at the higher resolution, the primary vertex position is always selected [S1, unofficial]. If all three adjacent blocks (in a 3-block meeting scenario) are rendered at the higher resolution, the secondary position is selected [S1, unofficial].
*   **Precision:** The method relies on accurate determination of which faces a vertex is near to correctly map to neighbor flags [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The technique addresses the issues of flattened regions and concavities that can arise from simple linear transformations applied to vertices in low-resolution cells to make space for transition cells [S1, unofficial]. By projecting the difference in vertex positions onto the tangent plane with respect to the vertex normal, the method eliminates these problems [S1, unofficial].

## Sources
[S1] Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)

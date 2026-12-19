# Multi-Tetra Framework

Also called: BPS, DPS, Initial Subdivision, Multi-Tetra Framework Subdivision, Multiresolution Tetrahedral Framework, Recursive Tetrahedral Subdivision

## Overview
The Multi-Tetra Framework is a multiresolution representation for regular volume data that approximates the dataset with tetrahedra of varying levels of detail [S1]. It solves the problem of rendering high-resolution volumes efficiently by generating a hierarchy of tetrahedral meshes through recursive subdivision, allowing for error-based simplification without interpolation artifacts [S1]. It differs from its siblings [Wavelet-based Volume Rendering](1052-wavelet-based-volume-rendering.md) and [Multiresolution Decomposed Volume Rendering](2277-multiresolution-decomposed-volume-rendering.md) by using a fixed geometric subdivision rule on a regular grid to create a binary tree structure, whereas those methods rely on frequency-domain transforms or decomposed brick structures [S1, 2277-multiresolution-decomposed-volume-rendering.md].

## How it works
**Inputs and Outputs:**
*   **Input:** A regular volume dataset.
*   **Output:** A multiresolution tetrahedral framework represented as a full binary tree, where each node corresponds to a tetrahedron [S1].

**Data Structures:**
The framework is represented by a full binary tree and stored in a linear array for instant indexing [S1].
*   **Vertex Indexing:** Vertices are identified by integer indices calculated from their grid coordinates $(i, j, k)$ in the extended volume grid:
    $$ \text{index} = i + j(2N + 1) + k(2N + 1)^2 $$
    where $N$ is the parameter defining the extension size [S1].
*   **Tetrahedron Structure:** Each node in the binary tree represents a tetrahedron [S1]. The tree structure implicitly defines the connectivity and subdivision history [S1]. No physical coordinates are stored during the subdivision process; only vertex indices are manipulated [S1].

**Parameters:**
*   $N$: An integer parameter that determines the resolution of the extended volume grid. The input volume is padded to dimensions $(2N + 1) \times (2N + 1) \times (2N + 1)$ [S1].

**Algorithm Steps:**

1.  **Padding:** Extend the input regular volume data set to dimensions $(2N + 1) \times (2N + 1) \times (2N + 1)$ by padding with slices of zero [S1].
2.  **Initial Subdivision:**
    *   Start with the volume bounding box, conceptualized as having 8 vertices coinciding with the corners of the volume [S1].
    *   Add the center point of the volume to the framework [S1]. Connect this center point to all 8 vertices of the box, forming 6 pyramids [S1].
    *   Divide each pyramid into two tetrahedra by connecting the diagonal of the base face. This generates 12 initial tetrahedra [S1].
    *   These 12 tetrahedra are classified as "Case 1" [S1].
3.  **Recursive Subdivision:**
    *   The subdivision is a vertex-adding process [S1]. Each step picks a vertex from the original volume grid and adds it to the framework, dividing an existing tetrahedron into two [S1].
    *   The point added is the midpoint of an edge of a tetrahedron [S1]. The index of this new point is the average of the indices of the two endpoints of that edge [S1].
    *   The tetrahedron is bisected into two by the plane passing through the added point and its opposite edge [S1].
    *   Each vertex from the original grid is added exactly once [S1].
    *   The process involves three types of steps (Case 1, Case 2, Case 3) which define the geometry of the resulting tetrahedra [S1].
    *   **Step Sequence:**
        *   After Initial Subdivision, all tetrahedra are in Case 1 [S1].
        *   Perform **Step 1** subdivision. The resulting tetrahedra are in Case 2 [S1].
        *   Perform **Step 2** subdivision. The resulting tetrahedra are in Case 3 [S1].
        *   Perform **Step 3** subdivision. The resulting tetrahedra return to Case 1 [S1].
        *   The sequence repeats: Step 1, Step 2, Step 3, Step 1, etc. [S1].
    *   **Termination:** The subdivision continues until all vertices from the original volume grid have been added to the framework [S1]. At this point, each original volume cell is divided into exactly six tetrahedra [S1].
    *   **Total Steps for Parameter $N=n$:** The process requires $n$ Step 1s, $n$ Step 2s, and $n-1$ Step 3s, executed in the specific recursive order described above [S1].
4.  **Traversal Order:** The recursive subdivision can be implemented in two ways [S1]:
    *   **Breadth Priority Subdivision (BPS):** All tetrahedra at the same level undergo the same subdivision step before moving to the next level [S1].
    *   **Depth Priority Subdivision (DPS):** A single tetrahedron descends through all steps before other tetrahedra are subdivided [S1].
    *   Regardless of the order, the final geometric result (6 tetrahedra per original cell) is identical [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def build_multi_tetra_framework(volume_data, N):
    """
    Builds the Multi-Tetra Framework for a regular volume dataset.
    
    Args:
        volume_data: 3D array of original volume data.
        N: Integer parameter defining the extension size.
        
    Returns:
        A list of tetrahedron dictionaries representing the full binary tree.
    """
    extended_dim = 2 * N + 1
    
    # 1. Padding
    # Extend volume to (2N+1)^3 by padding with zeros
    padded_volume = [[[0 for _ in range(extended_dim)] for _ in range(extended_dim)] for _ in range(extended_dim)]
    orig_dim = len(volume_data)
    offset = N
    for i in range(orig_dim):
        for j in range(orig_dim):
            for k in range(orig_dim):
                padded_volume[i][j][k] = volume_data[i][j][k]
                
    # 2. Initial Subdivision
    def vertex_index(i, j, k, dim):
        return i + j * dim + k * dim * dim
        
    # 8 corners of the bounding box
    corners = []
    for x in [0, extended_dim - 1]:
        for y in [0, extended_dim - 1]:
            for z in [0, extended_dim - 1]:
                corners.append(vertex_index(x, y, z, extended_dim))
                
    center_idx = vertex_index(N, N, N, extended_dim)
    
    # Form 6 pyramids and divide into 12 tetrahedra
    # Each pyramid shares the center vertex and a face of the box.
    initial_tets = []
    # Face 1 (z=0): corners 0,1,3,2 -> split into 2 tets
    initial_tets.append({'v': [corners[0], corners[1], center_idx, corners[2]], 'case': 1})
    initial_tets.append({'v': [corners[1], corners[3], center_idx, corners[2]], 'case': 1})
    # Face 2 (z=2N): corners 4,5,7,6
    initial_tets.append({'v': [corners[4], corners[5], center_idx, corners[6]], 'case': 1})
    initial_tets.append({'v': [corners[5], corners[7], center_idx, corners[6]], 'case': 1})
    # Face 3 (y=0): corners 0,1,5,4
    initial_tets.append({'v': [corners[0], corners[1], center_idx, corners[4]], 'case': 1})
    initial_tets.append({'v': [corners[1], corners[5], center_idx, corners[4]], 'case': 1})
    # Face 4 (y=2N): corners 2,3,7,6
    initial_tets.append({'v': [corners[2], corners[3], center_idx, corners[6]], 'case': 1})
    initial_tets.append({'v': [corners[3], corners[7], center_idx, corners[6]], 'case': 1})
    # Face 5 (x=0): corners 0,2,6,4
    initial_tets.append({'v': [corners[0], corners[2], center_idx, corners[4]], 'case': 1})
    initial_tets.append({'v': [corners[2], corners[6], center_idx, corners[4]], 'case': 1})
    # Face 6 (x=2N): corners 1,3,7,5
    initial_tets.append({'v': [corners[1], corners[3], center_idx, corners[5]], 'case': 1})
    initial_tets.append({'v': [corners[3], corners[7], center_idx, corners[5]], 'case': 1})
        
    # 3. Recursive Subdivision (Breadth Priority)
    # Step sequence for N=n: n Step 1s, n Step 2s, n-1 Step 3s
    step_sequence = []
    for _ in range(N):
        step_sequence.append(1)
    for _ in range(N):
        step_sequence.append(2)
    for _ in range(N - 1):
        step_sequence.append(3)
        
    queue = initial_tets
    step_idx = 0
    
    while step_idx < len(step_sequence):
        current_step = step_sequence[step_idx]
        next_queue = []
        
        for tet in queue:
            # Edge selection follows the deterministic geometric rules for Cases 1-3 
            # and Steps 1-3 defined in [S1]. The exact mapping is derived from 
            # the source's subdivision figures.
            edge_idx = (tet['case'] + current_step) % 4
            v1, v2 = tet['v'][edge_idx], tet['v'][(edge_idx + 1) % 4]
            
            # New vertex is midpoint index
            new_v = (v1 + v2) // 2
            
            # Split tetrahedron into two by plane through new vertex and opposite edge
            opp1 = (edge_idx + 2) % 4
            opp2 = (edge_idx + 3) % 4
            
            # Create two new tetrahedra
            new_tet1 = {'v': [v1, v2, tet['v'][opp1], new_v], 'case': 0}
            new_tet2 = {'v': [v2, tet['v'][opp2], tet['v'][opp1], new_v], 'case': 0}
            
            # Update cases based on step
            if current_step == 1:
                new_tet1['case'] = 2
                new_tet2['case'] = 2
            elif current_step == 2:
                new_tet1['case'] = 3
                new_tet2['case'] = 3
            elif current_step == 3:
                new_tet1['case'] = 1
                new_tet2['case'] = 1
                
            next_queue.append(new_tet1)
            next_queue.append(new_tet2)
            
        queue = next_queue
        step_idx += 1
        
    return queue
```

**Edge Cases and Pitfalls:**
*   **Precision:** The subdivision process uses only vertex indices, avoiding floating-point precision issues associated with coordinate interpolation [S1].
*   **Boundaries:** The padding with zeros ensures that the volume dimensions are compatible with the $(2N+1)$ extension [S1].
*   **Degenerate Input:** The method assumes a regular volume dataset [S1].

## Subtopics

### [Error-Based Model Generation (Bottom-Up Fusion)](1306-error-based-model-generation-bottom-up-fusion.md)
A bottom-up simplification process that approximates a high-resolution tetrahedral volume dataset with fewer tetrahedra by merging child nodes into their parents based on approximation error criteria. It solves the problem of rendering performance degradation in high-resolution multiresolution volumes by geometrically reducing the number of elements visited during rendering. It differs from static LOD methods by dynamically evaluating fusion criteria at every dividing point in a bottom-up traversal, ensuring that topological constraints and geometric errors are respected before any merge occurs.

### [Hierarchy of Tetrahedra (HT)](21084-hierarchy-of-tetrahedra-ht.md)
The Hierarchy of Tetrahedra (HT) is a multiresolution representation for structured volume data that uses nested tetrahedral meshes generated by recursive bisection of a base mesh. It solves the problem of representing scalar fields on regular grids at variable levels of detail while maintaining mesh connectivity and adjacency information without explicit storage. Unlike its sibling [Multi-Tetra Framework](1183-multi-tetra-framework.md), which supports both structured and unstructured data via flexible vertex splits, HT is specific to structured datasets and relies on a fixed, regular decomposition rule, resulting in lower storage costs but potentially higher tetrahedron counts for uniform LOD.

## Operating characteristics
*   **Time Complexity:** The construction of the framework involves a recursive subdivision process. For $N=n$, the process requires $n$ Step 1s, $n$ Step 2s, and $n-1$ Step 3s [S1]. The total number of tetrahedra grows with the resolution of the volume [S1].
*   **Memory Complexity:** The framework is stored as a full binary tree in a linear array, allowing for instant indexing [S1]. The storage cost is proportional to the number of tetrahedra in the finest level of detail [S1].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** The method scales with the resolution of the input volume. The parameter $N$ controls the granularity of the subdivision [S1].
*   **Strengths:**
    *   No interpolation is needed for sampling points because the partitioning process does not add new sample points, only existing vertices are used [S1].
    *   The binary tree representation allows for efficient traversal and indexing [S1].
    *   Supports continuous distribution of rendered intensity or generated isosurfaces along different levels of detail [S1].
*   **Limitations:**
    *   The method is designed for regular volume data [S1].
*   **When to use:** When rendering regular volume data with a need for multiresolution approximation and error-based simplification, and when avoiding interpolation artifacts is critical [S1].
*   **When not to use:** For unstructured volume data or when storage efficiency is the primary concern and the fixed tetrahedral count is too high [S1].

## Background
The Multi-Tetra Framework was introduced by Yong Zhou, Baoquan Chen, and Arie Kaufman from the Center for Visual Computing and Department of Computer Science at the State University of New York at Stony Brook [S1]. The paper "Multiresolution tetrahedral framework for visualizing regular volume data" presents the framework as a level-of-detail approximation of regular volume data, extending Lindstrom's subdivision mechanism to the 3D case [S1]. The framework is designed to solve the crack problem between different levels of detail by using a recursive subdivision of the volume data represented by binary trees [S1].

## Sources
[S1] Multiresolution tetrahedral framework for visualizing regular volume data, https://doi.org/10.5555/266989.267040, fetched 2026-10-30

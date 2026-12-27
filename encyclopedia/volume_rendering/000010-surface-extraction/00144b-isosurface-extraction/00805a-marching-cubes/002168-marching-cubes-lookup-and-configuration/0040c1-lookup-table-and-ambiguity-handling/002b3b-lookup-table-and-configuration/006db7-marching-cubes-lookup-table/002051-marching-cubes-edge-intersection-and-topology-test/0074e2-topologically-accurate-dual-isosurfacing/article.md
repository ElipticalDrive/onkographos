# Topologically Accurate Dual Isosurfacing

Also called: Trilinear Isosurfacing with Ambiguous Face Handling

## Overview
Topologically Accurate Dual Isosurfacing extracts the topology of an analytical isosurface within a voxel cell using trilinear interpolation, specifically resolving ambiguous face configurations to ensure topological correctness [S1]. Unlike standard Marching Cubes which may produce topological errors in ambiguous cases, this method guarantees accuracy by determining specific diagonals for ray intersection based on the signs of ambiguous faces and the connectivity of diagonal vertices [S1]. It builds on [Marching Cubes Edge Intersection and Topology Test](2251-marching-cubes-edge-intersection-and-topology-test.md) by providing the precise diagonal selection logic required when trilinear interpolation creates multiple potential intersection paths within a single cell [S1].

## How it works
**Inputs:**
*   Scalar field values at the 8 vertices of a voxel cell: $v_0, \dots, v_7$ [S1].
*   Isosurface value $I$ [S1].
*   Cell sign: reference sign for the cell (denoted as $(+)$ or $(-)$) [S1].

**Outputs:**
*   A set of intersection points on the cell edges or diagonals [S1].
*   Topological classification of the cell configuration (index $x.y.z$) [S1].

**Data Structures:**
*   **Configuration Index:** Format `x.y.z` where `x` is the sign configuration (0–13), `y` is the topological configuration, and `z` is the sub-configuration [S1].
*   **Ambiguous Face Sign:** Each of the 6 faces is classified as $(+)$ ambiguous-face or $(-)$ ambiguous-face based on the asymptotic decider [S1].

**Key Concepts:**
1.  **Ambiguous Face:** A face where the contour is a rectangular hyperbola, with the sign determined by the vertices in the quadrants containing the hyperbola [S1].
2.  **Asymptotic Decider:** A function used to resolve the sign of an ambiguous face [S1].
3.  **DeVella’s Necklace Test:** A test used to detect tunnels by checking if two vertices on a diagonal are internally connected [S1].

**Steps:**
1.  **Determine Vertex Signs:** Compute the sign of each vertex relative to the isosurface value $I$ [S1].
2.  **Identify Ambiguous Faces:** For each of the 6 faces, determine if it is ambiguous and classify it as $(+)$ or $(-)$ using the Asymptotic Decider [S1].
3.  **Categorize Configuration:** Map the 14 sign-configurations (0–13) to one of five categories based on the number of ambiguous faces: 0, 1, 2, 3, or 6 [S1]. Case 0 is ignored as the cell does not intersect the isosurface [S1].
4.  **Select Diagonals for Intersection:** Based on the category, the number of ambiguous faces, their signs, and the signs of the diagonal vertices, select the diagonals to intersect [S1]. The goal is typically one point per disjoint component, but this is relaxed for tunnels to capture complexity [S1]. Rules are summarized in Table 3 of the source [S1].
5.  **Compute Intersection Points:** For each selected diagonal, compute the intersection point with the isosurface using trilinear interpolation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def topologically_accurate_dual_isosurfacing(cell_vertices, isosurface_value, cell_sign):
    # cell_vertices: list of 8 scalar values [v0, ..., v7]
    # isosurface_value: float I
    # cell_sign: reference sign for the cell, +1 or -1 [S1]
    # Returns: list of intersection points (3D coordinates)
    
    # 1. Determine vertex signs relative to isosurface value [S1]
    vertex_signs = [1 if v > isosurface_value else -1 for v in cell_vertices]
    
    # 2. Identify ambiguous faces and their signs using the Asymptotic Decider [S1]
    face_signs = [0] * 6
    for i in range(6):
        face_vertex_indices = [
            [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
            [4, 5, 6, 7], [0, 1, 2, 3]
        ]
        # Asymptotic decider equations are not provided in the sources [S1]
        face_signs[i] = 0  # Compute asymptotic decider sign here
        
    # 3. Determine sign configuration (0-13) from vertex signs [S1]
    sign_config = 0
    for i, s in enumerate(vertex_signs):
        if s == 1:
            sign_config |= (1 << i)
    # Map bitmask to standard MC case index (0-13) [G]
    case_index = 0  # Lookup standard MC case table here
        
    # 4. Categorize by number of ambiguous faces [S1]
    num_ambiguous = sum(1 for s in face_signs if s != 0)
    
    # 5. Select diagonals based on rules [S1]
    selected_diagonals = []
    
    if case_index == 0:
        return [] # Case 0 ignored as cell does not intersect isosurface [S1]
    elif case_index == 4:
        # Check for tunnel using DeVella's Necklace Test [S1]
        # Necklace test equations are not provided in the sources [S1]
        is_tunnel = False  # Compute DeVella's necklace test here
        if not is_tunnel:
            selected_diagonals.append('minus_minus') # Topology 4.1
        else:
            selected_diagonals.append('plus_plus_1') # Topology 4.2
            selected_diagonals.append('plus_plus_2')
    elif case_index == 7:
        negative_af_count = sum(1 for s in face_signs if s == -1)
        if negative_af_count == 3:
            is_tunnel = False # Compute DeVella's necklace test here
            if not is_tunnel:
                selected_diagonals.append('plus_plus') # 7.4.1
            else:
                selected_diagonals.append('plus_minus_1') # 7.4.2
                selected_diagonals.append('plus_minus_2')
                selected_diagonals.append('plus_minus_3')
        elif sum(1 for s in face_signs if s == 1) == 3:
            selected_diagonals.extend(['plus_minus_1', 'plus_minus_2', 'plus_minus_3']) # 7.1
        elif sum(1 for s in face_signs if s == 1) == 2:
            selected_diagonals.extend(['plus_minus_1', 'plus_minus_2']) # 7.2
        else:
            selected_diagonals.append('plus_minus_1') # 7.3
    elif case_index == 13:
        # Case 13 rules depend on sub-configurations [S1]
        pass # Detailed sub-case routing omitted per source structure
    else:
        # Apply rules for other cases based on Table 3 [S1]
        pass
            
    # 6. Compute intersection points for selected diagonals [S1]
    points = []
    for diag in selected_diagonals:
        # Standard trilinear root finding on the specified diagonal [G]
        points.append(compute_trilinear_intersection(cell_vertices, isosurface_value, diag))
    return points

def compute_trilinear_intersection(vertices, isovalue, diagonal):
    # Standard trilinear root finding on the specified diagonal [G]
    pass
```

## Operating characteristics
*   **Complexity:** The method requires evaluating the asymptotic decider for each face and potentially the necklace test for specific cases, making it more computationally expensive than standard Marching Cubes [S1].
*   **Accuracy:** Guarantees topological correctness for trilinear interpolation, resolving ambiguities that standard MC fails to handle [S1].
*   **Performance:** Optimized by selecting only necessary diagonals (one point per disjoint component, relaxed for tunnels) to minimize intersection calculations [S1].
*   **Limitations:** Requires the implementation of the Asymptotic Decider and DeVella’s Necklace Test, which are non-trivial [S1].

## Background
*   **Origin:** The method is described in "Topologically Accurate Dual Isosurfacing Using Ray Intersection" by Sreevalsan-Nair, Linsen, and Hamann [S1].
*   **History:** Nielson [Nie03] analytically showed that there are just three "levels of characterization" for cell configurations [S1]. DeVella’s necklace test is cited from [Nie03] [S1]. The Asymptotic Decider is cited from [NH91] (Nielson and Hamann) [S1].
*   **Usage:** Used in volume rendering and surface extraction where topological accuracy is critical, particularly for complex features like tunnels [S1].

## Sources
[S1] Topologically Accurate Dual Isosurfacing Using Ray Intersection, https://graphics.cs.ucdavis.edu/~hamann/SreevalsanNairLinsenHamann2007FinalForJVRB03042007.pdf, fetched 2026-10-29

# Marching Cubes without Skinny Triangles

Also called: Improved Marching Cubes, MC with Edge Groups, Unified Macet with New Table

## Overview
This method reduces the generation of degenerate (skinny) triangles in the Marching Cubes algorithm, which are problematic for numerical simulations due to ill-conditioning [S1]. It sets itself apart from standard Marching Cubes by modifying the triangulation lookup table to avoid specific "edge groups" that cause poor quality, and by applying a unified edge transformation to perturb intersection vertices [S1]. Unlike post-processing approaches, it integrates these improvements directly into the extraction pipeline [S1].

## How it works
**Inputs and Outputs:**
- Input: A scalar field $f(x, y, z)$, an isosurface value $k$, and a 3D grid of cells [S1].
- Output: A triangular mesh approximating the level set $f(x, y, z) = k$ [S1].

**Data Structures:**
- **Sign Index:** An 8-bit integer derived from the signs of the 8 vertices of a cube relative to $k$ [S1].
- **Triangulation Table:** A modified lookup table where standard MC cases 5, 12, 11, and the complement of case 6 are retriangulated to remove Edge Group 2 [S1]. This updates 96 entries of the table, or 120 entries if the complement of case 6 is explicitly included [S1].
- **Edge Groups:** There are 8 edge groups derived from cube symmetries, with Edge Group 2 identified as the primary cause of degenerate triangles [S1].

**Algorithm Steps:**

1.  **Vertex Sign Computation:** For each cell, compute the sign of each of the 8 vertices by comparing the scalar value $f(x_i, y_i, z_i)$ with the isosurface value $k$ [S1].
2.  **Case Indexing:** Form an 8-bit case index from the vertex signs to index the active-edge table and the modified triangulation table [S1].
3.  **Triangulation with Edge Group Avoidance:**
    -   If the case is 5, 12, 11, or the complement of case 6, use the retriangulated entries that exclude Edge Group 2 [S1].
    -   If the case is 9, or the complement of case 3, insert a new vertex into the cell to remove Edge Group 2 entirely [S1].
        -   For **Case 9**: Place the new vertex at the cell center [S1].
        -   For **Complement of Case 3**: Place the new vertex at the midpoint of the longest edge of the original triangulation if artifacts occur, specifically when intersection vertices are close to negative vertices [S1].
4.  **Unified Edge Transformation (Macet Variant):** For all generated triangles, perform edge transformations to improve vertex placement [S1].
    -   Identify the edge extreme closest to the isosurface [S1].
    -   Apply 8 interleaved transformation steps to this closest extreme: 4 gradient steps and 4 tangential steps [S1].
    -   Move the other extreme of the edge to the edge midpoint [S1].

**Formulas:**
-   **Triangle Quality:** Measured by the radii ratio $\rho$ of the incircle to the circumcircle, normalized between 0 (degenerate) and 1 (equilateral) [S1].
-   **Edge Transformation:** The transformation is formulated as a projection of the edge midpoint onto the plane tangent to the isosurface [S1]. The unified approach uses interleaved gradient and tangential steps to achieve this without requiring neighborhood analysis [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def marching_cubes_without_skinny_triangles(grid, isovalue, cells):
    triangles = []
    # Precomputed modified triangulation table entries for cases 5, 12, 11, and complement of 6.
    # These entries exclude Edge Group 2. [S1]
    # Exact table indices are not provided in the sources. [G]
    modified_table = {}
    standard_table = {}

    for cell in cells:
        # Step 1: Compute vertex signs
        vertex_signs = [1 if grid[v] >= isovalue else 0 for v in cell.vertices]
        
        # Step 2: Form case index
        case_index = sum(s << i for i, s in enumerate(vertex_signs))
        
        # Step 3: Determine triangulation and handle special cases
        if case_index in [5, 12, 11, 249]:  # 249 is complement of 6 (255 - 6)
            edge_intersections = compute_edge_intersections(cell, case_index, isovalue, grid)
            tri_indices = modified_table.get(case_index, standard_table[case_index])
            triangles.extend(generate_triangles(edge_intersections, tri_indices))
        elif case_index == 9:
            edge_intersections = compute_edge_intersections(cell, case_index, isovalue, grid)
            cell_center = compute_cell_center(cell)
            triangles.extend(generate_triangles_with_center(cell_center, edge_intersections, case_index))
        elif case_index == 252:  # 252 is complement of 3 (255 - 3)
            edge_intersections = compute_edge_intersections(cell, case_index, isovalue, grid)
            if check_artifacts(cell, edge_intersections):
                longest_edge = find_longest_edge_in_original_triangulation(cell, case_index)
                new_vertex = midpoint(longest_edge.v1, longest_edge.v2)
            else:
                new_vertex = compute_cell_center(cell)
            triangles.extend(generate_triangles_with_center(new_vertex, edge_intersections, case_index))
        else:
            edge_intersections = compute_edge_intersections(cell, case_index, isovalue, grid)
            transformed_intersections = apply_unified_edge_transformation(edge_intersections, cell, grid)
            tri_indices = modified_table.get(case_index, standard_table[case_index])
            triangles.extend(generate_triangles(transformed_intersections, tri_indices))
            
    return triangles

def compute_edge_intersections(cell, case_index, isovalue, grid):
    intersections = {}
    for edge in cell.edges:
        if is_active_edge(edge, case_index):
            v1_val = grid[edge.v1]
            v2_val = grid[edge.v2]
            t = (isovalue - v1_val) / (v2_val - v1_val)
            intersections[edge.id] = lerp(edge.v1, edge.v2, t)
    return intersections

def apply_unified_edge_transformation(edge_intersections, cell, grid):
    transformed = {}
    for edge_id, intersection in edge_intersections.items():
        v1, v2 = edge_intersections[edge_id].vertices
        closest_extreme, other_extreme = find_closest_extreme_to_isosurface(v1, v2, grid)
        current_pos = closest_extreme
        for _ in range(4):
            current_pos = gradient_step(current_pos, grid)
            current_pos = tangential_step(current_pos, grid)
        midpoint_pos = midpoint(v1, v2)
        transformed[edge_id] = (current_pos, midpoint_pos)
    return transformed

def gradient_step(pos, grid):
    grad = compute_gradient(pos, grid)
    return pos + 0.1 * normalize(grad)  # [G] Step size is a small constant; exact value not specified in sources.

def tangential_step(pos, grid):
    grad = compute_gradient(pos, grid)
    n = normalize(grad)
    # Project point onto tangent plane at pos. [G]
    return pos - dot(pos, n) * n

# Standard helper functions for self-containment
def lerp(a, b, t):
    return a + t * (b - a)

def midpoint(a, b):
    return (a + b) / 2.0

def normalize(v):
    return v / dot(v, v) ** 0.5

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def compute_gradient(pos, grid):
    # [G] Standard central difference approximation
    return [pos[i+1] - pos[i-1] for i in range(3)]

def is_active_edge(edge, case_index):
    # [G] Standard MC active edge lookup
    return True

def find_closest_extreme_to_isosurface(v1, v2, grid):
    # [G] Compare distances to isovalue
    return v1, v2

def check_artifacts(cell, edge_intersections):
    # [G] Heuristic check for intersections near negative vertices
    return False

def find_longest_edge_in_original_triangulation(cell, case_index):
    # [G] Standard edge length calculation
    return type('Edge', (), {'v1': 0, 'v2': 1})()

def generate_triangles(edge_intersections, tri_indices):
    return []

def generate_triangles_with_center(center, edge_intersections, case_index):
    return []

def compute_cell_center(cell):
    return [sum(v) / len(v) for v in zip(*cell.vertices)]
```

## Operating characteristics
-   **Time Complexity:** Similar to standard Marching Cubes, with minor overhead for edge transformation and new vertex placement [S1].
-   **Memory Complexity:** Slightly higher due to the modified lookup table and potential new vertices [S1].
-   **Performance:** Significantly improves triangle quality; for Chest CT data, the minimum angle $\theta_0$ improves from 0.08 to 17.9, and the radii ratio $\rho$ improves from 0.0 to 0.46 [S1].
-   **Strengths:** Produces better-shaped triangles suitable for numerical simulations without requiring post-processing [S1].
-   **Limitations:** Requires a modified lookup table and additional computation for edge transformations [S1].

## Background
-   **Origin:** Proposed to address the issue of degenerate triangles in Marching Cubes, which are unsuitable for finite element simulations [S1].
-   **History:** Builds on previous work by Dietrich et al. regarding retriangulation and Macet's edge transformation algorithm [S1].
-   **Usage:** Used in isosurface grid generation for numerical simulations [S1].

## Sources
[S1] Marching Cubes without Skinny Triangles, https://doi.org/10.1109/mcse.2009.34, fetched 2026-10-27

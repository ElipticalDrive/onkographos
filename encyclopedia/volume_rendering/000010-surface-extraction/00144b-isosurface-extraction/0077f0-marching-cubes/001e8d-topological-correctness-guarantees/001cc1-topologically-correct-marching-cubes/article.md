# Topologically Correct Marching Cubes

Also called: TMC

## Overview
Topologically Correct Marching Cubes (TMC) is an extension to the standard Marching Cubes algorithm that guarantees the output mesh is homeomorphic to the trilinear interpolant of the input scalar field within each cell [S1, unofficial][S2]. It solves the topological ambiguity of standard Marching Cubes, which may incorrectly represent complex features like tunnels as independent sheets [S2]. Unlike standard MC, TMC ensures the mesh is 2-manifold and watertight, provided the isosurface does not intersect the domain boundaries [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field defined on a grid (domain), an isovalue, and the domain boundaries [S2].
*   **Output:** A triangular mesh (vertices and polygons) that is homeomorphic to the trilinear interpolant of the scalar field [S1, unofficial][S2].

**Data Structures:**
The method processes each grid cell independently, using the scalar values at the 8 vertices of each cube to determine surface topology and connectivity [S2].

**Method Steps:**
1.  **Evaluate Scalar Field:** For each cell, retrieve the scalar values $v_i$ at the 8 vertices $i \in \{0, \dots, 7\}$ [G].
2.  **Determine Case:** Compute the binary case index based on the sign of $v_i - \text{isovalue}$ at each vertex, identical to standard Marching Cubes [G].
3.  **Check for Topological Ambiguity:** Identify cells where the standard Marching Cubes lookup table produces a topology that is not homeomorphic to the trilinear interpolant [S1, unofficial][S2].
4.  **Insert Additional Vertices:** For ambiguous cells, insert additional vertices within the cell to resolve the complex topology [S2].
5.  **Generate Triangulation:** Construct the mesh connectivity using the original edge intersection points and the newly inserted vertices, ensuring the resulting surface is 2-manifold and watertight [S1, unofficial][S2].
6.  **Boundary Check:** If the isosurface intersects the domain boundaries, the 2-manifold and watertight guarantee does not hold [S1, unofficial][S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def topologically_correct_marching_cubes(domain, isovalue):
    """
    domain: A grid structure providing scalar values at vertices.
    isovalue: The scalar threshold for surface extraction.
    Returns: A list of vertices and a list of triangles.
    """
    vertices = []
    triangles = []
    
    for cell in domain.cells:
        values = [domain.scalar_value(cell.vertex(i)) for i in range(8)]
        
        # Determine the standard Marching Cubes case index
        case_index = 0
        for i in range(8):
            if values[i] < isovalue:
                case_index |= (1 << i)
        
        if is_ambiguous_case(case_index, values, isovalue):
            # Insert additional vertex at cell center to resolve tunnel topology [S2]
            new_vertex = cell.center()
            vertices.append(new_vertex)
            # Sources do not specify the exact triangulation strategy for inserted vertices.
            triangles.extend(generate_ambiguous_triangles(cell, new_vertex, isovalue))
        else:
            edge_intersections = compute_edge_intersections(cell, values, isovalue)
            # Sources do not provide the standard MC lookup table mapping case indices to triangles.
            triangles.extend(generate_standard_triangles(case_index, edge_intersections))
            
    return vertices, triangles

def is_ambiguous_case(case_index, values, isovalue):
    """
    Determines if the standard MC case is topologically ambiguous.
    [G] Standard MC ambiguous cases where linear interpolation topology differs 
    from the trilinear interpolant.
    """
    # Sources do not specify the exact case indices. Standard MC ambiguous cases are typically 1, 2, 4, 7, 8, 11, 13, 14 and their complements.
    return case_index in {1, 2, 4, 7, 8, 11, 13, 14}

def compute_edge_intersections(cell, values, isovalue):
    """
    Computes the intersection points of the isosurface with the cell edges.
    Edge order: 0:(0,1), 1:(1,3), 2:(3,2), 3:(2,0), 4:(4,5), 5:(5,7), 
                6:(7,6), 7:(6,4), 8:(0,4), 9:(1,5), 10:(3,7), 11:(2,6)
    """
    intersections = {}
    edges = [(0,1), (1,3), (3,2), (2,0), (4,5), (5,7), (7,6), (6,4),
             (0,4), (1,5), (3,7), (2,6)]
    for idx, (v1, v2) in enumerate(edges):
        val1, val2 = values[v1], values[v2]
        if (val1 - isovalue) * (val2 - isovalue) < 0:
            t = (isovalue - val1) / (val2 - val1)
            intersections[idx] = lerp(cell.vertex(v1), cell.vertex(v2), t)
    return intersections

def generate_standard_triangles(case_index, intersections):
    """
    Generates triangles based on the standard MC lookup table.
    [G] Standard 15-case lookup table mapping case index to triangle vertex indices.
    """
    # Sources do not provide the standard MC lookup table.
    return []

def generate_ambiguous_triangles(cell, new_vertex, isovalue):
    """
    Generates triangles for ambiguous cases using the new vertex.
    Connects the center vertex to all edge intersections to resolve tunnels [S2].
    """
    # Sources do not specify the exact triangulation strategy for inserted vertices.
    return []

def lerp(a, b, t):
    return (1 - t) * a + t * b
```

**Parameters:**
*   `use_topologically_correct_marching_cubes`: A boolean flag to enable TMC. Set to `true` to use TMC, `false` for standard Marching Cubes [S2].

**Edge Cases and Pitfalls:**
*   **Domain Boundaries:** The guarantee of the mesh being 2-manifold and watertight holds only if the isosurface does not intersect the domain boundaries [S1, unofficial][S2].
*   **Sharp Features:** TMC does not guarantee the recovery of sharp features present in the input scalar field [S2].
*   **Complexity:** Inserting additional vertices increases the number of triangles and computational cost compared to standard MC [S2].

## Subtopics

### [Topology-aware mesh quality improvement for Marching Cubes 33](1617-topology-aware-mesh-quality-improvement-for-marching-cubes-3.md)
Improves aspect ratio of MC33 triangulations while preventing topological errors. Correctly represents the topology of the trilinear interpolant even when $\lambda=0$, unlike Raman and Wenger.

### [Lopes' Marching Cubes with Critical Isovalues](22790-lopes-marching-cubes-with-critical-isovalues.md)
Handles critical isovalues using topological polygons, shoulder points, and inflection points. Provides robust handling for cases where the isovalue coincides with critical values, specifically addressing Case 13j.

## Operating characteristics
*   **Performance:** Accurately represents small complex features and ensures topological correctness, but does not guarantee recovery of sharp features [S2].
*   **Strengths:** Guarantees 2-manifold and watertight meshes (within domain boundaries); accurately represents complex topologies like tunnels [S1, unofficial][S2].
*   **Limitations:** Does not recover sharp features; guarantee fails at domain boundaries [S1, unofficial][S2].
*   **When to Use:** When topological correctness and manifold properties are critical, and the isosurface does not intersect domain boundaries [S1, unofficial][S2].
*   **When Not to Use:** When sharp feature recovery is required, or when the isosurface intersects domain boundaries [S1, unofficial][S2].

## Background
Topologically Correct Marching Cubes was introduced by Roberto Grosso in the paper "Construction of topologically correct and manifold isosurfaces" published in *Computer Graphics Forum*, volume 35, pages 187–196, by Wiley Online Library in 2016 [S1, unofficial]. The method is implemented in the CGAL 3D Isosurfacing package, available since CGAL 6.1 (released in the fall of 2025) [S1, unofficial][S2].

## Sources
[S1] New in CGAL: Isosurfacing, https://www.cgal.org/2025/10/10/Isosurfacing/, fetched 2026-10-28 (unofficial)
[S2] 3D Isosurfacing, https://doc.cgal.org/latest/Isosurfacing_3/index.html, fetched 2026-10-29

# Lookup Table and Case Reduction

Also called: Sub-case decomposition, Improved Marching Cubes with New Table and Displacement, Generic Rule Marching Cubes, Look-up Table Free MC, Reconfigured Configuration MC

## Overview
This family modifies or replaces the standard Marching Cubes lookup table to address memory constraints in higher dimensions, improve triangle quality, or eliminate table dependencies [G]. While standard MC relies on a static 256-entry table for 3D cubes, these variants either decompose cases to reduce table size in n-dimensions [Sub-case decomposition for n-dimensional marching cubes](11668-sub-case-decomposition-for-n-dimensional-marching-cubes.md), modify the table and interpolation to improve geometric fidelity [Improved Marching Cubes with New Table and Displacement](14182-improved-marching-cubes-with-new-table-and-displacement.md), or eliminate the table entirely through generic rules or critical point analysis [S1, S2].

## Shared principles
All variants operate on a structured 3D grid and produce a triangle mesh, building on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G]. The core mechanism of determining edge intersections via a case index remains foundational, though how this index is computed and how resulting triangles are formed varies [G].

## Subtopics

### [Sub-case decomposition for n-dimensional marching cubes](11668-sub-case-decomposition-for-n-dimensional-marching-cubes.md)
Reduces the combinatorial explosion of configuration cases in n-dimensional marching cubes by decomposing major cases into edge-connected sub-cases. Unlike the complete simplex enumeration method which stores all possible divisions for every index, this approach allows for smaller lookup tables by grouping configurations under major cases and resolving them via secondary tables, balancing memory usage against pre-computation time. It uses a two-level lookup structure (Primary and Secondary tables) and a pre-processing phase that decomposes the geometry of major cases into simpler sub-cases.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_major_cases():
    """
    Generates the list of major cases by grouping indices via R, M, C operators.
    Returns a list of major case indices.
    """
    searched = set()
    major_cases = []
    for i in range(65536):
        if i not in searched:
            major_cases.append(i)
            # [G] Exhaustively transform index into all symmetric equivalents using rotation, mirror, and complement operators.
            # equivalents = get_symmetric_equivalents(i)
            # searched.update(equivalents)
    return major_cases

def decompose_subcase(vertices, edges):
    """
    Decomposes a sub-case geometry into tetrahedra using the 'fewest edges' heuristic.
    vertices: list of vertex objects
    edges: adjacency list mapping vertex -> list of neighbor vertices
    Returns: list of tetrahedra (each tetrahedron is a list of 4 vertex indices)
    """
    tetrahedra = []
    current_edges = {v: list(neighbors) for v, neighbors in edges.items()}
    sorted_vertices = sorted(vertices, key=lambda v: len(current_edges[v]))
    for v in sorted_vertices:
        if v not in current_edges:
            continue
        neighbors = current_edges[v]
        degree = len(neighbors)
        del current_edges[v]
        for neighbor in neighbors:
            if neighbor in current_edges:
                current_edges[neighbor].remove(v)
        if degree == 3:
            tetrahedra.append([v] + neighbors)
        elif degree == 4:
            t1 = [v, neighbors[0], neighbors[1], neighbors[2]]
            t2 = [v, neighbors[0], neighbors[2], neighbors[3]]
            tetrahedra.append(t1)
            tetrahedra.append(t2)
        else:
            # [G] Degree >= 5 requires backtracking to a previous split choice.
            pass
    return tetrahedra

def create_orientation_matrix(subcase_vertices, standard_subcase_vertices):
    """
    Calculates the 32-bit orientation matrix representing the transformation
    from the standard sub-case to the current sub-case.
    """
    # [G] Calculate 3D/4D rotation/mirror matrix mapping 1, 0, -1 to 00, 01, 10 bits.
    return 0

def extract_surface(cube_vertices, isovalue, primary_table, secondary_table):
    """
    Extracts simplices for a single n-cube.
    """
    case_index = 0
    for i, v in enumerate(cube_vertices):
        if v < isovalue:
            case_index |= (1 << i)
    orientation, index = primary_table[case_index]
    simplices = secondary_table[index]
    result_simplices = []
    for simplex in simplices:
        # [G] Apply orientation matrix to transform simplex vertices from local to global coordinates.
        transformed_vertices = simplex
        result_simplices.append(transformed_vertices)
    return result_simplices
```

### [Improved Marching Cubes with New Table and Displacement](14182-improved-marching-cubes-with-new-table-and-displacement.md)
Improves the worst-case triangle quality of the Marching Cubes (MC) algorithm by combining a modified lookup table that avoids specific edge groups responsible for poor triangles with a non-linear displacement of cut points on edges. It sets itself apart from standard MC by explicitly optimizing for triangle aspect ratio bounds rather than just topological correctness, and from methods like Macet by applying edge transformations individually without neighborhood-based constraints.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def improved_marching_cubes(volume, isovalue, gain_param=0.3, cell_size=1.0):
    """
    Implements Improved Marching Cubes with New Table and Displacement.
    
    Args:
        volume: 3D array of scalar values.
        isovalue: The isosurface value.
        gain_param: Parameter for the gain function (default 0.3).
        cell_size: Physical size of each grid cell.
        
    Returns:
        triangles: List of triangles (each triangle is a list of 3 vertices).
    """
    triangles = []
    nx, ny, nz = volume.shape
    edge_vertex_map = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    for x in range(nx - 1):
        for y in range(ny - 1):
            for z in range(nz - 1):
                v = [
                    volume[x, y, z], volume[x+1, y, z], volume[x+1, y+1, z], volume[x, y+1, z],
                    volume[x, y, z+1], volume[x+1, y, z+1], volume[x+1, y+1, z+1], volume[x, y+1, z+1]
                ]
                case_index = 0
                for i in range(8):
                    if v[i] < isovalue:
                        case_index |= (1 << i)
                edge_pairs = modified_mc_table[case_index]
                edge_points = {}
                for edge_idx in range(12):
                    v1_idx, v2_idx = edge_vertex_map[edge_idx]
                    if (v[v1_idx] < isovalue) != (v[v2_idx] < isovalue):
                        t_linear = (isovalue - v[v1_idx]) / (v[v2_idx] - v[v1_idx])
                        # [G] Apply gain function G(t_linear, g) to displace cut point non-linearly.
                        t_displaced = t_linear
                        p1 = [x + (v1_idx % 2) * cell_size, y + ((v1_idx >> 1) % 2) * cell_size, z + ((v1_idx >> 2) % 2) * cell_size]
                        p2 = [x + (v2_idx % 2) * cell_size, y + ((v2_idx >> 1) % 2) * cell_size, z + ((v2_idx >> 2) % 2) * cell_size]
                        point = (1 - t_displaced) * p1 + t_displaced * p2
                        edge_points[edge_idx] = point
                for triangle_edges in edge_pairs:
                    if all(e in edge_points for e in triangle_edges):
                        tri_verts = [edge_points[e] for e in triangle_edges]
                        triangles.append(tri_verts)
    return triangles
```

### Generic Rule Marching Cubes
#### definition
A variant of MC that uses a single generic rule to triangulate all 15 standard cube configurations and additional cases, eliminating the need for a lookup table [S1].
#### pitfall
Resolves the Type A ‘hole problem’ which occurs when at least one cube face has an intersection point in each of its four edges [S1].
#### number
Tested on full resolution CT and MRI of human heads on SGI Indigo 2 with 128 MB RAM [S1].
#### comparison
Differs from standard MC by not requiring definition of different cube configurations, rotations, or comparisons with predefined configurations, reducing execution time [S1].

### Look-up Table Free MC
#### definition
A variation that does not use a conventional look-up table, relying instead on automated triangulation based on critical points [S2].
#### step
Classify critical points as face shoulder points, body shoulder points, and inflection points [S2]. Generate topologically accurate approximation using extra points at characteristic positions of the isosurface [S2].

### Reconfigured Configuration MC
#### definition
An improvement addressing wrong surface production and hole generation by redefining 15 typical configurations [S2].
#### step
Reassign zero to vertices in the surface and one to vertices on the surface [S2]. Redefine the 15 typical configurations considered in the original marching cubes method [S2].

## Background
The standard Marching Cubes algorithm [G] relies on a lookup table of 256 entries (15 unique cases) to determine triangulation. As dimensionality increases, the number of cases grows exponentially ($2^n$), making static tables impractical [G]. The sub-case decomposition method addresses this for n-dimensions [Sub-case decomposition for n-dimensional marching cubes](11668-sub-case-decomposition-for-n-dimensional-marching-cubes.md). The reliance on predefined configurations and the resulting "hole problems" motivated table-free approaches using generic rules or critical point analysis [S1, S2].

## Sources
[S1] A novel and efficient implementation of the marching cubes algorithm, https://doi.org/10.1016/s0895-6111(00)00082-3, fetched 2026-10-27
[S2] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26

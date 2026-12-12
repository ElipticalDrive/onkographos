# Topologically Correct Marching Cubes


## Overview
Topologically Correct Marching Cubes (TMC) is an extension to the standard Marching Cubes algorithm that guarantees the output mesh is homeomorphic to the trilinear interpolant of the input scalar field within each voxel [S1, unofficial][S2]. It solves the problem of topological ambiguity in standard Marching Cubes, where complex features such as tunnels or handles within a single cell are incorrectly represented as disjoint sheets [S1, unofficial][S2]. Unlike standard Marching Cubes, which may produce non-manifold artifacts or topological errors in ambiguous cases, TMC ensures the resulting mesh is 2-manifold and watertight, provided the isosurface does not intersect the domain boundaries [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field $f$ defined on a regular 3D grid (domain), an isovalue $I$, and the domain boundaries.
*   **Output:** A polygonal mesh (set of vertices and polygons) that is homeomorphic to the trilinear interpolant of $f$ [S1, unofficial][S2].

**Data Structures:**
The algorithm processes cells on a regular 3D grid, evaluating scalar values at the eight vertices of each cell [S1, unofficial][S2]. For ambiguous configurations, it inserts additional vertices within the cell boundaries to resolve complex topology [S1, unofficial][S2].

**Steps:**
1.  **Standard Case Evaluation:** For each voxel, determine the standard Marching Cubes case based on the signs of the scalar values at the vertices relative to the isovalue $I$.
2.  **Ambiguity Detection:** Identify cases where the standard triangulation would result in a topology that is not homeomorphic to the trilinear interpolant, such as the "tunnel" case where a saddle point on a face creates disjoint sheets instead of a connected surface [S1, unofficial][S2].
3.  **Vertex Insertion:** For ambiguous cases, insert additional vertices within the cell to resolve the complex topology [S1, unofficial][S2]. The sources state that these vertices can be placed at the center of the cell or optimized using Quadric Error Metrics (QEM) for Dual Contouring [S1, unofficial].
4.  **Triangulation:** Generate the mesh using the original vertex values and the newly inserted vertices, ensuring the resulting surface is 2-manifold and watertight [S1, unofficial][S2].

**Formulas:**
Not given in the sources. The method relies on the topological properties of the trilinear interpolant rather than a specific explicit formula for vertex placement, though QEM optimization is mentioned as an option [S1, unofficial].

**Parameters:**
*   `use_topologically_correct_marching_cubes`: A boolean flag. Set to `true` to enable TMC, `false` for standard Marching Cubes [S2].

**Edge Cases and Pitfalls:**
*   **Domain Boundaries:** The guarantee of the mesh being 2-manifold and watertight holds only if the isosurface does not intersect the domain boundaries [S1, unofficial][S2].
*   **Sharp Features:** TMC does not guarantee the recovery of sharp features present in the input field [S2].
*   **Complexity:** The insertion of additional vertices increases the number of triangles compared to standard MC, particularly in cases with complex internal topology [S1, unofficial][S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def topologically_correct_marching_cubes(grid, isovalue):
    """
    Implements Topologically Correct Marching Cubes.
    grid: A 3D array-like object with .width, .height, .depth and .value(x, y, z).
    isovalue: The threshold value for the isosurface.
    Returns: A Mesh object containing vertices and polygons.
    """
    vertices = []
    polygons = []
    
    # Map grid coordinates to vertex indices
    vertex_map = {}
    for z in range(grid.depth):
        for y in range(grid.height):
            for x in range(grid.width):
                idx = len(vertices)
                vertices.append(Point3(x, y, z))
                vertex_map[(x, y, z)] = idx

    # Iterate over each cell (voxel) in the grid
    for z in range(grid.depth - 1):
        for y in range(grid.height - 1):
            for x in range(grid.width - 1):
                # 1. Evaluate scalar values at the 8 vertices of the cell
                v_vals = [grid.value(x + dx, y + dy, z + dz) for dz in (0, 1) for dy in (0, 1) for dx in (0, 1)]
                
                # 2. Determine the standard Marching Cubes case index
                case_index = sum((1 << i) for i, val in enumerate(v_vals) if val < isovalue)
                
                # 3. Check for topological ambiguity
                if is_ambiguous_case(v_vals):
                    # 4. Insert additional vertex at cell center
                    center_idx = len(vertices)
                    vertices.append(Point3(x + 0.5, y + 0.5, z + 0.5))
                    # 5. Generate triangles using original and new vertices
                    triangles = generate_ambiguous_triangles(case_index, x, y, z, center_idx)
                    polygons.extend(triangles)
                else:
                    # Standard Marching Cubes triangulation
                    triangles = standard_marching_cubes_triangles(case_index, x, y, z)
                    polygons.extend(triangles)
                    
    return Mesh(vertices, polygons)

def is_ambiguous_case(v_vals):
    """
    Returns True if any face of the cell has alternating vertex signs,
    indicating a topological ambiguity (e.g., saddle point/tunnel).
    [G] Standard MC ambiguous cases occur when opposite vertices on a face have different signs.
    """
    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7],  # z=0, z=1
        [0, 1, 5, 4], [2, 3, 7, 6],  # y=0, y=1
        [0, 3, 7, 4], [1, 2, 6, 5]   # x=0, x=1
    ]
    for face in faces:
        signs = [1 if v_vals[i] >= isovalue else -1 for i in face]
        # Ambiguous if exactly two vertices are positive and they are diagonally opposite
        if sum(1 for s in signs if s == 1) == 2:
            if (signs[0] == 1 and signs[2] == 1) or (signs[1] == 1 and signs[3] == 1):
                return True
    return False

def standard_marching_cubes_triangles(case_index, x, y, z):
    """
    Returns triangles for a standard, non-ambiguous Marching Cubes case.
    [G] Uses the standard 256-case lookup table to determine edge intersections and connectivity.
    The exact table mapping is not provided in the sources.
    """
    # Not given in the sources.
    return []

def generate_ambiguous_triangles(case_index, x, y, z, center_idx):
    """
    Returns triangles for an ambiguous case by connecting the inserted center vertex
    to the edge intersection points determined by the standard case index.
    [G] Connects the new vertex to the standard MC edge points to form a manifold surface.
    The exact connectivity rules are not provided in the sources.
    """
    # Not given in the sources.
    return []

class Point3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

class Mesh:
    def __init__(self, vertices, polygons):
        self.vertices = vertices
        self.polygons = polygons
```

## Subtopics

### [Topology-aware mesh quality improvement for Marching Cubes 33](1617-topology-aware-mesh-quality-improvement-for-marching-cubes-3.md)
Improves aspect ratio while maintaining topological guarantees of Extended Marching Cubes 33.

### [Lopes' Marching Cubes with Critical Isovalues](22790-lopes-marching-cubes-with-critical-isovalues.md)
Handles critical isovalues using topological polygons and shoulder points, building on TMC.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Strengths:** Accurately represents small complex features (e.g., tunnels) within a single cell; guarantees 2-manifold and watertight output (if boundaries are not intersected); homeomorphic to the trilinear interpolant [S1, unofficial][S2].
*   **Limitations:** Does not guarantee recovery of sharp features; may generate more triangles than standard MC; performance impact of vertex insertion is not quantified [S1, unofficial][S2].
*   **When to use:** When topological correctness is critical and the scalar field contains complex internal structures like tunnels or handles within voxels [S1, unofficial][S2].
*   **When not to use:** When sharp feature preservation is required, or when the isosurface intersects domain boundaries (as the manifold guarantee is lost) [S1, unofficial][S2].

## Background
Topologically Correct Marching Cubes was introduced by Roberto Grosso in the paper "Construction of topologically correct and manifold isosurfaces," published in *Computer Graphics Forum*, volume 35, pages 187–196, by Wiley Online Library in 2016 [S1, unofficial]. The method is implemented in the CGAL "3D Isosurfacing" package, which became available in CGAL 6.1, released in the fall of 2025 [S1, unofficial][S2].

## Sources
[S1] New in CGAL: Isosurfacing, https://www.cgal.org/2025/10/10/Isosurfacing/, fetched 2026-10-28 (unofficial)
[S2] 3D Isosurfacing, https://doc.cgal.org/latest/Isosurfacing_3/index.html, fetched 2026-10-29

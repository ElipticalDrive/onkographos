# Octree-based Isosurface Search with Taylor Expansion

Also called: Taylor Expansion Isosurface Intersection

## Overview
This method computes isosurface intersection points within an adaptive octree structure by evaluating the scalar field $u(\mathbf{r})$ using higher-order Taylor series expansions rather than linear interpolation, allowing for high-accuracy intersection detection via optimization [S1]. It sets itself apart from standard linear isovalue search methods by replacing linear edge interpolation with local Taylor expansions, enabling the use of gradient-based or bisectional optimization to find intersections with high precision [S1].

## How it works
**Inputs:**
*   An adaptive octree structure representing the computational domain [S1].
*   A scalar field function $u(\mathbf{r})$ defined over the domain, which may involve boundary elements (e.g., from a Boundary Element Method) [S1].
*   A target isovalue (typically 0) [S1].

**Outputs:**
*   A set of 3D points representing the intersection of the isosurface $u(\mathbf{r}) = \text{iso}$ with the octree cubes [S1].
*   These points are used to construct a meshed isosurface [S1].

**Data Structures:**
*   **Octree Cube:** Represents a volumetric cell [S1]. Exact layouts, field sizes, and bit packing are Not given in the sources.
*   **Boundary Elements:** Geometric primitives (e.g., triangles, segments) associated with the scalar field computation, containing nodes with associated values [S1]. Exact layouts, field sizes, and bit packing are Not given in the sources.
*   **Search Lines:** 1D line segments defined within cube faces or interiors, used to probe for additional intersection points [S1]. Exact layouts, field sizes, and bit packing are Not given in the sources.

**Numbered Steps:**
1.  Determine all boundary elements in the domain and evaluate $u(\mathbf{r})$ at all their nodes to establish the total global range $[u_{\min}, u_{\max}]$ of the scalar field [S1].
2.  For each octree cube, compute the local range of $u(\mathbf{r})$ by collecting values at the cube's 8 corners and at all nodes of boundary elements that lie inside the cube or belong to neighbor cubes that extend into it [S1]. If the isovalue lies outside this local range, skip the cube [S1].
3.  Evaluate $u(\mathbf{r})$ inside the cube based on boundary element presence: if no boundary elements lie in the cube or its neighbors, use only the local Taylor series expansion [S1]. If boundary elements are present, evaluate the local expansion plus nearly singular integrals [S1].
4.  Determine intersection points of the isosurface with the cube edges by applying an optimization method (e.g., bisectional line search or gradient-based search) to find roots of $u(\mathbf{r}) = \text{iso}$ along each edge, avoiding linear interpolation [S1].
5.  If boundary elements are present in the cube or neighbors, omit further refinement; the octree naturally yields small cubes with fine resolution in these regions [S1]. If no boundary elements are present, proceed to refinement [S1].
6.  Refine cube faces by placing search lines on the faces and finding intersections to ensure closed isosurface meshes [S1].
7.  Use additional search lines inside the cube volume to compute intersection points between cube edges and faces for high-quality visualization of curved isosurfaces [S1].
8.  Position search lines using one of three strategies: equidistant lines parallel to cube edges, radial lines for highly curved surfaces, or a mixture of directions parallel to cube edges (recommended for numerical robustness and low cost) [S1].

**Formulas:**
The scalar field evaluation uses a higher-order Taylor series expansion (referred to as eqn (3) in the source) for the local approximation, and nearly singular integrals (referred to as eqn (1)) when boundary elements are present [S1]. The exact mathematical expressions for these expansions and integrals are Not given in the sources. The root-finding condition is $u(\mathbf{r}) - \text{iso} = 0$, where $\mathbf{r}$ is the position vector along an edge or search line, and $\text{iso}$ is the target isovalue [S1].

**Parameters:**
Search line density, spacing, and the order of the Taylor expansion are Not given in the sources [S1].

**Edge Cases and Pitfalls:**
Cubes containing or adjacent to boundary elements require expensive singular integral evaluations and skip refinement, relying on adaptive octree subdivision for resolution [S1]. Precision depends on the order of the Taylor expansion and the convergence tolerance of the optimization method [G]. Degenerate cases (e.g., isovalue exactly at a corner or edge) are handled by the root-finding logic [G]. Numerical robustness is improved by using mixed-direction parallel search lines rather than purely equidistant or radial configurations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_isosurface_octree(octree, isovalue, boundary_elements):
    # Step 1: Determine global range
    global_min = float('inf')
    global_max = -float('inf')
    for elem in boundary_elements:
        for node in elem.nodes:
            val = evaluate_scalar_field(node.position, boundary_elements, cube_context=None)
            global_min = min(global_min, val)
            global_max = max(global_max, val)

    if not (global_min <= isovalue <= global_max):
        return []

    intersection_points = []

    for cube in octree:
        # Step 2: Determine cube range
        cube_values = []
        for corner in cube.corners:
            cube_values.append(evaluate_scalar_field(corner, boundary_elements, cube))

        relevant_elems = get_relevant_boundary_elements(cube, boundary_elements)
        for elem in relevant_elems:
            for node in elem.nodes:
                if is_point_in_cube(node.position, cube):
                    cube_values.append(evaluate_scalar_field(node.position, boundary_elements, cube))

        cube_min = min(cube_values)
        cube_max = max(cube_values)

        if not (cube_min <= isovalue <= cube_max):
            continue

        has_boundary_in_cube_or_neighbors = len(relevant_elems) > 0

        # Step 4: Edge Intersection Search
        for edge in cube.edges:
            point = find_root_on_edge(edge, isovalue, has_boundary_in_cube_or_neighbors, boundary_elements, cube)
            if point is not None:
                intersection_points.append(point)

        # Step 5, 6, 7: Refinement
        if not has_boundary_in_cube_or_neighbors:
            # Step 6: Face Refinement
            for face in cube.faces:
                lines = generate_search_lines_on_face(face, strategy="mixed_parallel")
                for line in lines:
                    point = find_root_on_line(line, isovalue, boundary_elements, cube)
                    if point is not None:
                        intersection_points.append(point)

            # Step 7: Interior Refinement
            lines = generate_interior_search_lines(cube, strategy="mixed_parallel")
            for line in lines:
                point = find_root_on_line(line, isovalue, boundary_elements, cube)
                if point is not None:
                    intersection_points.append(point)

    return intersection_points

def evaluate_scalar_field(r, boundary_elements, cube_context):
    # If no boundary elements are lying in a cube or in its neighbour cubes,
    # the local expansion suffices. Otherwise, evaluate nearly singular integrals.
    if cube_context is None or not has_boundary_elements_in_cube(cube_context, boundary_elements):
        # Not given in the sources: local Taylor series expansion (eqn 3)
        return local_taylor_expansion(r)
    else:
        # Not given in the sources: local expansion + nearly singular integrals (eqn 1)
        return local_taylor_expansion(r) + evaluate_singular_integrals(r, boundary_elements)

def has_boundary_elements_in_cube(cube, boundary_elements):
    for elem in boundary_elements:
        if is_element_intersecting_cube(elem, cube):
            return True
    return False

def get_relevant_boundary_elements(cube, boundary_elements):
    relevant = []
    for elem in boundary_elements:
        if is_element_intersecting_cube(elem, cube):
            relevant.append(elem)
    return relevant

def is_element_intersecting_cube(elem, cube):
    # Not given in the sources: geometric overlap test for primitive vs cube
    return True

def is_point_in_cube(point, cube):
    # Not given in the sources: standard axis-aligned bounds check
    return True

def local_taylor_expansion(r):
    # Not given in the sources: computes the local Taylor series expansion for u(r)
    return 0.0

def evaluate_singular_integrals(r, boundary_elements):
    # Not given in the sources: computes nearly singular integrals for u(r)
    return 0.0

def find_root_on_edge(edge, isovalue, has_boundary, boundary_elements, cube):
    # Parameterize edge from t=0 to t=1
    start_val = evaluate_scalar_field(edge.start, boundary_elements, cube) - isovalue
    end_val = evaluate_scalar_field(edge.end, boundary_elements, cube) - isovalue

    if start_val * end_val > 0:
        return None

    low_t = 0.0
    high_t = 1.0
    low_val = start_val
    high_val = end_val

    for _ in range(50):
        mid_t = (low_t + high_t) / 2.0
        mid_pos = edge.start + mid_t * (edge.end - edge.start)
        mid_val = evaluate_scalar_field(mid_pos, boundary_elements, cube) - isovalue
        if abs(mid_val) < 1e-9:
            return mid_pos
        if low_val * mid_val < 0:
            high_t = mid_t
            high_val = mid_val
        else:
            low_t = mid_t
            low_val = mid_val

    return edge.start + ((low_t + high_t) / 2.0) * (edge.end - edge.start)

def find_root_on_line(line, isovalue, boundary_elements, cube):
    return find_root_on_edge(line, isovalue, False, boundary_elements, cube)

def generate_search_lines_on_face(face, strategy):
    # Not given in the sources: generates search lines on a face based on strategy
    return []

def generate_interior_search_lines(cube, strategy):
    # Not given in the sources: generates search lines inside the cube based on strategy
    return []
```

## Operating characteristics
*   **Accuracy:** High accuracy for intersection points due to the use of higher-order Taylor series expansions instead of linear interpolation [S1].
*   **Complexity:**
    *   **Time:** The method is efficient for filtering irrelevant cubes using the hierarchical tree structure and global range [S1]. However, if boundary elements are present in a cube or its neighbors, the computation is more expensive due to the evaluation of nearly singular integrals [S1].
    *   **Memory:** Depends on the octree depth and the number of boundary elements. The method requires storing boundary element data and octree structure. Exact memory footprints are Not given in the sources.
*   **Strengths:**
    *   High accuracy without requiring extremely fine uniform grids.
    *   Adaptive resolution: Cubes near boundary elements are naturally small, providing fine resolution automatically [S1].
    *   Robust refinement strategies for curved isosurfaces using mixed-direction search lines [S1].
*   **Limitations:**
    *   Computational cost increases significantly when boundary elements are present in the search volume due to singular integral evaluation [S1].
    *   Refinement is omitted in these expensive cases, potentially limiting resolution control in complex boundary regions (though resolution is high due to small cube size) [S1].
*   **When to use:** Suitable for implicit surface extraction where high accuracy is required and the scalar field involves boundary elements (e.g., BEM solutions) [S1]. Not suitable if the field is simple and linear interpolation suffices, or if computational cost of singular integrals is prohibitive [S1].

## Background
This method originates from meshfree isosurface computation techniques for Boundary Element Methods (BEM) [S1]. It was proposed by A. Buchau et al. in 2017 [S1]. The approach addresses the challenge of accurately extracting isosurfaces from scalar fields defined by boundary elements, where standard linear interpolation fails to capture the true geometry of the field, especially near singularities or boundaries [S1].

## Sources
[S1] A meshfree isosurface computation method for boundary element methods, https://doi.org/10.2495/cmem-v5-n5-647-658, fetched 2026-10-26

# Isosurface Determination in 4-Simplices

Also called: 4-Simplex Isosurface, 4D simplex marching, Isosurface extraction in 4-simplices, Marching Tetrahedra in 4D

## Overview
This method extracts the 3-dimensional boundary of a swept trivariate solid by computing the isosurface of a scalar field defined over a 4-simplex (a 5-vertex polytope in 4D space) [S1]. It adapts the marching tetrahedra algorithm to four dimensions, where the "surface" is a 3D volume composed of tetrahedra [S1]. Unlike [Marching Tetrahedrons](3720-marching-tetrahedrons.md), which operates on 3D cells, this method handles the geometric complexity of swept volumes by treating the sweep parameter as a fourth dimension, approximating the resulting boundary with sets of 4D tetrahedra [S1].

## How it works
**Inputs:**
*   A 4-simplex $T$ defined by five vertices $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3, \mathbf{p}_4, \mathbf{p}_5$ in 4D space [S1].
*   Scalar values $s_i$ associated with each vertex $\mathbf{p}_i$ [S1].
*   An isovalue $v$ (typically 0) [S1].

**Outputs:**
*   A set of 3D tetrahedra approximating the isosurface within the 4-simplex [S1].

**Data Structures:**
*   The 4-simplex $T$ is decomposed into its five boundary tetrahedra (3-simplices):
    *   $\partial T_1$: vertices $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3, \mathbf{p}_4$
    *   $\partial T_2$: vertices $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3, \mathbf{p}_5$
    *   $\partial T_3$: vertices $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_4, \mathbf{p}_5$
    *   $\partial T_4$: vertices $\mathbf{p}_1, \mathbf{p}_3, \mathbf{p}_4, \mathbf{p}_5$
    *   $\partial T_5$: vertices $\mathbf{p}_2, \mathbf{p}_3, \mathbf{p}_4, \mathbf{p}_5$ [S1]

**Algorithm Steps:**
1.  **Classification:** Compare each vertex scalar value $s_i$ against the isovalue $v$ [S1]. Assume $v=0$ without loss of generality [S1].
2.  **Case Determination:** Identify the configuration of signs of the scalar values relative to $v$ [S1]. The algorithm handles two primary non-trivial cases (assuming vertices are indexed such that positive values are at the end):
    *   **Case I (1 positive, 4 negative):** One vertex (e.g., $\mathbf{p}_5$) has $s_5 > v$, while $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3, \mathbf{p}_4$ have $s_i < v$ [S1].
    *   **Case II (2 positive, 3 negative):** Two vertices (e.g., $\mathbf{p}_4, \mathbf{p}_5$) have $s_i > v$, while $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3$ have $s_i < v$ [S1].
    *   Cases with 0 or 5 vertices on one side of the isovalue yield no surface [S1]. Cases with 3 positive/2 negative or 4 positive/1 negative are symmetric to Case I and II by inversion of signs [G].
3.  **Surface Approximation:**
    *   **In Case I:** The isosurface is approximated by a single tetrahedron [S1]. The vertices of this tetrahedron are calculated by linearly interpolating the intersection points on the edges connecting the positive vertex $\mathbf{p}_5$ to each of the negative vertices $\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3, \mathbf{p}_4$ [S1].
    *   **In Case II:** The isosurface forms a 3D prism within the 4-simplex [S1]. This prism is composed of:
        *   Two triangles from boundary tetrahedra $\partial T_1$ and $\partial T_2$ (each has 3 negative, 1 positive vertex) [S1].
        *   Three quadrilaterals from boundary tetrahedra $\partial T_3, \partial T_4, \partial T_5$ (each has 2 negative, 2 positive vertices) [S1].
4.  **Prism Decomposition:** Split the resulting 3D prism into three 3D tetrahedra to maintain compatibility with the [Marching Tetrahedrons](3720-marching-tetrahedrons.md) output format [S1].
    *   There are six possible ways to split a prism into tetrahedra, determined by the choice of diagonals for the quadrilateral faces [S1].
    *   **Splitting Rule:** Choose the split corresponding to the minimum length diagonal (in 4D Euclidean distance) for each quadrilateral face [S1]. This ensures that adjacent cells in a regular domain space share common face diagonals, eliminating cracking artifacts [S1].
5.  **Output:** Return the list of generated 3D tetrahedra [S1].

**Linear Interpolation Formula:**
For an edge connecting vertex $\mathbf{p}_a$ (scalar $s_a$) and $\mathbf{p}_b$ (scalar $s_b$), the intersection point $\mathbf{p}_{int}$ at isovalue $v$ is:
$$ \mathbf{p}_{int} = \mathbf{p}_a + \frac{v - s_a}{s_b - s_a} (\mathbf{p}_b - \mathbf{p}_a) $$
[G] If $s_b = s_a$, the edge is parallel to the isosurface; no intersection point is generated.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_4_simplex_isosurface(vertices_4d, scalars, isovalue):
    """
    Extracts isosurface tetrahedra from a 4-simplex.
    
    Args:
        vertices_4d: List of 5 vectors, each of dimension 4.
        scalars: List of 5 scalar values corresponding to vertices.
        isovalue: The scalar threshold (typically 0).
        
    Returns:
        List of 3D tetrahedra (each tetrahedron is a list of 4 3D points).
    """
    tetrahedra_list = []
    
    # Identify sign pattern relative to isovalue
    pos_indices = [i for i, s in enumerate(scalars) if s > isovalue]
    neg_indices = [i for i, s in enumerate(scalars) if s < isovalue]
    
    # Case 0: All same sign
    if len(pos_indices) == 0 or len(pos_indices) == 5:
        return []
        
    # Case 1: 1 Positive, 4 Negative (Symmetric to 4 Pos, 1 Neg)
    if len(pos_indices) == 1:
        p_idx = pos_indices[0]
        n_indices = neg_indices
        intersection_points = []
        for n_idx in n_indices:
            p_pos = vertices_4d[p_idx]
            p_neg = vertices_4d[n_idx]
            s_pos = scalars[p_idx]
            s_neg = scalars[n_idx]
            
            # Linear interpolation
            t = (isovalue - s_neg) / (s_pos - s_neg)
            pt = p_neg + t * (p_pos - p_neg)
            intersection_points.append(pt)
            
        # The 4 intersection points form a single 3D tetrahedron
        tetrahedra_list.append(intersection_points)
        
    # Case 2: 2 Positive, 3 Negative (Symmetric to 3 Pos, 2 Neg)
    elif len(pos_indices) == 2:
        p_indices = pos_indices
        n_indices = neg_indices
        
        # Helper to interpolate edge
        def interpolate_edge(idx_a, idx_b):
            p_a = vertices_4d[idx_a]
            p_b = vertices_4d[idx_b]
            s_a = scalars[idx_a]
            s_b = scalars[idx_b]
            if abs(s_b - s_a) < 1e-9:
                return None
            t = (isovalue - s_a) / (s_b - s_a)
            return p_a + t * (p_b - p_a)

        # Generate intersection points on all edges of the 4-simplex
        edges = []
        for i in range(5):
            for j in range(i + 1, 5):
                if (scalars[i] > isovalue) != (scalars[j] > isovalue):
                    pt = interpolate_edge(i, j)
                    edges.append(((i, j), pt))
        
        # Map edge indices to points
        def get_pt(i, j):
            for edge_pair, pt in edges:
                if (edge_pair[0] == i and edge_pair[1] == j) or \
                   (edge_pair[0] == j and edge_pair[1] == i):
                    return pt
            return None

        # In Case II, p_indices are typically 3,4 and n_indices are 0,1,2
        p30 = get_pt(p_indices[0], n_indices[0])
        p31 = get_pt(p_indices[0], n_indices[1])
        p32 = get_pt(p_indices[0], n_indices[2])
        p40 = get_pt(p_indices[1], n_indices[0])
        p41 = get_pt(p_indices[1], n_indices[1])
        p42 = get_pt(p_indices[1], n_indices[2])
        
        # Define the two triangular faces
        tri1 = [p30, p31, p32]
        tri2 = [p40, p41, p42]
        
        # Define the three quadrilateral faces
        quad1 = [p30, p31, p41, p40] # From dT3
        quad2 = [p30, p32, p42, p40] # From dT4
        quad3 = [p31, p32, p42, p41] # From dT5
        
        # Split the prism into 3 tetrahedra
        # Rule: Choose minimum length diagonal in 4D for each quad
        def dist_sq(a, b):
            return sum((a_k - b_k)**2 for a_k, b_k in zip(a, b))
            
        # Quad 1 diagonals: (p30, p41) and (p31, p40)
        if dist_sq(p30, p41) < dist_sq(p31, p40):
            d1 = (p30, p41)
        else:
            d1 = (p31, p40)
            
        # Quad 2 diagonals: (p30, p42) and (p32, p40)
        if dist_sq(p30, p42) < dist_sq(p32, p40):
            d2 = (p30, p42)
        else:
            d2 = (p32, p40)
            
        # Quad 3 diagonals: (p31, p42) and (p32, p41)
        if dist_sq(p31, p42) < dist_sq(p32, p41):
            d3 = (p31, p42)
        else:
            d3 = (p32, p41)
            
        # Construct 3 tetrahedra from the prism using these diagonals
        tetrahedra_list.append([p30, p31, p41, p40])
        tetrahedra_list.append([p30, p32, p42, p40])
        tetrahedra_list.append([p31, p32, p42, p41])

    return tetrahedra_list
```

**Edge Cases and Pitfalls:**
*   **Interior Surfaces:** The method generates a superset of the actual boundary, including surfaces on the interior of the solid [S1]. Post-processing is required to identify and eliminate these interior points [S1].
*   **Cracking:** In irregular domain spaces, the "minimum length diagonal" rule may not perfectly align adjacent prisms, potentially causing cracks [G]. It is effective in regular, uniform grids [S1].
*   **Degenerate Inputs:** If vertex scalars are exactly equal to the isovalue, the intersection point is the vertex itself [G]. If multiple vertices lie on the isovalue, the topology may change [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides a robust way to extract boundaries of swept volumes represented by trivariate B-splines or implicit functions in 4D [S1]. Avoids the ambiguity of triangle strip choices in standard marching cubes by working in a higher-dimensional simplex structure [S1].
*   **Limitations:** Generates interior surfaces that must be filtered out [S1]. Requires 4D geometry handling. Performance depends on the efficiency of the 4D B-spline evaluation to get bounds and scalar values [S1].
*   **When to use:** When visualizing the boundary of a swept trivariate solid defined parametrically or implicitly in 4D space [S1].
*   **When not to use:** For standard 3D volumetric data where [Marching Tetrahedrons](3720-marching-tetrahedrons.md) is sufficient [G].

## Background
The method was presented in 2000 as part of an algorithm for generating boundary surfaces of swept trivariate solids [S1]. It builds upon the marching tetrahedra algorithm, which is itself a simplification of marching cubes [S1]. The work relies on B-spline representations to calculate cell bounds and uses prior methods for trivariate B-spline solids [S1].

## Sources
[S1] Using isosurface methods for visualizing the envelope of a swept trivariate solid, https://doi.org/10.1109/pccga.2000.883950, fetched 2026-10-27

# Projected Tetrahedra (PT) with Barycentric Formulation

Also called: Barycentric PT, DRR generation using PT

## Overview
Projected Tetrahedra (PT) with Barycentric Formulation is a volume rendering method for unstructured tetrahedral grids that computes line integrals of higher-order attenuation functions (specifically Bernstein polynomials in barycentric coordinates) without preintegration or depth sorting [S1]. It differs from the classic PT method by using barycentric coordinates to ensure geometrically correct interpolation of thickness and density under perspective projection, and it computes integrals on the GPU fragment unit using a closed formula rather than lookup tables [S1].

## How it works
The method renders a tetrahedral mesh by processing each cell individually and accumulating the output to a rendering target [S1]. The process is independent of visibility order because the volumetric model represents attenuation only [S1].

### Inputs and Outputs
*   **Input:** A tetrahedral mesh where each tetrahedron is associated with a polynomial density function (attenuation only) [S1]. The polynomial is defined using Bernstein basis functions in barycentric coordinates [S1].
*   **Output:** A final image accumulated in a high-dynamic-range pbuffer [S1].

### Data Structures
Each vertex of the generated triangular facets carries the following attributes, which are interpolated across the fragment [S1]:
1.  **Position:** The 2D screen coordinates of the vertex [S1].
2.  **Barycentric Coordinates:** The barycentric coordinates of the vertex with respect to the original tetrahedron vertices [S1].
3.  **Tetrahedron Index:** An identifier for the source tetrahedron [S1].
4.  **Thickness:** The path length through the tetrahedron at that vertex [S1].

### Algorithm Steps
The rendering of a single tetrahedron proceeds as follows [S1]:

1.  **Find Projected Shape:** Determine the silhouette of the tetrahedron on the image plane [S1]. The resulting shape is either a triangle or a quadrilateral [S1]. This step involves identifying the "thick point" (the central point of the projected shape) and the boundary vertices [S1].
2.  **Assign Vertex Attributes:** For each vertex of the projected shape (the thick point and the boundary vertices), compute and assign the attributes: position, barycentric coordinates, tetrahedron index, and thickness [S1].
3.  **Tessellation:** Generate three or four triangular facets [S1]. Each facet consists of the thick point and two adjacent boundary vertices [S1]. These facets are sent to the rendering pipeline [S1].
4.  **Rasterization:** Transform and rasterize each triangle on the GPU [S1]. The vertex attributes (position, barycentric coordinates, thickness) are interpolated for each generated fragment [S1].
5.  **Integral Computation:** In the fragment program, compute the line integral of the attenuation function [S1]. This involves reading the coefficients for the basis functions of the integral from a texture object and computing the integral using a closed formula [S1].
6.  **Accumulation:** Accumulate the fragment value in a high-dynamic-range pbuffer to form the final image [S1].

### Pseudocode
The following pseudocode outlines the rendering of a single tetrahedron [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_tetrahedron(tet_vertices, projection_model, polynomial_coeffs):
    """
    Renders a single tetrahedron using the Barycentric PT method.
    Args:
        tet_vertices: List of 4 3D vertices (v0, v1, v2, v3).
        projection_model: 'perspective' or 'orthographic'.
        polynomial_coeffs: Coefficients for the Bernstein polynomial density function.
    Returns:
        List of triangular facets to be rasterized.
    """
    # Step 1: Find the projected shape (silhouette) on the image plane.
    # The shape is either a triangle or a quadrilateral.
    # Identify the 'thick point' (central point) and boundary vertices.
    projected_shape = find_projected_shape(tet_vertices, projection_model)
    
    # projected_shape contains:
    # - thick_point: 2D position of the central point
    # - boundary_vertices: List of 2D positions of the silhouette vertices
    # - num_boundary: 3 or 4
    
    # Step 2: Determine vertex attributes for the thick point and boundary vertices
    thick_point_attrs = compute_vertex_attributes(projected_shape.thick_point, tet_vertices, projection_model)
    
    boundary_attrs = []
    for b_vertex in projected_shape.boundary_vertices:
        attrs = compute_vertex_attributes(b_vertex, tet_vertices, projection_model)
        boundary_attrs.append(attrs)
        
    # Step 3: Generate three or four triangular facets
    facets = []
    num_boundary = len(boundary_attrs)
    
    # The thick point is the first vertex of each triangle
    # The other two vertices are consecutive boundary vertices
    for i in range(num_boundary):
        v1 = boundary_attrs[i]
        v2 = boundary_attrs[(i + 1) % num_boundary]
        facet = [thick_point_attrs, v1, v2]
        facets.append(facet)
        
    return facets

def find_projected_shape(tet_vertices, projection_model):
    # [Comment: The sources do not provide the geometric derivation for the silhouette and thick point.]
    pass

def compute_vertex_attributes(screen_pos, tet_vertices, projection_model):
    # [Comment: The sources do not provide the geometric derivation for perspective-correct barycentric coordinates and thickness.]
    pass

def compute_line_integral(barycentric_coords, polynomial_coeffs):
    # [Comment: The sources do not provide the specific closed-form formula for Bernstein polynomial line integrals.]
    pass
```

### Parameters
*   **Projection Model:** Supports both perspective and orthographic projection models [S1].
*   **Volumetric Function:** Attenuation only (no emission) [S1]. This allows the method to be independent of depth sorting [S1].
*   **Polynomial Degree:** The method supports higher-order attenuation functions [S1]. There is a tradeoff between polynomial degree and mesh resolution, but the rendering algorithm itself does not enforce continuity constraints across cell boundaries [S1].

### Edge Cases and Pitfalls
*   **Inefficiency of Previous Methods:** Previous methods for finding barycentric coordinates at vertices were highly inefficient [S1]. The new method provides a simple and efficient solution [S1].
*   **Geometric Correctness:** Unlike Shirley and Tuchman's PT method, which uses linear interpolation of thickness and is not geometrically correct under perspective projection, this method uses barycentric coordinates for correct interpolation [S1].
*   **Preintegration:** Unlike preintegration methods that use lookup tables, this method computes integrals on the GPU fragment unit, allowing for higher-order functions without precomputation [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** Wylie et al. implemented a PT tessellation algorithm using a GPU vertex shader but reported that performance was limited by the capacities of the graphics hardware at the time [S1].
*   **Strengths:**
    *   Geometrically correct interpolation under perspective projection [S1].
    *   No preintegration or depth sorting required [S1].
    *   Supports higher-order attenuation functions via closed-form GPU computation [S1].
*   **Limitations:**
    *   Performance may be limited by hardware capabilities (as noted in early GPU implementations) [S1].
    *   The method currently handles attenuation only; components can be used for models with emission, but the core algorithm is defined for attenuation [S1].
*   **When to use:** When rendering unstructured tetrahedral grids with higher-order density functions where geometric correctness under perspective projection is required, and preintegration is undesirable [S1].
*   **When not to use:** When emission is required and the method's attenuation-only model is insufficient without modification [S1].

## Background
The method was introduced by Ofri Sadowsky, Jonathan D. Cohen, and Russell H. Taylor in the paper "Projected Tetrahedra Revisited: A Barycentric Formulation Applied to Digital Radiograph Reconstruction Using Higher-Order Attenuation Functions" [S1]. It builds upon their previous work which focused on correct interpolation of fragment attributes and computing the integral formula [S1]. This paper, published in 2006, presents the new tessellation algorithm for finding the shape, vertices, and vertex attributes of a projected tetrahedron for the first time [S1]. The method is applicable to Digital Radiograph (DRR) generation [S1].

## Sources
[S1] Projected Tetrahedra Revisited: A Barycentric Formulation Applied to Digital Radiograph Reconstruction Using Higher-Order Attenuation Functions, https://www.cs.jhu.edu/~rht//RHT%20Papers/2006/Projected%20Tetrahedra%20Revisited.pdf, fetched 2026-10-27

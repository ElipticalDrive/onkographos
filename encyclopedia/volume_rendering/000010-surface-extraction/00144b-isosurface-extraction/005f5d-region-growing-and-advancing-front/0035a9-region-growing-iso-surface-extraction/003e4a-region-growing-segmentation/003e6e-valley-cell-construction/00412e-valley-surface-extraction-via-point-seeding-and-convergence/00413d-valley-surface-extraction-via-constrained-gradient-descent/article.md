# Valley Surface Extraction via Constrained Gradient Descent

Also called: Gradient descent in non-manifold regions, Slope-line extraction

## Overview
This method extracts valley surfaces (maximal convexity ridges) in complex scalar fields by identifying branching locations (partial umbilics) and connecting them using constrained gradient-based surface integration [S1, unofficial]. It specifically handles non-manifold regions where standard surface growing fails [S1, unofficial]. It distinguishes itself from flow-based surface integration, which is numerically unstable due to substantially varying gradient directions close to separation structures [S1, unofficial]. Unlike flow-based methods that favor the gradient direction unsuitable for crease surface extraction, this approach uses constrained gradient-based integration only in areas of ambiguous convexity where the gradient has a distinct and consistent direction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field $f(\mathbf{x})$, a surface boundary (initial seed points or previous growth front), and a convergence tolerance $\epsilon$ [S1, unofficial].
*   **Output:** A set of points representing the valley surface, including connector structures in non-manifold regions [S1, unofficial].

**Data Structures:**
*   **Surface Points:** A list of 3D coordinates $\mathbf{p}$ and their associated curvature information (eigenvalues $\lambda_1, \lambda_2, \lambda_3$ and eigenvectors $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3$ of the Hessian) [S1, unofficial].

**Parameters:**
*   $\delta$: Threshold for identifying partial umbilics (Not given in the sources) [G].
*   $\epsilon$: Convergence tolerance for Newton iteration (Typically $10^{-8}$ [S1, unofficial]).
*   $\lambda_2 > 0$: Condition for continuing gradient descent [S1, unofficial].

**Numbered Steps:**

1.  **Identify Partial Umbilics:**
    Scan the surface boundary for locations where $\lambda_2 / \lambda_3 > 1 - \delta$ and a change in main curvature direction was detected during convergence [S1, unofficial]. These locations serve as branching points. An numerical procedure for finding these stable degenerate lines in grid-based fields is not detailed in the provided sources [G].

2.  **Handle Degenerate Line Boundaries (Case 1):**
    If new child points fail to converge due to a degenerate line boundary, the inverse gradient direction points towards the branching region, describing a flow separation line [S1, unofficial]. Continue stepping along the negative gradient direction as long as $\lambda_2 > 0$ until meeting the maximal convexity ridge at a crease line point [S1, unofficial]. Constrain the gradient descent to a plane orthogonal to the direction of minimal curvature [S1, unofficial]. On this plane, the projected vector field degenerates to a source point where the crease line intersects the projection plane [S1, unofficial]. The projected gradient is $\nabla f_p = \nabla f - (\nabla f \cdot \mathbf{e}_3)\mathbf{e}_3$ [S1, unofficial]. This can be sped up in the case of quadratic approximation, where the field minimum on this plane spanned by $\mathbf{e}_2$ and $\mathbf{e}_3$ can be found analytically [S1, unofficial]. Merge the created start and end positions of these connector lines into the existing valley structure and update point neighborhood relations accordingly [S1, unofficial].

3.  **Handle Junction-like Regions (Case 2):**
    If the surface continues growing tangentially to the minimal and medium curvature directions and crosses the junction-like region, this indicates a nearby valley surface [S1, unofficial]. Seed a set of points in the neighborhood to ensure all nearby structures are recovered by the extraction algorithm [S1, unofficial]. These seeded points require an additional convergence step to meet the valley surface [S1, unofficial].

4.  **Connect Partial Umbilics:**
    After identifying branching locations, connect partial umbilics and valley lines [S1, unofficial]. If $\lambda_2 \gg 0$ close to the degenerate line, extract the connector structure by replacing $\lambda_3$ in the connector equation (4.2) by $\lambda_2$ to merge corresponding crease lines with degenerate lines [S1, unofficial]. **Pitfall:** This extraction technique is numerically not reliable in regions where the field is flat in the direction of medium curvature, as this causes deviations in the approximated medium curvature direction [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_valley_surface(surface_points, scalar_field, tolerance=1e-8, delta=0.1):
    """
    Extracts valley surfaces using constrained gradient descent in non-manifold regions.
    
    Args:
        surface_points: List of dicts with keys 'pos', 'lambda1', 'lambda2', 'lambda3', 'e1', 'e2', 'e3'.
        scalar_field: Callable returning (value, gradient, eigenvalues, eigenvectors) at a point.
        tolerance: Convergence tolerance for Newton iteration.
        delta: Threshold for partial umbilic detection.
        
    Returns:
        Updated list of surface points.
    """
    new_points = []
    for point in surface_points:
        if is_partial_umbilic(point, delta):
            if fails_to_converge(point, scalar_field):
                connector = extract_connector_case1(point, scalar_field)
                new_points.extend(connector)
            else:
                neighborhood_points = seed_neighborhood(point, scalar_field)
                new_points.extend(neighborhood_points)
        else:
            next_point = step_gradient(point, scalar_field, tolerance)
            if next_point is not None:
                new_points.append(next_point)
    return new_points

def is_partial_umbilic(point, delta):
    """Identifies partial umbilic points where lambda2/lambda3 > 1 - delta and main curvature direction changed [G]."""
    if point['lambda3'] == 0:
        return False
    ratio = point['lambda2'] / point['lambda3']
    # Change in main curvature direction requires tracking history [G]
    return ratio > (1 - delta)

def fails_to_converge(point, scalar_field):
    """Checks if new child points fail to converge due to degenerate line boundary [G]."""
    # Implementation depends on specific convergence criteria not detailed in sources [G]
    return True

def extract_connector_case1(point, scalar_field):
    """
    Extracts connector structure for Case 1:
    - Constrain gradient descent to plane orthogonal to e3 (minimal curvature).
    - Step along negative projected gradient as long as lambda2 > 0.
    - Optionally use analytical minimum for quadratic approximation on the plane spanned by e2 and e3 [S1, unofficial].
    """
    connector_points = []
    current = point
    step_size = 0.01  # Step size not specified in sources [G]
    while current['lambda2'] > 0:
        grad = compute_gradient(current['pos'], scalar_field)
        e3 = current['e3']
        # Project gradient to plane orthogonal to e3
        dot_prod = sum(g * e for g, e in zip(grad, e3))
        grad_p = [g - dot_prod * e for g, e in zip(grad, e3)]
        # Step along negative projected gradient
        next_pos = [p - step_size * gp for p, gp in zip(current['pos'], grad_p)]
        # Evaluate curvature at next_pos
        next_curv = compute_curvature(next_pos, scalar_field)
        # Check for convergence to crease line
        if is_crease_line(next_curv):
            connector_points.append({'pos': next_pos, **next_curv})
            break
        connector_points.append({'pos': next_pos, **next_curv})
        current = {'pos': next_pos, **next_curv}
    return connector_points

def seed_neighborhood(point, scalar_field):
    """Seeds points in neighborhood for Case 2 to recover nearby structures [S1, unofficial]."""
    # Seed points in neighborhood of point. Specific seeding strategy not detailed [G]
    return []

def step_gradient(point, scalar_field, tolerance):
    """Performs a standard gradient step for non-umbilic points [G]."""
    grad = compute_gradient(point['pos'], scalar_field)
    next_pos = [p - tolerance * g for p, g in zip(point['pos'], grad)]
    next_curv = compute_curvature(next_pos, scalar_field)
    return {'pos': next_pos, **next_curv}

def compute_gradient(pos, scalar_field):
    """Returns the gradient vector at pos [G]."""
    return scalar_field.gradient(pos)

def compute_curvature(pos, scalar_field):
    """Returns eigenvalues and eigenvectors of the Hessian at pos [G]."""
    return scalar_field.curvature(pos)

def is_crease_line(curvature):
    """Checks if point is on maximal convexity ridge (crease line). Criterion: gradient field parallel to direction of minimal eigenvector of Hessian [S1, unofficial]."""
    # Criterion not fully specified [G]
    return True
```

## Subtopics

### [Triangulation of Valley Surfaces](10463-triangulation-of-valley-surfaces.md)
This method triangulates the point cloud representing a connected surface graph generated by constrained gradient-based valley surface extraction. It distinguishes itself by handling non-manifold regions bounded by crease and degenerate lines separately from manifold parts, ensuring topological correctness in complex scalar fields where standard surface growing fails. It uses local Delaunay triangles following standard Delaunay meshing techniques on manifold parts, with edge swapping to ensure crease lines form edges in the triangulation.

### Interactive Surface Growing and Refinement
A technique for selective surface construction and refinement, allowing interactive update of the valley surface [S1, unofficial]. It uses a view-aligned cylindrical selection tool to mark regions for refinement or growing, with visual highlighting performed by OpenGL stencil-buffering [S1, unofficial]. Decreasing resolution causes curved areas to show edge artifacts due to lack of curvature adaptivity and increased edge lengths [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   Not given in the sources [G].
*   Table 4.1 in [S1, unofficial] provides extraction times and point numbers for different levels of detail:
    *   L-shape dataset: 112s for 4780 pts (high res), 66.8s for 3040 pts (medium res), 56.4s for 1760 pts (low res) [S1, unofficial].
    *   137Hz dataset: 48s for 4270 pts (high res), 15.9s for 1310 pts (medium res), 12.2s for 880 pts (low res) [S1, unofficial].
    *   Parameters used: $\epsilon = 10^{-8}$ and constrained Newton iteration [S1, unofficial].

**Measured Performance:**
*   Extraction times vary by resolution and dataset complexity [S1, unofficial].
*   Surface quality is reduced in noisy data sets due to less accurate curvature and ridge normal computations [S1, unofficial].
*   Average normal deviations confirm that extracted meshes are highly parallel to true ridge surfaces [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Numerically stable in areas of ambiguous convexity where gradient has distinct and consistent direction [S1, unofficial]. Allows interactive and progressive surface construction [S1, unofficial].
*   **Limitations:** Numerically not reliable in regions where field is flat in direction of medium curvature [S1, unofficial]. Edge artifacts appear at low resolution due to lack of curvature adaptivity [S1, unofficial].

**When to Use:**
*   Use for extracting valley surfaces in complex scalar fields with non-manifold regions [S1, unofficial].
*   Use when interactive refinement is needed [S1, unofficial].

**When Not to Use:**
*   Do not use in regions where the field is flat in the direction of medium curvature [S1, unofficial].
*   Do not use if high resolution is not available and edge artifacts are unacceptable [S1, unofficial].

## Background
**Origin:**
*   The method is described in [S1, unofficial], a dissertation on "Multi-Field Visualization" and "Complex Valued Scalar Fields - Mesh-Free Valley Surfaces" from RPTU (Rheinland-Pfälzische Technische Universität).
*   The criterion by Kenwright et al. defines separation and attachment lines on general surfaces in vector fields, which are related to crease lines on crease surfaces [S1, unofficial].

**History and Development:**
*   The method builds on previous work in mesh-free valley surface extraction [S1, unofficial].
*   It addresses limitations of flow-based surface integration, which is numerically unstable due to substantially varying gradient directions close to separation structures [S1, unofficial].

**Where it is Used:**
*   Used in multi-field visualization and analysis of complex scalar fields [S1, unofficial].
*   Applied to datasets such as L-shape and 137Hz stationary mesh [S1, unofficial].

## Sources
[S1] Multi-Field Visualization, https://kluedo.ub.rptu.de/files/2291/_diss.pdf, fetched 2026-10-27 (unofficial)

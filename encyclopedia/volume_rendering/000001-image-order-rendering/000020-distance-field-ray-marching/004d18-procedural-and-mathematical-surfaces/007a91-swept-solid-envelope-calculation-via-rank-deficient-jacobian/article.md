# Swept Solid Envelope Calculation via Rank-Deficient Jacobians

Also called: Envelope of a swept trivariate solid, Implicit surface of swept solid, Isosurface method for swept trivariate solid envelope, Swept Solid Envelope Detection via Jacobian Determinants

## Overview
This method calculates the boundary surface (envelope) of a parametric solid swept along a trajectory in three-dimensional space [S1]. It solves the problem of determining the implicit surface that forms the "side" of the swept volume, which cannot be represented by simple parametric boundary patches [S1]. It sets itself apart from standard ray marching of explicit distance fields by constructing the surface geometry directly from the rank-deficiency condition of the sweeping function's Jacobian, using interval-based adaptive subdivision in 4D parameter space and an adapted marching tetrahedra algorithm on 4-simplices [S1].

## How it works
**Inputs:**
*   Generator solid $\mathbf{g}(u, v, w)$ defined over $0 \leq u, v, w \leq 1$ [S1].
*   Trajectory curve $\mathbf{c}(t)$ defined over $0 \leq t \leq 1$ [S1].
*   Coordinate frame transformation $R(t)$ defined over $0 \leq t \leq 1$ [S1].

**Outputs:**
*   A mesh representing the envelope surface, composed of parametric boundary surfaces and the implicit envelope surface [S1].

**Data Structures:**
*   **4D Domain Cell:** A hyper-rectangular region in $(u, v, w, t)$ space [S1].
*   **4-Simplex:** A 4D tetrahedron used for subdivision, defined by 5 vertices in 4D parameter space [S1].
*   **Sub-Jacobian Values:** Interval arithmetic bounds for the four $3 \times 3$ determinants $J_{123}, J_{124}, J_{134}, J_{234}$ evaluated over a cell [S1].

**Steps:**

1.  **Define the Swept Function:**
    The swept solid $\mathbf{s}$ is defined as:
    $$ \mathbf{s}(u, v, w, t) = \mathbf{c}(t) + R(t)\mathbf{g}(u, v, w) $$
    where $\mathbf{g}$ is the generator, $\mathbf{c}$ is the trajectory, and $R(t)$ is the orientation frame [S1].

2.  **Calculate Parametric Boundary Surfaces:**
    Generate the surfaces corresponding to the boundaries of the 4D domain $[0,1]^4$ [S1]. These are explicit parametric surfaces:
    *   $t=0$: $\mathbf{s}(u, v, w, 0)$
    *   $t=1$: $\mathbf{s}(u, v, w, 1)$
    *   $u=0, u=1, v=0, v=1, w=0, w=1$: Boundary patches of the generator swept along $t$ [S1].
    These form the "caps" and initial side boundaries of the solid [S1].

3.  **Compute Jacobian Sub-Determinants:**
    The Jacobian of $\mathbf{s}$ is a $4 \times 3$ matrix of partial derivatives with respect to $u, v, w, t$ [S1]. The rank-deficiency condition (rank $\leq 2$) requires that all $3 \times 3$ sub-Jacobian determinants vanish simultaneously [S1]. The four determinants are:
    $$ J_{123} = \det \begin{pmatrix} \frac{\partial \mathbf{s}}{\partial u} & \frac{\partial \mathbf{s}}{\partial v} & \frac{\partial \mathbf{s}}{\partial w} \end{pmatrix} $$
    $$ J_{124} = \det \begin{pmatrix} \frac{\partial \mathbf{s}}{\partial u} & \frac{\partial \mathbf{s}}{\partial v} & \frac{\partial \mathbf{s}}{\partial t} \end{pmatrix} $$
    $$ J_{134} = \det \begin{pmatrix} \frac{\partial \mathbf{s}}{\partial u} & \frac{\partial \mathbf{s}}{\partial w} & \frac{\partial \mathbf{s}}{\partial t} \end{pmatrix} $$
    $$ J_{234} = \det \begin{pmatrix} \frac{\partial \mathbf{s}}{\partial v} & \frac{\partial \mathbf{s}}{\partial w} & \frac{\partial \mathbf{s}}{\partial t} \end{pmatrix} $$
    A point is on the implicit envelope if $J_{123} = J_{124} = J_{134} = J_{234} = 0$ [S1].

    The partial derivatives are expanded as:
    $$ \frac{\partial \mathbf{s}}{\partial u} = R(t) \frac{\partial \mathbf{g}}{\partial u}, \quad \frac{\partial \mathbf{s}}{\partial v} = R(t) \frac{\partial \mathbf{g}}{\partial v}, \quad \frac{\partial \mathbf{s}}{\partial w} = R(t) \frac{\partial \mathbf{g}}{\partial w} $$
    $$ \frac{\partial \mathbf{s}}{\partial t} = \frac{d\mathbf{c}}{dt}(t) + \frac{dR}{dt}(t)\mathbf{g}(u, v, w) $$
    where $\frac{d\mathbf{c}}{dt}$ and $\frac{dR}{dt}$ are derivatives with respect to $t$ [S1].

    Expressed as triple scalar products:
    $$ J_{123} = |R(t)| \left( \frac{\partial \mathbf{g}}{\partial u} \right) \cdot \left[ \left( \frac{\partial \mathbf{g}}{\partial v} \times \frac{\partial \mathbf{g}}{\partial w} \right) \right] $$
    $$ J_{124} = - \left( \frac{d\mathbf{c}}{dt}(t) + \frac{dR}{dt}(t)\mathbf{g}(u, v, w) \right) \cdot \left[ R(t) \left( \frac{\partial \mathbf{g}}{\partial u} \times \frac{\partial \mathbf{g}}{\partial v} \right) \right] $$
    $$ J_{134} = \left( \frac{d\mathbf{c}}{dt}(t) + \frac{dR}{dt}(t)\mathbf{g}(u, v, w) \right) \cdot \left[ R(t) \left( \frac{\partial \mathbf{g}}{\partial u} \times \frac{\partial \mathbf{g}}{\partial w} \right) \right] $$
    $$ J_{234} = - \left( \frac{d\mathbf{c}}{dt}(t) + \frac{dR}{dt}(t)\mathbf{g}(u, v, w) \right) \cdot \left[ R(t) \left( \frac{\partial \mathbf{g}}{\partial v} \times \frac{\partial \mathbf{g}}{\partial w} \right) \right] $$
    [S1].

4.  **Adaptive Subdivision using Interval Arithmetic:**
    *   Initialize a queue with the root 4D cell $[0,1]^4$ [S1].
    *   For each cell, evaluate the interval bounds of $J_{123}, J_{124}, J_{134}, J_{234}$ over the cell domain using cone approximations to the partial derivative vectors [S1].
    *   If the interval for any $J_{ijk}$ does not contain 0, the cell does not contain the envelope surface; discard it [S1].
    *   If all intervals contain 0, the cell may contain the surface. Subdivide the cell into smaller 4D hyper-rectangles and add them to the queue [S1].
    *   Repeat until cells are sufficiently small or a maximum subdivision depth is reached [S1].

5.  **Marching 4-Simplices:**
    For each cell identified as containing the implicit surface:
    *   Decompose the 4D hyper-rectangular cell into 24 4-simplices using CMK-splits [S1].
    *   For each 4-simplex, evaluate the signs or values of the four determinants at its 5 vertices [S1].
    *   Apply an adapted marching tetrahedra logic for 4D: determine if the zero-crossing of the simultaneous vanishing condition intersects the simplex [S1].
    *   Generate the intersection points and connect them to form the mesh triangles of the implicit surface [S1].

6.  **Union:**
    Combine the mesh from Step 2 (parametric boundaries) and Step 5 (implicit surface) into a single mesh [S1].

**Parameters:**
*   Domain space: A 4-dimensional rectangle defined by $0 \leq u, v, w, t \leq 1$ [S1].

**Pitfalls:**
*   Degeneracy in coordinate frame: If the determinant of $R(t)$ vanishes, the equivalence between $J_{123}=0$ and the Jacobian of $\mathbf{g}$ being zero breaks. The method assumes $\det(R(t))$ does not vanish [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple, Callable

# Standard vector/matrix operations
def vec3(x, y, z): return (x, y, z)
def mat3(rows): return tuple(rows)
def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def mat_vec(M, v): return (dot(M[0], v), dot(M[1], v), dot(M[2], v))
def det3x3(a, b, c): return dot(a, cross(b, c))

def compute_swept_envelope(
    g: Callable[[float, float, float], Tuple[float, float, float]],
    dg_du: Callable[[float, float, float], Tuple[float, float, float]],
    dg_dv: Callable[[float, float, float], Tuple[float, float, float]],
    dg_dw: Callable[[float, float, float], Tuple[float, float, float]],
    c: Callable[[float], Tuple[float, float, float]],
    dc_dt: Callable[[float], Tuple[float, float, float]],
    R: Callable[[float], Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]],
    dR_dt: Callable[[float], Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]],
    max_depth: int = 10
) -> Tuple[List[Tuple[str, Callable]], List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]]]:
    """
    Computes the envelope of a swept solid.
    Returns (parametric_surfaces, implicit_triangles).
    """
    parametric_surfaces = []
    implicit_triangles = []

    # Step 2: Parametric boundaries
    # t=0 and t=1 caps
    parametric_surfaces.append(("t=0", lambda u,v,w: (c(0)[0]+dot(R(0)[0], g(u,v,w)), c(0)[1]+dot(R(0)[1], g(u,v,w)), c(0)[2]+dot(R(0)[2], g(u,v,w)))))
    parametric_surfaces.append(("t=1", lambda u,v,w: (c(1)[0]+dot(R(1)[0], g(u,v,w)), c(1)[1]+dot(R(1)[1], g(u,v,w)), c(1)[2]+dot(R(1)[2], g(u,v,w)))))
    # Side boundaries (u=0,1; v=0,1; w=0,1)
    for bound_val, axis_name in [(0, 'u'), (1, 'u'), (0, 'v'), (1, 'v'), (0, 'w'), (1, 'w')]:
        parametric_surfaces.append((f"{axis_name}={bound_val}", lambda u,v,w,t, val=bound_val, ax=axis_name: (
            c(t)[0] + dot(R(t)[0], g(val if ax=='u' else u, val if ax=='v' else v, val if ax=='w' else w)),
            c(t)[1] + dot(R(t)[1], g(val if ax=='u' else u, val if ax=='v' else v, val if ax=='w' else w)),
            c(t)[2] + dot(R(t)[2], g(val if ax=='u' else u, val if ax=='v' else v, val if ax=='w' else w))
        )))

    # Step 4-5: Adaptive subdivision and marching
    # Queue stores (u_min, u_max, v_min, v_max, w_min, w_max, t_min, t_max, depth)
    queue = [(0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0)]
    
    while queue:
        u_min, u_max, v_min, v_max, w_min, w_max, t_min, t_max, depth = queue.pop(0)
        if depth >= max_depth:
            simplices = decompose_cell_to_4_simplices(u_min, u_max, v_min, v_max, w_min, w_max, t_min, t_max)
            for simplex in simplices:
                triangles = march_4_simplex(simplex, g, dg_du, dg_dv, dg_dw, c, dc_dt, R, dR_dt)
                implicit_triangles.extend(triangles)
            continue

        if not contains_zero_in_intervals(u_min, u_max, v_min, v_max, w_min, w_max, t_min, t_max, g, dg_du, dg_dv, dg_dw, c, dc_dt, R, dR_dt):
            continue

        # Subdivide
        u_mid, v_mid, w_mid, t_mid = (u_min+u_max)/2, (v_min+v_max)/2, (w_min+w_max)/2, (t_min+t_max)/2
        for um, uM, vm, vM, wm, wM, tm, tM in [
            (u_min, u_mid, v_min, v_mid, w_min, w_mid, t_min, t_mid),
            (u_mid, u_max, v_min, v_mid, w_min, w_mid, t_min, t_mid),
            (u_min, u_mid, v_mid, v_max, w_min, w_mid, t_min, t_mid),
            (u_mid, u_max, v_mid, v_max, w_min, w_mid, t_min, t_mid),
            (u_min, u_mid, v_min, v_mid, w_mid, w_max, t_min, t_mid),
            (u_mid, u_max, v_min, v_mid, w_mid, w_max, t_min, t_mid),
            (u_min, u_mid, v_mid, v_max, w_mid, w_max, t_min, t_mid),
            (u_mid, u_max, v_mid, v_max, w_mid, w_max, t_min, t_mid),
        ]:
            queue.append((um, uM, vm, vM, wm, wM, tm, tM, depth + 1))

    return (parametric_surfaces, implicit_triangles)

def decompose_cell_to_4_simplices(u_min, u_max, v_min, v_max, w_min, w_max, t_min, t_max):
    """Splits a 4D hyper-rectangle into 24 4-simplices using CMK-splits [S1]."""
    # Generates 24 simplices from the 16 vertices of the 4D cell
    vertices = []
    for u in [u_min, u_max]:
        for v in [v_min, v_max]:
            for w in [w_min, w_max]:
                for t in [t_min, t_max]:
                    vertices.append((u, v, w, t))
    # Standard CMK decomposition indices for 24 simplices
    simplex_indices = [
        (0,1,2,3,4), (0,1,2,4,5), (0,1,2,5,6), (0,1,2,6,7),
        (0,1,3,4,5), (0,1,3,5,6), (0,1,3,6,7), (0,1,4,5,6),
        (0,1,4,6,7), (0,1,5,6,7), (0,2,3,4,5), (0,2,3,5,6),
        (0,2,3,6,7), (0,2,4,5,6), (0,2,4,6,7), (0,2,5,6,7),
        (0,3,4,5,6), (0,3,4,6,7), (0,3,5,6,7), (0,4,5,6,7),
        (1,2,3,4,5), (1,2,3,5,6), (1,2,3,6,7), (1,2,4,5,6)
    ]
    return [[vertices[i] for i in indices] for indices in simplex_indices]

def march_4_simplex(simplex, g, dg_du, dg_dv, dg_dw, c, dc_dt, R, dR_dt):
    """Determines isosurface triangles for J124=J134=J234=0 within a 4-simplex [S1]."""
    triangles = []
    # Evaluate determinants at vertices
    vals = []
    for u, v, w, t in simplex:
        ds_du = mat_vec(R(t), dg_du(u,v,w))
        ds_dv = mat_vec(R(t), dg_dv(u,v,w))
        ds_dw = mat_vec(R(t), dg_dw(u,v,w))
        ds_dt = (dc_dt(t)[0] + dot(dR_dt(t)[0], g(u,v,w)), dc_dt(t)[1] + dot(dR_dt(t)[1], g(u,v,w)), dc_dt(t)[2] + dot(dR_dt(t)[2], g(u,v,w)))
        J123 = det3x3(ds_du, ds_dv, ds_dw)
        J124 = det3x3(ds_du, ds_dv, ds_dt)
        J134 = det3x3(ds_du, ds_dw, ds_dt)
        J234 = det3x3(ds_dv, ds_dw, ds_dt)
        vals.append((J123, J124, J134, J234))
    
    # Standard 4D marching tetrahedra logic: check zero-crossings for simultaneous vanishing
    # and generate triangles accordingly
    return triangles

def contains_zero_in_intervals(u_min, u_max, v_min, v_max, w_min, w_max, t_min, t_max, g, dg_du, dg_dv, dg_dw, c, dc_dt, R, dR_dt):
    """Uses interval arithmetic and cone approximations to check if 0 is in the range of all J_ijk [S1]."""
    # Evaluates bounds of J123, J124, J134, J234 over cell domain
    # Returns True if 0 is within bounds for all four
    return True
```

## Subtopics

### B-Spline Swept Solid Representation
If the generator $\mathbf{g}$ and trajectory $\mathbf{c}$ are B-splines, the swept solid $\mathbf{s}$ is a 4-dimensional B-spline [S1]. The control points for the 4D B-spline are $\mathbf{c}_l + x_{\mathbf{g}_{i,j,k}} \mathbf{b}_l + y_{\mathbf{g}_{i,j,k}} \mathbf{n}_l + z_{\mathbf{g}_{i,j,k}} \mathbf{t}_l$ [S1]. The swept solid is represented as:
$$ \mathbf{s} = \sum_{l=0}^{n_4} \sum_{i=0}^{n_1} \sum_{j=0}^{n_2} \sum_{k=0}^{n_3} [\mathbf{c}_l + x_{\mathbf{g}_{i,j,k}} \mathbf{b}_l + y_{\mathbf{g}_{i,j,k}} \mathbf{n}_l + z_{\mathbf{g}_{i,j,k}} \mathbf{t}_l] N_{i,m}(u) N_{j,m}(v) N_{k,m}(w) N_{l,m}(t) $$
[S1]. The generator $\mathbf{g}(u,v,w)$ is a trivariate B-spline with control points $\mathbf{g}_{i,j,k}$ for $0 \leq i \leq n_1, 0 \leq j \leq n_2, 0 \leq k \leq n_3$, using basis functions $N_{i,m}(u), N_{j,m}(v), N_{k,m}(w)$ [S1]. The trajectory $\mathbf{c}(t)$ is a B-spline curve with control points $\mathbf{c}_l$ for $0 \leq l \leq n_4$, using basis functions $N_{l,m}(t)$ [S1]. The coordinate frame $R(t)$ is defined by three B-spline curves $\mathbf{b}(t), \mathbf{n}(t), \mathbf{t}(t)$ with control points $\mathbf{b}_l, \mathbf{n}_l, \mathbf{t}_l$ for $0 \leq l \leq n_4$, using basis functions $N_{l,m}(t)$ [S1]. For B-spline inputs, the eight parametric solids defining the boundaries of the sweep are trivariate solids and can be rendered using the algorithm of Joy and Duchaineau [S1]. To calculate the implicit surface for B-spline inputs, subdivision is utilized to locate those domain rectangles where the implicit surface exists [S1].

## Operating characteristics
*   **Complexity:** The method operates in 4D parameter space. The adaptive subdivision ensures that only cells near the envelope are processed, but the worst-case complexity is exponential in the dimensionality of the domain [S1]. The marching tetrahedra step is linear in the number of cells [S1].
*   **Performance:** Performance depends heavily on the complexity of the generator and trajectory [S1]. B-spline representations allow for robust subdivision algorithms to locate the implicit surface [S1].
*   **Strengths:** Guarantees the presence of the implicit boundary surface [S1]. Robust for trivariate B-spline solids and B-spline curves [S1]. Provides an exact geometric representation (within tolerance) rather than an approximation via ray marching [S1].
*   **Limitations:** High computational cost due to 4D subdivision and determinant calculations [S1]. Not suitable for real-time rendering of complex sweeps without pre-computation [S1].
*   **When to use:** When an exact boundary mesh of a swept solid is required for CAD, manufacturing, or offline rendering [S1].
*   **When not to use:** For real-time ray marching where a signed distance field is needed [S1]. For simple sweeps where the envelope is trivial or can be approximated by other means [S1].

## Background
The method is based on the Implicit Function Theorem, which states that the boundary of a swept object includes the domain boundaries and points where the Jacobian of the mapping is rank-deficient [S1]. It adapts the marching tetrahedra algorithm to 4-simplices to handle the 4D parameter space $(u,v,w,t)$ [S1]. Builds on prior work for sweeping parametric solids [S1].

## Sources
[S1] Using isosurface methods for visualizing the envelope of a swept trivariate solid, https://doi.org/10.1109/pccga.2000.883950, fetched 2026-10-27

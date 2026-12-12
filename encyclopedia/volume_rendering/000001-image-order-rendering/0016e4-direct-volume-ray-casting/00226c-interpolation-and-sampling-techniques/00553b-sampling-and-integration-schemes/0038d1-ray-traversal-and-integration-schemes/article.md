# Ray Traversal and Integration Schemes

Also called: Volume Integration with Barycentric Interpolation

## Overview
This method solves the volume rendering integral for unstructured volumetric primitives by traversing a visibility buffer (VSBUFFER) to determine ray-primitive intersections and integrating emission and absorption using barycentric interpolation [S1]. It distinguishes itself from grid-based ray marching by operating directly on geometric primitives (polyhedra) and from Monte Carlo methods by using deterministic quadrature (trapezoidal rule) within cells [S1]. It builds on [Interpolation and Sampling Techniques](2787-interpolation-and-sampling-techniques.md) for the mapping of material values to optical properties [G].

## How it works
**Inputs:**
*   Ray origin $\vec{S}$ and direction $\vec{D}$ [S1].
*   VSBUFFER: A data structure mapping pixel columns to primitive IDs along the ray's scanline [S1].
*   Primitive geometry: Polyhedra defined by vertices (e.g., tetrahedra $\vec{U}, \vec{V}, \vec{W}, \vec{Q}$) [S1].
*   Material values at vertices, mapped to source term $q(t)$ and absorption $\alpha(s)$ via a transfer function [S1].

**Outputs:**
*   Pixel intensity $I$ [S1].

**Data Structures:**
*   **VSBUFFER:** An array or list indexed by pixel column, storing primitive IDs encountered along the ray [S1].
*   **Barycentric System Matrix:** A $4 \times 3$ matrix used to solve for coordinates $u, v, w$ [S1].

**Steps:**

1.  **VSBUFFER Traversal:**
    Traverse the VSBUFFER along the pixel column corresponding to the ray [S1]. Identify the sequence of primitive IDs hit by the ray [S1].

2.  **Entry and Exit Point Determination:**
    For each hit primitive, determine the entry and exit points along the ray [S1]:
    *   Identify front and back faces of the cell [S1].
    *   Test the scalar product $\vec{N} \cdot \vec{D}$ between the face normal $\vec{N}$ and viewing direction $\vec{D}$ [S1].
    *   **Entry Point:** The furthermost intersection point to the viewpoint among all front faces [S1].
    *   **Exit Point:** The closest intersection point among all back faces [S1].

3.  **Intersection Calculation in Barycentric Coordinates:**
    Compute intersection points $\vec{P}$ by clipping the ray against each face of the hit cell [S1].
    *   Solve for $t$ in $\vec{N} \cdot (\vec{S} + t\vec{D} - \vec{T}) = 0$, where $\vec{T}$ is an arbitrary vertex of the triangle [S1].
    *   Obtain $\vec{P} = \vec{S} + t\vec{D}$ [S1].
    *   Solve for barycentric coordinates $(u, v, w)$ such that $\vec{P} = u\vec{U} + v\vec{V} + w\vec{W}$ with $u+v+w=1$ [S1].
    *   Formulate the linear system:
        $$
        \begin{bmatrix} U_x & V_x & W_x \\ U_y & V_y & W_y \\ U_z & V_z & W_z \\ 1 & 1 & 1 \end{bmatrix} \cdot \begin{bmatrix} u \\ v \\ w \end{bmatrix} = \begin{bmatrix} P_x \\ P_y \\ P_z \\ 1 \end{bmatrix}
        $$
        [S1].

4.  **Numerical Stability Adjustment:**
    To ensure $\det(\vec{U}\vec{V}\vec{W}) \neq 0$ and avoid rounding errors:
    *   Translate $\vec{P}$ and triangle vertices along a fourth vertex $\vec{Q}$ not in the triangle plane (e.g., the unused vertex for tetrahedra) [S1].
    *   Replace the last row of the system matrix with the row contributing the least information [S1].
    *   Delete the last row and solve the resulting $3 \times 3$ system for $u, v, w$ [S1].

5.  **Coordinate Validation:**
    Check if $0 \leq u, v, w \leq 1$ [S1].
    *   If coordinates are outside this range, shift the point inside the triangle by adjusting the out-of-bounds coordinate [S1].
    *   [G] If the system is singular or no valid intersection is found, skip the primitive.

6.  **Integration (Trapezoidal Rule):**
    Integrate the volume rendering equation along the segment between entry and exit points [S1]:
    $$
    I = \int_{t_0}^{t_1} q(t) e^{-\int_{t_0}^t \alpha(s) ds} dt
    $$
    [S1].
    *   Assume linear variation of material values ($q(t)$ and $\alpha(s)$) within the cell [S1].
    *   For tetrahedra, use barycentric coordinates of four vertices ($u+v+w+q=1$) to interpolate material values at arbitrary step sizes between entry and exit [S1].
    *   Apply the trapezoidal rule accounting for attenuation effects [S1].
    *   [G] Higher-order integration methods may be applied if higher accuracy is required.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def solve_linear_system(A, b):
    """Solves Ax = b using Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [A[i] + [b[i]] for i in range(n)]
    for i in range(n):
        max_row = i
        for k in range(i + 1, n):
            if abs(M[k][i]) > abs(M[max_row][i]):
                max_row = k
        M[i], M[max_row] = M[max_row], M[i]
        pivot = M[i][i]
        if abs(pivot) < 1e-12:
            return None
        for k in range(i + 1, n):
            factor = M[k][i] / pivot
            for j in range(i, n + 1):
                M[k][j] -= factor * M[i][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = M[i][n]
        for j in range(i + 1, n):
            x[i] -= M[i][j] * x[j]
        x[i] /= M[i][i]
    return x

def compute_barycentric(U, V, W, P):
    """Solves for barycentric coordinates u, v, w for point P relative to triangle U, V, W."""
    shift = [0.0, 0.0, 1.0]
    U_t = [U[i] + shift[i] for i in range(3)]
    V_t = [V[i] + shift[i] for i in range(3)]
    W_t = [W[i] + shift[i] for i in range(3)]
    P_t = [P[i] + shift[i] for i in range(3)]
    matrix = [
        [U_t[0], V_t[0], W_t[0]],
        [U_t[1], V_t[1], W_t[1]],
        [U_t[2], V_t[2], W_t[2]],
        [1.0,    1.0,    1.0]
    ]
    rhs = [P_t[0], P_t[1], P_t[2], 1.0]
    N = [
        (V_t[1] - U_t[1]) * (W_t[2] - U_t[2]) - (V_t[2] - U_t[2]) * (W_t[1] - U_t[1]),
        (V_t[2] - U_t[2]) * (W_t[0] - U_t[0]) - (V_t[0] - U_t[0]) * (W_t[2] - U_t[2]),
        (V_t[0] - U_t[0]) * (W_t[1] - U_t[1]) - (V_t[1] - U_t[1]) * (W_t[0] - U_t[0])
    ]
    max_idx = 0
    if abs(N[1]) > abs(N[max_idx]): max_idx = 1
    if abs(N[2]) > abs(N[max_idx]): max_idx = 2
    rows_to_keep = [i for i in range(3) if i != max_idx] + [3]
    A = [matrix[i] for i in rows_to_keep]
    b = [rhs[i] for i in rows_to_keep]
    return solve_linear_system(A, b)

def compute_entry_exit(prim_faces, S, D):
    """Finds entry (max front) and exit (min back) t values by clipping ray against faces."""
    entry_t = -float('inf')
    exit_t = float('inf')
    for face in prim_faces:
        N = face.normal
        T = face.vertex
        denom = N[0]*D[0] + N[1]*D[1] + N[2]*D[2]
        if abs(denom) < 1e-12:
            continue
        t = (N[0]*(T[0]-S[0]) + N[1]*(T[1]-S[1]) + N[2]*(T[2]-S[2])) / denom
        if denom > 0:
            if t < exit_t: exit_t = t
        else:
            if t > entry_t: entry_t = t
    if entry_t >= exit_t:
        return None, None
    return entry_t, exit_t

def interpolate_material(bary_coords, vertex_values):
    """Linear interpolation of material values using barycentric coordinates."""
    return sum(b * v for b, v in zip(bary_coords, vertex_values))

def render_ray(S, D, VSBUFFER, primitives):
    """Main rendering function for a single ray."""
    total_intensity = 0.0
    hit_primitives = traverse_vsbuffer(VSBUFFER, S, D)
    for prim_id in hit_primitives:
        prim = primitives[prim_id]
        entry_t, exit_t = compute_entry_exit(prim.faces, S, D)
        if entry_t is None or exit_t is None:
            continue
        P_start = [S[i] + entry_t * D[i] for i in range(3)]
        P_end = [S[i] + exit_t * D[i] for i in range(3)]
        length = math.sqrt(sum((P_start[i] - P_end[i])**2 for i in range(3)))
        U, V, W, Q = prim.vertices
        shift = [0.0, 0.0, 1.0]
        U_t = [U[i]+shift[i] for i in range(3)]
        V_t = [V[i]+shift[i] for i in range(3)]
        W_t = [W[i]+shift[i] for i in range(3)]
        Q_t = [Q[i]+shift[i] for i in range(3)]
        P_start_t = [P_start[i]+shift[i] for i in range(3)]
        P_end_t = [P_end[i]+shift[i] for i in range(3)]
        A_tet = [
            [U_t[0], V_t[0], W_t[0], Q_t[0]],
            [U_t[1], V_t[1], W_t[1], Q_t[1]],
            [U_t[2], V_t[2], W_t[2], Q_t[2]],
            [1.0,    1.0,    1.0,    1.0]
        ]
        b_start = [P_start_t[0], P_start_t[1], P_start_t[2], 1.0]
        b_end = [P_end_t[0], P_end_t[1], P_end_t[2], 1.0]
        b_start_coords = solve_linear_system(A_tet, b_start)
        b_end_coords = solve_linear_system(A_tet, b_end)
        if b_start_coords is None or b_end_coords is None:
            continue
        q_start = interpolate_material(b_start_coords, prim.q_values)
        alpha_start = interpolate_material(b_start_coords, prim.alpha_values)
        q_end = interpolate_material(b_end_coords, prim.q_values)
        alpha_end = interpolate_material(b_end_coords, prim.alpha_values)
        alpha_avg = (alpha_start + alpha_end) / 2.0
        tau = alpha_avg * length
        T = math.exp(-tau)
        q_avg = (q_start + q_end) / 2.0
        if alpha_avg > 1e-6:
            contribution = q_avg * (1.0 - T) / alpha_avg
        else:
            contribution = q_avg * length
        total_intensity += contribution
    return total_intensity

def traverse_vsbuffer(VSBUFFER, S, D):
    """Returns primitive IDs from the VSBUFFER for the given pixel column."""
    # The VSBUFFER maps pixel coordinates to a list of primitive IDs along the scanline.
    # Exact indexing depends on the renderer's buffer layout.
    return VSBUFFER.get((S[0], S[1]), [])
```

**Parameters:**
*   **Step Size:** Arbitrary, but linear interpolation assumes small steps for accuracy [S1].
*   **Integration Order:** Trapezoidal rule is default; higher-order methods are possible [S1].

**Edge Cases and Pitfalls:**
*   **Rounding Errors:** Barycentric coordinates may fall slightly outside $[0, 1]$ due to precision issues [S1].
*   **Singular Matrices:** The determinant of the barycentric system must not be zero [S1].
*   **Degenerate Primitives:** If a primitive has zero volume or coplanar vertices, the barycentric calculation may fail [S1].

## Subtopics

### [Ray Marching and Discretization](2788-ray-marching-and-discretization.md)
Uniform or adaptive stepping through volume domains, core for DVR and NeRF, distinct from geometric traversal.

### [Image-order Rendering Loop](2938-image-order-rendering-loop.md)
Pixel-centric iteration and ray generation, foundational control structure for direct volume ray casting.

### [Front-to-Back Volume Ray Casting with HSV Shading and SOS/Attenuation/Reflection Filtering](4324-front-to-back-volume-ray-casting-with-hsv-shading-and-sos-at.md)
Applies filtering based on SOS, Attenuation, and Reflection values, using HSV color space and early termination.

### [LOS-integration for visualization](4807-los-integration-for-visualization.md)
Decouples scalar integration (e.g., column density) from color compositing, used for solar corona visualization.

### [Monte Carlo Path Tracing for Volume Rendering](4980-monte-carlo-path-tracing-for-volume-rendering.md)
Stochastic simulation of light transport (absorption, scattering, emission), handling multiple scattering efficiently.

### [Ray Traversal Schemes](6890-ray-traversal-schemes.md)
Deterministic aggregation strategies (accumulation, maximization, averaging) for compositing phase.

### [Ray Casting and Compositing Loop](9826-ray-casting-and-compositing-loop.md)
Core DVR technique using front-to-back or back-to-front integration, distinct from iso-surface marching.

### [Ray Casting with Ray Subdividing](11392-ray-casting-with-ray-subdividing.md)
Splits rays in distant slices to maintain sampling density and reduce aliasing in perspective projection.

### [Cone Casting with Inscribed Sphere Sampling](11501-cone-casting-with-inscribed-sphere-sampling.md)
Samples a cone from the camera center using inscribed spheres to handle thin structures and multi-scale synthesis.

### [Raycasting Phase](16581-raycasting-phase.md)
Two-pass OpenGL technique using back-face depth buffering to determine ray entry points and step vectors.

### Adaptive Segment Length
A strategy to optimize speed while reducing artifacts by varying segment length based on contribution to ray color [S2, unofficial]. Smaller segments are used when the contribution to the ray color is large, and longer segments when the contribution is low [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of primitives intersected by the ray and the number of integration steps per primitive [S1].
*   **Memory Complexity:** Requires storage for the VSBUFFER and primitive geometry [S1].
*   **Strengths:** Handles unstructured grids efficiently; provides accurate integration within cells using barycentric interpolation; avoids aliasing from uniform grid assumptions [S1].
*   **Limitations:** Requires complex intersection and barycentric coordinate calculations; performance may degrade with highly complex primitive meshes [S1].
*   **When to Use:** Unstructured volumetric data where geometric primitives are available; when high accuracy within cells is required [S1].
*   **When Not to Use:** Regular grid data where simpler ray marching is sufficient; when real-time performance is critical and primitive complexity is high [S1].

## Background
Originated in the context of unstructured volume rendering, specifically using the VSBUFFER (Visibility Buffer) for visibility ordering [S1]. The method was developed to address the challenges of integrating volume effects (emission and absorption) within voluminous primitives defined by polyhedra (e.g., tetrahedra) [S1]. It builds on earlier work in volume rendering integrals and barycentric interpolation [S1].

## Sources
[S1] The VSBUFFER: Visibility Ordering of Unstructured Volume ..., https://www.cs.cit.tum.de/fileadmin/w00cfj/cg/Research/Publications/1997/vis97.pdf, fetched 2026-10-29
[S2] Common Artifacts in Volume Rendering, https://doi.org/10.48550/arxiv.2109.13704, fetched 2026-10-26 (unofficial)

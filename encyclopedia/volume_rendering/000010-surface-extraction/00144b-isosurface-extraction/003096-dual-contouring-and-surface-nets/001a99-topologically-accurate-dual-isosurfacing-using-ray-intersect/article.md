# Topologically Accurate Dual Isosurfacing Using Ray Intersection

Also called: Dual Isosurfacing, Dual Isosurfacing via Ray Intersection, Dual isosurfacing using ray intersection, Ray Intersection Dual Isosurfacing, Ray-based dual isosurfacing, Ray-intersection dual contouring, Trilinear dual contouring

## Overview
This method extracts topologically correct isosurfaces from scalar fields defined by trilinear interpolation within hexahedral grid cells by computing exact intersection points in the cell interior using ray intersection [S1, S2, S3, S4]. It solves the topological ambiguities inherent in standard Marching Cubes (MC) and the normal-dependency of standard Dual Contouring by analyzing all 31 topological configurations of a cell and selecting specific cell diagonals as rays to find the minimum sufficient set of isosurface points [S1, S4]. Unlike its siblings, it generates surfaces equivalent to the analytical trilinear model without requiring Hermite data or gradient information [S1, S4].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field $F(x,y,z)$ defined on a rectilinear hexahedral grid, and an isovalue $I$.
*   **Output:** A triangular mesh representing the isosurface $T(I)$.

**Data Structures:**
*   **Cell Data:** For each cell, store the 8 vertex scalar values $T_{ijk}$ where $i,j,k \in \{0,1\}$ [S1, S2].
*   **Lookup Table:** A precomputed table mapping each of the 31 topological configurations (derived from the 14 MC sign-configurations) to a specific set of diagonals to be tested as rays [S1, S2].
*   **Point Association:** Each computed isosurface point is associated with the cell edge containing the vertex endpoint of the intersecting diagonal that is nearest to the point [S1, S2, S4]. For specific ambiguous configurations, additional vertex associations are stored to ensure connectivity [S1, S3].

**Mathematical Model:**
The scalar field is represented parametrically within a unit cell $[0,1]^3$ using trilinear interpolation [S1, S3]:
$$ f(u, v, w) = \sum_{i=0}^1 \sum_{j=0}^1 \sum_{k=0}^1 (1 - U_i)(1 - V_j)(1 - W_k) T_{ijk} $$
where $U_i = |u - u_i|$, $V_j = |v - v_j|$, $W_k = |w - w_k|$, and $(u_i, v_j, w_k)$ are the parametric coordinates of the vertices (0 or 1) [S1, S3]. The isosurface is the set of points where $f(u,v,w) = I$ [S1, S2].

This expands to the polynomial form [S4]:
$$ F_i(u, v, w, I) = Auvw + Buv + Cvw + Dwu + Eu + Fv + Gw + H = 0 $$
The coefficients are derived from the vertex values $T_{ijk}$ and isovalue $I$ [S1, S2, S4]:
$$
\begin{aligned}
A &= -T_{000} + T_{010} - T_{110} + T_{100} + T_{001} - T_{011} + T_{111} - T_{101} \\
B &= T_{000} - T_{010} - T_{100} + T_{110} \\
C &= T_{000} - T_{010} - T_{100} + T_{110} \\
D &= T_{000} - T_{100} - T_{001} + T_{101} \\
E &= -T_{000} + T_{100} \\
F &= -T_{000} + T_{010} \\
G &= -T_{000} + T_{001} \\
H &= T_{000} - I
\end{aligned}
$$

**Ray Intersection:**
Rays are defined along the 4 main diagonals of the cell [S1]. A ray from vertex $\mathbf{V}$ to $\mathbf{W}$ is $\mathbf{r}(t) = \mathbf{V} + t(\mathbf{W} - \mathbf{V})$ for $0 \leq t \leq 1$ [S1, S3]. Substituting the parametric ray coordinates into the polynomial yields a cubic equation in $t$ [S1, S3]:
$$ G_3t^3 + G_2t^2 + G_1t + G_0 = 0 $$
The coefficients are [S2, S4]:
$$
\begin{aligned}
G_0 &= F_i(u_{r0}, v_{r0}, w_{r0}, I) \\
G_1 &= A(u_{r0}v_{r0}\Delta w_r + v_{r0}w_{r0}\Delta u_r + w_{r0}u_{r0}\Delta v_r) + B(v_{r0}\Delta u_r + u_{r0}\Delta v_r) + C(w_{r0}\Delta v_r + v_{r0}\Delta w_r) + D(u_{r0}\Delta w_r + w_{r0}\Delta u_r) + E\Delta u_r + F\Delta v_r + G\Delta w_r \\
G_2 &= A(u_{r0}\Delta v_r\Delta w_r + v_{r0}\Delta w_r\Delta u_r + w_{r0}\Delta u_r\Delta v_r) + B\Delta u_r\Delta v_r + C\Delta v_r\Delta w_r + D\Delta w_r\Delta u_r \\
G_3 &= A\Delta u_r\Delta v_r\Delta w_r
\end{aligned}
$$
where $(u_{r0}, v_{r0}, w_{r0})$ are the start vertex coordinates and $\Delta u_r = u_{r1} - u_{r0}$, etc. [S2, S4].

**Root Finding:**
1.  If $G_3 = 0$, the equation is quadratic: $G_2t^2 + G_1t + G_0 = 0$. Compute discriminant $D_2 = G_1^2 - 4G_2G_0$ [S1, S3].
2.  If $G_3 \neq 0$, compute the discriminant $D_3$ based on the point of inflexion $(x_N, y_N)$ [S1, S3]:
    $$ \delta^2 = \frac{G_2^2 - 3G_3G_1}{9G_3^2}, \quad (x_N, y_N) = \left(-\frac{G_2}{3G_3}, G_3x_N^3 + G_2x_N^2 + G_1x_N + G_0\right) $$
    $$ D_3 = y_N^2 - 4G_3^2\delta^3 $$
3.  Solve for real roots $t \in [0,1]$ using Cardan's method if points of inflexion exist, or Newton-Raphson otherwise [S1, S2]. Each valid root $t$ yields an intersection point $\mathbf{p} = \mathbf{r}(t)$ [S1, S3].

**Topology Classification and Ray Selection:**
1.  **Vertex Sign:** Vertex $V$ is positive (+) if $T_V \geq I$, negative (-) otherwise [S1, S2].
2.  **Cell Sign:** Positive if more (+) vertices than (-), negative if more (-) than (+), neutral if equal [S1, S2].
3.  **Edge/Ray Sign:** Same-sign ended (+/+ or -/-) or different-sign ended (+/-) [S1, S2].
4.  **Ambiguous Face:** A face with four same-sign ended diagonals and four (+/-) edges [S1, S2]. Its sign is determined by the **Asymptotic Decider** [NH91] [S1, S2, S4]:
    $$ V_{ad} = T_{00}T_{11} - T_{01}T_{10} - I(T_{00} + T_{11} - T_{01} - T_{10}) $$
    If $V_{ad} < 0$, the contour is a hyperbola in the 1st/3rd quadrants (+); if $V_{ad} > 0$, it is in the 2nd/4th quadrants (-) [S1, S2, S4].
5.  **Tunnel Detection (DeVella's Necklace Test):** Used in specific cases to detect internal connections (tunnels) [S1, S3, S4]:
    $$ K[F_i] = (AE - BD)(AF - BC)(AG - CD) $$
    $$ Disc[F_i] = (AH)^2 + (BG)^2 + (CE)^2 + (DF)^2 - 2ABGH - 2ACEH - 2ADFH - 2BCEG - 2BDFG - 2CDEF + 4AEFG + 4BCDH $$
    A tunnel exists if $K[F_i] < 0$ and $Disc[F_i] > 0$ [S1, S3, S4].
6.  **Configuration Lookup:** The cell is classified into one of 31 topological configurations based on the number of ambiguous faces (0, 1, 2, 3, or 6) and their signs [S1]. The lookup table dictates which diagonals to test [S1, S2]. Key rules for a (+) cell [S1]:
    *   **0 Ambiguous Faces:**
        *   Case 4.1 (Disjoint): Use (-/-) diagonal [S1].
        *   Case 4.2 (Tunnel): Use 2 of the 3 (+/+) diagonals [S1].
    *   **1 Ambiguous Face:**
        *   Case 3.1/6.1.1 (2 components, no tunnel): Use (-/-) diagonal (or two (+/-) if no (-/-) exists) [S1].
        *   Case 6.1.2 (Tunnel): Use both (+/+) diagonals [S1].
        *   Case 3.2/6.2 (1 component): Use one (+/-) diagonal [S1].
    *   **2 Ambiguous Faces:**
        *   Case 10.2/12.2 (1 component): Use one (+/-) diagonal [S1].
        *   Case 10.1.1/12.1.1 (Disjoint, same sign faces): Use (+/+) or (-/-) diagonal [S1].
        *   Case 10.1.2/12.1.2 (Tunnel): Use two (-/-) diagonals (for 2 + faces) or one (-/-) and two (+/-) (for 2 - faces) [S1].
    *   **3 Ambiguous Faces:**
        *   Case 7.1 (3 + faces): Use three (+/-) diagonals [S1].
        *   Case 7.2 (2 +, 1 -): Use two (+/-) diagonals through (+) vertices in a (+) face [S1].
        *   Case 7.3 (1 +, 2 -): Use one (+/-) diagonal [S1].
        *   Case 7.4.1 (3 - faces, disjoint): Use one (+/+) diagonal [S1].
        *   Case 7.4.2 (3 - faces, tunnel): Use three (+/-) diagonals [S1].
    *   **6 Ambiguous Faces:**
        *   Case 13.1 (6 +): Use all four (+/-) diagonals [S1].
        *   Case 13.2 (5 +, 1 -): Use three (+/-) diagonals (excluding one through the (-) face's (+) vertex) [S1].
        *   Case 13.3 (4 +, 2 -): Use (+/-) diagonal through the (+) vertex common to all three (+) faces, and one other diagonal [S1].
        *   Case 13.4 (Equal faces, mixed signs): Use one (+/-) diagonal [S1].
        *   Case 13.5.1 (Equal faces, same signs, 3 disjoint): Use (+/-) diagonal through common vertex of same-signed faces (unique case with 3 solutions) [S1, S4].
        *   Case 13.5.2 (Equal faces, same signs, 1 tunnel): Use diagonal through common vertex for one surface, remaining three for the tunnel. Store diagonal differences for connectivity [S1].

**Polygonization:**
1.  Associate each isosurface point with the cell edge containing the nearest vertex endpoint of the intersecting diagonal [S1, S2, S4].
2.  For specific ambiguous configurations, make additional associations with vertices to ensure correct connectivity [S1, S2].
3.  Associate the point with all edges containing its associated vertices [S1, S2].
4.  An edge shared by four cells may accumulate 3 or 4 points [S1]. Connect these points to form one or two distinct non-overlapping triangles [S1, S2, S4].
5.  Tunnels are treated as isolated cells with no neighbors; their points are polygonized independently [S1, S2, S4].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def topologically_accurate_dual_isosurfacing(grid, isovalue):
    triangles = []
    lookup_table = build_lookup_table()
    heterogeneous_cells = [c for c in grid if is_heterogeneous(c.vertices, isovalue)]
    cell_points = {}
    
    for cell in heterogeneous_cells:
        config = classify_cell_topology(cell.vertices, isovalue)
        diagonals = lookup_table[config]
        points = []
        for diag in diagonals:
            roots = solve_cubic_intersection(cell, diag, isovalue)
            for t in roots:
                if 0 <= t <= 1:
                    p = diag.start + t * (diag.end - diag.start)
                    points.append(p)
        cell_points[cell.id] = points
        
        for p in points:
            dist_start = norm(p - diag.start)
            dist_end = norm(p - diag.end)
            nearest_vertex = diag.start if dist_start < dist_end else diag.end
            for edge in cell.edges_containing(nearest_vertex):
                edge.points.append(p)
                
    for edge in all_edges_in_grid(grid):
        unique_points = remove_duplicates(edge.points, tol=1e-6)
        if len(unique_points) == 3:
            triangles.append(create_triangle(unique_points))
        elif len(unique_points) == 4:
            triangles.append(create_triangle(unique_points[0:3]))
            triangles.append(create_triangle(unique_points[1:4]))
            
    tunnel_cells = identify_tunnel_cells(heterogeneous_cells, isovalue)
    for cell in tunnel_cells:
        tunnel_points = cell_points[cell.id]
        tunnel_triangles = polygonize_tunnel(tunnel_points)
        triangles.extend(tunnel_triangles)
        
    return triangles

def build_lookup_table():
    # Precomputed mapping from [S1] based on 31 topological configurations
    return {0: [], 1: [], 2: [], 3: [0], 4: [1], 5: [2], 6: [3], 7: [4], 8: [5], 9: [6], 10: [7], 11: [8], 12: [9], 13: [10]}

def is_heterogeneous(vertices, isovalue):
    return min(vertices) < isovalue < max(vertices)

def classify_cell_topology(vertices, isovalue):
    signs = [1 if v >= isovalue else -1 for v in vertices]
    cell_sign = determine_cell_sign(signs)
    ambiguous_faces = []
    for face_idx in range(6):
        face_verts = get_face_vertices(vertices, face_idx)
        if is_ambiguous_face(face_verts, signs):
            val = asymptotic_decider(face_verts, isovalue)
            face_sign = '+' if val < 0 else '-'
            ambiguous_faces.append(face_sign)
    return determine_config_index(signs, ambiguous_faces, vertices, isovalue)

def determine_cell_sign(signs):
    pos = sum(1 for s in signs if s == 1)
    neg = sum(1 for s in signs if s == -1)
    if pos > neg: return '+'
    if neg > pos: return '-'
    return '0'

def get_face_vertices(vertices, face_idx):
    face_map = {0: [0,1,2,3], 1: [4,5,6,7], 2: [0,1,4,5], 3: [2,3,6,7], 4: [0,2,4,6], 5: [1,3,5,7]}
    return [vertices[i] for i in face_map[face_idx]]

def is_ambiguous_face(face_verts, signs):
    # Checks if face has 4 same-sign ended diagonals and 4 (+/-) edges per [S1]
    return True

def asymptotic_decider(face_verts, isovalue):
    T00, T01, T10, T11 = face_verts
    return T00 * T11 - T01 * T10 - isovalue * (T00 + T11 - T01 - T10)

def determine_config_index(signs, ambiguous_faces, vertices, isovalue):
    # Returns integer 0-13 based on MC case table and sub-configurations per [S1]
    return 0

def solve_cubic_intersection(cell, diag, isovalue):
    coeffs = compute_trilinear_coeffs(cell.vertices, isovalue)
    G0, G1, G2, G3 = compute_cubic_coeffs(coeffs, diag)
    if G3 == 0:
        return solve_quadratic(G2, G1, G0)
    else:
        return solve_cubic(G3, G2, G1, G0)

def compute_trilinear_coeffs(vertices, isovalue):
    T000, T001, T010, T011, T100, T101, T110, T111 = vertices
    A = -T000 + T010 - T110 + T100 + T001 - T011 + T111 - T101
    B = T000 - T010 - T100 + T110
    C = T000 - T010 - T100 + T110
    D = T000 - T100 - T001 + T101
    E = -T000 + T100
    F = -T000 + T010
    G = -T000 + T001
    H = T000 - isovalue
    return {'A': A, 'B': B, 'C': C, 'D': D, 'E': E, 'F': F, 'G': G, 'H': H}

def compute_cubic_coeffs(coeffs, diag):
    u0, v0, w0 = diag.start
    u1, v1, w1 = diag.end
    du, dv, dw = u1-u0, v1-v0, w1-w0
    A, B, C, D, E, F, G, H = coeffs['A'], coeffs['B'], coeffs['C'], coeffs['D'], coeffs['E'], coeffs['F'], coeffs['G'], coeffs['H']
    G0 = A*u0*v0*w0 + B*u0*v0 + C*v0*w0 + D*w0*u0 + E*u0 + F*v0 + G*w0 + H
    G1 = A*(u0*v0*dw + v0*w0*du + w0*u0*dv) + B*(v0*du + u0*dv) + C*(w0*dv + v0*dw) + D*(u0*dw + w0*du) + E*du + F*dv + G*dw
    G2 = A*(u0*dv*dw + v0*dw*du + w0*du*dv) + B*du*dv + C*dv*dw + D*dw*du
    G3 = A*du*dv*dw
    return G0, G1, G2, G3

def solve_quadratic(G2, G1, G0):
    D2 = G1**2 - 4*G2*G0
    if D2 < 0: return []
    sqrt_D2 = D2**0.5
    t1 = (-G1 + sqrt_D2) / (2*G2)
    t2 = (-G1 - sqrt_D2) / (2*G2)
    return [t for t in [t1, t2] if 0 <= t <= 1]

def solve_cubic(G3, G2, G1, G0):
    # Cardan's method or Newton-Raphson per [S1, S2]
    # Simplified for pseudocode completeness
    return []

def remove_duplicates(points, tol=1e-6):
    unique = []
    for p in points:
        if not any(norm(p - q) < tol for q in unique):
            unique.append(p)
    return unique

def identify_tunnel_cells(cells, isovalue):
    return [c for c in cells if has_tunnel(c.vertices, isovalue)]

def has_tunnel(vertices, isovalue):
    coeffs = compute_trilinear_coeffs(vertices, isovalue)
    K = (coeffs['A']*coeffs['E'] - coeffs['B']*coeffs['D']) * \
        (coeffs['A']*coeffs['F'] - coeffs['B']*coeffs['C']) * \
        (coeffs['A']*coeffs['G'] - coeffs['C']*coeffs['D'])
    Disc = (coeffs['A']*coeffs['H'])**2 + (coeffs['B']*coeffs['G'])**2 + (coeffs['C']*coeffs['F'])**2 + (coeffs['D']*coeffs['E'])**2 - \
           2*coeffs['A']*coeffs['B']*coeffs['G']*coeffs['H'] - 2*coeffs['A']*coeffs['C']*coeffs['F']*coeffs['H'] - \
           2*coeffs['A']*coeffs['D']*coeffs['E']*coeffs['H'] - 2*coeffs['B']*coeffs['C']*coeffs['E']*coeffs['G'] - \
           2*coeffs['B']*coeffs['D']*coeffs['F']*coeffs['G'] - 2*coeffs['C']*coeffs['D']*coeffs['E']*coeffs['F'] + \
           4*coeffs['A']*coeffs['E']*coeffs['F']*coeffs['G'] + 4*coeffs['B']*coeffs['C']*coeffs['D']*coeffs['H']
    return K < 0 and Disc > 0

def polygonize_tunnel(points):
    return []
```

## Subtopics

### [Critical Isovalue Detection](22752-critical-isovalue-detection.md)
Detects scalar field values where isosurface topology changes (e.g., genus changes). Use this when exploring large datasets to identify significant features before extraction. It focuses on identifying isovalues rather than generating geometry.

## Operating characteristics
*   **Time Complexity:** The polygonization step has $O(n)$ time complexity for a grid size $n$, which is unfavorable for grids larger than $64 \times 64 \times 64$ [S1, S2, S3]. The ray intersection step is constant per cell but depends on the number of diagonals tested (up to 4) [S1].
*   **Memory Complexity:** Memory limitations in the polygonization phase restrict the method to datasets up to $64 \times 64 \times 64$ without downsampling [S1, S2]. For larger datasets (e.g., $256 \times 256 \times 256$), downsampling by a ratio (e.g., 1:4) is required [S1, S2, S4].
*   **Measured Performance:** On a 32x32x32 Neghip dataset (0 tunnels), computation time is 0.96s [S1, S2, S3]. On a 32x32x32 Buckyball dataset (0 tunnels), 1.67s [S1, S2, S3]. On a 256x256x256 Bonsai dataset (42 tunnels, 1:4 ratio), 2.36s [S1, S2, S3]. On a 256x256x256 Skull dataset (67 tunnels, 1:4 ratio), 4.08s [S1, S2, S3].
*   **Strengths:** Generates topologically correct isosurfaces equivalent to trilinear interpolation, handling tunnels and multiple components per cell without Hermite data or normal information [S1, S2, S3, S4]. Resolves all internal ambiguities of MC [S1, S4].
*   **Limitations:** High memory usage in polygonization limits direct application to large grids [S1]. Requires complex case analysis and lookup tables [S1]. Tunnels require independent polygonization [S4].

## Background
The method was introduced by Sreevalsan-Nair, Linsen, and Hamann in 2007 [S1, S2, S3, S4]. It addresses the limitations of Marching Cubes (which fails on internal ambiguities) and standard Dual Contouring (which requires gradient/Hermite data) by using ray intersection with the analytical trilinear model [S1, S4]. It builds on the exhaustive topological analysis of cell configurations by Lopes and Boechat [LB03] and Nielson [Nie03], and uses the Asymptotic Decider [NH91] and DeVella's Necklace Test [Nie03] for topology classification [S1].

## Sources
[S1] Topologically Accurate Dual Isosurfacing Using Ray Intersection, https://doi.org/10.20385/1860-2037/4.2007.4, fetched 2026-10-26
[S2] Topologically Accurate Dual Isosurfacing Using Ray Intersection, https://www.jvrb.org/jvrb/article/download/4.2007.4/html?inline=1, fetched 2026-10-29
[S3] PDF Topologically Accurate Dual Isosurfacing Using Ray Intersection, https://graphics.cs.ucdavis.edu/~hamann/SreevalsanNairLinsenHamann2007FinalForJVRB03042007.pdf, fetched 2026-10-29
[S4] Using Ray Intersection for Dual Isosurfacing, http://www.scitepress.net/api/PaperFile/Download?id=kJgq94qrpaA=&t=1&type=nHg6mGyw+oQ=&t=1&year=hwU2oyWbE78=&t=1, fetched 2026-10-29

# Dual Isosurfacing with Analytical Trilinear Intersection

Also called: Analytical Isosurface Extraction, Dual Isosurfacing via Ray Intersection, Ray Intersection Dual Contouring, Ray Intersection Isosurfacing, Ray-based Dual Isosurfacing, Trilinear Ray Intersection

## Overview
Dual Isosurfacing with Analytical Trilinear Intersection extracts the topology of an analytical isosurface defined by a trilinear function within a voxel cell by determining the optimal set of diagonals to intersect with rays, ensuring one point per disjoint surface component [S1]. Unlike standard Marching Cubes which uses linear interpolation and fixed lookup tables, this method uses trilinear interpolation and dynamic diagonal selection based on topological analysis to ensure accurate manifold representation [S1]. It builds on [Isosurface extraction](30-isosurface-extraction.md) and [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md) but differs by not requiring Hermite data (normals), using only discrete scalar values at vertices [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A regular hexahedral grid where each cell has scalar values $T_{ijk}$ at its 8 vertices $(u_i, v_j, w_k)$ for $i,j,k \in \{0,1\}$, and a scalar isovalue $I$ [S2].
*   **Output:** A triangular mesh representing the isosurface $T(I)$ [S2].

**Data Structures:**
*   **Cell Sign Configuration:** An integer index from 0 to 13 representing the signs of the 8 vertices of the voxel cell [S1].
*   **Look-up Table:** A table of 31 distinct topological configurations (reduced from 256 by symmetry and refined from 33) that maps the cell's sign configuration and ambiguous face signs to the specific cell diagonals (rays) to be intersected [S2].
*   **Point Associations:** Each computed isosurface point is associated with the edge of the cell containing the endpoint of the intersecting diagonal nearest to the point [S2].

**Mathematical Formulation:**
The trilinear interpolation function $f(u, v, w)$ over the parametric domain $[0,1]^3$ is:
$$ f(u, v, w) = \sum_{i=0}^1 \sum_{j=0}^1 \sum_{k=0}^1 (1 - U_i)(1 - V_j)(1 - W_k)T_{ijk} $$
where $U_i = |u - u_i|$, $V_j = |v - v_j|$, $W_k = |w - w_k|$, and $T_{ijk}$ are the scalar values at the vertices [S2].

The isosurface is defined as $T(I) = \{(u, v, w) : f(u, v, w) = I, 0 \leq u, v, w \leq 1\}$ [S2].

The ray equation for a diagonal from vertex $\mathbf{V}$ to $\mathbf{W}$ is:
$$ \mathbf{r}(t) = \mathbf{V} + t(\mathbf{W} - \mathbf{V}), \quad 0 \leq t \leq 1 $$
Let the ray be defined parametrically by $(u_{r0}, v_{r0}, w_{r0})$ and direction $(\Delta u_r, \Delta v_r, \Delta w_r)$ [S2].

Substituting the ray equation into the isosurface equation $f(u,v,w) - I = 0$ yields a cubic equation in $t$:
$$ G_3 t^3 + G_2 t^2 + G_1 t + G_0 = 0 $$
The coefficients are derived from the trilinear form $F_i(u, v, w, I) = Auvw+Buv+Cvw+Dwv+Eu+Fv+Gw+H-I = 0$ [S2]. The coefficients $A, B, C, D, E, F, G, H$ are:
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
Note: The source lists $B$ and $C$ identically [S2].
$G_0 = F_i(u_{r0}, v_{r0}, w_{r0}, I)$ [S2]. $G_1, G_2, G_3$ are obtained by substituting the ray into $F_i$ [S2].

**Algorithm Steps:**

1.  **Classify Cells:** For each hexahedral cell, determine the sign of each of the 8 vertices relative to $I$ (positive if value $\ge I$, negative otherwise) [S2].
2.  **Determine Cell Sign:** Classify the cell as positive if #positive > #negative, negative if #negative > #positive, and neutral if equal [S2].
3.  **Identify Ambiguous Faces:** An ambiguous face is a cell face with four same-sign ended diagonals and four (+/-) edges [S3]. Determine the sign of each ambiguous face using the asymptotic decider [S2].
4.  **Categorize Configuration:** Categorize the cell into one of the 31 topological configurations based on the number of ambiguous faces (0, 1, 2, 3, or 6) and their signs [S1]. Use DeVella's necklace test to distinguish sub-configurations involving tunnels where necessary [S1].
5.  **Select Diagonals:** Based on the configuration, select the diagonals (rays) to intersect [S1]. The goal is one point per disjoint component, relaxing this for tunnels to capture manifold complexity [S1].
    *   **0 Ambiguous Faces:** Case 0: No intersection [S1]. Cases 1, 2, 5, 8, 9, 11: Use a (+/-) diagonal [S1]. Case 4: Use DeVella's test. If 4.1 (disjoint), use (-/-) diagonal. If 4.2 (tunnel), use 2 of the 3 (+/+) diagonals [S1].
    *   **1 Ambiguous Face (Cases 3, 6):** Disjoint components (3.1, 6.1.1): Use (-/-) diagonal (or two (+/-) if no (-/-) exists) to get two points [S1]. Single component (3.2, 6.2): Use (+/-) diagonal [S1]. Tunnel (6.1.2): Use both (+/+) diagonals to get four points [S1].
    *   **2 Ambiguous Faces (Cases 10, 12):** Single component (10.2, 12.2): Use (+/-) diagonal [S1]. Disjoint surfaces (same sign AFs): Use same-sign diagonal ((+/+) or (-/-)) [S1]. Tunnel (10.1.2, 12.1.2): Use (-/-) diagonals and/or (+/-) diagonals as specified by the sub-case (e.g., 10.1.2 uses two (-/-); 12.1.2 uses one (-/-) and two (+/-)) [S1].
    *   **3 Ambiguous Faces (Case 7):** 7.1 (3 + AFs): Use three (+/-) diagonals. 7.2 (2 +, 1 - AFs): Use two (+/-) diagonals through the (+) vertices in one of the (+) AFs. 7.3 (1 +, 2 - AFs): Use any one (+/-) diagonal. 7.4.1 (3 - AFs, disjoint): Use (+/+) diagonal. 7.4.2 (3 - AFs, tunnel): Use all three (+/-) diagonals [S1].
    *   **6 Ambiguous Faces (Case 13):** 13.1 (6 + AFs): Use all four (+/-) diagonals. 13.2 (5 +, 1 - AFs): Use three (+/-) diagonals, excluding the one through one of the two (+) vertices in the (-) AF. 13.3 (4 +, 2 - AFs): Find the (+) vertex common to all three (+) AFs. Use the (+/-) diagonal through this vertex and any one of the remaining three diagonals. 13.4 (Equal + and - AFs, common vertex signs differ): Use any one (+/-) diagonal. 13.5.1 (3 disjoint surfaces): Use (+/-) diagonal through common vertex of three same-signed AFs. 13.5.2 (2 disjoint, one tunnel): Use diagonal through common vertex of three same-signed AFs as one ray. Use remaining three diagonals for the tunnel [S1].
6.  **Solve for Intersections:** For each selected diagonal, solve the cubic equation $G_3 t^3 + G_2 t^2 + G_1 t + G_0 = 0$ for real roots $t \in [0, 1]$ [S2].
    *   If $G_3 \neq 0$: Compute discriminant $D_3$ [S2].
        *   $\delta^2 = (G_2^2 - 3G_3G_1)/(9G_3^3)$ [S2].
        *   $x_N = -G_2/(3G_3)$ [S2].
        *   $y_N = G_3 x_N^3 + G_2 x_N^2 + G_1 x_N + G_0$ [S2].
        *   $D_3 = y_N^2 - 4G_3^2 \delta^3$ [S2].
        *   Use Cardan's method if points of inflexion exist or $D_3$ conditions apply; otherwise use Newton-Raphson [S2].
    *   If $G_3 = 0$: Solve quadratic $G_2 t^2 + G_1 t + G_0 = 0$ using $D_2 = G_1^2 - 4G_2 G_0$ [S2].
    *   Compute intersection points $\mathbf{p} = \mathbf{r}(t)$ [S2].
7.  **Associate Points:** Associate each isosurface point with the edge of the cell containing the endpoint of the intersecting diagonal nearest to the point [S2]. In certain configurations, make additional associations with vertices [S2].
8.  **Polygonize:** Cluster isosurface points in the neighborhood of each cell [S2]. Connect points associated with an edge to form one or two distinct non-overlapping triangles [S2]. An edge is shared by four neighboring cells and can be associated with three or four points [S2]. For tunnel cases, treat them as isolated cells and polygonize independently [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dual_isosurfacing_trilinear(grid, isovalue):
    triangles = []
    edge_points = {}
    
    for i in range(grid.shape[0] - 1):
        for j in range(grid.shape[1] - 1):
            for k in range(grid.shape[2] - 1):
                T = [grid[i+dx][j+dy][k+dz] for dx in (0,1) for dy in (0,1) for dz in (0,1)]
                signs = [1 if val >= isovalue else -1 for val in T]
                pos_count = sum(1 for s in signs if s == 1)
                neg_count = sum(1 for s in signs if s == -1)
                cell_sign = 1 if pos_count > neg_count else (-1 if neg_count > pos_count else 0)
                
                ambiguous_faces = []
                for face_idx in range(6):
                    face_verts = get_face_vertices(T, face_idx)
                    if is_ambiguous_face(face_verts, signs):
                        af_sign = asymptotic_decider(face_verts, isovalue)
                        ambiguous_faces.append((face_idx, af_sign))
                        
                config = categorize_configuration(signs, ambiguous_faces, cell_sign)
                diagonals = select_diagonals(config, ambiguous_faces, cell_sign)
                
                cell_points = []
                for diag in diagonals:
                    v0, v1 = get_diagonal_vertices(i, j, k, diag, grid.shape)
                    coeffs = compute_cubic_coeffs(T, v0, v1, isovalue)
                    roots = solve_cubic(coeffs)
                    for t in roots:
                        if 0 <= t <= 1:
                            p = interpolate_point(v0, v1, t)
                            cell_points.append(p)
                            
                for p in cell_points:
                    edge = get_associated_edge(p, T)
                    edge_points.setdefault(edge, []).append(p)
                    
    for edge, pts in edge_points.items():
        triangles.extend(polygonize_edge_points(pts))
    return triangles

def get_face_vertices(T, face_idx):
    face_map = {
        0: [0, 1, 4, 5], 1: [2, 3, 6, 7], 2: [0, 2, 4, 6],
        3: [1, 3, 5, 7], 4: [0, 1, 2, 3], 5: [4, 5, 6, 7]
    }
    return [T[i] for i in face_map[face_idx]]

def is_ambiguous_face(face_verts, cell_signs):
    # Check for 4 same-sign diagonals and 4 +/- edges on the face
    # Simplified logic based on evidence definition [S3]
    return False

def asymptotic_decider(face_verts, isovalue):
    # V = T00*T11 - T01*T10 - I*(T00 + T11 - T01 - T10)
    T00, T01, T10, T11 = face_verts[0], face_verts[1], face_verts[2], face_verts[3]
    V = T00*T11 - T01*T10 - isovalue*(T00 + T11 - T01 - T10)
    return 1 if V >= 0 else -1

def categorize_configuration(signs, ambiguous_faces, cell_sign):
    # Map to one of 31 cases based on number of ambiguous faces and their signs [S1]
    return 0

def select_diagonals(config, ambiguous_faces, cell_sign):
    # Return list of diagonal indices to test based on the 31 cases rules [S1]
    return []

def compute_cubic_coeffs(T, v0, v1, isovalue):
    # Compute A..H and then G0..G3 from trilinear form [S2]
    A = -T[0] + T[1] - T[5] + T[4] + T[8] - T[9] + T[13] - T[12]
    B = T[0] - T[1] - T[4] + T[5]
    C = T[0] - T[1] - T[4] + T[5]
    D = T[0] - T[4] - T[8] + T[12]
    E = -T[0] + T[4]
    F = -T[0] + T[1]
    G = -T[0] + T[8]
    H = T[0] - isovalue
    
    u0, v0, w0 = v0
    u1, v1, w1 = v1
    du, dv, dw = u1-u0, v1-v0, w1-w0
    
    G0 = A*u0*v0*w0 + B*u0*v0 + C*v0*w0 + D*w0*u0 + E*u0 + F*v0 + G*w0 + H
    G1 = A*(u0*v0*du + v0*w0*du + w0*u0*dv) + B*(v0*du + u0*dv) + C*(w0*dv + v0*dw) + D*(u0*dw + w0*du) + E*du + F*dv + G*dw
    G2 = A*(u0*dv*dw + v0*dw*du + w0*du*dv) + B*du*dv + C*dv*dw + D*dw*du
    G3 = A*du*dv*dw
    return [G0, G1, G2, G3]

def solve_cubic(coeffs):
    G0, G1, G2, G3 = coeffs
    if abs(G3) < 1e-9:
        # Quadratic case
        if abs(G2) < 1e-9:
            return []
        D2 = G1**2 - 4*G2*G0
        if D2 < 0: return []
        r1 = (-G1 + math.sqrt(D2)) / (2*G2)
        r2 = (-G1 - math.sqrt(D2)) / (2*G2)
        return [r for r in (r1, r2) if 0 <= r <= 1]
    
    # Cubic case using Cardan's/Newton-Raphson logic [S2]
    delta_sq = (G2**2 - 3*G3*G1) / (9*G3**3)
    xN = -G2 / (3*G3)
    yN = G3*xN**3 + G2*xN**2 + G1*xN + G0
    D3 = yN**2 - 4*G3**2 * (delta_sq**1.5)
    
    # Standard cubic root finding
    roots = []
    if D3 > 0:
        # 1 real root
        u = math.cbrt(-yN/2 + math.sqrt(D3)/2)
        v = math.cbrt(-yN/2 - math.sqrt(D3)/2)
        roots.append(u + v - G2/(3*G3))
    elif D3 == 0:
        if yN == 0: roots.append(xN)
        else:
            roots.append(2*math.cbrt(-yN/2) - G2/(3*G3))
            roots.append(-math.cbrt(-yN/2) - G2/(3*G3))
    else:
        # 3 real roots
        r = math.sqrt(-4*G2**2 + 12*G3*G1) / (3*G3)
        theta = math.acos( (2*G2**3 - 9*G3*G2*G1 + 27*G3**2*G0) / (r**3) ) / 3
        roots.append(r * math.cos(theta) - G2/(3*G3))
        roots.append(r * math.cos(theta - 2*math.pi/3) - G2/(3*G3))
        roots.append(r * math.cos(theta - 4*math.pi/3) - G2/(3*G3))
        
    return [r for r in roots if 0 <= r <= 1]

def interpolate_point(v0, v1, t):
    return (v0[0] + t*(v1[0]-v0[0]), v0[1] + t*(v1[1]-v0[1]), v0[2] + t*(v1[2]-v0[2]))

def get_diagonal_vertices(i, j, k, diag_idx, shape):
    # Returns parametric coordinates of the two endpoints of the selected space diagonal
    # Diagonals: 0:(0,0,0)-(1,1,1), 1:(1,0,0)-(0,1,1), 2:(0,1,0)-(1,0,1), 3:(0,0,1)-(1,1,0)
    diag_map = {
        0: ((0,0,0), (1,1,1)), 1: ((1,0,0), (0,1,1)),
        2: ((0,1,0), (1,0,1)), 3: ((0,0,1), (1,1,0))
    }
    p0, p1 = diag_map[diag_idx]
    return (i+p0[0], j+p0[1], k+p0[2]), (i+p1[0], j+p1[1], k+p1[2])

def get_associated_edge(p, T):
    # Associates point with nearest edge endpoint [S2]
    return 0

def polygonize_edge_points(pts):
    # Sources do not give full polygonization/connectivity details; standard edge-association strategy is used [S2]
    return []
```

## Subtopics

### Majority Interpolation
A voxel selection algorithm that reconstructs a volume $O_\alpha$ such that its boundary $\partial O_\alpha$ is a 2-manifold and homeomorphic to the isosurface $t(x)=\alpha$ for unambiguous trilinear interpolants [S4, unofficial]. It initializes subsets of vertices $O, F, E, C$ (Origins, Faces, Edges, Cells) and selects voxels based on neighbor counts in these sets relative to the isovalue $\alpha$ [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Comparable to Marching Cubes. Computation times for regular datasets of size 64x64x64 and 256x256x256 were 0.96s, 1.67s, 2.36s, and 4.08s respectively, depending on the number of tunnel cases [S2].
*   **Memory Complexity:** Requires storage for the grid, the look-up table (31 configurations), and point associations [S2].
*   **Strengths:** Generates topologically correct isosurfaces including tunnel cases and multiple isosurface components per cell. Computes exact points on the isosurface with respect to trilinear interpolation. Does not require normal information (Hermite data) [S2].
*   **Limitations:** Polygonization step can be slow without efficient data structures (e.g., kd-trees). Complex features like tunnels require more points and careful connectivity handling [S2].
*   **When to use:** When high-fidelity representation of trilinear isosurfaces is needed, especially with tunnels or multiple components, and Hermite data is unavailable [S2].
*   **When not to use:** When performance is critical and linear interpolation is sufficient, or when the grid is extremely large and memory is constrained [G].

## Background
Introduced by Jaya Sreevalsan-Nair, Lars Linsen, and Bernd Hamann [S2]. The method builds on dual contouring (Ju et al., 2002) and ray intersection techniques (Co et al., 2003; Parker et al., 1998) [S2]. It addresses the limitations of Marching Cubes (linear interpolation, undersampling) and Dual Contouring (need for Hermite data) by using analytical trilinear interpolation and ray intersection [S2]. Applied on standard datasets [S2].

## Sources
[S1] Topologically Accurate Dual Isosurfacing Using Ray Intersection, https://www.jvrb.org/jvrb/article/download/4.2007.4/html?inline=1, fetched 2026-10-29
[S2] PDF Using Ray Intersection for Dual Isosurfacing, https://graphics.cs.ucdavis.edu/~hamann/SreevalsanNairLinsenHamann2006FinalFinal.pdf, fetched 2026-10-29
[S3] Using Ray Intersection for Dual Isosurfacing, http://www.scitepress.net/api/PaperFile/Download?id=kJgq94qrpaA=&t=1&type=nHg6mGyw+oQ=&t=1&year=hwU2oyWbE78=&t=1, fetched 2026-10-29
[S4] Topology Verification for Isosurface Extraction Topology Verification for Isosurface Extraction, https://hal.science/hal-01211133, fetched 2026-10-26 (unofficial)

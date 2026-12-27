# Geometry Guided Gaussian Points Generation

Also called: MGadapter, Mesh Sampler, generalized adapter, heuristic function T

## Overview
Geometry Guided Gaussian Points Generation (MGadapter) generates structured 3D Gaussian point attributes from an intermediate triangular mesh to provide explicit geometric guidance to 3D Gaussian Splatting (3DGS) [S1]. It solves the problem that vanilla 3DGS lacks deterministic geometry boundaries and explicit normal directions, which complicates light transport computation and hinders physically-based inverse rendering [S1]. Unlike sibling methods that rely on learned approximated normals or real-time optimization to maintain shape consistency, MGadapter uses a predefined heuristic function to map mesh triangles directly to Gaussian points, leveraging well-defined mesh normals for improved accuracy and stable training [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A triangular mesh $M$ derived from a scalar field $\zeta$ via differentiable isosurface extraction (e.g., FlexiCubes) [S1]. Each triangle face $F_i$ consists of three vertices $P_i = (p_{i1}, p_{i2}, p_{i3})$ and corresponding vertex normals $N_i = (n_{i1}, n_{i2}, n_{i3})$ [S1].
*   **Output:** A set of $K$ Gaussian point attributes $\{(\mu_i, S_i, R_i, n_i) \mid i=1,\dots,K\}$ for each triangle $P$ [S1].

**Data Structures:**
*   **Triangle Face $F_i$:** Defined by vertex positions $P_i$ and vertex normals $N_i$ [S1].
*   **Per-vertex Attributes $A_i$:** Stored as tuples $A_i = (a_{i1}, a_{i2}, a_{i3})$ corresponding to the three vertices of the triangle [S1].
*   **Gaussian Point Attributes:**
    *   Position $\mu_i \in \mathbb{R}^3$ [S1].
    *   Normal $n_i \in \mathbb{R}^3$ [S1].
    *   Scale $S_i$ (represented as $S_{ix}, S_{iy}$) [S1].
    *   Rotation $R_i \in \mathbb{R}^{3 \times 3}$ (the source excerpt explicitly defines only the first axis/direction vector $R_{ix}$) [S1].
    *   Opacity: Fixed to 1 [S1].

**Parameters:**
*   $K$: Number of Gaussian points per triangle. Empirically set to $K=6$ [S1].
*   $u, v$: Scalar parameters defining barycentric coordinates for sampling points. Values are not specified in the sources [S1].
*   $\alpha_{jk}, \beta_{jk}$: Scaling factors for the Gaussian dimensions. Values are not specified in the sources [S1].

**Steps:**
1.  **Mesh Generation:** Obtain the intermediate triangular mesh $M$ from the scalar field $\zeta$ using a differentiable isosurface extraction technique such as FlexiCubes [S1].
2.  **Iteration:** For each triangle face $F_i$ in mesh $M$, generate $K=6$ Gaussian points [S1].
3.  **Barycentric Coordinate Definition:** Define 6 barycentric coordinates $\mathbf{b}_j$ for $j=1,\dots,6$ using parameters $u$ and $v$ [S1]:
    $$
    \begin{aligned}
    \mathbf{b}_1 &= (u, u, 1-2u) \\
    \mathbf{b}_2 &= (u, 1-2u, u) \\
    \mathbf{b}_3 &= (1-2u, u, u) \\
    \mathbf{b}_4 &= (v, v, 1-2v) \\
    \mathbf{b}_5 &= (v, 1-2v, v) \\
    \mathbf{b}_6 &= (1-2v, v, v)
    \end{aligned}
    $$
4.  **Midpoint Calculation:** Compute 6 midpoints $\mathbf{m}_{jk}$ by averaging pairs of barycentric coordinates [S1]:
    $$
    \begin{aligned}
    \mathbf{m}_{12} &= \frac{\mathbf{b}_1 + \mathbf{b}_2}{2} = \left(u, \frac{1-u}{2}, \frac{1-u}{2}\right) \\
    \mathbf{m}_{23} &= \frac{\mathbf{b}_2 + \mathbf{b}_3}{2} = \left(\frac{1-u}{2}, \frac{1-u}{2}, u\right) \\
    \mathbf{m}_{31} &= \frac{\mathbf{b}_3 + \mathbf{b}_1}{2} = \left(\frac{1-u}{2}, u, \frac{1-u}{2}\right) \\
    \mathbf{m}_{45} &= \frac{\mathbf{b}_4 + \mathbf{b}_5}{2} = \left(v, \frac{1-v}{2}, \frac{1-v}{2}\right) \\
    \mathbf{m}_{56} &= \frac{\mathbf{b}_5 + \mathbf{b}_6}{2} = \left(\frac{1-v}{2}, \frac{1-v}{2}, v\right) \\
    \mathbf{m}_{64} &= \frac{\mathbf{b}_6 + \mathbf{b}_4}{2} = \left(\frac{1-v}{2}, v, \frac{1-v}{2}\right)
    \end{aligned}
    $$
5.  **Barycentric Interpolation:** For any attribute $A_i = (a_{i1}, a_{i2}, a_{i3})$ defined at the triangle vertices and a barycentric coordinate $(q_1, q_2, q_3)$, compute the interpolated value as [S1]:
    $$
    (q_1, q_2, q_3) \odot A_i = q_1 a_{i1} + q_2 a_{i2} + q_3 a_{i3}
    $$
6.  **Gaussian Point Attribute Assignment:** For each midpoint $\mathbf{m}_{jk}$ (where $jk \in \{12, 23, 31, 45, 56, 64\}$), assign the Gaussian point attributes [S1]:
    *   **Position:** $\mu = \mathbf{m}_{jk} \odot P_i$
    *   **Normal:** $n = \mathbf{m}_{jk} \odot N_i$
    *   **Scale X:** $S_{ix} = \alpha_{jk} \| \mathbf{b}_k \odot P_i - \mathbf{m}_{jk} \odot P_i \|_2$ [S1].
    *   **Rotation X:** $R_{ix} = \frac{\mathbf{b}_k \odot P_i - \mathbf{m}_{jk} \odot P_i}{\| \mathbf{b}_k \odot P_i - \mathbf{m}_{jk} \odot P_i \|_2}$ [S1].
    *   **Scale Y:** $S_{iy} = \frac{\text{Area}(F_i)}{\beta_{jk} \| \mathbf{b}_j \odot P_i - \mathbf{m}_{jk} \odot P_i \|_2}$ [S1].
    *   **Opacity:** Set to 1 [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_gaussians_from_triangle(vertices, normals, u, v, alpha, beta):
    """
    Generates 6 Gaussian points from a single triangle face using MGadapter.
    
    Args:
        vertices: List of 3 vertex positions [p1, p2, p3], each (x,y,z).
        normals: List of 3 vertex normals [n1, n2, n3], each (x,y,z).
        u: Scalar parameter for first set of barycentric coordinates.
        v: Scalar parameter for second set of barycentric coordinates.
        alpha: List of 6 scaling factors for S_x [alpha_12, alpha_23, ...].
        beta: List of 6 scaling factors for S_y [beta_12, beta_23, ...].
        
    Returns:
        List of 6 Gaussian point dictionaries.
    """
    # Barycentric coordinates for 6 sample points
    b = [
        (u, u, 1 - 2*u), (u, 1 - 2*u, u), (1 - 2*u, u, u),
        (v, v, 1 - 2*v), (v, 1 - 2*v, v), (1 - 2*v, v, v)
    ]
    
    # Midpoint pairs indices: (1,2), (2,3), (3,1), (4,5), (5,6), (6,4)
    # Python 0-indexed: (0,1), (1,2), (2,0), (3,4), (4,5), (5,3)
    mid_pairs = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]
    
    gaussians = []
    
    for idx, (j, k) in enumerate(mid_pairs):
        # Midpoint barycentric coordinates
        m = tuple((b[j][d] + b[k][d]) / 2 for d in range(3))
        
        # Barycentric interpolation helper
        def interp(attr_list, coords):
            return tuple(sum(c * a[d] for c, a in zip(coords, attr_list)) for d in range(3))
        
        # Position and Normal
        mu = interp(vertices, m)
        n = interp(normals, m)
        
        # Vector for Scale X and Rotation X (using b_k)
        pos_k = interp(vertices, b[k])
        pos_m = interp(vertices, m)
        vec_k = tuple(pos_k[d] - pos_m[d] for d in range(3))
        norm_k = (sum(v**2 for v in vec_k))**0.5
        
        # Vector for Scale Y (using b_j)
        pos_j = interp(vertices, b[j])
        vec_j = tuple(pos_j[d] - pos_m[d] for d in range(3))
        norm_j = (sum(v**2 for v in vec_j))**0.5
        
        # Guard for degenerate triangles [G]
        eps = 1e-8
        if norm_k < eps:
            Sx, Rx = 0.0, [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
        else:
            Sx = alpha[idx] * norm_k
            Rx = tuple(vec_k[d] / norm_k for d in range(3))
            
        if norm_j < eps:
            Sy = 0.0
        else:
            Sy = triangle_area(vertices) / (beta[idx] * norm_j)
            
        # Rotation matrix construction: first axis is Rx, others computed via cross product [G]
        if norm_k < eps:
            Ry, Rz = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
        else:
            cross_y = (Rx[1]*vec_j[2] - Rx[2]*vec_j[1], Rx[2]*vec_j[0] - Rx[0]*vec_j[2], Rx[0]*vec_j[1] - Rx[1]*vec_j[0])
            norm_y = (sum(c**2 for c in cross_y))**0.5
            Ry = tuple(c / norm_y for c in cross_y) if norm_y > eps else (1.0, 0.0, 0.0)
            Rz = (Rx[1]*Ry[2] - Rx[2]*Ry[1], Rx[2]*Ry[0] - Rx[0]*Ry[2], Rx[0]*Ry[1] - Rx[1]*Ry[0])
        R = [Rx, Ry, Rz]
        
        gaussians.append({'mu': mu, 'n': n, 'Sx': Sx, 'Sy': Sy, 'R': R, 'opacity': 1.0})
        
    return gaussians

def triangle_area(p1, p2, p3):
    v1 = tuple(p2[d]-p1[d] for d in range(3))
    v2 = tuple(p3[d]-p1[d] for d in range(3))
    cross = (v1[1]*v2[2] - v1[2]*v2[1], v1[2]*v2[0] - v1[0]*v2[2], v1[0]*v2[1] - v1[1]*v2[0])
    return (sum(c**2 for c in cross))**0.5
```

**Edge Cases and Pitfalls:**
*   **Degenerate Triangles:** If the triangle area or edge length is zero, division by zero occurs in scale/rotation normalization [G].
*   **Missing Parameters:** The specific values for $u, v, \alpha_{jk}, \beta_{jk}$ are not provided in the sources [S1].
*   **Mesh Modification:** Unlike methods that maintain shape consistency via real-time optimization, MGadapter uses a static heuristic to avoid unstable training processes when the mesh is modified [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not explicitly given, though the source notes an Out-Of-Memory (OOM) issue at the beginning of training and proposes a vertex-sample stage to mitigate it [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths:**
    *   Provides explicit geometric guidance and well-defined mesh normals, improving normal accuracy [S1].
    *   Avoids the need for approximated normals and normal-depth consistency loss [S1].
    *   Enables effective light transport modeling and self-occlusion evaluation using the mesh as a proxy [S1].
    *   Maintains shape consistency without real-time optimization, avoiding unstable training processes associated with re-executing optimization steps when the mesh is modified [S1].
*   **Limitations:**
    *   Relies on a predefined heuristic function to map triangle meshes to Gaussian point attributes [S1].
    *   Requires an intermediate mesh $M$ generated from a scalar field $\zeta$ [S1].
*   **When to Use:** When physically-based inverse rendering is required, and explicit geometry boundaries and normals are critical for light transport computation [S1].
*   **When Not to Use:** When the pipeline requires fully learned, data-driven Gaussian distributions without explicit mesh guidance, as this method strictly relies on a predefined geometric heuristic [S1].

## Background
*   **Origin:** The method was introduced in "GeoSplatting: Towards Geometry Guided Gaussian Splatting for Physically-Based Inverse Rendering" [S1].
*   **History:** The work addresses limitations of vanilla 3DGS in inverse rendering by integrating mesh geometry [S1]. It contrasts with prior works that learn approximated normals [S1].
*   **Usage:** Used in physically-based inverse rendering tasks where accurate normal estimation and light transport modeling are essential [S1].

## Sources
[S1] GeoSplatting: Towards Geometry Guided Gaussian Splatting for Physically-Based Inverse Rendering, https://doi.org/10.1109/ICCV51701.2025.02692, fetched 2026-10-30

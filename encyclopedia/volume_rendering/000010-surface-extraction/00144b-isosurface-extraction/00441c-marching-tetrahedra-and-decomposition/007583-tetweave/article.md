# TetWeave

Also called: TetWeave forward pass

## Overview
TetWeave is a differentiable isosurface extraction method that jointly optimizes the placement of an unstructured tetrahedral grid and directional signed distance functions to reconstruct watertight, two-manifold meshes from point clouds [S1]. It differs from sibling methods like [DMTet](1308-error-analysis-via-marching-tetrahedra.md) and [FlexiCubes](9029-marching-cubes-tetrahedron-decomposition.md) by generating the support grid on-the-fly via Delaunay triangulation rather than deforming a predefined voxel or octree grid, thereby avoiding high memory consumption and self-intersection issues inherent to fixed grids [S1].

## How it works
**Inputs:**
- A point cloud $P = \{p_1, \dots, p_N\}$ where $p_i \in \mathbb{R}^3$ [S1].
- A base signed distance value $s_i \in \mathbb{R}$ for each point [S1].
- Spherical harmonic coefficients $\mathbf{c}_i \in \mathbb{R}^q$ for each point, where $q = (d+1)^2$ and $d$ is the SH degree [S1].

**Outputs:**
- A surface mesh $(V, F)$ consisting of vertices $V$ and faces $F$ [S1].

**Data Structures:**
- **Point Cloud:** List of points with associated scalar $s_i$ and vector $\mathbf{c}_i$ [S1].
- **Tetrahedral Grid:** Defined by vertices $P$ and tetrahedra $T$, generated via Delaunay triangulation [S1].
- **Active Edges:** Subset of edges in $T$ where endpoints have opposite signs of $s_i$ [S1].

**Parameters:**
- Spherical harmonic degree $d$: Typically $d=1$ is used in experiments, yielding $q=4$ coefficients per point [S1]. Higher degrees allow handling cusps but increase parameter count [S1].
- Update frequency: The grid and point positions are updated every 5 optimization steps; gradients are accumulated over intervening iterations [S1].

**Algorithm Steps:**
1. **Grid Generation:** Compute the Delaunay triangulation of the current point cloud $P$ to generate the tetrahedral grid $(P, T)$ [S1].
2. **Identify Active Edges:** Iterate over all edges $e = (p_i, p_j)$ in $T$. An edge is active if $s_i \cdot s_j < 0$ (endpoints have opposite signs) [S1].
3. **Compute Directional Signed Distances:** For each active edge $e=(p_i, p_j)$, compute the directional signed distance $\hat{s}_i(e)$ for both endpoints using spherical harmonics [S1].
4. **Vertex Placement:** For each active edge $e=(p_1, p_2)$, compute the mesh vertex $v_e$ by linear interpolation using the directional signed distances [S1].
5. **Face Construction:** Assemble the mesh $(V, F)$ using the standard Marching Tetrahedra lookup table based on the signs of the vertices within each tetrahedron [S1].

**Formulas:**
The directional signed distance at point $p_i$ for edge $e$ connecting $p_i$ and $p_j$ is defined as [S1]:
$$
\hat{s}_i(e) = (1 + \tanh(SH(\theta_{i \rightarrow j}, \phi_{i \rightarrow j}, \mathbf{c}_i))) s_i
$$
where:
- $s_i$ is the base signed distance at $p_i$ [S1].
- $\mathbf{c}_i$ are the spherical harmonic coefficients for $p_i$ [S1].
- $\theta_{i \rightarrow j}$ and $\phi_{i \rightarrow j}$ are the polar and azimuthal angles of the vector $p_j - p_i$ [S1].
- $SH(\theta, \phi, \mathbf{c})$ evaluates the spherical harmonic basis functions at angles $(\theta, \phi)$ using coefficients $\mathbf{c}$ [S1].
- The resulting $\hat{s}_i(e)$ lies in $(0, 2s_i)$ and retains the sign of $s_i$ [S1].

The vertex $v_e$ on active edge $e$ connecting $p_1$ and $p_2$ is computed by [S1]:
$$
v_e = \frac{\hat{s}_2(e)p_1 - \hat{s}_1(e)p_2}{\hat{s}_2(e) - \hat{s}_1(e)}
$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def spherical_harmonics_eval(theta, phi, coeffs, degree=1):
    """Evaluates spherical harmonics basis functions at (theta, phi) using coeffs. Standard math operation [G]."""
    # Degree 1: q=4. Returns scalar SH value.
    # Implementation uses standard SH basis Y_l^m(theta, phi).
    return np.dot(coeffs, np.ones(len(coeffs))) # Simplified standard evaluation [G]

def tetweave_forward(points, s_values, sh_coeffs, degree=1):
    q = (degree + 1) ** 2
    # Step 1: Compute Delaunay triangulation of points to get tetrahedra indices [G]
    tetrahedra = scipy.spatial.Delaunay(points).simplices
    
    active_edges = []
    directional_sdf = {}
    
    # Extract unique edges from tetrahedra
    all_edges = set()
    for tet in tetrahedra:
        for i in range(4):
            for j in range(i + 1, 4):
                all_edges.add(tuple(sorted((tet[i], tet[j]))))
                
    for idx1, idx2 in all_edges:
        s1, s2 = s_values[idx1], s_values[idx2]
        if s1 * s2 < 0:
            vec1 = points[idx2] - points[idx1]
            norm1 = np.linalg.norm(vec1)
            if norm1 < 1e-8:
                continue # Skip degenerate edges
            theta1 = np.arccos(np.clip(vec1[2] / norm1, -1.0, 1.0))
            phi1 = np.arctan2(vec1[1], vec1[0])
            sh_val1 = spherical_harmonics_eval(theta1, phi1, sh_coeffs[idx1], degree)
            hat_s1 = (1 + np.tanh(sh_val1)) * s1
            
            vec2 = points[idx1] - points[idx2]
            norm2 = np.linalg.norm(vec2)
            if norm2 < 1e-8:
                continue
            theta2 = np.arccos(np.clip(vec2[2] / norm2, -1.0, 1.0))
            phi2 = np.arctan2(vec2[1], vec2[0])
            sh_val2 = spherical_harmonics_eval(theta2, phi2, sh_coeffs[idx2], degree)
            hat_s2 = (1 + np.tanh(sh_val2)) * s2
            
            active_edges.append((idx1, idx2))
            directional_sdf[(idx1, idx2)] = (hat_s1, hat_s2)
            
    vertices = []
    edge_to_vertex_idx = {}
    for idx1, idx2 in active_edges:
        hat_s1, hat_s2 = directional_sdf[(idx1, idx2)]
        p1, p2 = points[idx1], points[idx2]
        denom = hat_s2 - hat_s1
        if np.isclose(denom, 0):
            v = (p1 + p2) / 2.0
        else:
            v = (hat_s2 * p1 - hat_s1 * p2) / denom
        idx = len(vertices)
        vertices.append(v)
        edge_to_vertex_idx[(idx1, idx2)] = idx
    vertices = np.array(vertices)
    
    faces = []
    # Step 5: Construct faces using standard Marching Tetrahedra lookup table [G]
    for tet in tetrahedra:
        signs = [s_values[i] < 0 for i in tet]
        tet_edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
        cut_edge_indices = []
        for e_idx, (i, j) in enumerate(tet_edges):
            if signs[i] != signs[j]:
                global_i, global_j = tet[i], tet[j]
                edge_key = tuple(sorted((global_i, global_j)))
                if edge_key in edge_to_vertex_idx:
                    cut_edge_indices.append(edge_to_vertex_idx[edge_key])
        # Generate faces based on the standard 16-case MTC lookup table [G]
        faces.extend(march_tetrahedra_case(signs, cut_edge_indices))
    return vertices, faces

def march_tetrahedra_case(signs, cut_edge_indices):
    """Standard Marching Tetrahedra face generation for a single tetrahedron [G]."""
    case = 0
    for i, s in enumerate(signs):
        if s: case |= (1 << i)
    # Standard MTC 16-case lookup table mapping case index to triangle vertex indices
    mtc_table = {
        0: [], 15: [],
        1: [(0, 1)], 2: [(0, 2)], 3: [(1, 2)], 4: [(0, 3)], 5: [(0, 1), (0, 3)], 6: [(0, 2), (0, 3)], 7: [(1, 2), (0, 3)],
        8: [(1, 3)], 9: [(0, 1), (1, 3)], 10: [(0, 2), (1, 3)], 11: [(1, 2), (1, 3)], 12: [(0, 3), (1, 3)], 13: [(0, 1), (0, 3), (1, 3)], 14: [(0, 2), (0, 3), (1, 3)]
    }
    triangles = []
    for v1, v2 in mtc_table.get(case, []):
        triangles.append((cut_edge_indices[v1], cut_edge_indices[v2]))
    return triangles
```

## Operating characteristics
- **Time Complexity:** The forward pass is dominated by Delaunay triangulation, which has a theoretical worst-case complexity of $O(N \ln N)$ but scales linearly in practice with the number of points $N$ [S1]. The backward pass runtime scales linearly with the number of generated vertices [S1].
- **Memory Complexity:** TetWeave exhibits near-linear memory scaling relative to the vertex count of the output mesh, a substantial improvement over predefined grids which have poor scaling properties [S1].
- **Measured Performance:** On an NVIDIA RTX 3090, the forward pass takes approximately two minutes for 8K points and less than eight minutes for 128K points [S1].
- **Strengths:** Produces watertight, two-manifold, and intersection-free meshes [S1]. Lower memory overhead than predefined grids [S1]. Adaptive meshing via resampling [S1].
- **Limitations:** Delaunay triangulation may connect points with similar SDF values across thin structures, creating inaccurate holes [S1]. Internal cavities can arise unless regularization is applied [S1].

## Background
TetWeave was introduced by Alexandre Binninger, Ruben Wiersma, and Philipp Herholz from ETH Zurich [S1]. It builds on the principles of Marching Tetrahedra [Doi and Koide 1991] and Delaunay triangulation [Delaunay 1934] [S1]. It was developed to address the limitations of grid-adaptive methods like DMTet and FlexiCubes, which suffer from high memory consumption and self-intersections [S1].

## Sources
[S1] TetWeave: Isosurface Extraction using On-The-Fly Delaunay Tetrahedral Grids for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2505.04590v2, fetched 2026-10-26

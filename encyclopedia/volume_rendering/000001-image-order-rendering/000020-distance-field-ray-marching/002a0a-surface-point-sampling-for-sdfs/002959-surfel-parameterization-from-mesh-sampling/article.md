# Surfel Parameterization from Mesh Sampling

Also called: Point Cloud Surfel Estimation, Surfel Parameterization

## Overview
Surfel parameterization from mesh sampling is a method to estimate surfel parameters (tangent vectors and scales) for a point cloud sampled from a triangle mesh, where point positions and face normals are obtained directly from sampling, and remaining parameters are estimated from the local neighborhood structure [S1, unofficial]. It builds on [Surface Point Sampling for SDFs](2708-surface-point-sampling-for-sdfs.md) by providing the geometric primitives (tangents and scales) necessary for splatting or kernel-based rendering [G]. It differs from [Near-Surface Point Sampling](2910-near-surface-point-sampling.md) and [SDF-guided Sampling](7324-sdf-guided-sampling.md) by focusing on the parameterization of existing samples rather than the generation of new samples, and from [Bidirectional Projective Sampling](8824-bidirectional-projective-sampling.md) by relying on local neighborhood statistics rather than ray-casting geometry [G].

## How it works
**Inputs:** A triangle mesh.
**Outputs:** A point cloud where each point carries position, face normal, tangent vectors, and scale parameters [S1, unofficial].

The method proceeds in two main phases: sampling and parameter estimation [S1, unofficial].

### Phase 1: Sampling
Point positions and face normals are obtained directly from the mesh sampling procedure [S1, unofficial]. This step is assumed to be completed by the parent method [Surface Point Sampling for SDFs](2708-surface-point-sampling-for-sdfs.md) [G].

### Phase 2: Parameter Estimation
The remaining surfel parameters—tangent vectors and scales—are estimated from the local neighborhood structure of the sampled point cloud using one of two strategies: isotropic scaling or anisotropic scaling [S1, unofficial].

#### Strategy 1: Isotropic Scaling
This strategy is computationally efficient but may produce minor visual artifacts at sharp geometric edges [S1, unofficial].

1. **Tangent Vector Construction:** Construct tangent vectors from the sampled normal direction using a standard orthonormal frame construction [S1, unofficial].
2. **Scale Estimation:** Set the tangent scale isotropically to the mean distance to orientation-aware nearest neighbors [S1, unofficial]. This mechanism shares the same spatial acceleration structure used during optimization initialization and in the splitting criterion [S1, unofficial].

#### Strategy 2: Anisotropic Scaling
This strategy eliminates edge artifacts observed with isotropic kernels but incurs higher computational overhead and memory consumption due to eigendecomposition [S1, unofficial].

1. **Neighbor Selection:** Identify neighboring points that share a compatible normal orientation with the sample point [S1, unofficial].
2. **Projection:** Project the compatible neighboring points onto the tangent plane defined by the sample normal [S1, unofficial].
3. **PCA:** Perform a 2D principal component analysis (PCA) on the projected coordinates [S1, unofficial].
4. **Tangent Definition:** Use the eigenvectors of the resulting $2 \times 2$ covariance matrix to define the tangent directions [S1, unofficial].
5. **Scale Definition:** Use the corresponding eigenvalues to determine anisotropic scales that adapt the kernel shape to the local point distribution [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_isotropic_tangents(normal, mean_neighbor_dist):
    """Construct an orthonormal tangent frame and isotropic scale [S1, unofficial]."""
    n = normal / np.linalg.norm(normal)
    # Standard orthonormal frame construction
    if abs(n[2]) < 0.9:
        basis = np.array([0.0, 0.0, 1.0])
    else:
        basis = np.array([1.0, 0.0, 0.0])
    t1 = np.cross(basis, n)
    t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(n, t1)
    return t1, t2, mean_neighbor_dist

def compute_anisotropic_tangents(normal, neighbors):
    """Estimate tangents and scales using 2D PCA on projected neighbors [S1, unofficial]."""
    n = normal / np.linalg.norm(normal)
    # Project neighbors onto the tangent plane
    projections = neighbors - np.dot(neighbors, n)[:, np.newaxis] * n
    # Construct local 2D basis from n
    if abs(n[2]) < 0.9:
        basis_u = np.array([0.0, 0.0, 1.0])
    else:
        basis_u = np.array([1.0, 0.0, 0.0])
    t1_basis = np.cross(basis_u, n)
    t1_basis = t1_basis / np.linalg.norm(t1_basis)
    t2_basis = np.cross(n, t1_basis)
    # Project 3D vectors onto 2D basis
    coords_u = np.dot(projections, t1_basis)
    coords_v = np.dot(projections, t2_basis)
    coords = np.vstack((coords_u, coords_v)).T
    # 2D PCA
    cov = np.cov(coords, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Eigenvectors are columns; eigenvalues are sorted ascending
    # Map 2D eigenvectors back to 3D tangent space
    t1_final = eigenvectors[0, 1] * t1_basis + eigenvectors[1, 1] * t2_basis
    t2_final = eigenvectors[0, 0] * t1_basis + eigenvectors[1, 0] * t2_basis
    t1_final = t1_final / np.linalg.norm(t1_final)
    t2_final = t2_final / np.linalg.norm(t2_final)
    # Scales from eigenvalues
    s1 = eigenvalues[1]
    s2 = eigenvalues[0]
    return t1_final, t2_final, s1, s2

def surfel_parameterization(point_cloud, neighbor_data, use_anisotropic=True):
    """
    Main procedure to estimate surfel parameters [S1, unofficial].
    point_cloud: list of dicts with 'pos', 'normal', 'id'
    neighbor_data: list of arrays of compatible neighbor positions
    use_anisotropic: bool, defaults to True for quality [S1, unofficial]
    """
    surfels = []
    for pt in point_cloud:
        normal = pt['normal']
        neighbors = neighbor_data[pt['id']]
        if len(neighbors) == 0 or not use_anisotropic:
            # Fallback or isotropic strategy
            mean_dist = np.mean(np.linalg.norm(neighbors - pt['pos'], axis=1)) if len(neighbors) > 0 else 0.0
            t1, t2, s1 = compute_isotropic_tangents(normal, mean_dist)
            s2 = s1
        else:
            t1, t2, s1, s2 = compute_anisotropic_tangents(normal, neighbors)
        surfels.append({
            'pos': pt['pos'],
            'normal': normal,
            't1': t1,
            't2': t2,
            's1': s1,
            's2': s2
        })
    return surfels
```

### Parameters and Edge Cases
*   **Strategy Selection:** The anisotropic variant is used for quality; the isotropic variant is available as a drop-in replacement when performance is critical [S1, unofficial].
*   **Sharp Edges:** Isotropic scaling can produce minor visual artifacts at sharp geometric edges where an isotropic kernel does not conform well to the local surface curvature [S1, unofficial].
*   **Computational Cost:** Anisotropic scaling has higher computational overhead and memory consumption due to the eigendecomposition [S1, unofficial].
*   **Neighbor Search:** The isotropic scale estimation shares the same spatial acceleration structure used during optimization initialization and in the splitting criterion [S1, unofficial].

## Subtopics

### Local Differential Geometry Computation
A method to compute curvatures and local coordinate systems for a visible oriented point $(p, v)$ using the Directed Distance Field (DDF) $d(p, v)$ [S2]. It constructs a local coordinate system at $q = p + d(p, v)v$ by choosing two tangent vectors $t_x, t_y \in T_q(S)$ such that $\|t_\alpha\|_2 = 1$ and $t_x^T t_y = 0$, typically by sampling Gaussian vectors and extracting an orthogonal tangent basis [S2]. It reparameterizes the surface near $q_0$ via $S(x, y) = q_0 + x t_x + y t_y + f_S(x, y)n_0$ [S2]. The first-order derivatives are $\partial_i S|_{u=0} = t_i + (\nabla_p d(p, v_0) t_i) v_0$ [S2]. The metric tensor is theoretically $g_{ij} = \delta_{ij}$, and curvatures are computed via the shape tensor $\Pi_{ij} = (t_j^T H_p[d] t_i) n_0^T v_0$ [S2]. Gaussian curvature $C_K = \det(\Pi) / \det(g)$ and mean curvature $C_H = \text{tr}(\Pi g^{-1})$ are computed using only $d(p, v)$ and its derivatives [S2].

### Gaussian Surfel Geometry Parametrization
A Gaussian surfel is a discrete primitive used to parametrize a stochastic geometry field, defined by a central point, principal tangential directions, and scaling factors, forming an unnormalized 2D Gaussian kernel [S3]. The normal $n_i$ is derived as the cross product of the two principal tangential directions: $n_i = t_i^u \times t_i^v$ [S3]. The local tangent plane space is $P_i(u, v) = p_i + s_i^v t_i^u + s_i^u t_i^v$ [S3]. The unnormalized 2D Gaussian kernel is $\tilde{G}_i(u, v) = \frac{1}{2 S_i^u S_i^v} \exp\left(-\frac{1}{2}(u^2 + v^2)\right)$ [S3].

## Operating characteristics
*   **Time Complexity:** Isotropic scaling is computationally efficient [S1, unofficial]. Anisotropic scaling has higher computational overhead due to the eigendecomposition of the $2 \times 2$ covariance matrix [S1, unofficial].
*   **Memory Complexity:** Anisotropic scaling has higher memory consumption due to the eigendecomposition [S1, unofficial].
*   **Quality:** Anisotropic scaling eliminates edge artifacts observed with isotropic kernels [S1, unofficial].
*   **Use Cases:** Use anisotropic scaling for quality-critical applications [S1, unofficial]. Use isotropic scaling when performance is critical [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] 3DSS: 3D Surface Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2605.05876, fetched 2026-10-26 (unofficial)
[S2] Probabilistic Directed Distance Fields for Ray-Based Shape Representations, https://doi.org/10.1109/tpami.2025.3594225, fetched 2026-10-29
[S3] Differentiable Light Transport with Gaussian Surfels via Adapted Radiosity for Efficient Relighting and Geometry Reconstruction, https://doi.org/10.1145/3763305, fetched 2026-10-27

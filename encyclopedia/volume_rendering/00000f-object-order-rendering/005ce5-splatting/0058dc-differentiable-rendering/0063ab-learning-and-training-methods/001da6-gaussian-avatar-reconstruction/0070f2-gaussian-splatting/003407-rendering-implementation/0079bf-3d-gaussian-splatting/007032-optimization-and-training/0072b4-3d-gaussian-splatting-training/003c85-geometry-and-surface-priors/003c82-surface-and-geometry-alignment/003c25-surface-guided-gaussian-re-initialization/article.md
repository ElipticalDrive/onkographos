# Surface-guided Gaussian Re-initialization

Also called: GVA

## Overview
Surface-guided Gaussian Re-initialization (GVA) is a training strategy for 3D Gaussian Splatting that resolves the unbalanced aggregation of Gaussians caused by densification and splitting operations [S1][S2, unofficial]. It uses a surface-guided reinitialization strategy to make the trained Gaussians better fit the input monocular video [S1][S2, unofficial].

## How it works
**Inputs:** Not given in the sources. [G]
**Outputs:** Not given in the sources. [G]
**Data Structures:** Not given in the sources. [G]

**Steps:**
1. **Surface Projection:** Determine the position of each Gaussian using the barycentric point on the canonical surface mesh and a displacement along the surface normal direction [S1][S2, unofficial].
2. **Re-initialization:** Update the Gaussian position to lie on the surface, resolving the unbalanced aggregation caused by densification and splitting operations [S1][S2, unofficial].
3. **Normal Alignment:** Align the Gaussian orientation with the surface normal at the projected point. The Gaussian normal is derived from the principal axis of its covariance matrix (the eigenvector corresponding to the smallest eigenvalue) [G]. The surface normal is interpolated from the mesh vertex normals using the barycentric coordinates [G].

**Formulas:**
The re-initialized position is computed as:
$$ \mathbf{c}_i' = \mathbf{p}_{bary} + d_i \mathbf{n}_{surf} $$
where $\mathbf{p}_{bary}$ is the barycentric point on the mesh triangle, $d_i$ is the displacement along the normal, and $\mathbf{n}_{surf}$ is the interpolated surface normal [G].

**Parameters:** Not given in the sources. [G]
**Edge Cases:** Not given in the sources. [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def reinitialize_gaussians(gaussians, mesh):
    """
    Re-initialize Gaussians to lie on the surface mesh.
    gaussians: list of dicts with 'position' (3,), 'covariance' (3,3)
    mesh: dict with 'vertices' (N,3), 'faces' (M,3), 'vertex_normals' (N,3)
    """
    for i in range(len(gaussians)):
        pos = gaussians[i]['position']
        
        # 1. Find closest triangle and barycentric coordinates [G]
        tri_idx, u, v = _closest_point_on_triangle(pos, mesh['vertices'], mesh['faces'])
        v0, v1, v2 = mesh['vertices'][mesh['faces'][tri_idx]]
        
        # 2. Calculate barycentric point on surface
        p_bary = v0 + u * (v1 - v0) + v * (v2 - v0)
        
        # 3. Interpolate surface normal
        n0, n1, n2 = mesh['vertex_normals'][mesh['faces'][tri_idx]]
        n_surf = n0 + u * (n1 - n0) + v * (n2 - n0) # Fixed bug: was n2 - v0
        n_surf = n_surf / np.linalg.norm(n_surf)
        
        # 4. Displace along normal (displacement d_i calculation not given in sources) [G]
        d_i = 0.0
        gaussians[i]['position'] = p_bary + d_i * n_surf
        
        # 5. Align Gaussian covariance with surface normal
        eigenvalues, eigenvectors = np.linalg.eigh(gaussians[i]['covariance'])
        gs_normal = eigenvectors[:, np.argmin(eigenvalues)]
        
        rotation = _rotation_matrix_between_vectors(gs_normal, n_surf)
        gaussians[i]['covariance'] = rotation @ gaussians[i]['covariance'] @ rotation.T
        
    return gaussians

def _closest_point_on_triangle(point, vertices, faces):
    """Find the closest triangle and its barycentric coordinates for a point. [G]"""
    best_dist = np.inf
    best_tri = -1
    best_u, best_v = 0.0, 0.0
    for idx, face in enumerate(faces):
        v0, v1, v2 = vertices[face]
        v0v1 = v1 - v0
        v0v2 = v2 - v0
        v0p = point - v0
        dot00 = np.dot(v0v2, v0v2)
        dot01 = np.dot(v0v2, v0v1)
        dot02 = np.dot(v0v2, v0p)
        dot11 = np.dot(v0v1, v0v1)
        dot12 = np.dot(v0v1, v0p)
        inv_denom = 1.0 / (dot00 * dot11 - dot01 * dot01)
        u = (dot11 * dot02 - dot01 * dot12) * inv_denom
        v = (dot00 * dot12 - dot01 * dot02) * inv_denom
        if u < 0.0:
            v = (np.dot(v0p, v0v1) / dot11) if dot11 > 0 else 0.0
            u = 0.0
        elif v < 0.0:
            u = (np.dot(v0p, v0v2) / dot00) if dot00 > 0 else 0.0
            v = 0.0
        elif u + v > 1.0:
            tmp = np.dot(v0p, v0v1) - np.dot(v0p, v0v2) - dot11 + dot01
            denom = dot11 - 2.0 * dot01 + dot00
            if denom > 0:
                p = (tmp / denom)
                u = 1.0 - p
                v = p
            else:
                u = 0.0
                v = 0.0
        closest = v0 + u * v0v1 + v * v0v2
        dist = np.dot(point - closest, point - closest)
        if dist < best_dist:
            best_dist = dist
            best_tri = idx
            best_u, best_v = u, v
    return best_tri, best_u, best_v

def _rotation_matrix_between_vectors(v1, v2):
    """Compute rotation matrix that rotates v1 to align with v2. [G]"""
    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)
    cross = np.cross(v1, v2)
    if np.linalg.norm(cross) < 1e-8:
        return np.eye(3)
    cross_norm = np.linalg.norm(cross)
    skew = np.array([[0, -cross[2], cross[1]],
                     [cross[2], 0, -cross[0]],
                     [-cross[1], cross[0], 0]])
    return np.eye(3) + skew + skew @ skew * (1.0 - np.dot(v1, v2)) / (cross_norm ** 2)
```

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Resolves unbalanced aggregation; improves geometric fidelity to the input video [S1][S2, unofficial].
- **Limitations:** Requires a canonical surface mesh [S1][S2, unofficial].

## Background
GVA was proposed to address the issue of unbalanced Gaussian aggregation in 3D Gaussian Splatting when applied to monocular video reconstruction [S1][S2, unofficial]. It builds on the idea of embedding Gaussians onto a canonical human body mesh, similar to SplattingAvatar and GoMAvatar [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)

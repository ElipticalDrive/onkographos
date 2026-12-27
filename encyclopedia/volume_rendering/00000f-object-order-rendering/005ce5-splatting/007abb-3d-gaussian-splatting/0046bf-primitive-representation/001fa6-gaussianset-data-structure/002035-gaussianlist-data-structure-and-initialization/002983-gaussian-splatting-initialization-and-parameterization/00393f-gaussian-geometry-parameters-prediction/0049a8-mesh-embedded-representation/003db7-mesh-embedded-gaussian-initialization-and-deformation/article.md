# Mesh-Embedded Gaussian Initialization and Deformation

Also called: Gaussian Embedding, Triangle Embedding

## Overview
This method initializes and deforms 3D Gaussians by anchoring them to a canonical triangle mesh $\mathcal{M}$ using barycentric coordinates and normal displacement [S1, unofficial]. It tracks Gaussians through mesh topology rather than direct vertex positions during animation [S1, unofficial]. It builds on [Mesh-embedded representation](12559-mesh-embedded-representation.md) [G].

## How it works
**Inputs and Outputs:**
*   **Input:** Canonical triangle mesh $\mathcal{M}$ with vertices $V$, faces $F$, and per-vertex normals $n$; deformation function $\text{Deform}(\cdot)$; target Gaussian count $N=10,000$ [S1, unofficial].
*   **Output:** Set of $N$ Gaussians, each defined by an embedding tuple $E_i=\{k, u, v, d\}$ and pose-invariant attributes (canonical rotation $\bar{q}$, canonical scale $\bar{s}$, opacity $o$, color $c$) [S2, unofficial].

**Data Structures:**
Each Gaussian $i$ stores:
*   $k \in F$: Integer index of the triangle in the canonical mesh.
*   $(u, v)$: Barycentric coordinates within triangle $k$, constrained such that $u \ge 0, v \ge 0, u+v \le 1$.
*   $d$: Scalar normal displacement along the interpolated surface normal [S1, unofficial].
*   Pose-invariant attributes: Canonical rotation $\bar{q}$, canonical scale $\bar{s}$, opacity $o$, and color $c$ [S2, unofficial].

**Canonical Position and Normal:**
The canonical mean $\mu_{cano}$ and normal $n_{cano}$ are computed via Phong interpolation on the canonical mesh [S1, unofficial]:
$$
\mu_{cano} = \mathcal{V}(k, u, v) = u V_1 + v V_2 + (1 - u - v) V_3
$$
$$
n_{cano} = \mathcal{N}(k, u, v) = u n_1 + v n_2 + (1 - u - v) n_3
$$
where $V_j$ and $n_j$ are the vertices and per-vertex normals of triangle $k$ [S1, unofficial].

**Posed State Computation:**
When the mesh is deformed, the posed position $\mu_{pose}$ is derived by applying the deformation function $\text{Deform}(\cdot)$ to the displaced canonical position [S1, unofficial]:
$$
\mu_{pose} = \text{Deform}(\mu_{cano} + d \cdot n_{cano})
$$
The posed rotation $q_{pose}$ and scale $s_{pose}$ are derived from mesh attributes [S1, unofficial]:
*   **Rotation:** Per-vertex quaternions $q_1, q_2, q_3$ are interpolated using barycentric weights to get $\delta q$, which is then combined with the canonical rotation $\bar{q}$:
    $$
    q_{pose} = \delta q * \bar{q}, \quad \delta q = u q_1 + v q_2 + (1 - u - v) q_3
    $$
*   **Scale:** Scale is proportional to the area change of the embedded triangle relative to the canonical state:
    $$
    s_{pose} = \left( \frac{A_{pose}}{A_{cano}} \right) \bar{s}
    $$
    where $A_{pose}$ and $A_{cano}$ are the areas of the triangle in the posed and canonical states, respectively [S1, unofficial].

**Initialization:**
1.  Randomly select 10,000 pairs of triangle indices $k$ and barycentric coordinates $(u, v)$ on the canonical mesh [S1, unofficial].
2.  Initialize all displacements $d$ to zero [S1, unofficial].
3.  Assign canonical rotation $\bar{q}$, scale $\bar{s}$, opacity $o$, and color $c$ to each Gaussian [G].
4.  Spherical harmonics for color representation are disabled for simplicity [S1, unofficial].

**Cross-Triangle Handling:**
Barycentric coordinates are differentiable only within a single triangle [G]. If optimization moves an embedding point across a boundary ($u < 0$, $v < 0$, or $u+v > 1$), the embedding must be re-expressed in a neighboring triangle to maintain differentiability [G]. The exact remapping procedure is implementation-specific [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def quat_mul(q1, q2):
    """Hamilton product of two quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ])

def compute_posed_gaussian(gaussian, mesh, pose_transform):
    """
    Computes the posed position, rotation, and scale for a single Gaussian.
    
    Args:
        gaussian: Dict with keys 'k', 'u', 'v', 'd', 'q_canon', 's_canon'.
        mesh: Dict with 'faces' (list of dicts with 'vertices', 'vertex_normals', 'vertex_quaternions').
        pose_transform: Function that applies deformation to mesh vertices.
        
    Returns:
        mu_pose: Posed mean position.
        q_pose: Posed rotation quaternion.
        s_pose: Posed scale vector.
    """
    k = gaussian['k']
    u = gaussian['u']
    v = gaussian['v']
    d = gaussian['d']
    
    face = mesh['faces'][k]
    V1, V2, V3 = face['vertices']
    n1, n2, n3 = face['vertex_normals']
    
    # Canonical position and normal
    mu_cano = u * V1 + v * V2 + (1 - u - v) * V3
    n_cano = u * n1 + v * n2 + (1 - u - v) * n3
    
    # Posed position
    displaced_pos = mu_cano + d * n_cano
    mu_pose = pose_transform(displaced_pos)
    
    # Posed rotation
    q1, q2, q3 = face['vertex_quaternions']
    delta_q = u * q1 + v * q2 + (1 - u - v) * q3
    q_pose = quat_mul(delta_q, gaussian['q_canon'])
    
    # Posed scale
    V1_pose, V2_pose, V3_pose = pose_transform(V1), pose_transform(V2), pose_transform(V3)
    A_pose = 0.5 * np.linalg.norm(np.cross(V2_pose - V1_pose, V3_pose - V1_pose))
    A_cano = 0.5 * np.linalg.norm(np.cross(V2 - V1, V3 - V1))
    s_pose = (A_pose / A_cano) * gaussian['s_canon']
    
    return mu_pose, q_pose, s_pose

def handle_cross_triangle_update(embedding, mesh, gradient_u, gradient_v):
    """
    Handles the case where barycentric update moves the point outside the current triangle.
    Re-expresses the embedding in the neighboring triangle.
    
    Args:
        embedding: Current E={k, u, v, d}.
        mesh: Mesh structure with adjacency info.
        gradient_u, gradient_v: Gradients of the loss w.r.t u and v.
        
    Returns:
        New embedding tuple.
    """
    k = embedding['k']
    u = embedding['u']
    v = embedding['v']
    
    # Check boundary conditions
    if u < 0 or v < 0 or u + v > 1:
        # Find neighboring triangle that contains the projected point or is adjacent
        neighbor_k = mesh.get_neighbor(k, u, v)
        
        # Exact barycentric remapping across mesh edges is implementation-specific [G].
        u_new, v_new = mesh.remap_barycentric(k, neighbor_k, u, v)
        
        # Update embedding
        new_embedding = {
            'k': neighbor_k,
            'u': u_new,
            'v': v_new,
            'd': embedding['d']
        }
        return new_embedding
    else:
        return embedding
```

## Subtopics

### [Walking on Triangle](9700-walking-on-triangle.md)
Walking on Triangle is a constraint mechanism in mesh-embedded Gaussian splatting that prevents Gaussians from drifting outside their corresponding mesh triangles during optimization or deformation. It ensures Gaussians remain topologically bound to their host triangles, maintaining geometric fidelity.

### Gao et al. Mesh-based Deformation
A method that adapts mesh-based deformation to 3DGS by harnessing the priors of explicit representation [S2, unofficial]. It uses surface properties like normals of the mesh, and gradients generated by explicit deformation methods [S2, unofficial]. It learns the face split to optimize the parameters and number of Gaussians, which provides adequate topological information to 3DGS and improves the quality of both reconstruction and geometry editing results [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Initialization selects 10,000 Gaussians [S1, unofficial]. Posed state computation is $O(1)$ per Gaussian per frame [G].
*   **Memory Complexity:** $O(N)$ to store the embedding tuples and derived attributes for each Gaussian [G].
*   **Scaling:** Scales linearly with the number of Gaussians [G].
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
Originated in SplattingAvatar [S1, unofficial]. The method builds on the concept of mesh-embedded representations [G].

## Sources
[S1] SplattingAvatar, https://arxiv.org/abs/2403.05087, fetched 2026-10-27 (unofficial)
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)

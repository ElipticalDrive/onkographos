# GaMeS (Gaussian Mesh Splatting)

Also called: Gaussian Mesh Splatting, Mesh-based adapting and modification of Gaussian Splatting

## Overview
GaMeS is a hybrid 3D representation that integrates Gaussian Splatting (GS) with mesh-based parameterization, allowing Gaussian components to be modified and deformed in the same manner as a traditional triangle mesh [S2]. Unlike standard GS, which treats Gaussians as independent entities, GaMeS anchors each Gaussian to the vertices of a canonical mesh face, ensuring that geometric transformations applied to the mesh automatically propagate to the Gaussians' means and covariances [S2]. This distinguishes it from siblings like [SuGaR / Gaussian Frosting](13542-sugar-gaussian-frosting.md), which rely on expensive pre-processing and SDF regularization, by providing a direct, one-stage parameterization that supports real-time editing and animation [S2].

## How it works
GaMeS operates in two primary modes: **Mesh-Initialized Input** (baseline) and **Mesh-Free Input** (Triangle Soup) [S2]. Both modes rely on parameterizing Gaussian attributes relative to a canonical triangle mesh $\mathcal{M}$ with vertices $V$, normals $n$, and faces $F$, as defined in the parent [Mesh-embedded representation](12559-mesh-embedded-representation.md) [S2].

### Inputs and Outputs
*   **Inputs:** A canonical triangle mesh $\mathcal{M}$ (for baseline) or a set of initial flat Gaussians (for Triangle Soup); input images for optimization [S2].
*   **Outputs:** A set of Gaussians $G_M$ defined by their embedding on the mesh, including trainable parameters for position, scale, opacity, and color [S2].

### Data Structures
For a mesh with $n$ faces, GaMeS defines a fixed number $k$ of Gaussian components per face, resulting in $k \cdot n$ total Gaussians [S2].

**Embedding Tuple:**
Each Gaussian $i$ stores:
*   $k$: Integer index of the triangle $k \in F$ in the canonical mesh [S2].
*   $(u, v)$: Barycentric coordinates within triangle $k$, constrained such that $u \ge 0, v \ge 0, u+v \le 1$ [S2].
*   $d$: Scalar normal displacement along the interpolated surface normal [S2].
*   Pose-invariant attributes: Canonical rotation $\bar{q}$, canonical scale $\bar{s}$, opacity $o$, and color $c$ [S2].

**Canonical Position and Normal:**
The canonical mean $\mu_{cano}$ and normal $n_{cano}$ are computed via Phong interpolation on the canonical mesh [S2]:
$$
\mu_{cano} = u V_1 + v V_2 + (1 - u - v) V_3
$$
$$
n_{cano} = u n_1 + v n_2 + (1 - u - v) n_3
$$
where $V_j$ and $n_j$ are the vertices and per-vertex normals of triangle $k$ [S2].

**Posed State Computation:**
When the mesh is deformed by an animation function $\text{Deform}(\cdot)$, the posed position $\mu_{pose}$ is derived by applying the deformation to the displaced canonical position [S2]:
$$
\mu_{pose} = \text{Deform}(\mu_{cano} + d \cdot n_{cano})
$$
The posed rotation $q_{pose}$ and scale $s_{pose}$ are derived from mesh attributes to maintain coherence [S2]:
*   **Rotation:** Per-vertex quaternions $q_1, q_2, q_3$ are interpolated using barycentric weights to get $\delta q$, which is then combined with the canonical rotation $\bar{q}$:
$$
q_{pose} = \delta q * \bar{q}, \quad \delta q = u q_1 + v q_2 + (1 - u - v) q_3
$$
*   **Scale:** Scale is proportional to the area change of the embedded triangle relative to the canonical state:
$$
s_{pose} = \left( \frac{A_{pose}}{A_{cano}} \right) \bar{s}
$$
where $A_{pose}$ and $A_{cano}$ are the areas of the triangle in the posed and canonical states, respectively [S2].

### Initialization and Parameterization

#### 1. Baseline: Mesh-Initialized Input
When a mesh is provided, Gaussians are placed directly on the mesh surface [S2].

**Step 1: Construct Local Frame for Face $V$**
For a single triangle face with vertices $V = \{v_1, v_2, v_3\}$, construct an orthonormal basis $R_V = [r_1, r_2, r_3]$ [S2]:
1.  Calculate the normal $r_1$:
    $$
    r_1 = \frac{(v_2 - v_1) \times (v_3 - v_1)}{\|(v_2 - v_1) \times (v_3 - v_1)\|}
    $$
2.  Calculate the centroid $m = \text{mean}(v_1, v_2, v_3)$ [S2].
3.  Calculate the first tangent $r_2$ by normalizing the vector from the centroid to $v_1$:
    $$
    r_2 = \frac{v_1 - m}{\|v_1 - m\|}
    $$
4.  Calculate the second tangent $r_3$ using Gram-Schmidt orthogonalization of the vector from the centroid to $v_2$ against $r_1$ and $r_2$:
    $$
    r_3 = \frac{\text{orth}(v_2 - m; r_1, r_2)}{\|\text{orth}(v_2 - m; r_1, r_2)\|}
    $$
    Where $\text{orth}(x; r_1, r_2) = x - \text{proj}(x, r_1) - \text{proj}(x, r_2)$ and $\text{proj}(v, u) = \frac{\langle v, u \rangle}{\langle u, u \rangle} u$ [S2].

**Step 2: Define Base Covariance $\Sigma_V$**
Define the scaling matrix $S_V = \text{diag}(s_1, s_2, s_3)$ [S2]:
*   $s_1 = \epsilon$ (a small constant to avoid numerical issues, representing the normal direction) [S2].
*   $s_2 = \|m - v_1\|$ [S2].
*   $s_3 = \langle v_2, r_3 \rangle$ [S2].
The base covariance is $\Sigma_V = R_V S_V S_V^T R_V^T$ [S2].

**Step 3: Define Gaussians per Face**
For each of the $k$ Gaussians $i$ on face $V$, define the Gaussian $G_{Vi}$ [S2]:
$$
G_{Vi} = \mathcal{N}(\mu_{Vi}, \rho_i \Sigma_V)
$$
where $\mu_{Vi} = \alpha_{1i} v_1 + \alpha_{2i} v_2 + \alpha_{3i} v_3$ and $\alpha_{1i} + \alpha_{2i} + \alpha_{3i} = 1$ [S2]. The parameters $\{\alpha_{1i}, \alpha_{2i}, \alpha_{3i}, \rho_i, \sigma_i, c_i\}$ are trainable [S2].

#### 2. Mesh-Free Input: Triangle Soup
When no mesh is available, GaMeS creates a "Triangle Soup" by estimating a mesh from flat Gaussians [S2].

**Step 1: Train Initial Flat Gaussians**
Train a standard GS with flat splats, setting the first scaling parameter $s_1 = \epsilon$ [S2].

**Step 2: Estimate Triangle Vertices**
For each Gaussian $G$ with mean $m$, rotation $R = [r_1, r_2, r_3]$, and scale $S = \text{diag}(\epsilon, s_2, s_3)$, define three vertices $V = [v_1, v_2, v_3]$ [S2]:
*   $v_1 = m$ [S2].
*   $v_2 = m + s_2 r_2$ [S2].
*   $v_3 = m + s_3 r_3$ [S2].

**Step 3: Re-parameterize**
Freeze the vertices $V$ and re-parameterize the Gaussian $\hat{G}_V$ using the mesh-based approach [S2]:
1.  Set $\hat{m}_V = v_1$ [S2].
2.  Compute $\hat{r}_1 = \frac{(v_2 - v_1) \times (v_3 - v_1)}{\|(v_2 - v_1) \times (v_3 - v_1)\|}$ [S2].
3.  Compute $\hat{r}_3 = \text{orth}(v_3 - v_1; r_1, r_2)$ [S2].
4.  Compute $\hat{r}_2 = \frac{v_2 - v_1}{\|v_2 - v_1\|}$ [S2].
5.  Compute scales: $\hat{s}_1 = \epsilon$, $\hat{s}_2 = \|v_2 - v_1\|$, $\hat{s}_3 = \langle v_3 - v_1, \hat{r}_3 \rangle$ [S2].
6.  Construct $\hat{\Sigma}_V = \hat{R}_V \hat{S}_V \hat{S}_V^T \hat{R}_V^T$ [S2].
7.  Define $\hat{G}_V = \mathcal{N}(\hat{m}_V, \hat{\Sigma}_V)$ [S2].

The final set is $G_M = \bigcup_{V_i \in \hat{M}} \{\hat{G}_{V_i}, \sigma_i, c_i\}$ [S2].

### Pseudocode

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
        # In lifted optimization, this involves walking to the adjacent face
        # Sources do not specify the exact neighbor lookup or barycentric remapping algorithm [G].
        neighbor_k = mesh.get_neighbor(k, u, v)
        
        # Re-express barycentric coordinates in the new triangle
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

### Edge Cases and Pitfalls
*   **Face Size Variation:** If mesh faces vary significantly in size, using a fixed number $k$ of Gaussians per face leads to poor resolution on large faces and redundancy on small ones [S2]. The solution is to subdivide large faces into smaller parts before initialization [S2].
*   **Numerical Stability:** The normal scaling parameter $s_1$ is set to $\epsilon$ rather than 0 to avoid numerical problems in the covariance matrix inversion or decomposition [S2].
*   **Cross-Triangle Handling:** As noted in the parent [Mesh-embedded representation](12559-mesh-embedded-representation.md), if optimization moves an embedding point across a triangle boundary, the embedding must be re-expressed in the neighboring triangle to maintain differentiability [S2]. Failure to handle this causes Gaussians to stick to boundaries and pile up [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(N)$ for Gaussian attributes [G]. The mesh storage is $O(F)$ where $F$ is the number of faces [G].
*   **Strengths:** Enables real-time editing and deformation of Gaussians via mesh manipulation [S2]. Avoids expensive pre-processing stages required by methods like SuGaR [S2]. Supports both mesh-initialized and mesh-free inputs [S2].
*   **Limitations:** Requires a mesh (or estimated mesh) as input [S2]. Performance degrades if mesh faces are highly irregular in size without subdivision [S2].
*   **When to use:** When the goal is to edit, animate, or condition 3D Gaussians using mesh-based controls (e.g., facial expressions using FLAME) [S2].
*   **When not to use:** When high-frequency details require adaptive Gaussian density not tied to mesh topology [S1, unofficial].

## Background
GaMeS was introduced in the paper "GaMeS: Mesh-based adapting and modification of Gaussian Splatting" [S2]. It addresses the limitation of standard Gaussian Splatting, which lacks a well-defined approach for conditioning hundreds of thousands of Gaussian components [S2]. The method was demonstrated on synthetic objects and the Mip-NeRF360 dataset, and specifically used for initializing human meshes using the FLAME framework to modify facial expressions [S2]. It differs from SuGaR by not requiring SDF regularization or two-stage training [S2].

## Sources
[S1] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S2] GaMeS: Mesh-based adapting and modification of Gaussian Splatting, https://doi.org/10.1016/j.patcog.2026.114561, fetched 2026-10-29

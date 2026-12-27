# Mesh-embedded representation
## Overview
Mesh-embedded representation methods parameterize 3D Gaussian Splatting primitives relative to an explicit canonical triangle mesh $\mathcal{M}$ to disentangle motion from appearance and enable coherent, large-scale deformation [S2]. Unlike sibling methods that rely on implicit deformation fields or separate optimization pipelines, this family explicitly controls Gaussian pose through mesh warping, ensuring geometric coherence during animation and editing [S2]. It solves the problem of rigid or artifact-prone deformation in standard Gaussian Splatting by tying Gaussian position, rotation, and scale to mesh geometry via barycentric embeddings [S2].

## Shared principles
All methods in this family anchor Gaussian primitives to a canonical triangle mesh $\mathcal{M}$ defined by vertices $V$, faces $F$, and per-vertex normals $n$ [G]. Each Gaussian $i$ is defined by an embedding tuple $E_i$ that specifies its location on the mesh surface, along with pose-invariant attributes [G].

**Data Structure:**
Each Gaussian $i$ stores:
*   $k$: Integer index of the triangle $k \in F$ in the canonical mesh.
*   $(u, v)$: Barycentric coordinates within triangle $k$, constrained such that $u \ge 0, v \ge 0, u+v \le 1$.
*   $d$: Scalar normal displacement along the interpolated surface normal.
*   Pose-invariant attributes: Canonical rotation $\bar{q}$, canonical scale $\bar{s}$, opacity $o$, and color $c$ [S2].

**Canonical Position and Normal:**
The canonical mean $\mu_{cano}$ and normal $n_{cano}$ are computed via Phong interpolation on the canonical mesh [S2]:
$$
\mu_{cano} = \mathcal{V}(k, u, v) = u V_1 + v V_2 + (1 - u - v) V_3
$$
$$
n_{cano} = \mathcal{N}(k, u, v) = u n_1 + v n_2 + (1 - u - v) n_3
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

**Cross-Triangle Handling:**
Barycentric coordinates are differentiable only within a single triangle [G]. If optimization moves an embedding point across a boundary ($u < 0$, $v < 0$, or $u+v > 1$), the embedding must be re-expressed in the neighboring triangle to maintain differentiability [S2]. Failure to handle this causes Gaussians to stick to boundaries and pile up [S2]. This is achieved via lifted optimization, where embedding points walk on the triangle mesh [S2].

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
        # In lifted optimization, this involves walking to the adjacent face
        neighbor_k = mesh.get_neighbor(k, u, v)
        
        # Re-express barycentric coordinates in the new triangle
        # Sources do not specify the exact barycentric remapping algorithm for lifted optimization [G].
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

### [Mesh-Embedded Gaussian Splatting](9553-mesh-embedded-gaussian-splatting.md)
Mesh-Embedded Gaussian Splatting is a hybrid 3D representation that parameterizes 3D Gaussians relative to an explicit canonical triangle mesh $\mathcal{M}$ to disentangle motion from appearance. It solves the problem of coherent, large-scale deformation in Gaussian Splatting by tying Gaussian position, rotation, and scale to mesh geometry via barycentric embeddings, avoiding the artifacts and rigidity of implicit MLP-based skinning fields. Unlike sibling methods that may rely on implicit deformation fields or separate optimization pipelines, this method explicitly controls Gaussian pose through mesh warping, enabling compatibility with skeletal animation, blend shapes, and direct mesh editing.

### [Mesh-Embedded Gaussian Initialization and Deformation](9559-mesh-embedded-gaussian-initialization-and-deformation.md)
This method initializes and deforms 3D Gaussians by anchoring them to a canonical triangle mesh $\mathcal{M}$ using barycentric coordinates and normal displacement. It solves the problem of maintaining geometric coherence during mesh deformation by tracking Gaussians through mesh topology rather than direct vertex positions. It builds on [Mesh-embedded representation](12559-mesh-embedded-representation.md).

### [GaMeS (Gaussian Mesh Splatting)](12542-games-gaussian-mesh-splatting.md)
GaMeS is a hybrid 3D representation that integrates Gaussian Splatting (GS) with mesh-based parameterization, allowing Gaussian components to be modified and deformed in the same manner as a traditional triangle mesh. Unlike standard GS, which treats Gaussians as independent entities, GaMeS anchors each Gaussian to the vertices of a canonical mesh face, ensuring that geometric transformations applied to the mesh automatically propagate to the Gaussians' means and covariances. This distinguishes it from siblings like [SuGaR / Gaussian Frosting](13542-sugar-gaussian-frosting.md), which rely on expensive pre-processing and SDF regularization, by providing a direct, one-stage parameterization that supports real-time editing and animation.

### [SuGaR / Gaussian Frosting](13542-sugar-gaussian-frosting.md)
SuGaR is a multi-stage optimization process that aligns 3D Gaussians to a scene surface, extracts a base mesh via Poisson reconstruction, and optionally refines the result by binding new Gaussians to the mesh triangles. It solves the problem of extracting high-quality, editable triangle meshes from 3D Gaussian Splatting (3DGS) representations while maintaining high-fidelity rendering. Unlike pure rendering models, SuGaR produces an explicit mesh geometry that can be edited, while outperforming previous mesh-based methods in both reconstruction speed and visual quality.

### [Mesh to DRK Conversion](13700-mesh-to-drk-conversion.md)
Mesh to DRK Conversion is a training-free procedure that converts traditional triangle and polygon mesh faces into Deformable Radial Kernel (DRK) primitives for seamless integration into radiance field scenes. Unlike existing splatting methods (2D-GS, 3D-GS, 3D-HGS, GES) which fail to integrate traditional assets seamlessly, this method provides a direct, training-free conversion pipeline. It bridges the gap between millions of traditional 3D assets and fast, high-quality reconstruction representations, enabling unified rendering, VR digital world creation, and AR scene enhancement.

### [Gaussian Extraction Algorithm](15577-gaussian-extraction-algorithm.md)
The Gaussian Extraction Algorithm extracts discrete 3D Gaussian primitives from continuous Gaussian Splatting Functions (GauPF) at arbitrary densities. It solves the problem of converting a continuous, neural-network-parameterized probability field into a finite set of splattable Gaussians, analogous to how Marching Cubes extracts meshes from Signed Distance Functions. Unlike sibling methods that rely on fixed initialization or mesh embedding constraints, this algorithm uses an octree-guided progressive sampling strategy to locate high-probability regions, followed by gradient-based optimization to refine those locations.

### [GauMesh](17295-gaumesh.md)
GauMesh is a hybrid representation for dynamic human head avatars that combines tracked textured triangle meshes with canonical 3D Gaussians. It solves the problem of high-fidelity dynamic head reconstruction from few input views by jointly optimizing the mesh and Gaussians using a learnable deformation field. It sets itself apart from pure Gaussian splatting methods by maintaining explicit geometric structure via the mesh, which aids deformation coherence and texture tracking. It builds on [Mesh-embedded representation](12559-mesh-embedded-representation.md).

### [MiraGe](20016-mirage.md)
MiraGe is a method for editing 2D images by temporarily interpreting selected regions as 3D objects via Gaussian Splatting, allowing for intuitive manipulation and transformation before rendering back to 2D. It distinguishes itself from generative AI tools (e.g., ControlNet, Firefly) by using the source image as a strict reference for explicit 3D reconstruction rather than synthesizing new content, and from Implicit Neural Representations (INRs) like SIREN by providing addressable Cartesian coordinates. It builds on [Mesh-embedded representation](12559-mesh-embedded-representation.md) by utilizing Gaussian Mesh Splatting (GaMeS) to treat flat Gaussians as triangle soups.

### GauS (Gaussian Splatting Surface Reconstruction)
A render-then-fuse approach for high-fidelity mesh reconstruction from 3DGS inputs without fine-tuning [S1, unofficial]. It uses volumetric fusion to convert 3D Gaussians into textured triangle meshes [S1, unofficial]. It is a plug-and-play module compatible with various GS-based methods [S1, unofficial]. Unlike NeRF-based re-training or further fine-tuning required for explicit surface modeling in other methods, GauS converts optimized Gaussians directly into textured meshes serving as a versatile plug-and-play solution [S1, unofficial].

### Deformation Transfer via ACAP
A method to transfer mesh deformation to 3D Gaussians by calculating vertex transformations using ACAP, interpolating them via barycentric coordinates, and averaging transformations across 8 bound faces [S2]. For each of the 8 BBX corners (index $i$) and 3 triangle vertices (index $j$), calculate offset $\Delta_{ji}$, rotation $R_{ji}$, and shear $S_{ji}$ using polar decomposition of transformation matrix $D_{ji}$ [S2]. Average the transformations ($R, S, \Delta$) across the 8 bound faces to get global transformation for the Gaussian [S2]. The formulas are:
$$
\Delta_i = u\Delta_{1i} + v\Delta_{2i} + w\Delta_{3i} = u(V'_{i1} - V_{i1}) + v(V'_{i2} - V_{i2}) + w(V'_{i3} - V_{i3})
$$
$$
R_i = u \log(R_{i1}) + v \log(R_{i2}) + w \log(R_{i3}), \quad S_i = uS_{i1} + vS_{i2} + wS_{i3}
$$
$$
R' = \exp\left(\frac{1}{8} \sum_{i=1}^{8} R_i\right), \quad S' = \frac{1}{8} \sum_{i=1}^{8} S_i, \quad \Sigma' = R' S' \Sigma (R' S')^T, \quad \mu' = \mu + \frac{1}{8} \sum_{i=1}^{8} \Delta_i
$$
$$
G'(x) = \exp\left(-\frac{1}{2} (x-\mu')^T (\Sigma')^{-1} (x-\mu')\right)
$$
where $G'$ is the updated Gaussian kernel [S2].

## Background
The concept of embedding Gaussian primitives onto mesh geometry emerged to address the limitations of standard 3D Gaussian Splatting in handling dynamic scenes and explicit geometry editing [G]. Standard 3DGS treats Gaussians as independent entities, making coherent deformation difficult without complex regularization or implicit fields [G]. Early work like [SuGaR](13542-sugar-gaussian-frosting.md) demonstrated that Gaussians could be aligned to extracted meshes, but required multi-stage optimization [S1, unofficial]. Subsequent methods like [GaMeS](12542-games-gaussian-mesh-splatting.md) and [Mesh-Embedded Gaussian Splatting](9553-mesh-embedded-gaussian-splatting.md) formalized the direct parameterization of Gaussians via barycentric coordinates on a canonical mesh, enabling real-time animation and editing [S2]. This approach has been extended to dynamic human avatars [GauMesh](17295-gaumesh.md) and 2D image editing [MiraGe](20016-mirage.md), establishing mesh-embedded representations as a key technique for hybrid 3D graphics [G].

## Sources
[S1] GauStudio: A Modular Framework for 3D Gaussian Splatting and Beyond, https://doi.org/10.48550/arXiv.2403.19632, fetched 2026-10-30 (unofficial)
[S2] UniMGS: Unifying Mesh and 3D Gaussian Splatting with Single-Pass Rasterization and Proxy-Based Deformation, https://arxiv.org/pdf/2601.19233, fetched 2026-10-26

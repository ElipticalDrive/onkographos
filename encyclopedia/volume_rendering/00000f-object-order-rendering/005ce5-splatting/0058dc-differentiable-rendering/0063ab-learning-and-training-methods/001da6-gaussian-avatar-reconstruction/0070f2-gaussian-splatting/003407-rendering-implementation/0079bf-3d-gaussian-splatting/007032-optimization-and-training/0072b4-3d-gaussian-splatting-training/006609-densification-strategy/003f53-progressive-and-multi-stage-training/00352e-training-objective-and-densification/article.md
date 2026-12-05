# Training Objective and Densification

Also called: MeshGS Training, Tightly/Loosely-bound Training

## Overview
This method defines the optimization objective and geometric densification strategy for **MeshGS** (Adaptive Mesh-Aligned Gaussian Splatting), which integrates an explicit mesh representation into the 3D Gaussian Splatting pipeline [S1]. It solves the problem of Gaussian primitives drifting away from the underlying surface geometry or expanding uncontrollably, which degrades rendering quality and mesh alignment [S1]. It differs from standard 3D Gaussian Splatting by introducing surface-aware losses (normal consistency, projection, and scale regularization) specifically for "tightly-bound" splats, and by modifying the densification process to sample new primitives directly from mesh triangles rather than relying solely on gradient-based position updates [S1].

## How it works

### Inputs and Outputs
*   **Inputs:**
    *   A set of input images $I_i$ and their camera poses.
    *   An explicit mesh $M$ consisting of faces $F$ and vertices $V$.
    *   A set of 3D Gaussian primitives $G$, partitioned into:
        *   $G^t$: Tightly-bound splats (distance to mesh $< d_{th}$).
        *   $G^l$: Loosely-bound splats (distance to mesh $\ge d_{th}$).
    *   Hyperparameters: $\lambda_{img}, \lambda_{nc}, \lambda_{min}, \lambda_{max}, \lambda_{proj}, \rho, d_{th}$.
*   **Outputs:**
    *   Optimized Gaussian parameters (position $P$, scale $S$, rotation $R$, opacity $\alpha$, color $C$).
    *   Optimized mesh $M$ (if geometry reconstruction is included, though the training objective focuses on the Gaussians).

### Data Structures
*   **Gaussian Primitive $i$:**
    *   $P_i \in \mathbb{R}^3$: Center position.
    *   $S_i \in \mathbb{R}^3$: Scale parameters (non-negative).
    *   $R_i \in \mathbb{R}^{3 \times 3}$: Rotation matrix (derived from quaternion).
    *   $\alpha_i \in \mathbb{R}$: Opacity.
    *   $C_i \in \mathbb{R}^3$: Color.
*   **Mesh $M$:**
    *   $F$: Set of triangular faces.
    *   $V$: Set of vertices.
    *   For each face $f_j \in F$, normal $n_{f_j}$ is computed from vertex positions.

### Parameters
*   $\lambda_{img} = 0.001$: Weight for SSIM component in image loss [S1].
*   $\lambda_{nc} = 0.1$: Weight for normal consistency loss [S1].
*   $\lambda_{min} = 0.1$: Weight for minimum scale regularization [S1].
*   $\lambda_{max} = 10$: Weight for maximum scale regularization [S1].
*   $\lambda_{proj} = 50$: Weight for projection loss [S1].
*   $\rho = 0.1$: Threshold for maximum scale regularization [S1].
*   $d_{th} = 0.01$: Distance threshold to classify splats as tightly-bound [S1].
*   Training iterations: 30,000 [S1].

### Method Steps

1.  **Classification:** For each Gaussian $i$, calculate the distance to the nearest point on the mesh surface. If distance $< d_{th}$, classify as tightly-bound ($i \in G^t$); otherwise, loosely-bound ($i \in G^l$) [S1].
2.  **Rendering:** Render the image $\hat{I}_i$ from the current Gaussian set using standard differentiable splatting [S1].
3.  **Loss Calculation:** Compute the total loss $L$ as the sum of image loss, normal consistency loss, scale regularization loss, and projection loss [S1].
4.  **Backpropagation:** Update Gaussian parameters using gradient descent [S1].
5.  **Densification:**
    *   For $G^l$: Apply standard 3DGS densification (clone/split based on position gradient magnitude) [S1].
    *   For $G^t$: Apply mesh-aligned densification (clone/split by sampling from mesh triangles) [S1].
6.  **Pruning:** Prune Gaussians with low opacity (standard 3DGS procedure) [S1].

### Formulas

**Image Loss ($L_{img}$):**
Combines L1 loss and D-SSIM [S1]:
$$ L_{img} = (1 - \lambda_{img}) L_1(\hat{I}_i, I_i) + \lambda_{img} SSIM(\hat{I}_i, I_i) $$
Where $\hat{I}_i$ is the rendered image, $I_i$ is the ground truth image, and $\lambda_{img}$ is the SSIM weight [S1].

**Normal Consistency Loss ($L_{nc}$):**
Aligns tightly-bound splat normals with mesh face normals [S1]:
$$ L_{nc} = \sum_{i \in G^t, f \in F} (1 - n_i \cdot n_f) $$
Where $n_i$ is the estimated normal of Gaussian $i$, and $n_f$ is the normal of the corresponding mesh face $f$ [S1].
*Estimation of $n_i$:* Identify the axis in $S_i$ with the minimum scale value. Apply rotation $R_i$ to this axis vector to transform it into world coordinates [S1].

**Scale Regularization Loss ($L_{scale}$):**
Constrains the scale of tightly-bound splats to match the mesh surface resolution [S1]:
$$ L_{scale} = \sum_{i \in G^t} \left( \lambda_{min} |\min(s_1, s_2, s_3)| + \lambda_{max} |\max(s_1, s_2, s_3) - \rho| \right) $$
Where $S_i = (s_1, s_2, s_3)$ are the scale parameters, $\lambda_{min}$ and $\lambda_{max}$ are weights, and $\rho$ is the target maximum scale threshold [S1].

**Projection Loss ($L_{proj}$):**
Pulls tightly-bound splat centers towards the mesh surface [S1]:
$$ s_i = P_i + ((P_i - v_i) \cdot f_j) \cdot f_j $$
$$ L_{proj} = \sum_{i \in G^t} \| s_i - P_i \|_2 $$
Where $s_i$ is the projection of $P_i$ onto the mesh face $f_j$ defined by vertex $v_i$ and face normal $f_j$ (note: source notation $f_j$ in the projection formula likely refers to the face normal vector, while $v_i$ is a vertex of that face) [S1]. *Clarification:* The source formula $s_i = P_i + ((P_i - v_i) \cdot f_j) \cdot f_j$ implies projecting $P_i$ onto the plane defined by $v_i$ and normal $f_j$. The term $(P_i - v_i) \cdot f_j$ is the signed distance, and adding this vector back to $P_i$ moves it to the plane. The loss is the distance between the original center and this projected point [S1].

**Total Loss ($L$):**
$$ L = L_{img} + \lambda_{nc} L_{nc} + L_{scale} + \lambda_{proj} L_{proj} $$
Where $\lambda$ terms are the weights defined above [S1].

### Densification Strategy

**For Loosely-bound Splats ($G^l$):**
Follow the original 3DGS densification strategy [S1]. This involves cloning Gaussians with high position gradient magnitude and splitting those with large scale [S1].

**For Tightly-bound Splats ($G^t$):**
1.  Identify the mesh triangle $f_j$ closest to the Gaussian $i$ [S1].
2.  Perform random point sampling on triangle $f_j$ [S1].
3.  **Cloning:** Copy the position from the sampled point. Copy additional attributes (opacity, color, rotation) from the parent Gaussian [S1].
4.  **Splitting:** Copy the position from the sampled point. Divide the scale parameters by a factor of 1.6 [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_loss(G_t, G_l, mesh, images, cameras, params):
    """
    Computes the total training loss for MeshGS.
    """
    # 1. Render images
    rendered_images = render_gaussians(G_t + G_l, cameras)
    
    # 2. Image Loss
    l1_loss = L1_loss(rendered_images, images)
    ssim_loss = SSIM_loss(rendered_images, images)
    l_img = (1 - params.lambda_img) * l1_loss + params.lambda_img * ssim_loss
    
    # 3. Normal Consistency Loss (Tightly-bound only)
    l_nc = 0.0
    for g in G_t:
        # Estimate normal: min scale axis rotated by R
        min_axis_idx = argmin(g.scale)
        local_normal = identity_matrix[:, min_axis_idx]
        world_normal = g.rotation @ local_normal
        
        # Find corresponding mesh face normal
        mesh_face = find_closest_face(mesh, g.position)
        face_normal = mesh_face.normal
        
        l_nc += (1.0 - dot(world_normal, face_normal))
        
    # 4. Scale Regularization Loss (Tightly-bound only)
    l_scale = 0.0
    for g in G_t:
        s_min = min(g.scale)
        s_max = max(g.scale)
        l_scale += params.lambda_min * abs(s_min) + params.lambda_max * abs(s_max - params.rho)
        
    # 5. Projection Loss (Tightly-bound only)
    l_proj = 0.0
    for g in G_t:
        mesh_face = find_closest_face(mesh, g.position)
        # Project center to mesh plane
        # s_i = P_i + ((P_i - v_i) . n_f) * n_f
        # Note: Source uses v_i as a vertex of the face and f_j as the face normal
        v = mesh_face.vertex_0
        n = mesh_face.normal
        projection = g.position + dot(g.position - v, n) * n
        l_proj += norm(projection - g.position) ** 2
        
    # Total Loss
    total_loss = l_img + params.lambda_nc * l_nc + l_scale + params.lambda_proj * l_proj
    return total_loss

def densify_gaussians(G_t, G_l, mesh, grads, params):
    """
    Performs densification (clone/split) based on gradient magnitude.
    """
    new_gaussians = []
    
    # Loosely-bound: Standard 3DGS strategy
    for g in G_l:
        if grads.position[g.id] > params.grad_threshold:
            if grads.scale[g.id] > params.scale_threshold:
                # Split
                new_g = clone_gaussian(g)
                new_g.scale = g.scale / 1.6
                new_g.position = g.position # Standard split keeps position or perturbs slightly
                new_gaussians.append(new_g)
            else:
                # Clone
                new_g = clone_gaussian(g)
                new_g.position = g.position # Standard clone keeps position
                new_gaussians.append(new_g)
                
    # Tightly-bound: Mesh-aligned strategy
    for g in G_t:
        if grads.position[g.id] > params.grad_threshold:
            # Find closest mesh face
            mesh_face = find_closest_face(mesh, g.position)
            
            # Sample point on triangle
            sample_pos = random_sample_triangle(mesh_face)
            
            if grads.scale[g.id] > params.scale_threshold:
                # Split
                new_g = clone_gaussian(g)
                new_g.position = sample_pos
                new_g.scale = g.scale / 1.6
                new_gaussians.append(new_g)
            else:
                # Clone
                new_g = clone_gaussian(g)
                new_g.position = sample_pos
                # Copy additional attributes (opacity, color, rotation)
                new_g.opacity = g.opacity
                new_g.color = g.color
                new_g.rotation = g.rotation
                new_gaussians.append(new_g)
                
    return new_gaussians
```

### Edge Cases and Pitfalls
*   **Precision:** The projection loss relies on accurate mesh normals and vertex positions. Degenerate triangles (zero area) in the mesh will cause numerical instability in normal calculation [S1].
*   **Boundary:** The classification threshold $d_{th} = 0.01$ is critical. If set too low, few splats are tightly-bound, reducing the effect of surface constraints. If set too high, loosely-bound splats may be incorrectly constrained [S1].
*   **Scale Regularization:** The threshold $\rho = 0.1$ must be chosen relative to the scene scale. If $\rho$ is too small, splats are overly constrained; if too large, they may expand beyond the mesh surface [S1].

## Subtopics

### [Budget-Centered Training](9682-budget-centered-training.md)
Constrains primitive count to a target budget $N^*$ using a redundancy map, eliminating the need for pruning.

### [Coarse-to-fine multi-resolution densification](15569-coarse-to-fine-multi-resolution-densification.md)
Allocates optimization iterations across resolutions based on frequency energy to decouple global coverage from local refinement.

## Operating characteristics
*   **Time Complexity:** Similar to standard 3DGS per iteration, but with additional overhead for mesh intersection queries (for projection and normal consistency) and mesh-based sampling during densification [S1].
*   **Memory Complexity:** Requires storing the mesh geometry ($V, F$) in addition to Gaussian parameters [S1].
*   **Performance:** Evaluated on Mip-NeRF360 and Deep Blending datasets. Trained for 30k iterations [S1].
*   **Strengths:** Improves alignment with explicit mesh geometry, prevents Gaussian drift, and reduces noise on flat surfaces [S1].
*   **Limitations:** Requires an input mesh. Performance depends on mesh quality (decimation, normals) [S1].

## Background
The method originates from **MeshGS: Adaptive Mesh-Aligned Gaussian Splatting for High-Quality Rendering** [S1]. It builds upon the original 3D Gaussian Splatting [22] and SuGaR [13], which also bind Gaussians to meshes. MeshGS introduces specific losses (normal consistency, projection, scale regularization) and a mesh-aware densification strategy to better align Gaussians with the surface, particularly for large-scale scenes [S1].

## Sources
[S1] MeshGS: Adaptive Mesh-Aligned Gaussian Splatting for High-Quality Rendering, https://arxiv.org/abs/2410.08941v1, fetched 2026-10-26

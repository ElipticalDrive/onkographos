# Training Objective and Densification

Also called: MeshGS Training, Tightly/Loosely-bound Training

## Overview
This method defines the loss function and densification strategy for MeshGS (Adaptive Mesh-Aligned Gaussian Splatting), a technique that integrates explicit mesh geometry into the 3D Gaussian Splatting optimization pipeline [S1]. It solves the problem of Gaussian primitives drifting away from the underlying surface geometry during standard differentiable rendering training [S1]. Unlike standard 3D Gaussian Splatting which relies solely on image reconstruction loss, this method introduces mesh-aligned constraints (normal consistency, scale regularization, and projection loss) to keep a subset of tightly-bound Gaussians anchored to the mesh, while allowing loosely-bound Gaussians to follow standard densification rules [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Current set of Gaussian primitives $G$, partitioned into tightly-bound splats $G^t$ and loosely-bound splats $G^l$ [S1].
*   A mesh representation $M$ consisting of faces $F$ and vertices $V$ [S1].
*   Ground truth images $I_i$ [S1].
*   Hyperparameters: $\lambda_{img}=0.001$, $\lambda_{nc}=0.1$, $\lambda_{min}=0.1$, $\lambda_{max}=10$, $\lambda_{proj}=50$, threshold $\rho=0.1$, distance threshold $d_{th}=0.01$ [S1].

**Outputs:**
*   Updated Gaussian attributes (position, scale, rotation, opacity, SH coefficients) after gradient descent [S1].
*   Updated partition of $G$ into $G^t$ and $G^l$ based on distance to mesh [S1].

### Data Structures
*   **Gaussian Primitive $i$**:
    *   $P_i \in \mathbb{R}^3$: Center position.
    *   $S_i = (s_1, s_2, s_3) \in \mathbb{R}^3$: Scale parameters [S1].
    *   $R_i \in \mathbb{R}^{3 \times 3}$: Rotation matrix [S1].
    *   $n_i \in \mathbb{R}^3$: Estimated normal vector [S1].
*   **Mesh Face $j$**:
    *   $v_j \in \mathbb{R}^3$: Vertex associated with the face (used in projection formula) [S1].
    *   $f_j \in \mathbb{R}^3$: Face normal vector [S1].

### Method Steps

1.  **Partitioning**: Classify each Gaussian $i$ into $G^t$ or $G^l$ based on its distance to the mesh surface. If the distance is less than $d_{th}=0.01$, it is tightly-bound ($G^t$); otherwise, it is loosely-bound ($G^l$) [S1].
2.  **Rendering**: Render the image $\hat{I}_i$ from the current Gaussian set using standard differentiable splatting [S1].
3.  **Loss Computation**: Calculate the total loss $L$ as the sum of image loss, normal consistency loss, scale regularization loss, and projection loss [S1]:
    $$ L = L_{img} + \lambda_{nc} L_{nc} + L_{scale} + \lambda_{proj} L_{proj} $$
4.  **Gradient Update**: Perform gradient descent on the Gaussian parameters using $L$ [S1].
5.  **Densification**:
    *   For $G^l$: Apply the standard 3DGS densification strategy (clone/split based on position gradients) [S1].
    *   For $G^t$: Apply mesh-aligned densification. Identify the closest mesh triangle to the Gaussian. Perform cloning or splitting by sampling new points from that triangle to initialize new Gaussians [S1].
        *   **Cloning**: Copy additional attributes (opacity, SH coefficients, etc.) from the parent to the child [S1].
        *   **Splitting**: Divide the scale of the parent by a factor of 1.6 to initialize the children [S1].

### Formulas

**Image Loss** [S1]:
$$ L_{img} = (1-\lambda_{img})L_{1}(\hat{I}_{i},I_{i}) + \lambda_{img}SSIM(\hat{I}_{i}, I_{i}) $$
Where $\hat{I}_i$ is the rendered image, $I_i$ is the ground truth image, and $\lambda_{img}$ is the SSIM weight [S1].

**Normal Consistency Loss** [S1]:
$$ L_{nc} = \sum_{i \in G^{t},f \in F} (1 - n_{i} \cdot n_{f}) $$
Where $n_i$ is the estimated normal of the tightly-bound Gaussian and $n_f$ is the normal of the corresponding mesh face [S1].

**Scale Regularization Loss** [S1]:
$$ L_{scale} = \sum_{i \in G^{t}}(\lambda_{min}|\text{min}(s_{1}, s_{2}, s_{3})| + \lambda_{max}|\text{max}(s_{1}, s_{2}, s_{3}) - \rho|) $$
Where $S_i = (s_1, s_2, s_3)$ are the scale parameters, $\lambda_{min}$ and $\lambda_{max}$ are weights, and $\rho$ is the target maximum scale threshold [S1].

**Projection Loss** [S1]:
$$ s_{i} = P_{i} + ((P_{i} - v_{j}) \cdot f_{j}) \cdot f_{j} $$
$$ L_{proj} = \sum_{i \in G^{t}}\parallel s_{i} - P_{i} \parallel _{2} $$
Where $s_i$ is the projection of the Gaussian center $P_i$ onto the mesh surface defined by vertex $v_j$ and face normal $f_j$ [S1].

**Normal Estimation** [S1]:
To estimate $n_i$ for a tightly-bound Gaussian:
1.  Identify the axis corresponding to the minimum scale value in $S_i$ [S1].
2.  Apply the rotation matrix $R_i$ to this axis vector to transform it into world coordinates [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def meshgs_training_step(gaussians, mesh, images, cameras, hyperparams, optimizer):
    # 1. Partition Gaussians based on distance to mesh surface [G]
    G_tight = []
    G_loose = []
    for g in gaussians:
        # [G] Compute Euclidean distance from g.P to mesh surface
        dist = compute_distance_to_mesh(g.P, mesh)
        if dist < hyperparams['d_th']:
            G_tight.append(g)
        else:
            G_loose.append(g)

    # 2. Render image using standard differentiable splatting [G]
    # [G] Perform alpha blending of Gaussians through cameras
    rendered_images = render_splats(gaussians, cameras)

    # 3. Compute Losses
    loss_img = (1 - hyperparams['lambda_img']) * l1_loss(rendered_images, images) + \
               hyperparams['lambda_img'] * ssim_loss(rendered_images, images)

    loss_nc = 0.0
    for g in G_tight:
        # Estimate normal: identify min scale axis, apply rotation matrix [S1]
        min_axis_idx = argmin(g.S)
        local_normal = identity_matrix[:, min_axis_idx]
        world_normal = g.R @ local_normal
        # [G] Find closest mesh face normal to g.P
        closest_face_normal = get_closest_face_normal(g.P, mesh)
        loss_nc += (1.0 - dot(world_normal, closest_face_normal))

    loss_scale = 0.0
    for g in G_tight:
        s_min = min(g.S)
        s_max = max(g.S)
        loss_scale += hyperparams['lambda_min'] * abs(s_min) + \
                      hyperparams['lambda_max'] * abs(s_max - hyperparams['rho'])

    loss_proj = 0.0
    for g in G_tight:
        # Project center to mesh face plane [S1]
        # [G] Find closest mesh face j with vertex v_j and normal f_j
        closest_face = get_closest_face(g.P, mesh)
        v = closest_face.vertex
        n_f = closest_face.normal
        projection = g.P + dot(g.P - v, n_f) * n_f
        loss_proj += norm(projection - g.P)

    total_loss = loss_img + hyperparams['lambda_nc'] * loss_nc + loss_scale + hyperparams['lambda_proj'] * loss_proj

    # 4. Backpropagate and Update [G]
    total_loss.backward()
    optimizer.step()

    # 5. Densification
    # Loosely-bound: Standard 3DGS densification [S1]
    # [G] Apply gradient-based clone/split to G_loose
    G_loose = densify_loose(G_loose)

    # Tightly-bound: Mesh-aligned densification [S1]
    new_tight = []
    for g in G_tight:
        # [G] Check gradient magnitude threshold
        if should_densify(g):
            # [G] Find closest mesh triangle to g.P
            triangle = get_closest_triangle(g.P, mesh)
            # Random sampling from the triangle face [S1]
            new_pos = sample_point_from_triangle(triangle)
            new_g = Gaussian()
            new_g.P = new_pos
            # Cloning: copy attributes; Splitting: scale / 1.6 [S1]
            # [G] Determine clone vs split based on gradient criteria
            if is_clone(g):
                new_g.S = g.S
                new_g.R = g.R
                new_g.opacity = g.opacity
                new_g.SH = g.SH
            else:
                new_g.S = g.S / 1.6
                new_g.R = g.R
                new_g.opacity = g.opacity
                new_g.SH = g.SH
            new_tight.append(new_g)
    G_tight.extend(new_tight)

    gaussians = G_tight + G_loose
    return gaussians, total_loss
```

### Edge Cases and Pitfalls
Not given in the sources.

## Subtopics

### [Budget-Centered Training](9682-budget-centered-training.md)
Budget-Centered Training (BCT) is a training strategy for 3D Gaussian Splatting that initializes and constrains the primitive count to the "knee" of the scene's capacity floor curve ($N^*$), ensuring the model is born at the optimal size for a target quality rather than growing large and being pruned later. It differs from standard densification pipelines by replacing gradient-based pruning signals with a redundancy map ($\theta$) and by treating the primitive budget as a hard constraint during the optimization phase, thereby eliminating wasted computation on primitives that will eventually be removed.

### [Coarse-to-fine multi-resolution densification](15569-coarse-to-fine-multi-resolution-densification.md)
Coarse-to-fine multi-resolution densification is a training strategy for 3D Gaussian Splatting that dynamically allocates optimization iterations across different image resolutions based on the image's frequency energy density. It solves the problem of premature convergence to local optima and inefficient spatial diffusion caused by applying full-resolution supervision during the early global spread phase. Unlike [Budget-Centered Training](9682-budget-centered-training.md), which manages Gaussian count via budget constraints, this method manages the resolution of supervision to decouple global coverage (split operations) from local refinement (clone operations).

## Operating characteristics

*   **Training Duration**: The method is trained for 30,000 iterations [S1].
*   **Performance**: Designed for high-quality rendering on large-scale scenes (Mip-NeRF360, Deep Blending) where explicit mesh geometry is available or extracted [S1].
*   **Strengths**: Prevents Gaussian drift from the surface, ensuring better geometry alignment and potentially higher fidelity in texture and shape reconstruction compared to unconstrained 3DGS [S1].
*   **Limitations**: Relies on the quality of the input mesh [S1].

## Background

*   **Origin**: This method is described in "MeshGS: Adaptive Mesh-Aligned Gaussian Splatting for High-Quality Rendering" [S1].
*   **History**: It builds upon the original 3D Gaussian Splatting [22] and integrates concepts from mesh-based representations like SuGaR [13] and LTM [7], but introduces a specific hybrid densification strategy that distinguishes between tightly-bound and loosely-bound primitives [S1].
*   **Usage**: Used for high-quality rendering of large-scale real-world scenes where both photorealistic appearance and geometric accuracy are required [S1].

## Sources

[S1] MeshGS: Adaptive Mesh-Aligned Gaussian Splatting for High-Quality Rendering, https://arxiv.org/abs/2410.08941v1, fetched 2026-10-26

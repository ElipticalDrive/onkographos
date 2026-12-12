# Neural Deformation Field

Also called: non-rigid deformation network

## Overview
The Neural Deformation Field (NDF) is a method for modeling non-rigid, time-varying deformations in neural radiance fields by predicting per-point displacements in canonical space [S1, unofficial]. It solves the limitation of Linear Blend Skinning (LBS), which only accounts for rigid transformations, by allowing arbitrary non-rigid motion conditioned on pose and spatial coordinates [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A point in the observed (deformed) space $\mathbf{x}_t$, the target pose $\theta_t$, and the signed height indicator $\tilde{h}$ [S1, unofficial].
*   **Output:** The canonical point $\mathbf{x}_c$ and the displacement vector $\Delta$ [S1, unofficial].

**Data Structures:**
*   **Signed Height Indicator ($\tilde{h}$):** A vector constructed from the 2D UV coordinates $[u, v]$ of the point on the mesh surface and the signed distance $\bar{d}$ [S1, unofficial].
    *   $\bar{d}$ is calculated by projecting $\mathbf{x}_t$ onto the mesh surface at $\mathbf{x}_0$, obtaining direction $\tilde{\mathbf{r}} = \mathbf{x}_t - \mathbf{x}_0$, and computing $\bar{d} = \text{sign}(\tilde{\mathbf{r}} \cdot \tilde{\mathbf{n}}) \|\tilde{\mathbf{r}}\|_2$, where $\tilde{\mathbf{n}}$ is the surface normal at $\mathbf{x}_0$ [S1, unofficial].
*   **Neural Network ($F_\Delta$):** An MLP that takes position-encoded $\tilde{h}$ and pose $\theta_t$ as input to predict $\Delta$ [S1, unofficial].

**Steps:**
1.  Compute the inverse LBS deformation of the observed point: $\mathbf{x}_{\text{lbs}} = \text{LBS}^{-1}(\mathbf{x}_t)$ [S1, unofficial].
2.  Project $\mathbf{x}_t$ onto the mesh surface to find $\mathbf{x}_0$ and extract UV coordinates $[u, v]$ [S1, unofficial].
3.  Compute the direction $\tilde{\mathbf{r}} = \mathbf{x}_t - \mathbf{x}_0$ and signed distance $\bar{d} = \text{sign}(\tilde{\mathbf{r}} \cdot \tilde{\mathbf{n}}) \|\tilde{\mathbf{r}}\|_2$ [S1, unofficial].
4.  Construct the signed height indicator $\tilde{h} = [u, v, \bar{d}]$ [S1, unofficial].
5.  Apply position encoding $\phi(\cdot)$ to $\tilde{h}$ [S1, unofficial].
6.  Predict displacement $\Delta$ using the neural network: $\Delta = F_\Delta(\phi(\tilde{h}), \theta_t)$ [S1, unofficial].
7.  Compute the canonical point: $\mathbf{x}_c = \mathbf{x}_{\text{lbs}} + \Delta$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_canonical_point(x_t, theta_t, mesh_surface, mesh_normals):
    # 1. Inverse LBS deformation
    x_lbs = inverse_lbs(x_t)
    # 2. Project to mesh surface
    x_0 = project_to_mesh(x_t, mesh_surface)
    u, v = get_uv_coordinates(x_t, mesh_surface)
    # 3. Direction and signed distance
    r_tilde = x_t - x_0
    n_tilde = get_normal_at(x_0, mesh_normals)
    d_bar = sign(dot(r_tilde, n_tilde)) * norm(r_tilde, 2)
    # 4. Signed height indicator
    h_tilde = [u, v, d_bar]
    # 5. Position encoding
    h_encoded = position_encoding(h_tilde)
    # 6. Neural displacement prediction
    delta = F_delta(h_encoded, theta_t)
    # 7. Canonical point
    x_c = x_lbs + delta
    return x_c, delta
```

**Parameters:**
*   $\phi(\cdot)$: Position encoding function [S1, unofficial].
*   $\theta_t$: Target pose parameters [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Points classified as static background (nearest SMPL vertex exceeds threshold) are assigned zero bone weight and one background weight, bypassing the deformation network [S1, unofficial].

## Subtopics

### [Dynamic Point Field Deformation](14823-dynamic-point-field-deformation.md)
Dynamic Point Field Deformation (DPF) is a variant that models non-rigid, time-varying deformations in point-based radiance fields by predicting translation between a canonical space point cloud and a deformed space point cloud using a neural network. It solves the problem of animating static neural point clouds without relying on rigid body assumptions or human-specific priors like SMPL. Unlike cage-based or linear blend skinning methods, DPF generalizes to arbitrary objects and enables fine-level complex deformation through user-defined or algorithmically extracted key points.

### Geometry Editing via Normal Compensation
This variant addresses the consistency of learnable signed distances when deforming a neural implicit field via a mesh scaffold [S2]. It maintains local consistency by compensating the rotation of the surface normal to the learnable signed indicator $\tilde{h}(\mathbf{x})$ [S2]. The compensated signed indicator is calculated as:
$$ \tilde{h}'(\mathbf{x}) = \tilde{h}(\mathbf{x}) + \delta h_{\mathbf{x}} $$
where $\delta h_{\mathbf{x}}$ is the relative difference of the vertex normal (averaged from nearby surface normals) from the original mesh to the deformed mesh [S2].

## Operating characteristics
Not given in the sources.

## Background
The Neural Deformation Field was introduced in "UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing" [S1, unofficial]. It extends previous methods that relied on baking polygon meshes from pre-trained neural fields, which required manual parameter tuning [S1, unofficial]. The NDF approach jointly optimizes the geometry field with other components from scratch [S1, unofficial].

## Sources
[S1] UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing, https://doi.org/10.48550/arXiv.2304.06969, fetched 2026-10-29 (unofficial)
[S2] NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, https://doi.org/10.1007/978-3-031-19787-1_34, fetched 2026-10-26

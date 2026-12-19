# Neural Deformation Field

Also called: non-rigid deformation network

## Overview
The Neural Deformation Field (NDF) is a method for modeling non-rigid, time-varying deformations in neural radiance fields by predicting per-point displacements in canonical space [S1, unofficial]. It solves the problem of animating static neural representations without relying on rigid body assumptions or human-specific priors like SMPL [S1, unofficial].

## How it works
The method operates on the principle of canonical space warping, building on [Deformation Field Parametrization](12731-deformation-field-parametrization.md) [G]. A static canonical volume $\mathbf{V}_0$ is defined [G]. For any query point $\mathbf{x}$ in world space at time $t$, a deformation field $\mathbf{D}$ computes the corresponding canonical coordinate $\mathbf{x}_0$ [G].

**Inputs and Outputs:**
*   **Input:** World space point $\mathbf{x}_t$ at time $t$, target pose $\theta_t$, and signed height indicator $\tilde{h}$ [S1, unofficial].
*   **Output:** Canonical space point $\mathbf{x}_c$ [S1, unofficial].

**Data Structures:**
*   **Signed Height Indicator ($\tilde{h}$):** A 3D vector $[u, v, \bar{d}]$ [S1, unofficial].
    *   $[u, v]$: 2D coordinate of $\mathbf{x}$ on the UV map [S1, unofficial].
    *   $\bar{d}$: Signed distance from $\mathbf{x}$ to the mesh surface [S1, unofficial].
*   **Neural Network ($F_\Delta$):** An MLP that predicts displacement $\Delta$ [S1, unofficial].

**Step-by-Step Method:**
1.  **Calculate Signed Distance ($\bar{d}$):** Project $\mathbf{x}_t$ onto the mesh surface at $\mathbf{x}_0$ [S1, unofficial]. Calculate the direction vector $\tilde{\mathbf{r}} = \mathbf{x}_t - \mathbf{x}_0$ [S1, unofficial]. Given the surface normal $\tilde{\mathbf{n}}$ at $\mathbf{x}_0$, compute:
    $$ \bar{d} = \text{sign}(\tilde{\mathbf{r}} \cdot \tilde{\mathbf{n}}) \|\tilde{\mathbf{r}}\|_2 $$
    [S1, unofficial]
2.  **Construct Signed Height Indicator ($\tilde{h}$):** Combine the UV coordinates and signed distance:
    $$ \tilde{h} = [u, v, \bar{d}] $$
    [S1, unofficial]
3.  **Encode Indicator:** Apply a position encoding function $\phi(\cdot)$ to $\tilde{h}$:
    $$ \text{encoded\_h} = \phi(\tilde{h}) $$
    [S1, unofficial]
4.  **Predict Displacement ($\Delta$):** Pass the encoded indicator and target pose $\theta_t$ through the neural deformation network $F_\Delta$:
    $$ \Delta = F_\Delta(\phi(\tilde{h}), \theta_t) $$
    [S1, unofficial]
5.  **Compute Canonical Point ($\mathbf{x}_c$):** Combine the inverse Linear Blend Skinning (LBS) deformation with the neural displacement:
    $$ \mathbf{x}_c = \text{LBS}^{-1}(\mathbf{x}_t) + \Delta $$
    [S1, unofficial]

**Parameters:**
*   $\theta_t$: Target pose parameters [S1, unofficial].
*   $\phi(\cdot)$: Position encoding function (e.g., Fourier features) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Static Background:** If the distance between a point and its nearest SMPL vertex exceeds a threshold, the point is classified as static background [S1, unofficial]. In this case, bone weight is set to zero, background weight to one, and no deformation is applied [S1, unofficial].

## Subtopics

### [Dynamic Point Field Deformation](14823-dynamic-point-field-deformation.md)
Dynamic Point Field Deformation (DPF) is a method for modeling non-rigid, time-varying deformations in point-based radiance fields by predicting the translation between a canonical space point cloud and a deformed space point cloud using a neural network. It solves the problem of animating static neural point clouds without relying on rigid body assumptions or human-specific priors like SMPL. Unlike cage-based or linear blend skinning methods, DPF generalizes to arbitrary objects and enables fine-level complex deformation through user-defined or algorithmically extracted key points.

### Geometry Editing via Normal Compensation
Deforming a neural implicit field by deforming the mesh scaffold while maintaining local consistency of learnable signed distances [S2]. To achieve this, the rotation of the surface normal is compensated in the learnable signed indicator $\tilde{h}(x)$ [S2]. The compensated signed indicator is calculated as:
$$ \tilde{h}'(x) = \tilde{h}(x) + \delta h_x $$
where $\delta h_x$ is the relative difference of vertex normal (averaged from nearby surface normal) from the original mesh to the deformed mesh [S2].

## Operating characteristics
Not given in the sources.

## Background
The Neural Deformation Field was introduced in "UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing" [S1, unofficial]. It addresses limitations of previous methods where polygon meshes were baked from pre-trained neural fields, which required manual and extensive parameter tuning [S1, unofficial]. The method jointly optimizes the geometry field with other components from scratch [S1, unofficial].

## Sources
[S1] UVA: Towards Unified Volumetric Avatar for View Synthesis, Pose rendering, Geometry and Texture Editing, https://doi.org/10.48550/arXiv.2304.06969, fetched 2026-10-29 (unofficial)
[S2] NeuMesh: Learning Disentangled Neural Mesh-Based Implicit Field for Geometry and Texture Editing, https://doi.org/10.1007/978-3-031-19787-1_34, fetched 2026-10-26

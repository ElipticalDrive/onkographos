# Focus+Context Visualization via Deformation

Also called: Feature Magnification, Interactive Deformation System

## Overview
Focus+Context Visualization via Deformation is an interactive technique that magnifies regions with higher color gradient magnitudes and shrinks the rest of a high-resolution volume dataset to fit within its original volume boundary, allowing users to inspect selected features in context on low-resolution displays [S1]. Unlike lens-based techniques or methods using binary discrimination of focus/context regions, this method allows varying extents of magnification and magnifies whole features without explicit feature specification by leveraging transfer function color boundaries [S1]. It builds on the principles of [Interaction](41-interaction.md) by mapping user-specified transfer functions and scaling factors into a deformation field that modifies the rendering geometry [G].

## How it works
The method operates by computing a spatial deformation field that stretches high-importance regions (defined by transfer function gradients) while compressing low-importance regions, subject to boundary constraints [S1].

**Inputs and Outputs:**
*   **Input:** High-resolution volume dataset $V$, user-specified transfer function $T$, scaling factor $s$ (interactive parameter, typically $s > 1.0$) [S1].
*   **Output:** Deformed grid coordinates $\mathbf{u}'$ and rendered image [S1].

**Data Structures:**
*   **Grid:** The volume is discretized into a regular grid of space cubes (voxels) [S1].
*   **Importance Map:** A scalar field $I(x,y,z)$ representing the importance of each cube, derived from color gradient magnitudes [S1].
*   **Deformation Field:** A vector field $\mathbf{d}(x,y,z)$ representing the displacement of each grid node [S1].
*   **Linear System:** A sparse matrix $A$ and vector $\mathbf{b}$ representing the energy minimization problem for smooth deformation [S1].

**Steps:**

1.  **Compute Importance Values:**
    For each space cube, calculate the importance value based on the transfer function [S1]. High importance is assigned to cubes covering features, specifically where the color gradient magnitude is high (sharp color boundaries) [S1].
    $$ I_{ijk} = \|\nabla T(V_{ijk})\| $$
    Where $\nabla T$ is the gradient of the transfer function applied to the volume data [S1].

2.  **Define Energy Function:**
    The goal is to find a deformation $\mathbf{u}'$ that minimizes distortion while satisfying the magnification constraint [S1]. The deformation minimizes distortion subject to boundary constraints [S1]. The smoothing term penalizes non-uniform deformation to avoid artifacts [S1]. The constraint term enforces the local scaling dictated by $s$ in high-importance regions [S1].

3.  **Solve Linear System:**
    The deformation is found by solving a linear system $A\mathbf{u}' = \mathbf{b}$ [S1]. The matrix $A$ encodes the smoothness constraints and boundary conditions [S1]. The vector $\mathbf{b}$ encodes the target displacements derived from the importance map and scaling factor $s$ [S1]. Because the importance map changes with the transfer function and edge flips may occur, $A$ changes frequently [S1]. A Conjugate Gradient (CNC) solver with GPU speedup is used instead of Cholesky decomposition for efficiency [S1].

4.  **Apply Deformation:**
    The grid nodes are displaced by $\mathbf{u}'$ [S1]. The volume is then rendered using the deformed grid coordinates [S1]. This ensures continuous deformation between neighboring cubes, avoiding smoothing artifacts between low and high-resolution regions [S1].

5.  **Iterate with Scaling Factor:**
    The user adjusts the scaling factor $s$ [S1]. The system monitors the total distortion $\Psi$ [S1]. If increasing $s$ causes $\Psi$ to increase rapidly (indicating that less important regions are already squeezed and edge flipping is imminent), the magnification stops [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def focus_context_deformation(volume_data, transfer_function, scaling_factor_s):
    # 1. Accept transfer function and compute importance map
    tf_output = transfer_function(volume_data)
    grad_x = np.gradient(tf_output, axis=0)
    grad_y = np.gradient(tf_output, axis=1)
    grad_z = np.gradient(tf_output, axis=2)
    importance_map = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)

    # 2. Define target displacements based on importance and scaling factor s
    max_imp = np.max(importance_map)
    target_displacements = np.zeros_like(volume_data.grid_nodes)
    for i, node in enumerate(volume_data.grid_nodes):
        imp = importance_map[node.coords]
        # Scale high-importance regions by s, compress others to fit boundary [G]
        scale = 1.0 + (scaling_factor_s - 1.0) * (imp / max_imp)
        target_displacements[i] = (scale - 1.0) * node.position

    # 3. Construct linear system matrix A for smoothness constraints [G]
    # Standard 3D Laplacian stencil for continuous deformation between cubes [G]
    dims = volume_data.grid_dimensions
    N = np.prod(dims)
    A = np.zeros((N, N))
    for x in range(dims[0]):
        for y in range(dims[1]):
            for z in range(dims[2]):
                idx = x * dims[1] * dims[2] + y * dims[2] + z
                A[idx, idx] = -26
                if x > 0: A[idx, idx - dims[1]*dims[2]] = 1
                if x < dims[0]-1: A[idx, idx + dims[1]*dims[2]] = 1
                if y > 0: A[idx, idx - dims[2]] = 1
                if y < dims[1]-1: A[idx, idx + dims[2]] = 1
                if z > 0: A[idx, idx - 1] = 1
                if z < dims[2]-1: A[idx, idx + 1] = 1

    # 4. Solve linear system using Conjugate Gradient method [S1]
    deformation_field = conjugate_gradient_solver(A, target_displacements)

    # 5. Check for rapid distortion increase to prevent edge flipping [S1]
    distortion_psi = np.linalg.norm(deformation_field)
    # Detect rapid increase in distortion as scaling factor increases [G]
    if distortion_psi > 1.5 * np.linalg.norm(target_displacements):
        deformation_field = np.clip(deformation_field, -0.5, 0.5)

    # 6. Apply deformation to grid nodes
    deformed_grid = volume_data.grid_nodes + deformation_field
    return deformed_grid

def conjugate_gradient_solver(A, b, max_iter=1000, tol=1e-6):
    x = np.zeros_like(b)
    r = b - A @ x
    p = r.copy()
    for _ in range(max_iter):
        Ap = A @ p
        pAp = p @ Ap
        if pAp == 0: break
        alpha = (r @ r) / pAp
        x += alpha * p
        r_new = r - alpha * Ap
        if np.linalg.norm(r_new) < tol: break
        r = r_new
        p = r + (r_new @ r_new) / (r @ r) * p
    return x
```

**Parameters:**
*   **Scaling factor $s$:** An interactive operator value used to adjust the degree of magnification. It is usually larger than 1.0 [S1].
*   **Rapid Distortion Increase:** The system must detect when distortion $\Psi$ increases rapidly [S1]. This indicates that less important regions are already well-squeezed and no more space is available for features [S1].

**Edge Cases and Pitfalls:**
*   **Edge Flipping:** If the scaling factor $s$ is increased too much, edge flipping occurs where less important regions are squeezed dramatically [S1].
*   **Matrix Updates:** Since the importance map changes with the transfer function, the coefficient matrix $A$ changes frequently [S1]. Using a solver that requires expensive factorization (like Cholesky) for every update is inefficient [S1].

## Subtopics

### Context-Preserving Exploration
A visualization technique that exposes features of interest (ROIs) in a volumetric dataset by enclosing them in a 3D envelope, displaying them in a distinctly different way from the surrounding contextual parts of the volume [S2, unofficial]. It involves painting a 3D envelope around features using free-hand or surface painting modes, adjusting MIDA range sliders for volume parts inside and outside the envelope to reveal specific tissues, and adjusting base colors for realism [S2, unofficial].

### Feature-Based Geometry Distortion
A technique where geometry is distorted to increase the relative size of features of interest, and occluding features may be moved aside [S3, unofficial]. The steps involve identifying features of interest, distorting geometry to increase their relative size, and moving aside occluding features [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Real-time performance is achieved using a Conjugate Gradient solver with GPU speedup, which is efficient even when the matrix $A$ changes frequently [S1].
*   **Memory Complexity:** Requires storage for the volume data, importance map, deformation field, and the sparse linear system matrix $A$ [S1].
*   **Strengths:** Allows varying extents of magnification; magnifies whole features without explicit feature specification; intuitive feature specification via transfer function color boundaries; minimizes distortion of features [S1].
*   **Limitations:** Limited by the original volume boundary; scaling factor must be carefully managed to avoid edge flipping; relies on transfer functions providing sharp color boundaries around features [S1].
*   **When to use:** When visualizing high-resolution datasets on low-resolution displays and the user needs to inspect specific features in context without losing the surrounding structure [S1].
*   **When not to use:** When features lack distinct color boundaries or when binary focus/context separation is sufficient [S1].

## Background
The method was introduced in the paper "Feature-Preserving Volume Data Reduction and Focus+Context Visualization" [S1]. It addresses the limitation of previous methods like [33] which used binary discrimination of focus and context regions, insufficient for magnifying features to different extents [S1]. The technique leverages the fact that transfer functions usually provide sharp color boundaries around features, allowing the system to set high importance values to space cubes covering these features [S1]. This makes feature specification easy and intuitive, especially for interior and non-regular features surrounded by homogeneous materials [S1].

## Sources
[S1] Feature-Preserving Volume Data Reduction and Focus+Context Visualization, https://academicweb.nd.edu/~cwang11/papers/tvcg11-fpdr.pdf, fetched 2026-10-27
[S2] Context-Preserving Volume Image Exploration Using A 3D Painting Metaphor, https://doi.org/10.32920/ryerson.14646888, fetched 2026-10-26 (unofficial)
[S3] Generalized Framework and Algorithms for Illustrative Visualization of Time-Varying Data on Unstructured Meshes, https://digital.library.unt.edu/ark:/67531/metadc838861/?q=illustrative volume rendering, fetched 2026-10-28 (unofficial)

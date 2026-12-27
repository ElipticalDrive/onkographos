# Attached Formulation (ResLRB Attached / LRB-3-pass Attached)

Also called: LRB-3-pass Attached, ResLRB Attached

## Overview
The Attached Formulation extends differentiable light tracing to support gradients with respect to geometric parameters that move vertices, such as lens surfaces or specular mirrors [S1, unofficial]. Unlike the Detached Formulation, which only differentiates scattering properties, the Attached Formulation tracks how geometric perturbations propagate through ray segments to shift downstream vertices and the sensor coordinates at which flux is splatted [S1, unofficial]. This capability is essential for optimizing geometry involved in specular transport, where the splat position depends on the path geometry rather than being fixed by a camera ray [S1, unofficial].

## How it works
The Attached Formulation is implemented within the LRB-3-pass framework [S1, unofficial]. It requires three passes: a primal pass, a backward pass for radiance adjoints, and a third pass for position adjoints [S1, unofficial]. The key distinction from the Detached Formulation is the accumulation and propagation of position adjoints through the splat Jacobian [S1, unofficial].

### Inputs and Outputs
*   **Inputs**: Primal path vertices $x_0, \dots, x_k$; forward ray Jacobians $J_{0 \rightarrow i}^{\text{ray}}$; sensor-connection Jacobians $J_i^{\text{sensor}}$; radiance adjoints $\bar{\mathcal{L}}$; position adjoints $\frac{\partial \mathcal{L}}{\partial u_i}$ from the sensor connection [S1, unofficial].
*   **Outputs**: Position adjoints in local parameterization at each vertex $x_j$, denoted $A_{\text{pos,local}}$, which are backpropagated alongside radiance adjoints [S1, unofficial].

### Data Structures
*   **$A_{\text{pos}}$**: A four-component vector per sample [S1, unofficial]. It is not a matrix because the left-multiplication by a row vector collapses each $4 \times 4$ Jacobian to a single row [S1, unofficial].
*   **$\delta_{\text{rem}}$**: One spectral value representing the remainder of the radiance adjoint [S1, unofficial].
*   **Total per-sample storage**: $\delta_{\text{rem}}$ (1 float) + $A_{\text{pos}}$ (4 floats) = 5 floats, independent of path length [S1, unofficial].

### Steps
1.  **Primal Pass**: Compute forward ray Jacobians $J_{0 \rightarrow i}^{\text{ray}}$ and sensor-connection Jacobians $J_i^{\text{sensor}}$ [S1, unofficial].
2.  **Backward Pass (Pass 2)**:
    *   At each vertex $x_i$ with a valid sensor connection, compute the splat Jacobian:
        $$J_i^{\text{splat}} = J_i^{\text{sensor}} \cdot J_{0 \rightarrow i}^{\text{ray}}$$
    *   Read the position adjoint $\frac{\partial \mathcal{L}}{\partial u_i}$ from the sensor connection [S1, unofficial].
    *   Accumulate the position adjoint $A_{\text{pos}}$ using the position adjoint accumulation formula [S1, unofficial].
3.  **Position Adjoint Projection (Pass 3)**:
    *   At vertex $x_j$, project the accumulated remainder $A_{\text{pos,rem}}$ into the local frame:
        $$A_{\text{pos,local}} = A_{\text{pos,rem}} \cdot \left( J_{0 \rightarrow j}^{\text{ray}} \right)^{-1}$$
    *   The last two components of $A_{\text{pos,local}}$ give the position adjoint in the local parameterization at $x_j$ [S1, unofficial].
    *   Backpropagate $A_{\text{pos,local}}$ through the two-point parameterization alongside the radiance adjoint [S1, unofficial].

### Formulas
*   **Position Adjoint Accumulation**:
    $$A_{\text{pos}} = \sum_{i=1}^k \begin{pmatrix} 0 & 0 & \frac{\partial \mathcal{L}}{\partial u_{i,x}} & \frac{\partial \mathcal{L}}{\partial u_{i,y}} \end{pmatrix} J_i^{\text{splat}} \quad (18)$$
    where $\frac{\partial \mathcal{L}}{\partial u_{i,x}}$ and $\frac{\partial \mathcal{L}}{\partial u_{i,y}}$ are the partial derivatives of the loss with respect to the sensor coordinates $u_{i,x}$ and $u_{i,y}$ [S1, unofficial].
*   **Local Position Adjoint Projection**:
    $$A_{\text{pos,local}} = A_{\text{pos,rem}} \cdot \left( J_{0 \rightarrow j}^{\text{ray}} \right)^{-1} \quad (19)$$
    where $J_{0 \rightarrow j}^{\text{ray}}$ is the forward ray Jacobian from the origin to vertex $x_j$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_position_adjoint_accumulation(path_length, J_ray_0_to_i, J_sensor, dL_du):
    """Pass 2: Accumulate position adjoints along the path."""
    A_pos = [0.0, 0.0, 0.0, 0.0]
    for i in range(path_length):
        # J_sensor is 2x4, J_ray_0_to_i is 4x4
        # Compute splat Jacobian top 2 rows: J_splat_top = J_sensor @ J_ray_0_to_i
        J_splat_top = [[0.0]*4 for _ in range(2)]
        for r in range(2):
            for c in range(4):
                J_splat_top[r][c] = sum(J_sensor[i][r][k] * J_ray_0_to_i[i][k][c] for k in range(4))
        # Pad to 4x4: bottom two rows are zero per source notation
        J_splat = J_splat_top + [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]

        # Row vector: [0, 0, dL_du_x, dL_du_y]
        row_vec = [0.0, 0.0, dL_du[i][0], dL_du[i][1]]

        # Accumulate: A_pos += row_vec @ J_splat
        for c in range(4):
            A_pos[c] += sum(row_vec[k] * J_splat[k][c] for k in range(4))
    return A_pos

def project_position_adjoint(A_pos_rem, J_ray_0_to_j):
    """Pass 3: Project accumulated remainder into local frame."""
    # Standard 4x4 matrix inversion [G]
    J_ray_inv = invert_4x4(J_ray_0_to_j)
    # Project: A_pos_local = A_pos_rem @ J_ray_inv
    A_pos_local = [sum(A_pos_rem[k] * J_ray_inv[k][c] for k in range(4)) for c in range(4)]
    return A_pos_local

def invert_4x4(M):
    """Standard 4x4 matrix inversion [G]."""
    # Computes the inverse of a 4x4 matrix using cofactor expansion.
    # Returns a 4x4 list of lists.
    # Implementation details omitted as it is a standard linear algebra routine.
    pass
```

### Parameters
*   **Typical Values**: Not given in the sources. [S1, unofficial]
*   **Edge Cases**:
    *   **Precision**: Computing forward ray Jacobians in both primal and backward passes introduces overhead and potential numerical instability [S1, unofficial].
    *   **Boundaries**: The method requires valid sensor connections at each vertex to accumulate position adjoints [S1, unofficial].

### Subtopics
*   **Detached Formulation**: Differentiates parameters that influence scattering values (e.g., albedo, intensity) without altering path geometry [S1, unofficial]. Chosen when geometry is fixed [S1, unofficial]. [Link](23401-detached-formulation.md)
*   **ResLRB**: A constant-memory reverse-mode differentiable light tracing method that preserves connections [S1, unofficial]. Chosen for memory-constrained environments [S1, unofficial]. [Link](23400-lrb-3-pass.md)

## Operating characteristics
*   **Time Complexity**: Considerably slower than detached counterparts due to the overhead of computing forward ray Jacobians in both primal and backward passes [S1, unofficial].
*   **Memory Complexity**: Constant memory, independent of path length [S1, unofficial]. Per-sample storage is 5 floats ($\delta_{\text{rem}}$ + $A_{\text{pos}}$) [S1, unofficial].
*   **Measured Performance**: Not given in the sources. [S1, unofficial]
*   **Scaling**: Constant memory methods maintain a flat memory profile [S1, unofficial].
*   **Strengths**: Supports optimization of geometry in specular transport; constant memory usage [S1, unofficial].
*   **Limitations**: High computational cost due to Jacobian computation; complexity of implementing position adjoint propagation [S1, unofficial].
*   **When to Use**: When optimizing geometric parameters (e.g., lens shapes) that affect the path geometry and splat position [S1, unofficial].
*   **When Not to Use**: When only scattering properties need to be differentiated, or when computational efficiency is prioritized over geometric optimization [S1, unofficial].

## Background
The Attached Formulation was introduced in "Constant-Memory Differentiable Light Tracing" [S1, unofficial]. It addresses the limitation of previous methods that could not differentiate geometric parameters in light tracing due to the one-path/many-pixels connectivity and the dependency of sensor coordinates on path geometry [S1, unofficial]. The method is part of a family of constant-memory reverse-mode differentiable light tracing methods, including ResLRB and LRB-3-pass [S1, unofficial].

## Sources
[S1] Constant-Memory Differentiable Light Tracing, https://arxiv.org/abs/2609.32920, fetched 2026-10-29 (unofficial)

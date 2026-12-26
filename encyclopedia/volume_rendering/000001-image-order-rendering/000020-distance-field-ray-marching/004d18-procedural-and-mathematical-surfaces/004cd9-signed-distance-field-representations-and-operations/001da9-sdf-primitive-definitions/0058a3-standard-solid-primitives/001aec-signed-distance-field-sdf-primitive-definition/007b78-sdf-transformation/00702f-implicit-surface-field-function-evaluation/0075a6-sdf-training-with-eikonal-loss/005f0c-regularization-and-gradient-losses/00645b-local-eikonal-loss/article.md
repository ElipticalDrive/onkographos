# Local Eikonal Loss

Also called: Lle

## Overview
Local Eikonal Loss (Lle) is a regularization term for Signed Distance Field (SDF) representations that enforces the Eikonal equation ($||\nabla f|| = 1$) specifically at the centers of active voxels in a hierarchical grid [S1, unofficial]. It replaces dense random coordinate sampling with a local Eikonal constraint applied at voxel centers after level $L > 9$ [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: A hierarchical voxel grid where each active voxel $v$ has a center $c_v$ and eight corner SDF values $geo_v = \{f_{i,j,k} \mid i,j,k \in \{0,1\}\}$ [S1, unofficial].
*   **Output**: A scalar loss value $L_{le}$ representing the deviation of the gradient magnitude from unity at voxel centers [S1, unofficial].

**Data Structures**
*   **Voxel Grid**: Hierarchical parent-child structure containing active voxels [S1, unofficial].
*   **Corner Values**: The SDF values at the 8 corners are accessed directly for analytical differentiation [S1, unofficial].

**Steps**
1.  **Eligibility Check**: Identify active voxels $v$ in the hierarchy [S1, unofficial].
2.  **Sampling Probability**: For each eligible voxel, evaluate the loss with probability $p=0.5$ [S1, unofficial]. If evaluated, scale the weight by $1/p = 2$ to maintain the expected contribution matching $\lambda_{le}$ [S1, unofficial].
3.  **Gradient Computation**: Compute the spatial gradient $\nabla_x f(c_v)$ analytically by differentiating the trilinear interpolation function of the eight corner SDF values [S1, unofficial].
    *   The x-component $\frac{\partial f}{\partial x}$ is computed by averaging differences along the x-edges:
        $$ \frac{\partial f}{\partial x} \approx \frac{1}{4h_v} \sum_{j,k \in \{0,1\}} (f_{1,j,k} - f_{0,j,k}) $$
    *   Similarly, $\frac{\partial f}{\partial y}$ and $\frac{\partial f}{\partial z}$ are computed by averaging differences along the y and z edges respectively [S1, unofficial].
4.  **Loss Calculation**: Compute the squared error between the gradient magnitude and 1 for all evaluated voxels:
    $$ L_{le} = \frac{1}{N_{vox}} \sum_{i=1}^{N} (\|\nabla_x f(c_{v_i})\|_2 - 1)^2 $$
    where $N_{vox}$ is the total number of voxels including all parents and children, and $N$ is the number of voxels actually evaluated in the current step [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def local_eikonal_loss(corner_sdfs, voxel_sizes, total_voxel_count, iteration, lambda_le, scene_type):
    """
    Computes the Local Eikonal Loss for a hierarchical voxel grid.
    
    Args:
        corner_sdfs: List of arrays, each shape (2, 2, 2) containing f_{i,j,k}.
        voxel_sizes: List of floats h_v for each active voxel.
        total_voxel_count: N_vox, total active voxels including parents and children.
        iteration: Current training iteration.
        lambda_le: Weight for the loss term.
        scene_type: Dataset identifier for activation window.
        
    Returns:
        Scalar loss value.
    """
    # Activation window check based on evidence [S1, unofficial]
    if scene_type == "DTU":
        if not (6000 <= iteration <= 8000):
            return 0.0
    elif scene_type == "Tanks-and-Temples":
        if not (6000 <= iteration <= 10000):
            return 0.0
    # For other scenes or L <= 9, the loss is not applied [S1, unofficial]

    total_loss = 0.0
    
    # Iterate over all active voxels
    for idx in range(total_voxel_count):
        # Probability sampling: evaluate with 50% chance [S1, unofficial]
        if random.random() < 0.5:
            f = corner_sdfs[idx]
            h_v = voxel_sizes[idx]

            # x-component: average difference along x-edges [S1, unofficial]
            df_dx = 0.0
            for j in range(2):
                for k in range(2):
                    df_dx += (f[1, j, k] - f[0, j, k])
            df_dx /= (4.0 * h_v)

            # y-component: average difference along y-edges
            df_dy = 0.0
            for i_y in range(2):
                for k in range(2):
                    df_dy += (f[i_y, 1, k] - f[i_y, 0, k])
            df_dy /= (4.0 * h_v)

            # z-component: average difference along z-edges
            df_dz = 0.0
            for i_z in range(2):
                for j in range(2):
                    df_dz += (f[i_z, j, 1] - f[i_z, j, 0])
            df_dz /= (4.0 * h_v)

            # Gradient magnitude
            grad_mag = math.sqrt(df_dx**2 + df_dy**2 + df_dz**2)

            # Squared error from 1
            error = (grad_mag - 1.0)**2

            # Scale weight by 2 to compensate for 0.5 probability [S1, unofficial]
            total_loss += 2.0 * error

    # Normalize by total number of voxels including all parents and children [S1, unofficial]
    if total_voxel_count > 0:
        return (lambda_le / total_voxel_count) * total_loss
    return 0.0
```

**Parameters**
*   **Weight ($\lambda_{le}$)**: Typically $10^{-11}$ for DTU scenes [S1, unofficial].
*   **Activation Window**:
    *   DTU scenes: Iterations $6,000 \le \tau \le 8,000$ [S1, unofficial].
    *   Tanks-and-Temples: Iterations $6,000 \le \tau \le 10,000$ [S1, unofficial].
*   **Probability**: 0.5 [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Precision**: The analytical gradient assumes linear interpolation between corners [S1, unofficial].
*   **Boundaries**: Corner values must be retrieved correctly; if a corner lies outside the defined grid, appropriate padding or clamping is required [G].
*   **Degenerate Input**: If a voxel has zero size, the gradient computation fails [G]. Guard against division by zero in $h_v$ [G].

## Subtopics

### [Global Eikonal Loss](19124-global-eikonal-loss.md)
Enforces the Eikonal equation across a dense grid of samples rather than sparse voxel centers. It is the dense counterpart to Lle, ensuring unit gradient magnitude throughout the volume but with higher computational cost sensitive to resolution changes.

## Operating characteristics
*   **Time Complexity**: Linear with respect to the number of active voxels $N_{vox}$, reduced by the 0.5 sampling probability [S1, unofficial].
*   **Memory Complexity**: Minimal additional memory, only requiring storage of corner SDF values during the forward pass [G].
*   **Strengths**: Geometrically aligned with the voxel structure; stabilizes training in fine stages [S1, unofficial].
*   **Limitations**: Constrains gradients only at voxel centers [S1, unofficial].
*   **When to Use**: When using hierarchical voxel grids and computational resources are limited compared to dense sampling methods [G].
*   **When Not to Use**: When high-fidelity gradient information is required everywhere in the volume, not just at voxel centers [G].

## Background
Local Eikonal Loss was introduced in the context of video pose engines for 3D geometric perception, specifically in the Vipe framework [S1, unofficial]. It addresses the need for efficient regularization in sparse voxel rasterization for surface reconstruction, where dense sampling is prohibitive [S1, unofficial]. The method leverages the analytical properties of trilinear interpolation to compute gradients without numerical differentiation [S1, unofficial].

## Sources
[S1] SVRecon: Sparse Voxel Rasterization for Surface Reconstruction, https://doi.org/10.48550/arxiv.2511.17364, fetched 2026-10-26 (unofficial)

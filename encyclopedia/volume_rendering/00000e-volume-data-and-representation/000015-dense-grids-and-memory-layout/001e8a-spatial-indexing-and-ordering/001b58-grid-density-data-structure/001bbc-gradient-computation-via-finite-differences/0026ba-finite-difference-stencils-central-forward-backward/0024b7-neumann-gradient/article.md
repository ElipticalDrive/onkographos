# Neumann Gradient

Also called: 3D hyperplane approximation, 4D Linear Regression Gradient Estimation, Gradient estimation based on linear regression, Linear Regression Gradient Estimation, Neumann Gradient Estimation

## Overview
The Neumann Gradient is a gradient estimation method that approximates the scalar field's density function using a 3D regression hyperplane within a local neighborhood, minimizing the mean square error of 26 neighboring voxels weighted by a spherically symmetric function [S1, S3]. It solves the problem of voxel artifacts and directional bias inherent in simple finite differences, producing nearly isotropic gradients with reduced fringing artifacts [S2, unofficial][S3]. It differs from Central Differences by estimating the density function via linear regression rather than using simple linear differences between neighboring voxels, resulting in higher approximation quality and smoother appearance at the cost of increased computational effort [S1, S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar field grid $V$, a target voxel center $P = (x_0, y_0, z_0)$, and the grid spacing $h$ (assumed isotropic) [S3].
*   **Output:** The gradient vector $\nabla_f = [A, B, C]^T$ at $P$ [S3].

**Data Structures:**
The method operates on a $3 \times 3 \times 3$ neighborhood centered at $P$ [S3]. The 26 neighbors are indexed by offsets $(dx, dy, dz) \in \{-1, 0, 1\}^3 \setminus \{(0,0,0)\}$ [S3].

**Steps:**
1.  **Neighbor Selection:** Identify the 26 neighboring voxel positions $P_k = (x_k, y_k, z_k)$ relative to $P$ [S3]. For an isotropic grid with spacing $h$, the physical coordinates are:
    $$ x_k = x_0 + dx_k \cdot h, \quad y_k = y_0 + dy_k \cdot h, \quad z_k = z_0 + dz_k \cdot h $$
    where $(dx_k, dy_k, dz_k)$ iterates over all combinations of $\{-1, 0, 1\}$ excluding $(0,0,0)$ [S3].
2.  **Weight Calculation:** Compute the distance $d_k$ from the center $P$ to each neighbor $P_k$ in voxel units:
    $$ d_k = \sqrt{dx_k^2 + dy_k^2 + dz_k^2} $$
    The weight for each neighbor is inversely proportional to this distance:
    $$ w_k = \frac{1}{d_k} $$ [S3].
3.  **Coefficient Calculation:** Calculate the normalization constants $w_A, w_B, w_C, w_D$ based on the weights and unit coordinates:
    $$ w_A = \frac{1}{26} $$
    $$ w_B = \frac{1}{\sum_{k=0}^{26} w_k dx_k^2} $$
    $$ w_C = \frac{1}{26} $$
    $$ w_D = \frac{1}{\sum_{k=0}^{26} w_k dz_k^2} $$ [S3].
4.  **Gradient Component Computation:** Compute the components $A, B, C$ of the gradient vector:
    $$ A = w_A \sum_{k=0}^{26} w_k V(P_k) dx_k $$
    $$ B = w_B \sum_{k=0}^{26} w_k V(P_k) dy_k $$
    $$ C = w_C \sum_{k=0}^{26} w_k V(P_k) dz_k $$
    The final gradient is $\nabla_f = [A, B, C]^T$ [S3].
5.  **Optional Filtering:** The same weights can be used to filter the original voxel values for smoother rendering:
    $$ V_{filtered} = w_D \sum_{k=0}^{26} w_k V(P_k) $$ [S3].

*Alternative Convolution Formulation:*
The method can also be implemented as a convolution using $3 \times 3 \times 3$ masks normalized by a factor of $1/52$ [S2, unofficial].
For $\nabla_x$:
$$ \nabla_x := \frac{1}{52} \begin{pmatrix} -2 & 0 & 2 \\ -3 & 0 & 3 \\ -2 & 0 & 2 \end{pmatrix} \otimes \begin{pmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{pmatrix} \otimes \begin{pmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{pmatrix} $$ [S2, unofficial].
For $\nabla_y$:
$$ \nabla_y := \frac{1}{52} \begin{pmatrix} 2 & 3 & 2 \\ 0 & 0 & 0 \\ -2 & -3 & -2 \end{pmatrix} \otimes \begin{pmatrix} 3 & 6 & 3 \\ 0 & 0 & 0 \\ -3 & -6 & -3 \end{pmatrix} \otimes \begin{pmatrix} 2 & 3 & 2 \\ 0 & 0 & 0 \\ -2 & -3 & -2 \end{pmatrix} $$ [S2, unofficial].
For $\nabla_z$:
$$ \nabla_z := \frac{1}{52} \begin{pmatrix} -2 & -3 & -2 \\ -3 & -6 & -3 \\ -2 & -3 & -2 \end{pmatrix} \otimes \begin{pmatrix} 0 & 0 & 0 \\ 0 & 0 & 0 \\ 0 & 0 & 0 \end{pmatrix} \otimes \begin{pmatrix} 2 & 3 & 2 \\ 3 & 6 & 3 \\ 2 & 3 & 2 \end{pmatrix} $$ [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_neumann_gradient(grid, p_center, h):
    """
    Computes the gradient at p_center using Neumann's linear regression method.
    Returns gradient in density units per physical length.
    """
    x0, y0, z0 = p_center
    
    # Precompute sums for coefficients
    sum_w_x2 = 0.0
    sum_w_z2 = 0.0
    sum_w_vx = 0.0
    sum_w_vy = 0.0
    sum_w_vz = 0.0
    
    # Iterate over 3x3x3 neighborhood excluding center
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                
                # Use unit offsets for the regression formulation [G]
                x_k = dx
                y_k = dy
                z_k = dz
                
                # Sample neighbor. Boundary handling strategy (e.g., clamping) is application-specific [G]
                v_k = grid.sample(x0 + dx * h, y0 + dy * h, z0 + dz * h)
                
                # Distance in voxel units for weight calculation
                d_k = math.sqrt(dx*dx + dy*dy + dz*dz)
                if d_k == 0:
                    continue
                
                # Weight
                w_k = 1.0 / d_k
                
                # Accumulate sums for coefficients
                sum_w_x2 += w_k * x_k**2
                sum_w_z2 += w_k * z_k**2
                
                sum_w_vx += w_k * v_k * x_k
                sum_w_vy += w_k * v_k * y_k
                sum_w_vz += w_k * v_k * z_k

    # Number of neighbors is 26
    num_neighbors = 26
    
    # Calculate normalization constants
    w_A = 1.0 / num_neighbors
    w_B = 1.0 / sum_w_x2 if sum_w_x2 != 0 else 0.0
    w_C = 1.0 / num_neighbors
    w_D = 1.0 / sum_w_z2 if sum_w_z2 != 0 else 0.0
    
    # Calculate gradient components
    A = w_A * sum_w_vx
    B = w_B * sum_w_vy
    C = w_C * sum_w_vz
    
    # Convert from per-voxel to physical units
    A /= h
    B /= h
    C /= h
    
    return (A, B, C)
```

**Edge Cases and Pitfalls:**
*   **Boundary Handling:** When neighbors fall outside the volume domain, values must be handled. Common strategies include clamping to the nearest boundary voxel or zero-padding. Clamping preserves value continuity but may introduce bias. [G]
*   **Computational Cost:** The method has considerably high computational costs due to the 26-neighbor access and division operations. [S2, unofficial]
*   **Smoothing Artifacts:** The method produces smoother gradients, which can cause fading of small details. This may be undesirable in applications requiring high-frequency detail preservation, such as real medical applications. [S2, unofficial]

## Subtopics

### [Local 3D Regression Hyperplane Gradient Estimation](8300-local-3d-regression-hyperplane-gradient-estimation.md)
A high-quality gradient estimation method that approximates the gradient vector by fitting a local 3D regression hyperplane to the density function within a neighborhood. It differs from Central Differences by estimating the density function via regression rather than using simple linear differences between neighboring voxels, resulting in higher approximation quality at the cost of increased computational effort. Choose this when smooth specular effects are required and computational resources allow.

### [Feature-Aware Gradient Computation via Least Squares](20034-feature-aware-gradient-computation-via-least-squares.md)
This method computes gradients of scalar fields by solving a local linear least-squares problem using a fitting matrix derived from voxel neighbors, enabling feature-aware reconstruction. It sets itself apart from standard finite differences by using local spline approximation to produce gradients that respect feature orientation, unlike stencil methods that assume uniform connectivity. Choose this when feature orientation preservation is critical.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per voxel, but with a large constant factor due to 26 neighbor accesses and floating-point operations. [S2, unofficial]
*   **Memory Complexity:** $O(1)$ auxiliary memory per voxel. [G]
*   **Performance:** Considerably high computational costs. [S2, unofficial]
*   **Strengths:** Produces nearly isotropic gradients with less fringing artifacts. Smoother appearance in regions where gradient direction changes rapidly. [S2, unofficial][S3]
*   **Limitations:** High computational cost. Fades small details, which may be unacceptable for real medical applications. [S2, unofficial]
*   **When to Use:** High-quality offline rendering, non-photorealistic rendering where smoothness is preferred over detail. [S1][S2, unofficial]
*   **When Not to Use:** Real-time applications requiring high-frequency detail, medical applications where small details are critical. [S2, unofficial]

## Background
The Neumann Gradient was proposed by Neumann et al. as a method for gradient estimation in volume rendering [S3]. It is based on linear regression, approximating the density function in a local neighborhood with a 3D regression hyperplane [S3]. The method minimizes the error from 26 neighboring voxels weighted by a spherically symmetric function [S3]. It was introduced in the context of non-photorealistic volume rendering to improve the quality of surface normals and reduce artifacts [S1, S3].

## Sources
[S1] Fast Visualization of Object Contours by Non-Photorealistic Volume Rendering, https://doi.org/10.1111/1467-8659.00538, fetched 2026-11-01
[S2] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S3] PDF Volume illustration: nonphotorealistic rendering of volume models ..., https://www.csee.umbc.edu/~rheingan/pubs/volillus.tvcg01.pdf, fetched 2026-10-27
[S4] Imaging transforms for visualizing surfaces and volumes, https://doi.org/10.1007/bf03168529, fetched 2026-10-29

# Neumann Gradient

Also called: 3D hyperplane approximation, 4D Linear Regression Gradient Estimation, Gradient estimation based on linear regression, Linear Regression Gradient Estimation, Neumann Gradient Estimation

## Overview
The Neumann Gradient is a gradient estimation method for volume data that approximates the local density function using a 3D regression hyperplane fitted to 26 neighboring voxels [S1, S3]. It solves the problem of staircase artifacts and directional bias inherent in simple finite difference stencils by producing nearly isotropic gradients with reduced fringing [S2, unofficial]. Unlike simple finite differences, it estimates the density function via least-squares regression over a larger neighborhood, resulting in higher approximation quality and smoother specular effects at the cost of considerably high computational effort [S1][S2, unofficial][S3].

## How it works
The method estimates the gradient $\nabla V$ at a voxel center $\mathbf{p}_0 = (x_0, y_0, z_0)$ by fitting a plane $f(x,y,z) = Ax + By + Cz + D$ to the scalar field values in the surrounding $3 \times 3 \times 3$ neighborhood (excluding the center voxel) [S2, unofficial][S3].

### Inputs and Outputs
*   **Input**: A scalar volume $V$, a target voxel position $\mathbf{p}_0 = (x_0, y_0, z_0)$, and the voxel spacing $h$ (assumed isotropic) [G].
*   **Output**: The gradient vector $\nabla V = [A, B, C]^T$ at $\mathbf{p}_0$ [S3].

### Data Structures
The method operates on a $3 \times 3 \times 3$ grid of voxels centered at $\mathbf{p}_0$. Let the indices of the neighbors be $k \in \{1, \dots, 26\}$, corresponding to all integer offsets $(dx, dy, dz) \in \{-1, 0, 1\}^3 \setminus \{(0,0,0)\}$ [G].

### Formulas and Parameters
The gradient is derived by minimizing the weighted mean square error between the hyperplane and the voxel values [S1]. The weights $w_k$ are spherically symmetric, defined as the inverse distance from the center:
$$ w_k = \frac{1}{d_k} $$
where $d_k = \sqrt{dx_k^2 + dy_k^2 + dz_k^2}$ is the Euclidean distance of the $k$-th neighbor from the center [S3].

The plane coefficients are calculated as follows [S3]:
$$ A = w_A \sum_{k=1}^{26} w_k V_k x_k $$
$$ B = w_B \sum_{k=1}^{26} w_k V_k y_k $$
$$ C = w_C \sum_{k=1}^{26} w_k V_k z_k $$
$$ D = w_D \sum_{k=1}^{26} w_k V_k $$
where $V_k$ is the density value at the $k$-th neighbor, and $x_k, y_k, z_k$ are the relative coordinates scaled by $h$ [G].

The scaling factors are defined as [S3]:
$$ w_A = \frac{1}{26}, \quad w_C = \frac{1}{26} $$
$$ w_B = \frac{1}{\sum_{k=1}^{26} w_k x_k^2}, \quad w_D = \frac{1}{\sum_{k=1}^{26} w_k z_k^2} $$

Note: Source [S2, unofficial] provides explicit convolution masks for the gradient components, which are separable for $\nabla_y$ and $\nabla_z$ and non-separable for $\nabla_x$. These masks yield equivalent results to the regression formulation when normalized correctly [S2, unofficial].

### Pseudocode
The following implementation uses the regression formulation [S3], which is robust and explicitly defined.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def neumann_gradient(volume, x, y, z, h=1.0):
    """
    Computes the Neumann gradient at voxel (x, y, z).
    volume: 3D array of scalar values indexed as [z][y][x].
    x, y, z: integer coordinates of the center voxel.
    h: voxel spacing (isotropic).
    """
    sum_wvx = 0.0
    sum_wvy = 0.0
    sum_wvz = 0.0
    sum_wv = 0.0
    sum_wx2 = 0.0
    sum_wz2 = 0.0
    
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            for dz in [-1, 0, 1]:
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                
                # Boundary handling: clamp to volume bounds
                nx = max(0, min(len(volume[0][0]) - 1, x + dx))
                ny = max(0, min(len(volume[0]) - 1, y + dy))
                nz = max(0, min(len(volume) - 1, z + dz))
                
                val = volume[nz][ny][nx]
                
                # Relative coordinates scaled by h
                rx = dx * h
                ry = dy * h
                rz = dz * h
                
                # Distance and weight
                dist = math.sqrt(rx*rx + ry*ry + rz*rz)
                w_k = 1.0 / dist
                
                sum_wvx += w_k * val * rx
                sum_wvy += w_k * val * ry
                sum_wvz += w_k * val * rz
                sum_wv += w_k * val
                sum_wx2 += w_k * rx * rx
                sum_wz2 += w_k * rz * rz
                
    # Scaling factors
    w_A = 1.0 / 26.0
    w_C = 1.0 / 26.0
    w_B = 1.0 / sum_wx2 if sum_wx2 != 0 else 0.0
    w_D = 1.0 / sum_wz2 if sum_wz2 != 0 else 0.0
    
    # Gradient components
    A = w_A * sum_wvx
    B = w_B * sum_wvy
    C = w_C * sum_wvz
    
    return (A, B, C)
```

### Edge Cases and Pitfalls
*   **Boundary Handling**: The method requires 26 neighbors. At volume boundaries, neighbors are missing. Common strategies include zero-padding or clamping to the nearest boundary voxel [G]. Zero-padding can introduce artificial gradients at the edges [G].
*   **Smoothing Artifacts**: The regression process acts as a low-pass filter. While this reduces noise and staircase artifacts, it also fades small details, which typically cannot be used in real medical applications [S2, unofficial].
*   **Computational Cost**: The method involves calculating distances, weights, and multiple summations for every voxel, resulting in considerably high computational costs [S2, unofficial].

## Subtopics

### [Local 3D Regression Hyperplane Gradient Estimation](8300-local-3d-regression-hyperplane-gradient-estimation.md)
A variant that fits a local 3D regression hyperplane to the density function. It differs from standard Neumann by potentially adjusting the neighborhood or weighting scheme for specific non-photorealistic rendering goals, offering smoother specular effects than central differences.

### [Feature-Aware Gradient Computation via Least Squares](20034-feature-aware-gradient-computation-via-least-squares.md)
Uses local spline approximation and a fitting matrix derived from voxel neighbors to produce gradients that respect feature orientation, unlike the uniform connectivity assumption of standard finite differences.

## Operating characteristics
*   **Time Complexity**: $O(N)$ where $N$ is the number of voxels, but with a high constant factor due to the 26-neighbor regression calculation per voxel [G].
*   **Memory Complexity**: $O(1)$ auxiliary space per voxel if computed on-the-fly, or $O(N)$ if precomputed gradients are stored [G].
*   **Performance**: Produces nearly isotropic gradients with less fringing artifacts compared to simple finite differences [S2, unofficial]. The computational cost is high, limiting its use in high-quality rendering systems where speed is secondary to visual fidelity [S2, unofficial].
*   **Strengths**: High gradient quality, reduced staircase artifacts, isotropic response [S2, unofficial][S3].
*   **Limitations**: High computational cost, smoothing of small details [S2, unofficial].

## Background
The Neumann Gradient was proposed by Neumann et al. [S3] as a "4D linear regression" method for gradient estimation. It approximates the density function in a local neighborhood with a 3D regression hyperplane, minimizing error from 26 neighboring voxels weighted by a spherically symmetric function [S3]. It is used in high-quality volume rendering systems to improve the visual appearance of surfaces, particularly in non-photorealistic rendering where smooth gradients are beneficial [S1, S3].

## Sources
[S1] Fast Visualization of Object Contours by Non-Photorealistic Volume Rendering, https://doi.org/10.1111/1467-8659.00538, fetched 2026-11-01
[S2] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S3] PDF Volume illustration: nonphotorealistic rendering of volume models ..., https://www.csee.umbc.edu/~rheingan/pubs/volillus.tvcg01.pdf, fetched 2026-10-27
[S4] Imaging transforms for visualizing surfaces and volumes, https://doi.org/10.1007/bf03168529, fetched 2026-10-29

# 3D Ellipsoid Projection

Also called: Gaussian Selection Method, Sphere Approximation Projection

## Overview
3D Ellipsoid Projection is a Gaussian selection method that approximates the range of a 3D Gaussian as a sphere based on the maximum axis length of the Gaussian ellipsoid, projecting a cube onto each image slice [S1, unofficial]. This yields identical 2D bounding boxes across all slices, which simplifies candidate sampling but causes redundant computation [S1, unofficial].

## How it works
**Inputs:**
*   A 3D Gaussian primitive defined by its mean position $\mathbf{\mu}$ and covariance matrix $\Sigma$ [S1, unofficial].
*   A set of image slices (depth planes) along the viewing direction [S1, unofficial].

**Outputs:**
*   A set of candidate Gaussians for each slice, determined by whether the projected bounding box intersects the slice's region of interest [S1, unofficial].

**Data Structures:**
*   **Covariance Matrix $\Sigma$**: A $3 \times 3$ symmetric positive-definite matrix representing the Gaussian's shape and orientation [S1, unofficial].
*   **Eigenvalues $\lambda_1, \lambda_2, \lambda_3$**: The scalar values obtained from the spectral decomposition of $\Sigma$ [S1, unofficial].
*   **Bounding Box**: A cube defined by its center $\mathbf{\mu}$ and edge length $2 r_{\max}$ [S1, unofficial].

**Steps:**
1.  **Compute Eigenvalues**: Calculate the eigenvalues $\lambda_1, \lambda_2, \lambda_3$ of the covariance matrix $\Sigma$ [S1, unofficial].
2.  **Determine Maximum Axis Length**: Identify the largest eigenvalue $\lambda_{\max} = \max(\lambda_1, \lambda_2, \lambda_3)$ [S1, unofficial].
3.  **Calculate Approximation Radius**: Compute the radius $r_{\max}$ of the approximating sphere using the formula:
    $$ r_{\max} = 3 \cdot \sqrt{\lambda_{\max}} $$
    where $r_{\max}$ is the radius of the approximating sphere and $\lambda_1, \lambda_2, \lambda_3$ are the eigenvalues of $\Sigma$ [S1, unofficial].
4.  **Define Bounding Cube**: Construct a cube of edge length $2 r_{\max}$ centered at the Gaussian's mean $\mathbf{\mu}$ [S1, unofficial].
5.  **Project to Slices**: Orthogonally project this cube onto each image slice, yielding identical 2D bounding boxes across all slices [S1, unofficial].
6.  **Selection**: Include the Gaussian in the candidate set for a slice if the slice's pixel coordinates fall within the projected 2D bounding box [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_3d_ellipsoid_projection(gaussian_mean, covariance_matrix, slices):
    # Step 1 & 2: Compute eigenvalues of the 3x3 symmetric covariance matrix
    eigenvalues = solve_3x3_symmetric_eigenvalues(covariance_matrix)
    lambda_max = max(eigenvalues)

    # Step 3: Calculate approximation radius
    r_max = 3.0 * math.sqrt(lambda_max)

    # Step 4: Define bounding cube dimensions
    half_edge = r_max

    # Step 5: Orthogonally project cube onto each image slice
    # Assuming viewing direction aligns with the Z-axis, the 2D center is (mean_x, mean_y)
    center_2d = (gaussian_mean[0], gaussian_mean[1])
    bounding_box_2d = {
        "center": center_2d,
        "half_width": half_edge,
        "half_height": half_edge
    }

    results = []
    for i, _ in enumerate(slices):
        # The bounding box is identical for all slices
        results.append((i, bounding_box_2d))
    return results

def solve_3x3_symmetric_eigenvalues(M):
    # [G] Analytical solution for 3x3 symmetric matrix eigenvalues using the characteristic polynomial
    # Characteristic polynomial: lambda^3 - c2*lambda^2 + c1*lambda - c0 = 0
    c2 = M[0][0] + M[1][1] + M[2][2]
    c1 = (M[0][0]*M[1][1] - M[0][1]**2) + (M[0][0]*M[2][2] - M[0][2]**2) + (M[1][1]*M[2][2] - M[1][2]**2)
    c0 = (M[0][0]*M[1][1]*M[2][2] + 2*M[0][1]*M[0][2]*M[1][2] - M[0][0]*M[1][2]**2 - M[1][1]*M[0][2]**2 - M[2][2]*M[0][1]**2)

    # Trigonometric solution for three real roots (delta <= 0 for symmetric matrices)
    p = c1 - c2**2 / 3.0
    q = 2.0 * c2**3 / 27.0 - c2 * c1 / 3.0 + c0
    phi = math.acos(-q / 2.0 * math.sqrt(-27.0 / p**3)) if p < 0 else 0.0
    r = math.sqrt(-p / 3.0)
    return [
        2.0 * r * math.cos(phi / 3.0) - c2 / 3.0,
        2.0 * r * math.cos((phi + 2.0 * math.pi) / 3.0) - c2 / 3.0,
        2.0 * r * math.cos((phi + 4.0 * math.pi) / 3.0) - c2 / 3.0
    ]
```

**Parameters:**
*   **Confidence Factor**: 3 (representing $3\sigma$) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Redundant Computation**: Because the same cubic bounding box is projected onto every slice, slices far from the Gaussian's center may still be processed if they fall within the large projected box, leading to unnecessary rasterization work [S1, unofficial].
*   **Overestimation**: The spherical approximation ignores the orientation of the ellipsoid. If the Gaussian is highly anisotropic (e.g., a flat sheet), the sphere will include large volumes of empty space, further exacerbating the redundant computation issue [S1, unofficial].

## Subtopics

### Conditional Splatting
A Gaussian selection method that uses a factorized Gaussian structure to compute the range of each Gaussian on individual slices, adapting the bounding box for each slice based on depth [S1, unofficial]. It models the Gaussian contribution as $p_i(u, v, t) = p_i(u, v|t)p_i(t)$, where $p_i(u, v|t)$ is a conditional 2D Gaussian describing the lateral spatial distribution given slice location $t$, and $p_i(t)$ is a 1D Gaussian modeling uncertainty along the depth axis [S1, unofficial]. The conditional mean $\mu_{u,v|t}$ shifts with slice depth $t$, and a distance-dependent scaling factor reduces the extent of the 2D splat as the distance between the 3D Gaussian center and the slice increases [S1, unofficial]. This leads to more efficient sampling by avoiding the processing of overly large, static regions [S1, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N \cdot S)$, where $N$ is the number of Gaussians and $S$ is the number of slices. Each Gaussian is evaluated against every slice [S1, unofficial].
*   **Memory Complexity**: Low, as it only requires storing the bounding box parameters per slice [S1, unofficial].
*   **Performance**: The method is computationally simple to implement but inefficient in scenes with many Gaussians or deep volumes, as it processes redundant pixels on slices distant from the Gaussian's center [S1, unofficial].
*   **Strengths**: Simple to implement; robust to orientation changes as it relies on the maximum axis length [S1, unofficial].
*   **Limitations**: Significant redundant computation due to identical bounding boxes across all slices [S1, unofficial].
*   **When to use**: When implementation simplicity is prioritized over rendering speed, or in shallow volumes where the redundancy is minimal [S1, unofficial].

## Background
The 3D Ellipsoid Projection method was introduced in the context of internal scene reconstruction and segmentation using factorized 3D Gaussian Splatting [S1, unofficial]. It serves as a baseline Gaussian selection strategy to identify candidate Gaussians for each pixel/slice before differential rasterization [S1, unofficial]. The method was compared against Conditional Splatting in simulation analyses involving 3D volumes of size $20 \times 20 \times 20$ [S1, unofficial].

## Sources
[S1] InnerGS: Internal Scenes Reconstruction and Segmentation via Factorized 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2508.13287, fetched 2026-10-26 (unofficial)

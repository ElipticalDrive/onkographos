# InnerGS Volumetric Rendering

Also called: Factorized 3D Gaussian Splatting for Inner Scenes [S1, unofficial]

## Overview
InnerGS is a volumetric rendering method that models continuous 3D density using 3D Gaussians to synthesize novel 2D slices at arbitrary depths, avoiding the discrete projection artifacts of standard 3D Gaussian Splatting (3DGS) [S1, unofficial]. Unlike standard 3DGS which renders pixels via perspective projection of splats onto a camera plane, InnerGS calculates the contribution of each Gaussian directly to a pixel on a 2D slice at a specific depth $t$ along a given axis [S1, unofficial]. This approach enables seamless volumetric interpolation and explicit internal structure reconstruction, making it suitable for applications like medical imaging where internal slices are required [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of $N$ 3D Gaussians, each defined by position, covariance (geometry), opacity $\alpha_i$, and color $c_i$ [S1, unofficial]. A target slice depth $t$ and pixel coordinates $(u, v)$ [S1, unofficial].
*   **Outputs:** The final color $I(u, v, t)$ for the pixel on the slice at depth $t$ [S1, unofficial].

**Data Structures**
The method operates on a list of $N$ Gaussians [S1, unofficial]. Each Gaussian $i$ contains:
*   $\mathbf{\mu}_i$: 3D center position [G].
*   $\mathbf{\Sigma}_i$: 3D covariance matrix (defining shape/orientation) [G].
*   $\alpha_i$: Scalar opacity [S1, unofficial].
*   $c_i$: Color value (e.g., RGB or SH coefficients) [G].

**Algorithm Steps**
1.  **Candidate Selection:** Identify candidate Gaussians for the target slice [S1, unofficial]. The method sorts Gaussians based on the distance between their centers $\mathbf{\mu}_i$ and the slice plane at depth $t$ [S1, unofficial]. Two methods are described for bounding box adaptation: Method 1 projects a fixed cubic bounding box onto every slice [S1, unofficial]. Method 2 computes an adapted bounding box for each slice [S1, unofficial]. Method 2 is preferred for efficiency, reducing average bounding box area and false positives, though it introduces a small rate of false negatives [S1, unofficial].
2.  **Contribution Calculation:** For each pixel $(u, v)$ on the slice at depth $t$, calculate the scalar contribution $p_i(u, v, t)$ of each candidate Gaussian $i$ [S1, unofficial]. This value represents the volumetric density contribution of Gaussian $i$ at that specific 2D location and depth [S1, unofficial].
3.  **Volumetric Accumulation:** Compute the final color $I(u, v, t)$ using alpha compositing, accounting for the transmittance of preceding Gaussians [S1, unofficial].

**Formulas**
The final color is computed as [S1, unofficial]:

$$
I(u, v, t) = \sum_{i=1}^{N} p_i(u, v, t)\alpha_i c_i \prod_{j=1}^{i-1} (1 - p_j(u, v, t)\alpha_j)
$$

Where:
*   $I(u, v, t)$: Final color of pixel $(u, v)$ on the slice at depth $t$ [S1, unofficial].
*   $N$: Total number of Gaussians [S1, unofficial].
*   $p_i(u, v, t)$: Contribution (density/weight) of Gaussian $i$ at pixel $(u, v)$ and depth $t$ [S1, unofficial].
*   $\alpha_i$: Opacity of Gaussian $i$ [S1, unofficial].
*   $c_i$: Color of Gaussian $i$ [S1, unofficial].
*   The product term $\prod_{j=1}^{i-1} (1 - p_j(u, v, t)\alpha_j)$ represents the transmittance, ensuring Gaussians are composited in sorted order (typically by distance to the slice) [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_inner_slice(gaussians, slice_depth_t, pixel_u, pixel_v):
    """
    Renders a single pixel on a 2D slice at depth t using InnerGS.
    Assumes the slice plane is perpendicular to the Z-axis at Z = slice_depth_t.
    """
    # Step 1: Filter and Sort Candidates
    candidates = []
    for i, g in enumerate(gaussians):
        dist = abs(g.center[2] - slice_depth_t)
        candidates.append((dist, i))
    candidates.sort(key=lambda x: x[0])
    
    # Step 2: Volumetric Accumulation
    transmittance = 1.0
    accumulated_color = [0.0, 0.0, 0.0]
    
    for _, i in candidates:
        g = gaussians[i]
        p_i = evaluate_gaussian_pdf(g.center, g.cov, pixel_u, pixel_v, slice_depth_t)
        
        if p_i < 1e-6:
            continue
            
        alpha_contribution = p_i * g.alpha
        for k in range(3):
            accumulated_color[k] += transmittance * alpha_contribution * g.color[k]
        transmittance *= (1.0 - alpha_contribution)
        
        if transmittance < 1e-4:
            break
            
    return tuple(accumulated_color)

def evaluate_gaussian_pdf(center, cov, u, v, t):
    """
    Computes the scalar contribution p_i(u, v, t) by evaluating the 3D Gaussian PDF.
    """
    d = [u - center[0], v - center[1], t - center[2]]
    # [G] Standard multivariate Gaussian evaluation: exp(-0.5 * d^T Sigma^-1 d)
    cov_inv = invert_matrix_3x3(cov)
    quad_form = sum(d[k] * sum(cov_inv[k][m] * d[m] for m in range(3)) for k in range(3))
    return math.exp(-0.5 * quad_form)

def invert_matrix_3x3(M):
    # [G] Standard 3x3 matrix inversion using cofactors/determinant
    det = (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - 
           M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + 
           M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    if det == 0: return [[1,0,0],[0,1,0],[0,0,1]]
    inv_det = 1.0 / det
    return [
        [(M[1][1]*M[2][2]-M[1][2]*M[2][1])*inv_det, (M[0][2]*M[2][1]-M[0][1]*M[2][2])*inv_det, (M[0][1]*M[1][2]-M[0][2]*M[1][1])*inv_det],
        [(M[1][2]*M[2][0]-M[1][0]*M[2][2])*inv_det, (M[0][0]*M[2][2]-M[0][2]*M[2][0])*inv_det, (M[0][2]*M[1][0]-M[0][0]*M[1][2])*inv_det],
        [(M[1][0]*M[2][1]-M[1][1]*M[2][0])*inv_det, (M[0][1]*M[2][0]-M[0][0]*M[2][1])*inv_det, (M[0][0]*M[1][1]-M[0][1]*M[1][0])*inv_det]
    ]
```

**Parameters**
*   **Density Threshold:** 0.01. Used during simulation analysis to decide whether a Gaussian is considered "active" at a given pixel [S1, unofficial].
*   **Initial Positions:** Uniform 3D grid of 423 points. Used as initialization for Gaussian centers in MRI reconstruction experiments [S1, unofficial].
*   **Training Iterations:** Maximum 1,000 iterations or until absolute loss decrease over 100 iterations falls below $1 \times 10^{-4}$ [S1, unofficial].

**Edge Cases and Pitfalls**
*   **False Negatives:** Method 2 (adapted bounding boxes) introduces false negatives (0.126 per pixel) compared to Method 1, meaning some high-density Gaussians might be missed [S1, unofficial].
*   **Precision:** The method relies on accurate distance calculations between Gaussian centers and the slice plane to ensure correct sorting and candidate selection [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering time is reduced compared to standard projection methods. In simulation tests on a $20 \times 20 \times 20$ volume with 50 Gaussians, Method 2 (InnerGS) took 0.10s per slice compared to 0.69s for Method 1 (3D Ellipsoid Projection) [S1, unofficial].
*   **Memory/Processing:** Method 2 processes fewer candidate Gaussians per pixel (2.62 vs 16.70) and has a smaller average bounding box area (63.09 vs 209.80) [S1, unofficial].
*   **Strengths:** Enables synthesis of novel slices at arbitrary depths without relying on projection; provides continuous volumetric interpolation; explicit and explainable representation suitable for medical imaging [S1, unofficial].
*   **Limitations:** Introduces a small rate of false negatives in candidate selection; requires careful handling of the contribution function $p_i(u, v, t)$ which differs from standard 2D rasterization [S1, unofficial].
*   **Hardware:** Experiments conducted on NVIDIA RTX 4070 GPU [S1, unofficial].

## Background
InnerGS was introduced to address the limitation of standard 3DGS, which fails to capture continuous volumetric information between discrete slices, leading to incomplete internal representations [S1, unofficial]. It combines the continuous nature of NeRF-like interpolation with the explicit efficiency of discrete Gaussian representations [S1, unofficial]. The method was specifically designed for internal scene reconstruction and segmentation, with applications in medical imaging such as Brain MRI reconstruction [S1, unofficial].

## Sources
[S1] InnerGS: Internal Scenes Reconstruction and Segmentation via Factorized 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2508.13287, fetched 2026-10-26 (unofficial)

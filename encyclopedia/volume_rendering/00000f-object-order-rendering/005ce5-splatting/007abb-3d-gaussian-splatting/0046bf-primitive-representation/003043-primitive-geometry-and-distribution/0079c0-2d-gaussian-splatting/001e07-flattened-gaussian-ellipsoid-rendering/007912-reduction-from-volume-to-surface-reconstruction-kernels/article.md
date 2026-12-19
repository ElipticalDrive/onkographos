# Reduction from Volume to Surface Reconstruction Kernels

Also called: Anisotropic Gaussian for Surface Reconstruction, Flattened Gaussian Reconstruction Kernel

## Overview
This technique improves the precision of isosurface rendering by flattening volume reconstruction kernels in the direction of the surface normal [S1, unofficial]. It represents volume dataset structure more accurately by adapting the kernel shape, effectively extracting a surface representation directly from volume data [S1, unofficial]. The method is equivalent to rendering the flattened Gaussian as either a volume or a surface reconstruction kernel [S1, unofficial]. It builds on [Flattened Gaussian Ellipsoid Rendering](1667-flattened-gaussian-ellipsoid-rendering.md) by showing that flattening a 3D Gaussian yields a valid 2D surface kernel [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D Gaussian reconstruction kernel defined by its variance matrix $\mathbf{V}$ in object space [S1, unofficial].
- Input: A scaling factor $s$ representing the flattening intensity along the third coordinate axis [S1, unofficial].
- Output: A flattened variance matrix $\mathbf{V}^s$ that approximates a 2D Gaussian surface kernel [S1, unofficial].
- Output: In the limit $s \to \infty$, the equivalent 2D variance matrix $\hat{\mathbf{V}}$ parameterized onto the plane perpendicular to the third axis [S1, unofficial].

**Data Structures:**
- $\mathbf{V}$: A $3 \times 3$ symmetric matrix representing the covariance of the 3D Gaussian, with elements denoted $v_{i,j}$ [S1, unofficial].
- $\mathbf{V}^s$: A $3 \times 3$ matrix representing the scaled covariance after applying the flattening transformation [S1, unofficial].
- $\hat{\mathbf{V}}$: A $2 \times 2$ matrix representing the covariance of the resulting 2D Gaussian on the tangent plane [S1, unofficial].

**Numbered Steps and Formulas:**
1. Define the scaling transformation: Construct a scaling matrix $\mathbf{S} = \text{diag}(1, 1, 1/s)$ to compress the Gaussian along the third coordinate axis [S1, unofficial].
2. Compute the scaled variance matrix: Apply the scaling to $\mathbf{V}$ to obtain $\mathbf{V}^s$ [S1, unofficial]. The elements are given by the formula $\mathbf{V}^s = \begin{pmatrix} v_{0,0} & v_{0,1} & v_{0,2}/s^2 \\ v_{1,0} & v_{1,1} & v_{1,2}/s^2 \\ v_{2,0}/s^2 & v_{2,1}/s^2 & v_{2,2}/s^2 \end{pmatrix}$ [S1, unofficial].
3. Evaluate the limit for surface reconstruction: As $s \to \infty$, the terms involving $1/s^2$ approach zero, and the third row and column of $\mathbf{V}^s$ become zero [S1, unofficial]. The matrix converges to a form equivalent to a 2D Gaussian parameterized onto the plane perpendicular to the third axis [S1, unofficial].
4. Extract the 2D variance matrix: The effective 2D variance matrix $\hat{\mathbf{V}}$ is the upper-left $2 \times 2$ submatrix of $\mathbf{V}$, where $\hat{\mathbf{V}} = \begin{pmatrix} v_{0,0} & v_{0,1} \\ v_{1,0} & v_{1,1} \end{pmatrix}$ [S1, unofficial].
5. Parameterization verification: The relationship is verified by the parameterization equation $\begin{pmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \end{pmatrix} \hat{\mathbf{V}} \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 0 & 0 \end{pmatrix} = \mathbf{V}^s$ for $s \to \infty$ [S1, unofficial].
6. Projection to screen space: Project the Gaussian $\mathcal{G}_{\mathbf{V}^s}$ to screen space via mapping to ray space and integration, or using perspective projection [S1, unofficial]. Because the third dimension is flattened, this results in the same 2D variance matrix in screen space as if the kernel were rendered as a surface reconstruction kernel [S1, unofficial]. This equivalence allows standard volume splatting filters to render surface-like structures [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reduce_volume_to_surface_kernel(V, s):
    """
    Computes the variance matrix V^s of a Gaussian flattened along the z-axis.
    Args:
        V: 3x3 list of lists representing the variance matrix.
        s: Scaling factor for flattening.
    Returns:
        Vs: The scaled 3x3 variance matrix.
    """
    scale_factor = 1.0 / (s * s)
    Vs = [
        [V[0][0], V[0][1], V[0][2] * scale_factor],
        [V[1][0], V[1][1], V[1][2] * scale_factor],
        [V[2][0] * scale_factor, V[2][1] * scale_factor, V[2][2] * scale_factor]
    ]
    return Vs

def extract_2d_variance(V):
    """
    Extracts the 2D variance matrix from the limit of the flattened kernel.
    Args:
        V: Original 3x3 variance matrix.
    Returns:
        V_hat: The 2x2 upper-left submatrix.
    """
    return [[V[0][0], V[0][1]], [V[1][0], V[1][1]]]
```

**Parameters:**
- $s$: The flattening scale. The sources specify the limit $s \to \infty$ for exact equivalence to a surface kernel [S1, unofficial]. In practice, a sufficiently large value approximates this limit [G].

**Edge Cases and Pitfalls:**
- Precision: As $s$ increases, the values in the third row and column of $\mathbf{V}^s$ approach zero [S1, unofficial]. Floating-point underflow may occur for extremely large $s$, but this does not affect the 2D projection logic [G].
- Degenerate Input: If $\mathbf{V}$ is not positive-definite, the Gaussian is invalid [G]. The method assumes $\mathbf{V}$ is a valid covariance matrix [G].

## Operating characteristics
- Time Complexity: The transformation is a constant-time matrix operation ($O(1)$) per kernel, independent of resolution [G].
- Memory Complexity: $O(1)$ additional memory per kernel to store $\mathbf{V}^s$ [G].
- Strengths: Allows the use of optimized volume rendering pipelines (e.g., EWA splatting) to render high-quality surface representations without switching to explicit mesh-based rendering [S1, unofficial]. It preserves the anisotropic structure of the data [S1, unofficial].
- Limitations: It is an approximation. The equivalence holds strictly in the limit $s \to \infty$ [S1, unofficial]. For finite $s$, there is residual thickness along the normal [G].
- When to use: When rendering isosurfaces from volume data and high precision is required, especially when the volume data already contains anisotropic structures aligned with the surface normal [S1, unofficial].
- When not to use: When explicit mesh topology is required or when the surface normal is not well-defined or stable [G].

## Background
The technique originates from the work on EWA (Elliptical Weighted Average) splatting for volume rendering [S1, unofficial]. The key insight is that a volume rendering filter can handle arbitrary Gaussian kernels, so flattening them effectively converts a volume primitive into a surface primitive [S1, unofficial]. This allows for unified rendering pipelines that can handle both volumetric and surface-like data [S1, unofficial].

## Sources
[S1] EWA Splatting - Computer Graphics Laboratory, https://cgl.ethz.ch/Downloads/Publications/Papers/2002/p_Zwi02b.pdf, fetched 2026-10-29 (unofficial)

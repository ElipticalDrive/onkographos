# 2D Gaussian Evaluation

Also called: 2D Gaussian PDF exponent

## Overview
Computes the exponent term of the 2D Gaussian probability density function at given 2D points for rasterization or shading [S1, unofficial]. It differs from [2D Gaussian Probability Density (Conic)](3475-2d-gaussian-probability-density-conic.md) by explicitly computing the quadratic form using the inverse covariance matrix rather than relying on pre-computed conic components [S1, unofficial].

## How it works
**Inputs:**
- `points_2D`: Tensor of query points, shape $(B, N, 2)$, where $B$ is batch size and $N$ is the number of points [S1, unofficial].
- `means_2D`: Tensor of 2D Gaussian means, shape $(B, M, 2)$, where $M$ is the number of Gaussians [S1, unofficial].
- `cov_2D`: Tensor of 2D covariance matrices, shape $(B, M, 2, 2)$ [S1, unofficial].

**Outputs:**
- `power`: Tensor of exponent values, shape $(B, N, M)$ [S1, unofficial].

**Data Structures:**
- No persistent data structures; computation is stateless and vectorized [G].

**Steps:**
1. Compute the difference vector between query points and 2D means: $\mathbf{x}_m = \text{points\_2D} - \text{means\_2D}$ [S1, unofficial].
2. Reshape $\mathbf{x}_m$ for batched matrix multiplication: $\mathbf{x}_m^{\text{col}} = \text{unsqueeze}(\mathbf{x}_m, \text{dim}=-1)$, shape $(B, N, 2, 1)$, and $\mathbf{x}_m^{\text{row}} = \text{unsqueeze}(\mathbf{x}_m, \text{dim}=-2)$, shape $(B, N, 1, 2)$ [S1, unofficial].
3. Compute the inverse of the 2D covariance matrix and unsqueeze for broadcasting: $C_{2D}^{-1} = \text{inverse}(C_{2D})$, then unsqueeze at dimension 1 to shape $(B, 1, M, 2, 2)$ [S1, unofficial].
4. Compute the quadratic form and scale by $-0.5$: $P = -0.5 \times (\mathbf{x}_m^{\text{row}} @ C_{2D}^{-1} @ \mathbf{x}_m^{\text{col}})$, then squeeze the last two dimensions to remove singleton axes, resulting in shape $(B, N, M)$ [S1, unofficial].

**Formula:**
$$ P = -\frac{1}{2} (\mathbf{x}_m^T C_{2D}^{-1} \mathbf{x}_m) $$
where $\mathbf{x}_m$ is the $2 \times 1$ difference vector, $C_{2D}^{-1}$ is the $2 \times 2$ inverse covariance matrix, and $P$ is the exponent value [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def evaluate_2d_gaussian(points_2d, means_2d, cov_2d):
    """
    Computes the exponent term of the 2D Gaussian PDF.
    
    Args:
        points_2d: Tensor of shape (B, N, 2)
        means_2d: Tensor of shape (B, M, 2)
        cov_2d: Tensor of shape (B, M, 2, 2)
        
    Returns:
        power: Tensor of shape (B, N, M)
    """
    # 1. Compute difference vector: xm = points_2d - means_2d
    xm = points_2d - means_2d
    
    # 2. Reshape for matrix multiplication
    xm_col = xm.unsqueeze(-1)  # (B, N, 2, 1)
    xm_row = xm.unsqueeze(-2)  # (B, N, 1, 2)
    
    # 3. Compute inverse covariance and unsqueeze for broadcasting
    cov_2d_inv = cov_2d.inverse().unsqueeze(1)  # (B, 1, M, 2, 2)
    
    # 4. Compute quadratic form and scale by -0.5
    # xm_row @ cov_2d_inv -> (B, N, M, 2)
    # (B, N, M, 2) @ xm_col -> (B, N, M, 1)
    power = -0.5 * (xm_row @ cov_2d_inv @ xm_col).squeeze(-1).squeeze(-1)
    
    return power
```

**Parameters:**
- Not given in the sources.

**Edge cases and pitfalls:**
- Singular covariance matrices cause inversion failures or NaNs; add a small epsilon to the diagonal before inversion [G].
- Degenerate projections (line or point) may produce singular covariances; 2D-GS employs a lowpass filter to avoid degenerate line projection [S3, unofficial].

## Subtopics

### [Generalized Gaussian Particles](9164-generalized-gaussian-particles.md)
Generalized Gaussian Particles replace the standard quadratic exponent in the 2D Gaussian probability density function with a power-law exponent controlled by a degree parameter $n$. This modification allows for steeper and narrower density fall-off, enabling denser particle packing and finer control over the trade-off between rendering quality and computational speed compared to standard Gaussians.

### [2D Gaussian Evaluation (Rotated/Anisotropic)](12462-2d-gaussian-evaluation-rotated-anisotropic.md)
This method computes the alpha component of a rotated, anisotropic 2D Gaussian function at specific 2D texture coordinates, primarily for generating brush-stroke textures in stroke-based splatting. It differs from standard isotropic splatting by applying a rotation matrix to the coordinate system before evaluating the decay, allowing for directional brush strokes. It builds on [2D Gaussian Evaluation](4728-2d-gaussian-evaluation.md) by adding explicit rotational transformation of the input coordinates [G].

### [Opacity Modulating Parameter for Surfel Optimization](23121-opacity-modulating-parameter-for-surfel-optimization.md)
This method solves the non-differentiability of optimizing opaque surfel geometry directly from image color loss by introducing a gradual opacity modulation parameter $w_i$ that evolves translucent surfels into opaque ones. It differs from standard 2D Gaussian Evaluation by using $w_i$ to control the transition from a soft Gaussian profile to a hard-edged circular disc, enabling gradient flow through semi-transparent regions during early training.

### [2D Gaussian-Hermite Splatting](24304-2d-gaussian-hermite-splatting.md)
2D Gaussian-Hermite Splatting (2DGH) is a differentiable rendering method that enhances the expressive power of 2D Gaussian Splatting (2DGS) by modeling the 2D projection of 3D Gaussians using Gaussian-Hermite (GH) basis functions instead of standard Gaussian kernels. It solves the problem of modeling high-frequency variations and sharp geometric boundaries, which conventional Gaussian-shaped elliptical kernels are ill-suited for. Unlike [2D Gaussian Evaluation (Conic)](4729-2d-gaussian-evaluation-conic.md) which approximates the integral, or [Generalized Gaussian Particles](9164-generalized-gaussian-particles.md) which may lack specific boundary resolution, 2DGH achieves enhanced anisotropic deformation capability via high-order Hermite basis functions to capture fine details and sharp discontinuous edges.

### [2DGH Kernel](24319-2dgh-kernel.md)
The 2DGH kernel is a rendering primitive used in differentiable Gaussian splatting that replaces the standard isotropic Gaussian function with a product of a Gaussian envelope and a sum of Hermite polynomials. It solves the problem of poor geometry fitting and blurry edges inherent in standard 2D Gaussians by allowing sharper edge features and better representation of anisotropic shapes like mesh triangles. Unlike standard 2D Gaussian Evaluation which uses a single scalar opacity, the 2DGH kernel introduces optimizable coefficients for Hermite terms, enabling higher-fidelity shape reconstruction.

### Gaussian RBF Base Function
A radial basis function used as the base activation/weight function for spacetime Gaussian rendering [S2, unofficial]. Formula: $f(x) = \exp(-x^2)$, where $x$ is the input tensor [S2, unofficial]. Usage: Passed as `basicfunction=rbfbasefunction` to the render pipeline in `train.py` [S2, unofficial].

### Gaussian Opacity Fields
Calculates a randomly sampled point’s opacity value from the opacity of 3D Gaussians [S3, unofficial]. Steps: 1. Convert the discrete 3D Gaussians into a continuous opacity field [S3, unofficial]. 2. Transform the continuous opacity field into an explicit surface [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \cdot M)$ for $N$ query points and $M$ Gaussians, dominated by the matrix multiplications [G].
- **Memory Complexity:** $O(N \cdot M)$ for the intermediate tensor storage during the quadratic form computation [G].
- **Measured Performance:** Not given in the sources [G].
- **Scaling:** Scales linearly with the number of points and Gaussians; vectorized implementation allows for efficient GPU execution [G].
- **Strengths:** Direct computation of the exponent allows for precise control over the Gaussian shape via the covariance matrix [G].
- **Limitations:** Requires inversion of the covariance matrix, which can be numerically unstable for degenerate projections [G].
- **When to use:** When rasterizing or shading 2D Gaussians where the covariance matrix is explicitly available and differentiable [G].
- **When not:** When conic matrices are pre-computed and preferred for performance (use [2D Gaussian Probability Density (Conic)](3475-2d-gaussian-probability-density-conic.md)) [G].

## Background
Origin: The method is derived from the implementation details of 3D Gaussian Splatting variants, specifically as seen in the unofficial repository [S1, unofficial]. It is a fundamental component of differentiable rendering pipelines that use Gaussian primitives [G].

## Sources
[S1] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S2] oppo-us-research/SpacetimeGaussians, https://github.com/oppo-us-research/SpacetimeGaussians, fetched 2026-10-27 (unofficial)
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)

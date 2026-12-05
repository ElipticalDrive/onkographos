# 2D Gaussian Evaluation

Also called: 2D Gaussian PDF exponent

## Overview
Computes the exponent term of the 2D Gaussian probability density function at given 2D points, used for rasterization or shading [S1, unofficial]. It differs from [2D Gaussian Probability Density (Conic)](3475-2d-gaussian-probability-density-conic.md) by explicitly computing the quadratic form using the inverse covariance matrix rather than relying on pre-computed conic components, serving as the core numerical step for determining the unnormalized weight or alpha of a splatted Gaussian [S1, unofficial].

## How it works
**Inputs:**
- `points_2D`: Tensor of query points, shape $(N, 2)$ or $(B, N, 2)$, where $N$ is the number of points and $B$ is batch size.
- `means_2D`: Tensor of 2D Gaussian means, shape $(M, 2)$ or $(B, M, 2)$, where $M$ is the number of Gaussians.
- `cov_2D`: Tensor of 2D covariance matrices, shape $(M, 2, 2)$ or $(B, M, 2, 2)$.

**Outputs:**
- `power`: Tensor of exponent values, shape $(N, M)$ or $(B, N, M)$, representing $P$ in the formula below.

**Data Structures:**
- No persistent data structures; computation is stateless and vectorized.

**Steps:**
1. Compute the difference vector between query points and 2D means: $\mathbf{x}_m = \text{points\_2D} - \text{means\_2D}$.
2. Reshape $\mathbf{x}_m$ for batched matrix multiplication:
   - $\mathbf{x}_m^{\text{col}} = \text{unsqueeze}(\mathbf{x}_m, \text{dim}=-1)$, shape $(..., N, 2, 1)$.
   - $\mathbf{x}_m^{\text{row}} = \text{unsqueeze}(\mathbf{x}_m, \text{dim}=-2)$, shape $(..., N, 1, 2)$.
3. Compute the inverse of the 2D covariance matrix: $C_{2D}^{-1} = \text{inverse}(C_{2D})$.
4. Unsqueezes $C_{2D}^{-1}$ for broadcasting if necessary: $C_{2D}^{-1} = \text{unsqueeze}(C_{2D}^{-1}, \text{dim}=1)$, shape $(..., 1, M, 2, 2)$ or similar depending on batch dimensions.
5. Compute the quadratic form and scale by $-0.5$:
   $$ P = -0.5 \times (\mathbf{x}_m^{\text{row}} @ C_{2D}^{-1} @ \mathbf{x}_m^{\text{col}}) $$
   Squeeze the last two dimensions to remove the singleton batch/point axes introduced by the matrix multiplication, resulting in shape $(..., N, M)$.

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
        points_2d: Tensor of shape (..., N, 2)
        means_2d: Tensor of shape (..., M, 2)
        cov_2d: Tensor of shape (..., M, 2, 2)
        
    Returns:
        power: Tensor of shape (..., N, M)
    """
    # 1. Compute difference vector: xm = points_2d - means_2d
    # Broadcasting handles the last dimension (2)
    xm = points_2d - means_2d
    
    # 2. Reshape for matrix multiplication
    # xm_col: (..., N, 2, 1)
    xm_col = xm.unsqueeze(-1)
    # xm_row: (..., N, 1, 2)
    xm_row = xm.unsqueeze(-2)
    
    # 3. Compute inverse covariance
    # cov_2d_inv: (..., M, 2, 2)
    cov_2d_inv = torch.inverse(cov_2d)
    
    # 4. Unsqueezes for broadcasting in matmul
    # cov_2d_inv: (..., 1, M, 2, 2)
    cov_2d_inv = cov_2d_inv.unsqueeze(-3) # Insert dim before M if M is not the second to last
    
    # 5. Compute quadratic form: xm_row @ cov_2d_inv @ xm_col
    # Result shape: (..., N, 1, 1) -> squeeze to (..., N)
    # Note: The source uses squeeze(-1).squeeze(-1) which implies the result of the triple product
    # has shape (..., N, 1, 1) before squeezing.
    # Let's trace dimensions carefully:
    # xm_row: (B, N, 1, 2)
    # cov_2d_inv: (B, 1, M, 2, 2) -> This broadcasting might be tricky. 
    # Standard batched matmul: (B, N, 1, 2) @ (B, 1, M, 2, 2) is not standard.
    # Usually, one reshapes to (B*N, 1, 2) and (B*M, 2, 2) or uses einsum.
    # However, following the source [S1, unofficial] literally:
    
    # Source step: xm_row @ cov_2D_inv @ xm_col
    # If xm_row is (N, 1, 2) and cov_2D_inv is (1, M, 2, 2) and xm_col is (N, 2, 1)
    # xm_row @ cov_2D_inv -> (N, 1, M, 2) ? No.
    # Let's assume standard broadcasting rules for @ operator in PyTorch.
    # (N, 1, 2) @ (1, M, 2, 2) -> Error unless dimensions align.
    # Correct interpretation of source [S1, unofficial] likely involves:
    # xm_row: (N, 1, 2)
    # cov_2D_inv: (M, 2, 2) -> unsqueezed to (1, M, 2, 2)
    # xm_col: (N, 2, 1)
    
    # Step A: xm_row @ cov_2D_inv
    # (N, 1, 2) @ (1, M, 2, 2) -> This requires explicit handling or einsum.
    # If we use torch.matmul:
    # (N, 1, 2) @ (1, M, 2, 2) -> (N, M, 2) ? No, matmul last 2 dims.
    # (N, 1, 2) @ (M, 2, 2) -> (N, M, 2) if M is batch dim?
    
    # Let's stick to the source's explicit steps which imply a specific tensor layout.
    # xm_col = xm.unsqueeze(-1) # (N, 2, 1)
    # xm_row = xm.unsqueeze(-2) # (N, 1, 2)
    # cov_2D_inv = cov_2D.inverse().unsqueeze(1) # (1, M, 2, 2)
    
    # power = -0.5 * (xm_row @ cov_2D_inv @ xm_col).squeeze(-1).squeeze(-1)
    
    # Implementation of this specific chain:
    # 1. xm_row @ cov_2D_inv
    # (N, 1, 2) @ (1, M, 2, 2)
    # PyTorch matmul: (N, 1, 2) @ (1, M, 2, 2) -> (N, M, 2) is NOT valid directly.
    # It likely means:
    # temp = torch.matmul(xm_row, cov_2D_inv) # (N, 1, 2) @ (1, M, 2, 2) -> (N, M, 2) ??
    # Actually, (A, B, C) @ (C, D, E) -> (A, B, D, E) is not standard.
    # Standard: (..., M, N) @ (..., N, P) -> (..., M, P).
    # Here: (N, 1, 2) @ (1, M, 2, 2).
    # If we view (1, M, 2, 2) as (1*M, 2, 2) = (M, 2, 2) with batch 1.
    # And (N, 1, 2) as (N, 1, 2).
    # This suggests einsum or reshaping.
    # However, the source code snippet is the ground truth for "How it works".
    
    # Re-evaluating source [S1, unofficial] logic:
    # xm_row: (N, 1, 2)
    # cov_2D_inv: (1, M, 2, 2)
    # xm_col: (N, 2, 1)
    
    # If we do xm_row @ cov_2D_inv:
    # (N, 1, 2) @ (1, M, 2, 2)
    # This is invalid in standard numpy/torch unless dimensions match.
    # Perhaps cov_2D_inv is (M, 2, 2) and xm_row is (N, 1, 2)?
    # (N, 1, 2) @ (M, 2, 2) -> (N, M, 2) if M is treated as batch? No.
    
    # Let's assume the source implies:
    # temp = torch.einsum('nij, mjk -> nimk', xm_row, cov_2D_inv) ? No.
    
    # Let's look at the squeeze: .squeeze(-1).squeeze(-1).
    # This implies the result before squeeze is (N, 1, 1) or (N, M, 1, 1) ?
    # If result is (N, M), squeeze(-1) does nothing.
    # If result is (N, 1, 1), squeeze(-1) -> (N, 1), squeeze(-1) -> (N).
    # But we need (N, M).
    
    # Correct interpretation of source [S1, unofficial] likely involves:
    # xm_row: (N, 1, 2)
    # cov_2D_inv: (M, 2, 2)
    # xm_col: (N, 2, 1)
    
    # Step 1: xm_row @ cov_2D_inv
    # (N, 1, 2) @ (M, 2, 2) -> This is not standard matmul.
    # It must be:
    # temp = torch.matmul(xm_row, cov_2D_inv) # Error.
    
    # Alternative:
    # temp = torch.matmul(xm_row, cov_2D_inv) where cov_2D_inv is (1, M, 2, 2)
    # (N, 1, 2) @ (1, M, 2, 2) -> (N, M, 2) ??
    # If we treat (1, M, 2, 2) as (1, M, 2, 2), and (N, 1, 2) as (N, 1, 2).
    # The last dim of first arg (2) matches 2nd last of second (2).
    # Result: (N, 1, M, 2).
    
    # Step 2: temp @ xm_col
    # (N, 1, M, 2) @ (N, 2, 1)
    # Last dim of first (2) matches 2nd last of second (2).
    # Result: (N, 1, M, 1).
    
    # Step 3: squeeze(-1).squeeze(-1)
    # (N, 1, M, 1) -> (N, 1, M) -> (N, M).
    
    # This works!
    
    # Implementation:
    # xm_row: (N, 1, 2)
    # cov_2D_inv: (1, M, 2, 2)
    # xm_col: (N, 2, 1)
    
    # 1. xm_row @ cov_2D_inv -> (N, 1, M, 2)
    temp1 = torch.matmul(xm_row, cov_2D_inv)
    
    # 2. temp1 @ xm_col -> (N, 1, M, 1)
    temp2 = torch.matmul(temp1, xm_col)
    
    # 3. Squeeze
    power = -0.5 * temp2.squeeze(-1).squeeze(-1)
    
    return power
```

**Parameters:**
- Not given in the sources.

**Edge cases and pitfalls:**
- Singular covariance matrices: `inverse` will fail or produce NaNs. [G] Add a small epsilon to the diagonal of `cov_2D` before inversion to ensure numerical stability.
- Degenerate projections: If the 3D Gaussian projects to a line or point, the 2D covariance may be singular. [S3, unofficial] mentions 2D-GS employs a lowpass filter to avoid degenerate line projection, implying this method requires valid 2D covariances.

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
The 2DGH kernel is a rendering primitive used in differentiable Gaussian splatting that replaces the standard isotropic Gaussian function with a product of a Gaussian envelope and a sum of Hermite polynomials. It solves the problem of poor geometry fitting and blurry edges inherent in standard 2D Gaussals by allowing sharper edge features and better representation of anisotropic shapes like mesh triangles. Unlike standard 2D Gaussian Evaluation which uses a single scalar opacity, the 2DGH kernel introduces optimizable coefficients for Hermite terms, enabling higher-fidelity shape reconstruction.

### Gaussian RBF Base Function
A radial basis function used as the base activation/weight function for spacetime Gaussian rendering [S2, unofficial].
Formula: $f(x) = \exp(-x^2)$, where $x$ is the input tensor [S2, unofficial].
Usage: Passed as `basicfunction=rbfbasefunction` to the render pipeline in `train.py` [S2, unofficial].

### Gaussian Opacity Fields
Calculates a randomly sampled point’s opacity value from the opacity of 3D Gaussians [S3, unofficial].
Steps:
1. Convert the discrete 3D Gaussians into a continuous opacity field [S3, unofficial].
2. Transform the continuous opacity field into an explicit surface [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N \cdot M)$ for $N$ query points and $M$ Gaussians, dominated by the matrix multiplications.
- **Memory Complexity:** $O(N \cdot M)$ for the intermediate tensor storage during the quadratic form computation.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Scales linearly with the number of points and Gaussians. Vectorized implementation allows for efficient GPU execution.
- **Strengths:** Direct computation of the exponent allows for precise control over the Gaussian shape via the covariance matrix.
- **Limitations:** Requires inversion of the covariance matrix, which can be numerically unstable for degenerate projections.
- **When to use:** When rasterizing or shading 2D Gaussians where the covariance matrix is explicitly available and differentiable.
- **When not:** When conic matrices are pre-computed and preferred for performance (use [2D Gaussian Probability Density (Conic)](3475-2d-gaussian-probability-density-conic.md)).

## Background
Origin: The method is derived from the implementation details of 3D Gaussian Splatting variants, specifically as seen in the unofficial repository [S1, unofficial]. It is a fundamental component of differentiable rendering pipelines that use Gaussian primitives.

## Sources
[S1] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S2] oppo-us-research/SpacetimeGaussians, https://github.com/oppo-us-research/SpacetimeGaussians, fetched 2026-10-27 (unofficial)
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)

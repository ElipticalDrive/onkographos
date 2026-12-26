# Weighted Order-Independent Transparency for 3DGS

Also called: OIT-based 3DGS rendering, Weighted OIT, Weighted Order-Independent Transparency (OIT) Rendering

## Overview
Weighted Order-Independent Transparency (OIT) for 3D Gaussian Splatting computes a blended image without sorting Gaussians by depth, using a learnable weight function to approximate correct transparency blending [S1]. It differs from standard 3DGS rasterization, which requires sorting by distance to the camera to correctly accumulate transmittance, by eliminating the sorting step entirely in favor of a weighted average [S1]. The method builds on OIT-based 3DGS reconstruction methods [S1].

## How it works
**Inputs and Outputs**
- **Inputs**: A set of $N$ 3D Gaussians $G = \{\bm{\mu}_i, q_i, s_i, o_i, \mathbf{h}_i, w_i \mid i=1,\dots,N\}$, camera view matrix $\mathbf{W}$, projection parameters, and focal point $\mathbf{f}$ [S1].
- **Outputs**: Final pixel color $\mathbf{C}$ and transmittance $T$ for each pixel [S1].

**Data Structures**
- **Gaussian Attributes**: Each Gaussian $i$ stores $\bm{\mu}_i$ (3D center), $q_i$ (rotation), $s_i$ (scale), $o_i$ (base opacity), $\mathbf{h}_i$ (spherical harmonic coefficients), and $w_i$ (learnable weight) [S1].
- **Projected Attributes** (computed per pixel/tile): $\bm{\mu}'_i$ (projected 2D center), $\bm{\Sigma}'_i$ (projected 2D covariance matrix), $\alpha_i$ (final opacity), and $\mathbf{c}_i$ (Gaussian color) [S1].

**Numbered Steps**

1. **Project Gaussians**: Compute the 2D covariance matrix using the affine approximation of the projective transformation:
   $$ \bm{\Sigma}'_i = \mathbf{J} \mathbf{W} \bm{\Sigma}_i \mathbf{W}^T \mathbf{J}^T $$
   where $\mathbf{J}$ is the Jacobian matrix of the affine approximation, $\mathbf{W}$ is the view transformation matrix, and $\bm{\Sigma}_i$ is the original 3D covariance [S1].

2. **Compute Final Opacity $\alpha_i$**: For a pixel at position $\bm{x}'_i$, calculate the Gaussian's contribution opacity:
   $$ \alpha_i = o_i \cdot \left(-\frac{1}{2} (\bm{x}'_i - \bm{\mu}'_i)^T {\bm{\Sigma}'_i}^{-1} (\bm{x}'_i - \bm{\mu}'_i)\right) $$
   [S1]

3. **Compute Color $\mathbf{c}_i$**: Evaluate the spherical harmonic function $\mathrm{Y}$ using the distance from the camera focal point $\mathbf{f}$ to the Gaussian center $\bm{\mu}_i$ and the coefficients $\mathbf{h}_i$:
   $$ \mathbf{c}_i = \mathrm{Y}(\|\mathbf{f} - \bm{\mu}_i\|, \mathbf{h}_i) $$
   [S1]

4. **Accumulate Weighted Sum**: For each pixel, iterate over all overlapping Gaussians (or use an active set for optimization) and accumulate the weighted color sum and total weight:
   $$ \text{WeightedColor} = \sum_{i=1}^{N} \mathbf{c}_i \alpha_i w_i, \quad \text{TotalWeight} = \sum_{i=1}^{N} \alpha_i w_i $$
   [S1]

5. **Compute Transmittance $T$**: Calculate the product of $(1 - \alpha_i)$ for all overlapping Gaussians:
   $$ T = \prod_{i=1}^{N} (1-\alpha_i) $$
   [S1]

6. **Compute Final Color $\mathbf{C}$**: Combine the background color $\mathbf{c}_0$, the transmittance $T$, and the weighted average of the Gaussian colors:
   $$ \mathbf{C} = T \mathbf{c}_0 + (1-T) \frac{\text{WeightedColor}}{\text{TotalWeight}} $$
   [S1]

**Parameters**
- **Learnable Weight $w_i$**: A scalar value associated with each Gaussian that is larger when the Gaussian is near the camera [S1]. The exact functional form is defined in reference [14] and is not provided in the source text [S1].

**Edge Cases and Pitfalls**
- **Division by Zero**: If $\text{TotalWeight} = 0$ (no Gaussians overlap or all $\alpha_i w_i = 0$), the weighted average term is undefined [G]. In this case, the result should default to $T \mathbf{c}_0$ [G].
- **Precision**: The product $T = \prod (1-\alpha_i)$ can underflow to zero for many overlapping Gaussians, which is mathematically correct but may cause numerical issues if not handled with log-space accumulation in implementation [G].
- **Weight Definition**: The source states $w_i$ is "larger when gaussian near to camera" but does not provide the explicit formula for $w_i$ in the text, citing [14] instead [S1]. Implementers must refer to [14] for the exact definition of $w_i$ [S1].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Eliminates the need for depth sorting, which simplifies parallelization on GPU and avoids sorting artifacts [S1].
- **Limitations**: Approximates order-dependent transparency; accuracy depends on the quality of the learned weights $w_i$ [S1].

## Background
- **Origin**: The weighted OIT rendering equation was first defined in reference [22] and adopted from reference [14] [S1]. It is applied to 3DGS to improve order-independent transparency reconstruction methods [S1].
- **Development**: The method is integrated into the "SparseOIT" framework, which introduces acceleration strategies like the active set method to improve performance [S1].

## Sources
[S1] SparseOIT: Improving Order-Independent Transparency 3DGS via Active Set Method, https://doi.org/10.48550/arXiv.2605.13855, fetched 2026-10-29

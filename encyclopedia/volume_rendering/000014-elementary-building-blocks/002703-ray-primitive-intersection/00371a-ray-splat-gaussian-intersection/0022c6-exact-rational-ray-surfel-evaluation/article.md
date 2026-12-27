# Exact Rational Ray-Surfel Evaluation

Also called: 2DGS Ray-Surfel Intersection, Homography-based Ray-Surfel Intersection, Per-Pixel Ray-Splat Intersection, Screen-space Homography Surfel Intersection

## Overview
Exact Rational Ray-Surfel Evaluation computes the precise intersection of a viewing ray with a flat surfel (a planar primitive) in its local $(u, v)$ coordinates to determine opacity and shading [S2, unofficial][S3]. It solves the problem of accurate perspective-correct projection of point splats to image space, which is required for high-fidelity rendering of Gaussian Splatting variants [S1]. It sets itself apart from parametrized intersection methods by computing the projection and distance to the splat center individually for each pixel, rather than interpolating parameters from quad corners [S1]. It differs from the standard 2DGS formulation by using a homography approximation around the screen-space bounding box center to avoid per-pixel cross products and divisions, reducing computational cost while maintaining visual fidelity [S2, unofficial][S3].

## How it works
**Inputs:**
- Pixel screen coordinates $(x_p, y_p)$.
- World-to-screen transformation matrix $W \in \mathbb{R}^{4\times4}$ [S3].
- Surfel-to-world transformation matrix $H \in \mathbb{R}^{4\times4}$ [S3].
- Surfel center opacity $o_i$ [S3].
- Surfel center local coordinates $(u_0, v_0)$ [S2, unofficial].
- Jacobian matrix $\mathbf{J}$ of the homography at the center [S2, unofficial].
- Ray direction $d$ at the center [S2, unofficial].
- Offset vector $\Delta$ from the center to the current pixel in screen space [S2, unofficial].

**Outputs:**
- Local intersection coordinates $(u_j, v_j)$ [S3].
- Per-pixel opacity $\alpha_i$ [S3].

**Data Structures:**
- Homogeneous plane vectors $h_x, h_y \in \mathbb{R}^4$ [S3].
- Transformed plane vectors $h_u, h_v \in \mathbb{R}^4$ [S3].
- 2x2 system components derived from $h_u, h_v$ [S3].

**Steps:**
1. Define screen-space planes for the pixel $(x_p, y_p)$:
   $$h_x = (-1, 0, 0, x_p)^\top$$
   $$h_y = (0, -1, 0, y_p)^\top$$
   [S3]

2. Transform these planes into the surfel-local frame using the combined world-to-screen and surfel-to-world transformation:
   $$h_u = (WH)^\top h_x$$
   $$h_v = (WH)^\top h_y$$
   [S3]

3. Solve the 2x2 linear system for the intersection coordinates $(u_j, v_j)$ in the surfel's local frame:
   $$u_j = \frac{h_u^2 h_v^4 - h_u^4 h_v^2}{h_u^1 h_v^2 - h_u^2 h_v^1}$$
   $$v_j = \frac{h_u^4 h_v^1 - h_u^1 h_v^4}{h_u^1 h_v^2 - h_u^2 h_v^1}$$
   [S3]
   Here, $h_u^k$ and $h_v^k$ denote the $k$-th component of the vectors $h_u$ and $h_v$ respectively.

4. Compute the per-pixel opacity using a 2D Gaussian evaluated in the surfel plane:
   $$\alpha_i = o_i \exp\left(-\frac{u_j^2 + v_j^2}{2}\right)$$
   [S3]

**Alternative Homography Approximation:**
For performance optimization, the intersection can be approximated using a homography expansion around the center of the screen-space bounding box [S2, unofficial]. This avoids per-pixel cross products and divisions [S2, unofficial].

1. Calculate the offset $\Delta$ from the bounding box center to the current pixel [S2, unofficial].
2. Compute the local coordinates $(u, v)$ using the Jacobian $\mathbf{J}$ and ray direction $d$:
   $$u = u_0 + \frac{(\mathbf{J}\Delta)_u}{1 + d^{\top}\Delta}$$
   $$v = v_0 + \frac{(\mathbf{J}\Delta)_v}{1 + d^{\top}\Delta}$$
   [S2, unofficial]
   Here, $(u_0, v_0)$ is the center coordinate, $\mathbf{J}$ is the Jacobian, and $d$ is the ray direction [S2, unofficial].

**Pitfalls:**
- The hardware rasterizer does not support a native ray–surfel intersection variant, so performance benchmarks for the exact rational method are typically measured on software rasterizers (e.g., CUDA) [S2, unofficial].
- Precision issues may arise if the denominator $h_u^1 h_v^2 - h_u^2 h_v^1$ approaches zero, which corresponds to degenerate cases where the ray is parallel to the surfel plane or the pixel is at infinity [S3].

## Subtopics

### [Closed-form perspective-correct surfel rasterization](3523-closed-form-perspective-correct-surfel-rasterization.md)
A rasterization technique for planar surfels that computes screen-space texture coordinates $(u, v)$ using an algebraically exact rational function of pixel position, avoiding per-pixel cross products and vector constructions. It sets itself apart from the reference 2DGS formulation by replacing the per-pixel cross-product-based inversion with a precomputed affine approximation, reducing computational cost while maintaining visual fidelity.

### Closed-form Intersection
Uses a closed-form ray-surfel intersection calculation instead of the 2DGS formulation to improve performance on fragment-bound scenes [S2, unofficial]. The saving is per fragment, so fragment-bound scenes gain the most (+47% on stump and flowers) and scenes bound by sorting and binning gain the least (+20% on train) [S2, unofficial]. The hardware rasterizer has no ray–surfel variant, so the 2DGS intersection comparison was timed only on the CUDA renderer [S2, unofficial].

## Operating characteristics
**Time Complexity:** The exact rational method requires solving a 2x2 system per pixel, involving several multiplications and one division [S3]. The homography approximation reduces this to a few multiplications and one division per pixel, avoiding the cross-product-like operations of the standard 2DGS method [S2, unofficial].

**Memory Complexity:** Minimal additional memory per pixel, storing only the transformed plane vectors or Jacobian components [S2, unofficial][S3].

**Performance:** Hardware rasterization of the surfel's screen-space bounding box significantly improves throughput. On matched hardware rasterizers, the method achieves 1.8× higher frame rates than the CUDA software implementation on Mip-NeRF 360, Tanks & Temples, and Deep Blending datasets [S2, unofficial]. The mean frame rates rise to 2698, 3016, and 4413 FPS respectively [S2, unofficial]. The method remains 1.1–1.5× faster than Speedy-Splat at lower LPIPS [S2, unofficial].

**Strengths:**
- High visual fidelity due to per-pixel exact intersection [S1].
- Significant performance gains in fragment-bound scenes [S2, unofficial].
- Compatible with hardware rasterization for the bounding box [S2, unofficial].

**Limitations:**
- Higher per-pixel computational cost compared to parametrized intersection methods [S1].
- Performance gains are less pronounced in scenes bound by sorting and binning rather than fragment processing [S2, unofficial].
- Requires careful handling of degenerate cases where the ray is parallel to the surfel plane [S3].

## Background
The method inherits the ray-surfel intersection approach from 2DGS, where instead of projecting a covariance, each pixel ray is intersected with the surfel plane to determine intersection coordinates in the local frame [S3]. It was developed to address the computational cost of per-pixel ray-disk intersection tests in point splatting [S1]. The homography-based approximation leverages the fact that a flat surface seen in perspective maps to the image by a homography, allowing for efficient computation of $(u, v)$ coordinates [S2, unofficial]. This technique is used in modern Gaussian Splatting variants to achieve high-quality rendering with improved performance [S2, unofficial][S3].

## Sources
[S1] Multi-view point splatting, https://doi.org/10.1145/1174429.1174479, fetched 2026-11-03
[S2] Bake It Till You Make It: Ultrafast Spatial Texture-Atlas Splatting, https://doi.org/10.48550/arXiv.2607.13808, fetched 2026-10-29 (unofficial)
[S3] Fourier Splatting: Generalized Fourier encoded primitives for scalable radiance fields, https://doi.org/10.48550/arXiv.2603.19834, fetched 2026-10-30

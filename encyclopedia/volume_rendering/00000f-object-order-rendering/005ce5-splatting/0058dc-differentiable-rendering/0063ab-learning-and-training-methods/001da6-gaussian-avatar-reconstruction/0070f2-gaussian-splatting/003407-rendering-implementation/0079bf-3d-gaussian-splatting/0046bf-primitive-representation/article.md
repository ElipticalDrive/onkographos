# Primitive Representation

Also called: Gaussian Primitives, 3D Gaussian Splatting Primitives

## Overview
Primitive Representation defines the geometric and probabilistic entities used to represent 3D scenes in differentiable splatting methods [G]. It serves as the fundamental input to the rendering pipeline, where primitives are projected to screen space and rendered via alpha compositing [G]. What sets it apart from its siblings is the specific choice of the 3D Gaussian ellipsoid as the base density function, defined by mean, covariance, and opacity, which allows for closed-form integration along view rays and fast affine projection [G].

## Shared principles
All primitive representations in this family share the core requirement of defining a 3D primitive with a position, orientation, scale, and appearance attributes [G]. The standard 3D Gaussian primitive is defined by a mean $\boldsymbol{\mu}$ for position, a covariance $\Sigma$ for shape and orientation, and appearance attributes like Spherical Harmonics coefficients and opacity $\alpha$ [G]. Parameterized as $\Sigma^w = R S S^T R^T$ in world space, where $R$ is rotation and $S$ is scaling [G]. The rendering pipeline projects these 3D primitives to 2D screen space [G]. The covariance transforms via the view matrix $W$ and projection Jacobian $J$: $\Sigma = J W \Sigma^w W^T J^T$ [G]. The integral of the 3D density along the view direction yields the 2D splat density [G].

## Subtopics

### [GaussianSet Data Structure](2074-gaussianset-data-structure.md)
The GaussianSet is a data structure representing a collection of 3D Gaussian primitives, storing their means, orientations, scales, opacities, and spherical harmonics coefficients while computing their covariance matrices [G]. It serves as the input container for a rendering pipeline that projects these primitives to screen space, where a simplified implementation treats them as depth-dependent circles with Gaussian-weighted opacity and alpha blending [G]. It builds on [Primitive Representation](11838-primitive-representation.md) by maintaining discrete, learnable parameters for each primitive [G].

### [MaskGaussian](4242-maskgaussian.md)
MaskGaussian is a differentiable rendering method that models 3D Gaussian primitives as probabilistic entities, attaching a learnable inclusion probability to each primitive to control model size during training. It solves the problem of sub-optimized reconstruction caused by deterministic pruning, where Gaussians removed early in training cannot recover even if they become important later. It sets itself apart from standard mask-based pruning (e.g., Compact3DGS) by applying the mask during alpha-compositing rather than to Gaussian attributes like opacity or scale, ensuring that masked-out Gaussians still participate in rasterization and receive meaningful gradients.

### [2D Gaussian Splatting Rasterization](4815-2d-gaussian-splatting-rasterization.md)
2D Gaussian Splatting Rasterization is a differentiable rendering technique that represents scene geometry and radiance using semi-opaque 2D Gaussian primitives (surfels). It solves the problem of accurate ray-splat intersection and normal estimation by replacing 3D ellipsoids with 2D oriented planar disks, which allows for more precise surface reconstruction and view-consistent geometry. What sets it apart from its siblings, such as [3D Gaussian Splatting Rasterization](2812-3d-gaussian-splatting-rasterization.md), is the use of 2D Gaussians defined by tangential vectors and a zero depth scale, enabling direct normal extraction via the cross product of tangents and avoiding degenerate line projections through low-pass filtering. It builds on [Primitive Representation](11838-primitive-representation.md) by projecting these 2D primitives to screen space and accumulating color, alpha, depth, and normal maps via front-to-back alpha compositing.

### [Gaussian Conditional Probability Formulation](4937-gaussian-conditional-probability-formulation.md)
This method decomposes a 3D Gaussian probability density into a product of a marginal distribution along the depth axis and a conditional distribution over the 2D coordinates given the depth. It treats the unnormalized 4D Gaussian as a special probability distribution over spatial coordinates $(u, v)$ and time $t$, enabling factorization into temporal and conditional spatial components. This factorized approach provides a computationally efficient way to model volumetric data for slice-based rendering or tomographic reconstruction compared to processing the full 3D density directly.

### [Primitive Geometry and Distribution](6228-primitive-geometry-and-distribution.md)
This family defines the geometric primitives used to represent 3D scenes in differentiable splatting methods, extending the standard 3D Gaussian ellipsoid to alternative shapes, distributions, and dimensionalities [G]. It addresses specific limitations of standard volumetric representations by introducing specialized primitives: planar disks for surface reconstruction [2D Gaussian Splatting](6068-2d-gaussian-splatting.md), fat-tailed distributions for non-monotonic density modeling [3D Student's t Distribution Splatting](4352-3d-student-s-t-distribution-splatting.md), generalized exponential functions for high-frequency content [Generalized Exponential Splatting](4684-generalized-exponential-splatting.md), and transparent polyhedra for linear volumetric rendering [LinPrim Octahedron Representation]. It differs from sibling methods by varying the fundamental density function or geometric support of the primitive while maintaining the core splatting pipeline of projection and alpha compositing [G].

### [3D Half-Gaussian Splatting](9011-3d-half-gaussian-splatting.md)
3D Half-Gaussian Splatting (3D-HGS) is a reconstruction kernel for 3D Gaussian Splatting that replaces the standard full 3D Gaussian with a 3D Half-Gaussian to address shape and color discontinuities (Gibbs phenomenon) at object boundaries and texture-rich areas. It achieves higher rendering quality without compromising speed by allowing each half of the split Gaussian to have different opacity values while sharing geometric parameters. Unlike 2D-GS, which performs surface rendering, 3D-HGS retains volumetric rendering to preserve performance while enabling accurate modeling of discontinuous functions.

### [Texture and Appearance Representation](9528-texture-and-appearance-representation.md)
Texture and Appearance Representation covers methods that extend 3D Gaussian primitives with appearance attributes to determine color during rendering [G]. It solves the limitation of static color storage by enabling high-frequency details or view-dependent effects without excessively increasing the number of primitives. It sets itself apart from sibling methods like [GaussianSet Data Structure](2074-gaussianset-data-structure.md) by focusing on the semantic definition of color rather than memory layout, and from [Primitive Geometry and Distribution](6228-primitive-geometry-and-distribution.md) by addressing radiance rather than shape [G].

### [Bézier Gaussian Triangle](11816-b-zier-gaussian-triangle.md)
The Bézier Gaussian Triangle (BG-Triangle) is a hybrid 3D primitive representation that combines Bézier triangle surfaces for explicit geometry with 3D Gaussian sub-primitives for appearance, enabling differentiable rendering with sharp boundaries. It solves the problem of blurry or aliased edges common in pure Gaussian splatting by defining the object's silhouette and surface topology via parametric Bézier patches, while using Gaussians only for shading and color. Unlike standard 3D Gaussian Splatting, which relies on the overlap of many opaque Gaussians to form shapes, BG-Triangle maintains distinct, sharp boundaries between primitives, making it particularly suitable for vectorization and compact scene representation.

### Gaussian Surfels
- [S1, unofficial] Uses zero-thickness oriented surfels.

### Negative Component Splatting
- [S2] A technique using negative density components in a mixture model to enhance representational power and parameter efficiency, allowing subtraction of color/density to capture complex topologies (e.g., holes) with fewer components.
- [S2] The rendering equation uses signed weights $w \in \mathbb{R}$ (instead of $w > 0$) in the standard alpha-compositing sum: $C(u) = \sum_{i=1}^N c_i o_i T_i^{2D}(u) \prod_{j=1}^{i-1} (1 - o_j T_j^{2D}(u))$, where $o_i$ is opacity and $T_i^{2D}$ is the 2D component function.
- [S2] Opacity constraint: Opacity $o$ is constrained by a tanh function during learning so that $o \in [-1, 1]$, allowing positive and negative components to dynamically change signs while being bounded.
- [S2] Using squared negative components (Eq. 5: $P(x) = (\sum w_i T_i(x))^2$) introduces pairwise interactions between all $K$ components, increasing evaluation complexity to $O(n^2)$, which is significantly slower. Therefore, the linear sum (Eq. 3) with signed weights is used instead [S2].

## Background
The concept of representing scenes with Gaussian primitives for rendering originated with the introduction of 3D Gaussian Splatting (3DGS) by Kerbl et al. in 2023 [G]. The field has since expanded to include various modifications such as 2D Gaussian Splatting for surface reconstruction, half-Gaussians for handling discontinuities, and hybrid representations like Bézier Gaussians for sharp boundaries [G].

## Sources
[S1] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S2] 3D Student Splatting and Scooping, https://doi.org/10.1109/cvpr52734.2025.01960, fetched 2026-10-29

# Deformable Beta Splatting

Also called: Beta Kernel Splatting, Liu et al, 2025a, Spherical Beta Splatting

## Overview
Deformable Beta Splatting (DBS) is a volume rendering method that replaces the fixed Gaussian splatting kernel with a deformable Beta Kernel to better capture flat surfaces and specular highlights, and replaces Spherical Harmonics with Spherical Beta for view-dependent color [S1]. It solves the problem of limited geometric fidelity and view-dependent appearance modeling inherent in standard 3D Gaussian Splatting (3DGS) [S1]. DBS focuses on optimizing the 3D spatial kernel shape and color encoding parameters within the standard 3D splatting framework [S1].

## How it works
**Inputs:** Camera parameters (view matrix $W$), initial scene primitives, training images [G].
**Outputs:** Rendered image, optimized primitive parameters [G].

**Data Structures:**
Each 3D Ellipsoidal Beta Primitive $B$ is defined by the parameter set:
$$B = \{\mu, o, q, s, b, f\}$$
*   $\mu \in \mathbb{R}^3$: Center of the primitive in 3D space [S1].
*   $o \in [0, 1]$: Opacity [S1].
*   $q \in [-1, 1]^4$: Rotation quaternion [S1].
*   $s \in [0, \infty)^3$: Scale of the ellipsoidal shape [S1].
*   $b \in \mathbb{R}$: Learnable shape parameter for the Beta Kernel [S1].
*   $f \in \mathbb{R}^d$: Feature vector encoding view-dependent color. The dimension scales as $3 + 6M$, where $3$ is for the base color $c_0$ and $6M$ is for $M$ lobes (each having reflection direction $\hat{R}_m$, color $c_m$, and shininess $b_m$) [S1].

**Steps:**

1.  **Primitive Initialization:** Initialize $b=0$ for all primitives to ensure the Beta Kernel initially resembles a Gaussian [S1]. Initialize other parameters ($\mu, o, q, s$) similar to 3DGS [G]. Initialize Spherical Beta parameters: base color $c_0$ and $M$ lobes, each with reflection direction $\hat{R}_m$, color $c_m$, and shininess $b_m$ [S1].
2.  **Covariance Construction:** Construct the 3D covariance matrix $\Sigma$ from scale $s$ and rotation $q$:
    $$\Sigma = R S S^T R^T$$
    where $R$ is the rotation matrix derived from quaternion $q$, and $S$ is the diagonal matrix with scale factors $s$ [S1].
3.  **Projection:** Project the 3D primitive into the 2D image plane using the viewing transformation $W$ [S1]. Calculate the projected center $\mu'$ and the 2D covariance matrix $\Sigma'$:
    $$\Sigma' = J W \Sigma W^T J^T$$
    where $J$ is the projection Jacobian [G].
4.  **Distance Calculation:** For a pixel at position $\mathbf{x}$, calculate the squared Mahalanobis distance $r_i(\mathbf{x})^2$ for each primitive $i$:
    $$r_i(\mathbf{x})^2 = (\mathbf{x} - \mu'_i)^T (\Sigma'_i)^{-1} (\mathbf{x} - \mu'_i)$$
    The squared distance is normalized to the $[0, 1]$ domain to satisfy the Beta kernel's input constraint [S1].
5.  **Beta Kernel Evaluation:** Evaluate the Beta Kernel function for primitive $i$:
    $$\mathcal{B}_i = (1 - r_i(\mathbf{x})^2)^{\beta(b_i)}$$
    where $\beta(b_i) = 4e^{b_i}$ [S1][S2, unofficial].
6.  **Spherical Beta Color Evaluation:** Calculate the view-dependent color $c_i(\hat{V})$ for primitive $i$ given view direction $\hat{V}$:
    $$c_i(\hat{V}) = c_{0,i} + \sum_{m=1}^{M} \mathcal{B}(1 - \hat{R}_{m,i} \cdot \hat{V}; b_{m,i}) c_{m,i}$$
    where:
    *   $c_{0,i}$ is the diffuse/base color (3D vector) [S1].
    *   $\hat{R}_{m,i}$ is the normalized reflection direction for lobe $m$ [S1].
    *   $\hat{V}$ is the normalized view direction [G].
    *   $b_{m,i}$ is the shininess parameter for lobe $m$ [S1].
    *   $c_{m,i}$ is the color of the $m$-th lobe (3D vector) [S1].
    *   $\mathcal{B}(u; b) = (1-u)^{4e^b}$ is the Beta kernel applied to the dot product term [S1].
7.  **Alpha Compositing:** Sort primitives front-to-back [S1]. Composite the pixel color $\mathbf{C}(\mathbf{x})$:
    $$\mathbf{C}(\mathbf{x}) = \sum_{i=1}^N c_i(\hat{V}_i) o_i \mathcal{B}_i \prod_{j=1}^{i-1} \left(1 - o_j \mathcal{B}_j\right)$$
    where $N$ is the number of primitives contributing to the pixel [S1].

**Parameters:**
*   $b$: Learnable real-valued parameter controlling the shape of the Beta Kernel. Initialized to 0 [S1][S2, unofficial].
    *   $b < 0$: Generates flatter surfaces with sharper cutoffs, suitable for solid geometry [S1][S2, unofficial].
    *   $b > 0$: Generates sharper peaks for high-frequency details [S1][S2, unofficial].
    *   $b = 0$: Kernel is almost identical to a Gaussian (domain scaled by $3\sigma$) [S1].
*   $M$: Number of Spherical Beta lobes per primitive. Feature dimension scales as $3 + 6M$ [S1].
*   $b_m$: Shininess parameter for lobe $m$. Smaller $b_m$ values result in broader reflections; higher $b_m$ values correspond to sharper specular highlights [S1].

**Pitfalls:**
*   The Beta kernel closely approximates a scaled Gaussian when $b$ is initialized to 0 [S2, unofficial].
*   The domain of the Beta kernel is $x \in [0, 1]$ [S1]. The bounded nature of the Beta kernel requires normalizing the squared Mahalanobis distance to this range to avoid undefined behavior (negative base for fractional exponent) [S1][S2, unofficial].

## Subtopics

### [Universal Beta Splatting](9234-universal-beta-splatting.md)
Universal Beta Splatting (UBS) is a unified framework for explicit radiance field rendering that generalizes 3D Gaussian Splatting to N-dimensional anisotropic Beta kernels. It solves the problem of modeling complex light transport, view-dependent appearance, and scene dynamics simultaneously without requiring auxiliary color encodings (such as spherical harmonics) or separate networks. Unlike its siblings, UBS natively incorporates view and temporal dimensions into the kernel's query space, allowing the primitive's mean and covariance to adapt to these conditions via Beta-modulated conditional slicing. This approach achieves significant parameter efficiency (e.g., a 41% reduction over 3DGS for static scenes) while maintaining backward compatibility with Gaussian splatting as a special case.

### [Beta Decomposition](23069-beta-decomposition.md)
Beta Decomposition is a post-training analysis technique that separates a Deformable Beta Splatting scene into distinct geometric frequency bands and diffuse/specular lighting components by leveraging the Beta Kernel's parameterization. It enables the isolation of low-frequency solid geometry from high-frequency textures, and the separation of static diffuse color from view-dependent specular highlights, capabilities not available in standard Gaussian Splatting.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Storage per primitive includes $\mu, o, q, s, b$ (similar to 3DGS) plus the Spherical Beta features [S1]. The feature dimension is $3 + 6M$ floats [S1].
*   **Performance:** DBS improves photorealism over 3DGS, particularly for flat surfaces and specular highlights [S1]. It avoids the aliasing artifacts and smoothness limitations of low-order SH [S1].
*   **Strengths:** Adaptive kernel shape allows modeling of both flat geometry and high-frequency details. Spherical Beta provides efficient, sharp specular modeling [S1].
*   **Limitations:** Requires optimization of the additional shape parameter $b$. The bounded nature of the Beta kernel requires normalizing the squared Mahalanobis distance to the $[0, 1]$ domain [S1][S2, unofficial].
*   **When to use:** Not given in the sources [S1].
*   **When not to use:** Not given in the sources [S1].

## Background
Deformable Beta Splatting (DBS) was proposed by Liu et al. in 2025 [S1]. It addresses the limitations of 3D Gaussian Splatting (3DGS) [Kerbl et al. 2023], specifically its reliance on a fixed, smooth splatting kernel and low-order Spherical Harmonics (SH) encoding, which hampers the capture of flat surfaces and specular highlights [S1]. The method is inspired by the Phong Reflection Model [Phong 1975] for color encoding and the Beta distribution [Johnson et al. 1995] for the kernel shape [S1]. It builds on the concept of explicit scene representations and point-based rendering [Zwicker et al. 2001] [S1].

## Sources
[S1] Deformable Beta Splatting, https://doi.org/10.1145/3721238.3730716, fetched 2026-11-08
[S2] Universal Beta Splatting, https://doi.org/10.48550/arXiv.2510.03312, fetched 2026-10-30 (unofficial)

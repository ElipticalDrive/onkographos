# Transmittance of Gaussian Splatting

Also called: Proposition 2, Ray-marching equivalence of Gaussian Splatting

## Overview
This method establishes that the image formation model of Gaussian Splatting (alpha-blending) is equivalent to a ray-marching volumetric rendering model under assumptions of statistical independence and non-overlapping Gaussian primitives [S1]. It proves that the discrete accumulation of 2D Gaussian splats corresponds to the continuous integration of a view-dependent attenuation field [S1]. This equivalence validates the rasterization approach as a valid approximation of volume rendering, allowing for the interpretation of Gaussian opacity as integrated density along rays [S1].

## How it works
**Inputs:**
- Ray origin $\mathbf{o} \in \mathbb{R}^3$ and direction $\mathbf{w} \in S^2$ [S1].
- Set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$, where each $G_i(\mathbf{x})$ is a multivariate Gaussian distribution [G].
- View-dependent color $\mathbf{c}_i(\mathbf{w})$ for each Gaussian [S1].

**Outputs:**
- Total transmittance $T_{\mathbf{o}, \mathbf{w}}(t)$ at distance $t$ [S1].
- Attenuation coefficient $\sigma(\mathbf{x}, \mathbf{w})$ [S1].
- Rendered color $C_{\mathbf{o}, \mathbf{w}}$ [S1].

**Data Structures:**
- The Gaussian $G_i(\mathbf{x})$ is defined by its mean $\boldsymbol{\mu}_i$, covariance $\boldsymbol{\Sigma}_i$, and opacity $\alpha_i$ [G].
- The 2D projection of the Gaussian onto the image plane is used to compute the value along the ray [G].

**Steps:**

1.  **Assume Statistical Independence and Non-Overlap:**
    Assume that the Gaussians are statistically independent [S1]. This implies that the total attenuation coefficient is the sum of individual coefficients, and the total transmittance is the product of individual transmittances [S1]. Additionally, assume the Gaussians do not overlap in the 3D domain, or that overlap is negligible, similar to the sorting assumption in alpha blending [S1].

2.  **Define Individual Transmittance:**
    For a single Gaussian $G_i$, the transmittance along a ray is derived from the integral of its attenuation [S1]. The contribution of the $i$-th Gaussian to the transmittance at distance $t$ is given by:
    $$ T_{\mathbf{o}, \mathbf{w}}^{(i)}(t) = 1 - \bar{G}_{\mathbf{o}, \mathbf{w}}^{(i)}(t) $$
    where $\bar{G}_{\mathbf{o}, \mathbf{w}}^{(i)}(t)$ is the capped Gaussian value along the ray:
    $$ \bar{G}_{\mathbf{o}, \mathbf{w}}^{(i)}(t) = G_i(\mathbf{o} + \min(t, t_{G_i}^{\mathbf{o}, \mathbf{w}})\mathbf{w}) $$
    Here, $t_{G_i}^{\mathbf{o}, \mathbf{w}}$ is the distance along the ray where the Gaussian $G_i$ reaches its maximum contribution [S1].

3.  **Compute Total Transmittance:**
    The total transmittance at distance $t$ is the product of the individual transmittances for all $N$ Gaussians:
    $$ T_{\mathbf{o}, \mathbf{w}}(t) = \prod_{i=1}^N \left(1 - \bar{G}_{\mathbf{o}, \mathbf{w}}^{(i)}(t)\right) \quad (17) $$
    This is derived from the exponential transport equation under the assumption of statistical independence [S1]:
    $$ T_{\mathbf{o}, \mathbf{w}}(t) = \exp \left( - \int_0^t \sum_i \sigma_i(\mathbf{o} + s\mathbf{w}, \mathbf{w}) ds \right) = \prod_i T_{\mathbf{o}, \mathbf{w}}^{(i)}(t) $$

4.  **Derive Attenuation Coefficient:**
    The view-dependent attenuation coefficient $\sigma(\mathbf{x}, \mathbf{w})$ is defined such that it generates the transmittance in Equation (17) [S1]. It is given by:
    $$ \sigma(\mathbf{x}, \mathbf{w}) = \sum_{i=1}^N \max(0, -\mathbf{w} \cdot \nabla \log(1 - G_i(\mathbf{x}))) \quad (18) $$
    Note that this attenuation factor is not reciprocal: $\sigma(\mathbf{x}, \mathbf{w}) \neq \sigma(\mathbf{x}, -\mathbf{w})$ in general, as each Gaussian contributes to attenuation only before the ray reaches its point of maximum contribution [S1].

5.  **Compute Rendered Color:**
    To verify equivalence with alpha blending, order the $M$ Gaussians with positive projection along the ray by increasing distance from the origin $\mathbf{o}$ [S1]. Define intervals $t_0=0 < t_1 < \dots < t_M=+\infty$ such that within $[t_{i-1}, t_i]$, only Gaussian $i$ contributes significantly and previous Gaussians are fully attenuated [S1]. The rendered color is:
    $$ C_{\mathbf{o}, \mathbf{w}} = \sum_{i=1}^M \mathbf{c}_i(\mathbf{w}) \bar{G}_{\mathbf{o}, \mathbf{w}}^{(i)}(t_{\mathbf{o}, \mathbf{w}}^{G_i}) \prod_{j=1}^{i-1} \left( 1 - \bar{G}_{\mathbf{o}, \mathbf{w}}^{(j)}(t_{\mathbf{o}, \mathbf{w}}^{G_j}) \right) \quad (31) $$
    This formula matches the standard alpha-blending equation used in Gaussian Splatting rasterization [S1].

**Parameters:**
- Assumptions: (a) Statistical independence of Gaussians [S1]. (b) Non-overlapping Gaussian primitives [S1]. The non-overlap assumption is approximate, similar to the sorting approximation in alpha blending [S1].

**Edge Cases and Pitfalls:**
- **Reciprocity:** The attenuation coefficient $\sigma(\mathbf{x}, \mathbf{w})$ is not symmetric with respect to ray direction. Reversing the ray changes the attenuation profile because Gaussians only attenuate light before their peak contribution [S1].
- **Overlap:** The equivalence relies on the non-overlap assumption. In practice, Gaussians may overlap, but the alpha-blending approximation remains effective [S1].

## Subtopics

### Gaussian Splatting Volume Rendering Derivation
This variant details the local affine approximation used in Gaussian Splatting [S2, unofficial]. It assumes that light rays from the camera center are parallel, causing the 3D Gaussian values on each ray to form a 1D Gaussian function $G_{uv}(t)$ [S2, unofficial]. The rendered value is the integral of this 1D Gaussian: $G'_{2D}(u, v) = \int_{-\infty}^{+\infty} G_{uv}(t) \, dt$ [S2, unofficial]. This integral is proportional to the maximum value of $G_{uv}(t)$ because the variance is identical across rays, and the maximum value is normalized to the opacity $o$ [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Provides a theoretical foundation for Gaussian Splatting as a volume rendering method [S1]. Allows for the interpretation of Gaussian opacity as integrated density [S1].
- **Limitations:** Relies on the non-overlap assumption, which may not hold in dense scenes [S1]. The attenuation coefficient is view-dependent and non-reciprocal, complicating direct volume rendering implementations without careful handling [S1].

## Background
The equivalence between Gaussian Splatting and volume rendering was formally established in "From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians" [S1]. The work builds on the original Gaussian Splatting paper and RayGauss [7], extending the understanding of how discrete splats relate to continuous density fields [S1]. The local affine approximation is discussed in "Geometry-Grounded Gaussian Splatting" [S2, unofficial].

## Sources
[S1] From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians, https://doi.org/10.1007/978-3-032-37095-2_4, fetched 2026-10-29
[S2] Geometry-Grounded Gaussian Splatting, https://arxiv.org/abs/2601.17835v2, fetched 2026-10-26 (unofficial)

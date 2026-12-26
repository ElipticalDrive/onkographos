# Occlusion-Aware Radiometric Derivatives in Media

Also called: Concentric triangulations, Piecewise linear radiance approximation in media, Piecewise linear radiance representation, Radiometric Derivatives in Media, Second-Order Occlusion-Aware Volumetric Radiance Caching derivatives

## Overview
This method approximates the radiance $L(\mathbf{x}, \vec{\omega}_0)$ at a media point $\mathbf{x}$ as a piecewise linear representation of incoming radiance, enabling first- and second-order derivative computation for extrapolation [S1, S2]. It extends surface-based radiometric derivative techniques to participating media by using concentric triangulations and geometry terms that explicitly account for transmittance [S1]. Unlike surface-only approaches, it models visibility changes as changes in the 3D geometry term between triangle points and the observer, providing a unified formulation for volumetric scenes [S1, S2].

## How it works
**Inputs:**
*   A query point $\mathbf{x}$ in a participating medium [S1].
*   A set of stochastic angular samples $\mathbf{y}_s$ distributed around $\mathbf{x}$ [S1].
*   Scene geometry for intersection testing [S1].

**Outputs:**
*   Approximated radiance $L(\mathbf{x}, \vec{\omega}_0)$ and its first- and second-order derivatives ($\nabla L$ and $\mathbf{H}L$) [S1].

**Data Structures:**
*   **Concentric Rings ($\mathcal{R}$):** A set of rings at increasing distances $r_i$ from $\mathbf{x}$ [S1].
*   **Segments/Triangles ($\mathcal{L}_i$):** For each ring $r_i$, a set of segments (2D) or triangles (3D) $\mathcal{L}_i$ formed by connecting adjacent angular samples [S1].
*   **Sample Points ($\mathbf{y}$):** Vertices of the triangulation; for surfaces, $\mathbf{y}$ is the first intersection point, and for media, $\mathbf{y}$ lies on the ring at distance $r_i$ [S1].
*   **Geometry Term ($G$):** A scalar encoding visibility and solid angle attenuation; in 2D, $G = \frac{\cos \theta_y}{\|\mathbf{x}\mathbf{y}\|}$, where $\theta_y$ is the projected angle of the segment towards $\mathbf{x}$ and $\|\mathbf{x}\mathbf{y}\|$ is the distance [S2]. In 3D, it generalizes to the standard geometry term between the triangle points $\mathbf{y} \in \triangle$ and $\mathbf{x}$ [S1].

**Steps:**
1.  **Angular Sampling:** Generate a set of stochastic directions around $\mathbf{x}$ to define sample points $\mathbf{y}_s$ [S1].
2.  **Ring Construction:** Define concentric rings $\mathcal{R}$ at increasing distances $r_i$; the outermost ring $r_s$ has all its vertices on surface intersections [S1].
3.  **Sample Placement:** For each direction, locate the first surface intersection $\mathbf{y}_{\text{surf}}$; if occluding geometry exists closer than distance $r_i$, place a zero-radiance sample at $\mathbf{y}_{\text{surf}}$, otherwise place a sample at distance $r_i$ along the ray [S1].
4.  **Triangulation:** Connect adjacent samples within each ring $r_i$ to form segments $\mathcal{L}_i$ (2D) or triangles (3D) [S1].
5.  **Geometry Term Calculation:** Compute $G$ for each segment/triangle; this term implicitly encodes visibility changes as $\mathbf{x}$ translates [S1, S2].
6.  **Radiance Approximation:** Compute radiance by summing segment contributions:
    $$L(\mathbf{x}, \vec{\omega}_0) \approx \sum_{r_i \in \mathcal{R}} \frac{1}{\text{pdf}(r_i)} \sum_{\ell_j \in \mathcal{L}_i} L_j(\mathbf{x}, \vec{\omega}_0)$$
    where $\text{pdf}(r_i)$ is the probability of sampling distance $r_i$ (with $\text{pdf}(r_s) = 1$ for the surface ring) [S1].
7.  **Derivative Computation:** Differentiate the approximation with respect to $\mathbf{x}$ [S1].

**Formulas:**
*   Segment radiance contribution:
    $$L_j(\mathbf{x}, \vec{\omega}_0) = \int_{\ell_j} f(\mathbf{x}, \vec{\omega}_i, \vec{\omega}_0) G(\mathbf{x}, \mathbf{y}) T_r(\mathbf{x}, \mathbf{y}) L(\mathbf{y}, \vec{\omega}_i) d\mathbf{y}$$
*   First-order derivative (under Lambertian/homogeneous assumptions):
    $$\nabla L_j \approx L f (T_r \nabla F_\ell + \nabla T_r F_\ell)$$
*   Second-order derivative:
    $$\mathbf{H}L_j \approx L f (T_r \mathbf{H}F_\ell + \nabla T_r \nabla^\top F_\ell + \nabla F_\ell \nabla^\top T_r + \mathbf{H}T_r F_\ell)$$
*   **Symbol Definitions:** $f$ is the scattering function, $T_r$ is transmittance, $F_\ell$ is a segment scaling factor, $L$ is radiance, $\text{pdf}(r_i)$ is the distance sampling probability, $\theta_y$ is the projected angle of the segment towards $\mathbf{x}$, and $\|\mathbf{x}\mathbf{y}\|$ is the distance [S1, S2].

**Parameters:**
*   **Number of Rings:** Not given in the sources [S1].
*   **Angular Resolution:** Determined by the number of stochastic samples; not given in the sources [S1].
*   **Distance Sampling PDF:** $\text{pdf}(r_i)$ depends on the sampling strategy; not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Occlusion:** If occluding geometry exists closer than a ring distance $r_i$, the sample at $r_i$ must be zeroed out to prevent incorrect radiance and derivatives [S1].
*   **Grazing Angles:** In 2D, occlusions generate segments at grazing angles where derivatives are proportional to segment steepness, requiring numerical care [S2].
*   **Transmittance:** The method requires accounting for transmittance in the geometry term for media, which differs from the surface-only case [S1].
*   **Assumptions:** The derivative formulas assume Lambertian surfaces and isotropic, homogeneous media, which simplifies the gradients and Hessians of $L$ and $f$ to zero [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Provides a unified formulation for surface and media light transport; captures occlusion-aware first- and second-order derivatives; enables Hessian-based error metrics for extrapolation [S1].
*   **Limitations:** Requires stochastic angular sampling and concentric triangulation; accuracy depends on the discretization of rings and angular samples [S1].
*   **When to Use:** When accurate volumetric lighting with first- and second-order derivatives is required for extrapolation or caching [S1].
*   **When Not to Use:** Not given in the sources [S1].

## Background
This method extends the work by Schwarzhaupt et al. [2012] on global illumination on surfaces to handle participating media [S1]. It was introduced in the paper "Second-Order Occlusion-Aware Volumetric Radiance Caching" [S1]. The key insight is that the geometry term of a piecewise linear representation implicitly encodes visibility changes, allowing for efficient derivative computation [S1].

## Sources
[S1] Second-Order Occlusion-Aware Volumetric Radiance Caching, https://doi.org/10.1145/3185225, fetched 2026-10-26
[S2] Second-Order Occlusion-Aware Volumetric Radiance Caching, https://graphics.unizar.es/papers/2018TOG_SecondOrderMediaCaching.pdf, fetched 2026-10-29

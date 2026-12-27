# SGGX Microflake Distribution

Also called: Micro-flake normal distribution, SGGX Phase Function Representation

## Overview
The SGGX microflake distribution is a representation for the micro-flake normal distribution $D(m)$ in participating media, introduced by Heitz et al. [HDCD15] [S1, S2]. It models anisotropic scattering using a 3×3 symmetric positive definite matrix $S$ [S2]. It sets itself apart from previous distributions by supporting fast and exact evaluation of attenuation coefficients, as well as efficient evaluation and sampling of specular phase functions [S1]. It was used by Heitz et al. for implementing their simplified self-shadowing model [S1].

## How it works
**Inputs and Outputs:**
- Input: A normal vector $m$ representing the microflake orientation, and a 3×3 symmetric positive definite (SPD) matrix $S$ [S2].
- Output: The probability density value $D(m)$ [S2].

**Data Structures:**
- $S$: A 3×3 symmetric positive definite matrix defining the SGGX phase function [S2]. In practice, it is stored as 6 floating-point values representing the upper triangular part [G].

**Numbered Steps:**
1. Compute the inverse of $S$, denoted $S^{-1}$ [G].
2. Compute the determinant $|S|$ [G].
3. Compute the quadratic form $q = m^T S^{-1} m$ [G].
4. Compute the denominator $denom = \pi \sqrt{|S|} q^2$ [G].
5. Return $1 / denom$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def evaluate_sggx(m: list, S: list) -> float:
    # m is a 3D vector [S2]
    # S is a 3x3 symmetric positive definite matrix [S2]
    def det3(M):
        return (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) -
                M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) +
                M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    def inv3(M):
        d = det3(M)
        return [[(M[1][1]*M[2][2]-M[1][2]*M[2][1])/d, (M[0][2]*M[2][1]-M[0][1]*M[2][2])/d, (M[0][1]*M[1][2]-M[0][2]*M[1][1])/d],
                [(M[1][2]*M[2][0]-M[1][0]*M[2][2])/d, (M[0][0]*M[2][2]-M[0][2]*M[2][0])/d, (M[0][2]*M[1][0]-M[0][0]*M[1][2])/d],
                [(M[1][0]*M[2][1]-M[1][1]*M[2][0])/d, (M[0][1]*M[2][0]-M[0][0]*M[2][1])/d, (M[0][0]*M[1][1]-M[0][1]*M[1][0])/d]]
    S_inv = inv3(S)
    det_S = det3(S)
    q = m[0]*(S_inv[0][0]*m[0]+S_inv[0][1]*m[1]+S_inv[0][2]*m[2]) + \
        m[1]*(S_inv[1][0]*m[0]+S_inv[1][1]*m[1]+S_inv[1][2]*m[2]) + \
        m[2]*(S_inv[2][0]*m[0]+S_inv[2][1]*m[1]+S_inv[2][2]*m[2])
    return 1.0 / (math.pi * math.sqrt(det_S) * q * q)
```

**Formula:**
The probability density function for the microflake normal $m$ is defined as [S2]:
$$D(m) = \frac{1}{\pi \sqrt{|S|} (m^T S^{-1} m)^2}$$
Where:
- $|S|$ is the determinant of matrix $S$ [S2].
- $S^{-1}$ is the inverse of matrix $S$ [S2].
- $m$ is the normal vector [S2].
- The term $(m^T S^{-1} m)$ represents the quadratic form of the inverse matrix [S2].

**Parameters:**
- $S$: The 3×3 SPD matrix defining the anisotropy and spread of the microflake normals [S2]. Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** Numerical stability depends on accurate computation of the determinant and inverse, particularly when $S$ is ill-conditioned [G].
- **Boundaries:** Division by zero occurs if $q=0$, which requires a guard for degenerate or zero-magnitude normals [G].

## Subtopics

### [GGX Mixture NDF](10859-ggx-mixture-ndf.md)
The GGX Mixture NDF is a compact representation of the marginal distribution of surface normals, $p_N(n)$, used to model glossiness and anisotropy in participating media and microflake models. It approximates the surface NDF as a weighted sum of Single Scattering GGX (SGGX) distributions. This method sets itself apart from single-lobe SGGX models by allowing the representation of complex, multi-modal normal distributions, and from aggregated microfacet convolutions by providing the base component that is subsequently convolved with isotropic spherical distributions to model surface roughness effects. When to choose it: Use it when modeling complex, multi-modal normal distributions in participating media where a single lobe is insufficient.

## Operating characteristics
- **Time Complexity:** The evaluation of $D(m)$ is $O(1)$ assuming fixed-size matrix operations for 3×3 matrices [G].
- **Memory Complexity:** The method requires $O(1)$ memory per distribution, storing only the 6 unique elements of the SPD matrix $S$ [G].
- **Performance:** The SGGX distribution is computationally less expensive than state-of-the-art models [Jakob et al. 2010; Zhao et al. 2011] while offering similar representative power for anisotropic scattering [S2].
- **Strengths:** The method supports fast and exact evaluation of attenuation coefficients, as well as efficient evaluation and sampling of specular phase functions [S1].

## Background
The SGGX distribution was introduced by Heitz et al. in 2015 [HDCD15] [S1]. It was developed to address limitations in previous microflake normal distributions, specifically regarding the efficiency of evaluating attenuation coefficients and sampling phase functions [S1]. The model has been used in various volume rendering contexts, including downsampling volume data [S1, S2] and implementing simplified self-shadowing models [S1].

## Sources
[S1] A new microflake model with microscopic self-shadowing for accurate volume downsampling, https://doi.org/10.1111/cgf.13346, fetched 2026-10-26
[S2] Downsampling scattering parameters for rendering anisotropic media, https://doi.org/10.1145/2980179.2980228, fetched 2026-10-28

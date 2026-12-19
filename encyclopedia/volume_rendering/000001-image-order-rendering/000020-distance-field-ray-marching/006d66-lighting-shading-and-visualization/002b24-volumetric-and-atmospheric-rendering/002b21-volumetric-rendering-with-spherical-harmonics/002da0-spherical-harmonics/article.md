# Spherical Harmonics

Also called: SH basis, SH coefficients, Spherical Harmonic Representation of Radiance, Spherical Harmonic Volumetric Rendering, Spherical Harmonics (SH) Basis

## Overview
Spherical Harmonics (SH) is a mathematical framework for representing directional signals (such as radiance or lighting) on the unit sphere $S^2$ using a complete, orthonormal basis of functions [S1, unofficial][S3, unofficial][S4, unofficial]. In volumetric rendering, it solves the problem of efficiently storing and integrating complex directional light transport by projecting high-frequency angular data into a compact set of coefficients, where integrals become dot products and convolutions become matrix-vector multiplications [S1, unofficial][S2]. It differs from its siblings, such as [Spherical Harmonics Approximation](8741-spherical-harmonics-approximation.md) (which focuses on the projection/fitting algorithm) and [Real Spherical Harmonic Basis Functions](22739-real-spherical-harmonic-basis-functions.md) (which defines the specific real-valued basis construction), by providing the overarching theoretical foundation and indexing conventions used by all child methods [G].

## Shared principles
### Basis Definition
The SH basis consists of functions $Y_l^m(\theta, \phi)$ indexed by degree $l \in \{0, 1, \dots, L\}$ and order $m \in \{-l, \dots, l\}$ [S1, unofficial][S3, unofficial]. The complex basis is defined as:
$$ Y_l^m(\theta, \phi) = \sqrt{\frac{2l + 1}{4\pi} \frac{(l - m)!}{(l + m)!}} P_l^m(\cos \theta) e^{im\phi} $$
where $P_l^m$ are the associated Legendre polynomials [S1, unofficial][S3, unofficial].

### Real-Valued Construction
For rendering, real-valued bases are preferred to avoid complex arithmetic [G]. The real basis $Y_{lm}$ is constructed from the complex analogue [S1, unofficial][S3, unofficial]:
$$
Y_{lm}(\theta, \phi) =
\begin{cases}
\sqrt{2} K_{lm} \cos(m\phi) P_l^m(\cos(\theta)), & \text{if } m > 0 \\
K_{l0} P_l^0(\cos(\theta)), & \text{if } m = 0 \\
\sqrt{2} K_{lm} \sin(-m\phi) P_l^{-m}(\cos(\theta)), & \text{if } m < 0
\end{cases}
$$
where $K_{lm} = \sqrt{\frac{2l + 1}{4\pi} \frac{(l - m)!}{(l + m)!}}$ [S3, unofficial]. An alternative construction incorporates the Condon-Shortley phase factor $(-1)^m$ [S1, unofficial].

### Indexing and Capacity
Coefficients are stored in a 1D array [G]. The linear index $i$ maps degree $l$ and order $m$ via:
$$ i = l^2 + l + m $$
This mapping ensures that for a given degree $l$, the orders $m$ are stored contiguously [G]. The total number of coefficients $n$ for a maximum degree $L$ is:
$$ n = (L + 1)^2 $$
Typical implementations use the lowest 3–5 levels of SH to keep the representation compact [S3, unofficial].

### Operations
1.  **Projection:** Coefficients $f_i$ are obtained by projecting a function $f(\omega)$ onto the basis [G]:
    $$ f_i = \int_{\Omega} f(\omega) y_i(\omega) d\omega $$
2.  **Reconstruction:** The signal is approximated by [G]:
    $$ \tilde{f}(\omega) = \sum_{i=1}^{n} f_i y_i(\omega) $$
3.  **Integration:** The integral of the product of two approximated functions is the dot product of their coefficients [G]:
    $$ \int_{\Omega} \tilde{a}(\omega)\tilde{b}(\omega)d\omega = \mathbf{a} \cdot \mathbf{b} $$
4.  **Convolution:** The SH projection of the product of two functions uses a precomputed transfer matrix $C_{ijk}$ [G]:
    $$ (a * b)_i = \sum_{j=1}^{n} \sum_{k=1}^{n} C_{ijk} a_j b_k $$
    where $C_{ijk} = \int_{\Omega} y_i(\omega)y_j(\omega)y_k(\omega)d\omega$ [G].

### Pitfalls
*   **Ringing:** SH approximations exhibit 'ringing' artifacts (high-frequency noise) near sharp value changes, especially when many coefficients are used [S3, unofficial].
*   **Memory Scaling:** Memory usage scales as $O(L^2)$ [G]. Higher degrees become impractical due to size [S3, unofficial].
*   **Precision:** Near the poles ($\theta = 0, \pi$), numerical instability can occur in associated Legendre polynomials if $\sin(\theta)$ approaches 0 [G].

## Subtopics

### [Spherical Harmonics Approximation](8741-spherical-harmonics-approximation.md)
Focuses on the algorithm for projecting directional data into SH coefficients and reconstructing signals, enabling efficient integration via dot products. Choose this when implementing the core projection/reconstruction pipeline for inverse rendering [G].

### [Spherical Harmonics Degree Selection](10564-spherical-harmonics-degree-selection.md)
Focuses on determining the maximum bandwidth $L$ to balance fidelity and memory. Choose this when managing the capacity limit of the representation rather than the fitting process [G].

### [Real Spherical Harmonic Basis Functions](22739-real-spherical-harmonic-basis-functions.md)
Focuses on the explicit real-valued basis construction and Cartesian coordinate evaluation. Choose this when implementing the actual basis function evaluation code [G].

### H-Basis Encoding
A basis used to encode a hemispherical signal, requiring fewer coefficients to achieve the same quality as 3rd order spherical harmonics [S5, unofficial]. It requires a local coordinate system (e.g., tangent frame from UV-parameterization) to orient the hemisphere [S5, unofficial]. If encoded in textures, sufficient resolution is needed to adapt to tangent space changes; otherwise, triangles covering the same texel with different tangents cause precision loss [S5, unofficial].

### Spherical Harmonics Lighting Model
A lighting model where illumination $I_l$ is determined by normals using SH basis functions analogous to a Fourier series [S6, unofficial]. The intensity is calculated as $I_{\text{SphericalHarmonic}} = I_c \sum_{l=0}^{n-1} \sum_{m=-l}^{l} w_{lm} Y_{lm}(\tilde{N})$, where $Y_{lm}$ is the orthonormal basis, $l$ is frequency, and $w_{lm}$ is the coefficient [S6, unofficial]. Typically, $l$ is set to 3, predicting 9 coefficients, and specular lighting $I_s$ is set to 0 [S6, unofficial].

## Background
Spherical Harmonics were introduced as a complete basis of functions mapping the unit sphere to complex numbers, widely used in physics and graphics for representing directional data [S1, unofficial][S4, unofficial]. In computer graphics, they were adopted for Precomputed Radiance Transfer (PRT) to efficiently compress and evaluate lighting environments [S3, unofficial]. The method was adapted for volumetric rendering, such as in hair scattering, to store position- and direction-dependent radiance in 3D grids for efficient integration [S2]. More recently, SH has become standard in Neural Radiance Fields (NeRF) and PlenOctrees for real-time rendering of neural fields, where switching between degrees 3 (SH-16) and 4 (SH-25) yields negligible visual differences [S1, unofficial].

## Sources
[S1] PlenOctrees For Real-time Rendering of Neural Radiance Fields (NeRFs), http://alexyu.net/plenoctrees/, fetched 2026-10-28 (unofficial)
[S2] Efficient multiple scattering in hair using spherical harmonics, https://doi.org/10.1145/1360612.1360630, fetched 2026-10-29
[S3] PDF A Volumetric Approach to Rendering Microgeometry Using PRT, https://www.cs.umbc.edu/~ugrad/honors/theses/JohnKloetzli.pdf, fetched 2026-10-28 (unofficial)
[S4] 3D Gaussian Splatting 入门原创, https://blog.csdn.net/qq_35831906/article/details/143322205, fetched 2026-10-30 (unofficial)
[S5] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S6] Learning to Predict 3D Objects with an Interpolation-based Differentiable Renderer, https://doi.org/10.48550/arxiv.1908.01210, fetched 2026-10-26 (unofficial)

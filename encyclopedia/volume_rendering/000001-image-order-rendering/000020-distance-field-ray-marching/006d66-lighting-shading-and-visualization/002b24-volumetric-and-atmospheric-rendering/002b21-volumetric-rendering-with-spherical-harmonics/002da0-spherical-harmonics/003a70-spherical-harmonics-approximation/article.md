# Spherical Harmonics Approximation

Also called: SH Approximation, Spherical Harmonics Basis Approximation

## Overview
Spherical Harmonics (SH) Approximation is a technique to represent a spherical function $f(\omega)$ as a linear combination of a subset of SH basis functions, enabling efficient and differentiable computation for inverse problems and real-time rendering [S1]. It solves the problem of expensive Monte Carlo integration for spherical integrals (such as in-scattering or visibility) by projecting functions into SH space, performing algebraic operations on coefficients, and reconstructing the signal [S1].

## How it works
**Inputs:** A spherical function $f(\omega)$ defined over the domain $\Omega$ (the unit sphere), and a target bandwidth $n$ (number of coefficients) [G].
**Outputs:** A vector of SH coefficients $\mathbf{f}$, and optionally the reconstructed function $\tilde{f}(\omega)$ [G].

**Data Structures:**
*   **Coefficient Vector:** A 1D array of size $n = (L+1)^2$, where $L$ is the maximum degree. Coefficients are stored in linear index order $i = l^2 + l + m$ [S1, Parent].
*   **Transfer Matrix $C_{ijk}$:** A 3D tensor of size $n \times n \times n$ containing precomputed integration constants [S1].

**Steps:**

1.  **Projection:** Compute the SH coefficients $f_i$ by projecting the function $f(\omega)$ onto the basis functions $y_i(\omega)$ [S1]:
    $$ f_i = \int_{\Omega} f(\omega) y_i(\omega) d\omega $$
    In practice, this integral is solved via numerical integration at initialization or Monte Carlo sampling, but for differentiable inverse problems, precomputation is preferred to avoid expensive forward and backward passes [S1].

2.  **Reconstruction:** Approximate the original signal $\tilde{f}(\omega)$ using the computed coefficients and basis functions [S1]:
    $$ \tilde{f}(\omega) = \sum_{i=0}^{n-1} f_i y_i(\omega) $$
    The accuracy increases with $n$ [S1]. A typical choice for low-frequency approximations is $n=8$ [S1].

3.  **Integration:** To compute the integral of the product of two approximated functions $\tilde{a}(\omega)$ and $\tilde{b}(\omega)$, use the dot product of their coefficient vectors $\mathbf{a}$ and $\mathbf{b}$ [S1]:
    $$ \int_{\Omega} \tilde{a}(\omega)\tilde{b}(\omega)d\omega = \mathbf{a} \cdot \mathbf{b} $$

4.  **Convolution (Multiplication Projection):** To compute the SH projection of the product of two functions (required for terms like visibility $\times$ hemisphere), use the precomputed transfer matrix $C_{ijk}$ [S1]:
    $$ (a * b)_i = \sum_{j=0}^{n-1} \sum_{k=0}^{n-1} C_{ijk} a_j b_k $$
    where $C_{ijk} = \int_{\Omega} y_i(\omega)y_j(\omega)y_k(\omega)d\omega$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sh_coefficients(function_f, basis_eval, domain_samples, n):
    """
    Computes SH coefficients f_i by numerically integrating f(w) * y_i(w).
    function_f: callable, returns f(w) for a direction w.
    basis_eval: callable, returns list of basis values y_i(w) for all i.
    domain_samples: list of (weight, direction) tuples for numerical integration.
    n: total number of coefficients.
    """
    coefficients = [0.0] * n
    for weight, w in domain_samples:
        f_val = function_f(w)
        y_vals = basis_eval(w)
        for i in range(n):
            coefficients[i] += weight * f_val * y_vals[i]
    return coefficients

def reconstruct_sh_signal(coefficients, direction, basis_eval):
    """
    Reconstructs the signal value at a specific direction.
    coefficients: list of SH coefficients f_i.
    direction: direction vector w.
    basis_eval: callable, returns list of basis values y_i(w).
    """
    y_vals = basis_eval(direction)
    signal = 0.0
    for i in range(len(coefficients)):
        signal += coefficients[i] * y_vals[i]
    return signal

def convolve_sh_vectors(a, b, transfer_matrix):
    """
    Computes the SH projection of the product of two functions represented by vectors a and b.
    a, b: lists of SH coefficients.
    transfer_matrix: 3D list/tensor C_ijk.
    """
    n = len(a)
    result = [0.0] * n
    for i in range(n):
        sum_val = 0.0
        for j in range(n):
            for k in range(n):
                sum_val += transfer_matrix[i][j][k] * a[j] * b[k]
        result[i] = sum_val
    return result

def compute_outgoing_radiance(albedo, light_sh, visibility_sh, hemisphere_sh, transfer_matrix):
    """
    Computes outgoing radiance B(x) using SH approximation.
    B(x) = a(x) * (L dot (V * H))
    """
    v_h_product = convolve_sh_vectors(visibility_sh, hemisphere_sh, transfer_matrix)
    dot_product = sum(l * v for l, v in zip(light_sh, v_h_product))
    return albedo * dot_product
```

**Parameters:**
*   **Bandwidth $n$:** The number of coefficients. $n=8$ is cited as a good choice for low-frequency approximations [S1].
*   **Transfer Matrix $C_{ijk}$:** Precomputed constants derived from triple integrals of basis functions [S1].

**Edge Cases and Pitfalls:**
*   **Ringing:** High-frequency noise artifacts appear near sharp value changes, especially with higher degrees [Parent].
*   **Precision:** Numerical instability in associated Legendre polynomials occurs near poles ($\theta = 0, \pi$) where $\sin(\theta) \to 0$ [G].
*   **Memory:** Scales as $O(L^2)$ [G].

## Subtopics

### Hemisphere Projection in SH Space
Hemisphere Projection reformulates the integration of the hemisphere visibility term $H(x) = \int_{\Omega} \max(n(x) \cdot \omega, 0)y(\omega)d\omega$ to make it differentiable with respect to the normal $n(x)$ [S1]. It uses a linear rotation function $\phi_{SH}(n(x))$ to rotate the z-axis symmetric function $\max(i_z \cdot \omega, 0)$ into the direction of $n(x)$ [S1]:
$$ H(x) = \phi_{SH}(n(x)) \int_{\Omega} \max(i_z \cdot \omega, 0)y(\omega)d\omega $$
where $i_z = (0, 0, 1)^T$ [S1]. This allows the integral to be computed analytically and efficiently, as SH projections of z-axis symmetric functions are simple [S1]. The integral is solved via numerical integration at initialization and does not need to be differentiable, as only the environment map SH coefficients are updated [S1].

### ZH-to-SH Projection via Minimization
This method approximates an SH vector $f$ as a sum of rotated Zonal Harmonic (ZH) basis functions by minimizing the L2 error $\psi = \|f - g\|$ [S2, unofficial]. ZH functions are the subset of SH with $m=0$ [S2, unofficial]. The process iterates from lowest to highest frequency levels [S2, unofficial]:
1.  For a fixed rotation $\hat{z}$, calculate optimal SH coefficients $g^*_l$ for a single ZH function:
    $$ g^*_l = \frac{4\pi}{2l + 1} \sum_{m=-l}^{l} Y_{lm}(\hat{z}) f_{lm} $$
    [S2, unofficial].
2.  To find the best rotation for a level, calculate several hundred rotations uniformly distributed on the hemisphere, solve for coefficients using the formula above for each, and keep the rotation with the lowest error [S2, unofficial].
3.  Project the selected ZH function into the SH basis and subtract it from the target SH vector $f$ [S2, unofficial].
4.  Repeat for the next higher level [S2, unofficial].

### Zonal Harmonics (ZH) Approximation
ZH Approximation uses a subset of SH defined by $m=0$, consisting of functions symmetric about the vertical axis [S2, unofficial]. A ZH function $g$ is a sum of the $n$ lowest-order ZH functions:
$$ g = \sum_{l=1}^{n} g_l Y_{l0} $$
[S2, unofficial]. To rotate a ZH vector $g$ and project it into the SH basis, each coefficient $f_{lm}$ of the rotated SH function is calculated as:
$$ f_{lm} = g^*_l Y_{lm}(\hat{z}_l) $$
where $g^*_l = g_l \sqrt{\frac{2\pi}{2l + 1}}$ and $\hat{z}_l$ is the rotation axis for level $l$ [S2, unofficial]. Each level $l$ can have a different rotation $\hat{z}_l$ [S2, unofficial]. Projecting an SH vector into the ZH basis is a hard problem solved by minimizing the L2 norm $\psi = \|f - g\|$ [S2, unofficial].

### Spherical Harmonics Approximation Error Analysis
Error analysis determines the residual error $R$ when approximating $f(\theta, \phi)$ with the first $t$ terms using the Parseval condition [S3]. The total energy $F$ is:
$$ F = \sum_{l=0}^{\infty} \sum_{m=-l}^{l} |f_{lm}|^2 = \int_{0}^{2\pi} \int_{0}^{\pi} |f(\theta, \phi)|^2 \sin\theta d\phi d\theta $$
[S3]. The residual error $R$ for the first $t$ terms is:
$$ R = \int_{0}^{2\pi} \int_{0}^{\pi} (\sin\theta)^{4k+1} d\phi d\theta - \sum_{l=0}^{t} |f_{l0}|^2 $$
[S3]. For $k=8$ and $t=4$ (first three non-zero coefficients), $F=2.720966695$ and $R=2.576686223$, meaning 94.7% of the energy is contained in the expansion [S3].

## Operating characteristics
*   **Performance:** Enables real-time rendering of global illumination effects like shadows and in-scattering by replacing expensive Monte Carlo integration with algebraic operations [S1].
*   **Strengths:** Differentiable, efficient for low-frequency signals, allows analytical solutions for symmetric functions [S1].
*   **Limitations:** Ringing artifacts for high-frequency details, high memory cost for large bandwidths, numerical instability at poles [Parent].
*   **When to use:** Low-frequency lighting, inverse problems requiring gradients, real-time rendering with limited bandwidth [G].
*   **When not to use:** High-frequency specular details, scenes with sharp discontinuities where ringing is unacceptable [G].

## Background
SH Approximation was introduced in the context of Precomputed Radiance Transfer (PRT) for real-time global illumination [S2, unofficial]. The specific application to differentiable shadow computation for inverse problems was detailed in [S1]. The mathematical foundation relies on the orthonormality of spherical harmonics [S1, S3].

## Sources
[S1] Efficient and Differentiable Shadow Computation for Inverse Problems, https://doi.org/10.1109/iccv48922.2021.01286, fetched 2026-11-01
[S2] PDF A Volumetric Approach to Rendering Microgeometry Using PRT, https://www.cs.umbc.edu/~ugrad/honors/theses/JohnKloetzli.pdf, fetched 2026-10-28 (unofficial)
[S3] Enhancing Fourier Volume Rendering Using Contour Extraction, https://doi.org/10.1007/978-3-540-30136-3_58, fetched 2026-10-26

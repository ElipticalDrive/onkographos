# Spherical Harmonics Degree Selection

Also called: SH basis selection

## Overview
Spherical Harmonics Degree Selection determines the maximum degree $L$ for the SH basis used to represent directional functions like radiance or irradiance in volumetric rendering [G]. It addresses the trade-off between representation fidelity and memory consumption [S1]. Unlike [Spherical Harmonics Approximation](8741-spherical-harmonics-approximation.md), which projects a signal onto a fixed basis, this method sets the basis capacity [G]. It differs from [Real Spherical Harmonic Basis Functions](22739-real-spherical-harmonic-basis-functions.md) by focusing on architectural capacity rather than numerical evaluation [G].

## How it works
**Inputs:**
- Target application constraints (memory budget, latency) [G].
- Signal characteristics (frequency content of the lighting/radiance field) [G].
- Performance benchmarks (optional, e.g., PSNR measurements) [G].

**Outputs:**
- Maximum degree $L$ [G].
- Total coefficient count $n = (L + 1)^2$ [G].

**Data Structures:**
- The SH coefficients are stored in a 1D array of size $n$ [G].
- The linear index $i$ maps degree $l$ and order $m$ via:
  $$ i = l^2 + l + m $$
  This mapping ensures that for a given degree $l$, the orders $m$ are stored contiguously [G].

**Steps:**
1. **Estimate Signal Complexity:** Analyze the directional variation of the target function [G]. High-frequency variations (sharp shadows, specular highlights) require higher $L$, while low-frequency variations (diffuse lighting) can be represented with low $L$ [G].
2. **Evaluate Trade-offs:** Memory usage scales as $O(L^2)$ per sample point per color channel [G]. For RGB, storage is $3(L+1)^2$ floats [G]. Higher $L$ generally increases reconstruction accuracy (PSNR) but with diminishing returns [S1].
3. **Select $L$:** Choose the smallest $L$ that meets the fidelity requirements within the memory budget [G]. Typical implementations use the lowest 3–5 levels of SH to keep the representation compact [G].

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- **Ringing:** Increasing $L$ beyond the signal's bandwidth introduces Gibbs phenomenon (ringing artifacts) near sharp discontinuities [G].
- **Memory Limits:** Memory usage scales quadratically with $L$, quickly becoming prohibitive for large volumes or many sample points [G].
- **Precision:** Near the poles ($\theta = 0, \pi$), numerical instability in associated Legendre polynomials can affect higher degrees more severely [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def select_sh_degree(max_memory_bytes=None, target_psnr_db=None):
    """
    Selects the optimal SH degree L based on memory and fidelity constraints.
    PSNR reference values are from a 512^3 grid [S1].
    """
    # PSNR values for L=0 to 4 on a 512^3 grid [S1]
    psnr_table = {0: 26.99, 1: 28.29, 2: 29.44, 3: 28.30, 4: 29.98}
    L = 0
    for degree in range(5):
        # Memory per SH vector (RGB, float32): 3 channels * 4 bytes * (degree+1)^2
        mem = 12 * (degree + 1) ** 2
        if max_memory_bytes is not None and mem > max_memory_bytes:
            break
        if target_psnr_db is not None and psnr_table[degree] >= target_psnr_db:
            L = degree
            break
        L = degree
    return L
```

## Subtopics

### [SH Degree Truncation](17054-sh-degree-truncation.md)
SH Degree Truncation is a preprocessing step that reduces the spherical harmonics (SH) degree of loaded splats to match a target parameter, lowering memory and compute requirements. It performs a static, in-place reduction of the SH coefficients at load time rather than during rendering or training. Choose it when pipeline constraints require fixed, lower-order coefficients at load time rather than dynamic selection.

### Spherical Harmonic Irradiance Gradients
A technique to store the rate at which irradiance changes with respect to translations about a sample point, allowing extrapolation of irradiance to nearby points to reduce error from moving away from the sample location [S2, unofficial]. It projects 6 additional irradiance functions into spherical harmonics at small offsets in the +Y, -Y, +X, -X, +Z, and -Z directions relative to the original sample [S2, unofficial]. For each spherical harmonic coefficient, it computes the partial derivative with respect to Y by subtracting the coefficient from the -Y sample from the coefficient from the +Y sample, then dividing by the distance between samples [S2, unofficial]. It repeats the central differencing process for the X and Z axes to obtain a 3D gradient vector for each spherical harmonic coefficient [S2, unofficial]. At render time, the gradient extrapolates a new irradiance function using $I_i' = I_i + (\nabla I_i \cdot d)$, where $I_i'$ is the $i$-th SH coefficient of the extrapolated irradiance, $I_i$ is the $i$-th SH coefficient of the stored sample, $\nabla I_i$ is the irradiance gradient for the $i$-th coefficient, and $d$ is the non-unit vector from the original sample location to the point being rendered [S2, unofficial].

## Operating characteristics
- **Time Complexity:** The selection process itself is $O(1)$ if using a lookup table or simple formula [G]. The cost of *using* the selected degree in rendering scales with the number of coefficients $n = (L+1)^2$ [G]. Evaluation of SH basis functions is $O(L^2)$ per sample point [G].
- **Memory Complexity:** Memory usage scales as $O(L^2)$ per sample point per color channel [G]. For RGB, it is $3(L+1)^2$ floats [G].
- **Measured Performance:** On a 256^3 grid using DVGO density fields, PSNR increases with degree up to $L=1$ (26.13 to 27.22) and $L=3$ (28.29), but fluctuates at higher degrees (e.g., $L=2$ is 26.99, $L=4$ is 27.89) [S1]. On a 512^3 grid, PSNR generally increases: $L=0$ (26.99), $L=1$ (28.29), $L=2$ (29.44), $L=3$ (28.30), $L=4$ (29.98) [S1].
- **Strengths:** Allows explicit control over the quality-resource trade-off [G]. Simple to implement [G].
- **Limitations:** Higher degrees require significantly more memory [S1]. Computational cost is not obviously affected by SH degree in some implementations, but memory is the primary bottleneck [S1].
- **When to Use:** Use low $L$ (0-2) for diffuse lighting, real-time applications, or memory-constrained environments [G]. Use higher $L$ (3-4) for high-fidelity offline rendering or scenes with complex, high-frequency lighting [G].

## Background
The concept of selecting SH degree is fundamental to the practical application of Spherical Harmonics in computer graphics [G]. The quadratic scaling of coefficients with degree $L$ has long been recognized as a limitation, leading to the common practice of truncating at low degrees (typically $L \le 4$) [G]. Recent research in neural radiance fields, such as DVGO, has empirically demonstrated the impact of SH degree on reconstruction quality (PSNR) and memory usage, providing concrete benchmarks for degree selection [S1].

## Sources
[S1] Reducing Shape-Radiance Ambiguity in Radiance Fields with a Closed-Form Color Estimation Method, https://doi.org/10.52202/075280-2570, fetched 2026-10-26
[S2] PDF Irradiance Volumes for Games, https://chrisoat.com/papers/Oat_GDC2005_IrradianceVolumesForGames.pdf, fetched 2026-10-28 (unofficial)

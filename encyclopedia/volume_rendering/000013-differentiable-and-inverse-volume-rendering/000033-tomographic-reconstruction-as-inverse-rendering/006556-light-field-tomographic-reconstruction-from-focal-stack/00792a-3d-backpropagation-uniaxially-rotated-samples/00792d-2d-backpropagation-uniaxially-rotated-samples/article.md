# 2D Backpropagation (Uniaxially Rotated Samples)

Also called: Backpropagation in two dimensions, Two-dimensional Backpropagation

## Overview
2D Backpropagation is a two-dimensional reconstruction algorithm for uniaxially rotated samples that computes the object function $f(\mathbf{r})$ by integrating over discrete projection angles, applying a 1D inverse Fourier transform with specific frequency-domain filters, and rotating the result [S1, unofficial]. It differs from standard filtered backprojection by incorporating a phase factor dependent on the optical distance from the center of the object, derived from the Born/Rytov approximations [S1, unofficial]. This method inverts the scattering model for diffraction tomography, accounting for wave propagation effects that simple geometric backprojection ignores [S1, unofficial].

## How it works
**Inputs:**
- Discrete scattered field measurements $\hat{U}_{B,\phi_j}(k_{\text{Dx}})$ in the frequency domain for $N$ angles $\phi_j$ [S1, unofficial].
- Incident field $u_0(l_D) = a_0 \exp(ik_m l_D)$ [S1, unofficial].
- Wavenumber $k_m$ of the medium [S1, unofficial].
- Detector distance $l_D$ [S1, unofficial].
- Number of angles $N$ [S1, unofficial].

**Outputs:**
- Reconstructed complex object function $f(\mathbf{r})$ on a 2D grid $(x, z)$ [S1, unofficial].

**Data Structures:**
- Frequency vector $\mathbf{k}_{\text{Dx}}$: Array of spatial frequencies along the detector axis [S1, unofficial].
- Angle vector $\boldsymbol{\phi}$: Array of $N$ angles $\phi_j = j \cdot \frac{2\pi}{N}$ for $j=1 \dots N$ [S1, unofficial].
- Image grid: 2D array of coordinates $(x, z)$ [S1, unofficial].

**Parameters:**
- $k_m$: Wavenumber in the medium [S1, unofficial].
- $l_D$: Distance from the object center to the detector plane [S1, unofficial].
- $a_0$: Incident amplitude [S1, unofficial].

**Steps:**
1. **Initialize** the reconstruction image $f(\mathbf{r})$ to zero for all $(x, z)$ [G].
2. **Iterate** over each angle index $j$ from $1$ to $N$:
   a. Let $\phi_j = j \cdot \frac{2\pi}{N}$ [S1, unofficial].
   b. **Rotate Coordinates**: For each pixel $(x, z)$ in the output grid, compute the rotated coordinates $(x_{\phi_j}, z_{\phi_j})$:
      $$x_{\phi_j} = x \cos \phi_j + z \sin \phi_j$$
      $$z_{\phi_j} = -x \sin \phi_j + z \cos \phi_j$$ [S1, unofficial].
   c. **Compute Phase Factor**: Calculate the term $M$ for each frequency bin $k_{\text{Dx}}$:
      $$M = \frac{1}{k_m} \sqrt{k_m^2 - k_{\text{Dx}}^2}$$ [S1, unofficial].
   d. **Filter and Phase Modulate**: For each frequency $k_{\text{Dx}}$, compute the filtered spectrum:
      $$\hat{F}_j(k_{\text{Dx}}) = |k_{\text{Dx}}| \cdot \frac{\hat{U}_{B,\phi_j}(k_{\text{Dx}})}{u_0(l_D)} \cdot \exp\left[ik_m(M-1)(z_{\phi_j} - l_D)\right]$$ [S1, unofficial].
   e. **Inverse FFT**: Perform a 1D inverse Fast Fourier Transform on $\hat{F}_j(k_{\text{Dx}})$ with respect to $k_{\text{Dx}}$ to obtain a spatial function $g_j(x_{\phi_j})$ [S1, unofficial].
   f. **Rotate Back**: The result $g_j$ is defined in the rotated coordinate system. To map it to the global $(x, z)$ grid, evaluate $g_j$ at $x_{\phi_j}$ [S1, unofficial].
   g. **Accumulate**: Add the rotated result to the total reconstruction, scaled by the angular step $\Delta \phi_j = \frac{2\pi}{N}$:
      $$f(\mathbf{r}) \leftarrow f(\mathbf{r}) - \frac{ik_m}{2\pi} \Delta \phi_j \cdot g_j(x_{\phi_j})$$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import cmath

def backpropagation_2d(U_B, k_Dx, N, k_m, l_D, a_0, X, Z):
    H, W = len(X), len(X[0])
    K = len(k_Dx)
    f = [[0.0 + 0.0j for _ in range(W)] for _ in range(H)]
    u_0 = a_0 * cmath.exp(1j * k_m * l_D)
    delta_phi = 2 * math.pi / N

    for j in range(1, N + 1):
        phi_j = j * delta_phi
        cos_p = math.cos(phi_j)
        sin_p = math.sin(phi_j)

        # Precompute M for all frequencies, handling evanescent waves
        M = []
        for k in k_Dx:
            val = k_m**2 - k**2
            if val >= 0:
                M.append(math.sqrt(val) / k_m)
            else:
                M.append(1j * math.sqrt(-val) / k_m)

        for i in range(H):
            for p in range(W):
                x = X[i][p]
                z = Z[i][p]
                x_phi = x * cos_p + z * sin_p
                z_phi = -x * sin_p + z * cos_p

                # Build spectrum for this pixel's z_phi
                spectrum = []
                for idx, k in enumerate(k_Dx):
                    phase = cmath.exp(1j * k_m * (M[idx] - 1) * (z_phi - l_D))
                    val = abs(k) * (U_B[j - 1][idx] / u_0) * phase
                    spectrum.append(val)

                # 1D Inverse FFT (standard DFT definition)
                spatial_val = 0.0 + 0.0j
                for n in range(K):
                    spatial_val += spectrum[n] * cmath.exp(2j * math.pi * n * x_phi / K)
                spatial_val /= K

                # Accumulate
                f[i][p] -= (1j * k_m / (2 * math.pi)) * delta_phi * spatial_val

    return f
```

**Formula:**
The discrete reconstruction formula is:
$$f(\mathbf{r}) = -\frac{ik_m}{2\pi} \sum_{j=1}^N \Delta \phi_0 D_{-\phi_j} \left\{ \text{FFT}_{1D}^{-1} \left\{ |k_{\text{Dx}}| \frac{\hat{U}_{B,\phi_j}(k_{\text{Dx}})}{u_0(l_D)} \exp[ik_m(M-1) \cdot (z_{\phi_j} - l_D)] \right\} \right\}$$
where $D_{-\phi_j}$ denotes the rotation of the result by $-\phi_j$ [S1, unofficial].

**Pitfalls:**
- **Evanescent Waves**: If $|k_{\text{Dx}}| > k_m$, $M$ is imaginary [G]. The exponential term $\exp(i k_m M l_D)$ becomes $\exp(-k_m |M| l_D)$, which decays rapidly [G].
- **Background Correction**: If the incident plane wave is inserted, an additional factor $\exp(+ik_m l_D)$ appears in the Fourier filter, which may cancel or modify the $\exp(-ik_m M l_D)$ term depending on the approximation used [S1, unofficial].
- **Discretization**: The integral over $\phi_0$ is approximated by a sum [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The 2D backpropagation algorithm is derived from the theory of diffraction tomography, specifically within the framework of the Born or Rytov approximations [S1, unofficial]. It extends the concept of filtered backprojection by incorporating the phase shift accumulated during wave propagation from the object to the detector [S1, unofficial]. The method is detailed in "The Theory of Diffraction Tomography" [S1, unofficial], which provides the mathematical derivation linking the scattered field measurements to the object function via frequency-domain filtering and coordinate rotation.

## Sources
[S1] The Theory of Diffraction Tomography, https://doi.org/10.48550/arxiv.1507.00466, fetched 2026-10-29 (unofficial)

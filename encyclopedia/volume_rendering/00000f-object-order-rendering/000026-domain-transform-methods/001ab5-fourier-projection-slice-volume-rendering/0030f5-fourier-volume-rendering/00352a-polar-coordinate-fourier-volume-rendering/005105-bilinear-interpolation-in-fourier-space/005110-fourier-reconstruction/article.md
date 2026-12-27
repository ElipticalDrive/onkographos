# Fourier Reconstruction

Also called: Discrete Central Slice Theorem Reconstruction, Méthode de Fourier, Reconstruction par transformée de Fourier

## Overview
Fourier Reconstruction (FR) is an analytical tomographic method that reconstructs an object by transforming projections into the frequency domain, interpolating the resulting polar samples onto a Cartesian grid, and applying an inverse 2D Fourier transform [S1, unofficial]. It differs from Filtered Backprojection (FBP) by performing the filtering and backprojection steps in the frequency domain via interpolation rather than spatial convolution and summation [S2, unofficial]. Unlike direct Radon inversion methods, FR relies on the Central Slice Theorem to map 1D projection spectra to radial slices of the 2D object spectrum [S1, unofficial].

## How it works
**Inputs:** A set of $N_\theta$ Radon projections $p(t, \theta_i)$ for angles $\theta_i$, where $i = 0, \dots, N_\theta-1$ [S1, unofficial]. Each projection is a 1D signal of length $N_\rho$ [S2, unofficial].
**Outputs:** A reconstructed 2D image $f(x, y)$ on a Cartesian grid of size $N_x \times N_y$ [S1, unofficial].

**Data Structures:**
1. **Projections:** Array `P[N_theta][N_rho]` storing the 1D Fourier transforms of the projections [S1, unofficial].
2. **Frequency Grid:** 2D array `F[N_x][N_y]` initialized to zero, representing the Cartesian frequency domain [S2, unofficial]. Coordinates $(U, V)$ map to array indices $(i, j)$ [G].

**Steps:**
1. **Compute 1D Fourier Transforms:** For each projection angle $\theta_i$, compute the 1D Fourier transform of the projection $p(t, \theta_i)$ to obtain the slice $P(\nu, \theta_i)$ of the 2D Fourier transform of the object [S1, unofficial].
2. **Interpolate to Cartesian Grid:** Iterate over all points $(\theta_i, \rho_k)$ in the projection frequency space [S2, unofficial]. For each point, determine its corresponding Cartesian coordinates $(U, V)$ in the frequency domain: $U = \rho_k \cos(\theta_i)$ and $V = \rho_k \sin(\theta_i)$ [G]. Search for the nearest Cartesian pixel $(i, j)$ in the `F` grid surrounding $(U, V)$ [S2, unofficial]. Interpolate the polar Fourier samples onto the Cartesian grid [S1, unofficial].
3. **Inverse 2D Fourier Transform:** Apply a 2D Inverse Fast Fourier Transform (IFFT) to the reconstructed Cartesian frequency grid `F` to obtain the spatial domain image $f(x, y)$ [S2, unofficial].

**Formulas:**
- 1D Fourier transform of a projection: $P(\nu, \theta) = \int_{-\infty}^{\infty} p(t, \theta) e^{-2i\pi t\nu} dt$, where $P(\nu, \theta)$ is the 1D Fourier transform of the projection $p(t, \theta)$ at angle $\theta$, $\nu$ is the frequency variable, and $t$ is the spatial coordinate along the detector [S1, unofficial].
- 2D Fourier transform of the object: $F(U, V) = \int_{-\infty}^{\infty} \int_{-\infty}^{\infty} f(x, y) e^{-2i\pi(xU + yV)} dx dy$, where $F(U, V)$ is the 2D Fourier transform of the object $f(x, y)$, and $U, V$ are Cartesian frequency coordinates [S1, unofficial].
- Central Slice Theorem: $F(1D\ p(t, \theta)) = F(2D\ f(r, \psi))|_{\psi=\theta}$, relating the 1D Fourier transform of a projection to a radial slice of the 2D Fourier transform of the object at the same angle [S1, unofficial].
- Discrete polar-to-Cartesian mapping: $F_\theta(\nu) = \sum_{\phi=0}^{N_\theta} \sum_{\rho=0}^{N_\rho} \sum_{r=0}^{N} I(r \cos \phi, r \sin \phi) |r| e^{-2i\pi\nu r \cos(\phi-\theta)} \times \Delta(\rho - r \cos(\phi - \theta))$, where the sum in brackets corresponds to the 1D Fourier transform and the outer double sum determines the polar points used to calculate the Cartesian pixel [S2, unofficial].

**Parameters:**
- **Interpolation Method:** Typically nearest neighbor or linear interpolation between known points to map polar Fourier samples to Cartesian coordinates [S1, unofficial].
- **Number of Projections ($N_\theta$):** Determines angular coverage [G].
- **Grid Size ($N_x, N_y$):** Determines spatial resolution [G].

**Edge Cases and Pitfalls:**
- **Finite Angle Approximation:** The method is theoretically exact only for an infinite number of projections; with a finite number of angles, the reconstruction is inexact [S1, unofficial].
- **High-Frequency Error:** Polar sampling density decreases away from low frequencies, causing interpolation error to increase at high frequencies and degrade image details [S1, unofficial].
- **Uncovered Regions:** If the polar grid does not cover the Cartesian grid edges, high frequencies may be lost; if scaled too large, regions may be unused, creating residual false contours [S2, unofficial].
- **Resolution Dependence:** Interpolation irregularity depends on the number of projections and image size; increasing image size (with constant radial step $d_\rho$) increases the uncovered area in the polar-to-Cartesian mapping [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def fourier_reconstruction(projections, angles, image_size):
    N_x, N_y = image_size
    # Initialize Cartesian frequency grid with zeros
    F = [[0.0 + 0.0j for _ in range(N_y)] for _ in range(N_x)]
    cx, cy = N_x // 2, N_y // 2

    for i, theta in enumerate(angles):
        proj_fft = projections[i]
        N_rho = len(proj_fft)
        # Frequency axis centered at zero
        rho_vals = [k - N_rho // 2 for k in range(N_rho)]

        for k, rho_val in enumerate(rho_vals):
            # Polar to Cartesian mapping in frequency domain
            U_sample = rho_val * math.cos(theta)
            V_sample = rho_val * math.sin(theta)

            # Map continuous coordinates to grid indices
            idx_u_float = U_sample + cx
            idx_v_float = V_sample + cy

            idx_u = math.floor(idx_u_float)
            idx_v = math.floor(idx_v_float)

            # Nearest neighbor interpolation with bounds check
            # Update if necessary, as per source [S2, unofficial]
            if 0 <= idx_u < N_x and 0 <= idx_v < N_y:
                F[idx_u][idx_v] = proj_fft[k]

    # Apply 2D Inverse DFT [G]
    reconstructed_image = inverse_fft2(F)
    return [row.real for row in reconstructed_image]

def inverse_fft2(grid):
    N_x, N_y = len(grid), len(grid[0])
    result = [[0.0 + 0.0j for _ in range(N_y)] for _ in range(N_x)]
    for y in range(N_y):
        for x in range(N_x):
            val = 0.0 + 0.0j
            for v in range(N_y):
                for u in range(N_x):
                    exponent = 2j * math.pi * (x * u / N_x + y * v / N_y)
                    val += grid[u][v] * math.exp(exponent)
            result[x][y] = val / (N_x * N_y)
    return result
```

## Subtopics

### Hankel Transform Reconstruction
A variant for rotationally invariant objects that exploits the equivalence between the 2D Fourier transform and the Hankel transform in polar coordinates [S1, unofficial]. It decomposes Fourier-domain projections into Fourier series on the angle $\theta$ to obtain coefficients $F_n(\nu)$, applies the inverse Hankel transform $f_n(r) = H_n^{-1}[F_n(\nu)]$ to recover radial components, and reconstructs the object by summing the angular harmonics $f(r, \phi) = \sum_{n=-\infty}^{+\infty} f_n(r) e^{in(\pi/2-\phi)}$ [S1, unofficial]. The Hankel transform is defined using Bessel functions of the first kind $J_n(x)$ [S1, unofficial]. This method is restricted to objects invariant under rotation [S1, unofficial].

## Operating characteristics
**Time Complexity:** Reconstructing the Fourier space takes $N_\theta N_\rho = O(N)$ steps, where $N$ is the total number of samples [S2, unofficial]. The subsequent FFT takes $O(N \log N)$ [S2, unofficial]. The global complexity is $O(N \log N)$, equivalent to Filtered Backprojection [S2, unofficial].
**Memory Complexity:** Requires storage for the projections and the Cartesian frequency grid, proportional to $O(N)$ [G].
**Strengths:** Direct application of the Central Slice Theorem; computationally efficient due to FFT usage; preserves details better than some low-pass filtered methods [S2, unofficial].
**Limitations:** Sensitive to interpolation errors, especially at high frequencies; requires careful handling of polar-to-Cartesian mapping gaps; theoretically exact only with infinite projections [S1, unofficial].
**When to use:** Suitable for rotationally symmetric objects (via Hankel variant) or when frequency-domain processing is preferred [S1, unofficial]. Not ideal for sparse angular views due to interpolation artifacts [S1, S2, unofficial].

## Background
Fourier Reconstruction is based on the Central Slice Theorem, which relates the 1D Fourier transform of a projection to a radial slice of the 2D Fourier transform of the object [S1, unofficial]. It is discussed in general tomographic reconstruction literature [S1, S2, unofficial]. The Hankel transform variant specifically addresses rotationally invariant objects [S1, unofficial].

## Sources
[S1] Reconstruction Tomographique Mojette, https://theses.hal.science/tel-00426920v1, fetched 2026-10-26 (unofficial)
[S2] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)

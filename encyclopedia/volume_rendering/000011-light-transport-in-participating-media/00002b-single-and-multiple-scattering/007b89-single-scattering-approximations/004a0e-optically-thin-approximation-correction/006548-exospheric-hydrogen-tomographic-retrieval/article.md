# Exospheric Hydrogen Tomographic Retrieval
Also called: Tomographic Retrieval of Exospheric Hydrogen

## Overview
This method retrieves the three-dimensional density distribution of atomic hydrogen in Earth's exosphere from Lyman-alpha (Lyα) photon radiance measurements [S1]. It solves the inverse problem of the single-scattering emission model, motivated by the Carruthers Geocorona Observatory mission [S1]. It differs from generic tomography by using a parametric spherical harmonic basis for angular variations and Tikhonov regularization for radial smoothness, specifically addressing the low-signal, optically thin nature of the exosphere [S1].

## How it works
**Inputs:**
*   $I$: Vector of $N$ noisy Lyα photon radiance measurements (phot s⁻¹ cm⁻² sr⁻¹) [S1].
*   $g$: Solar g-factor (phot s⁻¹ atom⁻¹), assumed known [S1].
*   $\phi$: Scattering phase function (unitless), assumed known [S1].
*   Observation geometry: Camera positions and orientations over an observation window [S1].

**Outputs:**
*   $\rho(r, e, a)$: Reconstructed hydrogen density field (atom cm⁻³) [S1].

**Data Structures:**
The density is represented by coefficients $c_{rlm}$ for radial shells $r$ and spherical harmonic degrees $l$ and orders $m$ [S1].
*   Radial domain: $r \in [3 R_E, 25 R_E]$ (Earth radii) [S1].
*   Angular domain: Elevation $e$ and azimuth $a$ [S1].
*   Spherical Harmonic Truncation: Degree $L$ [S1].
*   Polar Binning: Measurements are mapped to 100 radial and 50 azimuthal polar pixels [S1].

**Formulas:**
The forward model relates density to radiance [S1]:
$$ I = \int g \phi \rho \, dl + \epsilon $$
where $\epsilon$ is measurement noise [S1].

The density model uses a truncated spherical harmonic series for angular variation and a finite difference operator for radial regularization [S1]:
$$ \rho(r, e, a) = \sum_{l=0}^{L} \sum_{m=-l}^{l} c_{rlm} H_{lm}(e, a) + \lambda D_r \rho $$
where:
*   $H_{lm}(e, a)$ is the spherical harmonic function of degree $l$ and order $m$ [S1].
*   $c_{rlm}$ is the scaling coefficient for shell $r$, degree $l$, and order $m$ [S1].
*   $L$ is the truncation degree [S1].
*   $D_r$ is a finite difference operator in the radial direction [S1].
*   $\lambda$ is the Tikhonov regularizer parameter [S1].

**Parameters:**
*   $L$: Spherical harmonic truncation degree. Limits high-frequency spatial content. Typical value $L=3$ [S1].
*   $\lambda$: Regularization parameter controlling the enforcement of smooth radial decay [S1].
*   Noise: Modeled as 45 dB additive white Gaussian noise in the polar binning scheme [S1].

**Algorithm Steps:**
1.  **Initialize:** Define the radial grid from $3 R_E$ to $25 R_E$ and angular grid for elevation and azimuth. Initialize coefficients $c_{rlm}$ [S1].
2.  **Project:** For each measurement $i$, compute the line integral through the current density model $\rho$ along the ray path from the spacecraft to the scattering volume. Apply the known $g$ and $\phi$ factors to predict radiance $I_{pred}$ [S1].
3.  **Compare:** Calculate the residual between predicted radiance $I_{pred}$ and measured radiance $I_{meas}$, including the noise model [S1].
4.  **Update:** Use an iterative optimization algorithm (e.g., gradient descent via automatic differentiation) to update coefficients $c_{rlm}$ to minimize the residual, incorporating the Tikhonov regularization term $\lambda D_r \rho$ [S1].
5.  **Reconstruct:** Convert the optimized coefficients $c_{rlm}$ back to the density field $\rho(r, e, a)$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reconstruct_exospheric_hydrogen(measurements, L=3, lambda_reg=1.0, N_r=50):
    # measurements: list of (ray_origin, ray_direction, measured_radiance)
    # N_r: Number of radial shells from 3 Re to 25 Re (Not given in the sources.)
    # Initialize coefficients c_rlm for radial shells r, degrees l, orders m
    c_rlm = [0.0] * (N_r * (L + 1) ** 2)

    def evaluate_density(r, e, a):
        val = 0.0
        for l in range(L + 1):
            for m in range(-l, l + 1):
                idx = r * (L + 1) ** 2 + (l * (2 * L + 1) + (m + l))
                val += c_rlm[idx] * H_lm(l, m, e, a)
        return val

    def H_lm(l, m, e, a):
        # Standard spherical harmonic function [G]
        return (2 * l + 1) * factorial(l - abs(m)) / (factorial(l + abs(m))) * (cos(e) ** abs(m)) * cos(m * a)

    def forward_model(c_rlm):
        predicted = []
        for origin, direction, _ in measurements:
            ray_points = [origin + t * direction for t in range(0, 25, 0.1)]
            integral = 0.0
            for pt in ray_points:
                r, e, a = cartesian_to_spherical(pt)
                rho = evaluate_density(r, e, a)
                integral += g_factor * phase_function(e, a) * rho * 0.1
            predicted.append(integral)
        return predicted

    def loss_function(c_rlm):
        pred = forward_model(c_rlm)
        data_error = sum((pred[i] - measurements[i][2]) ** 2 for i in range(len(measurements)))
        reg = 0.0
        for r in range(1, N_r):
            for l in range(L + 1):
                for m in range(-l, l + 1):
                    idx_curr = r * (L + 1) ** 2 + (l * (2 * L + 1) + (m + l))
                    idx_prev = (r - 1) * (L + 1) ** 2 + (l * (2 * L + 1) + (m + l))
                    reg += (c_rlm[idx_curr] - c_rlm[idx_prev]) ** 2
        return data_error + lambda_reg * reg

    # Iterative optimization using automatic differentiation [S1]
    for step in range(1000):
        grad = compute_gradient(loss_function, c_rlm)
        c_rlm = [c - 0.01 * g for c, g in zip(c_rlm, grad)]
    return c_rlm

def cartesian_to_spherical(pt):
    # Standard coordinate conversion [G]
    r = sqrt(pt[0]**2 + pt[1]**2 + pt[2]**2)
    e = acos(pt[2] / r)
    a = atan2(pt[1], pt[0])
    return r, e, a

def compute_gradient(loss_fn, params):
    # Standard numerical gradient computation [G]
    eps = 1e-5
    grad = [0.0] * len(params)
    for i in range(len(params)):
        params_plus = params.copy()
        params_plus[i] += eps
        grad[i] = (loss_fn(params_plus) - loss_fn(params)) / eps
    return grad
```

**Edge Cases and Pitfalls:**
*   Retrieval errors are large near the $25 R_E$ boundary due to low hydrogen density resulting in reduced signal-to-noise ratio [S1].
*   Retrieval errors peak at 19% in the noon/midnight region due to lack of measurement constraints (Earth blocks visibility) [S1].
*   The method assumes the exosphere is optically thin, consistent with the parent method [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Tested with 10 noisy radiance measurements over a 1-month observation window [S1].
*   **Accuracy:** Retrieval errors are less than 50% where density exceeds 25 atoms cm⁻³, meeting NASA mission requirements [S1]. Peak error is 19% in the noon/midnight region [S1].
*   **Strengths:** Handles the parametric nature of the exosphere efficiently; uses automatic differentiation for rapid algorithm development [S1].
*   **Limitations:** Performance degrades at large distances ($25 R_E$) and in regions with poor viewing geometry (noon/midnight) [S1].

## Background
The method was developed for the Carruthers Geocorona Observatory, a spacecraft studying Earth's exosphere that launched in 2025 [S1]. The exosphere is primarily composed of atomic hydrogen, which is detectable via resonant scattering of UV Lyα photons from the Sun [S1]. Understanding this hydrogen distribution is important for studying long-term water loss from Earth [S1]. The implementation, named TomoSphero, is a GPU-enabled, automatically differentiable tomographic projector over spherical grids [S1].

## Sources
[S1] TomoSphero: Fast Differentiable Projector for Planetary and Solar Tomography on Spherical Grids, https://doi.org/10.3847/1538-4357/ae6db5, fetched 2026-10-30

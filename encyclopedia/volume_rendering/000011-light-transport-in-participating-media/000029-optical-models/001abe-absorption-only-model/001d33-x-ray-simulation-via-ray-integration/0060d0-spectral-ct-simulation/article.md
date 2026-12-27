# Spectral CT Simulation

Also called: Polychromatic Projection, Polychromatic spectral simulation, Spectralize

## Overview
Spectral CT Simulation generates synthetic polychromatic X-ray projections from volumetric data by integrating monochromatic attenuation components weighted by an effective X-ray spectrum, applying filtration, detector response, and Poisson noise [S1, unofficial]. It solves the problem of simulating realistic CT projection data that accounts for beam hardening and spectral effects, which monochromatic models ignore [S1, unofficial]. It is distinguished from [Hardware-Accelerated Simulated Radiography](10237-hardware-accelerated-simulated-radiography-non-emissive.md) by its explicit handling of energy-dependent attenuation and noise statistics rather than simple density integration [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:**
  - `vol`: Input volume array (dtype float32, dimensions [vrt, mag, hrz]) [S1, unofficial].
  - `geom`: Geometry description (string: 'simple', 'static_offsets', or 'linear_offsets') [S1, unofficial].
  - `mats`: List of material dictionaries, each containing 'material' (compound name), 'density' (g/cm³), and optional properties [S1, unofficial].
  - `E`: Energy grid (array of energies in keV) [S1, unofficial].
  - `S`: Effective spectrum intensity array $S(E)$ corresponding to `E` [S1, unofficial].
  - `n_phot`: Total photon count parameter for noise scaling (float) [S1, unofficial].
  - `kv`: Tube voltage in kV (float, default 90) [S1, unofficial].
  - `filtr`: Filter configuration (dict with material, density, thickness) [S1, unofficial].
  - `detector`: Detector configuration (dict with material, density, thickness) [S1, unofficial].
- **Outputs:**
  - `counts`: Output array of simulated photon counts [S1, unofficial].
  - `proj`: Final projection data, computed as $-\log(\text{counts})$ [S1, unofficial].

**Data Structures:**
- **Material Dictionary:** `{'material': str, 'density': float, ...}`. The 'material' string is used to query mass attenuation coefficients via `xraylib` [S1, unofficial].
- **Geometry:** Defined by offset arrays or simple affine parameters determining ray paths from source to detector [S1, unofficial].

**Steps:**
1. **Compute Linear Attenuation Coefficients:** For each material in `mats` and each energy bin in `E`, compute the linear attenuation coefficient $\mu(E)$ in units of 1/mm [S1, unofficial].
   - Retrieve mass attenuation coefficient $\mu_m(E)$ (cm²/g) using `xraylib.CS_Total_CP(material, E)` [S1, unofficial].
   - Convert to linear attenuation: $\mu(E) = \frac{\rho \cdot \mu_m(E)}{10}$, where $\rho$ is density in g/cm³ [S1, unofficial].
2. **Compute Path Lengths:** Determine the path length $t$ through the volume for each ray based on `geom` [G].
3. **Compute Monochromatic Intensity:** For each energy bin $E_i$, calculate the monochromatic intensity along each ray: $I_{mono}(E_i) = S(E_i) \cdot \exp(-\mu(E_i) \cdot t)$ [S1, unofficial].
4. **Apply Filtration:** Multiply $I_{mono}(E_i)$ by the transmission factor of the filter material at $E_i$ [S1, unofficial].
5. **Add Poisson Noise:** Apply Poisson statistics to the filtered monochromatic intensity: $I_{noisy}(E_i) = \frac{\text{Poisson}(I_{mono}(E_i) \cdot N_{ph})}{N_{ph}}$ [S1, unofficial].
6. **Accumulate Detector Response:** Sum the noisy intensities weighted by energy to form the total signal: $I_{total} = \sum_E E \cdot I_{noisy}(E)$ [S1, unofficial].
7. **Convert to Projection Data:** Compute the final projection: $\text{proj} = -\log(I_{total})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import xraylib

def spectral_ct_simulation(vol, geom, mats, E, S, n_phot, kv, filtr, detector):
    # 1. Precompute linear attenuation coefficients [1/mm]
    mu = np.zeros((len(E), len(mats)))
    for mat_idx, mat in enumerate(mats):
        rho = mat['density']
        compound = mat['material']
        for e_idx, energy in enumerate(E):
            mu_m = xraylib.CS_Total_CP(compound, energy) # cm2/g
            mu[e_idx, mat_idx] = rho * mu_m / 10.0

    # 2. Compute path lengths through volume for each ray [G]
    # Sources do not specify exact ray traversal; implement based on geom type.
    path_lengths = np.ones(vol.shape[1] * vol.shape[2]) * vol.shape[0]

    num_rays = path_lengths.shape[0]
    counts = np.zeros(num_rays)

    # 3-6. Integrate monochromatic components, apply filtration, add noise, accumulate
    for e_idx in range(len(E)):
        energy = E[e_idx]
        spectrum_intensity = S[e_idx]
        mu_val = mu[e_idx, 0] # Assumes single material per ray for core formula

        # Monochromatic intensity: I_mono = S(E) * exp(-mu(E) * t)
        I_mono = spectrum_intensity * np.exp(-mu_val * path_lengths)

        # Apply filtration
        filter_mu_m = xraylib.CS_Total_CP(filtr['material'], energy)
        filter_mu = filtr['density'] * filter_mu_m / 10.0
        T_f = np.exp(-filter_mu * filtr['thickness'])
        I_mono *= T_f

        # Add Poisson noise: I_noisy(E) = Poisson(I_mono * N_ph) / N_ph
        I_noisy = np.random.poisson(I_mono * n_phot) / n_phot

        # Accumulate total signal: I_total = sum_E E * I_noisy(E)
        counts += energy * I_noisy

    # 7. Convert to projection data: proj = -log(I_total)
    counts = np.maximum(counts, 1e-10) # Guard against log(0) [S1, unofficial]
    proj = -np.log(counts)
    return proj
```

**Parameters:**
- `kv`: Tube voltage in kV. Default: 90 [S1, unofficial].
- `n_phot`: Total photon count for noise scaling. Default: 1e8 [S1, unofficial]. Typical value in variants: 1e6 [S1, unofficial].
- `filtr`: Filter material, density, thickness [S1, unofficial].
- `detector`: Detector material, density, thickness [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Division by Zero/Log of Zero:** If `counts` is zero, `log` is undefined. Clamp to a small positive value [S1, unofficial].
- **Material Definition:** Ensure material names match `xraylib` database entries [S1, unofficial].
- **Energy Grid Resolution:** Coarse energy grids may miss absorption edges, leading to inaccurate attenuation [S1, unofficial].
- **Photon Count:** Low `n_phot` results in high noise, potentially obscuring low-contrast features [S1, unofficial].

## Subtopics

### Forward Spectral Projection
A forward projection method that simulates spectral CT data, accounting for material attenuation and detector response [S1, unofficial]. It is distinguished by its explicit API call `model.forward_spectral` which handles the integration and noise simulation in one step [S1, unofficial]. Choose this when you need a high-level interface to spectral simulation without managing the low-level integration steps [S1, unofficial]. It requires an energy grid `E` and spectrum `S` generated by `model.effective_spectrum` [S1, unofficial]. A key pitfall is that the output `counts` must be converted to projection data using the negative logarithm: `proj = -numpy.log(counts)` [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of rays and energy bins. $O(N_{rays} \cdot N_{energies})$ [S1, unofficial].
- **Memory Complexity:** Linear with respect to the number of rays and energy bins for storing intermediate projections [S1, unofficial].
- **Measured Performance:** Not given in the sources [S1, unofficial].
- **Scaling:** Scales linearly with resolution and number of energy bins [S1, unofficial].
- **Strengths:** Accurately models beam hardening and spectral effects; includes realistic Poisson noise [S1, unofficial].
- **Limitations:** Computationally expensive due to multi-energy integration; requires accurate material and spectrum data [S1, unofficial].
- **When to Use:** When simulating CT data for algorithm development where beam hardening artifacts are significant [S1, unofficial].

## Background
Originated in the context of X-ray simulation tools like `flexTOMO` [S1, unofficial]. It builds on the Beer-Lambert law and Poisson statistics for X-ray detection [S1, unofficial]. It is used in CT simulation and reconstruction algorithm development [S1, unofficial].

## Sources
[S1] cicwi/flexTOMO, https://github.com/cicwi/flexTOMO, fetched 2026-10-27 (unofficial)

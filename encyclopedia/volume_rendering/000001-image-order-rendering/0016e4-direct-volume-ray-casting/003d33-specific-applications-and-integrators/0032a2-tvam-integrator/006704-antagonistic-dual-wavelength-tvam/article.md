# Antagonistic Dual-Wavelength TVAM

Also called: Antagonistic TVAM

## Overview
Antagonistic Dual-Wavelength TVAM is a volumetric additive manufacturing integrator that suppresses tomographic background dose by combining a patterned activation field (405 nm) with a separately optimized inhibition field (365 nm) [S1, unofficial]. It extends the standard [TVAM Integrator](6814-tvam-integrator.md) by adding a second wavelength channel, allowing the definition of complete 3D geometries through inhibition and mitigating diffusion- and attenuation-driven loss of spatial fidelity [S1, unofficial].

## How it works
The method operates in two distinct phases: generating fixed activation patterns and optimizing inhibition patterns [S1, unofficial]. It builds on the Dr.TVAM framework [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- Target geometry (mesh file) [S1, unofficial].
- Vial geometry configuration [S1, unofficial].
- Projector and sensor configurations [S1, unofficial].
- Activation configuration file (defining 405 nm parameters) [S1, unofficial].
- Inhibition configuration file (defining 365 nm parameters) [S1, unofficial].
- Pre-computed 405 nm activation patterns (`.npz` file) [S1, unofficial].
- Scaling factor $\alpha$ for the activation field [S1, unofficial].

**Outputs:**
- Optimized 365 nm inhibition patterns [S1, unofficial].
- Effective dose field $D_{\mathrm{eff}}(\mathbf{r})$ [S1, unofficial].

### Data Structures
The implementation uses sparse matrices for diffusion operators and numpy arrays for fields and patterns [S1, unofficial].

**Laplacian Matrix (`no_flux_laplacian`):**
- **Type:** Sparse CSR matrix [S1, unofficial].
- **Shape:** $(N, N)$, where $N$ is the number of voxels where the `vial` mask is true [S1, unofficial].
- **Construction:**
    - Indices are mapped from 2D coordinates to 1D indices where `vial` is true [S1, unofficial].
    - Entries are `1.0` for neighbors and `-degree` for the center [S1, unofficial].
    - Values are divided by `pixel_size_mm**2` [S1, unofficial].

**Fields:**
- $D_{405}(\mathbf{r})$: Reconstructed activation field at 405 nm [S1, unofficial].
- $D_{365}(\mathbf{r})$: Reconstructed inhibition field at 365 nm [S1, unofficial].
- $D_{\mathrm{eff}}(\mathbf{r})$: Effective dose field [S1, unofficial].

### Steps
1. Generate fixed 405 nm activation patterns using the Dr.TVAM framework with a specific configuration file and output directory [S1, unofficial].
2. Optimise non-negative 365 nm inhibition patterns by loading the fixed activation patterns, holding the reconstructed activation field constant, and running the antagonistic optimiser with activation and inhibition configuration files [S1, unofficial].

### Formula
The effective dose field is calculated as:

$$
D_{\mathrm{eff}}(\mathbf{r}) = \max \left[\alpha D_{405}(\mathbf{r}) - D_{365}(\mathbf{r}),\,0\right]
$$

Where:
- $D_{\mathrm{eff}}(\mathbf{r})$ is the effective dose field at position $\mathbf{r}$ [S1, unofficial].
- $D_{405}(\mathbf{r})$ is the reconstructed activation field at 405 nm [S1, unofficial].
- $D_{365}(\mathbf{r})$ is the reconstructed inhibition field at 365 nm [S1, unofficial].
- $\alpha$ is a scaling factor for the activation field in the numerical objective [S1, unofficial].

### Parameters
- $\alpha$: Scaling factor for the activation field. Typical value: 1.00 (as seen in command line argument `--activation-scale 1.00`) [S1, unofficial].

### Simulation Loop (Diffusion and Reaction)
The core diffusion and reaction loop in `simulate` updates active inhibitor and response fields over temporal substeps [S1, unofficial]. It applies half-step diffusion, adds inhibitor generation, applies another half-step diffusion, then processes activation increments by consuming inhibitor and accumulating response [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.sparse import csr_matrix

def no_flux_laplacian(vial_mask, pixel_size_mm):
    """
    Construct a sparse CSR matrix representing the discrete Laplacian operator
    on a boolean vial mask.
    
    Args:
        vial_mask: 2D boolean array indicating valid voxels.
        pixel_size_mm: Float, pixel size in mm.
        
    Returns:
        Sparse CSR matrix of shape (N, N) where N is the number of True values in vial_mask.
    """
    coords = np.argwhere(vial_mask)
    n_voxels = int(vial_mask.sum())
    index_map = np.full(vial_mask.shape, -1, dtype=int)
    for idx, (x, y) in enumerate(coords):
        index_map[x, y] = idx

    rows, cols, data = [], [], []
    for idx, (x, y) in enumerate(coords):
        neighbors = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < vial_mask.shape[0] and 0 <= ny < vial_mask.shape[1] and vial_mask[nx, ny]:
                neighbors.append(index_map[nx, ny])
        degree = len(neighbors)
        rows.append(idx)
        cols.append(idx)
        data.append(-degree / (pixel_size_mm ** 2))
        for n_idx in neighbors:
            rows.append(idx)
            cols.append(n_idx)
            data.append(1.0 / (pixel_size_mm ** 2))
    return csr_matrix((data, (rows, cols)), shape=(n_voxels, n_voxels))

def simulate_diffusion_reaction(active_inhibitor, response, laplacian, dt, diffusion_coeff, inhibitor_gen_rate, activation_increment, inhibitor_consumption_rate):
    """
    Simulate diffusion and reaction over one time step.
    
    Args:
        active_inhibitor: 1D numpy array, current active inhibitor concentration.
        response: 1D numpy array, current response (polymerization) level.
        laplacian: Sparse CSR matrix, discrete Laplacian operator.
        dt: Float, time step size.
        diffusion_coeff: Float, diffusion coefficient.
        inhibitor_gen_rate: Float, rate of inhibitor generation.
        activation_increment: Float, amount of activation to process.
        inhibitor_consumption_rate: Float, rate of inhibitor consumption by activation.
        
    Returns:
        updated_active_inhibitor: 1D numpy array, updated active inhibitor concentration.
        updated_response: 1D numpy array, updated response level.
    """
    # Half-step diffusion
    diffusion_term = diffusion_coeff * laplacian.dot(active_inhibitor)
    active_inhibitor_half = active_inhibitor + (dt / 2.0) * diffusion_term

    # Add inhibitor generation
    active_inhibitor_half += (dt / 2.0) * inhibitor_gen_rate

    # Another half-step diffusion
    diffusion_term_half = diffusion_coeff * laplacian.dot(active_inhibitor_half)
    active_inhibitor = active_inhibitor_half + (dt / 2.0) * diffusion_term_half

    # Process activation increments: consume inhibitor and accumulate response
    consumed = np.minimum(activation_increment, active_inhibitor * inhibitor_consumption_rate)
    active_inhibitor -= consumed
    response += consumed

    # Clamp negative values to zero
    active_inhibitor = np.maximum(active_inhibitor, 0.0)
    response = np.maximum(response, 0.0)

    # Check for negative values due to numerical errors
    if active_inhibitor.min() < -1e-12:
        raise RuntimeError("Negative values detected in active inhibitor field.")

    # Clamp very small negative values to zero
    active_inhibitor[abs(active_inhibitor) < 1e-14] = 0.0

    return active_inhibitor, response

def optimize_antagonistic_tvam(target, activation_patterns, activation_config, inhibition_config, alpha=1.00):
    """
    Optimize inhibition patterns for antagonistic TVAM.
    
    Args:
        target: Target geometry or dose field.
        activation_patterns: Pre-computed 405 nm activation patterns.
        activation_config: Configuration for activation.
        inhibition_config: Configuration for inhibition.
        alpha: Scaling factor for activation field.
        
    Returns:
        optimized_inhibition_patterns: Optimized 365 nm inhibition patterns.
    """
    # Reconstruct activation field D_405 from activation_patterns using the framework's forward model [G].
    D_405 = activation_patterns  # Placeholder for actual reconstruction step

    # Initialize non-negative inhibition patterns
    inhibition_patterns = np.zeros_like(activation_patterns)

    # Optimize inhibition patterns
    # The optimizer minimizes the error between D_eff and target
    # D_eff = max(alpha * D_405 - D_365, 0)
    # where D_365 is reconstructed from inhibition_patterns
    # The sources do not provide the exact differentiable optimization loop. [G]
    # Standard practice: iterate until convergence:
    #   D_365 = reconstruct_field(inhibition_patterns, inhibition_config)
    #   D_eff = np.maximum(alpha * D_405 - D_365, 0.0)
    #   loss = np.mean((D_eff - target) ** 2)
    #   gradients = compute_gradients(loss, inhibition_patterns)
    #   inhibition_patterns -= learning_rate * gradients
    #   inhibition_patterns = np.maximum(inhibition_patterns, 0.0)
    return inhibition_patterns
```

### Edge Cases and Pitfalls
- **Negative Values in Diffusion:** During diffusion simulation, negative values can occur if the time step or diffusion coefficient is too large [S1, unofficial]. The code raises a `RuntimeError` if `updated.min() < -1e-12` and clamps values with absolute magnitude less than `1e-14` to zero [S1, unofficial].
- **Boundary Conditions:** The `no_flux_laplacian` function assumes no-flux boundary conditions by only considering neighbors within the `vial` mask [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Depends on the number of projections, voxels, and optimization iterations [G]. The diffusion simulation is $O(N)$ per time step, where $N$ is the number of voxels [G]. The optimization involves solving a large-scale inverse problem, which can be computationally expensive [G].
- **Memory Complexity:** Proportional to the number of voxels and projections [G]. The Laplacian matrix is sparse, so memory usage is manageable for large grids [G].
- **Strengths:**
    - Suppresses tomographic background dose [S1, unofficial].
    - Confinement of individual features [S1, unofficial].
    - Definition of complete three-dimensional geometries through inhibition [S1, unofficial].
    - Mitigation of diffusion- and attenuation-driven loss of spatial fidelity [S1, unofficial].
- **Limitations:**
    - Requires two wavelength channels (405 nm and 365 nm) [S1, unofficial].
    - More complex optimization process compared to standard TVAM [S1, unofficial].
    - Sensitive to the choice of scaling factor $\alpha$ [S1, unofficial].

## Background
Antagonistic Dual-Wavelength TVAM was developed to address the limitations of standard TVAM, particularly the accumulation of unwanted background dose outside the target area due to overlapping projections [S1, unofficial]. It extends the standard TVAM Integrator by adding a second wavelength channel for inhibition, allowing for better control over the polymerization process [S1, unofficial]. The method is implemented using the open-source Dr.TVAM framework [S1, unofficial].

## Sources
[S1] EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing, fetched 2026-10-26 (unofficial)

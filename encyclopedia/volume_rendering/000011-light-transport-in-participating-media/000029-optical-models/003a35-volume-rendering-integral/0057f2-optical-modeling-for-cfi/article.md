# Optical Modeling for CFI

Also called: CFI Optical Intensity Calculation, Shadowgraph/Schlieren/Interferometry Formulas

## Overview
Optical Modeling for CFI is a theoretical framework for calculating optical intensities in Computational Flow Imaging (CFI) by performing line-of-sight integrations through a discrete three-dimensional field [S1, unofficial]. It solves the problem of projecting 3D flow properties (density, refractive index, or sound pressure) onto a 2D view plane for visualization or quantitative analysis using shadowgraph, schlieren, or interferometric techniques [S1, unofficial]. Unlike general volume rendering methods that simulate light absorption and emission, this model focuses on phase-induced intensity variations caused by refractive index gradients or path length differences [S1, unofficial]. It differs from the [Continuous-Wave ToF Phasor Model](9486-continuous-wave-tof-phasor-model.md) by focusing on static or quasi-static intensity projections rather than time-of-flight phase shifts, and from [Spectral Volume Rendering](16030-spectral-volume-rendering.md) by typically assuming monochromatic light sources for specific interference conditions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A discrete 3D field of gas density $\rho(x,y,z)$ or refractive index $n(x,y,z)$ defined on a grid; optical parameters ($\lambda, \xi_x, \xi_y, n_0, K, \rho_0$); integration limits $z_1, z_2$ along the optical path [S1, unofficial].
*   **Output:** A 2D distribution of optical intensity $I(x,y)$ or fringe shift $F(x,y)$ on the view plane [S1, unofficial].

**Data Structures:**
The field is represented as a discrete 3D array. The integration along the line of sight (z-axis) is performed using the trapezoidal rule or simple summation over segments $\Delta z_i$ [S1, unofficial].

**Formulas and Parameters:**
1.  **Gladstone-Dale Equation:** Relates refractive index $n$ to density $\rho$:
    $$ n - 1 = K\rho $$
    where $K$ is the Gladstone-Dale constant [S1, unofficial].
    For gas mixtures, $K$ is derived from mass fractions $a_i$ and species constants $K_i$ [S1, unofficial]. The source text provides a garbled formula (2.8) involving $A, i, P$, but defines $a_i$ as mass fraction and $K_i$ as the G-D constant of the species [S1, unofficial].

2.  **Shadowgraph Intensity:** Responds to the second derivative of density in the transverse plane ($x,y$) [S1, unofficial]:
    $$ I \propto \int_{z_1}^{z_2} \left( \frac{\partial^2 \rho}{\partial x^2} + \frac{\partial^2 \rho}{\partial y^2} \right) dz $$
    Discrete form (assuming $n$ segments):
    $$ I \propto \sum_{i=1}^{n} \left( \frac{\partial^2 \rho}{\partial x^2} + \frac{\partial^2 \rho}{\partial y^2} \right)_i \Delta z_i $$
    [S1, unofficial]

3.  **Schlieren Intensity:** Responds to the first derivative of refractive index $n$ [S1, unofficial].
    *   Vertical knife-edge/filter:
        $$ I \propto \int_{z_1}^{z_2} \frac{\partial n}{\partial x} dz $$
    *   Horizontal knife-edge/filter:
        $$ I \propto \int_{z_1}^{z_2} \frac{\partial n}{\partial y} dz $$
    [S1, unofficial]

4.  **Interferometry (Fringe Shift):**
    The continuous fringe shift $F(x,y)$ is:
    $$ F(x,y) = \frac{2\xi_x}{\lambda} \int_{z_1}^{z_2} [n(x,y,z) - n_0] dz $$
    where $\xi_x$ is the difference in angle of two glass plates $P_1$ and $P_2$, $\lambda$ is the wavelength, and $n_0$ is the reference refractive index [S1, unofficial].
    
    Using the Gladstone-Dale equation, this can be expressed in terms of density:
    $$ F(x,y) = \frac{2\xi_x K}{\lambda \rho_0} \sum_{i=1}^{n} \rho_i \Delta z_i $$
    (Note: The source text Eq 2.9 is garbled but implies this relationship derived from Eq 2.6, 2.7, and 2.8) [S1, unofficial].
    
    The resulting intensity is:
    $$ I \propto \cos^2(\pi F) $$
    [S1, unofficial]

    **Fringe Conditions:**
    *   Bright fringes occur when:
        $$ 2\xi_x \int_{s_1}^{s_2} [n(x,y,z) - n_0] dz = i\lambda \quad (i = 1,2,3,...) $$
        [S1, unofficial]
    *   If $\xi = 0$, beams have the same phase, resulting in no reference fringes (infinite-fringe mode) [S1, unofficial].
    *   If $\xi \neq 0$, recombined beams interfere to produce reference fringes (finite-fringe mode) [S1, unofficial].
    *   Reference fringes are vertical by default. To obtain horizontal reference fringes, replace $2\xi_x$ with $2\xi_y$ in the equations [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_cfi_intensity(field_density, field_refractive_index, params, method):
    """
    Calculate CFI optical intensity for a given method.
    
    Args:
        field_density: 3D array of density rho(x,y,z)
        field_refractive_index: 3D array of refractive index n(x,y,z)
        params: dict containing lambda, xi_x, xi_y, n0, K, rho0, z1, z2
        method: 'shadowgraph', 'schlieren_vertical', 'schlieren_horizontal', 'interferometry'
        
    Returns:
        2D array of intensity I(x,y)
    """
    z1 = params['z1']
    z2 = params['z2']
    # Assume uniform dz for simplicity, or use field grid spacing
    dz = params.get('dz', 1.0) 
    
    # Determine number of segments along z
    # In a discrete grid, this corresponds to the depth dimension size
    n_segments = field_density.shape[2] 
    
    # Initialize 2D output
    intensity_map = np.zeros((field_density.shape[0], field_density.shape[1]))
    
    if method == 'shadowgraph':
        # Calculate second derivatives in x and y
        # Using finite differences
        d2_rho_dx2 = second_derivative(field_density, axis=0)
        d2_rho_dy2 = second_derivative(field_density, axis=1)
        
        integrand = d2_rho_dx2 + d2_rho_dy2
        
        # Integrate along z (axis 2)
        # Trapezoidal rule or simple sum depending on source implication
        # Source implies summation form: sum(integrand * dz)
        intensity_map = np.sum(integrand * dz, axis=2)
        
    elif method == 'schlieren_vertical':
        # First derivative of n in x
        # If n is not provided, derive from rho using Gladstone-Dale: n = 1 + K*rho
        if field_refractive_index is None:
            n_field = 1.0 + params['K'] * field_density
        else:
            n_field = field_refractive_index
            
        d_n_dx = first_derivative(n_field, axis=0)
        
        intensity_map = np.sum(d_n_dx * dz, axis=2)
        
    elif method == 'schlieren_horizontal':
        # First derivative of n in y
        if field_refractive_index is None:
            n_field = 1.0 + params['K'] * field_density
        else:
            n_field = field_refractive_index
            
        d_n_dy = first_derivative(n_field, axis=1)
        
        intensity_map = np.sum(d_n_dy * dz, axis=2)
        
    elif method == 'interferometry':
        # Calculate fringe shift F
        # F = (2 * xi_x / lambda) * integral(n - n0) dz
        # Or using density: F = (2 * xi_x * K / (lambda * rho0)) * integral(rho) dz
        
        xi = params['xi_x'] # Use xi_x for vertical fringes
        lam = params['lambda']
        K = params['K']
        rho0 = params['rho0']
        n0 = params['n0']
        
        # Option 1: Using density directly (Eq 2.9 derived)
        # Note: Source Eq 2.9 is garbled, but structure implies sum(rho * dz)
        rho_integral = np.sum(field_density * dz, axis=2)
        fringe_shift = (2 * xi * K) / (lam * rho0) * rho_integral
        
        # Option 2: Using refractive index directly (Eq 2.6)
        # n_field = 1.0 + K * field_density
        # n_diff = n_field - n0
        # n_integral = np.sum(n_diff * dz, axis=2)
        # fringe_shift = (2 * xi / lam) * n_integral
        
        # Intensity I proportional to cos^2(pi * F)
        intensity_map = np.cos(np.pi * fringe_shift) ** 2
        
    else:
        raise ValueError("Unknown method")
        
    return intensity_map

def first_derivative(field, axis):
    # Central difference for interior, forward/backward for boundaries
    # Placeholder for standard finite difference implementation
    pass

def second_derivative(field, axis):
    # Central difference for interior
    # Placeholder for standard finite difference implementation
    pass
```

**Edge Cases and Pitfalls:**
*   **$\xi = 0$:** Results in infinite-fringe mode with no reference fringes; sensitive to phase drift [S1, unofficial].
*   **$\xi \neq 0$:** Produces finite-fringe patterns; direction of fringes depends on whether $\xi_x$ or $\xi_y$ is used [S1, unofficial].
*   **Mixture Constants:** The Gladstone-Dale constant $K$ for mixtures is not constant and requires mass fractions $a_i$ and species constants $K_i$, though the exact formula in the source is garbled [S1, unofficial].
*   **Discretization:** The integration assumes the optical path is divided into segments; accuracy depends on the resolution of the discrete field along the z-axis [S1, unofficial].

## Subtopics

### Acousto-optic sensing model
Acousto-optic sensing measures sound by detecting the modulation of light phase caused by sound-induced refractive index changes [S2]. Unlike standard CFI which measures density/refractive index directly, this variant observes a line integral of sound pressure $p(\mathbf{l}, t)$ along the optical path $L$ [S2]. The modulated phase $\phi_p$ is given by:
$$ \phi_p(\mathbf{r}, t) = \bar{\nu} \frac{n_0 - 1}{\gamma p_0} \int_L p(\mathbf{l}, t) d\mathbf{l} $$
where $\bar{\nu}$ is the wavenumber of light, $\gamma$ is the specific heat ratio, $n_0$ is the refractive index of air, and $p_0$ is static pressure [S2]. This model is used for 3D sound field reconstruction from optically measured data [S2].

## Operating characteristics
*   **Complexity:** The method involves calculating spatial derivatives (for shadowgraph/schlieren) or integrals (for interferometry) over a 3D grid. Time complexity is $O(N_x N_y N_z)$ for a grid of size $N_x \times N_y \times N_z$ [S1, unofficial].
*   **Memory:** Requires storage of the 3D field and intermediate derivative/integral maps [S1, unofficial].
*   **Strengths:** Provides quantitative visualization of transparent media like gases; distinguishes between different flow features via derivative orders (shadowgraph vs schlieren) [S1, unofficial].
*   **Limitations:** Interferometry is complex and expensive; shadowgraph and schlieren are qualitative or semi-quantitative without careful calibration; assumes monochromatic light for interferometry [S1, unofficial].
*   **When to use:** When visualizing density gradients in gas flows or reconstructing sound fields from optical data [S1, unofficial][S2].

## Background
The model originates from algorithms developed for Parallel Volume Rendering in Computational Flow Imaging [S1, unofficial]. It is based on the physics of shadowgraph, schlieren, and interferometric techniques (Mach-Zehnder/holographic) applied to 3D flow fields [S1, unofficial]. The Gladstone-Dale equation is a standard relation in fluid dynamics for gases [S1, unofficial]. The acousto-optic variant is based on the acousto-optic effect described by Verburg et al. (2023) [S2].

## Sources
[S1] DTIC ADA409188: Parallel Volume Rendering Algorithms for Computational Flow Imaging, https://archive.org/details/DTIC_ADA409188, fetched 2026-10-26 (unofficial)
[S2] Data-driven volumetric reconstruction for optically measured sound field using physics-constrained 3D Gaussian splatting., https://doi.org/10.1121/10.0039344, fetched 2026-10-26

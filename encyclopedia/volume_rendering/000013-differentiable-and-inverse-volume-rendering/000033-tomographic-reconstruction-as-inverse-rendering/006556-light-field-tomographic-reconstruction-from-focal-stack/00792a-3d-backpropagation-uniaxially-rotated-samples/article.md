# 3D Backpropagation (Uniaxially Rotated Samples)

Also called: 3D analog to 2D backpropagation, Three-dimensional backpropagation

## Overview
3D Backpropagation is a reconstruction algorithm for uniaxially rotated samples in diffraction tomography that inverts the scattering model by integrating measured scattered field data over projection angles and detector Fourier coordinates [S1, unofficial]. It solves for the object function $f(\mathbf{r})$ by leveraging the Fourier Diffraction Theorem, which maps recorded data positions to a semi-sphere in Fourier space, thereby avoiding interpolation in Fourier space through a specific coordinate change [S1, unofficial]. Unlike standard filtered backprojection, this method incorporates a phase factor dependent on the optical distance from the center of the object, derived from the Born or Rytov approximations, to account for wave propagation effects [S1, unofficial]. It is the three-dimensional extension of the 2D Backpropagation algorithm, differing by using a 2D Fourier transform of scattered waves and integrating over $dk_{Dx}dk_{Dy}$ instead of $dk_{Dx}$ [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A sinogram $\hat{U}_{B,\phi_0}(k_{Dx}, k_{Dy})$, which is the 2D Fourier transform of the complex scattered waves $U_{B,\phi_0}$ recorded at various projection angles $\phi_0$ [S1, unofficial].
*   **Output:** A 3D volume $f(\mathbf{r})$ representing the refractive index inhomogeneity, where $\mathbf{r} = (x, y, z)$ [S1, unofficial].

**Data Structures and Layout:**
The algorithm operates on complex-valued data [S1, unofficial]. The input sinogram is a 3D array indexed by $(\phi_0, k_{Dx}, k_{Dy})$ [S1, unofficial]. The output is a 3D grid of complex values indexed by $(x, y, z)$ [S1, unofficial]. The coordinate system origin is defined on the rotating axis $y$ [S1, unofficial].

**Parameters:**
*   $k_m$: Wavenumber in the medium, $k_m = 2\pi/\lambda$, where $\lambda$ is the vacuum wavelength [S1, unofficial].
*   $a_0$: Incident wave amplitude [S1, unofficial].
*   $l_D$: Optical distance from the center of the object to the detector plane [S1, unofficial]. In simulation examples, $l_D = 20\lambda$ [S1, unofficial].
*   $\mathbf{s}_0$: Unit vector indicating the direction of the incoming plane wave, coinciding with the projection angle $\phi_0$ [S1, unofficial].
*   $\mathbf{t}_\perp$: Unit vector perpendicular to $\mathbf{s}_0$ in the $x$-$z$ plane, defining the transverse Fourier direction [G].

**Steps:**
1.  **Coordinate System Definition:** Define the origin on the rotating axis $y$ [S1, unofficial]. Map Fourier domain coordinates to spherical coordinates relative to the rotated system [S1, unofficial]. The Fourier Diffraction Theorem places every point in Fourier space on a semi-sphere with radius $k_m$ centered at $-k_m \mathbf{s}_0$ [S1, unofficial].
2.  **Angle Definition:** Define the projection angle $\phi_0$ corresponding to the angular sample position from which the projection was recorded [S1, unofficial]. For uniaxial rotation (e.g., about the $y$-axis), $\phi_0$ varies from $0$ to $2\pi$ [S1, unofficial].
3.  **Frequency Domain Mapping:** Define the polar angle $\theta$ measured from the positive $k_z$-axis and the azimuthal angle $\phi$ measured from the $k_x$-axis in the positive direction of $k_y$ [S1, unofficial].
4.  **Compute Dispersion Factor:** For each frequency component $(k_{Dx}, k_{Dy})$, compute the parameter $M$:
    $$ M = \frac{1}{k_m} \sqrt{k_m^2 - k_{Dx}^2 - k_{Dy}^2} $$
    This ensures the correct dispersion relation is maintained in the backpropagation phase term [S1, unofficial].
5.  **Backpropagation Integral:** Compute $f(\mathbf{r})$ by integrating over all projection angles $\phi_0$ and detector Fourier coordinates $k_{Dx}, k_{Dy}$:
    $$ f(\mathbf{r}) = \frac{-ik_m}{(2\pi)^2 a_0} \int_0^{2\pi} d\phi_0 \int_{-k_m}^{k_m} dk_{Dx} \int_{-k_m}^{k_m} dk_{Dy} |k_{Dx}| \hat{U}_{B,\phi_0}(k_{Dx}, k_{Dy}) \exp(-ik_m M l_D) \exp[i(k_{Dx} \mathbf{t}_\perp + k_m(M-1) \mathbf{s}_0) \mathbf{r}] $$
    The term $\exp(-ik_m M l_D)$ accounts for the propagation from the object center to the detector [S1, unofficial]. The term $|k_{Dx}|$ acts as a frequency-domain filter [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def backpropagation_3d(sinogram_2d_ft, k_m, a_0, l_D, grid_shape, grid_spacing):
    """
    Reconstructs 3D object f(r) from 2D Fourier transforms of scattered waves.
    
    Args:
        sinogram_2d_ft: Array of shape (num_angles, Nkx, Nky) containing 
                        \hat{U}_{B,\phi_0}(k_{Dx}, k_{Dy}).
        k_m: Wavenumber in the medium.
        a_0: Incident amplitude.
        l_D: Optical distance to detector.
        grid_shape: Tuple (Nx, Ny, Nz) for the output volume.
        grid_spacing: Tuple (dx, dy, dz) for the output volume.
        
    Returns:
        f_r: 3D array of shape (Nx, Ny, Nz) representing f(r).
    """
    num_angles, Nkx, Nky = sinogram_2d_ft.shape
    dx, dy, dz = grid_spacing

    # Spatial coordinates centered at origin on rotating y-axis
    x = (np.arange(grid_shape[0]) - (grid_shape[0] - 1) / 2) * dx
    y = (np.arange(grid_shape[1]) - (grid_shape[1] - 1) / 2) * dy
    z = (np.arange(grid_shape[2]) - (grid_shape[2] - 1) / 2) * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Frequency coordinates spanning [-k_m, k_m]
    dkx = 2.0 * k_m / Nkx
    dky = 2.0 * k_m / Nky
    k_dx = np.linspace(-k_m, k_m - dkx, Nkx)
    k_dy = np.linspace(-k_m, k_m - dky, Nky)
    K_DX, K_DY = np.meshgrid(k_dx, k_dy, indexing='ij')

    # Precompute constants and filters
    const = -1j * k_m / ((2 * np.pi)**2 * a_0)
    abs_k_dx = np.abs(K_DX)

    # Initialize output volume
    f_r = np.zeros(grid_shape, dtype=np.complex128)

    # Iterate over projection angles
    for i_phi in range(num_angles):
        phi_0 = i_phi * (2 * np.pi / num_angles)

        # Incoming wave direction s_0 for rotation about y-axis [G]
        s_0_x, s_0_y, s_0_z = np.sin(phi_0), 0.0, np.cos(phi_0)
        # Transverse direction t_perp [G]
        t_perp_x, t_perp_y, t_perp_z = np.cos(phi_0), 0.0, -np.sin(phi_0)

        # Dot products with spatial grid
        s0_dot_r = s_0_x * X + s_0_y * Y + s_0_z * Z
        t_perp_dot_r = t_perp_x * X + t_perp_y * Y + t_perp_z * Z

        # Dispersion factor k_m * M = sqrt(k_m^2 - k_{Dx}^2 - k_{Dy}^2)
        k_m_M = np.sqrt(k_m**2 - K_DX**2 - K_DY**2)

        # Phase terms matching the formula
        phase_det = np.exp(-1j * k_m_M * l_D)
        phase_spatial = np.exp(1j * (K_DX * t_perp_dot_r + (k_m_M - k_m) * s0_dot_r))

        # Integrand: |k_{Dx}| * U_B * exp(-i k_m M l_D) * exp[i(...)]
        U_B = sinogram_2d_ft[i_phi, :, :]
        integrand = abs_k_dx * U_B * phase_det * phase_spatial

        # Integrate over k_{Dx}, k_{Dy} using Riemann sum
        integral_k = np.sum(integrand, axis=(0, 1)) * dkx * dky

        # Integrate over phi_0 using Riemann sum
        d_phi = 2 * np.pi / num_angles
        f_r += integral_k * d_phi

    f_r *= const
    return f_r
```

**Edge Cases and Pitfalls:**
*   **Evanescent Waves:** If $k_{Dx}^2 + k_{Dy}^2 > k_m^2$, $M$ becomes imaginary, corresponding to evanescent waves [S1, unofficial].
*   **Incomplete Coverage:** Reconstruction quality depends on the total number of projections acquired for the sinogram [S1, unofficial]. Incomplete $2\pi$ coverage causes artifacts along the $y$-axis (the rotation axis) [S1, unofficial].
*   **Approximation Breakdown:** The reconstruction with the Born approximation breaks down for strong scatterers [S1, unofficial]. The reconstruction quality with the Rytov approximation is dependent on the total number of projections that were acquired for the sinogram [S1, unofficial].

## Subtopics

### [2D Backpropagation (Uniaxially Rotated Samples)](24146-2d-backpropagation-uniaxially-rotated-samples.md)
2D Backpropagation is a two-dimensional reconstruction algorithm for uniaxially rotated samples that computes the object function $f(\mathbf{r})$ by integrating over discrete projection angles, applying a 1D inverse Fourier transform with specific frequency-domain filters, and rotating the result. It differs from standard filtered backprojection by incorporating a phase factor dependent on the optical distance from the center of the object, derived from the Born/Rytov approximations. This method inverts the scattering model for diffraction tomography, accounting for wave propagation effects that simple geometric backprojection ignores.

## Operating characteristics
*   **Time Complexity:** The algorithm involves a triple integral over $\phi_0$, $k_{Dx}$, and $k_{Dy}$ [S1, unofficial]. For a sinogram of size $N_\phi \times N_{kx} \times N_{ky}$ and a reconstruction grid of size $N_x \times N_y \times N_z$, the complexity is approximately $O(N_\phi N_{kx} N_{ky} N_x N_y N_z)$ if implemented naively [G].
*   **Memory Complexity:** Requires storing the sinogram and the intermediate volume during integration. $O(N_\phi N_{kx} N_{ky} + N_x N_y N_z)$ [G].
*   **Strengths:** Avoids interpolation in Fourier space, which can introduce artifacts [S1, unofficial]. Accounts for diffraction effects via the phase factor [S1, unofficial].
*   **Limitations:** Computationally expensive due to the 3D integration [G]. Sensitive to the number of projections; incomplete coverage leads to artifacts along the rotation axis [S1, unofficial]. Relies on the validity of the Born or Rytov approximation [S1, unofficial].
*   **When to Use:** Suitable for diffraction tomography of weakly scattering objects where wave propagation effects are significant and high accuracy is required [G].
*   **When Not to Use:** For strong scatterers where the Born/Rytov approximations fail, or when computational resources are limited and geometric approximations (like FBP) are sufficient [G].

## Background
The 3D Backpropagation algorithm is derived from the theory of diffraction tomography, specifically as the three-dimensional analog to the two-dimensional backpropagation algorithm described by Devaney [S1, unofficial]. It is based on the Fourier Diffraction Theorem, which relates the scattered field in the far-field to the Fourier transform of the object's scattering potential [S1, unofficial]. The method compares directly to the 2D backpropagation algorithm, extending the integration dimensions and vector definitions to account for the third spatial dimension [S1, unofficial].

## Sources
[S1] The Theory of Diffraction Tomography, https://doi.org/10.48550/arxiv.1507.00466, fetched 2026-10-29 (unofficial)

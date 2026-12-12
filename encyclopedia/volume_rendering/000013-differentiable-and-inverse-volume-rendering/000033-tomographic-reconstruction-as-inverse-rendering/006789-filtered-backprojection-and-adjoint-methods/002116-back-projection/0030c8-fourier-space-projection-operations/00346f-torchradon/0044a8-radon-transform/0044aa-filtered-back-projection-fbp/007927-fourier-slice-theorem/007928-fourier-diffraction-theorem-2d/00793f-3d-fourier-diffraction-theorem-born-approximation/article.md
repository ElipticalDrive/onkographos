# 3D Fourier Diffraction Theorem (Born Approximation)
Also called: 3D Backpropagation Formula, Diffraction Tomography Reconstruction via Born Approximation

## Overview
The 3D Fourier Diffraction Theorem (Born Approximation) is a method for reconstructing the 3D Fourier transform of a sample's scattering potential, $\hat{F}(\mathbf{k})$, from scattered field measurements taken on a planar detector, while accounting for diffraction effects [S1, unofficial]. Unlike the 2D Fourier Diffraction Theorem which maps data to circular arcs in Fourier space, this method places the Fourier-transformed scattered fields along spherical surfaces, making it suitable for objects with inhomogeneities along the third dimension [S1, unofficial]. It serves as the theoretical foundation for the 3D backpropagation algorithm [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Measured scattered field $u_{B,\phi_0}(\mathbf{r}_D)$ on a detector plane at distance $l_D$ for a fixed incident angle $\phi_0$ (defined by direction $\mathbf{s}_0$) [S1, unofficial].
*   **Output:** The 3D Fourier transform of the sample inhomogeneity $\hat{F}(\mathbf{k})$ at specific spatial frequencies [S1, unofficial].

**Data Structures:**
*   **Detector Data:** A 2D array representing $u_{B,\phi_0}(x_D, y_D)$ [G].
*   **Fourier Transform:** $\hat{U}_{B,\phi_0}(\mathbf{k}_D)$, the 2D Fourier transform of the detector data [S1, unofficial].
*   **Reconstruction Grid:** A 3D array for $\hat{F}(\mathbf{k})$ [G].

**Parameters:**
*   $k_m$: Wave number of the medium [S1, unofficial].
*   $l_D$: Optical distance from the sample center to the detector plane [S1, unofficial].
*   $a_0$: Amplitude of the incident plane wave [S1, unofficial].
*   $\mathbf{s}_0 = (p_0, q_0, M_0)$: Unit vector defining the incident wave direction, where $M_0 = \sqrt{1 - p_0^2 - q_0^2}$ [S1, unofficial].

**Steps:**
1.  **Define the Green's Function:** Use the double integral representation of the Green's function for the Helmholtz equation [S1, unofficial]:
    $$G(\mathbf{r} - \mathbf{r}') = \frac{ik_m}{8\pi^2} \iint dp dq \frac{1}{M} \exp\{ik_m [p(x - x') + q(y - y') + M(z - z')]\}$$
    where $M = \sqrt{1 - p^2 - q^2}$ and $\mathbf{s} = (p, q, M)$ [S1, unofficial]. The restriction $p^2 + q^2 \leq 1$ must hold to ensure $M$ is real and avoid evanescent waves [S1, unofficial].

2.  **Define Incident Wave:** The incident plane wave is $u_0(\mathbf{r}) = a_0 \exp(ik_m \mathbf{s}_0 \cdot \mathbf{r})$ [S1, unofficial].

3.  **Express Scattered Field (Born Approximation):** The scattered field $u_B(\mathbf{r})$ is the convolution of the Green's function, the sample inhomogeneity $f(\mathbf{r}')$, and the incident wave [S1, unofficial]:
    $$u_B(\mathbf{r}) = \iiint d^3 r' G(\mathbf{r} - \mathbf{r}') f(\mathbf{r}') u_0(\mathbf{r}')$$
    [S1, unofficial].

4.  **Substitute and Simplify:** Substitute the definitions into the Born approximation integral. The integral over $\mathbf{r}'$ is interpreted as the Fourier transform of $f(\mathbf{r})$, denoted $\hat{F}(\mathbf{k})$, shifted by $-k_m \mathbf{s}_0$ in Fourier space [S1, unofficial]. The unitary 3D Fourier transform is defined as:
    $$\hat{F}(\mathbf{k}) = \frac{1}{(2\pi)^{3/2}} \iiint d^3 r f(\mathbf{r}) \exp(-i\mathbf{k}\cdot\mathbf{r})$$
    [S1, unofficial].

5.  **Evaluate at Detector Plane:** Set the detector normal $\mathbf{n}_D = \mathbf{s}_0$, implying the detector is at a constant $z_D = l_D$ [S1, unofficial]. The field at the detector is:
    $$u_{B,\phi_0}(\mathbf{r}_D) = \frac{i\pi a_0 k_m}{(2\pi)^{3/2}} \iint dp dq \frac{1}{M} \hat{F}(k_m(\mathbf{s} - \mathbf{s}_0)) \exp(ik_m(px_D + qy_D + Ml_D))$$
    [S1, unofficial].

6.  **Compute 2D Fourier Transform of Detector Data:** Compute $\widehat{U}_{B,\phi_0}(\mathbf{k}_D)$, the 2D Fourier transform of $u_{B,\phi_0}(\mathbf{r}_D)$ with respect to $x_D, y_D$ [S1, unofficial]. This introduces a 2D Dirac delta function:
    $$\iint dx_D dy_D \exp(ix_D(k_m p - k_{Dx}) + iy_D(k_m q - k_{Dy})) = (2\pi)^2 \delta(k_m p - k_{Dx}, k_m q - k_{Dy})$$
    [S1, unofficial].

7.  **Evaluate Integral over $p, q$:** Use the delta function to evaluate the integrals over $p$ and $q$, setting $p = k_{Dx}/k_m$ and $q = k_{Dy}/k_m$ [S1, unofficial]. This yields the relationship:
    $$\hat{U}_{B,\phi_0}(\mathbf{k}_D) = \frac{i\pi a_0}{(2\pi)^{1/2}} \frac{\exp(ik_m M l_D)}{k_m M} \hat{F}(\mathbf{k}_D - k_m \mathbf{s}_0)$$
    where $M = \sqrt{1 - p^2 - q^2}$ is evaluated at $p = k_{Dx}/k_m$ and $q = k_{Dy}/k_m$ [S1, unofficial]. Note that $\hat{U}_{B,\phi_0}(\mathbf{k}_D)$ lies on a semi-spherical surface in Fourier space defined by $k_m^2 = k_{Dx}^2 + k_{Dy}^2 + k_{Dz}^2$ [S1, unofficial].

8.  **Reconstruct $\hat{F}$:** Solve for $\hat{F}(\mathbf{k}_D - k_m \mathbf{s}_0)$ to obtain the 3D backpropagation formula [S1, unofficial]:
    $$\hat{F}(\mathbf{k}_D - k_m \mathbf{s}_0) = -\sqrt{\frac{2}{\pi}} \frac{i M k_m}{a_0} \exp(-ik_m M l_D) \hat{U}_{B,\phi_0}(\mathbf{k}_D)$$
    [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def reconstruct_3d_born(detector_data, k_m, l_D, a_0, s_0, grid_shape):
    """
    Reconstructs the 3D Fourier transform of the sample inhomogeneity
    using the 3D Fourier Diffraction Theorem (Born Approximation).
    
    Parameters:
    detector_data: 2D array, u_{B,phi_0}(x_D, y_D)
    k_m: float, wave number of the medium
    l_D: float, distance to detector
    a_0: float, incident wave amplitude
    s_0: tuple (p_0, q_0, M_0), incident direction
    grid_shape: tuple (nz, ny, nx), shape of the output 3D Fourier grid
    
    Returns:
    F_hat: 3D array, reconstructed Fourier transform of the sample
    """
    # 1. Compute 2D FFT of the detector data
    U_hat = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(detector_data)))
    
    # 2. Define frequency coordinates for the detector plane
    Ny, Nx = detector_data.shape
    # Physical spacing in k-space depends on detector sampling; 
    # assuming normalized coordinates for algorithmic clarity [G].
    ky_det, kx_det = np.meshgrid(
        np.fft.fftshift(np.fft.fftfreq(Ny, d=1.0)),
        np.fft.fftshift(np.fft.fftfreq(Nx, d=1.0))
    )
    
    # 3. Define the 3D Fourier grid coordinates
    Nz, Ny_g, Nx_g = grid_shape
    kz_grid, ky_grid, kx_grid = np.meshgrid(
        np.fft.fftshift(np.fft.fftfreq(Nz, d=1.0/Nz)),
        np.fft.fftshift(np.fft.fftfreq(Ny_g, d=1.0/Ny_g)),
        np.fft.fftshift(np.fft.fftfreq(Nx_g, d=1.0/Nx_g))
    )
    
    # 4. Initialize output grid
    F_hat = np.zeros(grid_shape, dtype=np.complex128)
    
    # 5. Map detector FFT bins to 3D grid
    # The formula assigns U_hat(k_D) to F_hat(k_D - k_m * s_0)
    # We iterate over valid detector frequency points
    for i in range(Nx):
        for j in range(Ny):
            k_Dx = kx_det[i, j]
            k_Dy = ky_det[i, j]
            
            # Enforce p^2 + q^2 <= 1 to avoid evanescent waves [S1, unofficial]
            if k_Dx**2 + k_Dy**2 > k_m**2:
                continue
            
            # Calculate M for this point
            M = np.sqrt(1.0 - (k_Dx/k_m)**2 - (k_Dy/k_m)**2)
            
            # Calculate the complex reconstruction factor
            factor = -np.sqrt(2.0/np.pi) * (1j * M * k_m / a_0) * np.exp(-1j * k_m * M * l_D)
            
            # Get the value from the detector FFT
            U_val = U_hat[j, i]
            
            # Calculate the sample Fourier coordinate: k_sample = k_D - k_m * s_0
            k_Dz = np.sqrt(k_m**2 - k_Dx**2 - k_Dy**2)
            k_sample_x = k_Dx - k_m * s_0[0]
            k_sample_y = k_Dy - k_m * s_0[1]
            k_sample_z = k_Dz - k_m * s_0[2]
            
            # Map k_sample to grid indices (nearest neighbor assignment) [G]
            idx_x = int(np.round((k_sample_x - kx_grid.min()) / (kx_grid.max() - kx_grid.min()) * (Nx_g - 1)))
            idx_y = int(np.round((k_sample_y - ky_grid.min()) / (ky_grid.max() - ky_grid.min()) * (Ny_g - 1)))
            idx_z = int(np.round((k_sample_z - kz_grid.min()) / (kz_grid.max() - kz_grid.min()) * (Nz_g - 1)))
            
            # Clamp indices to grid bounds
            idx_x = np.clip(idx_x, 0, Nx_g - 1)
            idx_y = np.clip(idx_y, 0, Ny_g - 1)
            idx_z = np.clip(idx_z, 0, Nz_g - 1)
            
            # Assign to reconstruction grid
            F_hat[idx_z, idx_y, idx_x] += factor * U_val
            
    return F_hat
```

**Edge Cases and Pitfalls:**
*   **Evanescent Waves:** If $p^2 + q^2 > 1$, $M$ becomes imaginary, representing evanescent waves. The inversion process is complicated by these, so the restriction $p^2 + q^2 \leq 1$ must be enforced [S1, unofficial].
*   **Fourier Transform Convention:** Other authors (e.g., Devaney) may use non-unitary Fourier transforms, differing by a factor of $1/k_m^2$ due to different definitions of the data function $f(\mathbf{r})$ [S1, unofficial]. Ensure consistency with the unitary definition used in the derivation [S1, unofficial].
*   **Detector Coverage:** The algorithm requires $2\pi$ coverage (360 degrees) of incident angles for accurate reconstruction [S1, unofficial].

## Operating characteristics
*   **Complexity:** The method involves computing 2D FFTs of detector data and applying a complex phase factor for each angular projection. The complexity is dominated by the FFTs, $O(N^2 \log N)$ per projection, and the accumulation of results into the 3D Fourier grid [G].
*   **Memory:** Requires storing the 2D detector data for each angle and the 3D Fourier grid [G].
*   **Strengths:** Accounts for diffraction effects, providing better accuracy than straight-ray backprojection for objects with significant refractive index variations or when the wavelength is comparable to object features [S1, unofficial].
*   **Limitations:** Requires $360^\circ$ rotation coverage [S1, unofficial]. More complex than simple backprojection due to the phase factor depending on $l_D$ and $\mathbf{s}_0$ [S1, unofficial].
*   **When to use:** Suitable for diffraction tomography of 3D objects where diffraction effects are non-negligible [S1, unofficial].
*   **When not to use:** For objects that are effectively 2D (infinitely elongated cylinders), the 2D Fourier Diffraction Theorem is sufficient [S1, unofficial]. For very weak scatterers where diffraction is negligible, simple backprojection might be preferred for speed [G].

## Background
The 3D Fourier Diffraction Theorem is derived from the first Born approximation of the scattering of waves by a medium [S1, unofficial]. It extends the 2D Fourier Diffraction Theorem to three dimensions, recognizing that for objects with inhomogeneities along the third dimension, the Fourier transformed fields lie on spherical surfaces rather than circular arcs [S1, unofficial]. The derivation uses the double integral representation of the Green's function for the Helmholtz equation [S1, unofficial]. The method is used in diffraction tomography, particularly in applications like optical diffraction tomography (ODT) for biological imaging [S1, unofficial]. The specific derivation and notation are presented in [S1, unofficial].

## Sources
[S1] The Theory of Diffraction Tomography, https://doi.org/10.48550/arxiv.1507.00466, fetched 2026-10-29 (unofficial)

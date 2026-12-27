# Fourier Diffraction Theorem (2D)
Also called: Fourier Diffraction Theorem with Rytov, Rytov-based Fourier Diffraction Theorem, Two-Dimensional Backpropagation Algorithm

## Overview
The Fourier Diffraction Theorem (2D) relates the Fourier transform of the scattered field measured at a detector to the Fourier transform of the scattering potential of a 2D object, accounting for diffraction effects [S1, unofficial]. Unlike the Fourier Slice Theorem, which assumes straight-line projections, this theorem maps projection data to circular arcs in Fourier space, making it suitable for objects where diffraction is significant [S1, unofficial]. It serves as the theoretical foundation for the 2D backpropagation algorithm [S1, unofficial].

## How it works
**Inputs:**
*   $\hat{U}_{B,\phi_0}(k_{Dx})$: 1D Fourier transform of the scattered field (Born approximation) measured along the detector x-axis for a given illumination angle $\phi_0$ [S1, unofficial].
*   $a_0$: Amplitude of the incoming plane wave [S1, unofficial].
*   $k_m$: Wavenumber in the medium, $k_m = 2\pi n_m / \lambda$ [S1, unofficial].
*   $l_D$: Distance from the sample center to the detector plane [S1, unofficial].
*   $\phi_0$: Angular position of the sample and direction of the incoming plane wave [S1, unofficial].

**Outputs:**
*   $\hat{F}(\mathbf{k})$: 2D Fourier transform of the scattering potential $f(\mathbf{r})$ [S1, unofficial].

**Data Structures:**
*   The scattering potential is defined as $f(\mathbf{r}) = k_m^2 \left[ \left( \frac{n(\mathbf{r})}{n_m} \right)^2 - 1 \right]$ [S1, unofficial].
*   Position vectors are 2D: $\mathbf{r} = (x, z)$ [S1, unofficial].
*   The incident wave unit vector is $\mathbf{s}_0 = (-\sin \phi_0, \cos \phi_0)$ [S1, unofficial].
*   The scattered wave unit vector is $\mathbf{s} = (p, M)$, where $p = k_{Dx}/k_m$ and $M = \sqrt{1 - p^2}$ [S1, unofficial].

**Parameters:**
*   $k_{Dx}$: Spatial frequency along the detector x-axis [S1, unofficial].
*   Constraint: $|k_{Dx}| \leq k_m$ (or equivalently $p^2 \leq 1$) [S1, unofficial].

**Formulas:**
1.  **Calculate $M$:**
    $$ M = \sqrt{1 - \left(\frac{k_{Dx}}{k_m}\right)^2} $$
    [S1, unofficial]
2.  **Calculate the position in Fourier space $\mathbf{k}$:**
    The argument of $\hat{F}$ is $k_m(\mathbf{s} - \mathbf{s}_0)$ [S1, unofficial].
    $$ k_m \mathbf{s} = (k_{Dx} \cos \phi_0 - k_m M \sin \phi_0, \quad k_{Dx} \sin \phi_0 + k_m M \cos \phi_0) $$
    $$ \mathbf{k} = k_m \mathbf{s} - k_m \mathbf{s}_0 $$
    [S1, unofficial]
3.  **Compute $\hat{F}(\mathbf{k})$:**
    $$ \hat{F}(\mathbf{k}) = -\sqrt{\frac{2}{\pi}} \frac{i k_m}{a_0} M \hat{U}_{B,\phi_0}(k_{Dx}) \exp(-i k_m M l_D) $$
    [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reconstruct_2d_diffraction(scattered_fields, angles, k_m, a_0, l_D, grid_shape):
    # scattered_fields: array of shape (num_angles, num_detector_points)
    # angles: array of shape (num_angles,) containing phi_0 in radians
    # grid_shape: tuple (Nx, Nz) for the output Fourier grid
    # detector_frequencies: array of shape (num_detector_points,) containing k_Dx values
    F_grid = np.zeros(grid_shape, dtype=complex)
    
    for phi_0, field_data in zip(angles, scattered_fields):
        U_hat = np.fft.fft(field_data)
        for k_Dx, U_val in zip(detector_frequencies, U_hat):
            if abs(k_Dx) > k_m:
                continue
            M = np.sqrt(1.0 - (k_Dx / k_m)**2)
            
            s_x = (k_Dx * np.cos(phi_0) - k_m * M * np.sin(phi_0)) / k_m
            s_z = (k_Dx * np.sin(phi_0) + k_m * M * np.cos(phi_0)) / k_m
            s0_x = -np.sin(phi_0)
            s0_z = np.cos(phi_0)
            
            k_x = k_m * (s_x - s0_x)
            k_z = k_m * (s_z - s0_z)
            
            idx_x = int(round((k_x - k_x_min) / dk_x))
            idx_z = int(round((k_z - k_z_min) / dk_z))
            
            C = -np.sqrt(2.0 / np.pi) * (1j * k_m / a_0) * M * np.exp(-1j * k_m * M * l_D)
            F_grid[idx_x, idx_z] += C * U_val
            
    f_r = np.fft.ifft2(F_grid)
    return f_r
```
[S1, unofficial]

**Edge Cases and Pitfalls:**
*   **Boundary Condition:** If $|k_{Dx}| > k_m$, $M$ becomes imaginary [S1, unofficial]. The constraint $|k_{Dx}| \leq k_m$ ensures $M$ is real; frequencies outside this range are excluded from the reconstruction [S1, unofficial].
*   **Missing Angle Artifacts:** Uniaxial rotation (rotation about only one axis, e.g., y-axis) results in missing-angle artifacts [S1, unofficial]. The reciprocal volume in Fourier space takes the shape of a 'missing apple core' or horn torus, causing directional blurring along the axis of rotation [S1, unofficial].
*   **Magnitude Variation:** The magnitude of the shifted vector $\mathbf{k}'_D$ is not constant $k_m$ [S1, unofficial]. It is given by $|\mathbf{k}'_D| = 2k_m(1 - M)$, meaning the data points do not lie on a sphere of radius $k_m$ in the shifted coordinate system [S1, unofficial].
*   **Rytov Approximation:** The theorem is derived using the Rytov approximation [S1, unofficial]. Its validity depends on the gradient of the refractive index within the sample rather than the absolute phase change [S1, unofficial].

## Subtopics

### [3D Fourier Diffraction Theorem (Born Approximation)](24159-3d-fourier-diffraction-theorem-born-approximation.md)
The 3D Fourier Diffraction Theorem (Born Approximation) is a method for reconstructing the 3D Fourier transform of a sample's scattering potential, $\hat{F}(\mathbf{k})$, from scattered field measurements taken on a planar detector, while accounting for diffraction effects. Unlike the 2D Fourier Diffraction Theorem which maps data to circular arcs in Fourier space, this method places the Fourier-transformed scattered fields along spherical surfaces, making it suitable for objects with inhomogeneities along the third dimension. It serves as the theoretical foundation for the 3D backpropagation algorithm.

### [Fourier Diffraction Theorem based backpropagation](24160-fourier-diffraction-theorem-based-backpropagation.md)
The Fourier Diffraction Theorem based backpropagation algorithm solves the inverse scattering problem by reconstructing the scattering potential $f(\mathbf{r})$ directly from measured scattered field data $\hat{U}_B(\mathbf{k})$. It differs from standard filtered backprojection by accounting for diffraction effects, mapping data from circular arcs in Fourier space rather than straight lines, as described in [Fourier Diffraction Theorem (2D)](24143-fourier-diffraction-theorem-2d.md).

## Operating characteristics
*   **Time Complexity:** Dominated by the FFTs of the projection data and the final inverse FFT of the Fourier space volume [G]. For $N$ projections of size $M$, the complexity is $O(N M \log M + M^2 \log M)$ [G].
*   **Memory Complexity:** Requires storage for the 2D Fourier space grid of the scattering potential, $O(M^2)$ [G].
*   **Strengths:** Accounts for diffraction effects, providing better reconstruction quality for objects where the wavelength is not negligible compared to the object size, compared to standard FBP [S1, unofficial]. Converges to the Fourier Slice Theorem in the short wavelength limit ($\lambda \to 0$) [S1, unofficial].
*   **Limitations:** Subject to missing-angle artifacts if rotation is limited to a single axis (horn torus shape in Fourier space) [S1, unofficial]. Relies on the Rytov approximation, whose validity depends on the gradient of the refractive index within the sample rather than the absolute phase change [S1, unofficial].
*   **When to use:** When diffraction effects are significant and the Rytov approximation is valid (e.g., biological cells) [S1, unofficial].
*   **When not to use:** When the wavelength is very small compared to the object features (use Fourier Slice Theorem/standard FBP) or when scattering is too strong for the Rytov approximation [S1, unofficial].

## Background
The name Fourier diffraction theorem was introduced by Slaney and Kak in the 1980s [S1, unofficial]. The algorithm was described by Kak and Slaney and implemented in C in 1988 [S1, unofficial]. It is derived from the inhomogeneous wave equation using the Rytov approximation [S1, unofficial].

## Sources
[S1] The Theory of Diffraction Tomography, https://doi.org/10.48550/arxiv.1507.00466, fetched 2026-10-29 (unofficial)

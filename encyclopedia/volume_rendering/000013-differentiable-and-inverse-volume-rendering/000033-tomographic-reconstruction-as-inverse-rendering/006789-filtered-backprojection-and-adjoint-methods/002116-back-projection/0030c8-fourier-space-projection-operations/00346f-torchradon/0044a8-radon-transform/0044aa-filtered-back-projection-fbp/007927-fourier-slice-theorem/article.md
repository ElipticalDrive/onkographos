# Fourier Slice Theorem

Also called: Central Slice Theorem, FST, Théorème de Radon, Théorème de la Tranche Centrale

## Overview
The Fourier Slice Theorem (FST), also known as the Central Slice Theorem, states that the 1D Fourier transform of a projection of a 2D function at angle $\theta$ equals the values of the 2D Fourier transform of the original function along a line passing through the origin at the same angle $\theta$ in frequency space [S1, unofficial][S3, unofficial]. It solves the problem of linking projection data to the object's frequency domain representation, enabling efficient analytical reconstruction via the Fast Fourier Transform (FFT) rather than solving linear systems directly in the spatial domain [S1, unofficial][S2, unofficial]. Unlike algebraic or iterative discrete methods, this theorem operates in the frequency domain, providing the theoretical foundation for Filtered Back-Projection (FBP) [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A set of 1D projections $P_\theta(d)$ (or $R_\theta(\rho)$) of a 2D function $f(x,y)$ (or $f(x,z)$) acquired at various angles $\theta$ [S2, unofficial][S3, unofficial].
- Output: The reconstructed 2D function $f(x,y)$ (or $f(x,z)$) [S3, unofficial].

**Data Structures:**
- Projections: 1D arrays indexed by detector position $d$ (or $\rho$) and angle $\theta$ [S2, unofficial][S3, unofficial].
- Fourier Space: 2D complex arrays representing the frequency domain [G]. In continuous theory, the frequency domain is a plane; in discrete implementation, it is a grid [G]. Polar coordinates $(\nu, \theta)$ map to Cartesian coordinates $(\nu_x, \nu_y)$ via $\nu_x = \nu \cos \theta$ and $\nu_y = \nu \sin \theta$ [S1, unofficial].

**Numbered Steps:**
1. **Compute 1D Fourier Transforms:** For each projection angle $\theta$, compute the 1D Fourier transform of the projection data [S1, unofficial][S3, unofficial].
   - Using the unitary angular frequency definition [S2, unofficial]:
     $$ \hat{P}_{\phi_0}(k_{Dx}) = \frac{1}{\sqrt{2\pi}} \int dx_D p_{\phi_0}(x_D) \exp(-ik_{Dx}x_D) $$
   - Or using the standard spatial frequency definition [S1, unofficial][S3, unofficial]:
     $$ F_\theta(\nu) = \int_{-\infty}^{\infty} R_\theta(\rho) e^{-2i\pi\nu\rho} \, d\rho $$
2. **Map to 2D Fourier Space:** Place the computed 1D Fourier values into the 2D Fourier space of the object along the line corresponding to angle $\theta$ [S3, unofficial].
   - The core theorem states [S2, unofficial][S3, unofficial]:
     $$ \hat{F}_{\phi_0}(k_{Dx}, 0) = \frac{1}{\sqrt{2\pi}} \hat{P}_{\phi_0}(k_{Dx}) $$
     This implies that the 1D Fourier transform of the projection at angle $\phi_0$ equals the 2D Fourier transform of the object evaluated along the line passing through the origin at angle $\phi_0$ (specifically where the orthogonal frequency component is zero in the rotated frame) [S2, unofficial].
   - In Cartesian coordinates [S1, unofficial]:
     $$ \hat{P}_{\vec{t}}(\nu) = \hat{f}(\nu \cos \theta, \nu \sin \theta) $$
3. **Fill Cartesian Grid (Discrete Case):** Since projections provide data on radial lines in polar coordinates, but the 2D FFT operates on a Cartesian grid, interpolation is required to fill the 2D Fourier space from the polar samples [S3, unofficial].
4. **Inverse 2D Fourier Transform:** Apply the 2D inverse Fourier transform to the filled 2D Fourier space to recover the original function $f(x,y)$ [S3, unofficial].
   - The 2D Fourier transform of the image is defined as [S2, unofficial]:
     $$ \hat{F}(k_x, k_z) = \frac{1}{2\pi} \iint dx dz f(x, z) \exp(-i(k_x x + k_z z)) $$

**Formulas and Definitions:**
- **Projection Integral:** The projection $p_{\phi_0}(x_D)$ at angle $\phi_0$ is the integral of the object $f(x,z)$ along lines perpendicular to the detector [S2, unofficial]:
  $$ p_{\phi_0}(x_D) = \int dv f(x(v), z(v)) $$
  where $x_D = x \cos \phi_0 + z \sin \phi_0$ and $v = -x \sin \phi_0 + z \cos \phi_0$ [S2, unofficial].
- **2D Fourier Transform in Polar Coordinates:** To prove the theorem, the 2D Fourier transform is expressed in polar coordinates $(r, \phi)$ for the spatial domain and $(\nu, \psi)$ for the frequency domain [S3, unofficial]:
  $$ F^{2D}(\psi, \nu) = \int_{0}^{2\pi} \int_{-\infty}^{\infty} f(r \cos \phi, r \sin \phi) |r| e^{-2i\pi\nu r \cos(\phi-\psi)} \, dr \, d\phi $$
  where $X = \nu \cos \psi$ and $Y = \nu \sin \psi$ [S3, unofficial].
- **Theorem Equivalence:** Combining the 1D Fourier transform of the projection (Eq 1.4 in [S3, unofficial]) with the polar form of the 2D Fourier transform (Eq 1.7 in [S3, unofficial]) yields [S3, unofficial]:
  $$ F_\theta(\nu) = F^{2D}(\psi, \nu) \big|_{\psi=\theta} $$
  This equates the 1D Fourier transform of the projection to the 2D Fourier transform evaluated at polar angle $\psi=\theta$ [S3, unofficial].

**Parameters:**
- $\nu$: Spatial frequency variable in the Fourier domain [S1, unofficial].
- $\theta$ (or $\phi_0$): Projection angle [S1, unofficial][S2, unofficial].
- $k_{Dx}$: Angular spatial frequency variable for the detector data [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Discretization:** The theorem is exact in the continuous domain [S3, unofficial]. Discrete implementations require mapping polar samples to a Cartesian grid, which introduces discretization errors due to finite projections and pixel counts [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def fourier_slice_theorem_reconstruction(projections, angles, image_shape):
    """
    Reconstruct a 2D image from projections using the Fourier Slice Theorem.
    
    Args:
        projections: ndarray of shape (num_angles, num_detectors). 
                     Each row is a projection at the corresponding angle.
        angles: ndarray of shape (num_angles,) containing angles in radians.
        image_shape: tuple (height, width) of the output image.
        
    Returns:
        ndarray of shape (height, width) representing the reconstructed image.
    """
    num_angles, num_detectors = projections.shape
    height, width = image_shape
    
    # Initialize 2D Fourier space
    F_2D = np.zeros((height, width), dtype=np.complex128)
    
    # Frequency grids (cycles per pixel/sample, normalized)
    y_freq = np.fft.fftfreq(height)
    x_freq = np.fft.fftfreq(width)
    Y_freq, X_freq = np.meshgrid(y_freq, x_freq)
    
    # Calculate radial frequency and angle for each pixel in Fourier space
    nu = np.sqrt(X_freq**2 + Y_freq**2)
    psi = np.arctan2(Y_freq, X_freq)
    
    # 1D frequency bins (cycles per sample, normalized)
    freq_bins = np.fft.fftfreq(num_detectors)
    
    # For each projection angle, compute 1D FFT and map to 2D Fourier space
    for i, theta in enumerate(angles):
        # 1. Compute 1D Fourier Transform of the projection
        proj_fft = np.fft.fft(projections[i, :])
        
        # 2. Map to 2D Fourier Space via interpolation
        # Normalize theta to [-pi, pi] for comparison with psi
        theta_norm = theta % (2 * np.pi)
        if theta_norm > np.pi:
            theta_norm -= 2 * np.pi
            
        # Angular tolerance based on angular resolution
        tol = np.pi / num_angles
        
        # Mask pixels whose angle matches theta within tolerance
        angle_diff = np.abs(psi - theta_norm)
        angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
        mask = angle_diff < tol
        
        nu_masked = nu[mask]
        # Map radial frequencies to 1D FFT indices
        indices = np.searchsorted(freq_bins, nu_masked, side='left')
        indices = np.clip(indices, 0, num_detectors - 1)
        
        # Assign values (nearest-neighbor interpolation)
        F_2D[mask] = proj_fft[indices]
        
    # 3. Apply Inverse 2D Fourier Transform
    reconstructed_image = np.fft.ifft2(F_2D)
    
    # Return the real part (imaginary part should be near zero for real input)
    return np.real(reconstructed_image)
```

## Subtopics

### [Fourier Diffraction Theorem (2D)](24143-fourier-diffraction-theorem-2d.md)
The Fourier Diffraction Theorem (2D) relates the Fourier transform of the scattered field measured at a detector to the Fourier transform of the scattering potential of a 2D object, accounting for diffraction effects. Unlike the Fourier Slice Theorem, which assumes straight-line projections, this theorem maps projection data to circular arcs in Fourier space, making it suitable for objects where diffraction is significant. It serves as the theoretical foundation for the 2D backpropagation algorithm.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Efficient for large datasets due to the speed of FFT. Discrete implementations require mapping polar samples to a Cartesian grid [S3, unofficial].
- **Strengths:** Analytical solution, fast, well-understood, good for high-quality data with many projections [S1, unofficial].
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
The Fourier Slice Theorem was demonstrated by the Austrian mathematician Johann Radon in 1917 [S1, unofficial]. It provides an essential link between projection data and the pixel values of the slice to be reconstructed [S1, unofficial]. In the 1980s, 2D reconstruction methods were generally classified into analytical methods and algebraic methods [S1, unofficial]. The theorem is the central theorem in classical tomography and allows efficient reconstructions by means of the fast Fourier transform [S2, unofficial]. It is widely used in tomographic reconstruction [S1, unofficial].

## Sources
[S1] Élaboration d'une méthode tomographique de reconstruction 3D en vélocimétrie par image de particules basée sur les processus ponctuels marqués, https://hal.science/tel-01292656v3, fetched 2026-10-26 (unofficial)
[S2] The Theory of Diffraction Tomography, https://doi.org/10.48550/arxiv.1507.00466, fetched 2026-10-29 (unofficial)
[S3] Précision et qualité en reconstruction tomographique : algorithmes et applications, https://doi.org/10.70675/d2bc4875z6a5az46afz9289z2fe16b3a43f3, fetched 2026-10-30 (unofficial)

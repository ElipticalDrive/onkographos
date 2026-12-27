# Aberration and Vision Correction via Zernike Polynomials

Also called: Zernike Wavefront Shaping, Zernike-based Aberration Correction

## Overview
This method pre-compensates for optical aberrations in display hardware and vision deficiencies in the viewer by shaping the wavefront for each object point using Zernike polynomials [S1]. It provides a precise, spatially variant lens function for every point, allowing for the correction of higher-order aberrations (astigmatism, coma) in addition to simple focus [S1].

## How it works
**Inputs:**
*   Object point position $\vec{o}$ in 3D space [S1].
*   Measured Zernike coefficients $a_{jo}$ for the object point, obtained via user calibration [S1].
*   Polar coordinates $(\rho, \theta)$ relative to the center of the sub-hologram for each pixel [S1].

**Outputs:**
*   Complex phase function $f_z(\rho, \theta)_o$ to be encoded into the hologram for object point $\vec{o}$ [S1].

**Data Structures:**
*   Coefficients array: $A = [a_{3o}, a_{4o}, a_{5o}, a_{6o}, a_{7o}]$ (and potentially higher orders) [S1].
*   Polar grid: $\rho \in [0, 1]$, $\theta \in [0, 2\pi)$ [S1].

**Formulas:**
The total phase $\Phi(\rho, \theta)_o$ is the sum of an object-specific phase $\phi_o$ and the Zernike polynomial contributions [S1]:
$$ f_z(\rho, \theta)_o = e^{i(\phi_o + \sum_j Z_j(\rho, \theta)_o)} $$

The Zernike polynomials $Z_j$ used for standard aberration correction are defined as [S1]:

1.  **Focus (Defocus):**
    $$ Z_3(\rho, \theta)_o = a_{3o} \frac{(2\rho^2 - 1)^2}{2} $$
2.  **Vertical Astigmatism:**
    $$ Z_4(\rho, \theta)_o = a_{4o} \frac{(\rho \cos^2\theta)^2}{2} $$
3.  **Oblique Astigmatism:**
    $$ Z_5(\rho, \theta)_o = a_{5o} \frac{(\rho \sin^2\theta)^2}{2} $$
4.  **Horizontal Coma:**
    $$ Z_6(\rho, \theta)_o = a_{6o} \frac{((3\rho^2 - 2)\rho \cos\theta)^2}{2} $$
5.  **Vertical Coma:**
    $$ Z_7(\rho, \theta)_o = a_{7o} \frac{((3\rho^2 - 2)\rho \sin\theta)^2}{2} $$

**Parameters:**
*   $a_{jo}$: Measured Zernike coefficients for the $j$-th mode at object point $\vec{o}$ [S1].
*   $\rho, \theta$: Normalized polar radius and angle within the sub-hologram aperture [S1].

**Steps:**
1.  **Calibrate Coefficients:** Present a single object point $\vec{o}$ to the user, represented in the hologram as $f_z(\rho, \theta)_o$ [S1]. The user adjusts coefficients $a_{jo}$ until the most tightly focused spot is seen [S1].
2.  **Interpolate:** Repeat the calibration for a sparse set of object points $\vec{o}$ [S1]. For the millions of remaining points, interpolate $a_{jo}$ assuming aberrations vary smoothly [S1].
3.  **Adjust Focus:** Modify $a_{3o}$ from its measured value according to the focal depth of the imagery [S1].
4.  **Compute Object Phase:** Calculate $\phi_o$ to ensure consistent phase at the hologram plane, correcting for widely varying object phase [S1]:
    $$ \phi_o = -\frac{2\pi}{\lambda} (k_p \|\vec{o}\| - \vec{l} \cdot \vec{k} + k_p \|\vec{o} - \vec{o}\|) $$
    The intent is to correct for the path difference relative to the sub-hologram center $\vec{p}_c^o$ [S1].
5.  **Evaluate Zernike Terms:** For each pixel in the sub-hologram, compute $Z_3$ through $Z_7$ using the current $\rho, \theta$ and the interpolated/measured $a_{jo}$ [S1].
6.  **Construct Wavefront:** Sum the phases and exponentiate to get the complex field $f_z(\rho, \theta)_o$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_zernike_wavefront(polar_radius, polar_angle, coeffs, object_phase):
    """
    Computes the Zernike wavefront for a single object point.
    
    Args:
        polar_radius (float): rho, normalized [0, 1].
        polar_angle (float): theta, in radians.
        coeffs (dict): Dictionary with keys 'a3', 'a4', 'a5', 'a6', 'a7'.
        object_phase (float): phi_o, the base object phase correction.
        
    Returns:
        complex: The complex wavefront value e^(i * total_phase).
    """
    a3 = coeffs['a3']
    a4 = coeffs['a4']
    a5 = coeffs['a5']
    a6 = coeffs['a6']
    a7 = coeffs['a7']
    
    cos_t = math.cos(polar_angle)
    sin_t = math.sin(polar_angle)
    r2 = polar_radius ** 2
    
    # Z3: Focus
    z3 = a3 * ((2 * r2 - 1) ** 2) / 2
    
    # Z4: Vertical Astigmatism
    z4 = a4 * ((polar_radius * cos_t ** 2) ** 2) / 2
    
    # Z5: Oblique Astigmatism
    z5 = a5 * ((polar_radius * sin_t ** 2) ** 2) / 2
    
    # Z6: Horizontal Coma
    z6 = a6 * (((3 * r2 - 2) * polar_radius * cos_t) ** 2) / 2
    
    # Z7: Vertical Coma
    z7 = a7 * (((3 * r2 - 2) * polar_radius * sin_t) ** 2) / 2
    
    # Sum phases
    total_phase = object_phase + z3 + z4 + z5 + z6 + z7
    
    # Return complex exponential
    return complex(math.cos(total_phase), math.sin(total_phase))
```

**Edge Cases and Pitfalls:**
*   **Measurement Cost:** It is impractical to measure $f_z$ for all millions of object points [S1].
*   **Depth Variation:** The focus coefficient $a_{3o}$ must be adjusted according to the focal depth of the imagery; using a single depth coefficient for all depths leads to poor results [S1].
*   **Phase Consistency:** Without the object phase correction $\phi_o$, widely varying depths produce poor holographic results due to inconsistent phase at the hologram plane [S1].
*   **SLM Angular Steering:** Aberration correction is limited by the angular steering capability of the Spatial Light Modulator (SLM) [S1].

## Subtopics

### [Frequency-domain aberration correction](24403-frequency-domain-aberration-correction.md)
This method corrects optical aberrations in holographic displays by computing a corrected amplitude transfer function in the frequency domain, using Zernike polynomials to model system aberrations. It differs from spatial-domain corrections by operating on the Fourier transform of the point spread function (PSF), allowing for efficient filtering of occlusion-processed layers, though it is limited to spatially invariant aberrations or requires spatial-domain fallback for strong spatially varying effects.

### User Calibration Procedure
A procedure to obtain Zernike coefficients $a_{jo}$ for the lens phase function $f_z$ by user feedback, treating display and eye optics as a black box [S1]. The display presents a single object point $\vec{o}$, represented in the hologram as $f_z(\rho, \theta)_o$ [S1]. The user adjusts coefficients $a_{jo}$ until the most tightly focused spot is seen [S1]. This process is repeated for additional object points $\vec{o}$ [S1]. It is impractical to measure $f_z$ for all object points (millions); coefficients are measured for a subset and interpolated, assuming smooth variation [S1].

### Dynamic Zernike Kernel Computation
A technique to compute nearfield-to-farfield transformation kernels dynamically on the GPU during propagation, avoiding the memory cost of caching precomputed kernels for large numbers of spots (e.g., $O(10^4)$ spots) [S2, unofficial]. Each GPU parallel thread locally computes the desired Zernike basis for a specific pixel $(x, y)$ of the megapixel nearfield [S2, unofficial]. The basis is computed in register memory and amortized over many farfield spots, making it faster than loading cached data onto the GPU [S2, unofficial]. Caching kernel data for $O(10^4)$ spots with 32-bit precision on a megapixel SLM requires ~40 GB of memory, which is prohibitive for commonplace GPUs [S2, unofficial]. The method uses an $N \times D$ matrix $w_d$ where each row corresponds to a spot's position in aberration space, encoded as a $D$-dimensional vector [S2, unofficial]. $D$ is the dimensionality of the aberration-space vectors, and $N$ is the number of target farfield spots [S2, unofficial].

## Operating characteristics
*   **Complexity:** The spatial-domain method requires evaluating Zernike polynomials for every pixel of every object point's sub-hologram [S1]. The dynamic kernel method reduces memory bandwidth pressure by computing kernels in register, but adds computational load per pixel [S2, unofficial].
*   **Memory:** Static caching of kernels for many spots requires prohibitive memory (~40 GB for $10^4$ spots on a megapixel SLM) [S2, unofficial]. Dynamic computation avoids this [S2, unofficial].
*   **Measured Performance:** Tested on NVIDIA GeForce GTX 1070 Ti GPUs [S2, unofficial].
*   **Strengths:** Offers practically unlimited degrees of freedom for spatially variant correction; can correct higher-order aberrations (astigmatism, coma) [S1]. User calibration treats the system as a black box, requiring no detailed optical model [S1].
*   **Limitations:** Limited by SLM angular steering capability [S1]. Requires user interaction for calibration [S1]. Interpolation errors may occur if aberrations vary rapidly [S1].

## Background
Originating from the work on Holographic Near-Eye Displays for Virtual and Augmented Reality [S1], this method leverages the ability of Fresnel holograms to arbitrarily shape wavefronts [S1]. It was developed to address optical aberrations in display hardware and vision deficiencies in viewers, providing a spatially variant correction mechanism [S1]. The dynamic computation aspect was later introduced to handle large-scale holographic generation on commodity GPUs [S2, unofficial].

## Sources
[S1] Holographic near-eye displays for virtual and augmented reality, https://doi.org/10.1145/3072959.3073624, fetched 2026-10-30
[S2] Full-volume aberration-space holography, https://arxiv.org/abs/2505.08777v1, fetched 2026-10-26 (unofficial)

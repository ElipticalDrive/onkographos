# Shannon Sampling and Aliasing Condition

Also called: No-aliasing pixel period constraint, Nyquist limit for holographic SLM

## Overview
This method defines the maximum allowable pixel period for a Spatial Light Modulator (SLM) to ensure that the reconstructed optical field can be recovered without aliasing artifacts. It solves the problem of determining the sampling density required to separate overlapping spectral replicas in the Fourier domain of the hologram. It sets itself apart from standard 1D Nyquist criteria by explicitly linking the spatial sampling limit to the angular bandwidth of the propagating light, which is determined by the observer's viewing range and rotation [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $\lambda$: Wavelength of light [S1].
    *   $k_{x\max}, k_{y\max}$: Maximum spatial frequencies (radians/unit length) along the $x$ and $y$ directions, defining the rectangular frequency band around the origin [S1].
    *   $\theta_{\max}$: Maximum viewing angle (half-angle of the cone of light) [S1].
    *   $\theta_R$: Maximum rotation angle of the observer relative to the reconstruction [S1].
*   **Outputs:**
    *   $\Delta p_x, \Delta p_y$: Maximum allowable pixel periods (sampling intervals) along $x$ and $y$ [S1].

**Data Structures:**
No complex data structures are required; the method relies on scalar parameters and simple arithmetic.

**Steps:**
1.  **Determine Spectral Replication Spacing:** The spectrum of the pixelated function $g_p(x, y)$, denoted $G_p(k_x, k_y)$, consists of replicas centered at intervals of $2\pi/\Delta p_x$ and $2\pi/\Delta p_y$ along the $k_x$ and $k_y$ axes, respectively [S1].
2.  **Apply No-Aliasing Condition:** To prevent overlapping of these replicas, the separation between centers must exceed the width of the signal's bandwidth. The condition is satisfied if:
    $$ \Delta p_x \leq \frac{2\pi}{2k_{x\max}} \quad \text{and} \quad \Delta p_y \leq \frac{2\pi}{2k_{y\max}} $$
    [S1]
3.  **Determine Exact Shannon Recovery Limit:** If the pixelated function has infinite extent and recovery is performed via ideal low-pass filtering, the maximum pixel periods correspond to the Nyquist frequencies:
    $$ \Delta p_x = \frac{\pi}{k_{x\max}} \quad \text{and} \quad \Delta p_y = \frac{\pi}{k_{y\max}} $$
    [S1]
4.  **Relate to Viewing Angle (Static Observer):** For a holographic display where the angular distribution of light is constrained by a maximum viewing angle $\theta_{\max}$, the pixel period is derived from the diffraction limit:
    $$ \Delta_p = \frac{\lambda}{2\sin(\theta_{\max})} $$
    [S1]
5.  **Relate to Viewing Angle (Moving/Rotating Observer):** If the observer can move and rotate, the effective bandwidth increases. The required diffraction angle becomes $\theta_R + \theta_{\max}$, where $\theta_R$ is the maximum rotation angle. The pixel period is:
    $$ \Delta_p = \frac{\lambda}{2\sin(\theta_R + \theta_{\max})} $$
    [S1]

**Parameters and Typical Values:**
*   $\lambda = 633$ nm (He-Ne laser) [S1].
*   $\theta_{\max} = 1.5^\circ$ [S1].
*   $\theta_R = 15^\circ$ [S1].
*   Resulting $\Delta_p \approx 12 \mu\text{m}$ for static observer at 1 m distance [S1].
*   Resulting $\Delta_p \approx 1.1 \mu\text{m}$ for rotating observer ($\theta_R + \theta_{\max} = 16.5^\circ$) [S1].

**Edge Cases and Pitfalls:**
*   **Recovery Method:** Shannon recovery assumes ideal low-pass filtering. Other recovery techniques may allow different sampling constraints, but the derived limits guarantee separation of spectral replicas [S1].
*   **Infinite Extent Assumption:** The exact Nyquist limit $\pi/k_{\max}$ assumes an infinite SLM extent. Finite apertures introduce edge effects not covered by this simple formula [S1].
*   **Precision:** For small angles, $\sin(\theta) \approx \theta$. Ensure radians are used in trigonometric calculations if deriving from $k_{\max}$ directly, though the angle formula uses degrees in the example [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_max_pixel_period(wavelength_nm, theta_max_deg, theta_r_deg=0.0):
    """
    Calculate the maximum allowable pixel period for a holographic SLM
    to avoid aliasing, based on the observer's viewing and rotation angles.
    
    Args:
        wavelength_nm (float): Wavelength of light in nanometers.
        theta_max_deg (float): Maximum viewing half-angle in degrees.
        theta_r_deg (float): Maximum observer rotation angle in degrees.
        
    Returns:
        float: Maximum pixel period in nanometers.
    """
    # Convert angles to radians
    theta_max_rad = math.radians(theta_max_deg)
    theta_r_rad = math.radians(theta_r_deg)
    
    # Effective diffraction angle for moving/rotating observer
    # If observer is static, theta_r is 0
    effective_angle_rad = theta_max_rad + theta_r_rad
    
    # Calculate pixel period: Delta_p = lambda / [2 * sin(theta)]
    # Note: Source uses lambda / [2 * sin(theta_max)] for static
    # and lambda / [2 * sin(theta_R + theta_max)] for rotating
    wavelength_m = wavelength_nm * 1e-9
    delta_p_m = wavelength_m / (2 * math.sin(effective_angle_rad))
    
    # Return in nanometers for consistency with source examples
    return delta_p_m * 1e9

def calculate_nyquist_limit_from_spatial_freq(k_max_rad_per_unit):
    """
    Calculate the maximum pixel period for exact Shannon recovery
    given the maximum spatial frequency.
    
    Args:
        k_max_rad_per_unit (float): Maximum spatial frequency in radians/unit length.
        
    Returns:
        float: Maximum pixel period in the same length units as k_max denominator.
    """
    # Delta_p = pi / k_max
    return math.pi / k_max_rad_per_unit
```

## Subtopics

### [Lenticular Sampling Lattice Analysis](24219-lenticular-sampling-lattice-analysis.md)
Lenticular Sampling Lattice Analysis is a method for determining the aliasing conditions in autostereoscopic lenticular displays by modeling the subpixel distribution as a discrete lattice in $\mathbb{R}^N$. It solves the problem of identifying the maximum resolvable frequency for individual views by comparing the Nyquist frequency rectangle of the orthogonal view grid against the Voronoi cell of the reciprocal lattice. It sets itself apart from standard 1D Shannon sampling by accounting for the 2D periodicity and non-orthogonal basis vectors inherent in the physical arrangement of subpixels refracted to a single angular view.

## Operating characteristics
*   **Time Complexity:** $O(1)$ for the calculation of the pixel period given the parameters.
*   **Memory Complexity:** $O(1)$.
*   **Strengths:** Provides a rigorous theoretical bound for alias-free reconstruction in holographic displays. Directly links hardware constraints (pixel pitch) to user experience parameters (viewing angle, rotation).
*   **Limitations:** Assumes ideal low-pass filtering for recovery. Does not account for finite aperture effects or non-ideal SLM characteristics. For moving observers, the required pixel density increases significantly (e.g., from $12 \mu\text{m}$ to $1.1 \mu\text{m}$), demanding high-resolution displays and large data sizes (e.g., >727,000 pixels per axis for 0.8 m hologram) [S1].
*   **When to use:** When designing the SLM resolution for a holographic display system to ensure alias-free reconstruction for a specified viewing volume.
*   **When not to use:** When using non-standard recovery methods that do not rely on spectral separation, or when the display geometry is not planar/SLM-based in a way that maps directly to these angular constraints.

## Background
The method originates from the analysis of digital holographic three-dimensional video displays. It is based on the principle that sampling must be dense enough to separate overlapping replicas in the Fourier domain of the pixelated hologram function. The specific application to holographic displays and the derivation of pixel period from viewing angles were detailed by researchers analyzing the optical propagation from SLMs [S1].

## Sources
[S1] Digital Holographic Three-Dimensional Video Displays, https://doi.org/10.1109/jproc.2010.2098430, fetched 2026-10-26

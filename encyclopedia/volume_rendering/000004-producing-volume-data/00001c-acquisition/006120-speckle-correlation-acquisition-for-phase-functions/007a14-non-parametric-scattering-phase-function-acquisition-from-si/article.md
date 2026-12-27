# Non-parametric scattering phase function acquisition from single image

Also called: Flux derivative method, Non-parametric phase function acquisition from single image, Single-shot phase function measurement

## Overview
This method acquires the non-parametric scattering phase function $p(u)$ of a real participating medium from a single captured image of scattered light [S1]. It solves the problem of measuring phase functions without requiring ground-truth single-scattering references or complex goniometric setups, by exploiting the mathematical relationship that the radial derivative of the circularly integrated flux is proportional to the phase function [S1]. It differs from [Speckle Correlation Acquisition for Phase Functions](18309-speckle-correlation-acquisition-for-phase-functions.md) by relying on direct flux integration and differentiation rather than speckle correlation statistics, and from [Signal-to-Noise Ratio (SNR) Analysis for Covariance Estimation](21065-signal-to-noise-ratio-snr-analysis-for-covariance-estimation.md) by focusing on deterministic geometric optics derivation rather than statistical noise modeling [G].

## How it works

### Inputs and Outputs
**Inputs:**
*   A single 2D image of the scattering field $\Psi_1$ captured from a participating medium illuminated by a narrow, perpendicular incident beam [S1].
*   The depth of the medium $z$ [S1].
*   The extinction coefficient $\sigma_t$ and scattering coefficient $\sigma_s$ (or albedo, if absorption is negligible) [S1].

**Outputs:**
*   A non-parametric, axially symmetric scattering phase function $p(u)$, where $u$ is the scattering angle argument [S1].

### Data Structures
The primary data structure is a 2D image array representing the scattering field $\Psi_1(r, \theta)$ in polar coordinates, or a Cartesian image that is converted to polar coordinates during processing [S1].
*   **Scattering Field Image:** A 2D array where each pixel value represents the intensity of scattered light at a specific radial distance $r$ and angle $\theta$ from the incident axis [S1].
*   **Circularly Integrated Flux Array:** A 1D array $\Phi_1(r)$ containing the integrated flux values for each radius $r$ [S1].

### Numbered Steps

1.  **Setup:** Place a diffusing screen (integrator) at the boundary of the medium opposite the light source [S1]. Place a camera on the incident ray axis, looking through the screen to capture the scattered light distribution [S1]. Ensure the medium is optically thin to satisfy single-scattering dominance [S1].
2.  **Capture:** Acquire the scattering field image $\Psi_1$ [S1]. The image represents the flux distribution $\Psi_1(z, \mathbf{r})$ on the integrator plane [S1].
3.  **Coordinate Transformation:** Express the captured scattering field in polar coordinates $\Psi_1(r, \theta)$ centered on the incident axis [S1]. The radial distance $r$ corresponds to the distance from the axis on the integrator plane [S1].
4.  **Circular Integration:** For each radius $r$, calculate the circularly integrated flux $\Phi_1(z, r)$ by integrating the scattering field $\Psi_1$ over the circle of radius $r$ [S1]. This removes the $1/|\mathbf{r}|$ singularity present in the raw flux [S1].
    $$ \Phi_1(z, r) = \oint_{|\mathbf{r}|=r} |\mathbf{r}| \Psi_1(z, \mathbf{r}) d\mathbf{r} $$
    In discrete implementation, this is the sum of pixel intensities along the circle of radius $r$, weighted by the arc length element [S1].
5.  **Differentiation:** Compute the derivative of $\Phi_1$ with respect to the radial distance $r$ [S1].
    $$ \frac{\partial \Phi_1}{\partial r} $$
6.  **Scaling:** Scale the derivative to obtain the phase function $p(u)$ [S1]. The derivative is proportional to the phase function evaluated at the scattering angle $u = r/z$ [S1]. The proportionality constant is derived from the physical parameters [S1].
    $$ p\left(\frac{r}{z}\right) = -\frac{2z}{\sigma_s} e^{\sigma_t z} \frac{\partial \Phi_1}{\partial r} $$
    Normalize the resulting phase function such that $\int_{\Omega} p(u) d\Omega = 4\pi$ [S1].

### Formulas

**Direct Light:**
The direct light $I_0$ measured at position $r$, depth $z$, in direction $s$ is modeled as:
$$ I_0(z, r, s) = \delta(r)\delta(s)e^{-\sigma_t z} $$
where $\delta()$ is the Dirac delta function. $I_0 \neq 0$ only where $r = \mathbf{0}$ and $s = \mathbf{0}$ [S1].

**Viewing Ray Parameterization:**
For a viewing ray, the position is parameterized by $t$:
$$ z_v(t) = z - t(\hat{z} \cdot \hat{s}) \simeq z - t $$
$$ r_v(t) = r - ts $$
This approximation holds because the scattering is predominantly forward, so $\hat{s} \cdot \hat{z} = \cos \theta \approx 1$ [S1].

**Single Scattering Field:**
The single scattering field $I_1$ is:
$$ I_1(z, \mathbf{r}, \mathbf{s}) = \frac{\sigma_s}{4\pi} e^{-\sigma_t z} \int_0^z \delta(\mathbf{r} - \mathbf{t}\mathbf{s}) p(|\mathbf{s}|) d\mathbf{t} $$
Derived from the general single-scattering integral:
$$ I_1(z, \mathbf{r}, \mathbf{s}) = \frac{\sigma_s}{4\pi} \int_0^z e^{-\sigma_t t} \int_{\Omega} I_0(z_v(t), \mathbf{r}_v(t), \mathbf{s}') p(|\mathbf{s} - \mathbf{s}'|) d\mathbf{s}' dt $$
where $\Omega$ is the unit sphere [S1].

**Phase Function Normalization:**
$$ \int_{\Omega} p(|\mathbf{s} - \mathbf{s}'|) d\mathbf{s} = 4\pi $$

**Total Flux through Integrator:**
The total flux $\Psi_1$ through the diffusing screen (integrator) is obtained by integrating $I_1$ over the direction $\mathbf{s}$:
$$ \Psi_1(z, \mathbf{r}) = \frac{\sigma_s}{4\pi} \frac{1}{|\mathbf{r}|} e^{-\sigma_t z} \int_{|\mathbf{r}|/z}^{\infty} p(u') du' $$
where $u = 1/t$ and $u' = |\mathbf{r}|u$ [S1]. The flux depends on the distance from the axis $|\mathbf{r}|$ and is constant on a circle $|\mathbf{r}| = \text{constant}$ [S1].

**Circularly Integrated Flux:**
To remove the $1/|\mathbf{r}|$ singularity, $\Psi_1$ is integrated over the circle:
$$ \Phi_1(z, |\mathbf{r}|) = \oint_{|\mathbf{r}|} |\mathbf{r}| \Psi_1(z, \mathbf{r}) d\mathbf{r} = \frac{\sigma_t}{2} e^{-\sigma_t z} \int_{|\mathbf{r}|/z}^{\infty} p(u') du' $$
The source explicitly provides this form in Eq. (7) [S1].

**Phase Function Acquisition:**
Taking the derivative of $\Phi_1$ with respect to $|\mathbf{r}|$:
$$ \frac{\partial \Phi_1}{\partial r} = -\frac{\sigma_s}{2z} e^{-\sigma_t z} p\left(\frac{|\mathbf{r}|}{z}\right) $$
Here, $|\mathbf{r}|/z$ represents the scattering angle argument for the phase function $p$ [S1]. Note that the source uses $\sigma_s$ in the final derivative equation, which aligns with the optically thin assumption where $\sigma_s \approx \sigma_t$ [S1].

### Parameters
*   **Medium Depth ($z$):** 200 mm in simulation; 50 mm in experiments [S1].
*   **Extinction Coefficient ($\sigma_t$):** $1.9 \times 10^{-2} \text{ mm}^{-1}$ in simulation [S1].
*   **Pinhole Size:** 0.4 mm diameter, used to create a narrow incident beam [S1].
*   **Assumptions:**
    *   Optically thin medium (single scattering dominant) [S1].
    *   Forward scattering ($\theta$ is small, $\cos \theta \approx 1$) [S1].
    *   Axially symmetric phase function [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def acquire_phase_function(scattering_image, depth_z, sigma_s, sigma_t):
    """
    Acquires the non-parametric scattering phase function from a single scattering image.
    [S1]
    """
    # 1. Express scattering field in polar coordinates centered on the incident axis [S1]
    height, width = len(scattering_image), len(scattering_image[0])
    center_y, center_x = height / 2.0, width / 2.0
    
    # Precompute radial distances for each pixel
    r_grid = [[math.sqrt((x - center_x)**2 + (y - center_y)**2) for x in range(width)] for y in range(height)]
    
    # 2. Calculate Circularly Integrated Flux Phi_1(r) [S1]
    max_r = max(max(row) for row in r_grid)
    num_bins = int(max_r)
    r_bins = list(range(num_bins + 1))
    r_centers = [(r_bins[i] + r_bins[i+1]) / 2.0 for i in range(num_bins)]
    
    # Initialize Phi_1 array
    phi_1 = [0.0] * num_bins
    
    # Bin scattering field values by radius and sum intensities (approximates line integral)
    for y in range(height):
        for x in range(width):
            r_val = r_grid[y][x]
            bin_idx = int(r_val)
            if bin_idx < num_bins:
                phi_1[bin_idx] += scattering_image[y][x]
                
    # 3. Compute Derivative dPhi_1 / dr [S1]
    dr = r_bins[1] - r_bins[0]
    dphi_1_dr = [0.0] * num_bins
    for i in range(num_bins):
        if i == 0:
            dphi_1_dr[i] = (phi_1[1] - phi_1[0]) / dr
        elif i == num_bins - 1:
            dphi_1_dr[i] = (phi_1[i] - phi_1[i-1]) / dr
        else:
            dphi_1_dr[i] = (phi_1[i+1] - phi_1[i-1]) / (2.0 * dr)
            
    # 4. Scale to obtain Phase Function p(u) [S1]
    # p(r/z) = - (2z / sigma_s) * exp(sigma_t * z) * dPhi_1 / dr
    scaling_factor = - (2.0 * depth_z / sigma_s) * math.exp(sigma_t * depth_z)
    phase_function = [scaling_factor * val for val in dphi_1_dr]
    u = [r_centers[i] / depth_z for i in range(num_bins)]
    
    # 5. Normalize Phase Function [S1]
    # Scale so that the integral over the sphere approximates 4pi
    # For small angles, integral ~ 2 * pi * sum(p(u) * u * du)
    integral_p = sum(phase_function[i] * u[i] * (u[i+1] - u[i] if i < num_bins-1 else u[i] - u[i-1]) for i in range(num_bins))
    target_integral = 2.0 * math.pi
    if integral_p > 0:
        phase_function = [val * (target_integral / integral_p) for val in phase_function]
        
    return phase_function, u
```

### Edge Cases and Pitfalls
*   **Back-scattering:** The method fails for back-scattering or high anisotropy reversal ($g \le 0.5$) because it assumes forward scattering [S1].
*   **Small Angles:** The method cannot reliably measure scattering angles $\approx 0$ because the direct light intensity overwhelms the weak scattered signal [S1].
*   **Diffraction Artifacts:** Diffraction at the pinholes can cause unnatural peaks (second and third) in the measured phase function [S1].
*   **Optical Thickness:** If the medium is not optically thin, multiple scattering will dominate, violating the single-scattering assumption and corrupting the result [S1].

## Operating characteristics

**Time and Memory Complexity:**
*   **Time:** Not given in the sources.
*   **Memory:** Not given in the sources.

**Measured Performance:**
*   In simulations with medium depth 200 mm and extinction coefficient $1.9 \times 10^{-2} \text{ mm}^{-1}$, the method accurately recovers the phase function for Henyey-Greenstein functions with $g \ge 0.7$ [S1].
*   For $g \le 0.5$, the method fails to match the ground truth [S1].

**Strengths and Limitations:**
*   **Strengths:** Requires no special equipment or complicated calibration. Uses only a projector, camera, diffuse screen, tank, and pinholes [S1]. Simple one-shot measurement [S1].
*   **Limitations:** Only measures forward scattering. Cannot measure back-scattering. Sensitive to diffraction artifacts. Requires optically thin media [S1].

**When to Use:**
*   Use when measuring forward-scattering participating media (e.g., milk, apple juice, wine) where a quick, low-cost measurement is sufficient and back-scattering is negligible [S1].

**When Not to Use:**
*   Do not use for media with significant back-scattering or low anisotropy ($g < 0.5$) [S1].
*   Do not use if high precision at small angles is required, as the method cannot measure $\theta \approx 0$ [S1].

## Background

**Origin:**
The method was proposed in the paper "Acquiring non-parametric scattering phase function from a single image" [S1]. It is based on a distinctive formulation of the relationship between the single scattered field and the phase function [S1].

**History and Development:**
The method was developed to address the difficulty of obtaining ground-truth single-scattering references for thick media, which are required by previous methods [S1]. It simplifies the setup by using a diffusing screen as an integrator and a camera to capture the resulting flux distribution [S1].

**Usage:**
The method has been used to render participating media such as milk, apple juice, and wine in a glass using physics-based path tracing with the measured non-parametric phase function as tabulated data [S1].

## Sources

[S1] Acquiring non-parametric scattering phase function from a single image, https://doi.org/10.1007/s41095-018-0122-z, fetched 2026-10-26

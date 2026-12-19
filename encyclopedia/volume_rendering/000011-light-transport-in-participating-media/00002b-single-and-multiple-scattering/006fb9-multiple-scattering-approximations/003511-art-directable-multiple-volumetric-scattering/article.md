# Art-Directable Multiple Volumetric Scattering

Also called: Art-Directable Multi-bounce Scattering

## Overview
Art-Directable Multiple Volumetric Scattering is a path-tracing method that computes efficient, physically accurate multi-bounce diffusion in participating media while allowing independent artistic control over image contrast [S1]. It distinguishes itself from sibling methods like the [Zonal Method](1891-zonal-method.md) and [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md) by avoiding pre-computation or caching, making it suitable for animated volumes and independent of underlying volume resolution [S1].

## How it works
**Inputs:**
*   Camera ray origin and direction [S1].
*   Volume density field (voxel grid) [S1].
*   Scattering coefficient $\sigma_s$ [S1].
*   Phase function $p$ [S1].
*   Light sources with radiance $L_{\text{light}}$ [S1].
*   Contrast control parameters $a_i$ and $b_i$ per bounce [S1].
*   Geometric attenuation factor $g$ [S1].
*   Random number generator [S1].

**Outputs:**
*   Radiance contribution at the current bounce depth [S1].

**Data Structures:**
*   **Voxel Grid:** Standard 3D array of density values providing one interpolated voxel value per bounce [S1].
*   **Random Numbers:** Uniform random variables $\xi_0, \xi_1, \xi_2 \in [0, 1]$ [S1].

**Parameters:**
*   $a_i$: Absorption coefficient or attenuation factor applied to the exponential term in the contrast approximation [S1].
*   $b_i$: Scaling factor for direct light contribution at bounce $i$ [S1].
*   $g$: Geometric attenuation factor [S1].
*   Typical values: Not given in the sources.
*   Bounce count: The source example uses 16 bounces [S1].
*   Rays per pixel: The source example uses 256 rays/pixel [S1].

**Algorithm Steps:**

1.  **Initial Scatter Selection:** Choose the first scatter event along the camera ray using the density sampling technique from [Kulla and Fajardo 2012] [S1].
2.  **Subsequent Scatter Selection (Approximate Woodcock Tracking):** For all subsequent bounces $i > 0$:
    *   Obtain the local density $d$ at the current position [S1].
    *   Set the maximum extinction $d_{\text{max}} \approx d$ [S1]. Note that using the local density as $d_{\text{max}}$ is not mathematically rigorous but provides a reasonable measure of maximum extinction in the sample region [S1].
    *   Generate a random number $\xi_0$.
    *   Calculate the step length $l$ using the formula:
        $$ l = \frac{-\ln(\xi_0)}{d} $$
    *   Advance the position along the current direction by $l$ [S1].
3.  **Direction Selection:**
    *   Generate random numbers $\xi_1, \xi_2$.
    *   Invert the phase function $p$ to determine the new scatter direction $\vec{v}_0$:
        $$ \vec{v}_0 = p^{-1}(\vec{v}, \xi_1, \xi_2) $$
        where $\vec{v}$ is the incoming direction [S1].
4.  **Direct Light Calculation with Contrast Control:**
    *   At each bounce depth $i$, calculate the direct light contribution $L_i$ using the contrast approximation formula [S1]:
        $$ L_i = e^{-a_i \int_0^t \sigma_t(s)ds} \cdot \sigma_s \cdot b_i \cdot L_{\text{light}}(\omega_i) \cdot p(\omega_i, \omega_o, c_i) \cdot g $$
    *   Here, $\sigma_t$ is the total extinction coefficient, $t$ is the distance to the light source or boundary, $\omega_i$ is the incoming light direction, $\omega_o$ is the outgoing direction, and $c_i$ is the current position [S1].
    *   Use only a single bank of the contrast approximation at each bounce to maintain overall brightness while diffusion is added [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def random_uniform():
    """Returns a uniform random number in [0, 1)."""
    return random.random()

def sample_density_cdf(ray, volume):
    """Samples a scatter position along the ray using Kulla and Fajardo density sampling [S1].
    Returns distance t along the ray."""
    # Implementation of Kulla and Fajardo density sampling technique [S1]
    # Not detailed in the sources. Placeholder for standard density sampling logic.
    raise NotImplementedError("Kulla and Fajardo density sampling implementation required [S1]")

def integrate_extinction(start_pos, direction, distance, volume):
    """Numerically integrates extinction coefficient along a ray segment [G]."""
    steps = 10
    total = 0.0
    for k in range(steps):
        t = (k + 0.5) * distance / steps
        pos = start_pos + direction * t
        sigma_t = volume.get_total_extinction(pos)
        total += sigma_t * (distance / steps)
    return total

def art_directable_multiple_scattering(ray, volume, phase_func, lights, a_i, b_i, g):
    """
    Computes radiance for one path segment using art-directable multiple scattering.
    
    Args:
        ray: Ray object with origin and direction.
        volume: Volume object providing density and extinction via interpolation.
        phase_func: Phase function object with inverse and evaluate methods.
        lights: List of light source objects.
        a_i: Contrast attenuation factor for current bounce.
        b_i: Contrast scaling factor for current bounce.
        g: Geometric attenuation factor.
        
    Returns:
        Radiance contribution.
    """
    # Step 1: Initial scatter selection
    t_sample = sample_density_cdf(ray, volume)
    current_pos = ray.origin + ray.direction * t_sample
    current_dir = ray.direction
    
    # Step 2 & 3: Subsequent bounces (Approximate Woodcock Tracking + Direction Inversion)
    # The method traces a path; here we demonstrate a single bounce iteration structure.
    # In practice, this loop runs for the desired bounce count.
    for bounce in range(1, 17): # Example: 16 bounces [S1]
        # Get local density
        d = volume.get_density(current_pos)
        
        # Generate random number for step length
        xi0 = random_uniform()
        
        # Calculate step length using local density as d_max
        step_length = -math.log(xi0) / d
        
        # Advance position
        current_pos = current_pos + current_dir * step_length
        
        # Direction Selection
        xi1 = random_uniform()
        xi2 = random_uniform()
        current_dir = phase_func.inverse(current_dir, xi1, xi2)
        
        # Step 4: Direct Light Calculation with Contrast Control
        light_contribution = 0.0
        for light in lights:
            # Standard ray-light intersection to find distance t and direction omega_i
            t_light, omega_i = light.intersect(current_pos)
            if t_light is None:
                continue
                
            L_light_val = light.radiance(omega_i)
            
            # Calculate optical depth along the path to the light
            optical_depth = integrate_extinction(current_pos, omega_i, t_light, volume)
            
            # Phase function evaluation
            p_val = phase_func.evaluate(omega_i, current_dir, current_pos)
            
            # Apply contrast approximation formula
            sigma_s = volume.get_scattering_coefficient(current_pos)
            contribution = math.exp(-a_i * optical_depth) * sigma_s * b_i * L_light_val * p_val * g
            
            light_contribution += contribution
            
    return light_contribution
```

**Edge Cases and Pitfalls:**
*   **Woodcock Tracking Approximation:** Using local density $d$ as $d_{\text{max}}$ is not mathematically rigorous but provides a reasonable measure of maximum extinction in the sample region [S1].
*   **Precision:** The exponential term $e^{-a_i \int \sigma_t ds}$ can underflow for large optical depths, requiring clamping or log-space arithmetic [G].
*   **Resolution Independence:** The method is independent of the resolution of the underlying volumes, which avoids artifacts tied to grid discretization [S1].

## Subtopics

### Density Sampling (Kulla and Fajardo)
A technique for choosing initial scatter events along a camera ray [S1]. It requires constructing a full CDF, which is more expensive than the approximate Woodcock tracking used for subsequent bounces but necessary for unbiased initial sampling [S1].

### Contrast Approximation
A technique to control the perceived contrast of the volume independently of the diffusion scale [S1]. It allows artists to adjust brightness and contrast without re-rendering the complex multi-bounce diffusion [S1].

## Operating characteristics
*   **Time Complexity:** The method is computationally expensive due to the increased number of indirect rays traced for high-order scattering [S1]. The source reports render times of 63m 11s for 16 bounces and 256 rays/pixel on a cloud scape, compared to 5m 16s for single scattering and 6m 4s for the contrast approximation alone [S1].
*   **Memory Complexity:** The method does not require pre-computation or caching, so memory usage is low, primarily dependent on the volume data structure and the path history [S1].
*   **Scaling:** The method is independent of the resolution of the underlying volumes, which is an advantage over methods that operate on the volume grid itself [S1].
*   **Strengths:**
    *   Allows independent control over contrast [S1].
    *   Works for both static and animated volumes [S1].
    *   Biased but convergent rendering of high-order multiple scattering [S1].
*   **Limitations:**
    *   Computationally expensive for high bounce counts [S1].
    *   The Woodcock tracking approximation is not mathematically rigorous [S1].
*   **When to use:** Suitable for production rendering of clouds and whitewater where artistic control over contrast is needed and pre-computation is not feasible [S1].
*   **When not to use:** When real-time performance is required or when the volume is static and pre-computation is acceptable (e.g., [Precomputed Multiple Scattering Table](3324-precomputed-multiple-scattering-table.md)) [S1].

## Background
The method was developed at Pixar [S1]. It was used in production for rendering multiple scattering effects in clouds and whitewater in the movie *The Good Dinosaur* [S1].

## Sources
[S1] Art-directable multiple volumetric scattering, https://doi.org/10.1145/2775280.2792512, fetched 2026-10-31

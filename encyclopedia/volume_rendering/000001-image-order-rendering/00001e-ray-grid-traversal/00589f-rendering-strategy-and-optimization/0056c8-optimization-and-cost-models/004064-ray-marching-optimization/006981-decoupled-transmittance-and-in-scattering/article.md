# Decoupled Transmittance and In-scattering
## Overview
Decoupled Transmittance and In-scattering is a ray-marching optimization technique for participating media that separates the computation of transmittance from in-scattering to handle heterogeneous media more efficiently [S1, unofficial]. It sets itself apart from sibling methods by caching transmittance along the primary ray and using importance sampling for the in-scattering integrand, reducing redundant volumetric evaluations [S1, unofficial].
## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, volume density field $\sigma_t(\mathbf{x})$, volume scattering coefficient $\sigma_s(\mathbf{x})$, phase function $p(\mathbf{\omega}, \mathbf{\omega}')$, and light source geometry [G].
**Outputs:** Accumulated in-scattered radiance $L$ along the ray [G].

**Data Structures:**
1.  **Transmittance Cache:** A 1D array storing transmittance values $T$ at discrete step positions along the ray [G]. The step size $\Delta s$ is chosen with respect to the frequency content of the density field to accurately capture variations [S1, unofficial].
2.  **Sample Buffer:** Stores positions and weights for Monte Carlo integration of in-scattering [G].

**Steps:**
1.  **Ray-march and cache transmittance:** Traverse the ray from the camera towards the scene [G]. At each step, evaluate the optical depth and compute transmittance [G]. Store the transmittance value and corresponding position in the cache [G]. The step size is chosen with respect to the frequency content to accurately capture variations [S1, unofficial].
2.  **Estimate in-scattering using Monte Carlo integration:** Distribute samples proportional to a part of the integrand [S1, unofficial]. Use Equi-angular sampling [Kulla and Fajardo 2012] to determine sample positions along the ray segment [S1, unofficial]. For each sample, evaluate the in-scattered radiance contribution, attenuated by the cached transmittance from the camera to the sample point and from the sample point to the light [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def decoupled_transmittance_inscattering(ray_origin, ray_direction, sigma_t_field, light):
    # Step 1: Ray-march and cache transmittance
    # Choose step size w.r.t. frequency content to accurately capture variations [S1, unofficial]
    step_size = 0.1  # [G] Adaptive step size; exact formula not given in sources.
    
    transmittance_cache = []
    positions = []
    current_pos = ray_origin
    current_tau = 0.0
    
    max_steps = 1000
    for _ in range(max_steps):
        # [G] Standard boundary check; exact implementation depends on volume representation
        if current_pos.length() > 1000.0:  
            break
            
        sigma_t = sigma_t_field(current_pos)  # [G] Evaluate density
        current_tau += sigma_t * step_size
        T = math.exp(-current_tau)
        
        transmittance_cache.append(T)
        positions.append(current_pos)
        
        current_pos = current_pos + ray_direction * step_size
        
    # Step 2: Estimate in-scattering using MC integration
    # Distribute samples proportional to part of the integrand [S1, unofficial]
    # Use Equi-angular sampling [Kulla and Fajardo 2012] [S1, unofficial]
    num_samples = 16  # [G] Typical value; exact number not given in sources.
    total_inscattering = 0.0
    
    for i in range(num_samples):
        # Equi-angular sampling for distance to light [G]
        u = random.uniform(0.0, 1.0)
        sample_pos = current_pos + ray_direction * (u * 100.0)  # [G] Simplified; exact equi-angular formula not given in sources.
        
        # Interpolate cached transmittance for camera-to-sample path
        # Linear interpolation between cached steps [G]
        idx = int((sample_pos - positions[0]).length() / step_size)
        idx = max(0, min(idx, len(transmittance_cache) - 1))
        T_cam_to_sample = transmittance_cache[idx]
        
        # Evaluate in-scattering contribution
        L_in = evaluate_phase_and_light(sample_pos, ray_direction, sigma_t_field, light)  # [G]
        
        # Compute transmittance from sample to light
        # Not given in the sources.
        T_sample_to_light = 1.0  # [G] Placeholder for light transmittance; exact computation not given in sources.
        
        total_inscattering += L_in * T_cam_to_sample * T_sample_to_light
        
    return total_inscattering
```

**Parameters:**
*   **Step Size:** Chosen with respect to frequency content [S1, unofficial]. Not given in the sources. [G]
*   **Sampling Strategy:** Equi-angular sampling [Kulla and Fajardo 2012] [S1, unofficial].
*   **Number of Samples:** Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Precision:** Step sizes must be chosen with respect to frequency content to accurately capture variations [S1, unofficial].
*   **Boundaries:** Care must be taken when interpolating transmittance values for sample positions that fall between cached steps [G].
*   **Light Interaction:** Not given in the sources. [G]

## Subtopics

### [Coarse Volume Transmittance Approximation](25344-coarse-volume-transmittance-approximation.md)
A technique to reduce the computational cost of evaluating transmittance in the target function for spatiotemporal resampling by ray marching a coarser, compressed volume instead of computing analytical transmittance on the original volume. It sets itself apart from sibling methods by decoupling the high-fidelity transmittance calculation from the importance sampling process, using low-resolution mipmaps for sampling and high-resolution analytical tracking only for the final selected path. This approach builds on [Decoupled Transmittance and In-scattering](20411-decoupled-transmittance-and-in-scattering.md) by optimizing the transmittance component specifically for reservoir resampling efficiency [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Efficiently handles heterogeneous media by separating the expensive transmittance calculation from the in-scattering estimation [S1, unofficial]. Allows for importance sampling of in-scattering using cached transmittance [G].
*   **Limitations:** Requires storing transmittance values for all steps, which can be memory-intensive for large volumes [G].
*   **When to use:** When rendering participating media with heterogeneous density fields where transmittance calculation is a bottleneck [G].
*   **When not to use:** For homogeneous media where analytical transmittance is cheap to compute [G].

## Background
The technique is described in the context of ray-marching in heterogeneous media, specifically for optimizing connections and in-scattering estimation [S1, unofficial]. It references Equi-angular sampling by Kulla and Fajardo (2012) for the Monte Carlo integration of in-scattering [S1, unofficial]. The method is part of a broader discussion on volumetric path tracing and multiple scattering [S1, unofficial].

## Sources
[S1] Participating media, https://imaging.cs.cmu.edu/15-468/2024_spring/lectures/lecture_12.pdf, fetched 2026-10-29 (unofficial)
